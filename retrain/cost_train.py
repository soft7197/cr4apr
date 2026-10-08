"""Nested repository-held-out training, policy selection and full-search controls."""

# ruff: noqa: E402
from __future__ import annotations
import os

for key in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from model import reference
from repeat_model import repeat_rows
from cost_model import CANDIDATES, RULES, Features, fit, predict, route

HERE = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def _tag():
    t = os.environ.get("M56_LABELS", "graded")
    tl = os.environ.get("M65_TRAIN_LAMBDA")
    return f"{t}_tl{tl.replace('.', '')}" if tl else t


def producer():
    return {
        f: digest(HERE / f)
        for f in (
            "model.py",
            "repeat_model.py",
            "cost_train.py",
            "cost_model.py",
            "sources/previous_model.py",
            "inputs/seed3.npz",
            "prepare_seed3.py",
            "inputs/practical.npz",
            "inputs/repeats.npz",
        )
    }


def load(draw):
    # M56: seed3.npz is data.npz plus training-only 3-seed signals. The frozen seed-1 target
    # (Y, C, known, present) inside it is bit-identical to data.npz -- prepare_seed3.py copies
    # it through and asserts nothing else. Scoring uses only the frozen target.
    d = dict(np.load(HERE / "inputs/seed3.npz", allow_pickle=True))
    practical = np.load(HERE / "inputs/practical.npz")
    assert np.array_equal(d["bugs"], practical["bugs"])
    order = np.arange(len(d["bugs"]))
    if draw >= 0:
        rng = np.random.default_rng(915000 + draw)
        for repo in sorted(set(d["repo"])):
            ids = np.flatnonzero(d["repo"] == repo)
            order[ids] = rng.permutation(ids)
    d["scalar"] = np.column_stack((d["scalar"], practical["x"]))[order]
    d["semantic"] = d["semantic"][order]
    repeated = np.load(HERE / "inputs/repeats.npz")
    for key in ("Y", "C", "known", "present"):
        d["repeat_" + key] = repeated[key]
    d["charge"] = d["charge"][order]
    d["feature_order"] = order
    # Seed-count weight for the loss, 1.0 at three seeds so the scale is unchanged.
    d["Wfit"] = (d["Wtr"] / 3.0).astype(np.float32)
    if os.environ.get("M56_LABELS", "graded") == "seed1":
        # CONTROL ARM: train on the frozen seed-1 binary labels, exactly as the published run
        # did. Everything else -- features, cost forests, rules, folds, nulls -- is untouched,
        # so any difference between the arms is the label definition and nothing else.
        d["Ytr"] = d["Y"].astype(np.float32)
        d["Wfit"] = (d["known"] & d["present"]).astype(np.float32)
    return d


def inner_splits(repo, rows):
    groups = sorted(set(repo[rows]), key=lambda r: (-int((repo[rows] == r).sum()), r))
    buckets, sizes = [[], [], []], [0, 0, 0]
    for r in groups:
        k = int(np.argmin(sizes))
        buckets[k].append(r)
        sizes[k] += int((repo[rows] == r).sum())
    pairs = [
        (rows[~np.isin(repo[rows], b)], rows[np.isin(repo[rows], b)]) for b in buckets
    ]
    assert all(not set(repo[t]) & set(repo[v]) for t, v in pairs)
    assert np.array_equal(np.sort(np.concatenate([v for _, v in pairs])), rows)
    return pairs


def metrics(d, a, ref, rows=None, paid=None):
    rows = np.arange(len(a)) if rows is None else rows
    paid = np.zeros(len(a)) if paid is None else paid
    active = a >= 0
    j = a.clip(min=0)
    y = d["Y"][rows, j] * active
    c = d["C"][rows, j] * active + paid
    unknown = active & ~d["known"][rows, j]
    absent = active & ~d["present"][rows, j]
    by, bc = d["Y"][rows, ref], d["C"][rows, ref]
    return dict(
        resolved=int(y.sum()),
        pflops=float(c.mean()),
        unknown=int(unknown.sum()),
        absent=int(absent.sum()),
        declines=int((~active).sum()),
        gained=int(((y == 1) & (by == 0) & d["known"][rows, ref]).sum()),
        lost=int(((y == 0) & (by == 1) & ~unknown).sum()),
        both=float(min((y - by).mean(), (bc.mean() - c.mean()) / bc.mean())),
        saving=float((bc.mean() - c.mean()) / bc.mean()),
    )


def choose_inner(d, train, ip, ic, ig, il, ipref, refs, scales):
    common = train[d["known"][train].all(1) & d["present"][train].all(1)]
    bm = metrics(d, refs[common], refs[common], common)
    # Fixed reference is a real fallback with no encoder charge.
    candidates = [(bm, (-1, 0, 0))]
    for cid in range(len(CANDIDATES)):
        for ck in range(3):
            for rid, rule in enumerate(RULES):
                a = route(
                    ip[cid, common],
                    ic[cid, ck, common],
                    ig[cid, common],
                    il[cid, common],
                    ipref[cid, common],
                    refs[common],
                    rule,
                    scale=scales[common],
                )
                m = metrics(d, a, refs[common], common, d["charge"][common])
                candidates.append((m, (cid, ck, rid)))
    affordable = [x for x in candidates if x[0]["pflops"] <= bm["pflops"] + 1e-12]
    preserves = [x for x in candidates if x[0]["resolved"] >= bm["resolved"]]
    repair = max(affordable, key=lambda x: (x[0]["resolved"], -x[0]["pflops"]))
    savings = min(preserves, key=lambda x: (x[0]["pflops"], -x[0]["resolved"]))
    ten = [v for v in candidates if v[0]["pflops"] <= 0.9 * bm["pflops"]]
    ten_choice = (
        max(ten, key=lambda v: (v[0]["resolved"], -v[0]["pflops"]))
        if ten
        else candidates[0]
    )
    return [repair, savings, ten_choice], len(common)


def run_fold(draw, fold):
    start = time.monotonic()
    origin = producer()
    d = load(draw)
    tag = os.environ.get("M56_LABELS", "graded")
    tl = os.environ.get("M65_TRAIN_LAMBDA")
    if tl:
        tag = f"{tag}_tl{tl.replace('.', '')}"
    stem = f"{tag}_observed" if draw < 0 else f"{tag}_null_{draw:02d}"
    base = HERE / "folds" / stem / f"{fold:02d}"
    if base.with_suffix(".json").exists() and base.with_suffix(".npz").exists():
        meta = json.loads(base.with_suffix(".json").read_text())
        if (
            meta["producer"] == origin
            and digest(base.with_suffix(".npz")) == meta["predictions_sha256"]
        ):
            return
    repo = sorted(set(d["repo"]))[fold]
    train, held = np.flatnonzero(d["repo"] != repo), np.flatnonzero(d["repo"] == repo)
    n, nc = len(d["Y"]), len(CANDIDATES)
    ip = np.zeros((nc, n, 27), np.float32)
    ig = ip.copy()
    il = ip.copy()
    ipref = np.zeros((nc, n, 1), np.float32)
    ic = np.zeros((nc, 3, n, 27), np.float32)
    refs = np.full(n, -1)
    scales = np.zeros(n)
    epochs = []
    history = []
    splits = []
    for k, (inside, val) in enumerate(inner_splits(d["repo"], train)):
        fe = Features().fit(
            d["scalar"][inside],
            d["semantic"][inside],
            d["Y"][inside],
            d["known"][inside],
            d["repo"][inside],
        )
        xi, xv = [fe.transform(d["scalar"][a], d["semantic"][a]) for a in (inside, val)]
        refs[val] = reference(d["Y"][inside], d["known"][inside])
        ep = []
        curves = []
        for cid, (view, kind) in enumerate(CANDIDATES):
            m, cm, h, e = fit(
                xi[view],
                d["Ytr"][inside],
                d["Wfit"][inside],
                d["C"][inside],
                d["present"][inside],
                kind,
                xv=xv[view],
                yv=d["Ytr"][val],
                kv=d["Wfit"][val],
                cv=d["C"][val],
                pv=d["present"][val],
                seed=1509 + fold * 10 + k,
                repeats=repeat_rows(d, inside),
            )
            out = predict(m, xv[view])
            ip[cid, val] = out["p"]
            ig[cid, val] = out["gain"]
            il[cid, val] = out["loss"]
            ipref[cid, val] = out["pref"]
            scales[val] = cm.scale
            ic[cid][:, val] = cm.predict(xv[view], out["p"])
            ep.append(e)
            curves.append(h)
        epochs.append(ep)
        history.append(curves)
        splits.append(
            dict(
                train=inside.tolist(),
                validation=val.tolist(),
                selected_features=fe.selected.tolist(),
            )
        )
    choices, count = choose_inner(d, train, ip, ic, ig, il, ipref, refs, scales)
    ep = np.median(epochs, 0).astype(int)
    fe = Features().fit(
        d["scalar"][train],
        d["semantic"][train],
        d["Y"][train],
        d["known"][train],
        d["repo"][train],
    )
    xt, xe = [fe.transform(d["scalar"][a], d["semantic"][a]) for a in (train, held)]
    p = np.zeros((nc, len(held), 27), np.float32)
    g = p.copy()
    loss = p.copy()
    pr = np.zeros((nc, len(held), 1), np.float32)
    cost = np.zeros((nc, 3, len(held), 27), np.float32)
    models = []
    outer_history = []
    for cid, (view, kind) in enumerate(CANDIDATES):
        m, cm, h, _ = fit(
            xt[view],
            d["Ytr"][train],
            d["Wfit"][train],
            d["C"][train],
            d["present"][train],
            kind,
            epochs=int(ep[cid]),
            seed=1509 + fold * 10 + 3,
            repeats=repeat_rows(d, train),
        )
        out = predict(m, xe[view])
        p[cid], g[cid], loss[cid], pr[cid] = [
            out[k] for k in ("p", "gain", "loss", "pref")
        ]
        cost[cid] = cm.predict(xe[view], out["p"])
        outer_history.append(h)
        if draw < 0:
            models.append(
                dict(
                    view=view,
                    kind=kind,
                    ref=m.ref,
                    state=m.state_dict(),
                    cost=cm.state(),
                )
            )
    ref = reference(d["Y"][train], d["known"][train])
    actions = []
    paid = []
    outer_scale = np.full(len(held), cm.scale)
    for _, (cid, ck, rid) in choices:
        actions.append(
            np.full(len(held), ref)
            if cid < 0
            else route(
                p[cid],
                cost[cid, ck],
                g[cid],
                loss[cid],
                pr[cid],
                np.full(len(held), ref),
                RULES[rid],
                scale=outer_scale,
            )
        )
        paid.append(np.zeros(len(held)) if cid < 0 else d["charge"][held])
    base.parent.mkdir(parents=True, exist_ok=True)
    with base.with_suffix(".npz").open("wb") as f:
        np.savez_compressed(
            f,
            p=p,
            gain=g,
            loss=loss,
            pref=pr,
            cost=cost,
            actions=actions,
            paid=paid,
            held=held,
            ref=ref,
            scale=outer_scale,
        )
    if draw < 0:
        torch.save(
            dict(features=fe.state(), models=models, train=train, held=held),
            base.with_suffix(".pt"),
        )
        with gzip.open(base.with_suffix(".traces.json.gz"), "wt") as f:
            json.dump(dict(inner=history, outer=outer_history), f)
    save_json(
        base.with_suffix(".json"),
        dict(
            producer=origin,
            repo=repo,
            draw=draw,
            fold=fold,
            train=train.tolist(),
            held=held.tolist(),
            inner=splits,
            epochs=ep.tolist(),
            choices=choices,
            common_inner=count,
            predictions_sha256=digest(base.with_suffix(".npz")),
            seconds=time.monotonic() - start,
        ),
    )
    assert origin == producer()
    print(
        f"draw={draw} fold={fold} complete seconds={time.monotonic() - start:.1f}",
        flush=True,
    )


def combine(draw):
    d = load(draw)
    n = len(d["Y"])
    nc = len(CANDIDATES)
    tag = os.environ.get("M56_LABELS", "graded")
    tl = os.environ.get("M65_TRAIN_LAMBDA")
    if tl:
        tag = f"{tag}_tl{tl.replace('.', '')}"
    stem = f"{tag}_observed" if draw < 0 else f"{tag}_null_{draw:02d}"
    arrays = dict(
        p=np.zeros((nc, n, 27), np.float32),
        gain=np.zeros((nc, n, 27), np.float32),
        loss=np.zeros((nc, n, 27), np.float32),
        pref=np.zeros((nc, n, 1), np.float32),
        cost=np.zeros((nc, 3, n, 27), np.float32),
        actions=np.zeros((3, n), int),
        paid=np.zeros((3, n)),
    )
    refs = np.full(n, -1)
    covered = np.zeros(n, bool)
    scales = np.zeros(n)
    for fold in range(len(set(d["repo"]))):
        z = np.load(HERE / "folds" / stem / f"{fold:02d}.npz")
        held = z["held"]
        assert not covered[held].any()
        covered[held] = True
        refs[held] = z["ref"]
        scales[held] = z["scale"]
        for k, v in arrays.items():
            if k == "cost":
                v[:, :, held] = z[k]
            else:
                v[:, held] = z[k]
    assert covered.all()
    fixed_ref = int(d["Y"].sum(0).argmax())
    a = np.full(n, fixed_ref)
    baseline = metrics(d, a, fixed_ref)
    curves = []
    all_actions = []
    for cid in range(nc):
        for ck in range(3):
            for rid, rule in enumerate(RULES):
                action = route(
                    arrays["p"][cid],
                    arrays["cost"][cid, ck],
                    arrays["gain"][cid],
                    arrays["loss"][cid],
                    arrays["pref"][cid],
                    refs,
                    rule,
                    scale=scales,
                )
                all_actions.append(action)
                curves.append(
                    dict(
                        candidate=cid,
                        cost_id=ck,
                        rule_id=rid,
                        rule=rule,
                        **metrics(d, action, fixed_ref, paid=d["charge"]),
                    )
                )
    valid = [c for c in curves if not c["unknown"] and not c["absent"]]
    best = max(
        valid + [baseline], key=lambda c: (c["both"], c["resolved"], -c["pflops"])
    )
    preserves = [c for c in valid if c["resolved"] >= baseline["resolved"]]
    lowcost = min(preserves + [baseline], key=lambda c: (c["pflops"], -c["resolved"]))
    result = dict(
        draw=draw,
        baseline=baseline,
        repair_first=metrics(
            d, arrays["actions"][0], fixed_ref, paid=arrays["paid"][0]
        ),
        cost_first=metrics(d, arrays["actions"][1], fixed_ref, paid=arrays["paid"][1]),
        ten_percent=metrics(d, arrays["actions"][2], fixed_ref, paid=arrays["paid"][2]),
        best=best,
        lowest_cost=lowcost,
        curves=curves,
        producer=producer(),
    )
    dest = HERE / "evidence" / stem
    dest.parent.mkdir(exist_ok=True)
    if draw < 0:
        np.savez_compressed(
            dest.with_suffix(".npz"),
            **arrays,
            refs=refs,
            scales=scales,
            covered=covered,
            feature_order=d["feature_order"],
            all_actions=np.array(all_actions, dtype=np.int8),
        )
    else:
        hashes = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()}
        result["prediction_hashes"] = hashes
        np.savez_compressed(
            dest.with_suffix(".npz"),
            actions=arrays["actions"],
            paid=arrays["paid"],
            refs=refs,
            scales=scales,
            covered=covered,
            feature_order=d["feature_order"],
            all_actions=np.array(all_actions, dtype=np.int8),
        )
    save_json(dest.with_suffix(".json"), result)
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("curves", "producer")}
        ),
        flush=True,
    )
    # Null fold arrays are duplicative of the complete, full-precision prediction file.
    if draw >= 0:
        for f in (HERE / "folds" / stem).glob("*.npz"):
            f.unlink()
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--draw", type=int, default=-1)
    p.add_argument("--null", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--limit", type=int, default=15)
    args = p.parse_args()
    draws = list(range(19)) if args.null else [args.draw]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        jobs = {
            ex.submit(run_fold, draw, fold): (draw, fold)
            for draw in draws
            for fold in range(args.limit)
            if not (HERE / "evidence" / f"{_tag()}_null_{draw:02d}.json").exists()
            or draw < 0
        }
        done = {draw: 0 for draw in draws}
        for job in as_completed(jobs):
            draw, _ = jobs[job]
            job.result()
            done[draw] += 1
            if done[draw] == 15:
                combine(draw)


if __name__ == "__main__":
    main()
