"""Re-implement the four closest routing strategies on OUR data, folds and cost accounting.

Each baseline adapts a published routing idea to the same 733 bugs, 15 repository folds,
frozen seed-1 outcome target, and feature charge. Feature subsets differ by method.
Pooled configuration mean costs include the held-out repository. See BASELINES.md.

  triage      Triage (Madeyski 2026) routes issues across MODEL TIERS from static
              code-health descriptors. We train three binary classifiers on static descriptors
              and let it pick the model tier, holding scaffold and budget at the reference's.

  routellm    RouteLLM (Ong et al. 2024) routes between one weak and one strong model to hit
              a cost target. We take the cheapest configuration as weak and the reference as
              strong, train a binary classifier for "the weak one succeeds", and send the bug
              to the weak configuration when that probability clears a threshold. Sweeping the
              threshold traces its cost/repair curve.

  frugalgpt   FrugalGPT (Chen et al. 2023) calls models in ascending cost and a learned
              scorer decides whether to accept or escalate. We order all 27 configurations by
              pooled mean cost, attempt them in order, and escalate while the scorer's confidence
              in the attempted configuration is below a threshold. Every attempt is paid for,
              which is the characteristic expense of a cascade.

  irtrouter   IRT-Router (Wang et al. 2025) treats models as examinees and queries as items,
              predicting a success probability per model and picking by utility. We fit the
              same item-response form -- one shared bug-ability trunk, one skill vector per
              configuration -- but WITHOUT conditioning on the reference outcome, and route by
              argmax(p - lambda * cbar) using pooled mean cost rather than a predicted one.

Run: .venv/bin/python reports/v2/seed3_router_20260924/related_baselines.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
OUT = HERE / "evidence/related_baselines.json"
OUT.parent.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(220922)

d = np.load(HERE / "inputs/seed3.npz", allow_pickle=True)
prac = np.load(HERE / "inputs/practical.npz",
               allow_pickle=True)
N = len(d["bugs"])
Y, C = d["Y"], d["C"]
obs = d["known"] & d["present"]
cells = [str(c) for c in d["cells"]]
repos = np.array([str(r) for r in d["repo"]])
charge = d["charge"]

# Same inputs the method uses: 153 scalar columns plus the fixed random projection of the
# 4096-dimensional issue embedding down to 128 coordinates.
scalar = np.column_stack((d["scalar"], prac["x"]))
r = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), (d["semantic"].shape[1], 128))
sem = (d["semantic"] @ r / np.sqrt(d["semantic"].shape[1])).astype(np.float64)
X = np.column_stack((scalar, sem))
STATIC = [i for i, c in enumerate(d["columns"]) if str(c).startswith(("pub_", "code_"))]

rate = np.array([Y[obs[:, j], j].mean() if obs[:, j].any() else 0.0 for j in range(27)])
cost = np.array([C[obs[:, j], j].mean() if obs[:, j].any() else np.inf for j in range(27)])
REF = int((rate * N).argmax())
REFR, REFC = float(Y[:, REF].sum()), float(cost[REF])
CHEAP = int(np.argmin(np.where(np.isfinite(cost), cost, np.inf)))
FOLDS = [json.loads(p.read_text())
         for p in sorted((HERE.parent / "results/folds").glob("[0-9][0-9].json"))]
PAIRS = [(a, b) for a in range(27) for b in range(27) if cost[b] > cost[a]]


def frontier(B):
    est = rate * N
    best = max((est[j] for j in range(27) if cost[j] <= B), default=0.0)
    best = max(best, max(min(1.0, B / cost[j]) * est[j] for j in range(27)))
    for a, b in PAIRS:
        if cost[a] <= B <= cost[b]:
            w = (B - cost[b]) / (cost[a] - cost[b])
            if 0 <= w <= 1:
                best = max(best, w * est[a] + (1 - w) * est[b])
    return float(best)


def lr(cols=None):
    return make_pipeline(SimpleImputer(), StandardScaler(),
                         LogisticRegression(max_iter=3000, C=0.1))


def score(actions, extra_cost=None):
    """Credit only known repairs. Charge unknown selections and average cost over all bugs."""
    rows = np.arange(N)
    act = actions >= 0
    j = np.clip(actions, 0, None)
    usable = ~act | obs[rows, j]
    rep = float((Y[rows, j] * act * usable).sum())
    c = (C[rows, j] * act).astype(float) + charge
    if extra_cost is not None:
        c = c + extra_cost
    return {"repairs": rep, "pflops": float(c.mean()),
            "declines": int((~act).sum()), "unknown": int((act & ~usable).sum())}


results = {}

# ---------------------------------------------------------------- 1. Triage-style
P3 = np.zeros((N, 3))
TIERS = [("gemma", 5), ("devstral", 2), ("qwen38", 8)]   # acr-<tier>@L3, reference scaffold
for f in FOLDS:
    tr, te = np.array(f["train"]), np.array(f["held"])
    for k, (_, j) in enumerate(TIERS):
        m = obs[tr, j]
        if len(np.unique(Y[tr][m, j])) < 2:
            P3[te, k] = Y[tr][m, j].mean() if m.any() else 0.0
            continue
        P3[te, k] = lr().fit(X[tr][m][:, STATIC], Y[tr][m, j]).predict_proba(
            X[te][:, STATIC])[:, 1]
rows_t = []
for lam in (0.0, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64):
    u = P3 - lam * np.array([cost[j] for _, j in TIERS])[None, :]
    a = np.array([TIERS[k][1] for k in u.argmax(1)])
    s = score(a)
    rows_t.append({"lambda": lam, **s, "margin": s["repairs"] - frontier(s["pflops"])})
results["triage"] = rows_t

# ---------------------------------------------------------------- 2. RouteLLM-style
pw = np.zeros(N)
for f in FOLDS:
    tr, te = np.array(f["train"]), np.array(f["held"])
    m = obs[tr, CHEAP]
    pw[te] = lr().fit(X[tr][m], Y[tr][m, CHEAP]).predict_proba(X[te])[:, 1]
rows_r = []
for t in np.round(np.arange(0.0, 1.01, 0.05), 2):
    a = np.where(pw >= t, CHEAP, REF)
    s = score(a)
    rows_r.append({"threshold": float(t), **s, "margin": s["repairs"] - frontier(s["pflops"])})
results["routellm"] = rows_r

# ---------------------------------------------------------------- 3. FrugalGPT-style cascade
PA = np.zeros((N, 27))
for f in FOLDS:
    tr, te = np.array(f["train"]), np.array(f["held"])
    for j in range(27):
        m = obs[tr, j]
        if m.sum() < 20 or len(np.unique(Y[tr][m, j])) < 2:
            PA[te, j] = Y[tr][m, j].mean() if m.any() else 0.0
            continue
        PA[te, j] = lr().fit(X[tr][m], Y[tr][m, j]).predict_proba(X[te])[:, 1]
order = list(np.argsort(cost))
rows_f = []
for t in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.70, 1.01):
    rep, tot = 0.0, np.zeros(N)
    for i in range(N):
        paid, got = 0.0, 0.0
        for j in order:
            if not obs[i, j]:
                continue
            paid += C[i, j]
            if PA[i, j] >= t or j == order[-1]:
                got = Y[i, j]
                break
        rep += got
        tot[i] = paid
    c = tot + charge
    rows_f.append({"threshold": t, "repairs": rep, "pflops": float(c.mean()),
                   "declines": 0, "unknown": 0,
                   "margin": rep - frontier(float(c.mean()))})
results["frugalgpt"] = rows_f

# ---------------------------------------------------------------- 4. IRT-Router-style
# A faithful item-response form: ONE shared trunk maps the bug to a low-dimensional ability
# vector and each configuration owns a skill vector, so information is pooled across
# configurations exactly as an IRT does. An earlier attempt used 27 independent logistic
# heads; that scored 190 repairs at lambda=0 against this model's 230, so it was underfitting
# rather than genuinely weak and would have been a straw man. This is the stronger version.
class _IRT(nn.Module):
    def __init__(self, nf, dim=16):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(nf, 64), nn.ReLU(), nn.Dropout(0.2),
                                   nn.Linear(64, dim), nn.Tanh())
        self.theta = nn.Parameter(torch.randn(27, dim) * 0.05)
        self.mu = nn.Parameter(torch.zeros(27))

    def forward(self, x):
        return self.trunk(x) @ self.theta.T + self.mu


def _norm(a, b):
    med = np.nanmedian(np.where(np.isfinite(a), a, np.nan), 0)
    med = np.where(np.isfinite(med), med, 0)
    fill = np.where(np.isfinite(a), a, med)
    mu, sd = fill.mean(0), np.maximum(fill.std(0), 1e-6)

    def g(z):
        return np.clip((np.where(np.isfinite(z), z, med) - mu) / sd, -8, 8).astype(np.float32)

    return g(a), g(b)


PI = np.zeros((N, 27))
for f in FOLDS:
    tr, te = np.array(f["train"]), np.array(f["held"])
    A, B = _norm(X[tr], X[te])
    torch.manual_seed(220922)
    m = _IRT(A.shape[1])
    pr = np.clip([Y[tr][obs[tr, j], j].mean() if obs[tr, j].any() else 0.5 for j in range(27)],
                 1e-3, 1 - 1e-3)
    with torch.no_grad():
        m.mu.copy_(torch.tensor(np.log(pr / (1 - pr)), dtype=torch.float32))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-2)
    xt, yt = torch.tensor(A), torch.tensor(Y[tr], dtype=torch.float32)
    wt = torch.tensor(obs[tr].astype(np.float32))
    for _ in range(300):
        opt.zero_grad()
        nn.functional.binary_cross_entropy_with_logits(
            m(xt), yt, weight=wt, reduction="sum").div(wt.sum()).backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        PI[te] = torch.sigmoid(m(torch.tensor(B))).numpy()

rows_i = []
for lam in (0.0, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.004, 0.005, 0.0075, 0.01,
            0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12, 0.16):
    # IRT-Router always selects a model; it has no abstain action, so we do not give it one.
    a = (PI - lam * cost[None, :]).argmax(1)
    s = score(a)
    rows_i.append({"lambda": lam, **s, "margin": s["repairs"] - frontier(s["pflops"])})
results["irtrouter"] = rows_i

summary = {"reference": {"cell": cells[REF], "repairs": REFR, "pflops": REFC},
           "cheapest_cell": cells[CHEAP], "n_bugs": N, "methods": results}
OUT.write_text(json.dumps(summary, indent=1))

print(f"reference {cells[REF]}: {REFR:.0f} repairs at {REFC:.4f} PFLOPs/bug")
print(f"cheapest configuration (RouteLLM weak arm): {cells[CHEAP]} at {cost[CHEAP]:.4f}\n")
NAME = {"triage": "Triage-style (static -> model tier)",
        "routellm": "RouteLLM-style (weak/strong)",
        "frugalgpt": "FrugalGPT-style cascade",
        "irtrouter": "IRT-Router-style (skill vectors, pooled mean cost)"}
for k, rows in results.items():
    aff = [r for r in rows if r["pflops"] <= REFC + 1e-9]
    best = max(aff, key=lambda r: (r["repairs"], -r["pflops"])) if aff else None
    bm = max(rows, key=lambda r: r["margin"])
    print(f"{NAME[k]}")
    if best:
        print(f"   best within the reference budget : {best['repairs']:.0f} repairs at "
              f"{best['pflops']:.4f} ({100*(REFC-best['pflops'])/REFC:+.2f}%), "
              f"margin {best['margin']:+.2f}")
    print(f"   best margin over the frontier    : {bm['repairs']:.0f} repairs at "
          f"{bm['pflops']:.4f}, margin {bm['margin']:+.2f}\n")
print(f"wrote {OUT.relative_to(HERE.parents[2])}")
