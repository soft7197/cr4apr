"""Practical features and three losses for conditional, budget-aware MIRT."""

from __future__ import annotations

import copy
import os

import numpy as np
import torch
from torch.nn import functional as F
from sources.previous_model import (
    ConditionalMIRT,
    Costs,
    norm_apply,
    norm_fit,
    objective,
    reference,
    stable_scores,
)

torch.set_num_threads(1)
CANDIDATES = tuple(
    (v, loss)
    for v in ("grounded64", "wide160")
    for loss in ("decision", "contrast", "cheap_success")
)
# M56: the earlier winner sat at lambda 0.04 with the next grid points at 0.02 and 0.08, so
# the operating point was located to within a factor of two. Refined around it and extended
# upward; the search-aware null prices the extra search.
LAMBDAS = (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06,
           0.08, 0.10, 0.12, 0.16, 0.24, 0.32)
RULES = (
    [("utility", w, 0.0) for w in LAMBDAS]
    + [("near", e, t) for e in (0.005, 0.01, 0.02, 0.04, 0.08) for t in (0.0, 0.1, 0.2)]
    + [("ratio", g, t) for g in (0.05, 0.1, 0.2) for t in (0.0, 0.1, 0.2)]
    + [("protected", w, a) for w in (0.001, 0.005, 0.01, 0.02) for a in (1.5, 2.0)]
)


def project(semantic):
    """Fixed random map: independent of all features, labels and repositories."""
    rng = np.random.default_rng(220922)
    r = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), (semantic.shape[1], 128))
    return semantic @ r / np.sqrt(semantic.shape[1])


def correlations(x, target, mask):
    x = x[mask] - x[mask].mean(0) if mask.any() else np.zeros((1, x.shape[1]))
    t = target[mask] - target[mask].mean() if mask.any() else np.zeros(1)
    return np.abs(x.T @ t) / np.maximum(np.sqrt((x * x).sum(0) * (t * t).sum()), 1e-8)


class Features:
    def fit(self, scalar, semantic, y, known, repo):
        self.scalar_norm = norm_fit(scalar)
        z = norm_apply(scalar, self.scalar_norm)
        affinity = stable_scores(z, y, known, repo, reference(y, known))
        complete = known.all(1)
        difficulty = correlations(z, y.max(1), complete)
        # Half the slots preserve general difficulty; half preserve tool affinity.
        first = np.argsort(-affinity, kind="stable")[:16].tolist()
        second = [
            int(j) for j in np.argsort(-difficulty, kind="stable") if j not in first
        ][:16]
        self.selected = np.asarray(first + second)
        self.affinity, self.difficulty = affinity, difficulty
        self.text_norm = norm_fit(semantic)
        return self

    def transform(self, scalar, semantic):
        z = norm_apply(scalar, self.scalar_norm)[:, self.selected]
        h = norm_apply(semantic, self.text_norm)
        return {
            "grounded64": np.column_stack((z, h[:, :32])),
            "wide160": np.column_stack((z, h)),
        }

    def state(self):
        return vars(self)


# M65: the decision loss and the early-stopping criterion below hardcoded a cost weight of
# 0.005 while the deployed policy runs at 0.04, so the network was trained and selected for an
# operating point eight times cheaper than the one it is used at. TRAIN_LAMBDA makes it match.
TRAIN_LAMBDA = float(os.environ.get("M65_TRAIN_LAMBDA", "0.005"))


def loss_value(model, x, y, known, cost, cost_hat, present, kind, balanced=False):
    base, detail = objective(model, x, y, known, balanced)
    out = model(x)
    p = out["p"].clamp(1e-6, 1 - 1e-6)
    complete = known.bool().all(1) & present.bool().all(1)
    logits = torch.logit(p)
    positive = (y > 0.5) & known.bool() & present.bool()
    negative = (y < 0.5) & known.bool() & present.bool()
    if kind == "decision":
        zero = torch.zeros((len(y), 1))
        u = torch.cat((p - TRAIN_LAMBDA * cost_hat, zero), 1)
        truth = torch.cat((y - TRAIN_LAMBDA * cost, zero), 1)
        task = (truth.max(1).values - (F.softmax(u / 0.05, 1) * truth).sum(1))[
            complete
        ].mean()
        total = task + 0.25 * base
    elif kind == "contrast":
        pair = positive[:, :, None] & negative[:, None, :]
        margin = logits[:, :, None] - logits[:, None, :]
        # Average inside each bug first; many valid tools do not give a bug extra weight.
        mass = pair.sum((1, 2))
        per_bug = (F.softplus(-margin) * pair).sum((1, 2)) / mass.clamp_min(1)
        task = per_bug[mass > 0].mean()
        total = task + 0.5 * base
    else:
        # Multiple repairs remain positive; smaller costs receive more target mass.
        weights = positive.float() / (cost + 0.25).clamp_min(0.25)
        abstain = (complete & ~positive.any(1)).float()[:, None]
        weights = torch.cat((weights, abstain), 1)
        eligible = positive.any(1) | complete
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)
        choice_logits = torch.cat((logits, torch.zeros((len(y), 1))), 1)
        choice_logits[:, :27] = choice_logits[:, :27].masked_fill(
            ~known.bool() | ~present.bool(), -1e4
        )
        task = -(weights * F.log_softmax(choice_logits, 1)).sum(1)[eligible].mean()
        total = task + 0.5 * base
    # Report comparable prediction loss and deployable decision loss for every model.
    u = p - TRAIN_LAMBDA * cost_hat
    a = u.argmax(1)
    active = u.max(1).values > 0
    realized = (y - TRAIN_LAMBDA * cost).gather(1, a[:, None]).squeeze(1) * active
    optimal = (y - TRAIN_LAMBDA * cost).max(1).values.clamp_min(0)
    hard = (optimal - realized)[complete].mean()
    return total, {
        **detail,
        "total": float(total.detach()),
        "task": float(task.detach()),
        "decision_regret": float(hard.detach()),
    }


def fit(
    x,
    y,
    known,
    c,
    present,
    kind,
    *,
    ref=None,
    xv=None,
    yv=None,
    kv=None,
    cv=None,
    pv=None,
    epochs=80,
    seed=220922,
):
    torch.manual_seed(seed)
    # M56: the reference cell is fixed by the FROZEN seed-1 target and passed in, so graded
    # training labels cannot quietly move it and desynchronise training from scoring.
    model = ConditionalMIRT(
        x.shape[1], 64, reference(y, known) if ref is None else int(ref), y, known, 0.5
    )
    cm = Costs().fit(x, y, known, c, present)
    args = [
        torch.as_tensor(v, dtype=torch.float32)
        for v in (x, y, known, c, cm.predict(x, np.zeros_like(y))[0], present)
    ]
    val = None
    if xv is not None:
        val = [
            torch.as_tensor(v, dtype=torch.float32)
            for v in (xv, yv, kv, cv, cm.predict(xv, np.zeros_like(yv))[0], pv)
        ]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    history, best_state, best_score, selected, stale = [], None, float("inf"), 10, 0
    for epoch in range(epochs + 1):
        if epoch % 10 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                item = {"epoch": epoch, "train": loss_value(model, *args, kind)[1]}
                if val is not None:
                    item["validation"] = loss_value(model, *val, kind)[1]
                    score = item["validation"]["decision_regret"]
                    if epoch >= 10 and score < best_score - 1e-5:
                        best_score, selected, stale = score, epoch, 0
                        best_state = copy.deepcopy(model.state_dict())
                    elif epoch >= 10:
                        stale += 1
            history.append(item)
            if val is not None and stale >= 3:
                break
        if epoch == epochs:
            break
        model.train()
        optimizer.zero_grad()
        loss_value(model, *args, kind, balanced=True)[0].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    if val is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, cm, history, selected if val is not None else epochs


def predict(model, x):
    with torch.no_grad():
        o = model(torch.as_tensor(x, dtype=torch.float32))
    return {k: o[k].numpy() for k in ("p", "gain", "loss", "pref")}


def route(p, cost, gain, loss, pref, refs, rule):
    name, weight, penalty = rule
    if name == "utility":
        value = p - weight * cost
        a = value.argmax(1)
        return np.where(value.max(1) > 0, a, -1)
    if name == "near":
        allowed = p >= p.max(1, keepdims=True) - weight
        a = np.where(allowed, cost, np.inf).argmin(1)
        return np.where(p.max(1) > penalty, a, -1)
    if name == "ratio":
        a = (p / (1 + cost) ** weight).argmax(1)
        return np.where(p.max(1) > penalty, a, -1)
    # Expected repair gains and losses relative to the training-selected reference.
    rows = np.arange(len(p))
    improvement = (
        (1 - pref) * gain
        - penalty * pref * loss
        - weight * (cost - cost[rows, refs][:, None])
    )
    improvement[rows, refs] = 0
    return improvement.argmax(1)


# ---------------------------------------------------------------------------
# M56: a RANK-based decline gate.
#
# WHY THE ABSOLUTE THRESHOLD FAILED (measured in M55, probe_decline_20260924). tau was fitted
# on training rows and carried to held-out bugs. But the model's predictions shift between
# repositories: on held-out bugs the best-cell probability never fell below 0.29 while the
# thresholds training chose sat at 0.04-0.46, so the gate fired on exactly zero bugs in every
# arm and every fold. The model is miscalibrated across repositories -- it has no low tail on
# a repository it has not seen -- while 49% of bugs are repaired by nothing at all.
#
# A RANK is immune to that shift. "Decline the least promising 15% of this batch" needs only
# the ORDER of the predictions to be better than chance, and never their absolute level.
# Ordering is the one thing the model does measurably better than a coin flip.
#
# DEPLOYMENT ASSUMPTION, stated because it is a real one: this is a batch setting -- a set of
# bugs and a compute budget to spend across them. That is the same assumption the feature-free
# blend comparator makes when it runs one configuration on a fraction of the bugs, so the two
# are matched. It is not a per-bug online rule.
FRACTIONS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50)


def apply_gate_rank(a, p, fraction):
    """Decline the `fraction` of this batch whose chosen attempt looks least promising."""
    if fraction <= 0:
        return a
    rows = np.arange(len(a))
    score = np.where(a >= 0, p[rows, a.clip(min=0)], -np.inf)
    k = int(np.floor(fraction * len(a)))
    if k <= 0:
        return a
    drop = np.argsort(score, kind="stable")[:k]
    out = a.copy()
    out[drop] = -1
    return out
