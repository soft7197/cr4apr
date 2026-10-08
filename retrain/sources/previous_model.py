"""Observable-feature, conditional MLP/MIRT. No experiment data loaded here."""

from __future__ import annotations

import copy
import os
import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
VIEWS = ("compact32", "wide80", "stable48")
ALPHAS = (0.005, 0.02)  # training cost weights; balancing fixed at .5
CANDIDATES = tuple((view, alpha) for view in VIEWS for alpha in ALPHAS)
COST_KINDS = ("ridge", "conditional")
LAMBDAS = (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.04, 0.08, 0.16)


def reference(y, known):
    return int(np.argmax((y * known).sum(0) / np.maximum(known.sum(0), 1)))


def norm_fit(x):
    med = np.array([np.median(c[np.isfinite(c)]) if np.isfinite(c).any() else 0 for c in x.T])
    filled = np.where(np.isfinite(x), x, med)
    return {"median": med, "mean": filled.mean(0), "scale": np.maximum(filled.std(0), 1e-6)}


def norm_apply(x, state):
    filled = np.where(np.isfinite(x), x, state["median"])
    return np.clip((filled - state["mean"]) / state["scale"], -8, 8).astype(np.float32)


def stable_scores(x, y, known, repo, ref):
    """Direction agreement of correlations inside repositories, never between them."""
    scores = np.zeros(x.shape[1])
    for cell in range(y.shape[1]):
        if cell == ref:
            continue
        correlations = []
        for r in sorted(set(repo)):
            m = (repo == r) & known[:, cell] & known[:, ref]
            if m.sum() < 8:
                continue
            target = y[m, cell] - y[m, ref]
            target = target - target.mean()
            if target @ target < 1e-8:
                continue
            z = x[m] - x[m].mean(0)
            den = np.sqrt((z * z).sum(0) * (target @ target))
            correlations.append((z.T @ target) / np.maximum(den, 1e-8))
        if len(correlations) >= 2:
            a = np.stack(correlations)
            # A column varying only across repositories scores zero by construction.
            scores += np.abs(a.mean(0)) * np.abs(np.sign(a).mean(0))
    return scores


def semantic_stable_scores(x, y, known, repo, ref):
    parts = []
    complete = known.all(1)
    for r in sorted(set(repo)):
        m = (repo == r) & complete
        if m.sum() < 8:
            continue
        z = x[m] - x[m].mean(0)
        target = y[m] - y[m, ref][:, None]
        target = target - target.mean(0)
        den = np.sqrt((z*z).sum(0)[:, None] * (target*target).sum(0)[None, :])
        parts.append((z.T @ target) / np.maximum(den, 1e-8))
    if len(parts) < 2:
        return np.zeros(x.shape[1])
    a = np.stack(parts)
    return (np.abs(a.mean(0)) * np.abs(np.sign(a).mean(0))).sum(1)


class Features:
    def fit(self, scalar, hashed, y, known, repo):
        self.scalar_norm = norm_fit(scalar)
        x = norm_apply(scalar, self.scalar_norm)
        self.scores = stable_scores(x, y, known, repo, reference(y, known))
        self.selected = np.argsort(-self.scores, kind="stable")[:16]
        self.svd = TruncatedSVD(n_components=64, n_iter=3, random_state=1509)
        h = self.svd.fit_transform(hashed)
        self.text_norm = norm_fit(h)
        raw = hashed.toarray()
        self.semantic_norm = norm_fit(raw)
        values = norm_apply(raw, self.semantic_norm)
        self.semantic_scores = semantic_stable_scores(values, y, known, repo, reference(y, known))
        self.semantic_selected = np.argsort(-self.semantic_scores, kind="stable")[:32]
        return self

    def state(self):
        return {"scalar_norm": self.scalar_norm, "scores": self.scores,
                "selected": self.selected, "components": self.svd.components_,
                "text_norm": self.text_norm, "semantic_norm": self.semantic_norm,
                "semantic_selected": self.semantic_selected, "semantic_scores": self.semantic_scores}

    def transform(self, scalar, hashed):
        return transform(self.state(), scalar, hashed)


def transform(state, scalar, hashed):
    x = norm_apply(scalar, state["scalar_norm"])[:, state["selected"]]
    h = norm_apply(hashed @ state["components"].T, state["text_norm"])
    raw = norm_apply(hashed.toarray(), state["semantic_norm"])[:, state["semantic_selected"]]
    return {"compact32": np.column_stack((x, h[:, :16])).astype(np.float32),
            "wide80": np.column_stack((x, h)).astype(np.float32),
            "stable48": np.column_stack((x, raw)).astype(np.float32)}


def conditional_targets(y, known, ref):
    """M56: `known` may now be a float seed-count weight in [0, 1] rather than a boolean, and
    `y` a graded success rate rather than 0/1. Bitwise AND is replaced by multiplication,
    which is identical when both are boolean, and the reference split is taken at the
    majority instead of by equality so a graded reference label lands in exactly one bucket.
    """
    known = np.asarray(known, dtype=np.float32)
    pair = known * known[:, [ref]]
    pair[:, ref] = 0.0
    refwin = (np.asarray(y)[:, [ref]] > 0.5).astype(np.float32)
    masks = np.stack((pair * (1.0 - refwin), pair * refwin), axis=1)
    target = np.stack((y, 1 - y), axis=1)
    return target, masks


def logit(p):
    p = np.clip(p, 0.005, 0.995)
    return np.log(p / (1 - p))


class ConditionalMIRT(nn.Module):
    def __init__(self, n_features, dimension, ref, y=None, known=None, alpha=0.0):
        super().__init__()
        self.ref = int(ref)
        self.dimension = dimension
        # M66: architecture made configurable so the shipped 80->64->64 trunk can be compared
        # against wider, deeper and narrower alternatives. Defaults reproduce the shipped model.
        _w = int(os.environ.get("M66_WIDTH", "64"))
        _d = int(os.environ.get("M66_DEPTH", "2"))
        _dr = float(os.environ.get("M66_DROPOUT", "0.2"))
        _act = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}[
            os.environ.get("M66_ACT", "relu")]
        layers = [nn.Linear(n_features, _w), _act(), nn.Dropout(_dr)]
        for _ in range(_d - 2):
            layers += [nn.Linear(_w, _w), _act(), nn.Dropout(_dr)]
        layers += [nn.Linear(_w, dimension), nn.Tanh()]
        self.trunk = nn.Sequential(*layers)
        self.skill = nn.Parameter(torch.randn(2, 9, dimension) * 0.03)
        self.budget = nn.Parameter(torch.randn(2, 27, dimension) * 0.01)
        self.mu = nn.Parameter(torch.zeros(2, 27))
        self.ref_head = nn.Linear(dimension, 1)
        nn.init.zeros_(self.ref_head.weight)
        self.register_buffer("nonref", torch.arange(27) != ref)
        self.register_buffer("pos_weight", torch.ones(2, 27))
        if y is not None:
            t, m = conditional_targets(y, known, ref)
            positives = (t * m).sum(0)
            totals = m.sum(0)
            priors = (positives + 0.5) / (totals + 1)
            weights = np.clip((totals - positives + 2) / (positives + 2), 0.05, 20) ** alpha
            ref_rate = ((y[:, ref] * known[:, ref]).sum() + 0.5) / (known[:, ref].sum() + 1)
            with torch.no_grad():
                self.mu.copy_(torch.as_tensor(logit(priors), dtype=torch.float32))
                self.pos_weight.copy_(torch.as_tensor(weights, dtype=torch.float32))
                self.ref_head.bias.fill_(float(logit(ref_rate)))

    def forward(self, x):
        ability = self.trunk(x)
        skills = self.skill.repeat_interleave(3, dim=1) + self.budget
        logits = self.mu + torch.einsum("nd,kcd->nkc", ability, skills)
        probs = logits.sigmoid()
        gain = probs[:, 0] * self.nonref
        loss = probs[:, 1] * self.nonref
        pref = self.ref_head(ability).sigmoid()
        p = pref * (1 - loss) + (1 - pref) * gain
        return {"p": p, "pref": pref, "gain": gain, "loss": loss, "logits": logits}


def masked_mean(v, m):
    return (v * m).sum() / m.sum().clamp_min(1)


def objective(model, x, y, known, balanced):
    out = model(x)
    pair = known * known[:, [model.ref]] * model.nonref
    masks = torch.stack((pair * (1 - y[:, [model.ref]]), pair * y[:, [model.ref]]), dim=1)
    targets = torch.stack((y, 1 - y), dim=1)
    natural = F.binary_cross_entropy_with_logits(out["logits"], targets, reduction="none")
    if balanced:
        # Weighted CE learns tilted odds. Adding log(weight) only in its training
        # logits keeps the forward probabilities in the original probability scale.
        terms = F.binary_cross_entropy_with_logits(
            out["logits"] + model.pos_weight.log(), targets,
            pos_weight=model.pos_weight, reduction="none")
        mass = masks * (1 + targets * (model.pos_weight - 1))
        cond = sum((terms[:, b] * masks[:, b]).sum() / mass[:, b].sum().clamp_min(1)
                   for b in range(2)) / 2
    else:
        cond = sum(masked_mean(natural[:, b], masks[:, b]) for b in range(2)) / 2
    bce = masked_mean(F.binary_cross_entropy(out["p"].clamp(1e-6, 1 - 1e-6), y, reduction="none"), known)
    ref_bce = masked_mean(F.binary_cross_entropy(out["pref"].squeeze(1), y[:, model.ref], reduction="none"), known[:, model.ref])
    total = cond + 0.25 * bce + 0.25 * ref_bce + 0.01 * model.budget.square().mean()
    return total, {"total": float(total.detach()), "conditional": float(cond.detach()),
                   "probability_bce": float(bce.detach()), "reference_bce": float(ref_bce.detach())}


def decision_objective(model, x, y, known, c, cost_hat, present, weight, balanced):
    base, details = objective(model, x, y, known, balanced)
    p = model(x)["p"]
    complete = (known > 0).all(1) & (present > 0).all(1)
    assert complete.any(), "No complete rows for decision supervision"
    zero = torch.zeros((len(y), 1), dtype=y.dtype)
    predicted = torch.cat((p - weight * cost_hat, zero), dim=1)
    truth = torch.cat((y - weight * c, zero), dim=1)
    distribution = (predicted / 0.05).softmax(1)
    best = truth.max(1).values
    regret = (best - (distribution * truth).sum(1))[complete].mean()
    chosen = torch.where(predicted[:, :-1].max(1).values > 0,
                         predicted[:, :-1].argmax(1), 27)
    realized = truth.gather(1, chosen[:, None]).squeeze(1)
    hard_regret = (best - realized)[complete].mean()
    total = regret + 0.25 * base
    return total, {**details, "total": float(total.detach()),
                   "expected_regret": float(regret.detach()),
                   "decision_regret": float(hard_regret.detach())}


def fit(x, y, known, dimension, alpha, *, c, present, xv=None, yv=None, kv=None, cv=None, pv=None, epochs=100, seed=1509):
    torch.manual_seed(seed)
    model = ConditionalMIRT(x.shape[1], dimension, reference(y, known), y, known, 0.5)
    tensors = [torch.as_tensor(a, dtype=torch.float32) for a in (x, y, known)]
    validation = None if xv is None else [torch.as_tensor(a, dtype=torch.float32) for a in (xv, yv, kv)]
    cost = Costs().fit(x, y, known, c, present)
    dummy = np.zeros_like(y)
    train_cost = cost.predict(x, dummy)[0]
    tensors += [torch.as_tensor(a, dtype=torch.float32) for a in (c, train_cost, present)]
    if validation is not None:
        val_cost = cost.predict(xv, np.zeros_like(yv))[0]
        validation += [torch.as_tensor(a, dtype=torch.float32) for a in (cv, val_cost, pv)]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    history, best_state = [], None
    best, selected, stale = float("inf"), 10, 0
    for epoch in range(epochs + 1):
        if epoch % 10 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                item = {"epoch": epoch, "train": decision_objective(model, *tensors, alpha, False)[1]}
                if validation is not None:
                    item["validation"] = decision_objective(model, *validation, alpha, False)[1]
                    score = item["validation"]["decision_regret"]
                    if epoch >= 10 and score < best - 1e-5:
                        best, selected, stale = score, epoch, 0
                        best_state = copy.deepcopy(model.state_dict())
                    elif epoch >= 10:
                        stale += 1
            history.append(item)
            if validation is not None and stale >= 3:
                break
        if epoch == epochs:
            break
        model.train()
        optimizer.zero_grad()
        loss, _ = decision_objective(model, *tensors, alpha, True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
    if validation is not None:
        assert best_state is not None
        model.load_state_dict(best_state)
    model.eval()
    return model, history, selected if validation is not None else epochs


def predict(model, x):
    with torch.no_grad():
        return {k: v.numpy() for k, v in model(torch.as_tensor(x, dtype=torch.float32)).items()}


class Costs:
    def fit(self, x, y, known, c, present):
        self.mean = (c * present).sum(0) / np.maximum(present.sum(0), 1)
        self.ridge = Ridge(alpha=100).fit(x, np.where(present, c, self.mean))
        self.conditional = []
        for outcome in (0, 1):
            # M56: y may now be a graded 3-seed rate in [0, 1] rather than 0/1, so the
            # success/failure buckets are split at the majority instead of by equality.
            # With binary y this is identical to the original `y == outcome`.
            mask = (known > 0) & present & ((y > 0.5) == bool(outcome))
            self.conditional.append(((c * mask).sum(0) + 5 * self.mean) / (mask.sum(0) + 5))
        return self

    def state(self):
        return {"mean": self.mean, "coef": self.ridge.coef_,
                "intercept": self.ridge.intercept_, "conditional": np.stack(self.conditional)}

    def predict(self, x, p):
        return cost_predict(self.state(), x, p)


def cost_predict(s, x, p):
    ridge = np.maximum(0.02, 0.5 * s["mean"] + 0.5 * (x @ s["coef"].T + s["intercept"]))
    conditional = np.maximum(0.02, (1 - p) * s["conditional"][0] + p * s["conditional"][1])
    return np.stack((ridge, conditional))


def route(p, cost, weight):
    utility = p - weight * cost
    action = utility.argmax(1)
    return np.where(utility[np.arange(len(action)), action] > 0, action, -1)
