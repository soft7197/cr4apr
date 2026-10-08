"""Improve cost prediction while preserving the original MIRT probability model."""

import os

import numpy as np
from scipy import sparse
from sklearn.ensemble import ExtraTreesRegressor
from sources.previous_model import (
    Features as OriginalFeatures,
    Costs,
    fit as original_fit,
    predict as original_predict,
)
from model import RULES as OLD_RULES, route as old_route

CANDIDATES = (("cost233", "decision"),)
RULES = OLD_RULES + [
    ("kappa", k, 0.0) for k in [i / 20 for i in range(1, 20)] + [0.99, 1.0]
]


class Features:
    def fit(self, scalar, semantic, y, known, repo):
        self.old = OriginalFeatures().fit(
            scalar[:, :78], sparse.csr_matrix(semantic), y, known, repo
        )
        self.selected = self.old.selected
        return self

    def transform(self, scalar, semantic):
        old = self.old.transform(scalar[:, :78], sparse.csr_matrix(semantic))["wide80"]
        return {"cost233": np.column_stack((old, scalar))}

    def state(self):
        return self.old.state()


class CostsImproved:
    def fit(self, x, y, k, c, p, repeats):
        self.old = Costs().fit(x[:, :80], y, k, c, p)
        self.scale = float(self.old.mean.max())
        self.forests = []
        for repeated in (False, True):
            xx = [x]
            cc = [c]
            pp = [p]
            if repeated:
                for seed in range(2):
                    # Missing repeats contribute no pseudo cost observation;
                    # include rows with at least one actual run only.
                    take = repeats["present"][seed].any(1)
                    xx.append(x[take])
                    cc.append(repeats["C"][seed, take])
                    pp.append(repeats["present"][seed, take])
            xx = np.concatenate(xx)
            cc = np.concatenate(cc)
            pp = np.concatenate(pp)
            mean = (cc * pp).sum(0) / np.maximum(pp.sum(0), 1)
            # The trees see only training rows; unknown outcome still has a real cost.
            tree = ExtraTreesRegressor(
                n_estimators=64,
                max_depth=5,
                min_samples_leaf=10,
                max_features=0.7,
                n_jobs=1,
                random_state=220922,
            )
            tree.fit(np.nan_to_num(xx), np.where(pp, cc, mean))
            self.forests.append((tree, mean))
        return self

    def predict(self, x, p):
        costs = [
            np.maximum(0.02, 0.75 * t.predict(np.nan_to_num(x)) + 0.25 * mean)
            for t, mean in self.forests
        ]
        costs.append(0.5 * costs[1] + 0.5 * self.old.predict(x[:, :80], p)[1])
        return np.stack(costs)

    def state(self):
        return vars(self)


# M65: this weight is the cost coefficient inside the DECISION objective and inside the
# early-stopping criterion. It was fixed at 0.005 while the deployed policy runs at 0.04, so
# the network was trained and its epoch chosen for an operating point eight times cheaper than
# the one it is used at.
TRAIN_LAMBDA = float(os.environ.get("M65_TRAIN_LAMBDA", "0.005"))


def fit(x, y, k, c, p, kind, *, repeats, **kwargs):
    if kwargs.get("xv") is not None:
        kwargs["xv"] = kwargs["xv"][:, :80]
    model, h, epoch = original_fit(x[:, :80], y, k, 64, TRAIN_LAMBDA, c=c, present=p, **kwargs)
    cm = CostsImproved().fit(x, y, k, c, p, repeats)
    return model, cm, h, epoch


def predict(m, x):
    return original_predict(m, x[:, :80])


def route(p, c, g, losses, pr, refs, rule, scale=None):
    if rule[0] == "kappa":
        assert scale is not None
        k = rule[1]
        u = k * p - (1 - k) * c / np.asarray(scale)[:, None]
        return np.where(u.max(1) > 0, u.argmax(1), -1)
    return old_route(p, c, g, losses, pr, refs, rule)
