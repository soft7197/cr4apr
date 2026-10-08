"""Keep the original semantic view; augment features and training observations."""

import numpy as np
from scipy import sparse
from model import Features as GroundingFeatures, fit as new_fit
from sources.previous_model import Features as OriginalFeatures, Costs, fit as old_fit

CANDIDATES = tuple(
    (v, loss)
    for v in ("old80", "augmented112")
    for loss in ("seed1_decision", "repeat_decision", "repeat_cheap")
)


class Features:
    def fit(self, scalar, semantic, y, known, repo):
        self.old = OriginalFeatures().fit(
            scalar[:, :78], sparse.csr_matrix(semantic), y, known, repo
        )
        self.extra = GroundingFeatures().fit(
            scalar[:, 78:], semantic[:, :1], y, known, repo
        )
        self.selected = self.extra.selected
        return self

    def transform(self, scalar, semantic):
        old = self.old.transform(scalar[:, :78], sparse.csr_matrix(semantic))["wide80"]
        extra = self.extra.transform(scalar[:, 78:], semantic[:, :1])["grounded64"][
            :, :32
        ]
        return {"old80": old, "augmented112": np.column_stack((old, extra))}

    def state(self):
        return {"original": self.old.state(), "grounding": self.extra.state()}


def repeat_rows(d, rows):
    return {k: d["repeat_" + k][:, rows].copy() for k in ("Y", "C", "known", "present")}


def expand(x, y, k, c, p, repeats):
    xx = [x]
    yy = [y]
    kk = [k]
    cc = [c]
    pp = [p]
    for seed in range(2):
        # No repeats exist for the newly added cohort. Duplicate its single label
        # rather than reducing its training weight to one third of other bugs.
        no_run = ~repeats["present"][seed].any(1)
        a, b, mask, exists = [
            repeats[name][seed].copy() for name in ("Y", "C", "known", "present")
        ]
        a[no_run] = y[no_run]
        b[no_run] = c[no_run]
        mask[no_run] = k[no_run]
        exists[no_run] = p[no_run]
        xx.append(x)
        yy.append(a)
        kk.append(mask)
        cc.append(b)
        pp.append(exists)
    return tuple(np.concatenate(v) for v in (xx, yy, kk, cc, pp))


def fit(x, y, known, c, present, kind, *, repeats=None, **kw):
    if kind.startswith("repeat"):
        x, y, known, c, present = expand(x, y, known, c, present, repeats)
    if kind.endswith("decision"):
        m, h, e = old_fit(x, y, known, 64, 0.005, c=c, present=present, **kw)
        cm = Costs().fit(x, y, known, c, present)
        return m, cm, h, e
    return new_fit(x, y, known, c, present, "cheap_success", **kw)
