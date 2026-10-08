"""Build 3-seed TRAINING signals while leaving the evaluation target frozen.

THE POINT. The scoring target stays exactly what router_improvement_20260921 used: seed-1
single-submission outcomes and seed-1 costs, untouched, so any change in the result is the
method and not the target moving. What changes is what the model LEARNS FROM.

WHY THIS SHOULD HELP, in plain terms. A single seed is a bathroom scale that reads
differently each time you stand on it. Within a configuration, two runs of the same
(bug, configuration) agree about two thirds of the time (weighted kappa 0.680). Averaging the
seeds we have gives a steadier reading: by Spearman-Brown, three equally noisy readings lift
reliability from 0.680 to about 0.865, which cuts the attenuation of any learned relationship
by roughly a sixth. The model is currently being taught with a noisy ruler.

FOUR OUTPUTS, all training-only:
  Ytr   graded success rate over the seeds that have a verdict, in [0, 1]
  Wtr   how many seeds that rate is based on -- a cell measured 3 times should pull harder on
        the loss than one measured once
  Ctr   mean cost over the seeds with a verdict; the Lagrangian rule argmax(p - lambda*c) is
        only as good as its cost estimate, and one seed is a noisy one
  Rel   per-cell agreement across seeds: 1.0 when every seed agreed, lower when they split.
        Used to break ties towards configurations that work RELIABLY rather than luckily,
        which is what turns a repair count of 263 into 263 without 12 gains cancelling 12
        losses.

The 110 Pro bugs have no repeat runs, so they keep their seed-1 label with weight 1. That is
stated rather than hidden: graded labels cover the 623 dev bugs only.

Run: .venv/bin/python reports/v2/seed3_router_20260924/prepare_seed3.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main() -> None:
    d = dict(np.load(HERE / "inputs/data.npz", allow_pickle=True))
    r = dict(np.load(HERE / "inputs/repeats.npz", allow_pickle=True))
    assert np.array_equal(d["bugs"], r["bugs"]) and np.array_equal(d["cells"], r["cells"])

    ok1 = d["known"] & d["present"]                      # seed 1, the frozen target
    ok23 = r["known"] & r["present"]                     # seeds 2 and 3
    nseed = ok1.astype(np.float32) + ok23.sum(0)

    # Graded success rate over whatever seeds exist for that cell.
    hits = d["Y"] * ok1 + (r["Y"] * ok23).sum(0)
    Ytr = np.where(nseed > 0, hits / np.maximum(nseed, 1), 0.0).astype(np.float32)

    # Mean cost over the seeds with a verdict. Falls back to seed 1 where repeats are absent.
    csum = d["C"] * ok1 + (r["C"] * ok23).sum(0)
    Ctr = np.where(nseed > 0, csum / np.maximum(nseed, 1), d["C"]).astype(np.float32)

    # Agreement across seeds: 1.0 when unanimous, 0.5 at a dead split. Cells with one seed
    # get 1.0, which is the honest neutral -- we have no evidence of instability.
    Rel = np.where(nseed > 1, np.maximum(Ytr, 1 - Ytr), 1.0).astype(np.float32)

    Wtr = np.clip(nseed, 0, 3).astype(np.float32)
    Ktr = nseed > 0

    out = dict(d)
    out.update(Ytr=Ytr, Ctr=Ctr, Rel=Rel, Wtr=Wtr, Ktr=Ktr, nseed=nseed.astype(np.int8))
    np.savez_compressed(HERE / "inputs/seed3.npz", **out)

    multi = nseed > 1
    flaky = multi & (Ytr > 0) & (Ytr < 1)
    agree = ok1 & multi
    print(f"{len(d['bugs'])} bugs x 27 cells = {nseed.size} cells")
    print(f"  seed-1 verdicts (frozen target) : {int(ok1.sum()):6d}")
    print(f"  cells with 2+ seeds             : {int(multi.sum()):6d} "
          f"({100 * multi.mean():.1f}%)")
    print(f"  cells with all 3 seeds          : {int((nseed == 3).sum()):6d}")
    print(f"  cells with no verdict at all    : {int((nseed == 0).sum()):6d} "
          f"(masked, never treated as failures)")
    print(f"\nflaky cells -- some seeds repair, others do not: {int(flaky.sum())} of "
          f"{int(multi.sum())} multi-seed cells ({100 * flaky.sum() / max(multi.sum(), 1):.1f}%)")
    print(f"seed-1 disagrees with the multi-seed majority on "
          f"{int((ok1 & multi & ((d['Y'] > 0.5) != (Ytr > 0.5))).sum())} cells "
          f"({100 * ((d['Y'][agree] > .5) != (Ytr[agree] > .5)).mean():.1f}% of them) "
          f"-- that is the noise the graded label removes from TRAINING")
    print(f"\nmean per-cell seed disagreement (1.0 = unanimous): {Rel[multi].mean():.4f}")
    cost_shift = np.abs(Ctr - d["C"])[ok1].mean()
    print(f"mean |3-seed cost - seed-1 cost| on known cells: {cost_shift:.4f} PFLOPs "
          f"-- the noise the averaged cost removes from the Lagrangian")
    print("\nwrote inputs/seed3.npz")


if __name__ == "__main__":
    main()
