"""Check the reported numerical results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def close(actual, expected, label, atol=1e-8):
    if not np.isclose(actual, expected, rtol=0, atol=atol):
        raise AssertionError(f"{label}: {actual} != {expected}")


def score(d, actions, charges):
    n = len(d["bugs"])
    row = np.arange(n)
    active = actions >= 0
    selected = actions.clip(min=0)
    known = d["known"][row, selected] & d["present"][row, selected]
    return dict(
        repairs=int((d["Y"][row, selected] * known * active).sum()),
        unknown=int((active & ~known).sum()),
        declines=int((~active).sum()),
        pflops=float((d["C"][row, selected] * active + charges).mean()),
    )


def compare(actual, expected, label):
    for key in ("repairs", "unknown", "declines"):
        target = expected["resolved" if key == "repairs" else key]
        assert actual[key] == target, (label, key, actual[key], target)
    close(actual["pflops"], expected["pflops"], label)


def main():
    with np.load(ROOT / "data/frozen_input.npz", allow_pickle=False) as z:
        d = {key: z[key] for key in z.files}
    with np.load(ROOT / "results/plot_inputs.npz", allow_pickle=False) as z:
        plot = {key: z[key] for key in z.files}
    with np.load(ROOT / "results/validation_policy_actions.npz", allow_pickle=False) as z:
        validation = {key: z[key] for key in z.files}
    with np.load(ROOT / "results/baseline_decisions.npz", allow_pickle=False) as z:
        baseline = {key: z[key] for key in z.files}
    paper = json.loads((ROOT / "results/paper_numbers.json").read_text(encoding="utf-8"))
    assert d["Y"].shape == (733, 27)
    assert int((d["known"] & d["present"]).sum()) == 19336
    assert int((~d["known"] & d["present"]).sum()) == 452
    assert int((~d["present"]).sum()) == 3
    assert np.array_equal(d["bugs"], plot["bugs"])
    assert np.array_equal(d["bugs"], validation["bugs"])
    assert len(set(d["repo"])) == 15
    assert np.array_equal(d["Y"], plot["Y"])
    assert np.array_equal(d["C"], plot["C"])
    ref = list(d["cells"]).index("acr-qwen38@L3")
    compare(score(d, np.full(733, ref), np.zeros(733)), paper["reference"], "reference")
    primary = paper["models"][0]["primary"]
    for label, key in (("A", "actions_A"), ("B", "actions_B"),
                       ("matched_264", "actions_matched_264"),
                       ("maximum_margin", "actions_maximum_margin")):
        compare(score(d, plot[key], d["charge"]), primary[label], label)
    compare(score(d, plot["actions_decline"], d["charge"]),
            primary["decline_targets"]["0.1"], "10% decline")
    selected = {row["policy"]: row for row in paper["models"][0]["training_selected"]}
    for label, action, charge in (("training_repair", "repair_first", "feature_charge_repair_first"),
                                  ("training_cost", "cost_first", "feature_charge_cost_first")):
        compare(score(d, validation[action], validation[charge]), selected[label], label)
    baseline_rows = paper["adapted_baselines"]["methods"]
    row = np.arange(733)
    for method, settings in baseline_rows.items():
        for i, expected in enumerate(settings):
            actions = baseline[method][i]
            actual = score(d, actions, d["charge"])
            if method == "frugalgpt":
                actual["pflops"] = float((baseline["cascade_execution"][i] + d["charge"]).mean())
            assert actual["repairs"] == expected["repairs"], (method, i, "repairs")
            assert actual["unknown"] == expected["unknown"], (method, i, "unknown")
            assert actual["declines"] == expected["declines"], (method, i, "declines")
            close(actual["pflops"], expected["pflops"], f"{method} {i}")
    with (ROOT / "results/permutation_shuffles.csv").open(newline="", encoding="utf-8") as handle:
        shuffles = list(csv.DictReader(handle))
    observed = primary["maximum_margin"]["margin"]
    values = [float(row["maximum_additional_repairs"]) for row in shuffles]
    seeds = [int(row["seed"]) for row in shuffles]
    assert len(shuffles) == 19
    assert seeds == list(range(915038, 915057))
    assert all(int(row["shuffle"]) == i for i, row in enumerate(shuffles, 1))
    for actual, expected in zip(values, paper["models"][0]["tests"]["null_statistics"]):
        close(actual, expected, "shuffle statistic")
    test = paper["models"][0]["tests"]
    assert test["seeds"] == seeds
    assert sum(value >= observed for value in values) == 0
    close(test["method_only"]["observed"], observed, "observed advantage")
    assert test["method_only"]["controls"] == 19
    assert test["method_only"]["at_least_observed"] == 0
    close(test["method_only"]["p"], 1 / 20, "permutation p")
    print("Matrix: 733 bugs, 27 configurations; 19,336 known, 452 unknown, 3 absent")
    for label in ("A", "B"):
        value = primary[label]
        print(f"Policy {label}: {value['resolved']} repairs, {value['pflops']:.6f} PFLOPs/bug")
    print("Baseline settings: 59; permutation controls: 19 (0 exceedances)")
    print("All checks passed.")


if __name__ == "__main__":
    main()
