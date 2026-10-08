"""Recompute the paper's main counts, costs, and permutation statistic."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def close(actual, expected, label):
    if not np.isclose(actual, expected, rtol=0, atol=1e-6):
        raise AssertionError(f"{label}: {actual} != {expected}")


def main() -> None:
    d = np.load(DATA / "frozen_input.npz")
    z = np.load(RESULTS / "observed.npz")
    observed = json.loads((RESULTS / "observed.json").read_text(encoding="utf-8"))
    paper = json.loads((RESULTS / "paper_numbers.json").read_text(encoding="utf-8"))
    baselines = json.loads((RESULTS / "related_baselines.json").read_text(encoding="utf-8"))
    y, c, known, present = (d[key] for key in ("Y", "C", "known", "present"))
    assert y.shape == c.shape == known.shape == present.shape == (733, 27)
    assert int((known & present).sum()) == 19675
    assert int((present & ~known).sum()) == 113
    assert int((~present).sum()) == 3
    assert len(set(d["repo"])) == 15
    assert len(observed["curves"]) == 207
    assert z["all_actions"].shape == (207, 733)
    cells = [str(cell) for cell in d["cells"]]

    folds = sorted((RESULTS / "folds").glob("[0-9][0-9].json"))
    assert len(folds) == 15
    all_held = []
    for path in folds:
        fold = json.loads(path.read_text(encoding="utf-8"))
        train, held = np.asarray(fold["train"]), np.asarray(fold["held"])
        assert len(train) + len(held) == 733
        assert set(d["repo"][held]) == {fold["repo"]}
        assert fold["repo"] not in set(d["repo"][train])
        all_held.extend(held.tolist())
    assert sorted(all_held) == list(range(733))

    source = json.loads(folds[0].read_text(encoding="utf-8"))["producer"]
    source_differences = []
    for relative, expected in source.items():
        actual = hashlib.sha256((ROOT / "retrain" / relative).read_bytes()).hexdigest()
        if actual != expected:
            source_differences.append(relative)
    assert source_differences == ["cost_model.py"], source_differences

    def score(actions, routed):
        actions = np.asarray(actions, dtype=int)
        active = actions >= 0
        row = np.arange(733)
        idx = np.maximum(actions, 0)
        success = y[row, idx] * active
        fee = d["charge"] if routed else 0.0
        cost = c[row, idx] * active + fee
        ref = cells.index("acr-qwen38@L3")
        return dict(resolved=int(success.sum()), pflops=float(cost.mean()),
                    gained=int(((success == 1) & (y[:, ref] == 0)).sum()),
                    lost=int(((success == 0) & (y[:, ref] == 1)).sum()),
                    unknown=int((active & ~known[row, idx]).sum()),
                    absent=int((active & ~present[row, idx]).sum()),
                    declines=int((~active).sum()))

    ref = cells.index("acr-qwen38@L3")
    fixed = score(np.full(733, ref), False)
    assert fixed["resolved"] == 263
    close(fixed["pflops"], paper["reference"]["pflops"], "fixed cost")

    for j, record in enumerate(paper["matrix"]):
        assert record["cell"] == cells[j]
        mask = known[:, j] & present[:, j]
        assert record["seen"] == int(mask.sum())
        assert record["repairs"] == int(y[mask, j].sum())
        close(float(c[mask, j].mean()), record["pflops"], f"{cells[j]} cost")

    rules_per_cost = max(point["rule_id"] for point in observed["curves"]) + 1
    actions = {
        "repair_first": z["actions"][0],
        "cost_first": z["actions"][1],
        "ten_percent": z["actions"][2],
    }
    for key in ("lowest_cost", "best"):
        point = observed[key]
        assert point["candidate"] == 0
        actions[key] = z["all_actions"][point["cost_id"] * rules_per_cost + point["rule_id"]]
    for key, chosen in actions.items():
        actual = score(chosen, True)
        expected = observed[key]
        for field in ("resolved", "gained", "lost", "unknown", "absent", "declines"):
            assert actual[field] == expected[field], (key, field, actual[field], expected[field])
        close(actual["pflops"], expected["pflops"], f"{key} cost")

    count = 733
    fixed_repairs = np.asarray([733 * record["repairs"] / record["seen"] for record in paper["matrix"]])
    fixed_costs = np.asarray([record["pflops"] for record in paper["matrix"]])

    def frontier(budget):
        best = max((float(fixed_repairs[j]) for j in range(27) if fixed_costs[j] <= budget), default=0.0)
        best = max(best, float(np.max(np.minimum(1, budget / fixed_costs) * fixed_repairs)))
        for j in range(27):
            for k in range(27):
                if fixed_costs[j] < budget < fixed_costs[k]:
                    weight = (fixed_costs[k] - budget) / (fixed_costs[k] - fixed_costs[j])
                    best = max(best, weight * fixed_repairs[j] + (1 - weight) * fixed_repairs[k])
        return best

    policy_a = observed["lowest_cost"]
    close(frontier(policy_a["pflops"]), 244.62267363556987, "mixture at A")

    def best_margin(record):
        return max(point["resolved"] - frontier(point["pflops"])
                   for point in record["curves"] if point["unknown"] == 0 and point["absent"] == 0)

    observed_margin = best_margin(observed)
    null_margins = [best_margin(json.loads(path.read_text(encoding="utf-8")))
                    for path in sorted(RESULTS.glob("seed1_null_*.json"))]
    assert len(null_margins) == 19
    close(observed_margin, paper["null"]["margin"]["observed"], "observed margin")
    close(max(null_margins), paper["null"]["margin"]["null_max"], "max null margin")
    p = (1 + sum(value >= observed_margin for value in null_margins)) / 20
    close(p, paper["null"]["margin"]["p"], "permutation p")

    expected_baselines = {"triage": (254, 5.450679668041454),
                          "routellm": (263, 5.748),
                          "irtrouter": (188, 5.228),
                          "frugalgpt": (173, 99.566)}
    for method, (repairs, cost) in expected_baselines.items():
        sweep = baselines["methods"][method]
        eligible = [row for row in sweep if row["pflops"] <= fixed["pflops"] + 1e-12]
        selected = max(eligible or sweep, key=lambda row: (row["repairs"], -row["pflops"]))
        assert selected["repairs"] == repairs, method
        assert abs(selected["pflops"] - cost) < 0.001, method

    print(f"Matrix: {count} bugs, 27 configurations, 19,675 known outcomes; 15 disjoint repository folds")
    print(f"Fixed: {fixed['resolved']} repairs, {fixed['pflops']:.6f} PFLOPs/bug")
    for key in ("repair_first", "cost_first", "ten_percent", "lowest_cost", "best"):
        row = observed[key]
        print(f"{key}: {row['resolved']} repairs, {row['pflops']:.6f} PFLOPs/bug")
    print(f"Mixture at A: {frontier(policy_a['pflops']):.6f} expected repairs")
    print(f"Permutation: observed margin {observed_margin:.6f}; max null {max(null_margins):.6f}; p={p:.3f}")
    print("Source provenance: 8/9 recorded producer hashes match; see retrain/SOURCE_NOTE.md")
    print("All checks passed.")


if __name__ == "__main__":
    main()
