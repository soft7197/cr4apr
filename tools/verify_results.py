"""Check reported results against the shipped observations and decisions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def archive(name):
    with np.load(ROOT / name, allow_pickle=False) as source:
        return {key: source[key] for key in source.files}


def table(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(actual, expected, label):
    assert np.isclose(actual, expected, rtol=0, atol=1e-8), f"{label}: {actual} != {expected}"


def score(data, actions, fees, execution=None):
    idx = np.arange(len(actions))
    active = actions >= 0
    col = actions.clip(min=0)
    known = data["known"][idx, col] & data["present"][idx, col]
    paid = data["C"][idx, col] * active if execution is None else execution
    return {"resolved": int(((data["Y"][idx, col] > 0.5) & known & active).sum()),
            "unknown": int((active & ~known).sum()),
            "declines": int((~active).sum()),
            "pflops": float((paid + fees).mean())}


def compare(actual, expected, label):
    assert actual["resolved"] == expected.get("resolved", expected.get("repairs")), label
    for key in ("unknown", "declines"):
        if key in expected:
            assert actual[key] == expected[key], f"{label}: {key}"
    close(actual["pflops"], expected["pflops"], label)


def route(probability, predicted_cost, setting):
    utility = probability.astype(float) - setting["weight"] * predicted_cost.astype(float)
    idx = np.arange(len(probability))
    actions = utility.argmax(axis=1)
    actions[(utility[idx, actions] <= 0) |
            (probability[idx, actions] < setting["threshold"])] = -1
    return actions


def main():
    data = archive("data/frozen_input.npz")
    plot = archive("results/plot_inputs.npz")
    validation = archive("results/validation_policy_actions.npz")
    baseline = archive("results/baseline_decisions.npz")
    logistic = archive("results/logistic_predictions.npz")
    paper = json.loads((ROOT / "results/paper_numbers.json").read_text(encoding="utf-8"))
    idx = np.arange(733)

    assert data["Y"].shape == (733, 27)
    for key in ("Y", "C", "known", "present", "charge", "bugs", "cells", "repo", "cohort"):
        assert np.array_equal(data[key], plot[key]), key
    assert len(set(data["repo"])) == 15
    assert int((data["known"] & data["present"]).sum()) == 19336
    assert int((~data["known"] & data["present"]).sum()) == 452
    assert int((~data["present"]).sum()) == 3

    bugs = {str(value): i for i, value in enumerate(data["bugs"])}
    cells = {str(value): j for j, value in enumerate(data["cells"])}
    matrix = table("data/solve_matrix.csv")
    assert len(matrix) == 733 * 27
    for row in matrix:
        i, j = bugs[row["bug_id"]], cells[row["config"]]
        assert row["repository"] == str(data["repo"][i])
        assert row["cohort"] == str(data["cohort"][i])
        assert row["status"] == ("absent" if not data["present"][i, j] else
                                 "known" if data["known"][i, j] else "unknown")
        if data["present"][i, j]:
            close(float(row["cost_pflops"]), data["C"][i, j], "matrix cost")
        else:
            assert row["cost_pflops"] == ""
        if data["known"][i, j] and data["present"][i, j]:
            assert int(row["outcome"]) == int(data["Y"][i, j] > 0.5)

    reference = np.full(733, cells["acr-qwen38@L3"])
    compare(score(data, reference, np.zeros(733)), paper["reference"], "reference")
    for label in ("A", "B"):
        setting = paper["policies"][label]
        actions = plot[f"actions_{label}"]
        assert np.array_equal(route(plot["p"][0], plot["predicted_cost"], setting), actions)
        compare(score(data, actions, data["charge"]), setting, f"Policy {label}")
    for label, key, fee in (("repair_first", "repair_first", "feature_charge_repair_first"),
                            ("cost_first", "cost_first", "feature_charge_cost_first")):
        expected = next(item for item in paper["validation"] if item["policy"] == label)
        compare(score(data, validation[key], validation[fee]), expected, label)
    compare(score(data, plot["actions_decline"], data["charge"]), paper["decline"]["point"], "decline")

    oracle_cost = np.where(data["known"] & data["present"] & (data["Y"] > 0.5), data["C"], np.inf)
    choice = oracle_cost.argmin(axis=1)
    oracle = np.where(np.isfinite(oracle_cost[idx, choice]), choice, -1)
    compare(score(data, oracle, np.zeros(733)), paper["oracle"], "oracle")

    action_sets = {"fixed_reference": reference, "Policy A": plot["actions_A"],
                   "Policy B": plot["actions_B"], "repair-first validation": validation["repair_first"],
                   "cost-first validation": validation["cost_first"],
                   "10%-decline point": plot["actions_decline"], "oracle": oracle}
    fees = {label: data["charge"] for label in action_sets}
    fees["fixed_reference"] = fees["oracle"] = np.zeros(733)
    fees["repair-first validation"] = validation["feature_charge_repair_first"]
    fees["cost-first validation"] = validation["feature_charge_cost_first"]
    decisions = table("results/policy_decisions.csv")
    assert len(decisions) == 733 * len(action_sets)
    for row in decisions:
        i = bugs[row["bug_id"]]
        label = row["policy"]
        j = int(action_sets[label][i])
        assert row["choice"] == (str(data["cells"][j]) if j >= 0 else "decline")
        close(float(row["feature_pflops"]), fees[label][i], "feature fee")
        close(float(row["execution_pflops"]), data["C"][i, j] if j >= 0 else 0, "execution")
        close(float(row["total_pflops"]), float(row["feature_pflops"]) + float(row["execution_pflops"]), "total")

    baseline_keys = {"Triage adaptation": ("triage_actions", False),
                     "RouteLLM adaptation": ("routellm_actions", True),
                     "IRT-Router adaptation": ("irtrouter_actions", True),
                     "FrugalGPT adaptation": ("frugalgpt_actions", True)}
    sweep = table("results/baseline_sweeps.csv")
    assert len(sweep) == 354
    sweep_index = {(row["method"], int(row["index"])): row for row in sweep}
    for method, result in paper["baselines"].items():
        key, bert = baseline_keys[method]
        fee = data["charge"] + (baseline["bert_feature_charge"] if bert else 0)
        for number, point in enumerate(result["points"]):
            execution = baseline["frugalgpt_execution"][number] if method == "FrugalGPT adaptation" else None
            actual = score(data, baseline[key][number], fee, execution)
            compare(actual, point, f"{method} {number}")
            row = sweep_index[method, number]
            assert int(row["repairs"]) == actual["resolved"]
            close(float(row["pflops"]), actual["pflops"], "baseline sweep")
        eligible = [point for point in result["points"]
                    if not point.get("absent_attempts", 0) and point["pflops"] <= paper["reference"]["pflops"] + 1e-12]
        best = max(eligible, key=lambda point: (point["resolved"], -point["pflops"]))
        close(best["pflops"], result["chosen"]["pflops"], f"{method} selected")
        assert best["resolved"] == result["chosen"]["resolved"]

    for name, p, c in (("Full MIRT + MLP", plot["p"][0], plot["predicted_cost"]),
                       ("Without MLP", plot["p"][1], plot["predicted_cost"]),
                       ("Configuration mean costs", plot["p"][0], plot["training_mean_cost"])):
        expected = next(item for item in paper["component"] if item["model"] == name)
        setting = paper["policies"]["A"] if name == "Full MIRT + MLP" else paper["component_settings"]["without_mlp" if name == "Without MLP" else "configuration_mean_cost"]["A"]
        actual = score(data, route(p, c, setting), data["charge"])
        assert actual["resolved"] == expected["repairs"]
        close(actual["pflops"], expected["cost"], name)
    assert logistic["p"].shape == (733, 27)

    shuffles = table("results/permutation_shuffles.csv")
    assert len(shuffles) == 199
    assert [int(row["seed"]) for row in shuffles] == list(range(261018000, 261018199))
    coverage = [int(row["max_repairs_within_reference_cost"]) for row in shuffles]
    margin = [float(row["full_curve_max_advantage"]) for row in shuffles]
    for values, summary in ((coverage, paper["permutation"]["coverage"]),
                            (margin, paper["permutation"]["maximum_margin"])):
        assert len(values) == summary["shuffles"]
        assert sum(value >= summary["observed"] for value in values) == summary["at_least_observed"]
        close(min(values), summary["minimum"], "shuffle minimum")
        close(float(np.median(values)), summary["median"], "shuffle median")
        close(max(values), summary["maximum"], "shuffle maximum")
        close((1 + summary["at_least_observed"]) / (1 + len(values)), summary["p"], "shuffle p")

    print("Matrix: 733 bugs, 27 configurations; 19,336 known, 452 unknown, 3 absent")
    print(f"Policy A: 263 repairs, {paper['policies']['A']['pflops']:.6f} PFLOPs/bug; "
          f"Policy B: 270, {paper['policies']['B']['pflops']:.6f}")
    print("Baseline settings: 354; feature shuffles: 199; oracle repairs: 375")
    print("All checks passed.")


if __name__ == "__main__":
    main()
