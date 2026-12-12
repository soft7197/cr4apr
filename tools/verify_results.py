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

    # Table 11: repair-model tokens (embeddings excluded) for all four policies.
    parameters = {row["model"]: int(row["active_parameters"]) for row in table("data/active_parameters.csv")}
    active = np.array([parameters[str(cell).split("@")[0].split("-", 1)[1]] for cell in data["cells"]], float)

    def tokens(actions):
        col = actions.clip(min=0)
        return float((data["C"][idx, col] * (actions >= 0) * 1e15 / (2 * active[col])).mean())

    token_rows = table("results/token_equivalents.csv")
    assert len(token_rows) == len(paper["tokens"]) == 5
    reference_tokens = tokens(reference)
    for expected, row in zip(paper["tokens"], token_rows):
        label = "fixed_reference" if expected["policy"] == "Fixed reference" else expected["policy"]
        assert row["setting"].lower() == expected["policy"].lower()
        count = tokens(action_sets[label])
        close(count, expected["token_equivalents_per_bug"], f"{label} tokens")
        close(100 * (1 - count / reference_tokens), expected["token_reduction_percent"], f"{label} token saving")
        close(float(row["token_savings_percent"]), expected["token_reduction_percent"], f"{label} token row")
        cost = score(data, action_sets[label], fees[label])["pflops"]
        close(cost, expected["cost"], f"{label} cost")
        close(100 * (1 - cost / paper["reference"]["pflops"]), expected["flop_reduction_percent"], f"{label} FLOP saving")

    # Table 11: the same decisions scored on executions 2 and 3.
    run_y = np.zeros((3, 733, 27), bool)
    run_c = np.zeros((3, 733, 27))
    seen = np.zeros((3, 733, 27), int)
    for row in table("data/executions_2_3.csv"):
        k, i, j = int(row["execution"]) - 1, bugs[row["bug_id"]], cells[row["config"]]
        assert k in (1, 2) and row["repository"] == str(data["repo"][i])
        run_y[k, i, j] = row["outcome"] == "1"
        run_c[k, i, j] = float(row["cost_pflops"])
        seen[k, i, j] += 1
    assert (seen[1:] == 1).all()

    def run_score(k, actions, fee):
        if k == 0:
            return score(data, actions, fee)
        col = actions.clip(min=0)
        on = actions >= 0
        return {"resolved": int((run_y[k, idx, col] & on).sum()), "pflops": float((run_c[k, idx, col] * on + fee).mean())}

    three = paper["three_executions"]
    reference_runs = [run_score(k, reference, np.zeros(733)) for k in range(3)]
    assert [run["resolved"] for run in reference_runs] == three["reference"]["repairs"] == [263, 284, 277]
    three_rows = {(row["policy"].lower(), int(row["execution"])): row for row in table("results/three_executions.csv")}
    kept = []
    for label, expected in three["policies"].items():
        runs = [run_score(k, action_sets[label], fees[label]) for k in range(3)]
        saving = [100 * (1 - run["pflops"] / reference_runs[k]["pflops"]) for k, run in enumerate(runs)]
        assert [run["resolved"] for run in runs] == expected["repairs"], label
        for k in range(3):
            close(runs[k]["pflops"], expected["pflops"][k], f"{label} execution {k + 1}")
            close(saving[k], expected["saving_percent"][k], f"{label} saving {k + 1}")
            row = three_rows[label.lower(), k + 1]
            assert int(row["repairs"]) == runs[k]["resolved"]
            close(float(row["saving_percent"]), saving[k], f"{label} row {k + 1}")
        assert min(saving) > 0, label
        close(np.mean(saving), expected["saving_mean"], f"{label} mean saving")
        close(np.std(saving, ddof=1), expected["saving_sd"], f"{label} saving SD")
        share = 100 * np.mean(expected["repairs"]) / np.mean(three["reference"]["repairs"])
        close(share, expected["repairs_kept_percent"], f"{label} repairs kept")
        kept.append(share)

    # Section 6.2: what Gemma and Devstral add to Qwen.
    solved = data["known"] & data["present"] & (data["Y"] > 0.5)
    names = [str(cell) for cell in data["cells"]]
    qwen = np.array(["-qwen38@" in name for name in names])
    twin = np.array([cells[name.split("-", 1)[0] + "-qwen38@" + name.split("@")[1]] for name in names])
    restriction = paper["qwen_restriction"]
    col = plot["actions_A"].clip(min=0)
    other = (plot["actions_A"] >= 0) & ~qwen[col]
    assert int(solved.any(axis=1).sum()) == restriction["repairable_bugs"] == 375
    assert int((solved[:, ~qwen].any(axis=1) & ~solved[:, qwen].any(axis=1)).sum()) == restriction["repaired_only_without_qwen"] == 32
    assert int(other.sum()) == restriction["policy_A_non_qwen_choices"] == 23
    assert int(solved[idx, col][other].sum()) == restriction["their_repairs"] == 6
    assert int(solved[idx, twin[col]][other].sum()) == restriction["qwen_same_scaffold_budget_repairs"] == 10

    # Section 6.3: routing curves of the full predictor and logistic regression.
    curves = {}
    for row in table("results/router_curve.csv"):
        curves.setdefault(row["model"], []).append(row)
    for row in curves["Logistic regression"]:
        if int(row["declines"]) == 733:  # decline every bug: no repairs, feature cost only
            assert int(row["resolved"]) == 0
            close(float(row["pflops"]), data["charge"].mean(), "logistic decline-all point")
            continue
        setting = {"weight": float(row["weight"]), "threshold": float(row["threshold"])}
        actual = score(data, route(logistic["p"], plot["predicted_cost"], setting), data["charge"])
        assert actual["resolved"] == int(row["resolved"]) and actual["declines"] == int(row["declines"])
        close(actual["pflops"], float(row["pflops"]), "logistic curve")

    def cheapest(rows):
        best = np.full(400, np.inf)
        for row in rows:
            best[:int(row["resolved"]) + 1] = np.minimum(best[:int(row["resolved"]) + 1], float(row["pflops"]))
        return best

    full, logit = cheapest(curves["MIRT + MLP"]), cheapest(curves["Logistic regression"])
    comparison = paper["logistic_comparison"]
    assert max(int(row["resolved"]) for row in curves["MIRT + MLP"]) == comparison["full_max_repairs"] == 270
    assert max(int(row["resolved"]) for row in curves["Logistic regression"]) == comparison["logistic_max_repairs"] == 266
    for count in ("100", "200", "263"):  # Table 8 rows used in Section 6.3
        close(full[int(count)], paper["restrictions"]["Full configuration space"][count]["pflops"], f"full at {count}")
        close(logit[int(count)], paper["restrictions"]["Logistic regression"][count]["pflops"], f"logistic at {count}")
    close(logit[263], comparison["logistic_pflops_at_263"], "logistic at 263")
    close(full[263], comparison["full_pflops_at_263"], "full predictor at 263")
    # At 263 repairs, logistic regression sends more bugs to the cheaper Agentless scaffold.
    agentless = np.array([str(cell).startswith("agentless") for cell in data["cells"]])
    row = next(r for r in curves["Logistic regression"] if int(r["resolved"]) == 263)
    lr_263 = route(logistic["p"], plot["predicted_cost"], {"weight": float(row["weight"]), "threshold": float(row["threshold"])})
    assert score(data, lr_263, data["charge"])["resolved"] == 263
    counts = {"logistic": int(agentless[lr_263[lr_263 >= 0]].sum()),
              "full": int(agentless[plot["actions_A"][plot["actions_A"] >= 0]].sum())}
    assert counts == comparison["agentless_choices_at_263"] == {"logistic": 236, "full": 208}

    # Executions 2 and 3: the training version (data/repeats.npz) and the complete version (Table 11).
    repeats = archive("data/repeats.npz")
    rep_known = repeats["known"] & repeats["present"]
    assert int(repeats["present"].sum()) == 33258 and int(rep_known.sum()) == 28818
    assert int(((repeats["Y"] > 0.5) != run_y[1:])[rep_known].sum()) == 312

    # Section 6.2: the highlighted decline point has the most repairs, at the lowest cost,
    # among settings declining at least 10% of bugs.
    curve = archive("results/decline_curve.npz")
    declines = 733 - curve["attempted"]
    allowed = declines >= np.ceil(0.10 * 733)
    most = curve["retained_repairs"][allowed].max()
    cheapest_most = curve["recorded_costs"][allowed & (curve["retained_repairs"] == most)].min()
    assert most == paper["decline"]["point"]["resolved"] == 256
    close(cheapest_most, paper["decline"]["point"]["pflops"], "cheapest 256-repair decline setting")
    assert int(declines[np.isclose(curve["recorded_costs"], cheapest_most) & allowed][0]) == 90

    # Section 6.3: in Table 8, logistic regression costs less only at 263 repairs.
    for count, logistic_cheaper in (("100", False), ("200", False), ("263", True)):
        assert (logit[int(count)] < full[int(count)]) == logistic_cheaper, count

    # Section 6.4: with configuration mean costs the most repairs is 269 at 5.365 (per-bug: 270 at 5.166),
    # and savings over the three executions range from 7.19% to 17.93%.
    component = {row["name"]: row for row in table("results/component_savings.csv")}
    assert int(component["Configuration mean costs"]["max_repairs"]) == 269
    assert int(component["Full MIRT + MLP"]["max_repairs"]) == 270
    assert round(float(component["Configuration mean costs"]["max_cost"]), 3) == 5.365
    assert round(float(component["Full MIRT + MLP"]["max_cost"]), 3) == 5.166
    savings = [s for item in three["policies"].values() for s in item["saving_percent"]]
    assert (round(min(savings), 2), round(max(savings), 2)) == (7.19, 17.93)

    print("Matrix: 733 bugs, 27 configurations; 19,336 known, 452 unknown, 3 absent")
    print(f"Policy A: 263 repairs, {paper['policies']['A']['pflops']:.6f} PFLOPs/bug; "
          f"Policy B: 270, {paper['policies']['B']['pflops']:.6f}")
    print("Baseline settings: 354; feature shuffles: 199; oracle repairs: 375")
    print("Tokens saved: " + ", ".join(f"{item['policy']} {item['token_reduction_percent']:.2f}%" for item in paper["tokens"][1:]))
    print(f"Three executions: reference repairs {three['reference']['repairs']}; every policy saves cost in each; "
          f"repairs kept {min(kept):.1f}-{max(kept):.1f}%")
    print("Qwen restriction: 32 bugs repaired only without Qwen; Policy A: 23 non-Qwen choices, 6 vs. 10 repairs")
    print("Logistic regression at 263 repairs: 4.447 vs. 4.728 PFLOPs/bug, 236 vs. 208 Agentless choices; maximum 266 vs. 270 repairs")
    print("Executions 2 and 3: training version 33,258 cells run, 28,818 verified; 312 outcomes differ from the complete version")
    print("Decline point: 256 repairs, cheapest of the settings declining at least 10% (90 declines); mean-cost estimates: at most 269 repairs at 5.365; three-execution savings 7.19-17.93%")
    print("All checks passed.")


if __name__ == "__main__":
    main()
