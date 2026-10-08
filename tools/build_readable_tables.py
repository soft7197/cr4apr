"""Export reviewer-readable tables from the frozen arrays and saved decisions."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


def write_csv(path: Path, fields: list[str], rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    with np.load(DATA / "frozen_input.npz") as archive:
        d = {key: archive[key] for key in archive.files}
    with np.load(RESULTS / "observed.npz") as archive:
        saved = {key: archive[key] for key in archive.files}
    meta = json.loads((RESULTS / "observed.json").read_text(encoding="utf-8"))
    paper = json.loads((RESULTS / "paper_numbers.json").read_text(encoding="utf-8"))
    baseline = json.loads((RESULTS / "related_baselines.json").read_text(encoding="utf-8"))
    n, m = d["Y"].shape
    assert (n, m) == (733, 27)
    cells = [str(x) for x in d["cells"]]

    def matrix_rows():
        for i in range(n):
            for j, cell in enumerate(cells):
                present = bool(d["present"][i, j])
                known = bool(d["known"][i, j])
                status = "known" if known and present else "unverified" if present else "absent"
                scaffold_model, budget = cell.split("@")
                scaffold, model = scaffold_model.split("-", 1)
                yield dict(
                    bug_id=str(d["bugs"][i]), repository=str(d["repo"][i]),
                    cohort=str(d["cohort"][i]), config=cell, scaffold=scaffold,
                    model=model, budget=budget, status=status,
                    outcome=int(d["Y"][i, j]) if status == "known" else "",
                    cost_pflops=float(d["C"][i, j]) if present else "",
                    selected_patch_sha256=str(d["selected_patch"][i, j]),
                )

    write_csv(DATA / "solve_matrix.csv",
              ["bug_id", "repository", "cohort", "config", "scaffold", "model",
               "budget", "status", "outcome", "cost_pflops", "selected_patch_sha256"],
              matrix_rows())

    def fixed_rows():
        for j, cell in enumerate(cells):
            mask = d["known"][:, j] & d["present"][:, j]
            count = int(mask.sum())
            success = int(d["Y"][mask, j].sum())
            yield dict(config=cell, known=count, unverified=int((d["present"][:, j] & ~d["known"][:, j]).sum()),
                       absent=int((~d["present"][:, j]).sum()), repairs=success,
                       repair_rate_known=success / count,
                       estimated_repairs_733=733 * success / count,
                       mean_cost_pflops=float(d["C"][mask, j].mean()))

    write_csv(RESULTS / "fixed_cells.csv",
              ["config", "known", "unverified", "absent", "repairs", "repair_rate_known",
               "estimated_repairs_733", "mean_cost_pflops"], fixed_rows())

    reference = cells.index("acr-qwen38@L3")
    rules_per_cost = max(int(row["rule_id"]) for row in meta["curves"]) + 1
    action_sets = {
        "fixed_reference": np.full(n, reference, dtype=int),
        "validation_repair_first": saved["actions"][0],
        "validation_cost_first": saved["actions"][1],
        "validation_ten_percent": saved["actions"][2],
    }
    for label, key in (("policy_A", "lowest_cost"), ("policy_B", "best")):
        point = meta[key]
        assert point["candidate"] == 0
        action_sets[label] = saved["all_actions"][point["cost_id"] * rules_per_cost + point["rule_id"]]

    def decision_rows():
        for name, actions in action_sets.items():
            for i, choice in enumerate(actions):
                j = int(choice)
                attempted = j >= 0
                known = attempted and bool(d["known"][i, j] and d["present"][i, j])
                fee = 0.0 if name == "fixed_reference" else float(d["charge"][i])
                compute = float(d["C"][i, j]) if attempted and bool(d["present"][i, j]) else 0.0
                yield dict(policy=name, bug_id=str(d["bugs"][i]), repository=str(d["repo"][i]),
                           config=cells[j] if attempted else "decline",
                           status="known" if known else "unverified" if attempted else "declined",
                           outcome=int(d["Y"][i, j]) if known else "",
                           repair_pflops=compute, encoder_pflops=fee,
                           total_pflops=compute + fee,
                           reference_outcome=int(d["Y"][i, reference]))

    write_csv(RESULTS / "policy_decisions.csv",
              ["policy", "bug_id", "repository", "config", "status", "outcome",
               "repair_pflops", "encoder_pflops", "total_pflops", "reference_outcome"],
              decision_rows())

    write_csv(RESULTS / "router_curve.csv",
              ["pflops", "repairs", "cut_pct", "blend", "margin", "best_single",
               "rule", "cost_id", "declines"], paper["router_curve"])

    def baseline_rows():
        for method, sweep in baseline["methods"].items():
            for row in sweep:
                parameter = next((f"{key}={value}" for key, value in row.items()
                                  if key not in {"repairs", "pflops", "declines", "unknown", "margin"}), "")
                yield dict(method=method, parameter=parameter, repairs=row["repairs"],
                           mean_cost_pflops=row["pflops"], declines=row["declines"],
                           unknown=row["unknown"], margin=row["margin"])

    write_csv(RESULTS / "baseline_sweeps.csv",
              ["method", "parameter", "repairs", "mean_cost_pflops", "declines",
               "unknown", "margin"], baseline_rows())

    def null_rows():
        for statistic, record in paper["null"].items():
            yield dict(statistic=statistic, draw="observed", value=record["observed"], p_value=record["p"])
            for draw, value in enumerate(record["null"]):
                yield dict(statistic=statistic, draw=draw, value=value, p_value="")

    write_csv(RESULTS / "permutation_search.csv",
              ["statistic", "draw", "value", "p_value"], null_rows())
    write_csv(RESULTS / "repositories.csv",
              ["repo", "bugs", "source", "cohort", "ref_repairs"], paper["per_repo"])
    print("Wrote solve_matrix.csv and six result tables.")


if __name__ == "__main__":
    main()
