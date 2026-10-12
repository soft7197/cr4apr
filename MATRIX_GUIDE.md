# Solve matrix

`data/solve_matrix.csv` has 19,791 rows: one row for each of 733 bugs and 27 configurations. `data/frozen_input.npz` stores the same primary outcomes as arrays. The row order is `bugs`; the column order is `cells`. `repo` identifies the held-out repository fold.

| CSV field | Meaning |
|---|---|
| `bug_id`, `repository`, `cohort` | Instance, repository, and Verified/Pro cohort. |
| `config` | Scaffold, model, and budget. `acr-qwen38@L3` is the fixed reference. |
| `status` | `known`, `unknown`, or `absent`. |
| `outcome` | `1` if at least one candidate within the budget passes verification; `0` for a known failure; blank otherwise. |
| `cost_pflops` | Recorded execution cost at the budget boundary. |
| `candidate_count` | Candidate patches within that boundary. |
| `missing_candidate_verdicts` | Candidates without a conclusive verifier result. |
| `passing_patch_sha256` | Hash of a passing candidate, when one exists. |

There are 19,336 known outcomes, 452 present budgets with inconclusive outcomes, and three absent cells. Unknowns are excluded from fitting and are never counted as confirmed failures. A budget without a candidate is a known failure. A repair requires a confirmed passing candidate.

Costs retain the full recorded prefix or capped run charge. They do not stop at the first passing candidate. Every router decision, including a decline, also pays its feature charge. The fixed reference has no router feature charge. These are FLOP estimates, not API invoices.

`results/policy_decisions.csv` lists each selected configuration, status, repair, execution cost, feature cost, and total cost. The validation policies and the descriptive curve points have separate rows. `results/plot_inputs.npz` includes held-out success probabilities and predicted costs. `data/repeats.npz` contains available repeated executions used in training and sensitivity checks.
