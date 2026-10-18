# Solve matrix

[data/solve_matrix.csv](data/solve_matrix.csv) has one row for each of 733 bugs and 27 configurations: 19,791 rows. [data/frozen_input.npz](data/frozen_input.npz) stores the same outcomes and costs as arrays. `bugs` gives row order; `cells` gives column order. [data/fixed_features.csv](data/fixed_features.csv) names the 16 scalar inputs.

| Field | Meaning |
|---|---|
| `bug_id`, `repository`, `cohort` | Benchmark instance, repository, and Verified or Pro source. |
| `config` | Scaffold, model, and budget. `acr-qwen38@L3` is the fixed reference. |
| `status` | `known`, `unknown`, or `absent`. |
| `outcome` | `1` when a candidate passes verification; `0` for a known failure; blank otherwise. |
| `cost_pflops` | Recorded execution cost through the budget boundary. |
| `candidate_count` | Candidate patches within the boundary. |
| `missing_candidate_verdicts` | Candidates without a conclusive verdict. |
| `passing_patch_sha256` | Hash of a passing candidate, when available. |

There are 19,336 known outcomes, 452 present budgets with inconclusive outcomes, and three absent cells. Unknowns are masked during fitting and never counted as confirmed failures. A budget with no candidate is a known failure.

Costs include the full recorded prefix or capped run, including incomplete procedural sample usage. They do not stop at the first passing candidate. [Per-bug decisions](results/policy_decisions.csv) give each policy's action, confirmed outcome, execution cost, feature charge, and total cost. The oracle rows use known outcomes and charge no feature extraction. These costs are FLOP estimates, not API prices.
