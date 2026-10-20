# Solve matrix

[data/solve_matrix.csv](data/solve_matrix.csv) has one row for each bug and configuration: 733 × 27 = 19,791 rows. [data/frozen_input.npz](data/frozen_input.npz) holds the same outcomes and costs as arrays. `bugs` gives row order; `cells` gives column order.

| Field | Meaning |
|---|---|
| `bug_id`, `repository`, `cohort` | Benchmark instance, repository, and Verified or Pro source. |
| `config` | Scaffold, model, and budget. `acr-qwen38@L3` is the fixed reference. |
| `status` | `known`: conclusive verdict; `unknown`: run present but verdict inconclusive; `absent`: no run. |
| `outcome` | `1` when a candidate passes verification; `0` for a conclusive failure; blank otherwise. |
| `cost_pflops` | Recorded execution cost through the budget boundary. |
| `candidate_count` | Candidate patches within the boundary. |
| `missing_candidate_verdicts` | Candidates without a conclusive verdict. |
| `passing_patch_sha256` | Hash of a passing candidate, when available. |

Configuration names use `acr` for AutoCodeRover, `agentless` for Agentless, and `sweagent` for SWE-agent. The model codes `gemma`, `devstral`, and `qwen38` refer to the models in [method settings](METHOD_SETTINGS.md). L1, L2, and L3 are increasing budgets.

There are 19,336 known outcomes, 452 unknown outcomes, and three absent cells. Unknowns are masked during fitting and do not count as confirmed repairs. A completed budget with no candidate is a known failure.

In `frozen_input.npz`, `Y` holds outcomes, `C` holds execution costs, and `known` and `present` mark verdict and run availability. These four arrays have 733 rows and 27 columns. `charge` is each bug's feature cost. `scalar` holds 78 raw features; `columns` names them. [fixed_features.csv](data/fixed_features.csv) identifies the 16 used by the router; its `index` is the zero-based column in `scalar`. G1 groups issue and code-structure signals; G2 groups retrieval scores. `semantic` holds the 4,096-value issue/code vectors. [repeats.npz](data/repeats.npz) uses the same bug and configuration order, with two repeated executions in its first dimension.

Costs include the full recorded prefix or capped run, even if a run produces fewer patches than its budget allows. Charging does not stop at the first passing candidate. [Per-bug decisions](results/policy_decisions.csv) give each policy's action, confirmed outcome, execution cost, feature charge, and total cost. Oracle decisions use known outcomes and pay no feature charge. Costs are FLOP estimates, not API prices.
