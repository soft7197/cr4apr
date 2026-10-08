# Solve matrix guide

The evaluated target is [data/frozen_input.npz](data/frozen_input.npz). `Y`, `C`, `known`, and `present` have shape **733 × 27**. Row `i` is `bugs[i]`. Column `j` is `cells[j]`. `repo[i]` defines its outer test fold.

[data/solve_matrix.csv](data/solve_matrix.csv) expands those arrays to one row per bug and configuration. It has 19,791 rows. `results/fixed_cells.csv` gives one summary row per configuration.

| CSV field | Meaning |
|---|---|
| `bug_id`, `repository`, `cohort` | Instance key, held-out repository, original or added pool. |
| `config` | Scaffold, model, and budget. Example: `acr-qwen38@L3`. |
| `status` | `known`, `unverified`, or `absent`. |
| `outcome` | `1` for a verified repair; `0` for a verified failure; blank otherwise. |
| `cost_pflops` | Seed-1 execution-log FLOP estimate after budget replay. Blank for an absent run. |
| `selected_patch_sha256` | Hash of the selected patch. Blank means no selected patch or no run. |

There are **19,675 known**, **113 unverified**, and **3 absent** cells. An unverified patch is not counted as a failure. A run with no patch is a known failure when its verdict is known. Selected outcomes for the reported router policies are all known and present.

`C` is in PFLOPs. It charges the attempt under replay. Router totals add `charge[i]`, the embedding fee for bug `i`. The fixed reference has no embedding fee. CPU retrieval, verification, and other non-model work are outside this FLOP total.

The matrix is one seed-1 target. Seed-2 and seed-3 observations train the cost model where available. They do not replace seed-1 outcome labels in scoring. Lower budget levels reuse a maximum-budget trajectory. They are not independent runs.

The NPZ also carries `scalar` (78 descriptors), `columns` (their names), `semantic` (4,096 coordinates), `charge` (embedding fee), `selected_patch`, and `cohort`. `Ytr`, `Ctr`, `Rel`, `Wtr`, `Ktr`, and `nseed` are training signals from the available repeated runs. Do not use them as the evaluated seed-1 outcomes. `results/observed.npz` carries the held-out predictions and decisions.

Use `python tools/inspect_matrix.py --bug <id>` for one bug. Use `python tools/inspect_matrix.py --config <config>` for one configuration. `results/policy_decisions.csv` joins the selected configuration and cost to each bug for the fixed reference and five router policies.

The old root project file `matrix/solve.parquet` contains other seeds and a broader 740-ID set. It is not the 733 × 27 paper target. This release uses the frozen target above.
