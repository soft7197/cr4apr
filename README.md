# Bug-aware routing for repository repair

We evaluate 27 scaffold, model, and budget combinations on 733 bugs from 15 repositories. Costs are mean PFLOPs per bug. Repairs require a confirmed passing candidate.

| Policy | Confirmed repairs | PFLOPs/bug | Cost saved |
|---|---:|---:|---:|
| Fixed reference | 263 | 5.761 | — |
| Policy A | 263 | 4.834 | 16.09% |
| Policy B | 269 | 5.263 | 8.64% |
| Repair-first validation | 262 | 5.215 | 9.48% |
| Cost-first validation | 261 | 5.177 | 10.14% |

Policy A and B are points on the evaluated routing curve. The validation policies use settings chosen within training repositories. See [results and figures](RESULTS.md) for the full comparisons.

## Use the data

- [Solve matrix](data/solve_matrix.csv): every bug and configuration. [Field guide](MATRIX_GUIDE.md).
- [Policy decisions](results/policy_decisions.csv): selected action, repair outcome, and cost for each bug.
- [Baseline sweeps](results/baseline_sweeps.csv): all 59 settings. [Adaptation details](BASELINES.md).
- [Full-precision results](results/paper_numbers.json) and [19 permutation statistics](results/permutation_shuffles.csv).
- [Reproduction steps](REPRODUCTION.md) and [new-bug router guide](ROUTER_USAGE.md).

Run `python tools/verify_results.py` from this folder to check the reported numbers.
