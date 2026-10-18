# Bug-aware routing for repository repair

We evaluate 27 scaffold, model, and budget configurations on 733 bugs from 15 repositories. A repair counts only when a candidate passes benchmark verification. Cost is mean PFLOPs per bug, including feature extraction.

| Policy | Confirmed repairs | PFLOPs/bug | Cost saved |
|---|---:|---:|---:|
| Fixed reference | 263 | 5.761 | 0% |
| Policy A | 263 | 4.728 | 17.93% |
| Policy B | 270 | 5.166 | 10.32% |
| Repair-first validation | 262 | 5.264 | 8.63% |
| Cost-first validation | 259 | 5.103 | 11.42% |
| Oracle using known outcomes | 375 | 1.406 | 75.59% |

Policy A and B are points selected from the evaluated curve. The validation policies choose settings within training repositories. The oracle uses recorded outcomes.

## Review the evidence

- [Results and figures](RESULTS.md), with [full-precision values](results/paper_numbers.json)
- [Solve matrix](data/solve_matrix.csv), [field guide](MATRIX_GUIDE.md), and [per-bug policy decisions](results/policy_decisions.csv)
- [Baseline adaptations](BASELINES.md), [all baseline settings](results/baseline_sweeps.csv), and [method settings](METHOD_SETTINGS.md)
- [Reproduction guide](REPRODUCTION.md) and [new-bug router guide](ROUTER_USAGE.md)

Run `python tools/verify_results.py` from this folder to check the reported numbers against the saved outcomes.
