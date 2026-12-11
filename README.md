# Predictive Configuration Routing for Cost-Efficient LLM-Based Program Repair

Artifact for the ACM SAC 2027 paper by Aslan Safarovich Abdinabiev and Byungjeong Lee (University of Seoul).

We evaluate 27 repair configurations on 733 bugs from 15 repositories. Each configuration combines a scaffold, model, and budget. A repair counts only when a patch passes benchmark verification. Cost is mean PFLOPs (quadrillions of estimated floating-point operations) per bug, including feature extraction.

| Policy | Confirmed repairs | PFLOPs/bug | Cost saved vs. reference |
|---|---:|---:|---:|
| Fixed reference | 263 | 5.761 | 0% |
| Policy A | 263 | 4.728 | 17.93% |
| Policy B | 270 | 5.166 | 10.32% |
| Repair-first validation | 262 | 5.264 | 8.63% |
| Cost-first validation | 259 | 5.103 | 11.42% |
| Outcome-aware oracle | 375 | 1.406 | 75.59% |

The fixed reference runs AutoCodeRover with Qwen3.8-27B at the largest budget (`acr-qwen38@L3`) for every bug. Policy A is the cheapest evaluated setting that retains 263 repairs; Policy B has the most repairs. The validation policies select settings using training repositories. The oracle chooses with knowledge of recorded outcomes and is not a deployable policy.

## Review the evidence

- [Results and figures](RESULTS.md), with [full-precision values](results/paper_numbers.json)
- [Solve matrix](data/solve_matrix.csv), [field guide](MATRIX_GUIDE.md), and [per-bug policy decisions](results/policy_decisions.csv)
- [Executions 2 and 3](data/executions_2_3.csv) and [savings in each execution](results/three_executions.csv)
- [Baseline adaptations](BASELINES.md), [all baseline settings](results/baseline_sweeps.csv), and [method settings](METHOD_SETTINGS.md)
- [Reproduction guide](REPRODUCTION.md) and [new-bug router guide](ROUTER_USAGE.md)

Run `python tools/verify_results.py` from this folder to check the reported numbers against the saved outcomes.

## Citation

```bibtex
@inproceedings{abdinabiev2027routing,
  author    = {Abdinabiev, Aslan Safarovich and Lee, Byungjeong},
  title     = {Predictive Configuration Routing for Cost-Efficient {LLM}-Based Program Repair},
  booktitle = {Proceedings of the 42nd ACM/SIGAPP Symposium on Applied Computing (SAC '27)},
  address   = {Gwangju, South Korea},
  publisher = {ACM},
  year      = {2027},
}
```
