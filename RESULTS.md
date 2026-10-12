# Results and figures

The fixed reference confirms 263 repairs at 5.761 PFLOPs per bug. Policy A confirms 263 at 4.834; Policy B confirms 269 at 5.263. The two policies save 16.09% and 8.64% of recorded cost. Each has one selected outcome without a conclusive verdict.

## Adapted baselines

| Method | Confirmed repairs | PFLOPs/bug |
|---|---:|---:|
| Triage | 255 | 5.739 |
| RouteLLM | 263 | 5.716 |
| IRT-Router | 205 | 5.391 |
| FrugalGPT | 134 | 52.846 |

At A's and B's costs, the feature-free frontier gives 251.1 and 256.6 expected repairs. The router confirms 263 and 269. At 264 repairs, the MLP costs 4.936 PFLOPs per bug; the matched model without it costs 5.009. Using average training costs instead of per-bug forecasts raises the 263-repair cost from 4.834 to 5.082. A policy declining 77 bugs confirms 251 repairs at 4.126 PFLOPs per bug.

The largest equal-cost repair advantage is 23.845. None of the 19 feature shuffles reaches it; the largest shuffled advantage is 16.239. The permutation value is `(1 + 0) / (19 + 1) = 0.050`. This analysis is exploratory. [All 19 values](results/permutation_shuffles.csv) are included.

## Figures

| Figure | PDF | PNG |
|---|---|---|
| Training and inference | [PDF](figures/fig1-architecture.pdf) | [PNG](figures/fig1-architecture.png) |
| Budget replay | [PDF](figures/fig2-replay.pdf) | [PNG](figures/fig2-replay.png) |
| Operating curves | [PDF](figures/fig3-operating-curve.pdf) | [PNG](figures/fig3-operating-curve.png) |
| Equal-cost margin | [PDF](figures/fig4-margin-by-budget.pdf) | [PNG](figures/fig4-margin-by-budget.png) |
| Feature shuffles | [PDF](figures/fig5-permutation-null.pdf) | [PNG](figures/fig5-permutation-null.png) |

[Per-bug actions](results/policy_decisions.csv), [all operating points](results/router_curve.csv), [all baseline settings](results/baseline_sweeps.csv), and [full-precision values](results/paper_numbers.json) are available separately.
