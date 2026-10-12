# Final results

Mean costs are PFLOPs per bug across 733 bugs. Repairs count confirmed passing candidates. One selected outcome is unknown in each listed router policy.

| Policy | Selection | Repairs | Unknown | Declines | PFLOPs/bug | Cost saved vs fixed |
|---|---|---:|---:|---:|---:|---:|
| Fixed `acr-qwen38@L3` | Single configuration | 263 | 0 | 0 | 5.760899 | 0% |
| Repair-first | Inner validation | 262 | 1 | 0 | 5.214912 | 9.48% |
| Cost-first | Inner validation | 261 | 1 | 1 | 5.176914 | 10.14% |
| Policy A | Evaluated curve | 263 | 1 | 0 | 4.834195 | 16.09% |
| Policy B | Evaluated curve | 269 | 1 | 0 | 5.263026 | 8.64% |
| 264-repair point | Evaluated curve | 264 | 1 | 6 | 4.936369 | 14.31% |
| 10% decline target | Evaluated curve | 251 | 1 | 77 | 4.126043 | 28.38% |

Policy A and B are descriptive points selected after viewing pooled held-out outcomes. They are not training-selected deployment settings. The two inner-validation policies choose the same action on 725 of 733 bugs.

At Policy A's cost, the feature-free frontier gives 251.1 **expected** repairs; A confirms 263. At B's cost it gives 256.6 expected repairs; B confirms 269. Fractional counts are expectations from random fixed-configuration assignments.

The MLP reaches 264 confirmed repairs at 4.936 PFLOPs/bug; the matched MIRT-only model needs 5.009 PFLOPs/bug. Its held-out AUROC/log loss/Brier score are 0.6548/0.4312/0.1346, versus 0.6247/0.4402/0.1375 without the MLP. The model without the MLP reaches a higher maximum of 271 repairs, versus 269 for the MLP. The cost-input ablation at 263 repairs costs 5.082 PFLOPs/bug with training-mean costs, versus 4.834 with per-bug forecasts.

The observed maximum equal-cost advantage over the feature-free frontier is 23.845 repairs at a 130-repair curve point. The three 19-shuffle batches have 0, 1, and 0 maxima at least that large, giving batch values .05, .10, and .05. Across all 57, one exceeds it; the unadjusted pooled value is 2/58 = .0345. The third-batch point comparisons give .35 for A and .25 for B. Later batches followed earlier results, so these are exploratory checks.

## Detailed records

| Result | File |
|---|---|
| Fixed choices | [results/fixed_cells.csv](results/fixed_cells.csv) |
| Per-bug decisions | [results/policy_decisions.csv](results/policy_decisions.csv) |
| Router and baseline operating points | [results/router_curve.csv](results/router_curve.csv), [results/baseline_sweeps.csv](results/baseline_sweeps.csv) |
| Prediction, ablation, source, token, and repeated-run detail | [results/paper_numbers.json](results/paper_numbers.json), [results/comparison.json](results/comparison.json) |
| Baseline forecasts and decisions | [results/baseline_forecasts.npz](results/baseline_forecasts.npz), [results/baseline_decisions.npz](results/baseline_decisions.npz) |
| Permutation history | [results/all_57_shuffles.csv](results/all_57_shuffles.csv) |

## Figures

| Figure | PDF | PNG |
|---|---|---|
| 1. Training and inference | [PDF](figures/fig1-architecture.pdf) | [PNG](figures/fig1-architecture.png) |
| 2. Budget replay | [PDF](figures/fig2-replay.pdf) | [PNG](figures/fig2-replay.png) |
| 3. Operating curves | [PDF](figures/fig3-operating-curve.pdf) | [PNG](figures/fig3-operating-curve.png) |
| 4. Equal-cost margin | [PDF](figures/fig4-margin-by-budget.pdf) | [PNG](figures/fig4-margin-by-budget.png) |
| 5. Feature permutations | [PDF](figures/fig5-permutation-null.pdf) | [PNG](figures/fig5-permutation-null.png) |
