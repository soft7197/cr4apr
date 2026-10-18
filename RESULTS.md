# Results and figures

Policy A matches the fixed reference's 263 repairs at 4.728 PFLOPs/bug. Policy B confirms 270 at 5.166. Each selects one inconclusive outcome. The oracle confirms 375 using known outcomes.

Policy A repairs 234 Verified and 29 Pro bugs, declining 13. Policy B repairs 240 Verified and 30 Pro bugs, declining five. Against the reference, their repair-model token equivalents fall by 17.03% and 9.74%. [Per-benchmark values](results/paper_numbers.json) and [token values](results/token_equivalents.csv) are supplied.

| Adapted method | Confirmed repairs | PFLOPs/bug |
|---|---:|---:|
| Triage | 260 | 5.760 |
| RouteLLM | 263 | 5.752 |
| IRT-Router | 215 | 2.809 |
| FrugalGPT | 239 | 5.500 |

These are each method's highest-repair setting within the reference cost. FrugalGPT reaches 257 repairs at 6.316 PFLOPs/bug beyond that limit. [All 354 settings](results/baseline_sweeps.csv) and [per-bug baseline actions](results/baseline_decisions.npz) are supplied.

At Policy A's cost, the feature-free frontier gives 249.6 expected repairs; at Policy B's cost, it gives 255.3. At 263 repairs, removing the MLP raises cost from 4.728 to 4.875 PFLOPs/bug. Replacing per-bug cost forecasts with configuration means raises it to 4.913. [Restricted-space targets](results/configuration_targets.csv), [component results](results/component_savings.csv), and [predictor scores](results/predictor_comparison.csv) give the comparisons.

The highlighted decline setting skips 90 bugs and confirms 256 repairs at 4.470 PFLOPs/bug. It saves 14.09% against attempting every selected configuration. At the same expected cost, random skipping gives 231.9 expected repairs. [Decline-curve data](figures/data/selective_decline.csv) are supplied.

Matched features reach 270 repairs within the reference cost. Across 199 within-repository shuffles, the median is 259 and the maximum is 268. None reaches 270 (`p = 0.005`). This conditional analysis keeps the fixed feature list. [All shuffle results](results/permutation_shuffles.csv) are supplied.

| Figure | Image | Data |
|---|---|---|
| 1. Training and routing | [PNG](figures/fig1-architecture.png) | Diagram |
| 2. Budget replay | [PNG](figures/fig2-replay.png) | Diagram |
| 3. Repair-cost curves | [PNG](figures/fig3-operating-curve.png) | [CSV](figures/data/repair_cost_curves.csv) |
| 4. Selective decline | [PNG](figures/fig4-selective-decline.png) | [CSV](figures/data/selective_decline.csv) |
| 5. Feature shuffles | [PNG](figures/fig5-permutation-null.png) | [CSV](figures/data/feature_shuffles.csv) |
| 6. Cost prediction | [PNG](figures/fig6-component-savings.png) | [CSV](figures/data/component_savings.csv) |

PDF copies are in [figures](figures/). [Policy actions](results/policy_decisions.csv), [fixed configurations](results/fixed_cells.csv), and [full-precision results](results/paper_numbers.json) provide the detailed values.
