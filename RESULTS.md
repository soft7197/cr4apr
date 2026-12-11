# Results and figures

Policy A matches the fixed reference's 263 confirmed repairs at 4.728 PFLOPs/bug. Policy B confirms 270 at 5.166. Each also selects one bug without a conclusive verdict; neither counts it as repaired. The outcome-aware oracle confirms 375 using recorded verdicts.

Policy A repairs 234 Verified and 29 Pro bugs, declining 13. Policy B repairs 240 Verified and 30 Pro bugs, declining five. Re-scored in repair-model tokens, the four policies use 8.53–17.03% fewer tokens than the reference: Policy A 17.03%, Policy B 9.74%, repair-first validation 8.53%, and cost-first validation 11.32%. Embedding tokens are excluded from this measure. See [per-benchmark values](results/paper_numbers.json), [token values](results/token_equivalents.csv), and [active parameter counts](data/active_parameters.csv).

| Adapted method | Confirmed repairs | PFLOPs/bug |
|---|---:|---:|
| Triage | 260 | 5.760 |
| RouteLLM | 263 | 5.752 |
| IRT-Router | 215 | 2.809 |
| FrugalGPT | 239 | 5.500 |

These are each method's highest-repair setting within the reference cost. FrugalGPT reaches 257 repairs at 6.316 PFLOPs/bug beyond that limit. [All 354 settings](results/baseline_sweeps.csv) and [per-bug baseline actions](results/baseline_decisions.npz) are supplied.

The feature-free frontier assigns configurations with the same probabilities for every bug. It gives 249.6 expected repairs at Policy A's cost and 255.3 at Policy B's cost. At 263 repairs, removing the correction network raises cost from 4.728 to 4.875 PFLOPs/bug. Replacing per-bug cost forecasts with configuration means raises it to 4.913. See [configuration-subset results](results/configuration_targets.csv), [component results](results/component_savings.csv), and [predictor scores](results/predictor_comparison.csv).

Model selection lowers cost at 100 repairs, but routing with Qwen fixed costs less at 200 and 263 repairs. Gemma and Devstral repair only 32 bugs that no Qwen configuration repairs. At 263 repairs, Policy A routes 23 bugs to them; they repair 6, where Qwen with the same scaffold and budget would repair 10. Budget selection lowers cost at every target.

Logistic regression costs less at 263 repairs: 4.447 versus 4.728 PFLOPs/bug, a 22.8% saving. The full predictor costs less at 191 of the 263 repair targets and reaches 270 repairs, compared with 266. [Both curves](results/router_curve.csv) are supplied.

The highlighted decline setting skips 90 bugs and confirms 256 repairs at 4.470 PFLOPs/bug. Attempting all bugs with the same configuration choices gives 270 repairs at 5.203 PFLOPs/bug, so declining saves 14.09% cost. At the same expected cost, random skipping gives 231.9 expected repairs. See [decline-curve data](figures/data/selective_decline.csv).

Matched features reach 270 repairs within the reference cost. Across 199 within-repository shuffles, the median is 259 and the maximum is 268. None reaches 270 (`p = 0.005`). This conditional analysis keeps the fixed feature list. [All shuffle results](results/permutation_shuffles.csv) are supplied.

Each configuration was executed three times on every bug. With the decisions unchanged, every policy saves cost in all three executions: repair-first validation 8.1 ± 0.8%, cost-first validation 10.9 ± 0.9%, Policy A 17.1 ± 1.2%, and Policy B 10.1 ± 0.8% (mean ± SD). The policies keep 96.6–99.5% of the reference's mean repairs. See [executions 2 and 3](data/executions_2_3.csv) and [results for each execution](results/three_executions.csv).

| Figure | Image | Data |
|---|---|---|
| 1. Training and routing | [PNG](figures/fig1-architecture.png) | Diagram |
| 2. Budget replay | [PNG](figures/fig2-replay.png) | Diagram |
| 3. Repair-cost curves | [PNG](figures/fig3-operating-curve.png) | [CSV](figures/data/repair_cost_curves.csv) |
| 4. Selective decline | [PNG](figures/fig4-selective-decline.png) | [CSV](figures/data/selective_decline.csv) |
| 5. Feature shuffles | [PNG](figures/fig5-permutation-null.png) | [CSV](figures/data/feature_shuffles.csv) |

PDF copies are in [figures](figures/). [Policy actions](results/policy_decisions.csv), [fixed configurations](results/fixed_cells.csv), and [full-precision results](results/paper_numbers.json) provide the detailed values.
