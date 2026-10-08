# Results of the improvement search

The search found small improvements on the primary saved run. The clearest point is **267 repairs at 5.008 PFLOPs per bug**, compared with Policy A's **264 at 5.010**. It gains three repairs and loses none of Policy A's repairs on that run. The broader permutation test and repeated executions give weaker support for replacing the current main result.

## Improved operating points

| Method and operating point | Repairs | Mean cost, PFLOPs per bug | Comparison |
| --- | ---: | ---: | --- |
| Original Policy A | 264 | 5.010 | Original lower cost point |
| Original Policy B | 266 | 5.680 | Original higher repair point |
| Original predictions with optional new selector | **267** | **5.008** | Three more repairs at approximately Policy A's cost |
| Optional new selector, alternative predictor and threshold | **264** | **4.937** | Same repair count as A with 1.46% less cost |
| Optional selector with a small prediction blend | **266** | **4.982** | Same repair count as B with 12.30% less cost |
| New selector with validation across three cost weights | **268** | **5.616** | Two more repairs than B with 1.13% less cost |

All reported points have recorded outcomes and execution costs for every selected configuration. No missing verdict is counted as a successful repair. The numbers are observed repair totals, rather than predicted repair totals.

The 267-repair candidate also repairs four more bugs than the strongest fixed configuration, which repairs 263 bugs at 5.761 PFLOPs per bug. Its mean cost is 13.08% lower than that fixed configuration.

The operating points use different predictor settings. They should not be presented as four outcomes of one fixed policy. Their exact components, thresholds, cost forecasters and routing rules are saved in `audit/observed_audit.json`.

## Why the best candidate helps

The original router remains available for every bug. An additional success predictor estimates the outcomes of the new Agentless selector. An added choice is eligible when its predicted success probability is at least ten percentage points higher than that of the corresponding original choice. The router then applies the original cost/repair utility rule.

The 267-repair candidate changes **11 of 733 decisions** and preserves the other 722. It gains these repairs:

- `matplotlib__matplotlib-23299`
- `matplotlib__matplotlib-24149`
- `scikit-learn__scikit-learn-14053`

The first bug had no recorded successful repair in the original configuration space. The other two already had working configurations, but Policy A had selected a failed repair. None of the 264 bugs repaired by Policy A becomes a failure at this candidate point.

The additional predictor uses the same conditional gain/loss formulation. Its training duration is selected using validation regret across three cost weights. Original configuration probabilities, the reference probability and the cost forecasts are retained exactly at this point. Both predictors reuse the same raw features and embeddings, with scalar subsets selected within their training folds. This requires an additional success predictor and six selector choices, so adopting the result would require a corresponding method description.

At the 268-repair point, Agentless is selected only at L1. The changed higher-budget outcomes influence training, although the selected Agentless patches at this point use the original L1 rule. The three original-selector followups do not reproduce this improvement.

## What the other trials show

The new fallback increases the number of bugs repaired by some configuration from 355 to 364. A direct retraining with the replacement selector did not make good use of those extra opportunities. Its maximum advantage over the feature-free mixture was 8.49 repairs, compared with 19.38 for the original router.

The following table retains the ten initial trials and three targeted followups. The followups keep the original patch rule to isolate the effect of changing training. “At A/B cost” means the best observed repair count among evaluated policies whose mean cost does not exceed the original policy's cost. We include the 207 grid policies and the three policies chosen using inner training folds for each model. The margin is the maximum difference from the feature-free mixture at equal cost.

| Trial | Repairs at A cost | Repairs at B cost | Lowest cost for at least 264 repairs | Maximum repair margin |
| --- | ---: | ---: | ---: | ---: |
| Change only L2 | 254 | 263 | 5.769 | 9.63 |
| Change only L3 | 257 | 262 | Not reached | 16.92 |
| Preserve original scalar feature selection | 245 | 265 | 5.632 | 12.20 |
| Select training duration by probability loss | 240 | 262 | 5.724 | 3.96 |
| Select training duration across three cost weights | 182 | 268 | 5.616 | 10.83 |
| Train success predictions on the three saved seeds | 251 | 263 | 5.716 | 21.25 |
| Increase the training cost weight | 250 | 253 | Not reached | 8.53 |
| Learn all 33 choices together | 250 | 263 | Not reached | 18.47 |
| Learn 33 choices with probability-loss validation | 253 | 266 | 5.383 | 13.96 |
| Learn 33 choices with original feature selection | 255 | 264 | 5.676 | 20.10 |
| Original selector with validation across three cost weights | 249 | 264 | 5.546 | 8.94 |
| Original selector with probability-loss validation | 262 | 264 | 5.624 | 18.79 |
| Original selector with increased training cost weight | 249 | 249 | Not reached | 11.98 |

Keeping the original predictions and adding the new selector as an optional choice provides the largest observed margin, **22.44 repairs**. Compared with the original 19.38-repair margin, this is an increase of 3.06 repairs. The combined method's full set of evaluated points is retained in `search_controls/preserved_ensemble/evidence/`.

## Feature permutation results and their interpretation

The maximum repair advantage is **22.44 repairs** over the feature-free mixture at equal cost. **2 of 19** shuffled-feature controls reach this advantage. The full-search permutation p-value is **0.15**. The largest control advantage is 27.58 repairs.

Each control searches the same 36,270 evaluated policies across the original router, the direct replacement, ten training variants, three original-selector followups and combined predictors. This accounts for picking a favorable method and operating point within this recorded search. It is more comprehensive than carrying over the original permutation result.

The feature-free comparator includes all 33 original and added choices. The added selectors do not improve its upper frontier, so its expected repair count at the 267-repair candidate's cost is 244.56.

The test checks whether bug features provide an advantage over bug-independent mixtures. It does not test whether the extra three repairs over Policy A are statistically reliable. Treating bug pairs as independent, an exact paired test for three gains and zero losses gives p = 0.25. The incremental gain therefore remains an exploratory finding. The smallest possible p-value with 19 permutations is 0.05. This search also uses previously inspected data, so it is not an untouched-dataset confirmation.

## Check on the saved repeated executions

We applied the already selected policies to the other saved sampling runs without changing their predictors, settings or configuration choices. Repeated executions exist for 623 bugs. Only **462 bugs** have complete selected-patch verdicts for every compared policy in both additional runs. The table uses exactly the same 462 bugs for all policies and all three runs.

| Fixed policy | Run 1 repairs | Run 2 repairs | Run 3 repairs | Mean repairs | Mean cost, PFLOPs per bug |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original A | 218 | 222 | 217 | 219.00 | 4.649 |
| 267-repair candidate | 221 | 222 | 216 | 219.67 | 4.636 |
| 264-repair lower cost candidate | 219 | 222 | 216 | 219.00 | 4.662 |
| 266-repair candidate | 220 | 221 | 214 | 218.33 | 4.649 |
| Original B | 219 | 232 | 231 | 227.33 | 5.094 |
| 268-repair single predictor candidate | 219 | 231 | 228 | 226.00 | 4.958 |

The 267-repair candidate gains three repairs over A on the first run of this subset, ties A on the second, and loses one on the third. Its improvement does not consistently repeat. The 268-repair candidate offers a different cost/repair tradeoff, but it does not retain its primary-run repair advantage over B on the additional runs.

Execution costs have wider coverage than patch verdicts. Across the 620 bugs with complete selected-run costs for all policies, the lower cost candidate has a mean cost of 4.793, compared with A's 4.868. This confirms a cost saving on those records. Complete repair comparisons cover a smaller set, so these cost and repair results must not be combined into a claim about all 623 bugs. The repeated runs use the same bugs and are not an independent dataset.

## Cost accounting and validation

Routing uses predicted costs. Evaluation uses the selected configuration's recorded prefix costs plus the original embedding charge. The cost values are FLOP estimates derived from recorded executions. The raw features and embeddings are extracted once and shared by the two success predictors.

The original cost convention does not separately charge the small prediction networks' inference operations. It is retained here. The new selector uses the same generation prefix and returns one patch without consulting passing verdicts. Verification verdicts are used afterward to score that selected patch.

The audit checks that original outcomes and costs are unchanged, the additional choices have the same prefix costs as their originals, and accelerated observed predictions exactly match the uncached runs. It also reproduces the original A/B choices on this Windows computer. The complete control audit checks repository isolation, source hashes and every policy's score against the recorded costs and outcomes.

## Recommendation for the paper

Keep the current version as the paper's main experiment. The new selector provides a small observed gain, but the improvement does not consistently repeat. The expanded permutation test does not establish clear statistical support after accounting for this larger search. Its scope is broader than the original router's test. The additional predictor also adds complexity to the method.

The 267-repair point is useful as an exploratory extension because it preserves all repairs from Policy A at approximately the same cost on the primary run. The 268-repair variant is a simpler exploratory option if retaining one success predictor is important, although it operates at a higher cost. Neither currently provides a clear, consistently better replacement for the paper's main result.

These results should be presented as separately evaluated extensions. The original paper and experiment remain unchanged. Before replacing the paper's main result, the method description must identify the extra selector choices and, for the combined method, the additional predictor. The small gain over the original router should be described as observed on this dataset.

See `METHOD.md` for the algorithm and test scope, `README.md` for rerun instructions, and `audit/*_decisions.csv` for individual bug decisions. The comparison figure is available in `figures/observed_comparison.png` and as an editable SVG.
