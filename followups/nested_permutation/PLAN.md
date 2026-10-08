# Training based selection of the optional patch selector

This followup checks whether a smaller, training based decision procedure improves the robustness of the optional Agentless patch selector. The existing paper, results and control files remain unchanged.

## Decisions fixed before this followup produces results

The saved 15 outer repository folds and 19 within repository feature permutations are retained. All ten existing auxiliary predictors remain in the training menu. No permutation is excluded, replaced or rerun with a favorable seed. There is no new repair execution.

For each held out repository, selector settings are chosen only from saved inner validation predictions on the other repositories. The held out repair outcomes and costs do not enter this choice. Model fitting, feature selection, cost fitting and inner predictions have already been repeated for every feature permutation. This followup reuses those exact predictions.

The same three procedures are evaluated on observed features and every control:

1. **Preserve the original predictor.** Keep original configuration probabilities and the original repeated execution cost forecaster (cost index 1). Choose the auxiliary predictor and probability threshold using inner validation utility. The original router with no added selector is a candidate.
2. **Prefer a smaller change within one standard error.** Use the same menu as procedure 1. Estimate uncertainty in the best candidate's improvement over the original using a delete one repository jackknife. Among candidates within one standard error of the best inner utility, prefer the candidate that changes the fewest original routing decisions. The original router can therefore be retained when the estimated benefit is small.
3. **Select prediction blending inside training.** Choose the auxiliary predictor, blend weight, threshold and one of the three original cost forecasts using inner validation utility. Include original router candidates for all three cost forecasts.

All procedures use the 16 existing utility cost weights: 0, .001, .002, .005, .01, .02, .03, .04, .05, .06, .08, .10, .12, .16, .24 and .32. For each weight, maximize mean recorded repair outcome minus that weight times recorded execution cost on a common set of training bugs with all 33 outcomes and costs available. Feature extraction charges are shared by all candidates, so they do not change the training ranking. Ties prefer lower cost, fewer changes and then the original candidate order.

The existing four thresholds (0, .03, .06, .10) and four blend weights (0, .10, .25, .50) are used. No new numeric range is selected from test results. A selector always returns one patch and does not consult its passing verdict. Routing continues to use predicted costs. Evaluation uses recorded prefix FLOP estimates plus the embedding charge.

## Evaluation and reporting

The primary statistic remains the maximum repair advantage over the same 33 choice feature free mixture at equal cost. Every control receives all three nested procedures and all 16 cost weights. The final search adjusted result includes the earlier 36,270 policies and these 48 additional policies in each draw. Method specific permutation results are secondary descriptions and cannot replace the broader search result after this data has been inspected.

The permutation p value is (1 + controls reaching the observed statistic) / 20. The previous p value of .15 is retained as the result of the previous search. A lower p value is an outcome to check, not a condition for retaining a method. All unsuccessful results are saved.

If the primary result does not improve, report that plainly and recommend retaining the current main experiment. Do not keep changing the test or discard controls to reach .05. This remains exploratory work on previously inspected data.

## Why select inside training

Selecting settings from the held out results can overstate their performance. Nested cross validation moves that choice into the training data: [Varma and Simon, 2006](https://doi.org/10.1186/1471-2105-7-91). The plus one permutation calculation follows [Phipson and Smyth, 2010](https://doi.org/10.2202/1544-6115.1585).
