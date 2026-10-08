# What changed and why

## The patch selection rule

The original Agentless rule selects the most frequent normalized patch in a prefix. If no patch repeats, it selects the earliest available patch. The prefixes contain one, three and five samples at L1, L2 and L3.

The proposed rule retains the repeated-patch rule. When no patch repeats, it selects the first available sample among samples 2 and 3 at L2, and among samples 4 and 5 at L3. If those additional samples contain no usable patch, it falls back to the original choice. Repeated patches are identified without consulting verification verdicts.

Both rules use the same generation prefix and its recorded cost. They return one patch. The new rule changes which patch is returned, rather than granting access to passing verdicts during selection.

## Why the direct replacement did not help the router

The new rule increases the number of bugs repaired by at least one saved configuration from 355 to 364. However, additional repair opportunities do not guarantee that a trained router will select them. Changing the target outcomes also changes feature selection, fitted success probabilities and training duration.

We tried ten separately recorded changes to determine which parts of training and routing could make use of these opportunities. These include changing only L2 or L3, retaining the original feature selection, using a different validation criterion, using repeated training outcomes, changing the cost weight, and retaining both patch selectors as choices. Three followups retain the original patch rule and change training alone. They were added after observing that the 268-repair point uses no changed L2/L3 choice. All unsuccessful trials remain available.

## The candidate that preserves the current router

The best repair-margin candidate keeps the original success predictions for the 27 configurations, the original reference success prediction, and the original cost forecasts. An additional success predictor learns the outcomes of the proposed patch selector. Both predictors reuse the same raw scalar features, frozen embeddings and repository splits. Each training fold can retain a different subset of 16 scalars for its success predictor.

For this additional predictor, training duration is chosen using validation regret averaged across cost weights 0.005, 0.02 and 0.04. This allows validation to consider more than one repair/cost tradeoff. The training loss itself retains the original cost weight of 0.005.

The router can choose from the original 27 configurations and six additional Agentless choices at L2 or L3. Each additional choice has the same generation cost as its corresponding original choice. The difference is its patch selector.

An additional choice is eligible when its predicted success probability exceeds that of the corresponding original configuration by at least 0.10. The original choices always remain eligible. The router then uses the original utility rule with cost weight 0.04 and the original repeated-run cost forecaster.

The added predictor supplies conditional gain and loss probabilities. To place both components on the same reference prediction, the additional choice's probability is calculated as follows:

```
success probability = reference probability * (1 - loss probability)
                    + (1 - reference probability) * gain probability
```

For the recommended 267-repair candidate, original probabilities are kept exactly. There is no blending of the original configuration predictions. Eligibility and the final choice use predicted probabilities, never held-out repair verdicts.

This candidate uses an additional success predictor. It therefore requires a small extension of the original method description if adopted in the paper. It must not be described as the unchanged original router.

## Cost accounting

Predicted costs guide selection. Reported costs are calculated from the selected configurations' recorded generation-prefix costs and the original embedding-extraction charge. These are FLOP estimates derived from execution records, rather than measurements of hardware FLOP counters.

The two success predictors share the already extracted raw features and embeddings. We charge embedding extraction once, consistent with the original evaluation. The original accounting does not separately charge the small prediction networks' inference operations. This convention also applies to the additional network. No new repair execution or embedding model call is performed in this analysis.

## Which choices were explored

The ten initial training variants and three followups each have the original 207 routing policies: 69 routing rules and three cost forecasters. Their three policies selected using inner training folds are also included. For the combined predictors, we try four blend weights (0, 0.1, 0.25, 0.5), four probability thresholds (0, 0.03, 0.06, 0.10), the same 69 rules, and the same three cost forecasters. This gives 3,312 policies per additional predictor and 33,120 combined policies in total. The original router and earlier direct replacement are included as well, for 36,270 evaluated policies in each draw.

The thresholds, predictor choice and reported operating points were inspected during this exploratory search. They were not chosen by a separate untouched test set. The permutation comparison repeats the whole recorded policy search to account for selecting a favorable point among these candidates.

## Permutation procedure

In each of 19 controls, the whole feature vector is reassigned among bugs within the same repository. Repair outcomes and recorded costs stay attached to the original bugs. All success predictors, outcome-dependent feature selections and cost predictors are fitted again using the same repository splits. The same shuffled assignment is used by every candidate in a control.

The statistic is the maximum repair advantage over the feature-free mixture at equal cost, across the original router, the earlier direct replacement, all thirteen training variants, their policies selected using training folds, and all combined policies. The feature-free mixture may use all 33 choices, including the new selectors. Its values are expected repair counts from bug-independent mixtures, rather than observed repairs by a deterministic router.

The p-value is `(1 + number of controls reaching the observed maximum) / 20`. With 19 controls, the smallest possible p-value is 0.05. This test covers the method and parameter candidates recorded in this search. It does not establish performance on an untouched dataset or account for every previous historical experiment.

## Reusing calculations safely

The Windows run caches the SVD projection within each training repository subset. A permutation within a repository preserves the set of feature vectors in each subset, so this unsupervised projection can be reused. Outcome-dependent scalar feature scores are recalculated in every fit.

Cost forests are reused only when the ordered training features, ordered cost targets, forest parameters and library version are identical. A different assignment of features to costs produces a different cache key. Both changes reduce repeated work without changing the observed predictions. Exact numerical comparisons with the uncached observed runs and with an uncached cost forest are saved in `audit/observed_audit.json`.

All work is saved under `additional_experiments`. Original source files, matrices, outcomes and paper files are preserved.
