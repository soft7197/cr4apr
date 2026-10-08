# Followup permutation results

## Primary result

The complete recorded search gives **p = 0.15**. **2 of 19** shuffled-feature controls reach the observed maximum repair advantage of **22.44 repairs** over the equal-cost feature-free mixture. The largest control advantage is 27.58 repairs.

The primary test retains the earlier 36,270 policies and adds all 48 policies from this followup to every draw. The resulting scope is 36,318 policies per draw. No control, unsuccessful method or old result was removed.

## Results of training based selector choice

Each entry below is the evaluated point with the largest feature-free repair advantage for that procedure. Each control receives the same search over 16 cost weights.

| Procedure | Repairs | Mean PFLOPs per bug | Repair advantage | Method specific p |
| --- | ---: | ---: | ---: | ---: |
| Preserve original predictions | 260 | 4.779 | 21.03 | 0.05 |
| Prefer fewer changes within one standard error | 263 | 4.961 | 19.57 | 0.05 |
| Select prediction blending inside training | 249 | 4.479 | 17.38 | 0.05 |

The method specific p values describe narrower comparisons. They do not replace the primary result after the larger search and its outcomes have been inspected.

Among these training selected procedures, none of the 19 controls reaches the largest observed feature advantage, giving a secondary p = .05 for their combined 48 point search. This evidence belongs to the new training selected curves. It cannot be attached to the earlier 267 repair point.

The conservative procedure's 263 repair point uses 4.961 PFLOPs per bug. It matches the strongest fixed configuration's total repair count while using 13.88% less cost. Compared with original Policy A, it changes ten choices, gains one repair and loses two, for one fewer repair overall. The maximum advantage procedure repairs 260 bugs at 4.779 PFLOPs, compared with the mixture's 238.97 at that cost. These are alternative cost/repair tradeoffs, not improvements that retain the 267 repair total.

## What changed

For every held out repository, the auxiliary predictor and selector threshold are now chosen using only inner validation predictions from the training repositories. One procedure also prefers the smaller change when estimated gains are uncertain. A third selects the prediction blend and cost forecast inside training. The same procedure is applied to every shuffled-feature control. All saved model fits, feature selection and cost fits are reused from the complete previous controls.

Routing uses predicted probabilities and predicted costs. Evaluation uses the selected single patch's recorded outcome and recorded prefix FLOP estimate, plus the embedding charge. No passing verdict is used to select a patch. Original experiment and paper files remain unchanged.

## Interpretation

This followup does not produce a search adjusted p value as small as the original paper's .05. The new 267 repair point remains an observed exploratory improvement; its permutation evidence cannot be reported as .05. Keep the current paper experiment as the main result, or describe the optional selector extension with its actual broader permutation result.

A permutation p value tests the feature advantage over bug-independent mixtures. It does not directly establish the reliability of the extra three repairs over Policy A. The earlier repeated execution check already found that the three repair gain does not repeat consistently.

## Files

`PLAN.md` states the fixed method and test decisions. `results.json` contains all observed and control scores. `folds/` records every training choice and source hash. `audit.json` verifies decisions, costs, repository isolation and preserved source files.

## Method references

Nested model selection: [Varma and Simon (2006)](https://doi.org/10.1186/1471-2105-7-91). Permutation calculation: [Phipson and Smyth (2010)](https://doi.org/10.2202/1544-6115.1585).
