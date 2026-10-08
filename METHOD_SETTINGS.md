# Recorded method settings

## Cohort and folds

The baseline-test and gold-patch gate retained 475 of 500 Verified bugs and 265 of 266 Pro bugs. Available seed-1 runs cover 474 Verified and 259 Pro bugs. Their union has 733 bugs from 15 repositories. The original 623 and added 110 bugs are pooled. Each outer fold holds out one repository. This is not a separate sealed final test.

The catalogue has three scaffolds, three dense model tiers, and three budgets. The 27 columns use IDs such as `acr-qwen38@L3`. `acr` means AutoCodeRover. `agentless` is procedural. `sweagent` is a full agent. Gemma is the inexpensive tier, Devstral the coding specialist, and Qwen3.8 the ceiling tier.

## Replay and verification

- Run each repair system once at its maximum budget. Reuse its recorded states for L1 and L2.
- For agentic systems, select the latest patch at or before the cap. A terminal empty SWE-agent submission clears the patch. Charge the smaller of final-run FLOPs and the cap. An early end reuses its final state and full-run cost.
- Agentless L1, L2, and L3 use prefixes of one, three, and five samples. Select the earliest unique modal normalized patch if it occurs at least twice. Otherwise select the first available patch. Charge cumulative prefix FLOPs.
- Verify only the selected patch at each budget. A missing verdict is unknown. A larger budget can select another patch and reverse a success.

Agentic caps are PFLOPs:

| Scaffold / model | L1 | L2 | L3 |
|---|---:|---:|---:|
| AutoCodeRover / Gemma | 0.475008 | 0.780777 | 3.034729 |
| AutoCodeRover / Devstral | 1.206577 | 2.569298 | 8.847159 |
| AutoCodeRover / Qwen | 1.607345 | 3.044735 | 16.531846 |
| SWE-agent / Gemma | 5.191355 | 11.460753 | 29.472841 |
| SWE-agent / Devstral | 14.468588 | 16.850780 | 25.325589 |
| SWE-agent / Qwen | 16.212531 | 21.958700 | 38.572514 |

An earlier 130-bug pilot set these caps at cost percentiles 25, 50, and 95. The caps stay fixed across the later pooled folds. Pilot repositories can occur in a later held-out fold.
The full-precision values are in [data/agentic_caps.csv](data/agentic_caps.csv).

## Features

Issue terms retrieve Python files at the exact base commit. Files above one megabyte and symlinks are excluded. Retrieval ranks by a BM25-style lexical score with path bonuses. It selects up to eight files and matching line fragments.

The success predictor starts with 78 scalar candidates: 69 static and nine retrieval signals. Within each training fold, a repository-stability score selects 16. A frozen 595,776,512-parameter encoder embeds the issue and retrieved code. Concatenation, difference, and product give 4,096 coordinates. Training-fold SVD reduces them to 64. The predictor receives 80 values.

The cost predictor appends all 78 scalar candidates and 75 additional descriptors to those 80 values. It receives 233 coordinates. The selected 16 scalars occur again in the appended block. This duplication is in the saved implementation. Imputation, centering, scaling, SVD, and selection use training data only.

## Success and cost models

The success model uses seed-1 binary outcomes. Its shared bug encoder is 80 → 64 → 64 with ReLU, dropout .2, and final tanh. Separate gain and loss heads combine nine repair-system vectors with 27 budget adjustments. The reference head predicts success for the training reference. A configuration's probability combines the reference and its gain/loss probabilities.

The training objective is decision regret plus .25 × classification and regularization loss. Utility is outcome minus .005 × cost in PFLOPs. Softmax temperature is .05. Only complete rows enter decision regret. AdamW uses learning rate .003, weight decay .01, and clipped gradient norm five. Inner repository folds select up to 100 epochs. The outer refit uses their median selected epoch count. The seed is `1509 + 10 × outer_fold + inner_group`; the outer refit uses inner group 3.

The cost model has 64 extremely randomized trees, depth at most five, leaf size at least ten, and feature fraction .7. Its prediction is .75 × forest plus .25 × training configuration mean, floored at .02 PFLOPs. Three variants use seed-1 costs, available repeated costs, or a blend with outcome-conditioned means. Success probabilities stay fixed across these cost variants.

Repair-model FLOPs use `2 × active parameters × logged tokens`. Parameter constants are 11,907,350,320 for Gemma, 23,572,403,200 for Devstral, and 26,895,998,464 for Qwen. Embedding FLOPs use twice 595,776,512 times padded issue and code tokens. The token limits are 384 and 640. Attention arithmetic, CPU work, and verification are outside this total.

Seed-1 repair calls use sampling. Gemma records temperature 1, top-k 64, top-p .95. Qwen records temperature 1, top-k 20, top-p .95. Devstral records temperature .15. The call seeds derive from repair seed 1. Logged serving flags remain the execution source of truth.

## Policy search and controls

The saved search has 69 rules across five families. Three cost variants give **207 policies**. Let `p_j` and `c_j` be predicted repair probability and PFLOP cost. Let `r` be the training reference.

| Family | Decision | Grid | Rules |
|---|---|---|---:|
| Utility | Maximize `p_j − λ c_j`; decline at a nonpositive maximum. | λ = 0, .001, .002, .005, .01, .02, .03, .04, .05, .06, .08, .10, .12, .16, .24, .32. | 16 |
| Near maximum | Choose the cheapest `j` with `p_j ≥ max(p) − ε`; decline if `max(p) ≤ t`. | ε = .005, .01, .02, .04, .08; t = 0, .1, .2. | 15 |
| Probability/cost ratio | Maximize `p_j / (1 + c_j)^γ`; decline if `max(p) ≤ t`. | γ = .05, .1, .2; t = 0, .1, .2. | 9 |
| Protect reference repairs | Maximize `(1 − p_ref) gain_j − a p_ref loss_j − w(c_j − c_r)`. Reference score is zero. | w = .001, .005, .01, .02; a = 1.5, 2. | 8 |
| Normalized utility | Maximize `κ p_j − (1 − κ)c_j / c̄_max`; decline at a nonpositive maximum. | κ = .05 to .95 in steps of .05, then .99 and 1. | 21 |

The three predicted-cost variants use seed-1 costs, available repeated costs, and an outcome-conditioned blend. The full evaluated settings are in `results/observed.json`.

Repair-first and cost-first policies are chosen inside training repositories. Policy A and B are selected from the evaluated curve. Each of 19 controls permutes full feature vectors within repositories. It refits the pipeline and repeats the same 207-policy search. The rank statistic is the largest repair margin above the feature-free mixture frontier.
