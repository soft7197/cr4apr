# Recorded method settings

## Data and replay

The cohort has 474 Verified and 259 Pro bugs from 15 repositories. Nine repair-system choices combine AutoCodeRover, Agentless, and SWE-agent with Gemma, Devstral, and Qwen. Each has three budget levels. Agentless levels use the first 1, 3, and 5 sampled candidates. Agentic levels replay candidates within fixed model/scaffold cost caps. A level succeeds if any candidate within its boundary passes verification. The full prefix or capped-run cost is retained even when a passing candidate appears earlier. [data/agentic_caps.csv](data/agentic_caps.csv) gives the caps.

The earlier 130-bug pilot set agentic caps at its 25th, 50th, and 95th cost percentiles. The caps were fixed before the pooled repository-held-out evaluation. Pilot repositories can appear later as held-out repositories; the catalogue was developed adaptively.

## Features and fitting

The success and cost predictors receive the same 80 inputs: 16 training-selected scalars from 78 candidates and 64 training-only SVD coordinates from a 4,096-coordinate semantic vector. The scalar split averages about 13 issue/code and three retrieval signals; it varies by fold. Issue and source embeddings use the frozen Qwen3-Embedding-0.6B encoder. Its 1,024-coordinate issue and code vectors, their difference, and their elementwise product form the semantic vector. Retrieval uses issue terms and source at the base commit, with up to eight Python files. Scalar selection, imputation, normalization, and SVD are fitted inside each training subset. Standardized values are clipped to `[-8, 8]`.

The ordered MIRT base has nine 80-dimensional skill vectors, nine first-budget intercepts, and 18 positive-increment parameters. L-BFGS runs up to 200 iterations. Three inner repository groups select bug or repository weighting and skill penalty from `.001, .01, .1, 1` by log loss. Targets average available verified primary and repeated outcomes.

The MLP maps `80 → 16 or 32 → 16` with Tanh and dropout .1. Nine sets of three learned skill vectors correct the first-budget logit and the two later positive increments. The base is frozen during correction fitting. The correction penalty is `.1` or `1` times mean squared logit change. AdamW uses learning rate .003, weight decay .01, gradient clip 5, and up to 200 epochs. Inner checks run every ten epochs, with four-check patience and `1e-6` improvement tolerance. Outer refits use the median selected inner epoch. Seeds are `1509 + 10 × fold + inner group`.

The cost predictor fits one 64-tree ExtraTrees regressor for all 27 costs. It uses maximum depth 5, minimum leaf 10, feature fraction .7, and seed 220922. The forecast is `.75 × tree + .25 × training mean`, floored at .02 PFLOPs.

## Routing and selection

For configuration `j`, utility is `p_j - lambda × c_j`, where `p_j` and `c_j` are predicted repair probability and execution cost. Select the highest utility. Decline when that utility is nonpositive or its probability is below threshold `t`. Predicted costs decide; recorded costs score the held-out action. A declined bug still pays the feature charge.

The full descriptive curve enumerates all utility decision intervals and selected-probability cutoffs. Policy A minimizes recorded cost subject to at least 263 confirmed repairs. Policy B maximizes confirmed repairs and breaks ties by cost. Both are chosen from the evaluated curve. The validation repair policy maximizes inner repairs at no more than inner fixed-reference cost. The validation cost policy minimizes inner cost at at least inner fixed-reference repairs. A non-improving validation rule falls back to the fixed reference without a feature charge.

Within-repository feature permutations shuffle complete scalar/semantic rows and embedding charges. Outcomes, execution costs, repeats, and splits stay fixed. Each draw repeats fitting and full preference search. The statistic is the maximum repair advantage over the feature-free frontier at equal cost. All three batches and all 57 statistics are retained.
