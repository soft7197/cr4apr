# Method settings

## Outcomes and cost

The cohort contains 474 SWE-bench Verified and 259 Pro bugs from 15 repositories. AutoCodeRover, Agentless, and SWE-agent each run with Gemma 4 12B, Devstral Small 2 24B, and Qwen3.8-27B at three budgets. [The solve matrix](data/solve_matrix.csv) records the 27 outcomes and costs for each bug.

Agentless budgets use the first 1, 3, and 5 sampled patch candidates. Agentic budgets replay a recorded trajectory to fixed 25th, 50th, and 95th percentile cost caps set before evaluation. [The cap values](data/agentic_caps.csv) are in PFLOPs. A budget succeeds if any candidate within it passes verification. The full prefix or capped-run cost is charged, even after an earlier passing candidate.

Cost is `2 × active parameters × processed tokens / 10^15`. It includes repair inference and issue/code embeddings, including batch padding. It excludes test execution and CPU work. [Active parameter counts](data/active_parameters.csv) are 11,907,350,320 for Gemma, 23,572,403,200 for Devstral, 26,895,998,464 for Qwen, and 595,776,512 for the embedding model. Token counts in [token values](results/token_equivalents.csv) divide repair cost by `2 × active parameters`. The fixed reference is `acr-qwen38@L3`.

Repair runs used a 96 GB RTX PRO 6000 Blackwell GPU and 256 GB of memory. vLLM served Gemma with NVFP4 and Devstral and Qwen with FP8. The SWE-bench harness verified patches in Docker. The main evaluation uses the first execution for each bug and repair system; up to two repeats contribute training labels. Each configuration was executed three times on every bug; [executions 2 and 3](data/executions_2_3.csv) re-score the same decisions.

## Features and predictors

The router uses 16 fixed scalar features and 64 coordinates from a singular-value decomposition (SVD) of the 4,096-value issue/code embedding. [The scalar list](data/fixed_features.csv) and [feature preparation rules](FEATURE_INPUT.md) give the inputs. Retrieval takes up to eight Python files. Scaling and SVD fit only training repositories; standardized values are clipped to `[-8, 8]`.

Leave-one-repository-out evaluation fits on 14 repositories and evaluates on the remaining one. Three intact repository groups select training settings within each fit. The multidimensional item-response (MIRT) base has nine 80-dimensional skill vectors, nine first-budget intercepts, and 18 positive budget increments. L-BFGS runs at most 200 iterations; inner validation selects bug or repository weighting and skill penalty from `.001, .01, .1, 1`. Labels average available verified primary and repeated outcomes.

The correction network has 80 inputs, a hidden layer of 16 or 32 units, and 16 outputs. It uses Tanh and dropout `.1`. It adjusts the first-budget logit and later positive increments while the MIRT base is frozen. AdamW uses learning rate `.003`, weight decay `.01`, gradient clip `5`, and at most 200 epochs. Validation runs every ten epochs with four-check patience. The correction penalty is `.1` or `1` times mean squared logit change.

The cost predictor fits 64 ExtraTrees per configuration, with depth 5, minimum leaf 10, and feature fraction `.7`. Its estimate is `.75 × tree + .25 × training mean`, floored at `.02` PFLOPs.

## Selection

The router scores each configuration with `k × success probability − (1 − k) × predicted cost / 38.5725142739674`. The divisor is the maximum recorded execution cost in PFLOPs. `k` sets the tradeoff between success and cost; `t` is the minimum predicted success probability. The router declines if the best score is nonpositive or its probability is below `t`. Predicted cost selects an action; recorded cost evaluates it. Embedding cost is paid even when declining.

Policy A is the least-cost point on the evaluated curve with at least 263 repairs. Policy B is the highest-repair point, with cost breaking ties. These two points summarize the combined held-out curve. Repair-first validation maximizes repairs within the reference cost; cost-first validation minimizes cost while retaining the reference repair count. Their `k` and `t` settings are selected within training repositories. Feature shuffles reassign complete scalar and semantic rows within each repository, then refit and search with outcomes, costs, and splits fixed.
