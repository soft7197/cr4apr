# Baseline implementation choices

These are **strategy adaptations** on the released matrix. They are not full reruns of the original systems. Each uses the same 733 bugs, 15 held-out repository folds, seed-1 outcome target, and FLOP accounting. The settings below match `retrain/related_baselines.py` and `results/related_baselines.json`.

## Shared inputs and scoring

- Success training excludes the held-out repository. Unknown outcomes are masked.
- Triage uses issue and code descriptor columns with `pub_` or `code_` prefixes.
- Other adaptations use 78 original scalars, 75 added descriptors, and 128 semantic coordinates. A fixed ±1 projection maps the 4,096-dimensional semantic vector to 128 coordinates. Its seed is 220922. It is not the router's fitted SVD.
- Logistic models use median imputation, standardization, `C=0.1`, and at most 3,000 iterations.
- Each baseline uses pooled configuration mean costs from all 733 bugs. This includes the held-out repository. The proposed router's cost predictor uses training repositories only. This difference limits architectural conclusions.
- All baseline policies pay the embedding fee. Reported repair counts credit only known successful selected patches. Unknown selections still incur logged cost.

## Adaptations and grids

| Adaptation | Decision | Sweep |
|---|---|---|
| Triage-style | Fit three logistic repair classifiers. Choose Gemma, Devstral, or Qwen at fixed AutoCodeRover L3 by predicted success minus λ × pooled cost. | λ = 0, .002, .005, .01, .02, .04, .08, .16, .32, .64. |
| RouteLLM-style | Fit one logistic classifier for the weak choice. Use `acr-gemma@L1` when its predicted success reaches a threshold. Otherwise use the fixed reference, `acr-qwen38@L3`. | Threshold 0 to 1 in steps of .05. |
| FrugalGPT-style | Score all 27 configurations. Try them in pooled mean-cost order. Accept when predicted confidence reaches the threshold; charge each attempted cell. Skip unknown cells. | Threshold .05, .10, .15, .20, .25, .30, .40, .50, .70, 1.01. |
| IRT-Router-style | Fit a shared 281 → 64 → 16 bug encoder with a skill vector and bias per configuration. Choose the largest predicted success minus λ × pooled cost. No decline. | λ = 0, .0005, .001, .0015, .002, .003, .004, .005, .0075, .01, .015, .02, .03, .04, .06, .08, .12, .16. |

The IRT encoder uses ReLU, dropout .2, and final tanh. AdamW uses learning rate .003 and weight decay .01 for 300 full-batch updates. The seed is 220922. Missing outcomes are masked in binary cross-entropy.

FrugalGPT's adaptation can charge several replay levels from one source trajectory as separate attempts. Its cost is specific to that protocol. It does not stop because the benchmark verifier says an earlier patch passed; its confidence rule controls escalation. It does not reproduce the original study's model profiles or query warm-up.

## Saved outcomes

| Adaptation | Repairs | PFLOPs/bug | Shown setting |
|---|---:|---:|---|
| Triage-style | 254 | 5.451 | Highest repair count within fixed-reference cost; lower cost breaks ties. |
| RouteLLM-style | 263 | 5.748 | Same selection rule. |
| IRT-Router-style | 188 | 5.228 | Same selection rule. One selected outcome is unknown. |
| FrugalGPT-style | 173 | 99.566 | Highest repair count in its saved sweep. No setting is within fixed-reference cost. |

The full settings and their counts, costs, declines, unknowns, and margins are in [results/baseline_sweeps.csv](results/baseline_sweeps.csv). The previous companion note named Agentless/Gemma L1 as RouteLLM's weak choice. The saved baseline code and JSON select `acr-gemma@L1`. This document follows the saved run.
