# Baseline adaptations

All adaptations use the same 733 bugs, recorded repair runs, costs, and repository-held-out splits. Training uses available verified repeats; unknown outcomes are masked. Benchmark verdicts score decisions but never trigger continuation. Every method pays the common feature charge. BERT-based methods also pay for issue encoding.

| Method | Adaptation and departure from the source method | Search |
|---|---|---|
| Triage | A random forest chooses a model tier from the same 80 inputs as our router. AutoCodeRover and its largest budget are fixed. Verification-based fallback is disabled. | 101 tier thresholds. |
| RouteLLM | The released matrix-factorization model learns pairwise preferences from verified repair outcomes. Local BERT issue embeddings replace its query encoder. A threshold chooses between the cheapest and highest-repair training configurations. | 101 thresholds. |
| IRT-Router | The released MIRT model uses 25 latent dimensions, BERT issue and configuration descriptions, and five-neighbor warm-up. Predicted success and normalized training-mean cost choose one configuration. Decline is disabled. | 101 cost preferences. |
| FrugalGPT | The released optimizer selects up to three configurations and stage thresholds. A logistic scorer uses BERT issue embeddings, generated-patch term frequencies, and response size in place of its DistilBERT scorer. Patch content can trigger continuation; every attempt is charged. | 51 validation cost limits. |

Triage's label is the cheapest tier with majority verified success; it defaults to the strongest tier if none has majority success. Its forest has 200 trees, minimum leaf 5, and square-root feature sampling. RouteLLM uses 128 latent dimensions, Adam learning rate `.0003`, batch size 64, and ten epochs. IRT-Router uses Adam learning rate `.002`, batch size 512, nine epochs, and warm-up weight `.3`. FrugalGPT uses 8,192 unigram/bigram TF-IDF features, logistic `C=1`, and a 40-point confidence quantile search. Only its accepted or final configuration counts as a repair.

RouteLLM excludes tied pairwise outcomes and uses weight decay `.00001`. IRT-Router uses masked mean pooling and normalizes each BERT vector separately. FrugalGPT trains its response scorer without the inner validation repositories, uses all eligible generated patch text, and searches 51 cost limits from `.1` to `2.6` times the training reference cost. Its final optimizer refinement and continuation rule use generated responses, never benchmark verdicts.

The source revisions used for the released methods are RouteLLM `0b64fdafe049e596a3f5657c219329f24af24198`, IRT-Router `e8f258ced4ec3c40d795403603acd8c1cdfb994d`, and FrugalGPT `2b23e6acbd4b39f71912816640dcc59e45aa4b5e`. Triage specifies task signals but no classifier implementation.

| Selected setting | Repairs | Inconclusive outcomes | PFLOPs/bug |
|---|---:|---:|---:|
| Triage, threshold 0.43 | 260 | 0 | 5.760 |
| RouteLLM, threshold 0.89 | 263 | 0 | 5.752 |
| IRT-Router, preference 0.79 | 215 | 2 | 2.809 |
| FrugalGPT, cost ratio 0.90 | 239 | 1 | 5.500 |

Each row maximizes confirmed repairs within the fixed-reference cost, then minimizes cost. [All settings](results/baseline_sweeps.csv), [per-bug actions](results/baseline_decisions.npz), and [full-precision values](results/paper_numbers.json) are supplied. The [same-input logistic control](results/predictor_comparison.csv) uses the router's 80 features and reaches 266 repairs at its maximum-repair setting.
