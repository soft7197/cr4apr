# Baseline adaptations

All adaptations use the same 733 bugs, recorded repair runs, costs, and repository-held-out splits. Training uses available verified repeats; unknown outcomes are masked. Benchmark verdicts score decisions but never trigger continuation. Every method pays the common feature charge. BERT-based methods also pay for issue encoding.

| Method | Implementation in this study | Settings searched |
|---|---|---|
| Triage | We train a random forest to choose a model tier from the router's 80 inputs. AutoCodeRover and its largest budget are fixed. Verification-based fallback is disabled. | 101 tier thresholds. |
| RouteLLM | The released matrix-factorization model learns pairwise preferences from verified repair outcomes. BERT embeddings of issue text replace its query encoder. A threshold chooses between the cheapest and highest-repair training configurations. | 101 thresholds. |
| IRT-Router | The released MIRT model uses 25 latent dimensions, BERT issue and configuration descriptions, and warm-up from five nearest neighbors. Predicted success and normalized training-mean cost choose one configuration. Decline is disabled. | 101 cost preferences. |
| FrugalGPT | The released optimizer selects up to three configurations and stage thresholds. A logistic scorer uses BERT issue embeddings, generated-patch term frequencies, and response size in place of its DistilBERT scorer. Patch content can trigger continuation; every attempt is charged. | 51 validation cost limits. |

Training details:

- **Triage:** The training label is the cheapest tier with majority verified success, or the strongest tier if none has majority success. The forest has 200 trees, minimum leaf size 5, and square-root feature sampling.
- **RouteLLM:** The model has 128 latent dimensions. Adam runs for ten epochs with learning rate `.0003`, weight decay `.00001`, and batch size 64. Tied pairwise outcomes are excluded.
- **IRT-Router:** Adam runs for nine epochs with learning rate `.002` and batch size 512. Warm-up weight is `.3`. BERT vectors use masked mean pooling and separate normalization.
- **FrugalGPT:** The scorer uses 8,192 unigram/bigram TF-IDF features and logistic `C=1`. It trains without the inner validation repositories and uses all eligible generated patch text. A 40-point confidence quantile search and 51 cost limits from `.1` to `2.6` times the training reference cost set the cascade. Optimizer refinement and continuation use generated responses, never benchmark verdicts. Only the accepted or final configuration counts as a repair.

| Selected setting | Repairs | Inconclusive outcomes | PFLOPs/bug |
|---|---:|---:|---:|
| Triage, threshold 0.43 | 260 | 0 | 5.760 |
| RouteLLM, threshold 0.89 | 263 | 0 | 5.752 |
| IRT-Router, preference 0.79 | 215 | 2 | 2.809 |
| FrugalGPT, cost ratio 0.90 | 239 | 1 | 5.500 |

Each row maximizes confirmed repairs within the fixed-reference cost, then minimizes cost. [All settings](results/baseline_sweeps.csv), [per-bug actions](results/baseline_decisions.npz), and [full-precision values](results/paper_numbers.json) are supplied. In the sweep CSV, `index` selects the matching row of each `*_actions` array; action `-1` means decline. `frugalgpt_execution` charges all cascade attempts. The [same-input logistic control](results/predictor_comparison.csv) uses the router's 80 features and reaches 266 repairs at its maximum-repair setting.
