# Baseline adaptations

These are strategy adaptations on the same 733 bugs and 27 recorded configurations. They are not reruns of the original systems. Every fit holds out one repository. Training success targets average available verified primary and repeated executions. Missing verdicts are masked. Configuration mean costs and cheapest-arm choices use outer-training data only. All policies pay the same feature charge as the proposed router.

## Shared feature processing

Triage uses all 78 issue, code, and retrieval descriptors. The other adaptations use 281 inputs: 78 original descriptors, 75 additional descriptors, and a 128-coordinate signed random projection of the 4,096-coordinate semantic vector. Projection seed: 220922. This is a proxy for each source study's signals, not an identical input set. Logistic heads use training-only median imputation and standardization, `C=0.1`, and up to 3,000 iterations. Available repeated binary labels are weighted so each bug/configuration has equal total weight.

## Decisions and searches

| Adaptation | Decision | Search |
|---|---|---|
| Triage | Three logistic success heads for AutoCodeRover L3 with Gemma, Devstral, or Qwen. Choose the largest predicted success minus `lambda ×` training-mean cost. | `lambda`: 0, .002, .005, .01, .02, .04, .08, .16, .32, .64. |
| RouteLLM | A logistic classifier predicts success of the cheapest training-mean configuration versus the fixed reference. Use the cheap configuration when its score reaches the threshold. | Threshold 0 to 1 in steps of .05. |
| FrugalGPT | One logistic confidence head per configuration. Attempt configurations in training-mean cost order until confidence accepts or the catalogue ends. Charge every attempt separately. | Threshold .05, .10, .15, .20, .25, .30, .40, .50, .70, 1.01. |
| IRT-Router | A `281 → 64 → 16` encoder with ReLU, dropout .2, and Tanh learns 27 skill vectors and biases. Choose the largest predicted success minus `lambda ×` training-mean cost. Always attempt one configuration. | `lambda`: 0, .0005, .001, .0015, .002, .003, .004, .005, .0075, .01, .015, .02, .03, .04, .06, .08, .12, .16. |

IRT-Router uses masked binary cross-entropy and the mean verified success fraction, AdamW learning rate .003, weight decay .01, 300 epochs, and seed 220922. FrugalGPT's verifier outcomes do not control escalation. A missing cost record makes a setting unevaluable; it is never charged as zero. Its sequential charges can include several budget levels from one recorded trajectory.

## Displayed settings

| Adaptation | Setting | Confirmed repairs | Unknown | PFLOPs/bug |
|---|---:|---:|---:|---:|
| Triage | `lambda=0` | 255 | 0 | 5.739103 |
| RouteLLM | `threshold=.85` | 263 | 0 | 5.715659 |
| IRT-Router | `lambda=.005` | 205 | 21 | 5.391341 |
| FrugalGPT | `threshold=.30` | 134 | 10 | 52.845605 |

The first three settings maximize confirmed repairs within the fixed-reference cost, with lower cost breaking ties. No FrugalGPT setting meets that cost; its displayed row has the most confirmed repairs among settings without an absent selected cost record. Higher thresholds have up to 176 repairs, but each selects one absent cell. [results/baseline_sweeps.csv](results/baseline_sweeps.csv) gives all 59 settings. [results/baseline_decisions.npz](results/baseline_decisions.npz) and [results/baseline_forecasts.npz](results/baseline_forecasts.npz) give per-bug actions and scores.
