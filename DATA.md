# Data

All files use the same order of the 733 bugs and the 27 configurations; in the `.npz` files, `bugs` and `cells` give these orders. Costs are in PFLOPs (10^15 floating-point operations): `2 × active parameters × processed tokens / 10^15`. They cover model inference and embeddings, not test execution.

## Repair outcomes and costs

| File | Content |
|---|---|
| [data/solve_matrix.csv](data/solve_matrix.csv) | One row per bug and configuration (19,791 rows). `outcome`: 1 if a patch within the budget passed the benchmark tests, 0 if not, blank if no conclusive verdict. `status`: `known`, `unknown` (no conclusive verdict) or `absent` (no run). Also `cost_pflops`, `candidate_count`, `passing_patch_sha256`. |
| [data/executions_2_3.csv](data/executions_2_3.csv) | Second and third runs of every bug and configuration (39,582 rows), complete and verified; used for Table 11: `execution`, `outcome`, `cost_pflops`. |
| [data/repeats.npz](data/repeats.npz) | Executions 2 and 3 as available when the predictors were trained (2 × 733 × 27): `Y`, `C`, `known`, `present`. With execution 1 they give the training labels: the fraction of verified executions (up to three) that succeed. |
| [data/agentic_caps.csv](data/agentic_caps.csv) | Cost caps that define the L1–L3 budgets of AutoCodeRover and SWE-agent. |
| [data/active_parameters.csv](data/active_parameters.csv) | Active parameters of the three repair models and the embedding model. |

The first execution has 19,336 known, 452 unknown and 3 absent cells. In executions 2 and 3, every cell has an outcome: a crash or a test run that never finishes counts as not fixed. In execution 1, the costs of 34 Agentless L2/L3 cells were corrected (original values: `C_before_cost_correction` in `results/plot_inputs.npz`); executions 2 and 3 keep the recorded costs.

Executions 2 and 3 exist in two versions. `data/repeats.npz` is the version the predictors were trained on: 33,258 of the 39,582 cells had been run and 28,818 had a verdict. `data/executions_2_3.csv` is the later, complete version: every cell run and verified, with stale AutoCodeRover patches dropped. On the 28,818 cells with a verdict in both, 312 outcomes differ. Training is reproduced from `data/repeats.npz`, Table 11 from `data/executions_2_3.csv`.

## Bug features

| File | Content |
|---|---|
| [data/frozen_input.npz](data/frozen_input.npz) | `scalar`: 78 features per bug (names in `columns`). `semantic`: 4,096-value issue/code embedding. `charge`: feature cost per bug. Also the outcome arrays `Y`, `C`, `known`, `present` and the `repo` and `cohort` (Verified or Pro) of each bug. |
| [data/fixed_features.csv](data/fixed_features.csv) | The 16 scalar features the router uses, with definitions; `index` is the column in `scalar`. |
| [examples/feature_input.json](examples/feature_input.json) | A saved router input (the features of one bug). |

## Trained router and predictions

| File | Content |
|---|---|
| [router/](router/) | `route_new_bug.py` routes a bug; `prepare_new_bug.py` computes its features. |
| [router/models/](router/models/) | `NN.pt` (repair-probability model) and `NN.cost.joblib` (cost model). Model `NN` was trained without one repository, in alphabetical order: `00` ansible/ansible, `01` astropy/astropy, …, `14` sympy/sympy. The router averages all 15. |
| [results/plot_inputs.npz](results/plot_inputs.npz) | Predictions for each bug from the model that did not see its repository: `p[0]` repair probability, `p[1]` the same without the MLP correction, `predicted_cost`, `training_mean_cost`, and the actions of Policy A and B (`actions_A`, `actions_B`; −1 = decline). |
| [results/policy_decisions.csv](results/policy_decisions.csv) | Each policy's choice for each bug, whether it repaired the bug, and its cost. |
| [results/validation_policy_actions.npz](results/validation_policy_actions.npz) | Actions and feature charges of the two validation policies. |
| [results/logistic_predictions.npz](results/logistic_predictions.npz) | Repair probabilities from the logistic-regression comparison. |

## Paper results

| File | Content |
|---|---|
| [results/paper_numbers.json](results/paper_numbers.json) | Every reported number at full precision. |
| [results/router_curve.csv](results/router_curve.csv) | Cheapest routing setting for each repair count: full model, without MLP, logistic regression. |
| [results/three_executions.csv](results/three_executions.csv) | Repairs, cost and savings of each policy in each execution. |
| [results/token_equivalents.csv](results/token_equivalents.csv) | Savings counted in repair-model tokens. |
| [results/configuration_targets.csv](results/configuration_targets.csv) | Cost at 100, 200 and 263 repairs for the full and restricted configuration spaces and for logistic regression. |
| [results/fixed_cells.csv](results/fixed_cells.csv) | Repairs and cost when one configuration is used for every bug. |
| [results/component_savings.csv](results/component_savings.csv) | Effect of removing the MLP or the per-bug cost prediction. |
| [results/predictor_comparison.csv](results/predictor_comparison.csv) | Prediction scores (AUROC, log loss, Brier). |
| [results/decline_curve.npz](results/decline_curve.npz) | Repairs and cost as more bugs are declined. |
| [results/permutation_shuffles.csv](results/permutation_shuffles.csv) | The 199 feature-shuffle runs. |
| [results/baseline_sweeps.csv](results/baseline_sweeps.csv), [results/baseline_decisions.npz](results/baseline_decisions.npz) | Every setting of the four baselines and their per-bug actions; see [BASELINES.md](BASELINES.md). |
| [figures/](figures/) | Figures 1–5 (PNG and PDF) and the data behind Figures 3–5. |
