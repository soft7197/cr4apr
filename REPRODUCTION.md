# Reproduce the reported evaluation

Use Python 3.13. From this folder, run:

```bash
python -m pip install -r requirements.txt
python tools/verify_results.py
python tools/check_hashes.py
```

The numerical check prints the reference, Policy A, Policy B, baseline-setting count, shuffle count, token savings, three-execution savings, the Qwen and logistic-regression comparisons, and `All checks passed.` It recomputes confirmed repairs and mean costs from saved decisions and the 733 × 27 outcome matrix.

| Evidence | Path |
|---|---|
| Every bug/configuration verdict and execution cost | [data/solve_matrix.csv](data/solve_matrix.csv) |
| Verdicts and costs in executions 2 and 3 | [data/executions_2_3.csv](data/executions_2_3.csv) |
| Matrix arrays and repeated outcomes | [data/frozen_input.npz](data/frozen_input.npz), [data/repeats.npz](data/repeats.npz) |
| Held-out success and cost predictions | [results/plot_inputs.npz](results/plot_inputs.npz) |
| Per-bug policy choices, outcomes, and charges | [results/policy_decisions.csv](results/policy_decisions.csv) |
| Baseline sweeps and per-bug actions | [results/baseline_sweeps.csv](results/baseline_sweeps.csv), [results/baseline_decisions.npz](results/baseline_decisions.npz) |
| All feature-shuffle statistics | [results/permutation_shuffles.csv](results/permutation_shuffles.csv) |
| Savings in each execution | [results/three_executions.csv](results/three_executions.csv) |
| Token re-scoring and parameter counts | [results/token_equivalents.csv](results/token_equivalents.csv), [data/active_parameters.csv](data/active_parameters.csv) |
| Routing curves (full predictor, without MLP, logistic regression) | [results/router_curve.csv](results/router_curve.csv), [results/logistic_predictions.npz](results/logistic_predictions.npz) |
| Exact table values and figure data | [results/paper_numbers.json](results/paper_numbers.json), [figures/data](figures/data/) |

The [matrix guide](MATRIX_GUIDE.md) defines status, cost, and array order. [Method settings](METHOD_SETTINGS.md) records the feature, budget, training, and routing choices. [Baseline adaptations](BASELINES.md) records the substitutions and hyperparameters.

In `plot_inputs.npz`, `p[0]` contains held-out repair probabilities from the full router and `p[1]` contains the model without its correction network. `predicted_cost` and `training_mean_cost` have one value per bug and configuration. `actions_A` and `actions_B` contain configuration-column indices; `-1` means decline.

This package reproduces the reported evaluation from recorded repair outcomes and saved predictions. Fresh patch generation also requires the benchmark repositories, repair-model weights, scaffold runtimes, and verification environments. The [new-bug guide](ROUTER_USAGE.md) describes inference from a prepared issue and base-commit feature record.
