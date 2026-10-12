# Predictive repair routing: anonymous reviewer artifact

This artifact accompanies the v19 paper. It covers 733 bugs, 15 held-out repository folds, and 27 scaffold/model/budget configurations. All reported outcome data and figures are included.

## Read first

1. [RESULTS.md](RESULTS.md): final numbers and figure links.
2. [MATRIX_GUIDE.md](MATRIX_GUIDE.md): per-bug solve matrix and policy decisions.
3. [BASELINES.md](BASELINES.md): exact adaptation choices and settings.
4. [REPRODUCTION.md](REPRODUCTION.md): commands to check the released results and figures.
5. [ROUTER_USAGE.md](ROUTER_USAGE.md): input and output for a new bug.

Run `python tools/verify_results.py` from this folder for the numerical check.

## Direct data

| Need | File |
|---|---|
| Bug × configuration outcomes and costs | [data/solve_matrix.csv](data/solve_matrix.csv) |
| Per-bug policy choices | [results/policy_decisions.csv](results/policy_decisions.csv) |
| Every fixed configuration | [results/fixed_cells.csv](results/fixed_cells.csv) |
| Router curve and baseline sweeps | [results/router_curve.csv](results/router_curve.csv), [results/baseline_sweeps.csv](results/baseline_sweeps.csv) |
| All 57 shuffle statistics | [results/all_57_shuffles.csv](results/all_57_shuffles.csv) |
| Full-precision results and forecasts | [results/paper_numbers.json](results/paper_numbers.json), [results/plot_inputs.npz](results/plot_inputs.npz) |

CSV files open in a spreadsheet. NPZ files contain aligned NumPy arrays. [ANONYMITY.md](ANONYMITY.md) records the local double-blind check.
