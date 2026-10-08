# Predictive configuration routing: reviewer artifact

This folder supports the October 6 SAC 2027 manuscript. It covers 733 bugs, 15 repository folds, and 27 repair configurations.

## Start here

1. Run `python tools/verify_results.py`. It checks the matrix, folds, main policies, mixture, and permutation result.
2. Read [MATRIX_GUIDE.md](MATRIX_GUIDE.md). It shows how to find one bug or configuration.
3. Read [RESULTS_AND_FIGURES.md](RESULTS_AND_FIGURES.md). It links every reported result to a table or figure.
4. Read [BASELINES.md](BASELINES.md) and [METHOD_SETTINGS.md](METHOD_SETTINGS.md) for implementation choices.

[FOLLOWUPS.md](FOLLOWUPS.md) reports later exploratory checks. Their wider search has a different permutation result from the paper's 207-policy test.

Use [REPRODUCTION.md](REPRODUCTION.md) for commands. Use [PROVENANCE.md](PROVENANCE.md) for scope and source limits.

## Direct data paths

| Question | File |
|---|---|
| Did configuration `c` repair bug `b`? | [data/solve_matrix.csv](data/solve_matrix.csv) |
| What did each policy choose for bug `b`? | [results/policy_decisions.csv](results/policy_decisions.csv) |
| How did all 27 fixed choices perform? | [results/fixed_cells.csv](results/fixed_cells.csv) |
| What are the full router and baseline sweeps? | [results/router_curve.csv](results/router_curve.csv), [results/baseline_sweeps.csv](results/baseline_sweeps.csv) |
| What are all 19 control statistics? | [results/permutation_search.csv](results/permutation_search.csv) |
| What data drives the figures? | [figures/evidence/](figures/evidence/) |

The CSV files are ready for a spreadsheet. The NPZ and JSON files keep full precision and saved decisions. `tools/build_readable_tables.py` regenerates the CSV files.

## Scope

The artifact reproduces **evaluation from frozen records**. `retrain/` also contains the saved training sources and inputs. A full repair execution needs the original scaffold runs, benchmark repositories, models, and verifier. Those raw runs are not in this GitHub folder. See [PROVENANCE.md](PROVENANCE.md).
