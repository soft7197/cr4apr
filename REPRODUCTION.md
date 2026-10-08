# Reproduction guide

Run commands from this folder. Python 3.11 is the recorded environment. The checks also run with recent NumPy versions.

## 1. Verify the released results

```bash
python -m pip install -r requirements-review.txt
python tools/verify_results.py
```

The check takes a few seconds. It reads frozen arrays and saved decisions. It does not train a model.

Expected lines include:

```text
Matrix: 733 bugs, 27 configurations, 19,675 known outcomes; 15 disjoint repository folds
Fixed: 263 repairs, 5.760899 PFLOPs/bug
lowest_cost: 264 repairs, 5.009963 PFLOPs/bug
best: 266 repairs, 5.680150 PFLOPs/bug
Mixture at A: 244.622674 expected repairs
Permutation: observed margin 19.377326; max null 10.249099; p=0.050
All checks passed.
```

## 2. Inspect a bug or rebuild the tables

```bash
python tools/inspect_matrix.py --bug astropy__astropy-12907 --limit 27
python tools/inspect_matrix.py --config acr-qwen38@L3 --status unverified
python tools/build_readable_tables.py
```

`--bug` and `--config` accept substrings. Use the full ID to isolate one bug. The CSV fields are defined in [MATRIX_GUIDE.md](MATRIX_GUIDE.md).

## 3. Regenerate result figures

```bash
python figures/make_fig3.py
python figures/make_fig4.py
python figures/make_fig5.py
```

Figures 3–5 read the shipped numerical snapshots in `figures/evidence/`. They write PNG and PDF files beside the scripts. Figures 1–2 are supplied as PDF and PNG schematics. The plotted values can be checked without rendering through `results/router_curve.csv`, `results/baseline_sweeps.csv`, and `results/permutation_search.csv`.

## 4. Refit models, if needed

Install the recorded scientific stack in [requirements-refit.txt](requirements-refit.txt). Refits use CPU and take much longer. They write to `retrain/folds/` and `retrain/evidence/`.

On Linux or macOS:

```bash
M56_LABELS=seed1 python retrain/cost_train.py --draw -1 --workers 4
M56_LABELS=seed1 python retrain/cost_train.py --null --workers 4
python retrain/related_baselines.py
```

On PowerShell, set `$env:M56_LABELS = 'seed1'` before the two `cost_train.py` commands.

The observed refit uses seed-1 binary success labels. The 19 controls permute complete feature vectors within each repository and repeat the same 207-policy search. `related_baselines.py` refits all four adaptations on the same 15 outer folds. The refit source has one hash mismatch with the archived producer record. See [retrain/SOURCE_NOTE.md](retrain/SOURCE_NOTE.md). Use the shipped fold files and predictions for exact paper-number reproduction.

## 5. Check file integrity

```bash
python tools/check_hashes.py
```

This compares package files with `CHECKSUMS.sha256`. Run it before changing generated tables or figures.
