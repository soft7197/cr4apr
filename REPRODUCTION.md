# Reproduce the results

Use Python 3.13. Run from this folder:

```bash
python -m pip install -r requirements.txt
python tools/verify_results.py
python tools/check_hashes.py
```

The check covers the 733 × 27 solve matrix, reported policies, 59 baseline settings, and 19 feature shuffles. It ends with `All checks passed.`

Regenerate the drawn figures with:

```bash
python figures/make_fig1.py
python figures/make_figures.py
python tools/strip_pdf_metadata.py
```

Figure 2 is supplied as PDF and PNG. [Full-precision results](results/paper_numbers.json), [held-out predictions](results/plot_inputs.npz), and [per-bug decisions](results/policy_decisions.csv) are included.

These commands reproduce the reported evaluation from saved outcomes and predictions. New patch generation requires benchmark repositories, repair models, and a verifier. [New-bug routing](ROUTER_USAGE.md) uses the fitted predictors and prepared bug features.
