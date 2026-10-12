# Reproduction

Run these commands from the artifact folder. The recorded environment used Python 3.13. A compatible environment is listed in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python tools/verify_results.py
python tools/check_hashes.py
```

The numerical check reads the released matrix, actions, baseline decisions, and shuffle records. It checks the 733 × 27 status counts, main and validation policies, all 59 baseline settings, and all 57 control statistics. Expected end: `All checks passed.`

To regenerate the drawn figures:

```bash
python figures/make_fig1.py
python figures/make_figures.py
python tools/strip_pdf_metadata.py
python tools/audit_anonymity.py
```

Figure 1 is a clean schematic of the paper's training and inference steps. Figure 2 is supplied as final PDF and PNG. `results/paper_numbers.json` stores full-precision table and figure values. `results/plot_inputs.npz` stores aligned held-out predictions and recorded outcomes. [MATRIX_GUIDE.md](MATRIX_GUIDE.md) defines the matrix. [ROUTER_USAGE.md](ROUTER_USAGE.md) gives a new-bug invocation.

The released check reproduces reported evaluation from frozen records. Fresh patch generation requires the benchmark checkouts, repair models, and verification environment. Those executions are not part of this folder. The saved 15 fitted router models support feature-input inference. They are research fits; the paper's 15-fold numbers remain the held-out evaluation.
