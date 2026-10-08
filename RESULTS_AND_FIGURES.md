# Results and figure data

All costs are mean PFLOPs per bug. They use the saved seed-1 replay cost. Router costs also include the embedding fee.

| Policy | Selection | Repairs / 733 | PFLOPs/bug | Change in cost vs fixed |
|---|---|---:|---:|---:|
| `acr-qwen38@L3` | Fixed reference | 263 | 5.760899 | 0% |
| Repair-first | Inner validation | 263 | 5.605868 | −2.69% |
| Cost-first | Inner validation | 259 | 5.483448 | −4.82% |
| 10% target | Inner validation | 260 | 4.959350 | −13.91% |
| Policy A | Inspected evaluated curve | 264 | 5.009963 | −13.04% |
| Policy B | Inspected evaluated curve | 266 | 5.680150 | −1.40% |

Policy A gains 12 repairs and loses 11 relative to the fixed reference. Policy B gains four and loses one. Neither policy declines a bug. The inspected points describe the measured trade-off. They were selected after viewing the held-out curve.

At A's cost, the best feature-free mixture reaches **244.622674 expected repairs**. A's margin is **19.377326**. None of 19 within-repository feature permutations reaches that maximum margin. The largest control margin is **10.249099**. The rank-test value is **p = 0.050**. The 19 draws limit its resolution.

This p-value covers the paper's 207-policy search. Later, broader method searches have a different result. See [FOLLOWUPS.md](FOLLOWUPS.md).

## Detailed files

| Result | File |
|---|---|
| Every fixed configuration | [results/fixed_cells.csv](results/fixed_cells.csv) |
| Per-bug actions, outcomes, and costs | [results/policy_decisions.csv](results/policy_decisions.csv) |
| All 32 saved router envelope points | [results/router_curve.csv](results/router_curve.csv) |
| All adapted baseline settings | [results/baseline_sweeps.csv](results/baseline_sweeps.csv) |
| Observed and shuffled search statistics | [results/permutation_search.csv](results/permutation_search.csv) |
| Repository sizes and fixed repairs | [results/repositories.csv](results/repositories.csv) |
| Full precision and other diagnostics | [results/paper_numbers.json](results/paper_numbers.json), [results/observed.json](results/observed.json), [results/related_baselines.json](results/related_baselines.json) |

The `results/observed.npz` file contains out-of-fold probabilities, predicted costs, the 207 searched action vectors, and the three validation-selected action vectors. `results/folds/` contains the 15 held-out partitions, saved fold predictions, predictor weights, and training traces. `results/seed1_null_*.json` and `.npz` contain all 19 control searches and actions.

## Figures

| Figure | File | Numerical source |
|---|---|---|
| 1. Training and inference | [figures/fig1-architecture.pdf](figures/fig1-architecture.pdf) | Method schematic. |
| 2. Budget replay | [figures/fig2-replay.pdf](figures/fig2-replay.pdf) | Method schematic. |
| 3. Operating curves | [figures/fig3-operating-curve.pdf](figures/fig3-operating-curve.pdf) | `router_curve.csv`, `baseline_sweeps.csv`, `fixed_cells.csv`. |
| 4. Margin by budget | [figures/fig4-margin-by-budget.pdf](figures/fig4-margin-by-budget.pdf) | `router_curve.csv`. |
| 5. Feature permutations | [figures/fig5-permutation-null.pdf](figures/fig5-permutation-null.pdf) | `permutation_search.csv`. |

PNG copies sit beside the PDFs. `figures/evidence/` keeps the exact figure inputs and presentation audits. `make_fig3.py`, `make_fig4.py`, and `make_fig5.py` regenerate the plotted results.
Figures 1–2 also have TeX sources beside the PDFs. Run pdfLaTeX twice from `figures/` to rebuild each schematic. Figure 1 overlays labels on its supplied PNG.
