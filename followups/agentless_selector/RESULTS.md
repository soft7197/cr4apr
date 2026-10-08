# Windows training and permutation experiment

All 15 observed folds and all 285 control folds completed for the proposed selector. A separate 15-fold original-rule reproduction run also completed. The original source files and input matrices retained their recorded hashes.

## Main policies

A and B below use the same routing settings as the original paper. The largest-margin row searches the full 207-policy grid, as does each permutation control.

| Policy | Saved paper repairs | Windows original repairs | Windows proposed repairs | Proposed PFLOPs | Proposed margin at equal cost |
|---|---:|---:|---:|---:|---:|
| Training-selected repair policy | 263 | 263 | 263 | 5.764218 | +0.00 |
| Training-selected cost policy | 259 | 261 | 263 | 5.764218 | +0.00 |
| A, same settings | 264 | 264 | 263 | 5.756867 | +0.10 |
| B, same settings | 266 | 266 | 263 | 5.764218 | +0.00 |
| Lowest cost with at least 263 repairs | 264 | 264 | 266 | 5.673698 | +5.13 |
| Largest repair margin | 264 | 264 | 255 | 5.087121 | +8.49 |

The fixed reference remains AutoCodeRover-Qwen L3, with 263 repairs at 5.760899 PFLOPs per bug. Router costs include feature extraction.

## Fully retrained permutation comparison

| Measure | Saved original experiment | New selector, fully retrained |
|---|---:|---:|
| Observed largest margin | 19.38 | 8.49 |
| Largest control margin | 10.25 | 16.61 |
| Median control margin | 3.20 | 1.36 |
| Controls reaching the observed margin | 0 | 3 |
| Permutation p-value | 0.05 | 0.20 |

## Interpretation

The earlier sensitivity check held all routing choices fixed, and therefore retained the original maximum margin and permutation calculation. Refitting changes the selected features, learned predictors, and policy choices. The full experiment therefore gives a different result: the maximum margin is 8.49 repairs, and three of the 19 controls reach or exceed it. The new permutation calculation is (1 + 3) / 20 = 0.20, which does not meet a 0.05 significance threshold.

The new grid still contains a policy with 266 repairs at 5.673698 PFLOPs, saving 1.51% relative to the fixed reference. This policy was found by inspecting the evaluated grid. The training-selected repair and cost policies both give 263 repairs at 5.764218 PFLOPs.

The original headline policies were reproduced on Windows. Treat the proposed selector as a separate additional experiment; its results do not replace the original method's saved results or significance claim.

## Windows reproduction check

The original-rule Windows run changed 9 training-selected choices and 49 choices across the full grid relative to the saved paper run. Floating-point and implementation differences must be considered when interpreting small changes. Compare the two Windows runs to isolate the selector change as closely as possible.

The copied probability and cost model files match the paper's recorded hashes. The historical trainer matches the first two saved permutation controls' hashes, but differs from the observed run's recorded trainer hash. These provenance details are retained in preparation_manifest.json.

## Data and interpretation

The run preserves M56_LABELS=seed1, the mode of the saved paper results. Feature selection, both predictors, validation policy selection, and each shuffled control were repeated. Recorded costs and presence masks were unchanged. Unknown outcomes remain masked; only fully observed policies enter the maximum-margin statistic.

This is a separate selector experiment. Its permutation test accounts for searching the 207 routing policies within this procedure; it does not correct for deciding between different selectors after examining their results.

No paper files were edited. Review this comparison before choosing the paper's final method.
