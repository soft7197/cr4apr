# Provenance and limits

The frozen paper target is `data/frozen_input.npz`. It came from `reports/v2/seed3_router_20260924/inputs/seed3.npz` in the working project. The saved decisions and fold files came from the matching `seed1_observed` run. The 19 `seed1_null_*` records are its within-repository controls. `tools/verify_results.py` checks their alignment and scores.

`data/raw_manifest.json` records raw run paths and hashes. `data/verdict_snapshot.json` records verification evidence. `data/dependency_hashes.json` records preparation dependencies. The raw scaffold trajectories and repository checkouts are too large for this folder. Their absence prevents an independent rerun of patch generation or a fresh rebuild of every matrix cell from logs. It does not affect recomputing results from the frozen matrix.

The raw experiment has 113 present cells without a verified selected-patch outcome and three absent cells. They remain unknown. The paper's fixed-cell mixture scales known-cell success rates to 733 bugs; fractional repairs are expectations. The main router selections have known outcomes.

Seed-2 and seed-3 costs are available only where runs were recorded. The added 110 bugs have no repeats. The reported PFLOPs are token-log estimates under budget replay. They are not hardware profiler readings. They omit CPU preprocessing and verifier work.

The saved baseline adaptations use pooled mean costs, including the held-out repository. The proposed learned cost predictor uses training folds. The comparison therefore does not isolate predictor architecture under equal cost information. Full baseline details are in [BASELINES.md](BASELINES.md).

The paper experiment predates the exploratory runs in [FOLLOWUPS.md](FOLLOWUPS.md). Their wider permutation result is p = .15. Do not transfer the paper's p = .05 to that larger method search.

The saved selected router source has one recorded producer-hash mismatch in `cost_model.py`. The other eight producer files match. The included model uses the same default training cost weight, .005, but it is not byte-identical to the saved working-copy source. The saved predictions, fold weights, and decisions remain intact. See [retrain/SOURCE_NOTE.md](retrain/SOURCE_NOTE.md).
