# Route a new bug

Supply features from the issue and repository source at its exact base commit. The router scores all 27 configurations before running repair or verification.

```bash
python router/route_new_bug.py examples/feature_input.json --policy A --output decision.json
```

The example shows the JSON format. Its zero embedding is only a placeholder, so its routing decision is not meaningful. For a real bug, set:

- `bug_id`: any string identifying the issue.
- `scalar`: exactly the 16 named finite numbers in [data/fixed_features.csv](data/fixed_features.csv). Counts and indicators come from the issue and retrieved base-commit files. Retrieval values use the same ranked files.
- `semantic`: exactly 4,096 finite numbers: issue embedding, code embedding, their difference, and their elementwise product (1,024 values each).
- `feature_pflops`: nonnegative cost of producing those embeddings, in PFLOPs.

[Feature preparation](FEATURE_INPUT.md) gives the exact retrieval, embedding, and cost rules. Use only issue text and repository files at the bug's base commit. The router needs the prepared numbers; raw issue text alone is not a valid input.

`--policy A` uses the least-cost evaluated setting retaining 263 repairs; `--policy B` uses the maximum-repair setting. These are descriptive study settings. For another preference, run:

```bash
python router/route_new_bug.py my_bug.json --policy custom --lambda-cost 0.02 --threshold 0.25
```

The custom policy scores `predicted success − lambda_cost × predicted execution cost`. It declines if the best score is nonpositive or its probability is below the threshold. By default, the router averages 15 saved repository-fold fits; `--fold 0` through `--fold 14` selects one. Performance of the averaged fit on new bugs was not measured in the study.

The output's `decision` is a configuration such as `acr-qwen38@L3`, or `decline`. `acr` means AutoCodeRover; `agentless` and `sweagent` name the other scaffolds. L1–L3 are increasing budgets. `reason` says `attempt`, `nonpositive_utility`, or `below_probability_threshold`. `selected_probability` is the best configuration's predicted repair probability, not a verified repair. `selected_execution_pflops` is zero on a decline; `predicted_total_pflops` still includes feature cost. `configurations` lists predictions and scores for all 27 choices. For an attempt, run the selected configuration and verify its patches.
