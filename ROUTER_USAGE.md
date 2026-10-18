# Route a new bug

Supply features from the issue and repository source at its exact base commit. The router scores all 27 configurations before running repair or verification.

```bash
python router/route_new_bug.py examples/feature_input.json --policy A > decision.json
```

The example shows the required JSON shape; its zero embedding is a placeholder. For a real bug, set:

- `bug_id`: any string identifying the issue.
- `scalar`: exactly the 16 named finite numbers in [data/fixed_features.csv](data/fixed_features.csv). Counts and indicators come from the issue and retrieved base-commit files. Retrieval values use the same ranked files.
- `semantic`: exactly 4,096 finite numbers. Concatenate the 1,024-coordinate issue embedding, 1,024-coordinate code embedding, their difference, and their elementwise product. Use frozen Qwen3-Embedding-0.6B with last-token pooling and L2 normalization. The issue prompt begins `Instruct: Represent the software bug symptoms and the kind of code change required.\nQuery: `; the code prompt begins `Instruct: Represent the code structure and repair-relevant behavior of this source context.\nQuery: `. Token caps are 384 and 640.
- `feature_pflops`: nonnegative embedding cost. Use `2 × 595776512 × (padded issue tokens + padded code tokens) / 10^15`.

Retrieve at most eight Python files from the base commit using issue terms, term frequency, inverse document frequency, and file-name matches. Exclude symlinks and files above 1 MB. Use the same context for scalar and semantic features. Raw issue text alone is not a valid input.

`--policy A` uses the least-cost evaluated-curve setting retaining 263 repairs; `--policy B` uses the maximum-repair setting. These are descriptive study settings. For another preference, run:

```bash
python router/route_new_bug.py my_bug.json --policy custom --lambda-cost 0.02 --threshold 0.25
```

The command scores `predicted success − lambda_cost × predicted execution cost`. It declines if the best score is nonpositive or its probability is below the threshold. By default it averages the 15 saved repository-fold fits; `--fold 0` through `--fold 14` selects one fit. New-bug performance of the averaged fit was not measured in the study.

The JSON output contains `decision` (`scaffold-model@L1/L2/L3` or `decline`), `reason`, predicted success probability, execution cost, feature cost, total cost, and scores for all 27 configurations. `acr` means AutoCodeRover; `agentless` and `sweagent` name the other scaffolds. L1–L3 are increasing budgets. A predicted probability is not a verified repair. For an `attempt`, run the selected configuration and verify its candidates. A `decline` runs no repair configuration but still pays feature cost.
