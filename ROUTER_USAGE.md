# Route a new bug

The command accepts a **prepared, pre-repair feature record**. It scores all 27 configurations before running a repair attempt. It does not read a verifier result.

```bash
python router/route_new_bug.py examples/feature_input.json --policy A > decision.json
```

The example is a real benchmark feature row. For a new bug, replace its values with features from that bug's issue and source at the exact base commit.

## Input JSON

```json
{
  "bug_id": "optional-local-key",
  "scalar": {"pub_has_code_example": 0, "...": 0},
  "semantic": [0.0],
  "feature_pflops": 0.0012
}
```

The short sketch shows the field types. Use [examples/feature_input.json](examples/feature_input.json) for a complete, runnable record.

- `scalar`: all **78 named numeric descriptors** in the example, with no missing or extra names. Their order in JSON does not matter. They describe the issue, retrieved code, and retrieval. Compute them before a repair attempt. The trained fit selects 16 of them internally.
- `semantic`: exactly **4,096 finite numbers**, ordered as 1,024 issue-embedding coordinates, 1,024 source-context coordinates, their coordinatewise difference, and their product. Use the frozen Qwen3-Embedding-0.6B encoder, last-token pooling, and L2 normalization. The recorded prompts begin `Instruct: Represent the software bug symptoms and the kind of code change required.\nQuery: ` for the issue and `Instruct: Represent the code structure and repair-relevant behavior of this source context.\nQuery: ` for code. Token caps are 384 and 640. The scalar and semantic features must use the same issue and base-commit source context.
- `feature_pflops`: the embedding charge for this bug, in PFLOPs. The recorded approximation is `2 × 595776512 × (padded issue tokens + padded code tokens) / 10^15`.

Source retrieval ranks Python files using issue terms and path cues, keeps up to eight files, and excludes symlinks and files above 1 MB. The scorer starts after this feature preparation. Supplying only raw issue text or a repository URL is insufficient. The released example and the 78 column names define the accepted interface.

## Choose a preference

`--policy A` and `--policy B` use the paper's descriptive curve settings. A weights execution cost more; B favors the maximum observed repair count. These settings were selected using held-out outcomes and are **not independently validated deployment preferences**. A custom preference is explicit:

```bash
python router/route_new_bug.py my_bug.json --policy custom --lambda-cost 0.02 --threshold 0.25
```

The default averages the predictions of the 15 saved repository-fold fits. `--fold 0` through `--fold 14` uses one fit for a diagnostic replay. This ensemble is an inference convenience; its new-bug performance was not measured in the paper.

## Output

- `decision`: one `scaffold-model@L1/L2/L3` configuration or `decline`. `acr` means AutoCodeRover; `agentless` is the procedural scaffold; `sweagent` is the full agent. L1–L3 are increasing replay budgets.
- `reason`: `attempt`, `nonpositive_utility`, or `below_probability_threshold`.
- `selected_probability`: predicted availability of a passing candidate at the chosen budget. It is **not** a verified repair.
- `selected_execution_pflops`: predicted charge for the selected attempt. A decline has zero execution charge.
- `feature_pflops` and `predicted_total_pflops`: include feature preparation even for a decline. These are predictions, not measured execution or API prices.
- `configurations`: all 27 success probabilities, predicted execution costs, and `probability - lambda_cost × cost` utilities. The highest utility is considered first; the threshold can still cause a decline.

After an `attempt` decision, run that scaffold/model/budget and verify candidate patches. A confirmed pass is required to count a repair. A `decline` decision runs no repair configuration.
