# Route a new bug

The router reads one JSON file with the bug's features and returns the configuration to run.

```bash
python router/route_new_bug.py my_bug.json --policy A --output decision.json
```

## Input

```json
{
  "bug_id": "my-bug",
  "scalar": {"pub_len_words": 158, "...": "16 named values"},
  "semantic": ["4,096 numbers"],
  "feature_pflops": 0.0012
}
```

- `scalar`: the 16 features listed in [data/fixed_features.csv](data/fixed_features.csv).
- `semantic`: issue embedding, code embedding, their difference and their elementwise product (1,024 values each).
- `feature_pflops`: cost of computing the embeddings, in PFLOPs.

[FEATURE_INPUT.md](FEATURE_INPUT.md) explains how to compute these from the issue text and the repository at the bug's base commit. [examples/feature_input.json](examples/feature_input.json) is a complete input for `astropy__astropy-12907`.

## Options

| Option | Meaning |
|---|---|
| `--policy A` | Policy A from the paper: the fixed reference's repairs at lower cost. Default. |
| `--policy B` | Policy B from the paper: the most repairs. |
| `--policy custom --lambda-cost L --threshold T` | Score = repair probability − L × predicted cost. Decline if the best score is ≤ 0 or its probability is below T. A larger L prefers cheaper configurations. |
| `--fold 0`–`14` | Use one of the 15 trained models instead of their average. |
| `--output FILE` | Write the result to a file. Without it, the result is printed. |

## Output

- `decision`: the configuration to run, such as `acr-qwen38@L3`, or `decline`.
- `reason`: `attempt`, `nonpositive_utility` or `below_probability_threshold`.
- `selected_probability`: predicted repair probability of the chosen configuration.
- `selected_execution_pflops`: its predicted cost.
- `configurations`: probability, predicted cost and score of all 27 configurations.

Configuration names have the form `scaffold-model@budget`:

- Scaffolds: `acr` (AutoCodeRover), `agentless` (Agentless), `sweagent` (SWE-agent).
- Models: `gemma` (Gemma 4 12B), `devstral` (Devstral Small 2 24B), `qwen38` (Qwen3.8-27B).
- Budgets: `L1`, `L2`, `L3` (small, medium, large). For Agentless they are the first 1, 3 and 5 patch candidates. For AutoCodeRover and SWE-agent they are cost caps, listed in [data/agentic_caps.csv](data/agentic_caps.csv).

The router only chooses. Run the chosen configuration with its scaffold and test the patch yourself; the scaffolds and model weights are not included. The paper evaluates each trained model on repositories it did not see. The averaged model was not evaluated on bugs outside the benchmark.
