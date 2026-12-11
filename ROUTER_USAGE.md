# Route a new bug

The router takes the issue text and the project's Git repository, and returns the configuration to run.

```bash
python router/route_new_bug.py --repo path/to/project --issue-file issue.txt --output decision.json
```

The router:

1. reads the Python files of the repository at the given commit,
2. finds the eight files most related to the issue,
3. computes 16 features from the issue and these files, and embeds the issue and code text with Qwen3-Embedding-0.6B,
4. predicts the repair probability and cost of all 27 configurations, and picks one or declines.

The project must be a Git repository; uncommitted changes are ignored. It takes about 30 seconds on a CPU. The first run downloads the embedding model (about 1.2 GB) from Hugging Face. [FEATURE_INPUT.md](FEATURE_INPUT.md) gives the exact feature rules.

## Options

| Option | Meaning |
|---|---|
| `--commit REV` | Commit that contains the bug. Default: the current commit (`HEAD`). |
| `--policy A` | Policy A from the paper: the fixed reference's repairs at lower cost. Default. |
| `--policy B` | Policy B from the paper: the most repairs. |
| `--policy custom --lambda-cost L --threshold T` | Score = repair probability − L × predicted cost. Decline if the best score is ≤ 0 or its probability is below T. A larger L prefers cheaper configurations. |
| `--fold 0`–`14` | Use one of the 15 trained models instead of their average. |
| `--output FILE` | Write the result to a file. Without it, the result is printed. |
| `--save-features FILE` | Also save the computed features, to route the same bug again without recomputing them. |
| `--model-path DIR` | Use a local copy of the embedding model instead of downloading it. |

A saved feature file can be routed directly:

```bash
python router/route_new_bug.py features.json --policy B
```

[examples/feature_input.json](examples/feature_input.json) is such a file for `astropy__astropy-12907`. `python router/prepare_new_bug.py --repo ... --issue-file ... --output features.json` only computes the features.

## Output

- `decision`: the configuration to run, such as `acr-qwen38@L3`, or `decline`.
- `reason`: `attempt`, `nonpositive_utility` or `below_probability_threshold`.
- `selected_probability`: predicted repair probability of the chosen configuration.
- `selected_execution_pflops`: its predicted cost.
- `commit`: the commit that was read.
- `configurations`: probability, predicted cost and score of all 27 configurations.

Configuration names have the form `scaffold-model@budget`:

- Scaffolds: `acr` (AutoCodeRover), `agentless` (Agentless), `sweagent` (SWE-agent).
- Models: `gemma` (Gemma 4 12B), `devstral` (Devstral Small 2 24B), `qwen38` (Qwen3.8-27B).
- Budgets: `L1`, `L2`, `L3` (small, medium, large). For Agentless they are the first 1, 3 and 5 patch candidates. For AutoCodeRover and SWE-agent they are cost caps, listed in [data/agentic_caps.csv](data/agentic_caps.csv).

The router only chooses. Run the chosen configuration with its scaffold and test the patch yourself; the scaffolds and repair models are not included. The paper evaluates each trained model on repositories it did not see. The averaged model was not evaluated on bugs outside the benchmark.

## Same features as the paper

On 26 benchmark bugs (requests, flask, seaborn, pytest), the computed features match the stored ones: all 16 scalar features are identical, and the embeddings have cosine similarity ≥ 0.9997. The router makes the same decision for all 26 bugs; predicted probabilities differ by at most 0.0044. The paper embedded bugs in batches of eight, so its feature cost includes padding; a single bug's cost is equal or lower.
