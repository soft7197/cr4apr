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

The project must be a Git repository; uncommitted changes are ignored. Routing one bug takes about 30 seconds on a CPU. The first run downloads the embedding model (about 1.2 GB) from Hugging Face. [FEATURE_INPUT.md](FEATURE_INPUT.md) gives the exact feature rules.

## Options

| Option | Meaning |
|---|---|
| `--commit REV` | Commit that contains the bug. Default: the current commit (`HEAD`). |
| `--policy A` | Policy A from the paper: as many repairs as always running `acr-qwen38@L3`, at lower cost. Default. |
| `--policy B` | Policy B from the paper: the most repairs, at a higher cost than A. |
| `--policy custom --lambda-cost L --threshold T` | Score = repair probability − L × predicted cost. Decline if the best score is ≤ 0 or its probability is below T. A larger L prefers cheaper configurations. |
| `--fold 0`–`14` | Use one of the 15 trained models instead of their average. |
| `--output FILE` | Write the result to a file. Without it, the result is printed. |
| `--save-features FILE` | Also save the computed features, to route the same bug again without recomputing them. |
| `--model-path DIR` | Use a local copy of the embedding model instead of downloading it. |

A saved feature file can be routed directly:

```bash
python router/route_new_bug.py features.json --policy B
```

[examples/feature_input.json](examples/feature_input.json) is such a file for `astropy__astropy-12907`. To compute the features without routing, use `router/prepare_new_bug.py` with the same `--repo` and `--issue-file` options and `--output features.json`.

## Output

- `decision`: the configuration to run, such as `acr-qwen38@L3`, or `decline`.
- `reason`: `attempt` (run it), `nonpositive_utility` (no configuration is worth its cost) or `below_probability_threshold` (the best probability is below the threshold).
- `selected_probability`: predicted repair probability of the chosen configuration.
- `selected_execution_pflops`: its predicted cost in PFLOPs.
- `commit`: the commit that was read.
- `configurations`: probability, predicted cost and score of all 27 configurations.

Configuration names have the form `scaffold-model@budget`:

- Scaffolds: `acr` (AutoCodeRover), `agentless` (Agentless), `sweagent` (SWE-agent).
- Models: `gemma` (Gemma 4 12B), `devstral` (Devstral Small 2 24B), `qwen38` (Qwen3.8-27B).
- Budgets: `L1`, `L2`, `L3` (small, medium, large). For Agentless they are the first 1, 3 and 5 patch candidates. For AutoCodeRover and SWE-agent they are cost caps, listed in [data/agentic_caps.csv](data/agentic_caps.csv).

The router only recommends a configuration; it does not repair the bug. Run the configuration with its scaffold and test the patch yourself (the scaffolds and repair models are not included). The router was evaluated only on the paper's benchmark; results on other projects may differ.

## Check against the paper

We ran this command on 26 benchmark bugs and compared the result with the features used in the paper. The 16 features are identical, the embeddings differ only by rounding, and the router chose the same configuration for all 26 bugs.
