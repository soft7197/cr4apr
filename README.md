# Predictive Configuration Routing for Cost-Efficient LLM-Based Program Repair

The router predicts which scaffold, model and budget to use for a bug before any repair runs, or recommends skipping the bug. It was trained on 733 SWE-bench Verified and Pro bugs from 15 repositories. Each bug was run with 27 configurations: 3 scaffolds × 3 models × 3 budgets.

## Setup

Python 3.13:

```bash
pip install -r requirements.txt
```

## Route a bug

Give the issue text and the project's Git repository:

```bash
python router/route_new_bug.py --repo path/to/project --issue-file issue.txt
```

The router reads the Python files at the current commit (`--commit` to choose another), computes the bug's features, and prints the configuration to run. The first run downloads the embedding model (about 1.2 GB). See [ROUTER_USAGE.md](ROUTER_USAGE.md).

## Data

- [data/solve_matrix.csv](data/solve_matrix.csv): outcome and cost of every bug and configuration.
- [data/frozen_input.npz](data/frozen_input.npz): the same matrix as arrays, plus the bug features and embeddings.
- [data/executions_2_3.csv](data/executions_2_3.csv): outcomes and costs of the second and third executions.
- [router/models/](router/models/): the trained models.

[DATA.md](DATA.md) describes every file. [BASELINES.md](BASELINES.md) lists the adapted baseline methods.

## Check the paper's numbers

```bash
python tools/verify_results.py   # recomputes the paper's repairs and costs from the data
python tools/check_hashes.py     # checks that no file has changed
```

## Citation

```bibtex
@inproceedings{abdinabiev2027routing,
  author    = {Abdinabiev, Aslan Safarovich and Lee, Byungjeong},
  title     = {Predictive Configuration Routing for Cost-Efficient {LLM}-Based Program Repair},
  booktitle = {Proceedings of the 42nd ACM/SIGAPP Symposium on Applied Computing (SAC '27)},
  address   = {Gwangju, Republic of Korea},
  publisher = {ACM},
  year      = {2027},
  doi       = {10.1145/3863959.3873540},
}
```

Paper: https://doi.org/10.1145/3863959.3873540 (the link becomes active when the proceedings are published).
