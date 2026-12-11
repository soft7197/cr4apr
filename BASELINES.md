# Baselines

We adapted four routing methods to choose among the same 27 configurations. They use the same bugs, outcomes, costs and held-out repositories as our router. BERT means `bert-base-uncased`.

| Method | Source code | What we changed |
|---|---|---|
| Triage | Our implementation, following the Triage paper | A random forest chooses the model; AutoCodeRover and the largest budget are fixed. No fallback when tests fail. |
| RouteLLM | [lm-sys/RouteLLM @ 0b64fda](https://github.com/lm-sys/RouteLLM/tree/0b64fdafe049e596a3f5657c219329f24af24198) | The matrix-factorization model learns from verified repair outcomes. BERT issue embeddings replace the query encoder. A threshold picks either the cheapest or the highest-repair configuration. |
| IRT-Router | [Mercidaiha/IRT-Router @ e8f258c](https://github.com/Mercidaiha/IRT-Router/tree/e8f258ced4ec3c40d795403603acd8c1cdfb994d) | BERT encodes the issues and the configuration descriptions. Every bug gets a configuration (no decline). |
| FrugalGPT | [stanford-futuredata/FrugalGPT @ 2b23e6a](https://github.com/stanford-futuredata/FrugalGPT/tree/2b23e6acbd4b39f71912816640dcc59e45aa4b5e) | A cascade of up to three configurations. A logistic scorer on BERT issue embeddings and patch text replaces the DistilBERT scorer. Every attempt is charged. |

[results/baseline_sweeps.csv](results/baseline_sweeps.csv) has the repairs and cost of every setting. [results/baseline_decisions.npz](results/baseline_decisions.npz) has each setting's choice for every bug: one row per setting, matching `index` in the sweep file.
