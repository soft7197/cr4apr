# Saved training source

The 15 observed fold records list nine producer hashes. Eight match the files in this folder. `cost_model.py` does not.

The saved `cost_model.py` hash is `3cdc961c4c6f81bb8fb029afd8954d0862e7c528303db77dc3c169a41b80c327`. The included file is the closest committed source from revision `aaa201bc`. It keeps the default .005 decision-training cost weight. The exact saved working-copy bytes were not recovered.

`cost_train.py` was recovered from that revision and matches its saved producer hash. So do `model.py`, `repeat_model.py`, `sources/previous_model.py`, and all frozen input files. This source supports a refit, but a byte-identical refit is not established. Use the original saved fold weights and predictions in `../results/` to reproduce paper results exactly.
