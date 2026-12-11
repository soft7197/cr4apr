"""Choose a repair configuration for one bug, from its issue text and Git repository."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from model import Residual
from ordered_model import OrderedMIRT


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "frozen_input.npz"
PAPER = HERE.parent / "results" / "paper_numbers.json"
FEATURES = HERE.parent / "data" / "fixed_features.csv"
with FEATURES.open(newline="", encoding="utf-8") as feature_file:
    FIXED_NAMES = [row["name"] for row in csv.DictReader(feature_file)]


def normalize(values, state):
    filled = np.where(np.isfinite(values), values, state["median"])
    return np.clip((filled - state["mean"]) / state["scale"], -8, 8).astype(np.float32)


def read_input(record):
    names = FIXED_NAMES
    with np.load(DATA, allow_pickle=False) as z:
        cells = [str(cell) for cell in z["cells"]]
    if set(record["scalar"]) != set(names):
        missing = sorted(set(names) - set(record["scalar"]))
        extra = sorted(set(record["scalar"]) - set(names))
        raise ValueError(f"scalar names differ: missing={missing}; extra={extra}")
    scalar = np.array([record["scalar"][name] for name in names], dtype=np.float64)[None]
    semantic = np.asarray(record["semantic"], dtype=np.float32).reshape(1, -1)
    if semantic.shape != (1, 4096) or not np.isfinite(semantic).all():
        raise ValueError("semantic must contain 4096 finite numbers")
    if not np.isfinite(scalar).all():
        raise ValueError("scalar values must be finite")
    feature_cost = float(record["feature_pflops"])
    if not np.isfinite(feature_cost) or feature_cost < 0:
        raise ValueError("feature_pflops must be a nonnegative finite number")
    return record, scalar, semantic, feature_cost, cells


def predict_one(fold, scalar, semantic):
    state = torch.load(HERE / "models" / f"{fold:02d}.pt", map_location="cpu", weights_only=False)
    f = state["features"]
    assert scalar.shape[1] == len(f["selected"]) == len(f["names"]) == 16
    assert list(f["names"]) == FIXED_NAMES
    selected = f["selected"]
    scalar_norm = {key: f["scalar_norm"][key][selected] for key in ("median", "mean", "scale")}
    x_scalar = normalize(scalar, scalar_norm)
    x_semantic = normalize(semantic @ f["components"].T, f["text_norm"])
    x = np.column_stack((x_scalar, x_semantic)).astype(np.float32)
    base = OrderedMIRT()
    base.load_state_dict(state["base"])
    base.eval()
    residual = Residual(int(state["setting"][0]))
    residual.load_state_dict(state["residual"])
    residual.eval()
    with torch.no_grad():
        xx = torch.tensor(x, dtype=torch.float64)
        logits = base(xx).float()
        p = (logits + residual(torch.tensor(x), logits)).sigmoid().numpy()[0]
    cost_state = joblib.load(HERE / "models" / f"{fold:02d}.cost.joblib")
    c = np.maximum(0.02, 0.75 * cost_state["tree"].predict(x)[0] + 0.25 * cost_state["mean"])
    return p.astype(float), c.astype(float)


def main():
    parser = argparse.ArgumentParser(description="Choose a repair configuration for one bug")
    parser.add_argument("--repo", type=Path, help="Local Git repository of the project")
    parser.add_argument("--issue-file", type=Path, help="Issue text (UTF-8)")
    parser.add_argument("--commit", default="HEAD", help="Commit with the bug (default: HEAD)")
    parser.add_argument("--model-path", help="Local copy of the pinned embedding model")
    parser.add_argument("--save-features", type=Path, help="Also save the prepared input to this file")
    parser.add_argument("input", nargs="?", help="Prepared input JSON, instead of --repo and --issue-file")
    parser.add_argument("--policy", choices=("A", "B", "custom"), default="A")
    parser.add_argument("--lambda-cost", type=float)
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--output", type=Path, help="Write UTF-8 JSON to this file")
    parser.add_argument("--fold", type=int, choices=range(15), metavar="0..14",
                        help="Use one saved fold; default averages all 15 fits")
    args = parser.parse_args()
    if args.repo is not None or args.issue_file is not None:
        if args.repo is None or args.issue_file is None or args.input is not None:
            parser.error("give --repo and --issue-file together, or one prepared input file")
        from prepare_new_bug import prepare
        issue = args.issue_file.read_text(encoding="utf-8")
        record = prepare(args.repo, issue, args.commit, args.issue_file.stem, args.model_path)
        if args.save_features is not None:
            args.save_features.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    elif args.input is not None:
        record = json.loads(Path(args.input).read_text(encoding="utf-8"))
    else:
        parser.error("give --repo and --issue-file, or a prepared input file")
    record, scalar, semantic, feature_cost, cells = read_input(record)
    paper = json.loads(PAPER.read_text(encoding="utf-8"))
    if args.policy == "custom":
        if args.lambda_cost is None or args.threshold is None:
            parser.error("custom policy requires --lambda-cost and --threshold")
        weight, threshold = args.lambda_cost, args.threshold
    else:
        if args.lambda_cost is not None or args.threshold is not None:
            parser.error("--lambda-cost and --threshold require --policy custom")
        setting = paper["policies"][args.policy]
        weight, threshold = setting["weight"], setting["threshold"]
    if not np.isfinite(weight) or weight < 0 or not np.isfinite(threshold) or not 0 <= threshold <= 1:
        parser.error("lambda-cost must be nonnegative; threshold must be in [0, 1]")
    folds = [args.fold] if args.fold is not None else list(range(15))
    forecasts = [predict_one(fold, scalar, semantic) for fold in folds]
    p = np.mean([pair[0] for pair in forecasts], axis=0)
    cost = np.mean([pair[1] for pair in forecasts], axis=0)
    utility = p - weight * cost
    j = int(np.argmax(utility))
    reason = "attempt"
    if utility[j] <= 0:
        reason = "nonpositive_utility"
    elif p[j] < threshold:
        reason = "below_probability_threshold"
    attempt = reason == "attempt"
    result = {
        "bug_id": record.get("bug_id"),
        "commit": record.get("commit"),
        "fit": f"fold_{args.fold:02d}" if args.fold is not None else "mean_of_15_saved_fits",
        "policy": args.policy,
        "lambda_cost": weight,
        "probability_threshold": threshold,
        "decision": cells[j] if attempt else "decline",
        "reason": reason,
        "selected_probability": float(p[j]),
        "selected_execution_pflops": float(cost[j]) if attempt else 0.0,
        "feature_pflops": feature_cost,
        "predicted_total_pflops": float(cost[j] + feature_cost) if attempt else feature_cost,
        "configurations": [
            {"config": cell, "repair_probability": float(p[k]),
             "execution_pflops": float(cost[k]), "utility": float(utility[k])}
            for k, cell in enumerate(cells)
        ],
    }
    document = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output is None:
        print(document, end="")
    else:
        args.output.write_text(document, encoding="utf-8")


if __name__ == "__main__":
    main()
