"""Build the router input from an issue text and a Git repository."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import math
import os
import re
import subprocess
import sys
import warnings
from collections import Counter
from pathlib import Path, PurePosixPath

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
MODEL_PARAMETERS = 595_776_512
ISSUE_PROMPT = "Instruct: Represent the software bug symptoms and the kind of code change required.\nQuery: "
CODE_PROMPT = "Instruct: Represent the code structure and repair-relevant behavior of this source context.\nQuery: "
STOP = set(
    "the and for this that with from have when then not but are was can will should "
    "would could into has its more than also does did using use return self true false "
    "none def class import else elif while try except pass as is in of to on at a an "
    "be by or if it i we you they my our your".split()
)
STACK = re.compile(
    r'Traceback \(most recent call last\)|^\s*File "[^"]+", line \d+'
    r'|^\s*at [\w$.]+\([\w.]+:\d+\)|^[A-Za-z_][\w.]*(?:Error|Exception):',
    re.M,
)
STEPS = re.compile(
    r"steps? to reproduce|to reproduce|reproduc(?:tion|ible) (?:steps|example|case)"
    r"|^\s*\d+[.)]\s+\S",
    re.I | re.M,
)
EXPECTED = re.compile(
    r"expected(?:\s+(?:behaviou?r|result|output))?"
    r"|actual(?:\s+(?:behaviou?r|result|output))?"
    r"|but (?:got|returns?|raises?|it)|instead (?:of|it)"
    r"|should (?:be|return|raise|not)",
    re.I,
)


def tokens(value: str) -> list[str]:
    value = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", value)
    return [word for word in re.findall(r"[A-Za-z][A-Za-z0-9]*", value.lower())
            if len(word) > 2 and word not in STOP]


def python_tree(repo: Path, commit: str) -> list[tuple[str, str]]:
    raw = subprocess.check_output(
        ["git", "-C", str(repo), "ls-tree", "-r", "-l", "-z", commit]
    )
    files = []
    for entry in raw.split(b"\0"):
        if not entry:
            continue
        metadata, path_bytes = entry.split(b"\t", 1)
        mode, kind, sha, size = metadata.decode("ascii").split()
        path = path_bytes.decode("utf-8", "replace")
        if kind == "blob" and mode != "120000" and path.endswith(".py") and int(size) <= 1_000_000:
            files.append((path, sha))
    return sorted(files)


class Blobs:
    def __init__(self, repo: Path):
        self.process = subprocess.Popen(
            ["git", "-C", str(repo), "cat-file", "--batch"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def read(self, sha: str) -> str:
        self.process.stdin.write((sha + "\n").encode("ascii"))
        self.process.stdin.flush()
        header = self.process.stdout.readline().split()
        if len(header) != 3 or header[1] != b"blob":
            raise RuntimeError(f"Cannot read Git blob {sha}")
        body = self.process.stdout.read(int(header[2]))
        if self.process.stdout.read(1) != b"\n":
            raise RuntimeError(f"Incomplete Git blob {sha}")
        return body.decode("utf-8", "replace")

    def close(self) -> None:
        self.process.stdin.close()
        if self.process.wait(timeout=30):
            raise RuntimeError("Git blob reader failed")


def structure(source: str) -> dict[str, int]:
    counts = {"raises": 0, "imports": 0, "functions": 0, "asserts": 0,
              "branches": 0, "lines": len(source.splitlines())}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nodes = ast.walk(ast.parse(source))
        for node in nodes:
            counts["raises"] += isinstance(node, ast.Raise)
            counts["imports"] += isinstance(node, (ast.Import, ast.ImportFrom))
            counts["functions"] += isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            counts["asserts"] += isinstance(node, ast.Assert)
            counts["branches"] += isinstance(node, (ast.If, ast.IfExp, ast.ExceptHandler, ast.BoolOp))
    except (SyntaxError, ValueError, RecursionError):
        pass
    return counts


def fragment(source: str, query: set[str]) -> str:
    lines = source.splitlines()
    scores = [len(set(tokens(line)) & query) for line in lines]
    top = sorted(range(len(lines)), key=lambda i: (-scores[i], i))[:20]
    wanted = {j for i in top for j in range(max(0, i - 1), min(len(lines), i + 2))}
    return "\n".join(lines[j][:240] for j in sorted(wanted))[:12000]


def issue_scalars(issue: str) -> dict[str, float]:
    return {
        "pub_len_words": float(len(issue.split())),
        "pub_n_code_blocks": float(issue.count("\x60\x60\x60") // 2),
        "pub_n_code_lines": float(sum(line.startswith("    ") and bool(line.strip())
                                      for line in issue.splitlines())),
        "pub_has_stack_trace": float(bool(STACK.search(issue))),
        "pub_has_steps_to_reproduce": float(bool(STEPS.search(issue))),
        "pub_has_expected_vs_observed": float(bool(EXPECTED.search(issue))),
    }


def prepare_features(repo: Path, commit: str, issue: str) -> tuple[dict[str, float], str]:
    listing = python_tree(repo, commit)
    query = Counter(tokens(issue))
    query_set = set(query)
    blobs = Blobs(repo)
    try:
        frequencies = {}
        for _, sha in listing:
            if sha not in frequencies:
                frequencies[sha] = Counter(tokens(blobs.read(sha)[:12000]))
        df = {word: sum(word in frequencies[sha] for _, sha in listing) for word in query_set}
        idf = {word: math.log1p((len(listing) - count + 0.5) / (count + 0.5))
               for word, count in df.items()}
        scored = []
        for path, sha in listing:
            tf = frequencies[sha]
            norm = 0.5 + 0.5 * sum(tf.values()) / 1000
            score = sum(idf[word] * min(query[word], 3) * tf[word] /
                        (tf[word] + 1.2 * norm) for word in query_set & tf.keys())
            score += 3 * sum(idf[word] for word in query_set & set(tokens(path)))
            if path in issue or PurePosixPath(path).name in issue:
                score += 20
            scored.append((score, path, sha))
        selected = sorted(scored, key=lambda row: (-row[0], row[1]))[:8]
        structures = []
        documents = []
        for _, path, sha in selected:
            source = blobs.read(sha)
            structures.append(structure(source))
            documents.append(path + "\n" + fragment(source, query_set))
    finally:
        blobs.close()

    scalars = issue_scalars(issue)
    scalars.update({
        "code_query_terms": float(len(query_set)),
        "code_top_score": float(selected[0][0]) if selected else 0.0,
        "code_margin": float(selected[0][0] - selected[1][0]) if len(selected) > 1 else 0.0,
        "code_test_share": (sum("test" in row[1].lower() for row in selected) /
                            len(selected)) if selected else 0.0,
    })
    for key in ("raises", "imports", "functions", "asserts", "branches", "lines"):
        scalars[f"code_{key}_mean"] = float(np.mean([item[key] for item in structures])) if structures else 0.0
    code_text = "\n\n".join(documents).strip()
    return scalars, code_text


def encode(issue: str, code_text: str, model_path: str | None) -> tuple[list[float], float]:
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:
        raise SystemExit("Install requirements.txt to encode the issue and code text") from error
    source = model_path or MODEL_ID
    options = {} if model_path else {"revision": MODEL_REVISION}
    tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left", **options)
    model = AutoModel.from_pretrained(source, dtype=torch.bfloat16,
                                      attn_implementation="sdpa", **options).eval()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != MODEL_PARAMETERS:
        raise ValueError(f"Embedding model has {parameters} parameters; expected {MODEL_PARAMETERS}")
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    vectors = []
    padded_tokens = 0
    for text, limit in ((ISSUE_PROMPT + issue, 384), (CODE_PROMPT + code_text, 640)):
        batch = tokenizer([text], padding=True, truncation=True,
                          max_length=limit, return_tensors="pt")
        padded_tokens += int(batch["input_ids"].shape[1])
        with torch.inference_mode():
            last = model(**batch, use_cache=False).last_hidden_state[:, -1]
            vector = torch.nn.functional.normalize(last.float(), p=2, dim=1).numpy()[0]
        if vector.shape != (1024,):
            raise ValueError(f"Embedding width is {vector.shape}, expected 1024")
        vectors.append(vector)
    issue_vector, code_vector = vectors
    semantic = np.concatenate((issue_vector, code_vector,
                               issue_vector - code_vector, issue_vector * code_vector))
    charge = 2 * MODEL_PARAMETERS * padded_tokens / 1e15
    return semantic.astype(float).tolist(), float(charge)


def resolve_commit(repo: Path, commit: str) -> str:
    """Return the full SHA of a commit in a local Git repository."""
    if not (repo / ".git").exists() and subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--git-dir"],
            capture_output=True).returncode:
        raise SystemExit(f"{repo} is not a Git repository")
    result = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", commit + "^{commit}"],
                            capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"Commit {commit!r} not found in {repo}")
    return result.stdout.strip()


def prepare(repo: Path, issue: str, commit: str = "HEAD", bug_id: str | None = None,
            model_path: str | None = None) -> dict:
    """Return the router input for one bug: 16 scalar features, 4,096 embedding values and their cost."""
    repo = Path(repo).resolve()
    sha = resolve_commit(repo, commit)
    print(f"Reading Python files at commit {sha[:12]}", file=sys.stderr)
    scalars, code_text = prepare_features(repo, sha, issue)
    names = [row["name"] for row in csv.DictReader(
        (ROOT / "data" / "fixed_features.csv").open(newline="", encoding="utf-8-sig"))]
    print("Embedding the issue and code text", file=sys.stderr)
    semantic, charge = encode(issue, code_text, model_path)
    return {"bug_id": bug_id, "repository": str(repo), "commit": sha,
            "scalar": {name: scalars[name] for name in names},
            "semantic": semantic, "feature_pflops": charge}


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the router input for one bug to a JSON file")
    parser.add_argument("--repo", type=Path, required=True, help="Local Git repository of the project")
    parser.add_argument("--issue-file", type=Path, required=True, help="Issue text (UTF-8)")
    parser.add_argument("--commit", default="HEAD", help="Commit with the bug (default: HEAD)")
    parser.add_argument("--bug-id", help="Name stored in the output (default: issue file name)")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON file")
    parser.add_argument("--model-path", help="Local copy of the pinned embedding model")
    args = parser.parse_args()
    issue = args.issue_file.read_text(encoding="utf-8")
    record = prepare(args.repo, issue, args.commit, args.bug_id or args.issue_file.stem, args.model_path)
    args.output.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
