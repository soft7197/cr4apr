# Feature rules

The router computes these features automatically ([router/prepare_new_bug.py](router/prepare_new_bug.py)). This page lists the exact rules. They use only the issue text and the Python files at the bug's commit. The 16 `scalar` keys are listed in [data/fixed_features.csv](data/fixed_features.csv).

## 1. Issue features

- `pub_len_words`: `len(issue_text.split())`.
- `pub_n_code_blocks`: number of triple-backtick markers divided by two, rounded down.
- `pub_n_code_lines`: number of nonempty lines that start with four spaces.
- The three indicators below are `1` if the issue matches the regex, otherwise `0`:

```text
pub_has_stack_trace (multiline): Traceback \(most recent call last\)|^\s*File "[^"]+", line \d+|^\s*at [\w$.]+\([\w.]+:\d+\)|^[A-Za-z_][\w.]*(?:Error|Exception):
pub_has_steps_to_reproduce (ignore case, multiline): steps? to reproduce|to reproduce|reproduc(?:tion|ible) (?:steps|example|case)|^\s*\d+[.)]\s+\S
pub_has_expected_vs_observed (ignore case): expected(?:\s+(?:behaviou?r|result|output))?|actual(?:\s+(?:behaviou?r|result|output))?|but (?:got|returns?|raises?|it)|instead (?:of|it)|should (?:be|return|raise|not)
```

## 2. Retrieve eight files

1. List the `.py` files at the bug's commit. Skip symlinks and files over 1,000,000 bytes. Read files as UTF-8 with replacement.
2. Tokenize: split camel case, lowercase, keep alphanumeric tokens that start with a letter and are longer than two characters, and remove these stop words:

```text
the and for this that with from have when then not but are was can will should would could into has its more than also does did using use return self true false none def class import else elif while try except pass as is in of to on at a an be by or if it i we you they my our your
```

3. The issue's tokens are the query. Count each query token in the issue, and count the tokens of each file in its first 12,000 characters.
4. Score each file. With `N` files and `df` files containing a token, `idf = ln(1 + (N - df + 0.5) / (df + 0.5))`. For each query token in the file, add `idf × min(issue_count, 3) × file_count / (file_count + 1.2 × norm)`, where `norm = 0.5 + 0.5 × total_file_tokens / 1000`. Add `3 × idf` for each query token in the file path. Add 20 if the full path or the file name appears in the issue.
5. Sort by score (ties by path) and keep the top eight. If the repository has fewer than eight Python files, keep all of them.

## 3. Code features

- `code_query_terms`: number of distinct query tokens in the issue.
- `code_top_score`: highest score among the retrieved files, or 0.
- `code_margin`: highest minus second-highest score, or 0.
- Parse each retrieved file with Python `ast` and average over those files:
  - `code_raises_mean`: `Raise` nodes.
  - `code_imports_mean`: `Import` and `ImportFrom` nodes.
  - `code_functions_mean`: `FunctionDef` and `AsyncFunctionDef` nodes.
  - `code_asserts_mean`: `Assert` nodes.
  - `code_branches_mean`: `If`, `IfExp`, `ExceptHandler` and `BoolOp` nodes.
  - `code_lines_mean`: `len(text.splitlines())`.
- A file that fails to parse counts 0 for the AST features.
- `code_test_share`: share of the retrieved paths that contain `test` (any case).
- If no file is retrieved, all code features are 0.

## 4. Embeddings

1. Build the code text. In each retrieved file, pick the 20 lines with the most distinct issue tokens (ties by line number). Keep each line and its neighbors in source order. Cut each line to 240 characters and each file's fragment to 12,000 characters. Write `path`, a newline, then the fragment. Join the files with two newlines and strip outer whitespace.
2. Embed with [Qwen3-Embedding-0.6B at this snapshot](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3), using Hugging Face Transformers. Prefix the issue text with `Instruct: Represent the software bug symptoms and the kind of code change required.\nQuery: ` and the code text with `Instruct: Represent the code structure and repair-relevant behavior of this source context.\nQuery: ` (`\n` is a real newline).
3. Truncate the issue to 384 tokens and the code text to 640 tokens. Take the hidden state of the last token and L2-normalize it (1,024 values). The paper encoded eight bugs per batch with left padding; the router encodes one bug at a time.
4. `semantic` = issue vector, code vector, issue − code, issue × code (4,096 values).

## 5. Feature cost

`feature_pflops = 2 × 595,776,512 × (issue tokens + code tokens) / 10^15`. In the paper, the token counts include the padding of each batch of eight.
