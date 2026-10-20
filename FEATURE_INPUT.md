# Prepare a new-bug feature record

Use the issue text and Python files at the exact base commit. Do not use patches, benchmark verdicts, or later repository state. The 16 JSON keys are listed in [fixed_features.csv](data/fixed_features.csv).

## Issue signals

`pub_len_words` is `len(issue_text.split())`. `pub_n_code_blocks` is the number of triple-backtick markers divided by two, rounded down. `pub_n_code_lines` counts nonempty lines starting with four spaces.

The three indicators are `1` when the issue matches their regex, otherwise `0`:

```text
pub_has_stack_trace (multiline): Traceback \(most recent call last\)|^\s*File "[^"]+", line \d+|^\s*at [\w$.]+\([\w.]+:\d+\)|^[A-Za-z_][\w.]*(?:Error|Exception):
pub_has_steps_to_reproduce (ignore case, multiline): steps? to reproduce|to reproduce|reproduc(?:tion|ible) (?:steps|example|case)|^\s*\d+[.)]\s+\S
pub_has_expected_vs_observed (ignore case): expected(?:\s+(?:behaviou?r|result|output))?|actual(?:\s+(?:behaviou?r|result|output))?|but (?:got|returns?|raises?|it)|instead (?:of|it)|should (?:be|return|raise|not)
```

## Retrieved-file signals

List `.py` blobs at the base commit, excluding symlinks and files over 1,000,000 bytes. Decode file text as UTF-8 with replacement. Split camel case, lowercase, and keep alphanumeric tokens starting with a letter and longer than two characters. Remove these stop words:

```text
the and for this that with from have when then not but are was can will should would could into has its more than also does did using use return self true false none def class import else elif while try except pass as is in of to on at a an be by or if it i we you they my our your
```

Count query tokens in the issue. For each eligible file, count tokens in its first 12,000 characters. With `N` files and `df` files containing a token, set `idf = ln(1 + (N - df + 0.5) / (df + 0.5))`. For each query token in the file, add `idf × min(issue_count, 3) × file_count / (file_count + 1.2 × norm)`, where `norm = 0.5 + 0.5 × total_file_tokens / 1000`. Add `3 × idf` for each query token in the path. Add 20 if the full path or basename occurs verbatim in the issue.

Rank files by decreasing score, breaking ties by path. Keep eight. `code_query_terms` is the number of distinct issue query tokens. `code_top_score` is the highest selected score, or zero. `code_margin` is the highest minus second-highest score, or zero.

Parse each selected file with Python AST. Count `Raise`, `Import`/`ImportFrom`, `FunctionDef`/`AsyncFunctionDef`, `Assert`, and `If`/`IfExp`/`ExceptHandler`/`BoolOp` nodes for the corresponding `code_*_mean` inputs. `code_lines_mean` averages `splitlines()` counts. A parse error gives zero AST counts. `code_test_share` is the fraction of selected paths containing `test`, ignoring case. Use zero for all file aggregates when no file is selected.

## Semantic vector and charge

For each selected file, choose the 20 lines with the most distinct issue-token matches, breaking ties by line number. Include each line and its neighbors; retain source order, cap each line at 240 characters, and cap the joined fragment at 12,000 characters. Join `path`, newline, and fragment for each file, then join files with two newlines and strip outer whitespace. This is the code text for the code embedding. The issue embedding uses the original issue text.

Use [this exact Qwen3-Embedding-0.6B snapshot](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3). Prefix the issue text with `Instruct: Represent the software bug symptoms and the kind of code change required.\nQuery: `. Prefix the code text with `Instruct: Represent the code structure and repair-relevant behavior of this source context.\nQuery: `. In both prompts, `\n` means a real newline.

Use left-padded batches of eight. Truncate issue/code inputs to 384/640 tokens, take the last-token hidden state, and L2-normalize each 1,024-value vector. Concatenate issue, code, issue minus code, and issue times code. Set `feature_pflops` to `2 × 595776512 × (padded issue tokens + padded code tokens) / 10^15`.

The router accepts this prepared vector. Producing it from raw text requires the embedding weights and a compatible Transformers runtime in addition to [requirements.txt](requirements.txt).
