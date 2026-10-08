"""Print selected rows from the readable solve matrix."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


MATRIX = Path(__file__).resolve().parents[1] / "data" / "solve_matrix.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description="Find bug/configuration results")
    parser.add_argument("--bug", help="Full bug ID or a substring")
    parser.add_argument("--config", help="Full configuration ID or a substring")
    parser.add_argument("--status", choices=("known", "unverified", "absent"))
    parser.add_argument("--limit", type=int, default=30)
    args = parser.parse_args()
    fields = ("bug_id", "config", "status", "outcome", "cost_pflops", "selected_patch_sha256")
    found = 0
    with MATRIX.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if args.bug and args.bug.lower() not in row["bug_id"].lower():
                continue
            if args.config and args.config.lower() not in row["config"].lower():
                continue
            if args.status and args.status != row["status"]:
                continue
            if not found:
                print("\t".join(fields))
            print("\t".join(row[field] for field in fields))
            found += 1
            if found >= args.limit:
                break
    if not found:
        print("No matching rows.")


if __name__ == "__main__":
    main()
