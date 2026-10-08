"""Check SHA-256 values of the shipped files."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "CHECKSUMS.sha256"


def main() -> None:
    rows = [line.split("  ", 1) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line]
    for expected, relative in rows:
        path = ROOT / relative
        assert path.is_file(), f"Missing: {relative}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, f"Changed: {relative}"
    print(f"Verified {len(rows)} files against CHECKSUMS.sha256")


if __name__ == "__main__":
    main()
