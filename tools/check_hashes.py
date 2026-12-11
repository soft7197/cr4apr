"""Check SHA-256 values of the shipped files."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "CHECKSUMS.sha256"


def main() -> None:
    rows = [line.split("  ", 1) for line in MANIFEST.read_text(encoding="utf-8").splitlines() if line]
    listed = [relative for _, relative in rows]
    actual_files = sorted(path.relative_to(ROOT).as_posix() for path in ROOT.rglob("*")
                          if path.is_file() and path != MANIFEST
                          and "__pycache__" not in path.parts and ".git" not in path.parts)
    assert sorted(listed) == actual_files, "Manifest differs from package files"
    for expected, relative in rows:
        path = ROOT / relative
        assert path.is_file(), f"Missing: {relative}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, f"Changed: {relative}"
    print(f"Verified {len(rows)} files against CHECKSUMS.sha256")


if __name__ == "__main__":
    main()
