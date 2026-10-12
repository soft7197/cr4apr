"""Scan shipped text, archives, figures, and metadata for identity-bearing strings."""

from __future__ import annotations

import gzip
import json
import pickletools
import re
import zipfile
from pathlib import Path

import fitz
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SELF = Path(__file__).resolve()
PATTERNS = {
    "Windows path": re.compile(r"(?<!\w)[A-Za-z]:[\\/][^\s\"<>]+"),
    "UNC path": re.compile(r"(?<!\\)\\\\[A-Za-z0-9.-]{2,}\\[A-Za-z0-9_.-]{2,}\\[^\s\"<>]+"),
    "home or temp path": re.compile(r"/(?:home|Users|mnt|tmp|private|var)/[^\s\"<>]+"),
    "file URL": re.compile(r"file://[^\s\"<>]+", re.I),
    "email": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    "GitHub account URL": re.compile(r"(?:https?://|git@)github\.com[:/][^/\s\"<>]+", re.I),
    "local host": re.compile(r"\b(?:localhost|127\.0\.0\.1|Asia/Seoul|Korea Standard Time)\b", re.I),
    "workspace user marker": re.compile("U" + "OS", re.I),
}
TEXT_SUFFIXES = {".md", ".json", ".csv", ".py", ".tex", ".txt", ".sha256", ".gitignore"}


def values(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        stack = [data]
        strings = []
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                strings.extend(str(key) for key in item)
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, str):
                strings.append(item)
        yield "JSON strings", "\n".join(strings)
    elif suffix in TEXT_SUFFIXES or path.name == ".gitignore":
        yield "text", path.read_text(encoding="utf-8", errors="replace")
    elif suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as handle:
            yield "gzip", handle.read()
    elif suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            for key in archive.files:
                array = archive[key]
                if array.dtype.kind in "US":
                    yield key, "\n".join(str(item) for item in array.flat)
    elif suffix == ".pt":
        with zipfile.ZipFile(path) as archive:
            yield "archive names", "\n".join(archive.namelist())
            for name in archive.namelist():
                if not name.endswith("data.pkl"):
                    continue
                strings = []
                for opcode, argument, _ in pickletools.genops(archive.read(name)):
                    if opcode.name in {"UNICODE", "BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "STRING"}:
                        value = str(argument)
                        if value and sum(32 <= ord(ch) < 127 or ch in "\n\t" for ch in value) / len(value) >= 0.95:
                            strings.append(value)
                yield name, "\n".join(strings)
    elif suffix == ".pdf":
        with fitz.open(path) as document:
            yield "metadata", "\n".join(str(value) for value in document.metadata.values() if value)
            yield "page text", "\n".join(page.get_text() for page in document)
            yield "links", "\n".join(str(link) for page in document for link in page.get_links())
            if document.xref_xml_metadata():
                yield "XMP", document.xref_stream(document.xref_xml_metadata()).decode("utf-8", "replace")
            yield "embedded names", "\n".join(document.embfile_names())
    elif suffix == ".png":
        with Image.open(path) as image:
            yield "image metadata", "\n".join(f"{key}: {value}" for key, value in image.info.items())
            yield "EXIF", str(dict(image.getexif()))
    elif suffix in {".joblib", ".ttf"}:
        raw = path.read_bytes()
        yield "binary text", "\n".join(
            match.decode("ascii") for match in re.findall(rb"[\x20-\x7e]{20,}", raw)
        )


def main() -> None:
    files = sorted(path for path in ROOT.rglob("*") if path.is_file() and path.resolve() != SELF)
    findings = []
    if any(path.name == ".git" for path in ROOT.rglob(".git")):
        findings.append((".git", "directory", "repository history", 1))
    for path in files:
        if path.is_symlink():
            findings.append((path.relative_to(ROOT).as_posix(), "symlink", "external target", 1))
        for label, content in values(path):
            for kind, pattern in PATTERNS.items():
                matches = pattern.findall(content)
                if matches:
                    findings.append((path.relative_to(ROOT).as_posix(), label, kind, len(matches)))
        if path.suffix.lower() == ".pdf":
            with fitz.open(path) as document:
                fields = ("title", "author", "subject", "keywords", "creator", "producer", "creationDate", "modDate")
                if any(document.metadata.get(key) for key in fields) or document.xref_xml_metadata():
                    findings.append((path.relative_to(ROOT).as_posix(), "PDF", "metadata", 1))
    if findings:
        for path, label, kind, count in findings:
            print(f"{path}: {label}: {kind} ({count})")
        raise SystemExit(f"Found {len(findings)} anonymity findings")
    print(f"No identity-bearing path, address, account URL, or location metadata in {len(files)} files.")


if __name__ == "__main__":
    main()
