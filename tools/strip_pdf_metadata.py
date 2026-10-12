"""Remove figure PDF metadata while checking that pages render identically."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import fitz


FIGURES = Path(__file__).resolve().parents[1] / "figures"


def pixels(document: fitz.Document) -> list[str]:
    return [hashlib.sha256(page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).samples).hexdigest()
            for page in document]


def main() -> None:
    for path in sorted(p for p in FIGURES.glob("*.pdf") if ".metadata-clean" not in p.stem):
        with fitz.open(path) as source:
            before = pixels(source)
            boxes = [tuple(page.rect) for page in source]
            source.set_metadata({})
            if source.xref_xml_metadata():
                source.del_xml_metadata()
            temporary = path.with_suffix(".metadata-clean.pdf")
            source.save(temporary, garbage=4, deflate=True)
        with fitz.open(temporary) as cleaned:
            assert pixels(cleaned) == before, f"Rendered page changed: {path.name}"
            assert [tuple(page.rect) for page in cleaned] == boxes
            identity_fields = ("title", "author", "subject", "keywords", "creator", "producer",
                               "creationDate", "modDate")
            assert not any(cleaned.metadata.get(key) for key in identity_fields), f"Metadata remains: {path.name}"
        os.replace(temporary, path)
        print(f"Clean metadata and unchanged pages: {path.name}")


if __name__ == "__main__":
    main()
