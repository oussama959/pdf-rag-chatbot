"""Generic ingestion: PDF, DOCX and TXT -> clean pages [{source, page, text}].

Works on ANY document: repeated headers/footers are detected automatically
(a line that appears on most pages is noise), and lines cut by the PDF layout are glued back.

    uv run src/ingest.py data/samples/gdpr.pdf
"""
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf
from docx import Document
from docx.table import Table

NEW_PARAGRAPH = re.compile(r"^([-•*]\s|\d+[.)]\s?|\([a-z0-9]{1,4}\)\s|#{1,6}\s|Article \d+$|[A-Z][A-Z ]{6,}$)")
SENTENCE_END = (".", ":", ";", "!", "?", "»", '"')
MARKER_ONLY = re.compile(r"^(\d+[.)]|\([a-z0-9]{1,4}\)|[-•*])$")    # "3." or "(a)" alone on its line


# ---------- 1. Reading ----------
def read_pdf(path):
    return [{"source": path.name, "page": n, "text": page.get_text()}
            for n, page in enumerate(pymupdf.open(path), start=1)]


def read_docx(path):
    doc, parts = Document(path), []
    for block in doc.iter_inner_content():
        if isinstance(block, Table):
            rows = [[c.text.strip() for c in row.cells] for row in block.rows]
            parts.append("\n".join("| " + " | ".join(r) + " |" for r in rows))
            continue
        text, style = block.text.strip(), block.style.name
        if not text:
            continue
        if style == "Title" or style.startswith("Heading"):
            parts.append(f"## {text}")
        elif "List" in style:
            parts.append(f"- {text}")
        else:
            parts.append(text)
    return [{"source": path.name, "page": None, "text": "\n\n".join(parts)}]


def read_txt(path):
    return [{"source": path.name, "page": None, "text": path.read_text(encoding="utf-8", errors="replace")}]


READERS = {".pdf": read_pdf, ".docx": read_docx, ".txt": read_txt, ".md": read_txt}


# ---------- 2. Cleaning ----------
def shape(line):
    """'L 119/40' and 'L 119/41' have the same shape: digits do not count."""
    return re.sub(r"\d+", "#", line.strip().lower())


def edge_lines(text):
    """Headers and footers live at the top or the bottom of a page: only these lines are candidates.
    Up to 4 lines on each side for a full page, only 2 on a short page."""
    lines = [l for l in text.splitlines() if l.strip()]
    n = max(2, min(4, len(lines) // 5))
    return lines[:n] + lines[-n:]


def repeated_lines(pages, min_share=0.5):
    """Shapes of top/bottom lines found on at least half of the pages = headers and footers."""
    if len(pages) < 3:
        return set()
    counts = Counter(s for p in pages for s in {shape(l) for l in edge_lines(p["text"])})
    return {s for s, c in counts.items() if c / len(pages) >= min_share}


def glue_lines(text):
    """Glue lines cut in the middle of a sentence; keep titles, lists and blank-line paragraphs."""
    out = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            if out and out[-1] != "":
                out.append("")
            continue
        if out and out[-1] and MARKER_ONLY.match(out[-1]):
            out[-1] += " " + line          # "3." + "The controller..." -> "3. The controller..."
        elif out and out[-1] and not out[-1].endswith(SENTENCE_END) and not NEW_PARAGRAPH.match(line) \
                and not out[-1].startswith(("|", "#")):
            out[-1] += " " + line
        else:
            out.append(line)
    return "\n".join(out).strip()


def clean(pages):
    noise = repeated_lines(pages)
    for p in pages:
        edges = {shape(l) for l in edge_lines(p["text"])}
        kept = [l for l in p["text"].splitlines() if not (shape(l) in noise and shape(l) in edges)]
        p["text"] = glue_lines("\n".join(kept))
    return [p for p in pages if p["text"]], noise


def ingest(path):
    path = Path(path)
    reader = READERS.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"Format non pris en charge : {path.suffix} (PDF, DOCX, TXT, MD)")
    pages, noise = clean(reader(path))
    if not pages:
        raise ValueError("Aucun texte trouvé (document scanné ? l'OCR n'est pas activé dans cette version)")
    return pages, noise


if __name__ == "__main__":
    for file in sys.argv[1:]:
        pages, noise = ingest(file)
        total = sum(len(p["text"]) for p in pages)
        print(f"{Path(file).name} : {len(pages)} page(s), {total:,} caractères")
        for s in sorted(noise):
            print(f"   ligne répétée supprimée : {s!r}")
        print("   début :", pages[min(1, len(pages) - 1)]["text"][:300].replace("\n", " / "), "\n")