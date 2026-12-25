"""The demo (GDPR, pre-indexed) lives in the repo, in demo/:
    demo/gdpr.pdf             the public text (Regulation (EU) 2016/679, EUR-Lex, © European Union)
    demo/vectors_gemini.npy   its Gemini vectors, computed once on your PC

On the server, ensure_demo() rebuilds the Chroma collection from these 2 files at startup:
0 call to Gemini, a few seconds. (The free server forgets its disk at each restart.)

    uv run src/build_demo.py          # rebuild the demo by hand
"""
import time
from pathlib import Path

import numpy as np

from index import add_pages, collection, delete_session
from ingest import ingest

DEMO = "demo"
FOLDER = Path(__file__).resolve().parent.parent / "demo"


def build_demo():
    start = time.time()
    delete_session(DEMO)
    pages, _ = ingest(FOLDER / "gdpr.pdf")
    n = add_pages(DEMO, pages, np.load(FOLDER / "vectors_gemini.npy"))
    print(f"   [demo] {n} chunks en {time.time() - start:.0f} s", flush=True)
    return n


def ensure_demo():
    """Build the demo only if it is missing (first start of a fresh server)."""
    if collection(DEMO).count() == 0:
        build_demo()


if __name__ == "__main__":
    build_demo()