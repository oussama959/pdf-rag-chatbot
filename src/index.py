"""Indexing and search: chunks -> vectors -> one Chroma collection PER SESSION.
Each visitor only ever searches in their own documents.

Embeddings: EMBED_PROVIDER=gemini (API, light: for the free server) or local (bge-m3 on your PC).

    uv run src/index.py data/samples/gdpr.pdf data/samples/handbook.pdf
"""
import os
import sys
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from zoneinfo import ZoneInfo

import chromadb
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI, RateLimitError

from ingest import ingest

load_dotenv()
PROVIDER = os.getenv("EMBED_PROVIDER", "gemini")
GEMINI_MODEL = "gemini-embedding-001"
LOCAL_MODEL = "BAAI/bge-m3"
DB_PATH = "data/chroma"
_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100,
                                           separators=["\n\n", "\n", ". ", " ", ""])
_db = chromadb.PersistentClient(path=DB_PATH)
_local = None
_gemini = None


class EmbeddingUnavailable(Exception):
    pass


def _embed_local(texts):
    """bge-m3 inside Python. Imported only if used: the server never loads torch."""
    global _local
    if _local is None:
        import torch
        from sentence_transformers import SentenceTransformer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"   [index] chargement de {LOCAL_MODEL} sur {device}...", flush=True)
        _local = SentenceTransformer(LOCAL_MODEL, device=device)
    return _local.encode(texts, batch_size=16, normalize_embeddings=True).tolist()


def _unit(v):
    """Length 1, so that Chroma's distance gives the cosine similarity (score = 1 - d/2)."""
    n = sum(x * x for x in v) ** 0.5
    return [x / n for x in v]


# Google counts EACH text as a request (20 texts in one call = 20 requests). Free tier:
#   - 100 per minute -> we stay at 90, for the whole server (all visitors together);
#   - 1000 per day    -> uploads stop at 850, the last 150 are kept for QUESTIONS,
#     so the GDPR demo keeps working when the upload budget of the day is spent.
# Google resets the daily counter at midnight, Pacific time.
TEXTS_PER_MINUTE = 90
TEXTS_PER_DAY = 1000
RESERVED_FOR_QUESTIONS = 150
_sent = deque()              # (time, number of texts) of the last 60 seconds
_day = {"date": None, "used": 0}
_lock = threading.Lock()


def _today():
    return datetime.now(ZoneInfo("America/Los_Angeles")).date()


def reserve_daily(n, kind):
    """Count n texts in today's budget, or refuse BEFORE sending anything (no half-indexed file)."""
    with _lock:
        if _day["date"] != _today():
            _day.update(date=_today(), used=0)
        limit = TEXTS_PER_DAY - (RESERVED_FOR_QUESTIONS if kind == "upload" else 0)
        if _day["used"] + n > limit:
            if kind == "upload":
                raise EmbeddingUnavailable(
                    "La limite quotidienne d'imports de cette démo gratuite est atteinte. "
                    "Réessayez demain, ou testez la démo RGPD en attendant.")
            raise EmbeddingUnavailable("La limite quotidienne de cette démo gratuite est atteinte. "
                                       "Réessayez demain.")
        _day["used"] += n


def _wait_for_minute_quota(n):
    """Sliding window: block until sending n more texts keeps us under TEXTS_PER_MINUTE."""
    while True:
        with _lock:
            now = time.time()
            while _sent and now - _sent[0][0] > 60:
                _sent.popleft()
            if sum(k for _, k in _sent) + n <= TEXTS_PER_MINUTE:
                _sent.append((now, n))
                return
            wait = 60 - (now - _sent[0][0]) + 0.5
        time.sleep(wait)


def _embed_gemini(texts, batch=20):
    global _gemini
    if _gemini is None:
        _gemini = OpenAI(base_url=os.environ["EMBED_BASE_URL"], api_key=os.environ["EMBED_API_KEY"])
    vectors = []
    for i in range(0, len(texts), batch):
        part = texts[i:i + batch]
        for attempt in range(3):
            _wait_for_minute_quota(len(part))
            try:
                r = _gemini.embeddings.create(model=GEMINI_MODEL, input=part)
                break
            except RateLimitError as e:
                print(f"   [index] quota Gemini : {str(e)[:400]}", flush=True)
                if "free_tier_requests" in str(e) and "limit: 1000" in str(e):
                    with _lock:                      # Google says the DAY is spent: no point waiting
                        _day.update(date=_today(), used=TEXTS_PER_DAY)
                    raise EmbeddingUnavailable("La limite quotidienne de cette démo gratuite est "
                                               "atteinte. Réessayez demain.")
                time.sleep(20 * (attempt + 1))
        else:
            raise EmbeddingUnavailable("Le service d'indexation est saturé. "
                                       "Réessayez dans quelques minutes.")
        vectors += [_unit(d.embedding) for d in r.data]
    return vectors


def embed(texts, kind="query"):
    """kind: "upload" (a visitor's document) or "query" (a question)."""
    if PROVIDER != "gemini":
        return _embed_local(texts)
    reserve_daily(len(texts), kind)
    return _embed_gemini(texts)


def collection(session_id):
    return _db.get_or_create_collection(f"session-{session_id}", embedding_function=None)


def chunk(pages):
    """Recursive chunking (works on any document) + a header saying where each chunk comes from."""
    chunks = []
    for p in pages:
        where = f"{p['source']}, page {p['page']}" if p["page"] else p["source"]
        for i, part in enumerate(_splitter.split_text(p["text"])):
            chunks.append({"id": f"{p['source']}#{p['page']}#{i}", "text": f"[{where}]\n{part}",
                           "meta": {"source": p["source"], **({"page": p["page"]} if p["page"] else {})}})
    return chunks


def _embed_batch(texts):
    """Chunks of a document already counted by reserve_daily()."""
    return _embed_gemini(texts) if PROVIDER == "gemini" else _embed_local(texts)


def add_document(session_id, path):
    pages, _ = ingest(path)
    return add_pages(session_id, pages)


def add_pages(session_id, pages, vectors=None):
    """vectors: already computed embeddings (same chunks, same order), to save quota."""
    chunks = chunk(pages)
    if vectors is not None and len(vectors) != len(chunks):
        raise ValueError(f"{len(vectors)} vecteurs pour {len(chunks)} chunks : le cache ne correspond pas.")
    if vectors is None and PROVIDER == "gemini":
        reserve_daily(len(chunks), "upload")       # the whole file, before the first call
    col = collection(session_id)
    for start in range(0, len(chunks), 256):
        batch = chunks[start:start + 256]
        col.upsert(ids=[c["id"] for c in batch], documents=[c["text"] for c in batch],
                   embeddings=(_embed_batch([c["text"] for c in batch]) if vectors is None
                               else [list(map(float, v)) for v in vectors[start:start + 256]]), metadatas=[c["meta"] for c in batch])
    return len(chunks)


def search(session_id, question, k=3):
    col = collection(session_id)
    if col.count() == 0:
        return []
    r = col.query(query_embeddings=embed([question]), n_results=min(k, col.count()),
                  include=["documents", "metadatas", "distances"])
    return [{"text": t, "meta": m, "score": 1 - d / 2}
            for t, m, d in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])]


def delete_session(session_id):
    """Privacy: a visitor's documents can be removed completely."""
    try:
        _db.delete_collection(f"session-{session_id}")
    except Exception:
        pass


if __name__ == "__main__":
    session = uuid.uuid4().hex
    for file in sys.argv[1:]:
        start = time.time()
        n = add_document(session, file)
        print(f"{file} : {n} chunks indexés en {time.time() - start:.1f} s")
    question = "Combien de temps une entreprise a-t-elle pour répondre à une demande d'accès ?"
    print(f"\nQ: {question}")
    for rank, h in enumerate(search(session, question), start=1):
        print(f"#{rank} score {h['score']:.3f} | {h['text'][:150]!r}")
    delete_session(session)
    print("\nSession de test supprimée.")