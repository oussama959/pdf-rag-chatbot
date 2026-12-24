"""Indexing and search: chunks -> bge-m3 vectors -> one Chroma collection PER SESSION.
Each visitor only ever searches in their own documents.

    uv run src/index.py data/samples/gdpr.pdf data/samples/handbook.pdf
"""
import sys
import time
import uuid

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ingest import ingest

EMBED_MODEL = "BAAI/bge-m3"
DB_PATH = "data/chroma"
_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100,
                                           separators=["\n\n", "\n", ". ", " ", ""])
_db = chromadb.PersistentClient(path=DB_PATH)
_embedder = None


def embedder():
    """bge-m3 runs inside Python (no Ollama on the server). Loaded once, on GPU if there is one."""
    global _embedder
    if _embedder is None:
        import torch
        from sentence_transformers import SentenceTransformer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"   [index] chargement de {EMBED_MODEL} sur {device}...", flush=True)
        _embedder = SentenceTransformer(EMBED_MODEL, device=device)
    return _embedder


def embed(texts):
    return embedder().encode(texts, batch_size=16, normalize_embeddings=True).tolist()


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


def add_document(session_id, path):
    pages, _ = ingest(path)
    return add_pages(session_id, pages)


def add_pages(session_id, pages):
    chunks = chunk(pages)
    col = collection(session_id)
    for start in range(0, len(chunks), 256):
        batch = chunks[start:start + 256]
        col.upsert(ids=[c["id"] for c in batch], documents=[c["text"] for c in batch],
                   embeddings=embed([c["text"] for c in batch]), metadatas=[c["meta"] for c in batch])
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