"""Compare bge-m3 (local) and gemini-embedding-001 (API) on the SAME chunks of the app
and the SAME 16 GDPR questions (8 EN + 8 FR), like in phase 3.

A model "finds" a question if the expected sentence is in one of its top-3 chunks.

    uv run src/compare_embed.py data/samples/gdpr.pdf
"""
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError

from index import chunk, embed as embed_bge
from ingest import ingest

load_dotenv()
K = 3
CACHE = Path("data/processed")
gemini = OpenAI(base_url=os.environ["EMBED_BASE_URL"], api_key=os.environ["EMBED_API_KEY"])

# (question EN, question FR, sentence that MUST be in the right passage)
QUESTIONS = [
    ("How long does a company have to answer a data subject access request?",
     "Combien de temps une entreprise a-t-elle pour répondre à une demande d'accès aux données ?",
     "within one month of receipt of the request"),
    ("How quickly must a personal data breach be reported to the supervisory authority?",
     "Dans quel délai faut-il signaler une violation de données personnelles à l'autorité de contrôle ?",
     "not later than 72 hours"),
    ("What is the maximum fine for breaking the GDPR?",
     "Quel est le montant maximal de l'amende en cas de violation du RGPD ?",
     "4 % of the total worldwide annual turnover"),
    ("From what age can a child consent alone to online services?",
     "À partir de quel âge un enfant peut-il consentir seul aux services en ligne ?",
     "at least 16 years old"),
    ("What is the right to be forgotten?",
     "Qu'est-ce que le droit à l'oubli ?",
     "erasure of personal data concerning him or her without undue delay"),
    ("When must an organisation appoint a data protection officer?",
     "Quand une organisation doit-elle désigner un délégué à la protection des données ?",
     "carried out by a public authority or body"),
    ("What is the right to data portability?",
     "Qu'est-ce que le droit à la portabilité des données ?",
     "structured, commonly used and machine-readable format"),
    ("On what legal grounds can personal data be processed?",
     "Sur quelles bases légales peut-on traiter des données personnelles ?",
     "has given consent to the processing of his or her personal data"),
]


def norm(text):
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    return re.sub(r"\s+", " ", text).lower()


def embed_gemini(texts, batch=20, pause=9):
    """Free tier: few tokens per minute -> small batches + a pause + retry on 429."""
    vectors = []
    for i in range(0, len(texts), batch):
        for attempt in range(5):
            try:
                r = gemini.embeddings.create(model="gemini-embedding-001", input=texts[i:i + batch])
                break
            except RateLimitError:
                wait = 30 * (attempt + 1)
                print(f"   429 (quota) -> pause {wait} s", flush=True)
                time.sleep(wait)
        else:
            raise SystemExit("Quota Gemini épuisé : réessaie plus tard (rien n'a été mis en cache).")
        vectors += [d.embedding for d in r.data]
        print(f"   gemini {len(vectors)}/{len(texts)}", flush=True)
        if i + batch < len(texts):
            time.sleep(pause)
    return vectors


def normalized(vectors):
    v = np.array(vectors, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def chunk_vectors(name, texts, fn):
    """Compute the chunk vectors once, then reuse them from disk (Gemini quota is precious)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"vectors_{name}.npy"
    if path.exists():
        return np.load(path)
    start = time.time()
    print(f"Embeddings de {len(texts)} chunks avec {name}...", flush=True)
    v = normalized(fn(texts))
    np.save(path, v)
    print(f"   fait en {time.time() - start:.0f} s", flush=True)
    return v


def main(pdf):
    pages, _ = ingest(pdf)
    chunks = chunk(pages)
    texts = [c["text"] for c in chunks]
    print(f"{len(chunks)} chunks")

    full = norm(" ".join(texts))
    for _, _, expected in QUESTIONS:
        if norm(expected) not in full:
            print(f"   ATTENTION : texte attendu introuvable : {expected!r}")

    models = {"bge-m3": embed_bge, "gemini": embed_gemini}
    results = {}
    for name, fn in models.items():
        docs = chunk_vectors(name, texts, fn)
        for lang, idx in (("EN", 0), ("FR", 1)):
            questions = [q[idx] for q in QUESTIONS]
            qv = normalized(fn(questions))
            hits1 = hits3 = 0
            misses = []
            for q, vec in zip(QUESTIONS, qv):
                top = np.argsort(-(docs @ vec))[:K]
                found = [norm(q[2]) in norm(texts[t]) for t in top]
                hits1 += found[0]
                hits3 += any(found)
                if not any(found):
                    misses.append(q[idx])
            results[(name, lang)] = (hits1, hits3, misses)

    print(f"\n{'modèle':<10}{'langue':<8}{'hit@1':<8}hit@3")
    for (name, lang), (h1, h3, _) in results.items():
        print(f"{name:<10}{lang:<8}{h1}/{len(QUESTIONS):<6}{h3}/{len(QUESTIONS)}")
    print("\nQuestions ratées (top-3) :")
    for (name, lang), (_, _, misses) in results.items():
        for m in misses:
            print(f"   {name} {lang} : {m}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/samples/gdpr.pdf")