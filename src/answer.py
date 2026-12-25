"""Answer a question from the visitor's own documents, with numbered sources.

    uv run src/answer.py
"""
import re

from index import search
from llm import LLMUnavailable, chat

K = 3
PROMPT = """You are an assistant that answers ONLY from the numbered sources below.
Rules:
- Answer in the SAME LANGUAGE as the question.
- After each fact, cite its source number in brackets, like [1] or [2].
- If the sources do not contain the answer, say that you don't know (in the language of the question).
- Never use your own knowledge. Never invent a number, a date, a name or a source.
- Maximum 5 sentences.

Sources:
{sources}

Question: {question}"""


def label(meta):
    return f"{meta['source']}, page {meta['page']}" if meta.get("page") else meta["source"]


def check_citations(text, n_sources):
    """Guard in code: every [n] must point to a real source, and an answer needs sources."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    if any(not 1 <= n <= n_sources for n in cited):
        return "invented_source"
    refused = any(w in text.lower() for w in ("don't know", "do not know", "ne sais pas", "pas l'information"))
    if not cited and not refused:
        return "no_source"
    return "ok" if cited else "refused"


def answer(session_id, question):
    hits = search(session_id, question, k=K)
    if not hits:
        return {"answer": "Importez d'abord un document, puis posez votre question.",
                "sources": [], "check": "no_document", "model": None}
    sources = "\n\n".join(f"[{i}] ({label(h['meta'])})\n{h['text']}" for i, h in enumerate(hits, start=1))
    try:
        text, model = chat([{"role": "user", "content": PROMPT.format(sources=sources, question=question)}])
    except LLMUnavailable as e:
        return {"answer": str(e), "sources": [], "check": "llm_unavailable", "model": None}
    return {
        "answer": text.strip(),
        "sources": [{"n": i, "label": label(h["meta"]),
                     "excerpt": h["text"].split("\n", 1)[-1][:300]} for i, h in enumerate(hits, start=1)],
        "check": check_citations(text, len(hits)),
        "model": model,
    }
"""Answer a question from the visitor's own documents, with numbered sources.

    uv run src/answer.py
"""
import re

from index import EmbeddingUnavailable, search
from llm import LLMUnavailable, chat

K = 3
PROMPT = """You are an assistant that answers ONLY from the numbered sources below.
Rules:
- Answer in the SAME LANGUAGE as the question.
- After each fact, cite its source number in brackets, like [1] or [2].
- If the sources do not contain the answer, say that you don't know (in the language of the question).
- Never use your own knowledge. Never invent a number, a date, a name or a source.
- Maximum 5 sentences.

Sources:
{sources}

Question: {question}"""


def label(meta):
    return f"{meta['source']}, page {meta['page']}" if meta.get("page") else meta["source"]


def check_citations(text, n_sources):
    """Guard in code: every [n] must point to a real source, and an answer needs sources."""
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", text)}
    if any(not 1 <= n <= n_sources for n in cited):
        return "invented_source"
    refused = any(w in text.lower() for w in ("don't know", "do not know", "ne sais pas", "pas l'information"))
    if not cited and not refused:
        return "no_source"
    return "ok" if cited else "refused"


def answer(session_id, question):
    try:
        hits = search(session_id, question, k=K)
    except EmbeddingUnavailable as e:
        return {"answer": str(e), "sources": [], "check": "llm_unavailable", "model": None}
    if not hits:
        return {"answer": "Importez d'abord un document, puis posez votre question.",
                "sources": [], "check": "no_document", "model": None}
    sources = "\n\n".join(f"[{i}] ({label(h['meta'])})\n{h['text']}" for i, h in enumerate(hits, start=1))
    try:
        text, model = chat([{"role": "user", "content": PROMPT.format(sources=sources, question=question)}])
    except LLMUnavailable as e:
        return {"answer": str(e), "sources": [], "check": "llm_unavailable", "model": None}
    return {
        "answer": text.strip(),
        "sources": [{"n": i, "label": label(h["meta"]),
                     "excerpt": h["text"].split("\n", 1)[-1][:300]} for i, h in enumerate(hits, start=1)],
        "check": check_citations(text, len(hits)),
        "model": model,
    }


if __name__ == "__main__":
    import uuid

    from index import add_document, delete_session

    session = uuid.uuid4().hex
    for f in ["data/samples/procedure_rgpd.docx", "data/samples/handbook.pdf"]:
        print(f"{f} : {add_document(session, f)} chunks")
    for q in ["En combien de jours Nordia répond-elle aux demandes RGPD ?",
              "Who must approve a holiday request?",
              "Quel est le salaire du DPO ?"]:
        r = answer(session, q)
        print(f"\nQ: {q}\nR: {r['answer']}\n   modèle : {r['model']} | contrôle : {r['check']}")
        for s in r["sources"]:
            print(f"   [{s['n']}] {s['label']}")
    delete_session(session)

if __name__ == "__main__":
    import uuid

    from index import add_document, delete_session

    session = uuid.uuid4().hex
    for f in ["data/samples/procedure_rgpd.docx", "data/samples/handbook.pdf"]:
        print(f"{f} : {add_document(session, f)} chunks")
    for q in ["En combien de jours Nordia répond-elle aux demandes RGPD ?",
              "Who must approve a holiday request?",
              "Quel est le salaire du DPO ?"]:
        r = answer(session, q)
        print(f"\nQ: {q}\nR: {r['answer']}\n   modèle : {r['model']} | contrôle : {r['check']}")
        for s in r["sources"]:
            print(f"   [{s['n']}] {s['label']}")
    delete_session(session)