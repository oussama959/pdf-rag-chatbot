"""The web API of the PDF RAG Chatbot.

    uv run python -m uvicorn api:app --reload --app-dir src
    then open http://127.0.0.1:8000/docs
"""
import re
import shutil
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from answer import answer
from build_demo import DEMO, ensure_demo
from index import EmbeddingUnavailable, add_pages, collection, delete_session
from ingest import READERS, ingest

MAX_FILE_MB = 5
MAX_PAGES = 20
MAX_CHARS = 60_000          # ~20 pages, for Word and text files that have no pages

ensure_demo()                # GDPR demo, shared by everybody, read-only
app = FastAPI(title="PDF RAG Chatbot")


def check_session(session_id):
    if session_id != DEMO and not re.fullmatch(r"[0-9a-f]{32}", session_id):
        raise HTTPException(400, "Identifiant de session invalide.")


class Question(BaseModel):
    session_id: str
    question: str


@app.get("/api/health")
def health():
    return {"status": "ok", "demo_chunks": collection(DEMO).count()}


@app.post("/api/session")
def new_session():
    return {"session_id": uuid.uuid4().hex}


@app.post("/api/upload")
def upload(session_id: str = Form(...), files: list[UploadFile] = File(...)):
    check_session(session_id)
    if session_id == DEMO:
        raise HTTPException(403, "La session de démonstration est en lecture seule.")
    report = []
    for f in files:
        name = Path(f.filename or "document").name                  # no folders in the name
        if Path(name).suffix.lower() not in READERS:
            raise HTTPException(400, f"{name} : format non pris en charge (PDF, DOCX, TXT, MD).")
        with tempfile.TemporaryDirectory() as tmp:                  # the file is deleted right after
            path = Path(tmp) / name
            with path.open("wb") as out:
                shutil.copyfileobj(f.file, out)
            if path.stat().st_size > MAX_FILE_MB * 1024 * 1024:
                raise HTTPException(413, f"{name} : fichier trop gros (maximum {MAX_FILE_MB} Mo).")
            try:
                pages, _ = ingest(path)
            except ValueError as e:
                raise HTTPException(400, f"{name} : {e}")
            chars = sum(len(p["text"]) for p in pages)
            if len(pages) > MAX_PAGES or chars > MAX_CHARS:
                raise HTTPException(413, f"{name} : document trop long pour la démo "
                                         f"(maximum {MAX_PAGES} pages).")
            try:
                n = add_pages(session_id, pages)
            except EmbeddingUnavailable as e:
                raise HTTPException(503, str(e))
            report.append({"file": name, "pages": len(pages), "chunks": n})
    return {"session_id": session_id, "documents": report}


@app.post("/api/ask")
def ask(q: Question):
    check_session(q.session_id)
    if not q.question.strip():
        raise HTTPException(400, "La question est vide.")
    return answer(q.session_id, q.question.strip()[:1000])


@app.delete("/api/session/{session_id}")
def end_session(session_id: str):
    check_session(session_id)
    if session_id == DEMO:
        raise HTTPException(403, "La session de démonstration ne peut pas être supprimée.")
    delete_session(session_id)
    return {"deleted": session_id}


# The web interface (static/index.html), served at "/". Mounted last so /api/... stays first.
app.mount("/", StaticFiles(directory=Path(__file__).parent.parent / "static", html=True), name="ui")