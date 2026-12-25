# PDF RAG Chatbot

Ask questions about your documents (PDF, Word, text) and get answers **with their sources**:
every sentence cites the passage it comes from, and you can open that passage to check it.

**Live demo:** https://pdf-rag-chatbot-nysa.onrender.com
(free hosting: after 15 minutes without visitors the server sleeps, so the first visit can take about a minute)

![GDPR demo](docs/screenshot.png)

![Your documents](docs/screenshot-upload.png)

## What it does

- **Demo mode:** the EU GDPR (88 pages) is already indexed. Ask in French or English.
- **Your documents:** upload PDF, DOCX, TXT or MD files (up to 5 MB / 20 pages each) and chat with them.
- **Answers with citations** `[1]`, `[2]`, and the source excerpts shown under each answer.
- **Says "I don't know"** when the answer is not in the documents, instead of inventing one.
- **Citation check:** the app flags answers that cite a source that doesn't exist, or cite nothing.
- **Privacy:** each visitor has an isolated session; "Delete my documents" removes them completely.

## How it works

```mermaid
flowchart LR
    A[PDF / DOCX / TXT] --> B[Extract text<br/>remove headers & footers]
    B --> C[Split into passages<br/>800 characters]
    C --> D[Embeddings<br/>Gemini API]
    D --> E[(Chroma<br/>one collection per session)]
    Q[Question] --> D2[Embedding] --> E
    E -->|top 3 passages| L[LLM on Groq<br/>answer only from sources]
    L --> R[Answer + citations + excerpts]
```

1. **Ingestion:** text is read page by page; repeated headers and footers (page numbers,
   document titles) are detected automatically and removed; broken lines are glued back together.
2. **Chunking:** passages of ~800 characters with overlap, each tagged with its file and page.
3. **Retrieval:** the question is embedded and the 3 closest passages are retrieved.
4. **Generation:** the LLM must answer only from these passages, in the language of the question,
   and cite them. If they don't contain the answer, it says so.

## Engineering decisions (measured, not guessed)

| Decision | Why |
|---|---|
| **Gemini embeddings instead of a local model** | Compared on the same 16 questions (8 EN + 8 FR): `gemini-embedding-001` and `bge-m3` both find the right passage in the top 3 for 7/8 questions in each language. Same quality where it matters, but no 2 GB model in memory: the whole app runs in **~195 MB of RAM** (limit 512 MB). |
| **Rate limiter** | The free Gemini tier counts each text as a request: 100 per minute, 1,000 per day. A server-wide sliding window keeps the app under 90 per minute, and a daily budget keeps 150 requests for questions, so the demo keeps answering when the upload budget of the day is spent. |
| **Pre-indexed demo** | The GDPR vectors are computed once and stored in the repo: the demo is rebuilt in seconds at startup, with zero API calls (free servers lose their disk on restart). |
| **LLM fallback** | `qwen/qwen3.8-27b` on Groq, with `openai/gpt-oss-120b` as fallback and exponential backoff on rate limits. |
| **Light Docker image** | No PyTorch in the server image (local embeddings are an optional extra). Runs as a non-root user. |

## Run it locally

Requirements: Python 3.14, [uv](https://docs.astral.sh/uv/), a free [Groq](https://console.groq.com) key
and a free [Gemini](https://aistudio.google.com/apikey) key.

```bash
git clone https://github.com/oussama959/pdf-rag-chatbot.git
cd pdf-rag-chatbot
uv sync
```

Create a `.env` file (never commit it):

```
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=your_groq_key
LLM_MODEL=qwen/qwen3.8-27b
LLM_FALLBACK_MODEL=openai/gpt-oss-120b
EMBED_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
EMBED_API_KEY=your_gemini_key
```

```bash
uv run python -m uvicorn api:app --app-dir src --port 8000
# open http://localhost:8000
```

With Docker:

```bash
docker build -t pdf-rag-chatbot .
docker run --rm --env-file .env --memory=512m -p 8000:8000 pdf-rag-chatbot
```

Local embeddings instead of Gemini (needs PyTorch, a GPU helps): `uv sync --extra local`,
then set `EMBED_PROVIDER=local`.

## Project structure

```
src/ingest.py         read PDF / DOCX / TXT, clean headers, footers and broken lines
src/index.py          chunking, embeddings, rate limiter, Chroma (one collection per session)
src/answer.py         prompt, LLM call, citation check
src/llm.py            OpenAI-compatible client with retries and fallback model
src/api.py            FastAPI: sessions, upload limits, questions, deletion
src/build_demo.py     rebuild the GDPR demo from demo/ at startup
src/compare_embed.py  the embedding comparison (bge-m3 vs Gemini)
static/index.html     the chat interface (HTML/CSS/JS, no framework)
```

## Limitations

- **Free tiers:** about 15 uploads of 20 pages per day for all visitors together; the first visit
  after a pause is slow.
- **Not for confidential documents:** passages are sent to third-party APIs (Groq, Google) on their
  free tiers. A production version for a client would use paid plans with data-processing terms,
  or models hosted on the client's own servers.
- **A valid citation is not always a correct answer:** the citation check verifies that sources exist,
  not that the sentence is true. That's why the excerpts are shown: always check them.
- **Scanned PDFs** (images without text) are not supported in this version (no OCR).
- **Sessions are temporary:** uploaded documents disappear when the server restarts.

## Credits

Demo document: Regulation (EU) 2016/679 (GDPR), [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2016/679/oj),
© European Union. Reuse authorised provided the source is acknowledged.
