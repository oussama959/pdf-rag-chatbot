# PDF RAG Chatbot - light image: no PyTorch, no model inside (embeddings via the Gemini API).
FROM python:3.14-slim

# uv, copied from its official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1

# 1) Dependencies first: this layer stays in cache as long as pyproject/uv.lock don't change
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

# 2) Then the code, the interface and the public demo (never .env, never data/: see .dockerignore)
COPY src ./src
COPY static ./static
COPY demo ./demo

# Do not run as root
RUN useradd --create-home app && mkdir -p /app/data && chown app /app/data
USER app

ENV PATH="/app/.venv/bin:$PATH"
# Render gives the port in $PORT; 8000 on your PC
CMD ["sh", "-c", "uvicorn api:app --app-dir src --host 0.0.0.0 --port ${PORT:-8000}"]
