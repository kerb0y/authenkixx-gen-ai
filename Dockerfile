# Authenkixx Gen AI prototype (FastAPI) — Railway-ready.
# Python 3.12, no real data, dummy data only.
# GENAI_API_KEY is NOT set here: without it the service runs in
# RAG-only mode (generative_ai: "disabled_no_api_key"). The key is
# set later by the owner in the Railway dashboard, never in this repo.
FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY data ./data

EXPOSE 8000

# Railway injects $PORT at runtime; use the shell form so it expands.
CMD uvicorn app.main:app --host 0.0.0.0 --port $PORT
