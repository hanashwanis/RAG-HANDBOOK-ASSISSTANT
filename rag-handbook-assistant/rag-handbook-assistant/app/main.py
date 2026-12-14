"""FastAPI server: serves the chat page and the JSON API."""
import logging
import time
from collections import defaultdict, deque

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from google.genai import errors
from pydantic import BaseModel, Field

from . import config
from .rag import RagPipeline

log = logging.getLogger("rag")
app = FastAPI(title="Handbook Assistant")
pipeline = RagPipeline()
_hits: dict[str, deque] = defaultdict(deque)


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    history: list[str] = Field(default_factory=list, max_length=10)


def _rate_limit(request: Request):
    """Small per-visitor limit so a public URL cannot drain the free quota."""
    # The proxy appends the real client address, so the last entry is the one to trust.
    forwarded = request.headers.get("x-forwarded-for", "")
    ip = forwarded.split(",")[-1].strip() or (request.client.host if request.client else "?")
    now, window = time.monotonic(), _hits[ip]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= config.RATE_LIMIT_PER_MINUTE:
        raise HTTPException(429, "Too many questions. Wait a minute and try again.")
    window.append(now)


@app.get("/")
def home():
    return FileResponse(config.ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"ok": True, "chunks": len(pipeline.chunks), "key_configured": bool(config.API_KEY)}


@app.get("/api/documents")
def documents():
    return {"documents": sorted({c.source for c in pipeline.chunks})}


@app.post("/api/ask")
def ask(body: Question, request: Request):
    _rate_limit(request)
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Type a question first.")
    try:
        return pipeline.ask(question, [q[:500] for q in body.history])
    except errors.APIError as exc:
        log.exception("Gemini API error")
        if exc.code == 429:
            raise HTTPException(429, "The AI provider's rate limit was reached. Try again shortly.")
        raise HTTPException(502, f"The AI provider returned an error ({exc.code}). Try again.")
    except RuntimeError as exc:
        log.exception("Configuration error")
        raise HTTPException(500, str(exc))
    except Exception:
        log.exception("Unexpected error")
        raise HTTPException(500, "Something went wrong while answering. Try again.")
