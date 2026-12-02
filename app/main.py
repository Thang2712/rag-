"""HTTP API for the concierge bot.

Run:
    uvicorn app.main:app --reload
Then open http://localhost:8000/docs to try it in the browser.
"""

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app import config
from app.cli import HANDOFF_MESSAGE
from app.generator import generate
from app.retriever import retrieve

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Warm-up: the first request is slow because Ollama loads Gemma into VRAM
    # and PyTorch initialises its kernels. Do that once at startup instead.
    start = time.perf_counter()
    docs = retrieve("What time is breakfast?")
    generate("What time is breakfast?", docs)
    logger.info("Warm-up done in %.1fs", time.perf_counter() - start)
    yield


app = FastAPI(title="Hoi An Concierge API", lifespan=lifespan)


class ChatRequest(BaseModel):
    session_id: str = Field(..., examples=["guest-123"])
    message: str = Field(..., min_length=1, max_length=1000, examples=["mấy giờ ăn sáng?"])


class ChatResponse(BaseModel):
    answer: str
    handoff: bool          # True = the bot passed the question to reception
    top_score: float       # best reranker score, useful for debugging
    retrieve_s: float      # embedding + Qdrant + reranker
    generate_s: float      # LLM (0 when handed off)
    latency_s: float       # total


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest) -> ChatResponse:
    # A plain `def` (not `async def`): this is slow, blocking work (models + LLM),
    # so FastAPI runs it in a worker thread and the server stays responsive.
    # Same logic as answer() in cli.py, split in two steps so each can be timed.
    t0 = time.perf_counter()
    docs = retrieve(req.message)
    top_score = docs[0]["score"] if docs else 0.0
    t1 = time.perf_counter()

    handoff = top_score < config.SCORE_THRESHOLD
    reply = HANDOFF_MESSAGE if handoff else generate(req.message, docs)
    t2 = time.perf_counter()

    return ChatResponse(
        answer=reply,
        handoff=handoff,
        top_score=round(top_score, 4),
        retrieve_s=round(t1 - t0, 2),
        generate_s=round(t2 - t1, 2),
        latency_s=round(t2 - t0, 2),
    )
