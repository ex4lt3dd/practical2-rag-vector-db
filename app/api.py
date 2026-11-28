"""Стадии 4-5 RAG: гибридный поиск (dense + BM25, RRF) -> генерация ответа."""
import os
import httpx
from fastapi import FastAPI
from pydantic import BaseModel
from qdrant_client import models
from common import client, COLLECTION, dense_model, sparse_model, to_sparse

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:1.5b")
app = FastAPI(title="RAG demo")


class Q(BaseModel):
    question: str
    top_k: int = 4


def search(question: str, k: int):
    d = next(iter(dense_model().query_embed(question))).tolist()
    s = to_sparse(next(iter(sparse_model().query_embed(question))))
    res = client.query_points(
        COLLECTION,
        prefetch=[
            models.Prefetch(query=d, using="dense", limit=20),
            models.Prefetch(query=s, using="bm25", limit=20),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=k,
        with_payload=True,
    )
    return res.points


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/ask")
def ask(q: Q):
    hits = search(q.question, q.top_k)
    context = "\n\n".join(f"[{i+1}] ({h.payload['source']}) {h.payload['text']}" for i, h in enumerate(hits))
    prompt = (
        "Отвечай на вопрос ТОЛЬКО по контексту ниже. Если ответа в контексте нет — скажи, что не знаешь. "
        "Ссылайся на номера источников [1], [2].\n\n"
        f"Контекст:\n{context}\n\nВопрос: {q.question}\nОтвет:"
    )
    r = httpx.post(f"{OLLAMA_URL}/api/generate", json={"model": LLM_MODEL, "prompt": prompt, "stream": False}, timeout=300)
    return {
        "answer": r.json().get("response"),
        "sources": [{"source": h.payload["source"], "section": h.payload["section"], "score": h.score} for h in hits],
    }
