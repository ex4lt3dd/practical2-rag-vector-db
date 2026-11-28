import hashlib
import os
import re
from collections import Counter

import httpx
import numpy as np
from qdrant_client import QdrantClient, models

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "embeddinggemma:300m")
COLLECTION = os.getenv("COLLECTION", "docs")
DENSE_DIM = 768
BM25_K1, BM25_B = 1.2, 0.75
TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)

client = QdrantClient(url=QDRANT_URL)
_dense = None


class OllamaDenseEmbedding:
    def _embed(self, texts):
        response = httpx.post(
            f"{OLLAMA_URL}/api/embed",
            json={"model": EMBED_MODEL, "input": texts},
            timeout=300,
        )
        response.raise_for_status()
        return [np.asarray(vector, dtype=np.float32) for vector in response.json()["embeddings"]]

    def embed(self, texts):
        yield from self._embed(texts)

    def query_embed(self, text):
        yield from self._embed([text])


def dense_model():
    global _dense
    if _dense is None:
        _dense = OllamaDenseEmbedding()
    return _dense


def _term_index(token):
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "little")


def tokenize(text):
    return TOKEN_RE.findall(text.casefold())


def bm25_document(text, average_length):
    tokens = tokenize(text)
    counts = Counter(tokens)
    length = max(len(tokens), 1)
    average_length = max(average_length, 1.0)
    indices, values = [], []
    for token, frequency in counts.items():
        norm = BM25_K1 * (1 - BM25_B + BM25_B * length / average_length)
        weight = frequency * (BM25_K1 + 1) / (frequency + norm)
        indices.append(_term_index(token))
        values.append(weight)
    return models.SparseVector(indices=indices, values=values)


def bm25_query(text):
    indices = sorted({_term_index(token) for token in tokenize(text)})
    return models.SparseVector(indices=indices, values=[1.0] * len(indices))


def ensure_collection():
    if client.collection_exists(COLLECTION):
        return
    client.create_collection(
        COLLECTION,
        vectors_config={"dense": models.VectorParams(size=DENSE_DIM, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
