import os
from fastembed import TextEmbedding, SparseTextEmbedding
from qdrant_client import QdrantClient, models

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION = os.getenv("COLLECTION", "docs")
DENSE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # dim 384
DENSE_DIM = 384

client = QdrantClient(url=QDRANT_URL)
_dense = None
_sparse = None


def dense_model():
    global _dense
    if _dense is None:
        _dense = TextEmbedding(DENSE_MODEL)
    return _dense


def sparse_model():
    global _sparse
    if _sparse is None:
        _sparse = SparseTextEmbedding("Qdrant/bm25", language="russian")
    return _sparse


def to_sparse(e):
    return models.SparseVector(indices=e.indices.tolist(), values=e.values.tolist())


def ensure_collection():
    if client.collection_exists(COLLECTION):
        return
    client.create_collection(
        COLLECTION,
        vectors_config={"dense": models.VectorParams(size=DENSE_DIM, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
