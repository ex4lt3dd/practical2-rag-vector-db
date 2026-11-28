"""Стадии 1-3 RAG: ingestion -> chunking -> embedding -> запись в Qdrant."""
import os, re, time, uuid, pathlib
import httpx
from pypdf import PdfReader
from qdrant_client import models
from common import client, COLLECTION, ensure_collection, dense_model, bm25_document, tokenize

DOCS_DIR = pathlib.Path(os.getenv("DOCS_DIR", "/data/docs"))
CHUNK, OVERLAP = 800, 100


def load_documents():
    """Источники: .md / .txt / .pdf из папки + страницы по URL из urls.txt (HTTP API)."""
    for p in sorted(DOCS_DIR.rglob("*")):
        if p.suffix in (".md", ".txt"):
            yield p.name, p.read_text(encoding="utf-8")
        elif p.suffix == ".pdf":
            yield p.name, "\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
    urls = DOCS_DIR / "urls.txt"
    if urls.exists():
        for u in urls.read_text().split():
            try:
                html = httpx.get(u, timeout=20, follow_redirects=True).text
                text = re.sub(r"<(script|style).*?</\1>", " ", html, flags=re.S)
                yield u, re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text))
            except Exception as e:
                print("skip", u, e)


def chunk_text(text):
    """Сначала делим по заголовкам markdown (структура), потом режем окном с перекрытием."""
    sections = re.split(r"\n(?=#{1,3} )", text)
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        title = sec.splitlines()[0].lstrip("# ").strip()
        start = 0
        while start < len(sec):
            piece = sec[start:start + CHUNK].strip()
            if len(piece) > 30:
                yield title, piece
            start += CHUNK - OVERLAP


def main():
    for _ in range(30):
        try:
            ensure_collection(); break
        except Exception:
            time.sleep(2)
    chunks = []
    for source, text in load_documents():
        for i, (title, piece) in enumerate(chunk_text(text)):
            chunks.append({"source": source, "section": title, "chunk_id": i, "text": piece})
    print(f"chunks: {len(chunks)}")
    if not chunks:
        return
    texts = [c["text"] for c in chunks]
    dense = list(dense_model().embed(texts))
    average_length = sum(len(tokenize(c["text"])) for c in chunks) / len(chunks)
    sparse = [bm25_document(c["text"], average_length) for c in chunks]
    points = [
        models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, f'{c["source"]}#{c["chunk_id"]}')),  # идемпотентно: повторный запуск не дублирует
            vector={"dense": d.tolist(), "bm25": s},
            payload=c,
        )
        for c, d, s in zip(chunks, dense, sparse)
    ]
    client.upsert(COLLECTION, points=points)
    print("upserted:", len(points))


if __name__ == "__main__":
    main()
