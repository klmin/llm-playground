"""Chroma 벡터 저장소. 청크를 임베딩해서 저장하고, 질문과 가까운 청크를 찾는다."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

from playground.rag.chunking import Chunk

load_dotenv()

COLLECTION = "docs"


@dataclass(frozen=True)
class Hit:
    text: str
    source: str
    distance: float  # 작을수록 질문과 가깝다


def _embedding_function():
    # 컬렉션을 만든 임베딩 모델과 검색할 때의 모델이 같아야 한다.
    # 바꾸면 .chroma 폴더를 지우고 다시 색인한다.
    name = os.getenv("EMBEDDING_MODEL")
    if name:
        return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=name)
    return embedding_functions.DefaultEmbeddingFunction()


@cache
def collection():
    db = chromadb.PersistentClient(path=os.getenv("CHROMA_PATH", ".chroma"))
    return db.get_or_create_collection(COLLECTION, embedding_function=_embedding_function())


def replace_source(source: str, chunks: list[Chunk]) -> None:
    """한 문서의 청크를 통째로 바꾼다. 문서가 짧아졌을 때 예전 청크가 남지 않게 먼저 지운다."""
    col = collection()
    col.delete(where={"source": source})
    if not chunks:
        return
    col.add(
        ids=[c.id for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[{"source": c.source, "index": c.index} for c in chunks],
    )


def search(query: str, k: int = 4) -> list[Hit]:
    col = collection()
    if col.count() == 0:
        return []
    result = col.query(query_texts=[query], n_results=min(k, col.count()))
    return [
        Hit(text=doc, source=str(meta["source"]), distance=dist)
        for doc, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
        )
    ]
