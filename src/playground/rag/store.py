"""Chroma 벡터 저장소. 청크를 임베딩해서 저장하고, 질문과 가까운 청크를 찾는다."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path, PurePosixPath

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
    index: int = -1  # 문서 안에서 몇 번째 청크인지 (이웃 청크를 이어 붙일 때 쓴다)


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


def replace_source(source: str, chunks: list[Chunk], folder: str = "") -> None:
    """한 문서의 청크를 통째로 바꾼다.

    새 청크를 먼저 저장(upsert)하고, 성공한 뒤에만 더는 없는 예전 청크를 지운다.
    임베딩·저장이 중간에 실패해도 기존 색인은 그대로 남는다.
    folder: 어느 폴더에서 색인했는지. 폴더에서 사라진 문서를 정리할 때(remove_missing) 쓴다.
    """
    col = collection()
    # 다른 폴더에 상대 경로가 같은 문서가 있어도 섞이지 않게 조회와 ID를 폴더별로 나눈다
    old_ids = set(col.get(where=_in_folder(folder, source), include=[])["ids"])
    new_ids = [f"{folder}::{c.id}" for c in chunks]
    if chunks:
        col.upsert(
            ids=new_ids,
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "index": c.index, "folder": folder} for c in chunks],
        )
    stale = old_ids - set(new_ids)
    if stale:
        col.delete(ids=sorted(stale))


def remove_missing(folder: str, keep: set[str]) -> list[str]:
    """folder에서 색인했지만 지금은 keep에 없는(삭제·이름 변경된) 문서의 청크를 지운다."""
    col = collection()
    metadatas = col.get(where={"folder": folder}, include=["metadatas"])["metadatas"] or []
    gone = sorted({str(m["source"]) for m in metadatas} - keep)
    for source in gone:
        col.delete(where=_in_folder(folder, source))
    return gone


def _in_folder(folder: str, source: str) -> dict:
    return {"$and": [{"folder": folder}, {"source": source}]}


def search(query: str, k: int = 4) -> list[Hit]:
    col = collection()
    if col.count() == 0:
        return []
    result = col.query(query_texts=[query], n_results=min(k, col.count()))
    return [
        Hit(
            text=doc,
            source=_display_path(meta),
            distance=dist,
            index=int(meta.get("index", -1)),
        )
        for doc, meta, dist in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True
        )
    ]


def _display_path(meta: dict) -> str:
    """색인 폴더까지 붙인 출처. 폴더가 달라도 같은 이름인 문서를 구별하게 한다.

    지금 폴더 아래면 상대 경로(data/docs/a.md), 아니면 전체 경로로 보여 준다.
    """
    source = str(meta["source"])
    folder = str(meta.get("folder") or "")
    if not folder:
        return source
    path = PurePosixPath(folder) / source
    try:
        return path.relative_to(Path.cwd().resolve().as_posix()).as_posix()
    except ValueError:
        return path.as_posix()
