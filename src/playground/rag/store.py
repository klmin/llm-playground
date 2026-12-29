"""벡터 저장소. 청크를 임베딩해서 저장하고, 질문과 가까운 청크를 찾는다.

저장소는 OpenSearch(rag/opensearch.py)나, SEARCH_DB=chroma면 Chroma(로컬 폴더)다.

컬렉션은 둘이다. docs는 청크(본문과 벡터), docs-passages는 청크를 나눈 구절의 벡터와 청크 ID다.
벡터 검색은 둘을 함께 보고, 청크마다 자신과 구절 가운데 가장 가까운 거리로 줄 세운다.
"""

from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import cache, lru_cache
from pathlib import Path, PurePosixPath

import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

from playground import tracing
from playground.rag import homes, opensearch, references
from playground.rag import rerank as reranking
from playground.rag.acl import Scope
from playground.rag.cache import embedding_model
from playground.rag.chunking import Chunk, passages
from playground.rag.keyword import BM25, rrf

load_dotenv()

COLLECTION = "docs"
PASSAGES = "docs-passages"


# 검색 방식: 벡터(뜻), 키워드(BM25, 단어), 둘을 RRF로 합친 하이브리드
SEARCH_MODES = ("vector", "keyword", "hybrid")
DEFAULT_MODE = "hybrid"
# 하이브리드에서 벡터·키워드 각각 이만큼 후보를 가져와 합친 뒤 k개를 고른다.
# 리랭킹도 이만큼 읽는다. 40이면 hit가 조금 오르지만 리랭킹 시간이 두 배다(docs/progress.md)
CANDIDATES = 20
# 청크 n개를 찾을 때 구절은 이 배수만큼 가져온다. 한 청크의 구절이 여럿 올라와도 n개가 남게 한다
PASSAGES_PER_CHUNK = 8
# 리랭킹 모델에 청크마다 질문과 가까운 구절을 이만큼 읽힌다
RERANK_PASSAGES = 2


@dataclass(frozen=True)
class Hit:
    text: str
    source: str
    distance: float | None  # 벡터 거리. 작을수록 질문과 가깝다. 키워드로만 찾았으면 None
    index: int = -1  # 문서 안에서 몇 번째 청크인지 (이웃 청크를 이어 붙일 때 쓴다)
    id: str = ""  # 저장소의 청크 ID (검색 결과를 합칠 때 같은 청크를 알아본다)
    # 키워드면 BM25 점수, 하이브리드면 RRF 점수, 리랭킹했으면 cross-encoder 점수. 클수록 가깝다
    score: float | None = None
    folder: str = ""  # 색인한 폴더. 참조가 같은 제목의 문서 중 어느 것을 가리키는지 고를 때 쓴다
    path: str = ""  # 색인 폴더 기준 상대 경로 (ACL이 문서를 가리키는 이름)
    page: int | None = None  # PDF의 쪽 번호 (청크가 시작한 쪽)
    last_page: int | None = None  # 청크가 끝난 쪽 (끝 쪽을 남기기 전에 색인한 청크는 None)

    @property
    def cited(self) -> str:
        """답과 출처 목록에 보여 줄 이름. 쪽이 있으면 쪽까지 (docs/규정.pdf p.3, 넘으면 p.3-4)"""
        if not self.page:
            return self.source
        spans = self.last_page and self.last_page != self.page
        pages = f"{self.page}-{self.last_page}" if spans else f"{self.page}"
        return f"{self.source} p.{pages}"


def _embedding_function():
    # 컬렉션을 만든 임베딩 모델과 검색할 때의 모델이 같아야 한다.
    # 바꾸면 .chroma 폴더를 지우고 다시 색인한다.
    name = os.getenv("EMBEDDING_MODEL")
    if name:
        return embedding_functions.SentenceTransformerEmbeddingFunction(model_name=name)
    return embedding_functions.DefaultEmbeddingFunction()


@cache
def embedder():
    """임베딩 함수 하나를 색인·검색·답 캐시가 같이 쓴다 (모델을 두 번 읽지 않게)"""
    return _embedding_function()


@cache
def _client():
    if url := opensearch.url():
        return opensearch.Client(url, embedding_model())
    return chromadb.PersistentClient(path=os.getenv("CHROMA_PATH", ".chroma"))


@cache
def collection():
    return _client().get_or_create_collection(COLLECTION, embedding_function=embedder())


@cache
def _passages():
    # 청크의 거리와 견주므로 거리 함수가 같아야 한다 (예전 Chroma로 만든 색인은 다를 수 있다)
    space = collection().configuration["hnsw"]["space"]
    return _client().get_or_create_collection(
        PASSAGES, embedding_function=embedder(), configuration={"hnsw": {"space": space}}
    )


@lru_cache(maxsize=32)
def _query_vector(query: str):
    """질문의 벡터. 검색 한 번에 첫 검색·리랭킹·참조 따라가기가 같이 쓴다"""
    return embedder().embed_query([query])


def embed(texts: list[str]) -> list[list[float]]:
    return [[float(x) for x in vector] for vector in embedder()(texts)]


def reset() -> None:
    """설정(SEARCH_DB, CHROMA_PATH, 임베딩 함수)을 바꾼 뒤 다시 읽게 한다 (테스트)"""
    _query_vector.cache_clear()
    _passages.cache_clear()
    collection.cache_clear()
    _client.cache_clear()
    embedder.cache_clear()


def replace_source(
    source: str, chunks: list[Chunk], folder: str = "", extra: dict | None = None
) -> None:
    """한 문서의 청크를 통째로 바꾼다.

    임베딩을 모두 끝낸 뒤 새 청크를 저장(upsert)하고, 성공한 뒤에만 더는 없는 예전 청크를 지운다.
    중간에 실패해도 기존 색인으로 검색된다. 구절을 먼저 쓴다: fingerprint가 있는 청크를 먼저 쓰면
    그사이 실패했을 때 증분 색인이 다 된 문서로 보고 건너뛴다.
    folder: 어느 폴더에서 색인했는지. 폴더에서 사라진 문서를 정리할 때(remove_missing) 쓴다.
    extra: 청크마다 같이 남길 값 (예: 청크 크기. 평가 결과에 어떤 설정이었는지 남길 때 쓴다)
    """
    col = collection()
    owner = homes.owner_of(folder, source)
    # 권한(acl.Scope)이 거르는 표시. 주인이 없으면 남기지 않는다. 벡터 검색은 구절에서 거르므로
    # 구절에도 똑같이 남긴다
    owned = {"private": True, "owner": owner} if owner else {}
    # 다른 폴더에 상대 경로가 같은 문서가 있어도 섞이지 않게 조회와 ID를 폴더별로 나눈다
    old_ids = set(col.get(where=_in_folder(folder, source), include=[])["ids"])
    new_ids = [f"{folder}::{c.id}" for c in chunks]
    vectors = embed([c.text for c in chunks]) if chunks else []
    _replace_passages(source, folder, dict(zip(new_ids, chunks, strict=True)), owned)
    if chunks:
        col.upsert(
            ids=new_ids,
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[
                {**(extra or {}), **_page(c), "source": c.source, "index": c.index}
                | {"folder": folder, **owned}
                for c in chunks
            ],
        )
    stale = old_ids - set(new_ids)
    if stale:
        col.delete(ids=sorted(stale))


def _replace_passages(source: str, folder: str, chunks: dict[str, Chunk], owned: dict) -> None:
    """한 문서의 구절을 통째로 바꾼다. chunks: 청크 ID → 청크, owned: 주인 표시"""
    col = _passages()
    rows = [
        (f"{id_}/{n}", text, {"folder": folder, "source": source, "chunk": id_, **owned})
        for id_, chunk in chunks.items()
        for n, text in enumerate(passages(chunk.text))
    ]
    old_ids = set(col.get(where=_in_folder(folder, source), include=[])["ids"])
    vectors = embed([text for _, text, _ in rows]) if rows else []
    # 구절은 청크보다 몇 배 많아 긴 문서면 저장소가 한 번에 받는 수를 넘는다
    size = _client().get_max_batch_size()
    for at in range(0, len(rows), size):
        ids, _, metadatas = zip(*rows[at : at + size], strict=True)
        col.upsert(ids=[*ids], embeddings=vectors[at : at + size], metadatas=[*metadatas])
    stale = sorted(old_ids - {id_ for id_, _, _ in rows})
    for at in range(0, len(stale), size):
        col.delete(ids=stale[at : at + size])


def _page(c: Chunk) -> dict:
    # Chroma 메타데이터는 None을 받지 않아 쪽이 없으면 키를 뺀다. 끝 쪽은 쪽을 넘지 않아도
    # 남긴다: upsert는 넘긴 키만 갱신해서, 빼면 같은 ID로 다시 색인할 때 예전 끝 쪽이 남는다
    if c.page is None:
        return {}
    return {"page": c.page, "last_page": c.last_page or c.page}


def remove_missing(folder: str, keep: set[str]) -> list[str]:
    """folder에서 색인했지만 지금은 keep에 없는(삭제·이름 변경된) 문서의 청크를 지운다."""
    gone = sorted(sources(folder) - keep)
    for source in gone:
        remove_source(source, folder)
    return gone


def remove_source(source: str, folder: str = "") -> None:
    """한 문서의 청크를 모두 지운다. 없으면 아무 일도 하지 않는다."""
    # 청크가 남아 있어야 중간에 실패해도 remove_missing이 다시 지운다
    _passages().delete(where=_in_folder(folder, source))
    collection().delete(where=_in_folder(folder, source))


def source_fingerprint(source: str, folder: str = "") -> str | None:
    """한 문서의 청크에 남긴 fingerprint (replace_source의 extra).

    모든 청크가 같은 값일 때만 돌려준다. 청크가 없거나, 값이 없거나, 섞여 있으면 None.
    replace_source가 새 청크를 저장한 뒤 예전 청크를 지우다 실패하면 값이 섞여 남는데,
    그때 같다고 보면 예전 청크가 계속 검색된다
    """
    got = collection().get(where=_in_folder(folder, source), include=["metadatas"])
    return _common_fingerprint(got["metadatas"] or [])


def chunk_count(source: str, folder: str = "") -> int:
    return len(collection().get(where=_in_folder(folder, source), include=[])["ids"])


def sources(folder: str) -> set[str]:
    """folder에서 색인한 문서들"""
    metadatas = collection().get(where={"folder": folder}, include=["metadatas"])["metadatas"]
    return {str(m["source"]) for m in metadatas or []}


def fingerprints(folder: str) -> dict[str, str | None]:
    """folder에서 색인한 문서마다 source_fingerprint. 폴더 전체를 한 번에 읽는다 (맞춰 보기)"""
    metadatas = collection().get(where={"folder": folder}, include=["metadatas"])["metadatas"]
    by_source: dict[str, list] = defaultdict(list)
    for m in metadatas or []:
        by_source[str(m["source"])].append(m)
    return {source: _common_fingerprint(ms) for source, ms in by_source.items()}


def _common_fingerprint(metadatas: list) -> str | None:
    values = {m.get("fingerprint") for m in metadatas}
    value = values.pop() if len(values) == 1 else None
    return str(value) if value is not None else None


def _in_folder(folder: str, source: str) -> dict:
    return {"$and": [{"folder": folder}, {"source": source}]}


def indexed_count() -> int:
    """색인된 청크 수. 0이면 아직 rag-ingest를 하지 않은 것."""
    return collection().count()


def chunk_settings() -> list[dict]:
    """색인에 섞여 있는 청크 설정들 (size, overlap). 설정 없이 색인한 청크는 빈 dict."""
    metadatas = collection().get(include=["metadatas"])["metadatas"] or []
    found = {(m.get("size"), m.get("overlap")) for m in metadatas}
    return [
        {k: v for k, v in (("size", size), ("overlap", overlap)) if v is not None}
        for size, overlap in sorted(found, key=str)
    ]


def search(
    query: str,
    k: int = 4,
    mode: str = DEFAULT_MODE,
    rerank: bool | None = None,
    follow_refs: bool = True,
    scope: Scope | None = None,
    files: Sequence[str] | None = None,
) -> list[Hit]:
    """query와 가까운 청크 k개. mode: vector | keyword | hybrid (SEARCH_MODES).

    rerank=True면 mode로 후보를 CANDIDATES개 가져와 cross-encoder로 다시 순위를 매긴다.
    None이면 환경 변수 RERANK를 따른다(기본 켬). 이때는 모델을 읽지 못해도 리랭킹 없이 찾는다.
    follow_refs(기본 켬)면 결과 청크가 "○○ 문서를 따른다"처럼 가리키는 문서에서도 한 청크씩 찾아
    그 청크 바로 뒤에 넣는다(rag/references.py). 결과는 여전히 k개다.
    scope: 볼 수 있는 문서 범위(rag/acl.py). 벡터·키워드 후보, 리랭킹 후보, 참조 따라가기 모두
           이 안에서만 찾는다. None이면 제한 없음
    files: 이 문서들(Hit.source)에서만 찾는다. scope와 함께 걸어, 볼 수 없거나 없는 문서를 고르면
           나오지 않는다. 고르지 않은 문서로는 참조도 따라가지 않는다. None이면 고르지 않은 것
    """
    if mode not in SEARCH_MODES:
        raise ValueError(f"검색 방식은 {', '.join(SEARCH_MODES)} 중 하나여야 합니다: {mode}")
    if rerank is None:
        rerank = reranking.enabled() and reranking.ready()
    settings = {"k": k, "mode": mode, "rerank": rerank, "follow_refs": follow_refs}
    if scope is not None:
        settings["scoped"] = True  # 누가 검색했는지는 남기지 않는다
    if files is not None:
        settings["files"] = len(files)
    with tracing.observe("search", as_type="retriever", input=query, metadata=settings) as obs:
        if scope is not None and scope.empty:
            obs.update(output=[])
            return []
        where = scope.where() if scope else None
        if files is not None:
            chosen = [
                _in_folder(str(m.get("folder") or ""), str(m["source"]))
                for m in _labelled(files)
            ]
            if not chosen:
                obs.update(output=[])
                return []
            only = {"$or": chosen} if len(chosen) > 1 else chosen[0]  # Chroma의 $or는 둘부터
            where = {"$and": [where, only]} if where else only
        hits = _search_or_rerank(query, k, mode, rerank, where)
        if follow_refs and hits:
            hits = _follow_references(collection(), query, hits, k, scope, files)
        obs.update(output=[_trace_view(h) for h in hits])
        return hits


FILES_PER_PAGE = 10
# 뒤쪽일수록 앞의 것을 모두 다시 줄 세워야 해서 끝까지 넘기게 하지 않는다. 낱말을 더 넣어 좁힌다
MAX_PAGES = 100


class NeedsOpenSearch(RuntimeError):
    """OpenSearch가 있어야 하는 기능인데 Chroma를 쓰고 있다"""


def find_files(
    query: str, type_: str | None = None, page: int = 1, scope: Scope | None = None
) -> dict:
    """본문이나 이름에 낱말이 있는 파일을 찾는다 (AI 없이, 드라이브의 검색창처럼).

    type_: 이 종류(pdf, hwp 등)만. 돌려주는 types의 개수는 고르지 않은 종류도 센다.
    total은 찾은 전부이고, limit보다 많으면 앞의 limit개까지만 넘겨 볼 수 있다
    """
    if not opensearch.url():
        raise NeedsOpenSearch("파일 찾기에는 OpenSearch가 필요합니다 (.env의 SEARCH_DB)")
    found, types = collection().search_files(
        query, scope.where() if scope else None, type_, (page - 1) * FILES_PER_PAGE, FILES_PER_PAGE
    )
    total = sum(types.values()) if type_ is None else types.get(type_, 0)
    return {
        "total": total,
        "types": types,
        "pages": min(-(-total // FILES_PER_PAGE), MAX_PAGES),
        "limit": FILES_PER_PAGE * MAX_PAGES,  # 넘겨 볼 수 있는 파일 수
        "files": [
            {
                "path": _display_path(f),
                "name": PurePosixPath(f["source"]).name,
                "page": f.get("page"),
                "last_page": f.get("last_page"),
                "snippets": f["snippets"],
            }
            for f in found
        ],
    }


def original(label: str, scope: Scope | None = None) -> Path | None:
    """출처(Hit.source)가 label인 문서의 원본 파일. 색인에 없거나, 볼 수 없거나, 지워졌으면 None"""
    for meta in _labelled([label], scope):
        path = Path(str(meta.get("folder") or ""), str(meta["source"]))
        if path.is_file():
            return path
    return None


def _labelled(labels: Sequence[str], scope: Scope | None = None) -> list[dict]:
    """출처(Hit.source)가 labels에 있는 문서들의 메타데이터. scope를 주면 볼 수 있는 것만"""
    if not labels or (scope is not None and scope.empty):
        return []
    # 어디까지가 색인 폴더인지 모르므로 뒤쪽 경로를 모두 후보로 찾고, 출처가 똑같은 것만 고른다
    ends = {label.split("/", i)[-1] for label in labels for i in range(label.count("/") + 1)}
    allowed = [scope.where()] if scope else []
    where = {"$and": [{"index": 0}, {"source": {"$in": sorted(ends)}}, *allowed]}
    found = collection().get(where=where, include=["metadatas"])["metadatas"] or []
    return [meta for meta in found if _display_path(meta) in labels]


def _search_or_rerank(
    query: str, k: int, mode: str, rerank: bool, where: dict | None = None
) -> list[Hit]:
    col = collection()
    count = col.count()
    if count == 0 or k <= 0:
        return []
    if not rerank:
        return _search(col, query, k, mode, count, where)
    candidates = _search(col, query, max(k, CANDIDATES), mode, count, where)
    with tracing.observe(
        "rerank",
        input={"candidates": len(candidates)},
        metadata={"model": reranking.model_name()},  # span에는 model 필드가 없다
    ) as obs:
        hits = reranking.rerank(query, candidates, k, texts=_excerpts(col, query, candidates))
        obs.update(output=[_trace_view(h) for h in hits])
        return hits


def _excerpts(col, query: str, hits: list[Hit]) -> list[str]:
    """리랭킹 모델에 읽힐 글: 문서 제목과, 청크에서 질문에 가까운 구절 RERANK_PASSAGES개(본문 순서).

    청크를 다 읽히면 몇 배 느린데 정확도는 그대로다. 제목은 문서 첫 청크에만 있어 어느 규정의
    구절인지 알려 준다. 구절이 없거나 색인과 맞지 않으면 청크를 그대로 읽힌다.
    """
    if not hits:
        return []
    parts = {h.id: passages(h.text) for h in hits}
    near: dict[str, list[int]] = defaultdict(list)  # 청크 ID → 가까운 순서의 구절 번호
    if count := sum(map(len, parts.values())):
        found = _passages().query(
            query_embeddings=_query_vector(query),
            n_results=count,
            where={"chunk": {"$in": [*parts]}},
            include=["metadatas"],
        )
        for id_, meta in zip(found["ids"][0], found["metadatas"][0], strict=True):
            near[str(meta["chunk"])].append(int(id_.rsplit("/", 1)[1]))
    first = {h.id: f"{h.id.rsplit('#', 1)[0]}#0" for h in hits}
    got = col.get(ids=sorted({*first.values()}), include=["documents"])
    titles = {i: references.doc_title(d) for i, d in zip(got["ids"], got["documents"], strict=True)}

    def excerpt(h: Hit) -> str:
        texts, order = parts[h.id], near[h.id]
        if texts and sorted(order) == list(range(len(texts))):
            body = " ".join(texts[n] for n in sorted(order[:RERANK_PASSAGES]))
        else:
            body = h.text
        title = titles.get(first[h.id])
        return f"{title}\n{body}" if title else body

    return [excerpt(h) for h in hits]


def _follow_references(
    col,
    query: str,
    hits: list[Hit],
    k: int,
    scope: Scope | None = None,
    files: Sequence[str] | None = None,
) -> list[Hit]:
    # 문서마다 첫 청크(index 0)의 제목으로 "제목 → 출처"를 만든다. 색인이 바뀌어도 맞게 매번 만든다.
    # 볼 수 없는 문서도 넣어 참조가 원래 가리키는 문서를 정한 뒤에 권한을 본다. 먼저 빼면 같은
    # 제목의 다른 폴더 문서로 대상이 바뀌어 엉뚱한 규정을 근거로 넣는다
    first = col.get(where={"index": 0}, include=["documents", "metadatas"])
    # 폴더가 다르면 제목이 같은 문서가 여럿일 수 있어 제목마다 목록으로 모은다.
    # 띄어쓰기만 다른 제목("출장 규정"과 PDF에서 뽑은 "출장규정")은 같은 제목이다
    places: dict[str, list[dict]] = defaultdict(list)
    for doc, meta in zip(first["documents"] or [], first["metadatas"] or [], strict=True):
        if scope and meta.get("owner") and not _allowed(scope, meta):
            continue  # 남이 올린 같은 제목의 파일 때문에 내 참조가 끊기지 않게 한다
        if title := references.title_key(references.doc_title(doc)):
            places[title].append(meta)
    by_path = {_display_path(m): m for metas in places.values() for m in metas}

    def locate(h: Hit, title: str) -> str | None:
        candidates = [(str(m.get("folder") or ""), _display_path(m)) for m in places[title]]
        target = references.pick_target(candidates, h.folder)
        if target is None or (scope and not _allowed(scope, by_path[target])):
            return None  # 가리킨 문서를 볼 수 없으면 따라가지 않는다
        if files is not None and target not in files:
            return None
        return target

    def find(path: str) -> Hit | None:
        meta = by_path[path]
        target = _in_folder(str(meta.get("folder") or ""), str(meta["source"]))
        return _closest(col, query, target)

    return references.follow(hits, k, list(places), locate, find)


def _allowed(scope: Scope, meta: dict) -> bool:
    return scope.allows(str(meta["source"]), meta.get("owner"))


def _closest(col, query: str, where: dict) -> Hit | None:
    """where 안에서 query와 가장 가까운 청크. 검색 방식(mode)과 상관없이 벡터·키워드 순위를 합친다.

    문서 하나에는 비슷한 주제의 청크가 모여 있어 벡터만으로는 자주 틀린다. 청크가 몇 개 안 돼
    두 순위가 갈리면 동점이 되기 쉬운데, 그때는 키워드를 따른다(rrf는 앞 목록이 먼저다).
    """
    vector = _vector_search(col, query, CANDIDATES, where)
    keyword = _keyword_search(col, query, CANDIDATES, where)
    by_id = {h.id: h for h in keyword} | {h.id: h for h in vector}
    fused = rrf([[h.id for h in keyword], [h.id for h in vector]])
    return by_id[fused[0][0]] if fused else None


def _trace_view(h: Hit) -> dict:
    """트레이스에 남길 검색 결과. 본문 전체 대신 출처와 점수, 앞부분만 (트레이스 크기를 줄인다)."""
    return {
        "source": h.source,
        "index": h.index,
        "distance": h.distance,
        "score": h.score,
        "text": h.text[:200],
    }


def _search(
    col, query: str, k: int, mode: str, count: int, where: dict | None = None
) -> list[Hit]:
    if mode == "vector":
        return _vector_search(col, query, min(k, count), where)
    if mode == "keyword":
        return _keyword_search(col, query, k, where)

    n = min(max(k, CANDIDATES), count)
    vector = _vector_search(col, query, n, where)
    keyword = _keyword_search(col, query, n, where)
    # 같은 청크면 벡터 쪽 Hit를 쓴다 (거리를 보여 줄 수 있게)
    by_id = {h.id: h for h in keyword} | {h.id: h for h in vector}
    fused = rrf([[h.id for h in vector], [h.id for h in keyword]])
    return [replace(by_id[i], score=score) for i, score in fused[:k]]


def _vector_search(col, query: str, n: int, where: dict | None = None) -> list[Hit]:
    """질문과 가까운 청크 n개. 거리는 청크 자신과 그 구절 가운데 가장 가까운 것.

    구절 없이 색인한 예전 청크도 자신의 벡터로 찾는다.
    """
    vector = _query_vector(query)
    whole = col.query(query_embeddings=vector, n_results=n, where=where, include=["distances"])
    parts = _passages().query(
        query_embeddings=vector,
        n_results=n * PASSAGES_PER_CHUNK,
        where=where,
        include=["distances", "metadatas"],
    )
    distances = dict(zip(whole["ids"][0], whole["distances"][0], strict=True))
    for meta, distance in zip(parts["metadatas"][0], parts["distances"][0], strict=True):
        id_ = str(meta["chunk"])
        distances[id_] = min(distance, distances.get(id_, distance))
    if not distances:
        return []
    # 구절을 쓰고 청크를 쓰기 전에 실패했으면 구절만 있을 수 있다. 본문이 있는 청크만 돌려준다
    found = col.get(ids=[*distances], include=["documents", "metadatas"])
    hits = [
        _hit(id_, doc, meta, distance=distances[id_])
        for id_, doc, meta in zip(
            found["ids"], found["documents"], found["metadatas"], strict=True
        )
    ]
    return sorted(hits, key=lambda h: h.distance)[:n]


def _keyword_search(col, query: str, n: int, where: dict | None = None) -> list[Hit]:
    if isinstance(col, opensearch.Collection):
        return [_hit(id_, doc, m, score=score) for id_, doc, m, score in col.match(query, n, where)]
    # 검색할 때마다 (볼 수 있는) 전체 청크로 BM25를 만든다. 연습용 문서 수에서는 충분히 빠르다.
    # 범위 안에서 만들어야 볼 수 없는 문서가 IDF 같은 통계로도 결과에 끼어들지 않는다
    data = col.get(where=where, include=["documents", "metadatas"])
    docs = data["documents"] or []
    bm25 = BM25(docs)
    return [
        _hit(data["ids"][i], docs[i], data["metadatas"][i], score=score)
        for i, score in bm25.top(query, n)
    ]


def _hit(
    id_: str, doc: str, meta: dict, distance: float | None = None, score: float | None = None
) -> Hit:
    return Hit(
        text=doc,
        source=_display_path(meta),
        distance=distance,
        index=int(meta.get("index", -1)),
        id=id_,
        score=score,
        folder=str(meta.get("folder") or ""),
        path=str(meta["source"]),
        page=int(meta["page"]) if "page" in meta else None,
        last_page=int(meta["last_page"]) if "last_page" in meta else None,
    )


def _display_path(meta: dict) -> str:
    return label(str(meta.get("folder") or ""), str(meta["source"]))


def label(folder: str, source: str) -> str:
    """색인 폴더까지 붙인 출처. 폴더가 달라도 같은 이름인 문서를 구별하게 한다.

    지금 폴더 아래면 상대 경로(data/docs/a.md). 밖이면 폴더 이름에 경로의 해시를 붙인다
    (규정~1f0c9a2b/a.md). 화면과 모델에 서버의 전체 경로를 알리지 않으면서 이름이 같은 폴더를
    구별한다
    """
    if not folder:
        return source
    path = PurePosixPath(folder) / source
    try:
        return path.relative_to(Path.cwd().resolve().as_posix()).as_posix()
    except ValueError:
        short = hashlib.sha256(folder.encode()).hexdigest()[:8]
        return f"{PurePosixPath(folder).name}~{short}/{source}"
