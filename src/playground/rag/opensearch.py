"""OpenSearch 저장소. OPENSEARCH_URL이 있으면 store가 Chroma 대신 쓴다.

    docker compose up -d --wait opensearch
    OPENSEARCH_URL=http://localhost:9200 uv run rag-ingest

store가 쓰는 Chroma의 동작(get·query·upsert·delete·count)만 같은 모양으로 옮긴 어댑터다. 그래서
권한·리랭킹·참조 따라가기는 저장소가 무엇이든 같은 코드로 돈다. 다른 점은 둘이다.

- 본문을 nori(한국어 형태소 분석)로 잘라 역색인을 만들고 BM25로 찾는다(match). Chroma는 검색할
  때마다 모든 청크를 읽어 직접 계산한다
- 인덱스 이름에 임베딩 모델이 들어간다. 모델마다 벡터의 뜻과 차원이 달라 섞을 수 없으므로,
  모델을 바꾸면 새 인덱스에서 시작한다(다시 rag-ingest). 예전 인덱스는 지우지 않는다
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Iterable, Iterator
from typing import Any

from opensearchpy import OpenSearch, exceptions, helpers

# 매핑(MAPPINGS, 분석기)을 바꾸면 올린다. 이미 만든 필드는 바꿀 수 없어 새 인덱스가 필요하다
VERSION = 1
# 한 요청에 쓰고 읽는 문서 수. 본문까지 읽으므로 상한(10,000)보다 작게 잡는다
PAGE = 1000
MAX_RESULTS = 10_000  # index.max_result_window의 기본값

# Chroma의 거리 함수 → OpenSearch의 space_type, 그 점수를 다시 거리로 바꾸는 식
SPACES = {
    "cosine": ("cosinesimil", lambda score: 2 - 2 * score),
    "l2": ("l2", lambda score: 1 / score - 1),
}

# 저장할 때는 합친 말을 나눠서도 넣고("출장비" → 출장비, 출장, 비), 검색어는 나누지 않는다.
# "출장"으로 "출장비"를 찾으면서, "출장비"가 "출장"만 있는 글까지 끌고 오지 않는다
_FILTERS = ["nori_part_of_speech", "nori_readingform", "lowercase"]  # 조사·어미를 뺀다
ANALYSIS = {
    "tokenizer": {
        "ko_index": {"type": "nori_tokenizer", "decompound_mode": "mixed"},
        "ko_search": {"type": "nori_tokenizer", "decompound_mode": "none"},
    },
    "analyzer": {
        name: {"type": "custom", "tokenizer": name, "filter": _FILTERS}
        for name in ("ko_index", "ko_search")
    },
}
KEYWORD = {"type": "keyword"}
MAPPINGS = {
    "dynamic": False,  # 적지 않은 값(size, fingerprint 등)은 남기기만 하고 색인하지 않는다
    "properties": {
        "id": KEYWORD,
        "folder": KEYWORD,
        "source": KEYWORD,
        "chunk": KEYWORD,
        "index": {"type": "integer"},
        "content": {"type": "text", "analyzer": "ko_index", "search_analyzer": "ko_search"},
    },
}
_NOT_METADATA = {"id", "content", "embedding"}


def url() -> str | None:
    return os.getenv("OPENSEARCH_URL") or None


class Client:
    """chromadb.PersistentClient 자리에 들어간다"""

    def __init__(self, url: str, model: str) -> None:
        self._os = OpenSearch(url, timeout=30, max_retries=2, retry_on_timeout=True)
        self._prefix = os.getenv("OPENSEARCH_INDEX_PREFIX") or "playground"
        # 읽을 수 있는 이름에 원래 이름의 해시를 붙인다. embed_v1과 embed-v1이 같아지지 않게
        name = re.sub(r"[^a-z0-9]+", "-", model.lower()).strip("-")[-60:]
        self._model = f"{name}-{_key(model)[:8]}"
        try:
            self._os.info()
        except exceptions.ConnectionError as e:
            # 원래 오류는 주소(비밀번호가 있을 수 있다)를 담고 있어 잇지 않는다
            raise ConnectionError(
                f"OpenSearch에 연결하지 못했습니다({type(e).__name__}). OPENSEARCH_URL을 확인하거나"
                " docker compose up -d --wait opensearch 로 켜세요"
            ) from None

    def get_or_create_collection(
        self, name: str, embedding_function: Any, configuration: dict | None = None
    ) -> Collection:
        space = (configuration or {}).get("hnsw", {}).get("space")
        return Collection(
            self._os,
            f"{self._prefix}-{name}-{self._model}-v{VERSION}",
            space or embedding_function.default_space(),
        )

    def get_max_batch_size(self) -> int:
        return PAGE


class Collection:
    """chromadb.Collection 자리에 들어간다. 인덱스는 벡터 차원을 아는 첫 저장 때 만든다"""

    def __init__(self, client: OpenSearch, index: str, space: str) -> None:
        self._os = client
        self.index = index
        self.configuration = {"hnsw": {"space": space}}
        self._space, self._distance = SPACES[space]

    def count(self) -> int:
        return self._os.count(index=self.index, params={"ignore_unavailable": "true"})["count"]

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
        documents: list[str] | None = None,
    ) -> None:
        self._create(len(embeddings[0]))
        rows = zip(ids, embeddings, metadatas, documents or [None] * len(ids), strict=True)
        self._bulk(
            {
                "_op_type": "index",
                "_id": _key(id_),
                "_source": {**meta, "id": id_, "embedding": vector}
                | ({} if text is None else {"content": text}),
            }
            for id_, vector, meta, text in rows
        )

    def get(
        self,
        ids: list[str] | None = None,
        where: dict | None = None,
        include: Iterable[str] = ("documents", "metadatas"),
    ) -> dict[str, Any]:
        filters = _filters(where) + ([] if ids is None else [{"terms": {"id": ids}}])
        found = list(self._scan({"bool": {"filter": filters}}, _source(include)))
        return {
            "ids": [row["id"] for row in found],
            "documents": [row.get("content") for row in found],
            "metadatas": [_metadata(row) for row in found],
        }

    def delete(self, ids: list[str] | None = None, where: dict | None = None) -> None:
        if ids is not None:
            self._bulk({"_op_type": "delete", "_id": _key(id_)} for id_ in ids)
            return
        self._os.delete_by_query(
            index=self.index,
            body={"query": {"bool": {"filter": _filters(where)}}},
            params={"refresh": "true", "ignore_unavailable": "true"},
        )

    def query(
        self,
        query_embeddings: list,
        n_results: int,
        where: dict | None = None,
        include: Iterable[str] = ("metadatas", "distances"),
    ) -> dict[str, Any]:
        """벡터가 가까운 순서 (HNSW). 질문은 늘 하나지만 Chroma처럼 한 겹 더 감싸 돌려준다"""
        n = min(n_results, MAX_RESULTS)
        knn: dict[str, Any] = {"vector": [float(x) for x in query_embeddings[0]], "k": n}
        if filters := _filters(where):
            # 찾으면서 거른다. 찾은 뒤에 거르면 볼 수 없는 문서가 자리를 차지해 결과가 모자란다
            knn["filter"] = {"bool": {"filter": filters}}
        rows = self._search({"knn": {"embedding": knn}}, n, _source(include))
        return {
            "ids": [[row["_source"]["id"] for row in rows]],
            "metadatas": [[_metadata(row["_source"]) for row in rows]],
            "distances": [[self._distance(row["_score"]) for row in rows]],
        }

    def match(self, query: str, n: int, where: dict | None = None) -> list[tuple]:
        """본문에 질문의 낱말이 있는 청크를 BM25 점수순으로: (id, 본문, 메타데이터, 점수)"""
        body = {"bool": {"must": {"match": {"content": query}}, "filter": _filters(where)}}
        rows = self._search(body, min(n, MAX_RESULTS), _source(("documents", "metadatas")))
        return [
            (row["_source"]["id"], row["_source"]["content"], _metadata(row["_source"]), score)
            for row in rows
            if (score := row["_score"]) > 0
        ]

    def _create(self, dimension: int) -> None:
        # 저장할 때마다 본다. 인덱스가 없는데 쓰면 OpenSearch가 매핑을 짐작해 만들어 버린다
        if self._os.indices.exists(index=self.index):
            return
        vector = {
            "type": "knn_vector",
            "dimension": dimension,
            "method": {"name": "hnsw", "engine": "lucene", "space_type": self._space},
        }
        body = {
            # 복제본은 노드가 둘 이상일 때만 만든다. 하나뿐이면 둘 곳이 없어 늘 경고(yellow)가 된다
            "settings": {
                "index": {"knn": True, "number_of_shards": 1, "auto_expand_replicas": "0-1"},
                "analysis": ANALYSIS,
            },
            "mappings": MAPPINGS | {"properties": MAPPINGS["properties"] | {"embedding": vector}},
        }
        try:
            self._os.indices.create(index=self.index, body=body)
        except exceptions.RequestError as e:
            if e.error != "resource_already_exists_exception":
                raise

    def _bulk(self, actions: Iterable[dict]) -> None:
        # 끝나면 바로 검색되게 한다 (기본은 1초 안에). 문서 하나씩 바꾸는 색인이라 부담이 적다
        for ok, result in helpers.streaming_bulk(
            self._os,
            ({"_index": self.index, **action} for action in actions),
            raise_on_error=False,
            refresh="true",
        ):
            [(kind, detail)] = result.items()
            if not ok and not (kind == "delete" and detail["status"] == 404):
                # 라이브러리의 오류는 본문을 통째로 담으므로 이유만 남긴다
                reason = detail.get("error")
                reason = reason.get("type") if isinstance(reason, dict) else type(reason).__name__
                raise RuntimeError(f"OpenSearch에 저장하지 못했습니다: {reason}")

    def _search(self, query: dict, size: int, source: Any, **body: Any) -> list[dict]:
        return self._os.search(
            index=self.index,
            body={"query": query, "size": size, "_source": source, **body},
            params={"ignore_unavailable": "true"},
        )["hits"]["hits"]

    def _scan(self, query: dict, source: Any) -> Iterator[dict]:
        """맞는 문서를 모두. 마지막으로 읽은 id 다음부터 한 쪽씩 읽는다"""
        after: dict[str, Any] = {}
        while rows := self._search(query, PAGE, source, sort=["id"], **after):
            yield from (row["_source"] for row in rows)
            after = {"search_after": rows[-1]["sort"]}


def _key(id_: str) -> str:
    # 문서 _id는 512바이트까지라 한글로 된 깊은 경로가 넘칠 수 있다. 원래 ID는 id 필드에 둔다
    return hashlib.sha256(id_.encode()).hexdigest()


def _source(include: Iterable[str]) -> Any:
    include = set(include)
    if "metadatas" not in include:
        return ["id", "content"] if "documents" in include else ["id"]
    return {"excludes": ["embedding"] + ([] if "documents" in include else ["content"])}


def _metadata(row: dict) -> dict:
    return {k: v for k, v in row.items() if k not in _NOT_METADATA}


def _filters(where: dict | None) -> list[dict]:
    """Chroma의 where를 bool filter로. 모르는 조건은 버리지 않고 실패한다 (권한이 새지 않게)"""
    if not where:
        return []
    [(field, condition)] = where.items()
    if field == "$and":
        return [f for part in condition for f in _filters(part)]
    if not isinstance(condition, dict):
        return [{"term": {field: condition}}]
    [(operator, values)] = condition.items()
    if operator == "$in":
        return [{"terms": {field: values}}]
    if operator == "$nin":
        return [{"bool": {"must_not": {"terms": {field: values}}}}]
    raise ValueError(f"옮길 수 없는 조건입니다: {operator}")
