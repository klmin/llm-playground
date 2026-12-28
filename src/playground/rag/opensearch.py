"""OpenSearch 저장소. 기본 검색 DB다 (SEARCH_DB=chroma면 store가 Chroma를 쓴다).

    docker compose up -d --wait opensearch
    uv run rag-ingest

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
from pathlib import PurePosixPath
from typing import Any

from opensearchpy import OpenSearch, exceptions, helpers

# 매핑(MAPPINGS, 분석기)을 바꾸면 올린다. 이미 만든 필드는 바꿀 수 없어 새 인덱스가 필요하다
VERSION = 3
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
        "letters": {
            "type": "ngram",
            "min_gram": 2,
            "max_gram": 2,
            "token_chars": ["letter", "digit"],
        },
    },
    "analyzer": {
        "ko_index": {"type": "custom", "tokenizer": "ko_index", "filter": _FILTERS},
        "ko_search": {"type": "custom", "tokenizer": "ko_search", "filter": _FILTERS},
        # 두 글자씩. 이어진 채로(match_phrase) 찾으면 글자 그대로 들어 있는 곳이 나온다
        "letters": {"type": "custom", "tokenizer": "letters", "filter": ["lowercase"]},
    },
}
KEYWORD = {"type": "keyword"}
TEXT = {
    "type": "text",
    "analyzer": "ko_index",
    "search_analyzer": "ko_search",
    "fields": {"letters": {"type": "text", "analyzer": "letters"}},
}
MAPPINGS = {
    "dynamic": False,  # 적지 않은 값(size, fingerprint 등)은 남기기만 하고 색인하지 않는다
    "properties": {
        "id": KEYWORD,
        "folder": KEYWORD,
        "source": KEYWORD,
        "chunk": KEYWORD,
        "index": {"type": "integer"},
        "owner": KEYWORD,
        "private": {"type": "boolean"},
        # 파일 찾기(search_files)용. store는 모르고, 저장할 때 folder와 source로 만든다
        "file": KEYWORD,
        "type": KEYWORD,
        "name": TEXT,
        "content": TEXT,
    },
}
_NOT_METADATA = {"id", "content", "embedding", "file", "type", "name"}
# 강조할 낱말의 앞뒤에 넣는 표시. 문서에 나올 일이 없는 글자(사용자 영역)라 HTML과 섞이지 않는다
_MARK, _UNMARK = "\ue000", "\ue001"


def url() -> str | None:
    """OpenSearch 주소. Chroma를 쓰기로 했으면 None"""
    database = os.getenv("SEARCH_DB") or "opensearch"
    if database not in ("opensearch", "chroma"):
        raise ValueError(f"SEARCH_DB는 opensearch나 chroma여야 합니다: {database}")
    if database == "chroma":
        return None
    return os.getenv("OPENSEARCH_URL") or "http://localhost:9200"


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
                " docker compose up -d --wait opensearch 로 켜세요."
                " Docker 없이 쓰려면 .env에 SEARCH_DB=chroma를 넣습니다"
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
                | ({} if text is None else {"content": text, **_file(meta)}),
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

    def search_files(
        self, query: str, where: dict | None, type_: str | None, offset: int, size: int
    ) -> tuple[list[dict], dict[str, int]]:
        """본문이나 파일 이름에 낱말이 있는 파일들과, 종류마다 찾은 파일 수.

        파일마다 가장 잘 맞는 청크 하나만 남긴다(collapse). 종류를 골라도 개수는 모든 종류를
        세도록 종류는 세고 난 뒤에 거르고(post_filter), 권한(where)은 세기 전에 거른다
        """
        # 낱말이 이름과 본문에 나뉘어 있어도 된다. 두 개까지는 모두, 그보다 많으면 75%가 있어야 한다
        words = {"should": [_word(w) for w in query.split()], "minimum_should_match": "2<75%"}
        body: dict[str, Any] = {
            "query": {"bool": {**words, "filter": _filters(where)}},
            "collapse": {"field": "file"},
            # 이름으로 찾으면 그 파일의 모든 청크가 같은 점수라 첫 청크를 보여 준다
            "sort": [{"_score": "desc"}, {"index": "asc"}, {"id": "asc"}],
            "from": offset,
            "size": size,
            "_source": _source(("documents", "metadatas")),
            "highlight": {
                "pre_tags": [_MARK],
                "post_tags": [_UNMARK],
                "fragment_size": 120,
                "number_of_fragments": 2,
                "fields": {"content": {}, "content.letters": {}},
            },
            "aggs": {
                "types": {
                    "terms": {"field": "type", "size": 20},
                    "aggs": {
                        # 기본(3,000)을 넘으면 어림값이다. 셀 수 있는 가장 큰 값까지 올린다
                        "files": {"cardinality": {"field": "file", "precision_threshold": 40_000}}
                    },
                }
            },
        }
        if type_ is not None:
            body["post_filter"] = {"term": {"type": type_}}
        found = self._os.search(index=self.index, body=body, params={"ignore_unavailable": "true"})
        files = [
            {**_metadata(row["_source"]), "snippets": [_marked(t) for t in _snippets(row)]}
            for row in found["hits"]["hits"]
        ]
        types = found.get("aggregations", {}).get("types", {}).get("buckets", [])
        return files, {t["key"]: t["files"]["value"] for t in types}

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


def _file(meta: dict) -> dict:
    path = PurePosixPath(meta["source"])
    return {
        "file": f"{meta.get('folder', '')}/{path}",
        "name": path.name,
        "type": path.suffix.removeprefix(".").lower(),
    }


def _word(word: str) -> dict:
    """낱말 하나를 찾는 조건: nori로 자른 말이 모두 있거나, 글자 그대로 이어져 있거나.

    nori는 앞뒤 글에 따라 다르게 자르고 부사 같은 품사는 버려서, 문서에 그대로 있는 낱말도
    놓칠 수 있다. 검색창에서는 보이는 글자로 찾은 것이 나오지 않으면 안 된다
    """
    clauses = []
    for field, boost in (("name", 2), ("content", 1)):
        nori = {"query": word, "operator": "and", "boost": boost}
        clauses.append({"match": {field: nori}})
        clauses.append({"match_phrase": {f"{field}.letters": {"query": word, "boost": boost}}})
    return {"dis_max": {"queries": clauses}}


def _snippets(row: dict) -> list[str]:
    found = row.get("highlight", {})
    for field in ("content", "content.letters"):
        if field in found:
            return found[field]
    return [row["_source"]["content"][:120]]  # 이름으로만 찾았으면 앞부분


def _marked(text: str) -> list[dict]:
    """강조 표시를 [{"text", "hit"}]으로. 화면이 HTML을 만들지 않고 글자로만 그리게 한다"""
    parts = re.split(f"{_MARK}(.*?){_UNMARK}", text, flags=re.DOTALL)
    return [{"text": part, "hit": n % 2 == 1} for n, part in enumerate(parts) if part]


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
    if field == "$or":
        parts = [{"bool": {"filter": _filters(part)}} for part in condition]
        return [{"bool": {"should": parts, "minimum_should_match": 1}}]
    if not isinstance(condition, dict):
        return [{"term": {field: condition}}]
    [(operator, values)] = condition.items()
    if operator == "$in":
        return [{"terms": {field: values}}]
    if operator == "$ne":
        return [{"bool": {"must_not": {"term": {field: values}}}}]
    if operator == "$nin":
        return [{"bool": {"must_not": {"terms": {field: values}}}}]
    raise ValueError(f"옮길 수 없는 조건입니다: {operator}")
