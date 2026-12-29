import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from playground import llm, tracing

# 실제 Langfuse 클라이언트를 쓰되 보내기(exporter)를 메모리로 바꿔 네트워크 없이 확인한다.
# 같은 public_key의 클라이언트는 SDK 안에서 하나로 공유되므로 한 번만 만든다
EXPORTER = InMemorySpanExporter()
LANGFUSE = Langfuse(
    public_key="pk-lf-test",
    secret_key="sk-lf-test",
    base_url="http://127.0.0.1:9",
    span_exporter=EXPORTER,
)


@pytest.fixture(autouse=True)
def tracing_off():
    """.env에 Langfuse 키가 있어도 테스트가 트레이스를 보내지 않게 끈다."""
    tracing.use_client(None)
    yield
    tracing.use_client(None)


@pytest.fixture(autouse=True)
def no_local_fallback(monkeypatch):
    """.env에 FALLBACK_PROVIDER=local이 있어도 테스트가 로컬 서버로 넘기지 않게 끈다."""
    monkeypatch.setattr(llm, "FALLBACK_PROVIDER", "")


@pytest.fixture
def spans(monkeypatch):
    """트레이싱을 켜고, 끝난 단계들을 {이름: 속성}으로 돌려주는 함수를 준다.

    점수(create_score)는 보내지 않고 spans.scores에 모은다.
    """
    EXPORTER.clear()
    scores: list[dict] = []
    monkeypatch.setattr(LANGFUSE, "create_score", lambda **kw: scores.append(kw))
    tracing.use_client(LANGFUSE)

    def finished() -> dict[str, dict]:
        LANGFUSE.flush()
        return {s.name: dict(s.attributes) for s in EXPORTER.get_finished_spans()}

    finished.scores = scores
    return finished


@pytest.fixture(autouse=True)
def no_auth(monkeypatch):
    """.env에 AUTH_SECRET이 있어도 테스트는 인증 없이 시작한다 (필요한 테스트만 켠다)."""
    monkeypatch.delenv("AUTH_SECRET", raising=False)


@pytest.fixture(autouse=True)
def no_rerank(monkeypatch):
    """테스트가 리랭킹 모델(570MB)을 받지 않게 끈다."""
    monkeypatch.setenv("RERANK", "0")


@pytest.fixture(autouse=True)
def no_ocr(monkeypatch):
    """.env에서 OCR을 켰어도 테스트가 모델을 받지 않게 끈다."""
    monkeypatch.delenv("INGEST_MAX_OCR_PAGES", raising=False)


@pytest.fixture(autouse=True)
def no_opensearch(monkeypatch):
    """기본인 OpenSearch 대신 임시 폴더의 Chroma로 돌린다. 테스트가 실제 색인을 바꾸지 않게 한다."""
    monkeypatch.setenv("SEARCH_DB", "chroma")
    monkeypatch.delenv("OPENSEARCH_URL", raising=False)
    monkeypatch.delenv("UPLOAD_INDEXING", raising=False)


@pytest.fixture(autouse=True)
def no_acl(monkeypatch):
    """.env에 ACL_PATH가 있어도 테스트는 권한 검사 없이 시작한다 (필요한 테스트만 켠다)."""
    monkeypatch.delenv("ACL_PATH", raising=False)


@pytest.fixture(autouse=True)
def temp_chats(monkeypatch, tmp_path):
    """테스트가 실제 대화 목록에 쓰지 않게 한다."""
    monkeypatch.setenv("CHATS_DB", str(tmp_path / "chats.db"))
