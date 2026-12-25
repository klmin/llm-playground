import pytest

from playground.rag.ask import build_prompt
from playground.rag.store import Hit


def test_발췌에_번호와_출처를_붙이고_질문은_맨_뒤에_둔다():
    hits = [Hit("연차는 15일", "policy.md", 0.1), Hit("병가는 10일", "policy.md", 0.2)]
    prompt = build_prompt("연차 며칠?", hits)

    assert '<document index="1" source="policy.md">\n연차는 15일\n</document>' in prompt
    assert '<document index="2" source="policy.md">' in prompt
    assert prompt.endswith("질문: 연차 며칠?")


def test_출처의_따옴표는_이스케이프한다():
    prompt = build_prompt("q", [Hit("t", 'a"b.md', 0.0)])
    assert 'source="a&quot;b.md"' in prompt


def test_PDF_발췌는_쪽까지_출처로_보여_준다():
    from playground.rag.ask import format_sources

    hit = Hit("숙박비 200달러", "docs/travel.pdf", 0.1, page=2)
    assert 'source="docs/travel.pdf p.2"' in build_prompt("q", [hit])
    assert "[1] docs/travel.pdf p.2 (" in format_sources([hit])


def test_색인이_있는데_검색_결과가_없으면_못_찾았다고_답한다(monkeypatch):
    from playground.rag import ask as ask_mod

    monkeypatch.setattr(ask_mod, "search", lambda q, k, mode, **options: [])
    monkeypatch.setattr(ask_mod, "indexed_count", lambda: 3)
    text, hits = ask_mod.answer("보안 교육", mode="keyword")
    assert text == ask_mod.NOT_FOUND and hits == []

    monkeypatch.setattr(ask_mod, "indexed_count", lambda: 0)
    text, _ = ask_mod.answer("보안 교육", mode="keyword")
    assert "rag-ingest" in text


@pytest.mark.parametrize(
    ("flags", "expected"), [([], None), (["--rerank"], True), (["--no-rerank"], False)]
)
def test_리랭킹_플래그를_주지_않으면_환경_변수에_맡긴다(monkeypatch, flags, expected):
    from playground.rag import ask as ask_mod

    seen = []
    monkeypatch.setattr(ask_mod, "search", lambda *a, rerank, **_: seen.append(rerank) or [])
    monkeypatch.setattr(ask_mod, "indexed_count", lambda: 3)
    monkeypatch.setattr("sys.argv", ["rag-ask", "연차?", "--no-cache", *flags])
    ask_mod.main()
    assert seen == [expected]
