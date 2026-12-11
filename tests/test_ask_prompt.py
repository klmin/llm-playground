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


def test_색인이_있는데_검색_결과가_없으면_못_찾았다고_답한다(monkeypatch):
    from playground.rag import ask as ask_mod

    monkeypatch.setattr(ask_mod, "search", lambda q, k, mode, rerank=False, follow_refs=False: [])
    monkeypatch.setattr(ask_mod, "indexed_count", lambda: 3)
    text, hits = ask_mod.answer("보안 교육", mode="keyword")
    assert text == ask_mod.NOT_FOUND and hits == []

    monkeypatch.setattr(ask_mod, "indexed_count", lambda: 0)
    text, _ = ask_mod.answer("보안 교육", mode="keyword")
    assert "rag-ingest" in text
