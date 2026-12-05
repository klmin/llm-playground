import pytest

from playground.rag.chunking import chunk_document, split_text


def test_빈_문서는_청크가_없다():
    assert split_text("") == []
    assert split_text("   \n\n  ") == []


def test_짧은_문서는_한_청크():
    text = "안녕하세요. 짧은 문서입니다."
    assert split_text(text, size=100, overlap=10) == [text]


def test_모든_청크는_size_이하():
    text = " ".join(f"문장{i}입니다." for i in range(500))
    chunks = split_text(text, size=120, overlap=20)
    assert len(chunks) > 1
    assert all(len(c) <= 120 for c in chunks)


def test_원문의_모든_단어가_어느_청크엔가_들어간다():
    words = [f"단어{i}" for i in range(300)]
    chunks = split_text(" ".join(words), size=100, overlap=30)
    joined = "\n".join(chunks)
    assert all(w in joined for w in words)


def test_이웃한_청크는_겹친다():
    text = " ".join(f"w{i}" for i in range(200))
    chunks = split_text(text, size=80, overlap=30)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert set(prev.split()) & set(nxt.split())


def test_문단_경계에서_자른다():
    # 끝부분(마지막 20%) 안에 문단 경계가 있으면 거기서 자른다
    text = "가" * 85 + "\n\n" + "나" * 70
    assert split_text(text, size=100, overlap=10)[0] == "가" * 85


def test_공백이_없어도_끝난다():
    chunks = split_text("가" * 1000, size=100, overlap=99)
    assert all(len(c) <= 100 for c in chunks)
    assert chunks[-1].endswith("가")


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_잘못된_인자(size, overlap):
    with pytest.raises(ValueError):
        split_text("abc", size=size, overlap=overlap)


def test_chunk_document는_출처와_번호를_붙인다():
    chunks = chunk_document("a " * 200, "notes/a.md", size=50, overlap=10)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert {c.source for c in chunks} == {"notes/a.md"}
    assert chunks[0].id == "notes/a.md#0"
