"""리랭킹 순서 (가짜 점수 함수로, 모델·네트워크 없음)."""

import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import pytest

from playground.rag import rerank as rr
from playground.rag.store import Hit


def hits(*texts: str) -> list[Hit]:
    return [Hit(t, "a.md", distance=0.1 * n, index=n, id=f"a#{n}") for n, t in enumerate(texts)]


def by_length(query: str, texts: list[str]) -> list[float]:
    return [float(len(t)) for t in texts]


def test_점수_순으로_다시_정렬하고_k개만_돌려준다():
    got = rr.rerank("q", hits("짧", "아주 긴 청크", "중간 청크"), k=2, scorer=by_length)
    assert [h.text for h in got] == ["아주 긴 청크", "중간 청크"]
    assert [h.score for h in got] == [7.0, 5.0]
    # 리랭킹은 순서와 점수만 바꾸고 출처·위치는 그대로 둔다
    assert got[0].id == "a#1" and got[0].index == 1 and got[0].distance == pytest.approx(0.1)


def test_점수가_같으면_1차_검색_순서를_지킨다():
    got = rr.rerank("q", hits("가", "나", "다"), k=3, scorer=lambda q, ts: [1.0] * len(ts))
    assert [h.text for h in got] == ["가", "나", "다"]


def test_후보가_없거나_k가_0이면_점수_함수를_부르지_않는다():
    def boom(q, ts):
        raise AssertionError("불리면 안 된다")

    assert rr.rerank("q", [], k=4, scorer=boom) == []
    assert rr.rerank("q", hits("가"), k=0, scorer=boom) == []


def test_점수_개수가_후보_수와_다르면_막는다():
    with pytest.raises(ValueError, match="점수 개수"):
        rr.rerank("q", hits("가", "나"), k=2, scorer=lambda q, ts: [1.0])


def test_모델에_읽힐_글을_따로_주어도_청크를_돌려준다():
    got = rr.rerank("q", hits("가", "나"), k=1, scorer=by_length, texts=["짧", "제목과 구절"])
    assert [(h.text, h.score) for h in got] == [("나", 6.0)]


class FakeTokenizer:
    """글자마다 토큰 하나. 짝의 두 번째 글만 센다"""

    def enable_truncation(self, limit):
        self.limit = limit

    def enable_padding(self, pad_id, pad_token):
        self.pad_id = pad_id

    def token_to_id(self, token):
        return 1 if token == "<pad>" else None

    def encode_batch(self, pairs):
        longest = max(len(text) for _, text in pairs)
        return [
            SimpleNamespace(
                ids=[9] * len(text) + [self.pad_id] * (longest - len(text)),
                attention_mask=[1] * len(text) + [0] * (longest - len(text)),
            )
            for _, text in pairs
        ]


@pytest.fixture
def onnx(monkeypatch):
    """점수(로짓)가 글자 수 - 5인 ONNX 모델. 내려받은 파일과 묶음마다의 모양을 남긴다"""
    log = SimpleNamespace(files=[], shapes=[], tokenizer=FakeTokenizer())

    class Session:
        def __init__(self, path, providers):
            pass

        def run(self, outputs, feed):
            log.shapes.append(feed["input_ids"].shape)
            assert ((feed["input_ids"] == 1) == (feed["attention_mask"] == 0)).all()
            return [feed["attention_mask"].sum(axis=1, keepdims=True) - 5.0]

    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a: log.files.append(a) or "x")
    monkeypatch.setattr("tokenizers.Tokenizer", SimpleNamespace(from_file=lambda _: log.tokenizer))
    monkeypatch.setattr("onnxruntime.InferenceSession", Session)
    rr._scorer.cache_clear()
    yield log
    rr._scorer.cache_clear()


def test_ONNX_모델은_길이가_비슷한_것끼리_묶어_읽고_점수는_받은_순서로_준다(onnx, monkeypatch):
    monkeypatch.setenv("RERANK_MODEL", "me/model:onnx/int8.onnx")
    monkeypatch.setattr(rr, "BATCH_SIZE", 2)
    scores = rr.cross_encoder_scores("q", ["가" * 9, "가", "가" * 5, "가" * 2, "가" * 8])
    assert scores[2] == 0.5 and [scores.index(s) for s in sorted(scores)] == [1, 3, 2, 4, 0]
    assert all(0 < s < 1 for s in scores)
    assert onnx.shapes == [(2, 2), (2, 8), (1, 9)]
    assert onnx.files == [("me/model", "tokenizer.json"), ("me/model", "onnx/int8.onnx")]
    assert onnx.tokenizer.limit == rr.MAX_TOKENS
    rr.cross_encoder_scores("q", ["가"])
    assert len(onnx.files) == 2  # 모델은 한 번만 읽는다


def test_파일_이름이_없는_모델은_sentence_transformers로_읽는다(monkeypatch):
    class CrossEncoder:
        def __init__(self, name):
            self.name = name

        def predict(self, pairs):
            return [len(self.name) + len(text) for _, text in pairs]

    fake = SimpleNamespace(CrossEncoder=CrossEncoder)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake)
    monkeypatch.setenv("RERANK_MODEL", "me/m")
    rr._scorer.cache_clear()
    assert rr.cross_encoder_scores("q", ["가", "가나"]) == [5.0, 6.0]

    monkeypatch.setitem(sys.modules, "sentence_transformers", None)  # 설치되지 않음
    rr._scorer.cache_clear()
    with pytest.raises(RuntimeError, match="me/m.*local-embed"):
        rr.cross_encoder_scores("q", ["가"])


def test_동시에_불러도_모델은_한_번만_읽는다(onnx, monkeypatch):
    real = rr._onnx_scorer

    def slow(*args):
        time.sleep(0.05)
        return real(*args)

    monkeypatch.setattr(rr, "_onnx_scorer", slow)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda _: rr.cross_encoder_scores("q", ["가"]), range(4)))
    assert len(onnx.files) == 2  # 토크나이저와 모델


@pytest.fixture
def unloaded(monkeypatch):
    monkeypatch.setattr(rr, "_failed", {})
    monkeypatch.setattr(rr, "_loaded", set())
    monkeypatch.setenv("RERANK_MODEL", "m")


def test_모델을_읽지_못하면_한동안_다시_해_보지_않는다(unloaded, monkeypatch, caplog):
    tried, now, errors = [], [1000.0], [OSError("https://비밀@주소"), None]

    def load(name):
        tried.append(name)
        if error := errors.pop(0):
            raise error

    monkeypatch.setattr(rr, "_scorer", load)
    monkeypatch.setattr(rr.time, "monotonic", lambda: now[0])
    assert not rr.ready() and not rr.ready() and tried == ["m"]
    assert "RERANK=0" in caplog.text and "비밀" not in caplog.text
    now[0] += rr.RETRY_SECONDS
    assert rr.ready() and rr.ready() and tried == ["m", "m"]


def test_다른_스레드가_읽는_동안에는_기다리지_않는다(unloaded, monkeypatch):
    started, finish = Event(), Event()

    def load(name):
        started.set()
        assert finish.wait(5)

    monkeypatch.setattr(rr, "_scorer", load)
    monkeypatch.setenv("RERANK", "1")
    rr.warm_up()
    assert started.wait(5)
    assert not rr.ready()
    finish.set()
    for thread in threading.enumerate():
        if thread.name == "rerank-warm-up":
            thread.join(5)
    assert rr.ready()


def test_껐으면_미리_읽지_않는다(unloaded, monkeypatch):
    monkeypatch.setattr(rr, "ready", lambda: pytest.fail("읽으면 안 된다"))
    rr.warm_up()
    assert not [t for t in threading.enumerate() if t.name == "rerank-warm-up"]
