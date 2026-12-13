"""DLQ: 다시 하기, 독 메시지 옮기기, 작업 상태 정리, 다시 넣기 (가짜 Kafka, 네트워크 없음)."""

import argparse
import asyncio
import json
from contextlib import asynccontextmanager, closing

import aiokafka
import pytest

from playground.jobs import bus, dlq, store, worker


class Record:
    def __init__(self, topic, value, offset, key=b"job-1", headers=()):
        self.topic, self.value, self.offset, self.key = topic, value, offset, key
        self.partition, self.headers = 0, list(headers)


class Kafka:
    """consumer가 줄 메시지와, producer가 보낸 것(DLQ)을 모은다."""

    def __init__(self, values):
        self.values = values
        self.sent = []
        self.commits = 0
        self.topics = ()
        self.fail_send = False
        kafka = self

        class Producer:
            def __init__(self, **config):
                pass

            async def start(self):
                pass

            async def stop(self):
                pass

            async def send_and_wait(self, topic, value, key=None, headers=None):
                if kafka.fail_send:
                    raise ConnectionError("브로커에 연결할 수 없음")
                kafka.sent.append((topic, value, key, dict(headers or [])))

        class Consumer:
            def __init__(self, *topics, **config):
                kafka.topics = topics

            async def start(self):
                pass

            async def stop(self):
                pass

            async def commit(self):
                kafka.commits += 1

            async def __aiter__(self):
                for i, value in enumerate(kafka.values):
                    yield Record(kafka.topics[0], value, i, headers=[("traceparent", b"x")])

        self.Producer, self.Consumer = Producer, Consumer


@pytest.fixture
def kafka(monkeypatch):
    def make(values):
        k = Kafka(values)
        monkeypatch.setattr(aiokafka, "AIOKafkaProducer", k.Producer)
        monkeypatch.setattr(aiokafka, "AIOKafkaConsumer", k.Consumer)
        return k

    return make


def consume(handle, **kwargs):
    asyncio.run(bus.consume(handle, backoff=0, **kwargs))


def test_객체가_아닌_메시지는_DLQ로_옮기고_커밋한다(kafka, monkeypatch):
    monkeypatch.setenv("AGENT_JOBS_TOPIC", "from-env")  # 가져온 뒤에 바꾼 값도 쓴다
    k = kafka([b"[]", b"null", b'"x"', b"not json", b'{"job_id": "a"}'])
    handled = []

    async def handle(message):
        handled.append(message)

    consume(handle)
    assert handled == [{"job_id": "a"}]
    assert k.commits == 5
    assert k.topics == ("from-env",)
    assert [s[0] for s in k.sent] == ["from-env.dlq"] * 4
    topic, value, key, headers = k.sent[3]
    assert value == b"not json" and key == b"job-1"  # 원래 메시지 그대로
    assert headers["dlq.reason"] == b"invalid_message"
    assert headers["dlq.offset"] == b"3"
    assert headers["traceparent"] == b"x"  # 원래 헤더도 남긴다


def test_실패하면_다시_하고_그래도_안_되면_DLQ로_옮긴다(kafka, caplog):
    k = kafka([b'{"job_id": "flaky"}', b'{"job_id": "poison"}', b'{"job_id": "after"}'])
    calls = []
    dead = []

    async def handle(message):
        calls.append(message["job_id"])
        if message["job_id"] == "poison" or calls.count("flaky") == 1:
            raise RuntimeError("Authorization: Bearer sk-ant-secret")

    async def on_dead(message, error_type):
        dead.append((message, error_type))

    consume(handle, on_dead=on_dead, attempts=3)
    # flaky는 두 번째에 성공, poison은 3번 하고 DLQ, 뒤의 메시지는 막히지 않는다
    assert calls == ["flaky", "flaky", "poison", "poison", "poison", "after"]
    assert k.commits == 3
    assert len(k.sent) == 1
    headers = k.sent[0][3]
    assert headers["dlq.reason"] == b"handler_error"
    assert headers["dlq.error_type"] == b"RuntimeError"
    assert headers["dlq.attempts"] == b"3"
    assert dead == [({"job_id": "poison"}, "RuntimeError")]
    assert "sk-ant-secret" not in caplog.text  # 로그는 비밀값을 가린다


def test_DLQ로_옮기지_못하면_커밋하지_않고_멈춘다(kafka):
    k = kafka([b'{"job_id": "poison"}'])
    k.fail_send = True

    async def handle(message):
        raise RuntimeError("늘 실패")

    with pytest.raises(ConnectionError):
        consume(handle, attempts=2)
    assert k.commits == 0  # 재시작하면 같은 메시지부터 다시 한다


def test_정리에_실패해도_DLQ로_옮긴_메시지는_커밋한다(kafka):
    k = kafka([b'{"job_id": "poison"}'])

    async def handle(message):
        raise RuntimeError("늘 실패")

    async def on_dead(message, error_type):
        raise OSError("DB를 열 수 없음")

    consume(handle, on_dead=on_dead, attempts=1)
    assert (len(k.sent), k.commits) == (1, 1)


def new_job(db_path, status, approval=None, error=None) -> str:
    with closing(store.connect(db_path)) as conn:
        job_id = store.create(conn, "?")["id"]
        path = {
            "queued": [],
            "running": ["running"],
            "resuming": ["running", "waiting_approval", "resuming"],
            "done": ["running", "done"],
        }[status]
        current = "queued"
        for to in path:
            fields = {"approval": approval} if to == "waiting_approval" else {}
            assert store.transition(conn, job_id, expect=current, to=to, **fields)
            current = to
    return job_id


def get(db_path, job_id):
    with closing(store.connect(db_path)) as conn:
        return store.get(conn, job_id)


def test_DLQ로_옮긴_작업은_failed로_둔다(tmp_path):
    db_path = str(tmp_path / "j.db")
    running, done = new_job(db_path, "running"), new_job(db_path, "done")
    for job_id in (running, done, "없는-작업"):
        asyncio.run(worker.dead_lettered({"job_id": job_id}, "OSError", db_path))
    assert get(db_path, running)["status"] == "failed"
    assert get(db_path, running)["error"].startswith(worker.DEAD_LETTERED)
    assert get(db_path, done)["status"] == "done"  # 끝난 작업은 건드리지 않는다


def test_다시_넣으면_상태를_되돌리고_원래_토픽에_넣는다(tmp_path, monkeypatch):
    db_path = str(tmp_path / "j.db")
    started = new_job(db_path, "running")
    approval = {"id": "a1", "calls": []}
    resumed = new_job(db_path, "resuming", approval=approval)
    model_failed = new_job(db_path, "running")
    other = new_job(db_path, "running")  # 다른 파티션의 같은 offset 0
    for job_id in (started, resumed, other):
        asyncio.run(worker.dead_lettered({"job_id": job_id}, "OSError", db_path))
    with closing(store.connect(db_path)) as conn:  # 모델 오류로 정상적으로 실패한 작업
        store.transition(conn, model_failed, expect="running", to="failed", error="반복 상한")

    messages = {
        0: {"type": "start", "job_id": started},
        1: {"type": "resume", "job_id": resumed, "approval_id": "a1", "decisions": [True]},
        2: {"type": "start", "job_id": model_failed},
        3: "not json",
    }

    async def read_all():
        return [
            dlq.Dead(0, o, None, json.dumps(m).encode() if isinstance(m, dict) else m.encode(), {})
            for o, m in messages.items()
        ] + [dlq.Dead(1, 0, None, json.dumps({"type": "start", "job_id": other}).encode(), {})]

    published = []

    @asynccontextmanager
    async def producer():
        async def publish(message):
            published.append(message)

        yield publish

    monkeypatch.setattr(dlq, "read_all", read_all)
    monkeypatch.setattr(bus, "producer", producer)
    lines = asyncio.run(dlq.replay({(0, 0), (0, 1), (0, 2), (0, 3), (0, 9)}, db_path))

    assert published == [messages[0], messages[1]]
    assert get(db_path, started)["status"] == "queued"
    assert get(db_path, started)["error"] is None
    assert get(db_path, resumed)["status"] == "resuming"
    assert get(db_path, model_failed)["status"] == "failed"  # 다시 돌리지 않는다
    assert get(db_path, other)["status"] == "failed"  # 고르지 않은 파티션은 건드리지 않는다
    assert lines[0] == "0:9: DLQ에 없음"
    assert "되돌릴 수 없어" in lines[3] and "읽을 수 없는" in lines[4]

    # 한 번 더 넣어도 이미 되돌렸으므로 다시 넣지 않는다
    published.clear()
    asyncio.run(dlq.replay({(0, 0)}, db_path))
    assert published == []


def test_목록은_null_메시지도_보이고_위치는_파티션과_offset이다():
    headers = {
        "dlq.reason": "invalid_message",
        "dlq.topic": "t",
        "dlq.partition": "2",
        "dlq.offset": "7",
    }
    assert (
        dlq.describe(dlq.Dead(1, 4, None, None, headers)) == "1:4: invalid_message  t[2]@7  (null)"
    )
    assert dlq.parse_position("1:4") == (1, 4)
    with pytest.raises(argparse.ArgumentTypeError):
        dlq.parse_position("4")


def test_값이_null인_헤더도_읽는다():
    assert dlq._headers([("a", None), ("b", b"x")]) == {"a": "", "b": "x"}
    assert dlq._headers(None) == {}


def test_정리에_실패해_남은_작업은_force로만_되돌리고_잘못된_type은_건너뛴다(tmp_path, monkeypatch):
    db_path = str(tmp_path / "j.db")
    stuck = new_job(db_path, "running")  # dead_lettered까지 실패해 running에 남음
    messages = [
        {"type": "start", "job_id": stuck},
        {"type": [], "job_id": stuck},
        {"type": {}, "job_id": stuck},
    ]

    async def read_all():
        return [dlq.Dead(0, o, None, json.dumps(m).encode(), {}) for o, m in enumerate(messages)]

    published = []

    @asynccontextmanager
    async def producer():
        async def publish(message):
            published.append(message)

        yield publish

    monkeypatch.setattr(dlq, "read_all", read_all)
    monkeypatch.setattr(bus, "producer", producer)

    lines = asyncio.run(dlq.replay({(0, 0), (0, 1), (0, 2)}, db_path))
    assert published == []
    assert "--force" in lines[0] and "읽을 수 없는" in lines[1] and "읽을 수 없는" in lines[2]
    assert get(db_path, stuck)["status"] == "running"

    lines = asyncio.run(dlq.replay({(0, 0)}, db_path, force=True))
    assert published == [messages[0]]
    assert get(db_path, stuck)["status"] == "queued"
    with closing(store.connect(db_path)) as conn:
        assert dlq.reset_job(conn, {"type": [], "job_id": stuck}) is None


def test_다른_토픽과_그룹을_읽고_DLQ도_그_토픽을_따른다(kafka, monkeypatch):
    groups = []
    k = kafka([b"not json"])
    consumer = k.Consumer

    def make(*topics, **config):
        groups.append(config["group_id"])
        return consumer(*topics, **config)

    monkeypatch.setattr(aiokafka, "AIOKafkaConsumer", make)

    async def handle(message):
        pass

    consume(handle, name="file-events", group="indexers")
    assert k.topics == ("file-events",) and groups == ["indexers"]
    assert [s[0] for s in k.sent] == ["file-events.dlq"]


def test_producer는_고른_필드를_key로_보낸다(kafka):
    k = kafka([])

    async def send():
        async with bus.producer("file-events", key="source") as publish:
            await publish({"type": "upsert", "source": "a.md", "version": 1})

    asyncio.run(send())
    assert [(s[0], s[2]) for s in k.sent] == [("file-events", b"a.md")]
