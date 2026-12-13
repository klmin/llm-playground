"""Kafka에서 작업을 받아 에이전트(wf-graph 그래프)를 돌리는 작업자.

    docker compose up -d kafka
    uv run jobs-worker            # 작업자
    uv run jobs-api               # 작업을 넣고 상태를 보는 API (jobs/api.py)

쓰기 도구 승인이 필요하면 작업을 waiting_approval로 두고 그 메시지는 끝낸다. 사람이 API로
답하면 resume 메시지가 오고, 체크포인터(SQLite)에 남은 상태에서 이어 간다. 그래서 작업자가
그사이 다시 떠도 승인을 기다리던 작업이 사라지지 않는다.

그래프 스레드는 작업의 thread_id다. 이어 묻는 작업(같은 thread_id의 새 작업)은 앞 작업이 끝낸
체크포인트에 질문을 덧붙인다. 체크포인트 메타데이터에 그 체크포인트를 쓴 작업 id를 남겨,
다시 온 start 메시지가 "이 작업이 이미 시작한 체크포인트"(이어 감)인지 "앞 작업이 끝낸
체크포인트"(질문을 덧붙임)인지 가린다.
"""

from __future__ import annotations

import asyncio
import logging
import os
import traceback
from contextlib import AsyncExitStack, closing
from typing import Any

from langgraph.types import Command
from opentelemetry import trace

from playground import guardrails, llm, telemetry, tracing
from playground.jobs import bus, store
from playground.workflows import graph_agent

log = logging.getLogger(__name__)


def jobs_db() -> str:
    return os.getenv("JOBS_DB", ".jobs.db")


def checkpoint_db() -> str:
    return os.getenv("CHECKPOINT_DB", ".checkpoints.db")


async def handle(message: dict[str, Any], *, graph: Any, db_path: str) -> None:
    """메시지 하나를 처리한다. 같은 메시지가 다시 와도 한 번만 실행되게 상태로 거른다."""
    job_id = message.get("job_id") if isinstance(message, dict) else None
    if not isinstance(job_id, str):
        log.warning("job_id 없는 메시지를 건너뜀")
        return
    # Kafka 처리 스팬(bus.consume) 안이면 거기에 작업 id를 붙여 작업으로 트레이스를 찾게 한다
    current = trace.get_current_span()
    current.set_attribute("job.id", job_id)
    with closing(store.connect(db_path)) as conn:
        inputs = _inputs(conn, job_id, message)
        if inputs is _SKIP:
            return
        job = store.get(conn, job_id)
        assert job is not None
        config = _config(job)
        if inputs is _CONTINUE:
            inputs = await _continue(job, graph, config)
        elif isinstance(inputs, Command) and not await _awaits(graph, config, message):
            # 체크포인트가 이미 이 승인을 지나 다른 승인을 기다리는 경우(예: 다음 승인을 저장하기
            # 전에 실패해 DLQ에서 다시 넣은 resume). 이 결정을 다른 쓰기 도구에 쓰면 안 된다
            log.warning("작업 %s: 기다리는 승인이 아니라 결정을 쓰지 않고 이어 감", job_id)
            inputs = await _continue(job, graph, config)
        # 승인으로 나뉜 실행과 이어 물은 작업들을 Langfuse에서 한 세션(대화)으로 묶는다
        with tracing.trace("jobs-worker", session_id=job["thread_id"]):
            await _run(conn, job_id, graph, inputs, config)
        job = store.get(conn, job_id)
        current.set_attribute("job.status", job["status"] if job else "missing")
        if job and job["status"] == "failed":
            telemetry.fail(current, "job_failed")


_SKIP = object()
_CONTINUE = object()  # 다시 온 메시지: 체크포인트가 있으면 이어 가고, 없으면 처음부터


def _inputs(conn: Any, job_id: str, message: dict[str, Any]) -> Any:
    """메시지와 지금 상태로 그래프에 넣을 값을 정한다. 처리하지 않을 메시지면 _SKIP."""
    job = store.get(conn, job_id)
    if job is None:
        log.warning("없는 작업 %s", job_id)
        return _SKIP
    kind = message.get("type")
    if kind == "start":
        if store.transition(conn, job_id, expect="queued", to="running"):
            # 보통은 체크포인트가 없어 질문으로 시작한다. DLQ에서 다시 넣은 start라면 그래프가
            # 이미 진행했을 수 있으니(예: 승인에서 멈춤) 질문을 덧붙이지 않고 거기서 이어 간다
            return _CONTINUE
    elif kind == "resume":
        approval_id = message.get("approval_id")
        decisions = message.get("decisions")
        if not isinstance(decisions, list):
            log.warning("작업 %s: decisions가 없는 resume을 건너뜀", job_id)
            return _SKIP
        if store.transition(conn, job_id, expect="resuming", to="running", approval_id=approval_id):
            # 그래프의 approve 노드도 정확히 True만 승인으로 본다
            return Command(resume=decisions)
        if (job["approval"] or {}).get("id") != approval_id:
            log.info("작업 %s: 지금 승인이 아닌 resume을 건너뜀", job_id)
            return _SKIP
    else:
        log.warning("작업 %s: 모르는 메시지 %r", job_id, kind)
        return _SKIP
    if job["status"] == "running":
        # 처리 도중 작업자가 죽어 같은 메시지가 다시 온 경우. 체크포인트에서 이어 간다.
        # 승인 노드에서 멈춰 있었다면 승인을 다시 묻고, 도구 노드 도중이었다면 그 도구가 다시 돈다
        log.info("작업 %s: 다시 온 메시지, 이어 감", job_id)
        return _CONTINUE
    log.info("작업 %s: 이미 처리한 %s 메시지를 건너뜀 (%s)", job_id, kind, job["status"])
    return _SKIP


def _config(job: dict[str, Any]) -> dict[str, Any]:
    """그래프 설정. metadata는 이 실행이 쓰는 체크포인트마다 남는다(누가 썼는지 가릴 때 쓴다).

    user: 도구(문서 검색)를 돌릴 사용자. 메시지가 아니라 API가 인증해 저장한 작업에서 읽어,
    Kafka 메시지를 꾸며도 다른 사용자의 권한으로 찾지 못하게 한다
    """
    return {
        "configurable": {"thread_id": job["thread_id"], "user": job["owner"]},
        "metadata": {"job_id": job["id"]},
    }


async def _awaits(graph: Any, config: dict[str, Any], message: dict[str, Any]) -> bool:
    """체크포인트가 지금 이 resume의 승인을 기다리는가"""
    snapshot = await graph.aget_state(config)
    return any(pause.id == message.get("approval_id") for pause in snapshot.interrupts)


async def _continue(job: dict[str, Any], graph: Any, config: dict[str, Any]) -> Any:
    """running인 작업을 이어 갈 입력. 이 작업이 쓴 체크포인트가 있으면 None(거기서 이어 감).

    없으면 저장된 질문으로 시작한다. 새 대화면 처음부터, 이어 묻는 작업이면 앞 작업이 끝낸
    대화에 질문을 덧붙인다. running으로 바꾼 직후, 그래프가 첫 체크포인트를 쓰기 전에 죽은
    경우도 여기로 온다(아직 아무 도구도 실행되지 않았다)
    """
    snapshot = await graph.aget_state(config)
    # 메타데이터가 없는 체크포인트는 이 기능 전에 쓴 것이다. 그때는 대화 = 작업 하나였다
    writer = (snapshot.metadata or {}).get("job_id", job["thread_id"])
    if snapshot.values and writer == job["id"]:
        return None
    return graph_agent.initial_state(job["question"])


async def _run(conn: Any, job_id: str, graph: Any, inputs: Any, config: dict[str, Any]) -> None:
    outcome: dict[str, Any] | None = None
    try:
        # 끝 이벤트(approval, answer)를 받아도 스트림을 끝까지 읽는다. 중간에 빠져나오면
        # 그래프가 멈춘 지점을 체크포인터에 다 쓰기 전에 끊겨, 승인 뒤 이어 갈 수 없다
        async for event in graph_agent.events(graph, inputs, config):
            if event["type"] == "token":  # 작업자는 끈다(stream_tokens). 와도 저장하지 않는다
                continue
            if event["type"] == "tool_call":
                store.add_event(conn, job_id, event)
            else:
                outcome = event
    except llm.LLMError as e:
        store.transition(conn, job_id, expect="running", to="failed", error=str(e))
        return
    except Exception as e:
        # SDK 예외에는 인증 헤더 등이 섞일 수 있다. 작업에는 종류만, 로그에는 가린 traceback
        detail = guardrails.redact("".join(traceback.format_exception(e)))
        log.error("작업 %s 실패\n%s", job_id, detail)
        error = f"에이전트 실행 중 오류가 났습니다 ({type(e).__name__})"
        store.transition(conn, job_id, expect="running", to="failed", error=error)
        return
    if outcome is None:
        # 다시 온 메시지로 이어 갔는데 그래프가 이미 끝나 있었던 경우(답을 저장한 뒤 상태를
        # 바꾸기 전에 작업자가 죽음). 낼 이벤트가 없으므로 체크포인트에서 결과를 읽는다
        outcome = await _saved_outcome(graph, config)
    # 상태는 체크포인트가 저장된 뒤에 바꾼다. 그래야 API가 받은 승인을 이어 갈 수 있다
    if outcome and outcome["type"] == "approval":
        approval = {"id": outcome["id"], "calls": outcome["calls"], "read": outcome["read"]}
        store.transition(conn, job_id, expect="running", to="waiting_approval", approval=approval)
    elif outcome and outcome["type"] == "answer":
        store.transition(conn, job_id, expect="running", to="done", answer=outcome["text"])
    else:
        store.transition(conn, job_id, expect="running", to="failed", error="답 없이 끝났습니다")


async def _saved_outcome(graph: Any, config: dict[str, Any]) -> dict[str, Any] | None:
    snapshot = await graph.aget_state(config)
    if snapshot.interrupts:
        return graph_agent.approval_event(snapshot.interrupts[0])
    values = snapshot.values or {}
    if not snapshot.next and values.get("messages") and not values.get("pending"):
        return {"type": "answer", "text": values.get("answer", "")}
    return None


# DLQ로 옮긴 작업의 오류. jobs-dlq가 이 표시가 있는 작업만 다시 넣는다
DEAD_LETTERED = "처리에 계속 실패해 DLQ로 옮겼습니다"


async def dead_lettered(message: dict[str, Any], error_type: str, db_path: str) -> None:
    """DLQ로 옮긴 메시지의 작업을 failed로 둔다. 그대로 두면 상태가 running 등에 멈춰 있다."""
    job_id = message.get("job_id")
    if not isinstance(job_id, str):
        return
    error = f"{DEAD_LETTERED} ({error_type})"
    with closing(store.connect(db_path)) as conn:
        for status in ("queued", "running", "resuming"):
            if store.transition(conn, job_id, expect=status, to="failed", error=error):
                return


async def amain() -> None:
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    db_path = jobs_db()
    store.connect(db_path).close()  # 표를 만들어 둔다
    async with AsyncExitStack() as stack:
        checkpointer = await stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(checkpoint_db())
        )
        tools = await graph_agent.default_tools(stack)
        graph = graph_agent.build(tools, checkpointer=checkpointer)
        log.info("작업을 기다립니다 (%s, topic %s)", bus.bootstrap(), bus.topic())
        await bus.consume(
            lambda message: handle(message, graph=graph, db_path=db_path),
            on_dead=lambda message, error_type: dead_lettered(message, error_type, db_path),
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    telemetry.setup("jobs-worker")
    asyncio.run(amain())


if __name__ == "__main__":
    main()
