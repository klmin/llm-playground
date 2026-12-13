"""작업을 Kafka에 넣고 상태를 보는 API. 에이전트는 이 서버가 아니라 작업자(worker.py)가 돌린다.

agent-api(SSE)는 요청이 끝날 때까지 연결을 붙잡는다. 오래 걸리거나 클라이언트가 기다릴 수
없는 일은 여기로 넣고, 작업 id로 상태를 다시 묻는다(폴링).

    POST /jobs                {"question"}                  → 202 {"job_id", "thread_id", "status"}
    GET  /jobs/{id}                                         → 작업 상태
    POST /jobs/{id}/approval  {"approval_id", "decisions"}  → 202
    POST /jobs/{id}/messages  {"question"}                  → 202 {"job_id", "thread_id", "status"}
                              끝난 작업에 이어 묻는 새 작업. 앞의 대화를 기억한다
    GET  /threads/{thread_id}                               → 대화의 작업들 (넣은 순서)

작업 하나는 질문 하나다. 이어 묻는 질문은 같은 thread_id를 가진 새 작업이 되고, 작업자는
thread_id를 그래프 스레드로 써서 앞의 대화(체크포인트)에 질문을 덧붙인다.

인증(auth.py): AUTH_SECRET이 있으면 모든 /jobs·/threads 요청에 Authorization: Bearer <JWT>가
있어야 한다(없거나 틀리면 401). 작업은 넣은 사용자의 것이라 다른 사용자가 보거나 승인·이어 묻기를
하면 없는 작업처럼 404를 준다. 작업자는 작업에 저장된 사용자의 권한(ACL)으로 문서를 찾는다.

    uv run jobs-api               # http://127.0.0.1:8001
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager, closing
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StrictBool

from playground import auth, telemetry
from playground.jobs import bus, store, worker

log = logging.getLogger(__name__)

MakePublisher = Callable[[], AbstractAsyncContextManager[bus.Publish]]


class JobRequest(BaseModel):
    question: Annotated[str, Field(min_length=1, max_length=2000)]


class ApprovalRequest(BaseModel):
    # agent-api와 같다: 사람이 본 승인 요청의 id와, 물은 호출마다 JSON true/false
    approval_id: Annotated[str, Field(min_length=1, max_length=100)]
    decisions: list[StrictBool]


def create_app(
    db_path: str | None = None,
    make_publisher: MakePublisher | None = None,
    auth_key: Any = auth.DEFAULT,
) -> FastAPI:
    """db_path: 작업 DB (기본 JOBS_DB). make_publisher: Kafka 대신 넣을 것 (테스트)
    auth_key: 토큰 서명 키. 기본은 AUTH_SECRET, None이면 인증 끔(모두 익명)
    """
    path = db_path or worker.jobs_db()
    make_publisher = make_publisher or bus.producer

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store.connect(path).close()
        async with make_publisher() as publish:
            app.state.publish = publish
            yield

    app = FastAPI(title="llm-playground jobs", lifespan=lifespan)
    telemetry.instrument_app(app)
    auth.install(app, auth_key)

    async def publish(message: dict[str, Any]) -> bool:
        try:
            await app.state.publish(message)
        except Exception as e:
            log.error("작업 %s 메시지를 보내지 못함: %s", message["job_id"], type(e).__name__)
            return False
        return True

    @app.post("/jobs", status_code=202)
    async def submit(req: JobRequest, user: auth.CurrentUser) -> dict[str, str]:
        with closing(store.connect(path)) as conn:
            job = store.create(conn, req.question, owner=user)
        if not await publish({"type": "start", "job_id": job["id"]}):
            with closing(store.connect(path)) as conn:
                store.transition(
                    conn,
                    job["id"],
                    expect="queued",
                    to="failed",
                    error="작업을 큐에 넣지 못했습니다",
                )
            raise HTTPException(503, "작업을 큐에 넣지 못했습니다")
        return {"job_id": job["id"], "thread_id": job["thread_id"], "status": "queued"}

    @app.post("/jobs/{job_id}/messages", status_code=202)
    async def follow_up(job_id: str, req: JobRequest, user: auth.CurrentUser) -> dict[str, str]:
        with closing(store.connect(path)) as conn:
            try:
                job = store.follow_up(conn, job_id, req.question, owner=user)
            except store.NotReady as e:
                raise HTTPException(409, _not_ready(e.latest)) from None
        if job is None:
            raise HTTPException(404, "없는 작업입니다")
        if not await publish({"type": "start", "job_id": job["id"]}):
            # failed로 남기면 이 작업이 대화의 마지막이 되어 대화를 이어 갈 수 없다. 지워서
            # 같은 질문을 다시 보낼 수 있게 한다
            with closing(store.connect(path)) as conn:
                store.discard(conn, job["id"])
            raise HTTPException(503, "작업을 큐에 넣지 못했습니다")
        return {"job_id": job["id"], "thread_id": job["thread_id"], "status": "queued"}

    @app.get("/threads/{thread_id}")
    async def thread(thread_id: str, user: auth.CurrentUser) -> list[dict[str, Any]]:
        with closing(store.connect(path)) as conn:
            jobs = store.thread(conn, thread_id)
        # 대화의 작업은 모두 같은 사용자의 것이다(이어 묻기는 자기 작업에만 붙는다)
        if not jobs or jobs[0]["owner"] != user:
            raise HTTPException(404, "없는 대화입니다")
        return jobs

    @app.get("/jobs/{job_id}")
    async def status(job_id: str, user: auth.CurrentUser) -> dict[str, Any]:
        with closing(store.connect(path)) as conn:
            job = store.get(conn, job_id)
        if not _owns(job, user):
            raise HTTPException(404, "없는 작업입니다")
        return job

    @app.post("/jobs/{job_id}/approval", status_code=202)
    async def approve(job_id: str, req: ApprovalRequest, user: auth.CurrentUser) -> dict[str, str]:
        with closing(store.connect(path)) as conn:
            job = store.get(conn, job_id)
            if not _owns(job, user):
                raise HTTPException(404, "없는 작업입니다")
            approval = job["approval"] or {}
            if job["status"] != "waiting_approval" or approval.get("id") != req.approval_id:
                raise HTTPException(409, "지금 기다리는 승인이 아닙니다")
            if len(req.decisions) != len(approval["calls"]):
                raise HTTPException(422, f"승인할 호출이 {len(approval['calls'])}개입니다")
            # 먼저 상태를 바꿔 같은 승인이 두 번 들어오지 않게 한다(두 번째는 여기서 409)
            if not store.transition(
                conn, job_id, expect="waiting_approval", to="resuming", approval_id=req.approval_id
            ):
                raise HTTPException(409, "지금 기다리는 승인이 아닙니다")
        message = {
            "type": "resume",
            "job_id": job_id,
            "approval_id": req.approval_id,
            "decisions": req.decisions,
        }
        if not await publish(message):
            # 보내지 못했으면 다시 승인할 수 있게 되돌린다
            with closing(store.connect(path)) as conn:
                store.transition(conn, job_id, expect="resuming", to="waiting_approval")
            raise HTTPException(503, "승인을 큐에 넣지 못했습니다")
        return {"job_id": job_id, "status": "resuming"}

    return app


def _owns(job: dict[str, Any] | None, user: auth.User) -> bool:
    """남의 작업은 있는지도 알리지 않는다(403이 아니라 404). 승인 상태 등 다른 검사보다 먼저 한다"""
    return job is not None and job["owner"] == user


def _not_ready(latest: dict[str, Any]) -> str:
    status, latest_id = latest["status"], latest["id"]
    if status == "waiting_approval":
        return f"승인을 기다리는 작업({latest_id})이 있습니다. 승인부터 보내세요"
    if status == "failed":
        return f"대화의 마지막 작업({latest_id})이 실패했습니다. 새 작업으로 시작하세요"
    return f"대화의 앞 작업({latest_id})이 아직 진행 중입니다. 끝난 뒤 이어 물으세요"


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")  # 인증이 없으면 이 PC에서만
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    try:
        auth.check_exposure(args.host, auth.secret())
    except ValueError as e:
        parser.error(str(e))
    telemetry.setup("jobs-api")
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
