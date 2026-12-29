"""wf-graph 에이전트를 HTTP로 여는 서버. 진행 상황은 SSE로 흘려보내고, 쓰기 승인은 HTTP로 받는다.

터미널 CLI(wf-graph)는 승인을 input()으로 기다리지만, 웹에서는 요청 하나가 사람의 답을
기다리며 붙잡혀 있을 수 없다. 그래서 승인이 필요하면 스트림을 끝내고, 사람이 답하면
새 요청으로 같은 스레드를 이어 간다. 멈춘 상태는 그래프의 체크포인터가 들고 있다.

인증(auth.py): AUTH_SECRET이 있으면 모든 /runs 요청에 Authorization: Bearer <JWT>가 있어야
한다(없거나 틀리면 401). 실행은 시작한 사용자의 것이라 다른 사용자가 승인·이어 묻기를 하면
없는 실행처럼 404를 준다. 문서 검색은 그 사용자의 권한(ACL)으로 한다.

    POST /runs                 {"question", "files"?}
                                             → SSE: run, token·tool_call…, approval | answer
    POST /runs/{id}/approval   {"approval_id", "decisions"}
                                             → SSE: token·tool_call…, approval | answer
    POST /runs/{id}/messages   {"question", "files"?}
                                             → SSE: token·tool_call…, approval | answer
                               끝난 실행에 이어 묻는다(앞의 대화를 기억한다)
                               files: 이 문서들(출처 이름)에서만 찾는다. 질문마다 새로 보낸다
    GET  /runs                 → {"runs": [{"id", "title", "updated_at"}]} 내 대화, 최근 것부터 50개
    GET  /runs/{id}            → {"id", "title", "state", "turns", "approval"} 지난 대화를 다시 연다
                               state: done(이어 물을 수 있다) | approval(승인을 기다린다) |
                               running | stopped(도중에 멈춰 이을 수 없다)
                               turns: [{"question", "answer", "files", "sources"}]
    DELETE /runs/{id}          대화를 지운다
    GET  /                     채팅 화면(chat.html). 위의 API를 그대로 부른다
    GET  /files                파일 찾기 화면(files.html). OPENSEARCH_URL이 있어야 찾는다
    GET  /files/search?q=&type=&page=
                               → {"total", "limit", "types", "pages", "files"} (낱말이 있는 파일)
    GET  /files/link?path=     → {"url", "view"} 출처(path)의 원본을 여는 주소. 로그인을 켰으면
                               5분짜리 표가 붙는다. view가 false면 내려받는 형식이다
    GET  /files/open?path=&ticket=   원본 파일. 헤더의 토큰 대신 주소의 표로 확인한다
    GET  /uploads              파일 올리기 화면(uploads.html)
    GET  /uploads/files        → {"files", "private"} 내가 올린 파일과 색인 상태
    PUT  /uploads/files/{name}    파일 내용을 그대로 보낸다 → {"state"}. 색인은 작업자가 한다
                               If-None-Match: * 이면 같은 이름이 있을 때 바꾸지 않고 412
    PUT  /uploads/files/{name}/index   다시 색인한다 (실패한 파일)
    DELETE /uploads/files/{name}
    GET  /health

SSE 이벤트 (event: 이름, data: JSON)
    run        {"run_id"}                  첫 이벤트. 승인을 보낼 때 쓴다
    token      {"text"}                    모델이 쓰는 중인 글 조각. 이어 붙이면 그 턴의 글이 된다
    tool_call  {"name", "args"}            모델이 도구를 불렀다
    sources    {"sources"}                 도구가 읽은 문서들. 쪽이 있으면 "docs/규정.pdf p.3"
    approval   {"run_id", "approval_id", "calls", "read"}
                                           쓰기 도구 승인을 기다린다. 여기서 스트림이 끝난다.
                                           read는 이번 질문에서 그 전에 실행한 도구
                                           (무엇을 읽고 나온 요청인지)
    answer     {"text"}                    최종 답
    error      {"message"}                 실패. 내부 예외 내용은 서버 로그에만 남긴다

    uv run agent-api                 # http://127.0.0.1:8000
    curl -N -X POST localhost:8000/runs -H "Content-Type: application/json" \\
         -d '{"question": "VPN 티켓을 in_progress로 바꿔줘"}'
    curl -N -X POST localhost:8000/runs/<run_id>/approval -H "Content-Type: application/json" \\
         -d '{"approval_id": "<approval_id>", "decisions": [true]}'

대화는 CHATS_DB(SQLite)에 남아 서버를 다시 띄워도 이어 묻고 승인할 수 있다. 지금 도는 실행은
프로세스 안에서만 알므로 같은 CHATS_DB로 서버를 둘 띄우지 않는다.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import traceback
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlencode

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.types import Command
from opensearchpy import OpenSearchException
from pydantic import BaseModel, Field, StrictBool

from playground import auth, guardrails, llm, telemetry, tracing
from playground.rag import acl, rerank, store, upload_worker, uploads
from playground.rag.readers import Limits, OcrUnavailable, Unreadable
from playground.workflows import chats, graph_agent

log = logging.getLogger(__name__)

CHAT_PAGE = Path(__file__).with_name("chat.html")
FILES_PAGE = Path(__file__).with_name("files.html")
UPLOADS_PAGE = Path(__file__).with_name("uploads.html")
# 답에 섞인 글이 바깥으로 요청을 보내지 못하게 하고, 다른 사이트가 이 화면을 품어 승인 버튼을
# 대신 누르게 하지 못하게 한다(frame-ancestors)
PAGE_POLICY = (
    "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
    "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)

# 새 탭에서 바로 볼 형식. 나머지는 내려받게 한다. HTML처럼 스크립트가 도는 형식은 넣지 않는다
VIEWABLE = {
    ".pdf": "application/pdf",
    ".md": "text/plain; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}
FILE_HEADERS = {
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Cache-Control": "private, no-store",
    "Referrer-Policy": "no-referrer",
}
FilePath = Annotated[str, Query(min_length=1, max_length=1000)]
SourceName = Annotated[str, Field(min_length=1, max_length=1000)]

# 서버가 뜰 때 그래프를 만든다. MCP 연결처럼 서버가 내려갈 때 닫을 것은 stack에 올린다
GraphFactory = Callable[[AsyncExitStack], Awaitable[Any]]


class RunRequest(BaseModel):
    question: Annotated[str, Field(min_length=1, max_length=2000)]
    # 빈 목록은 "전체"인지 "없음"인지 알 수 없어 받지 않는다. 전체면 빼고 보낸다
    files: Annotated[list[SourceName], Field(min_length=1, max_length=20)] | None = None


class ApprovalRequest(BaseModel):
    # 사람이 본 approval 이벤트의 approval_id. 같은 실행에서 다음 승인 요청이 와도
    # 예전 승인을 다시 보낸 것이 거기에 붙지 않게, 이 값이 지금 멈춘 지점과 같을 때만 이어 간다
    approval_id: Annotated[str, Field(min_length=1, max_length=100)]
    # 승인을 물은 호출마다 하나씩, 같은 순서로. JSON true만 승인
    # (StrictBool: 그냥 bool이면 "yes"·"1"·"on" 같은 문자열도 true로 바꿔 받는다).
    # 개수 상한은 두지 않는다. 물은 호출 수와 같아야 하므로 그 검사가 상한이 된다
    decisions: list[StrictBool]


FILE_IN_USE = "지금 색인하고 있는 파일입니다. 잠시 뒤 다시 해 보세요"


def sse(event: str, data: dict[str, Any]) -> str:
    """SSE 한 건. data는 한 줄 JSON이라 줄바꿈이 섞이지 않는다."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def page(path: Path) -> FileResponse:
    # 화면에는 비밀이 없어 토큰 없이 준다. 화면이 부르는 API가 인증한다
    # 형식을 적지 않으면 윈도우에서는 레지스트리로 짐작해 글자로 뜰 수 있다
    headers = {"Content-Security-Policy": PAGE_POLICY}
    return FileResponse(path, media_type="text/html", headers=headers)


@contextmanager
def search_errors() -> Iterator[None]:
    """검색 DB나 OCR을 쓸 수 없으면 503. 우리가 만든 메시지만 그대로 알린다"""
    try:
        yield
    except (store.NeedsOpenSearch, ConnectionError, OcrUnavailable) as e:
        raise HTTPException(503, str(e)) from None
    except OpenSearchException as e:
        # 예외에 접속 주소(비밀번호)나 본문이 섞일 수 있어 종류와 상태 코드만 남긴다
        status = getattr(e, "status_code", None)
        log.error("검색 서버 오류: %s (%s)", type(e).__name__, status)
        raise HTTPException(503, "검색 서버에서 오류가 났습니다") from None


def create_app(make_graph: GraphFactory | None = None, auth_key: Any = auth.DEFAULT) -> FastAPI:
    """make_graph: 그래프를 만드는 함수. 테스트에서 가짜 모델 그래프로 바꾼다(기본: 문서 + 티켓)
    auth_key: 토큰 서명 키. 기본은 AUTH_SECRET, None이면 인증 끔(모두 익명)
    """
    make_graph = make_graph or default_graph
    running: set[str] = set()  # 지금 스트림을 돌고 있는 run_id

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            app.state.graph = await make_graph(stack)
            rerank.warm_up()
            relay = asyncio.create_task(upload_worker.run_relay()) if uploads.queued() else None
            try:
                yield
            finally:
                if relay:
                    relay.cancel()
                    await asyncio.gather(relay, return_exceptions=True)

    app = FastAPI(title="llm-playground agent", lifespan=lifespan)
    telemetry.instrument_app(app)
    auth.install(app, auth_key)

    def stream(
        run_id: str,
        user: auth.User,
        inputs: Any,
        *,
        first: tuple[str, ...] = (),
        interrupt_id: str | None = None,
        follow_up: bool = False,
    ) -> StreamingResponse:
        """interrupt_id: 승인으로 이어 갈 때 확인해 둔 멈춤 지점. 그새 바뀌었으면 잇지 않는다
        follow_up: 이어 묻기. 그새 실행이 끝나지 않은 상태가 됐으면 잇지 않는다
        """

        async def body() -> AsyncIterator[str]:
            # 확인과 표시 사이에 await가 없어 같은 run_id 스트림이 둘 돌 수 없다.
            # 표시는 스트림 안에서 한다: 응답을 시작하지 못하고 끊기면 finally가 돌지 않기 때문
            if run_id in running:
                yield sse("error", {"message": "이 실행은 아직 진행 중입니다"})
                return
            running.add(run_id)
            config = {"configurable": {"thread_id": run_id, "user": user}}
            try:
                if not await asyncio.to_thread(chats.touch, run_id):
                    # 확인한 뒤에 지운 대화. 그대로 돌면 주인 없는 기록이 남는다
                    yield sse("error", {"message": "지운 대화입니다"})
                    return
                if interrupt_id is not None and await _waiting_on(config) != interrupt_id:
                    # 같은 승인을 두 번 보낸 경우. 두 번째가 다음 승인 요청에 잘못 붙지 않게 한다
                    yield sse("error", {"message": "이미 처리된 승인입니다"})
                    return
                if follow_up and await _unfinished(config):
                    yield sse("error", {"message": "끝난 실행에만 이어 물을 수 있습니다"})
                    return
                for chunk in first:
                    yield chunk
                # 승인으로 나뉜 요청들을 Langfuse에서 한 세션으로 묶는다
                with tracing.trace("agent-api", session_id=run_id):
                    async for event in graph_agent.events(app.state.graph, inputs, config):
                        kind = event.pop("type")
                        if kind == "approval":
                            event = _approval(run_id, event)
                        yield sse(kind, event)
                await _prune(run_id)
            except llm.LLMError as e:
                # 우리가 만든 메시지(상한, 거절, 한도)라 그대로 보여 줘도 된다
                yield sse("error", {"message": str(e)})
            except Exception as e:
                # SDK 예외에는 요청 내용·인증 헤더가 섞일 수 있다. 응답에는 종류만 알리고,
                # 로그에는 비밀값을 가린 traceback을 남긴다(log.exception은 원문을 그대로 쓴다)
                detail = "".join(traceback.format_exception(e))
                log.error("run %s 실패\n%s", run_id, guardrails.redact(detail))
                message = f"에이전트 실행 중 오류가 났습니다 ({type(e).__name__})"
                yield sse("error", {"message": message})
            finally:
                running.discard(run_id)

        return StreamingResponse(
            body(),
            media_type="text/event-stream",
            # 프록시가 모아 두지 않고 바로 흘려보내게
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def _prune(run_id: str) -> None:
        # 답은 이미 나갔다. 정리하지 못해도 다음에 답할 때 다시 하므로 오류로 알리지 않는다
        try:
            await app.state.graph.checkpointer.aprune([run_id])
        except NotImplementedError:  # 메모리 체크포인터
            pass
        except Exception as e:
            log.warning("run %s의 예전 기록을 정리하지 못했습니다: %s", run_id, type(e).__name__)

    def _approval(run_id: str, event: dict[str, Any]) -> dict[str, Any]:
        return {
            "run_id": run_id,
            "approval_id": event["id"],
            "calls": event["calls"],
            "read": event["read"],
        }

    async def _unfinished(config: dict[str, Any]) -> bool:
        # next가 있으면 승인을 기다리거나 오류로 멈춘 실행이다. 여기에 질문을 넣으면 답하지 않은
        # 도구 호출이 기록에 남은 채 새 질문이 붙고, 기다리던 승인도 버려진다
        return bool((await app.state.graph.aget_state(config)).next)

    async def _waiting_on(config: dict[str, Any]) -> str | None:
        snapshot = await app.state.graph.aget_state(config)
        return snapshot.interrupts[0].id if snapshot.interrupts else None

    @app.get("/", include_in_schema=False)
    async def chat_page() -> FileResponse:
        return page(CHAT_PAGE)

    @app.get("/files", include_in_schema=False)
    async def files_page() -> FileResponse:
        return page(FILES_PAGE)

    # 막히는 호출이라 async로 두지 않는다 (FastAPI가 다른 스레드에서 돌린다)
    @app.get("/files/search")
    def search_files(
        user: auth.CurrentUser,
        q: Annotated[str, Query(min_length=1, max_length=200)],
        kind: Annotated[str | None, Query(alias="type", max_length=20)] = None,
        page: Annotated[int, Query(ge=1, le=store.MAX_PAGES)] = 1,
    ) -> dict[str, Any]:
        with search_errors():
            return store.find_files(q, kind, page, acl.scope_for(user))

    def original(path: str, user: auth.User) -> Path:
        # 볼 수 없는 파일은 있는지도 알리지 않는다
        with search_errors():
            file = uploads.original(user, path) or store.original(path, acl.scope_for(user))
        if file is None:
            raise HTTPException(404, "파일이 없습니다")
        return file

    @app.get("/files/link")
    def file_link(path: FilePath, user: auth.CurrentUser) -> dict[str, Any]:
        """출처(path)의 원본을 여는 주소. 로그인을 켰으면 잠깐만 쓸 수 있다"""
        view = original(path, user).suffix.lower() in VIEWABLE
        query = {"path": path}
        if key := app.state.auth_key:
            query["ticket"] = auth.issue_link(user, path, key)
        return {"url": f"/files/open?{urlencode(query)}", "view": view}

    @app.get("/files/open")
    def open_file(path: FilePath, ticket: str = "") -> FileResponse:
        user = None
        if key := app.state.auth_key:
            try:
                user = auth.verify_link(ticket, path, key)
            except auth.InvalidToken:
                raise HTTPException(401, "만료된 주소입니다. 화면에서 다시 여세요") from None
        file = original(path, user)  # 주소를 만든 뒤에 권한이 바뀌었을 수 있어 다시 본다
        viewed = VIEWABLE.get(file.suffix.lower())
        return FileResponse(
            file,
            media_type=viewed or "application/octet-stream",
            filename=file.name,
            content_disposition_type="inline" if viewed else "attachment",
            headers=FILE_HEADERS,
        )

    @app.get("/uploads", include_in_schema=False)
    async def uploads_page() -> FileResponse:
        return page(UPLOADS_PAGE)

    @app.get("/uploads/files")
    def my_files(user: auth.CurrentUser) -> dict[str, Any]:
        # 권한 검사를 켰고 누구인지 알 때만 올린 사람만 본다
        private = user is not None and acl.load() is not None
        return {"files": uploads.files(user), "private": private}

    # multipart 폼이 아니라 PUT 본문으로 받는다. 다른 사이트의 페이지가 보내려면 브라우저가 먼저
    # 물어보고(CORS preflight) 막으므로, 인증을 끈 서버에도 몰래 올리지 못한다. 지우기도 같다
    @app.put("/uploads/files/{name}")
    async def upload(
        name: str,
        request: Request,
        user: auth.CurrentUser,
        if_none_match: Annotated[str | None, Header()] = None,
    ) -> dict[str, str]:
        limit = Limits.from_env().max_bytes
        try:
            uploads.check_name(name)  # 다 받기 전에 거른다
            with uploads.incoming() as received:
                size = 0
                with received.open("wb") as out:
                    async for part in request.stream():
                        size += len(part)
                        if size > limit:
                            raise HTTPException(413, f"파일이 너무 큽니다 ({limit >> 20}MB까지)")
                        out.write(part)
                with search_errors():
                    state = await asyncio.to_thread(
                        uploads.put, user, name, received, replace=if_none_match != "*"
                    )
            return {"state": state}
        except (uploads.InvalidName, Unreadable) as e:
            raise HTTPException(422, str(e)) from None
        except uploads.AlreadyExists:
            raise HTTPException(412, "같은 이름의 파일이 이미 있습니다") from None
        except PermissionError:
            # 윈도우는 다른 프로세스가 읽고 있는 파일을 바꾸지 못한다
            raise HTTPException(409, FILE_IN_USE) from None

    @app.put("/uploads/files/{name}/index", status_code=204)
    def index_again(name: str, user: auth.CurrentUser) -> None:
        try:
            with search_errors():
                found = uploads.retry(user, name)
        except uploads.InvalidName:
            found = False
        if not found:
            raise HTTPException(404, "없는 파일입니다")

    @app.delete("/uploads/files/{name}", status_code=204)
    def remove_upload(name: str, user: auth.CurrentUser) -> None:
        try:
            with search_errors():
                removed = uploads.remove(user, name)
        except uploads.InvalidName:
            removed = False
        except PermissionError:
            raise HTTPException(409, FILE_IN_USE) from None
        if not removed:
            raise HTTPException(404, "없는 파일입니다")

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    def owned(run_id: str, user: auth.User) -> dict[str, Any]:
        # 남의 실행은 있는지도 알리지 않는다(403이 아니라 404). 다른 검사보다 먼저 한다
        chat = chats.get(run_id, user)
        if chat is None:
            raise HTTPException(404, "없는 실행입니다")
        return chat

    def resumable(run_id: str, user: auth.User) -> None:
        """이어 갈 수 있는 실행인지. 아니면 HTTPException"""
        chat = owned(run_id, user)
        if run_id in running:
            raise HTTPException(409, "이 실행은 아직 진행 중입니다")
        if chat["provider"] != llm.PROVIDER:
            raise HTTPException(409, "다른 LLM으로 한 대화라 이을 수 없습니다(LLM_PROVIDER)")

    @app.get("/runs")
    def my_runs(user: auth.CurrentUser) -> dict[str, Any]:
        return {"runs": chats.recent(user)}

    @app.get("/runs/{run_id}")
    async def open_run(run_id: str, user: auth.CurrentUser) -> dict[str, Any]:
        chat = owned(run_id, user)
        snapshot = await app.state.graph.aget_state({"configurable": {"thread_id": run_id}})
        approval = None
        if run_id in running:
            state = "running"
        elif snapshot.interrupts:
            state = "approval"
            approval = _approval(run_id, graph_agent.approval_event(snapshot.interrupts[0]))
        elif snapshot.values and not snapshot.next:
            state = "done"
        else:  # 오류나 끊김으로 멈췄거나, 첫 기록을 남기기 전에 서버가 꺼졌다
            state = "stopped"
        return {
            "id": run_id,
            "title": chat["title"],
            "state": state,
            "turns": graph_agent.history(snapshot.values) if snapshot.values else [],
            "approval": approval,
        }

    @app.delete("/runs/{run_id}", status_code=204)
    async def remove_run(run_id: str, user: auth.CurrentUser) -> None:
        owned(run_id, user)
        if run_id in running:
            raise HTTPException(409, "이 실행은 아직 진행 중입니다")
        running.add(run_id)  # 지우는 사이에 이어 묻지 못하게
        try:
            # 기록부터 지운다. 목록을 먼저 지우고 실패하면 다시 지울 길 없는 기록이 남는다
            await app.state.graph.checkpointer.adelete_thread(run_id)
            await asyncio.to_thread(chats.remove, run_id)
        finally:
            running.discard(run_id)

    @app.post("/runs")
    async def start(req: RunRequest, user: auth.CurrentUser) -> StreamingResponse:
        run_id = str(uuid.uuid4())
        await asyncio.to_thread(chats.create, run_id, user, req.question, llm.PROVIDER)
        return stream(
            run_id,
            user,
            graph_agent.initial_state(req.question, req.files),
            first=(sse("run", {"run_id": run_id}),),
        )

    @app.post("/runs/{run_id}/approval")
    async def approve(
        run_id: str, req: ApprovalRequest, user: auth.CurrentUser
    ) -> StreamingResponse:
        # 같은 승인을 두 번 보내면 쓰기가 두 번 실행될 수 있다. 돌고 있는 실행은 받지 않는다
        # (여기서 거르고, 동시에 들어온 경우는 스트림 안에서 한 번 더 거른다)
        resumable(run_id, user)
        config = {"configurable": {"thread_id": run_id}}
        snapshot = await app.state.graph.aget_state(config)
        if not snapshot.values:
            raise HTTPException(404, "없는 실행입니다")
        if not snapshot.interrupts:
            raise HTTPException(409, "승인을 기다리는 실행이 아닙니다")
        pause = snapshot.interrupts[0]
        if req.approval_id != pause.id:
            raise HTTPException(409, "지금 기다리는 승인이 아닙니다(이미 처리된 승인)")
        asked = pause.value["calls"]
        if len(req.decisions) != len(asked):
            raise HTTPException(422, f"승인할 호출이 {len(asked)}개입니다")
        return stream(run_id, user, Command(resume=req.decisions), interrupt_id=pause.id)

    @app.post("/runs/{run_id}/messages")
    async def follow_up(run_id: str, req: RunRequest, user: auth.CurrentUser) -> StreamingResponse:
        resumable(run_id, user)
        config = {"configurable": {"thread_id": run_id}}
        snapshot = await app.state.graph.aget_state(config)
        if not snapshot.values:
            raise HTTPException(404, "없는 실행입니다")
        if snapshot.interrupts:
            raise HTTPException(409, "승인을 기다리는 실행입니다. 승인부터 보내세요")
        if snapshot.next:
            raise HTTPException(409, "끝나지 않은 실행입니다(오류로 멈춤). 새 실행을 시작하세요")
        inputs = graph_agent.initial_state(req.question, req.files)
        return stream(run_id, user, inputs, follow_up=True)

    return app


async def default_graph(stack: AsyncExitStack) -> Any:
    """문서 검색 + 티켓 MCP 서버(stdio). wf-graph와 같은 구성. 기록은 CHATS_DB에 남긴다"""
    checkpointer = await stack.enter_async_context(chats.Saver.from_conn_string(chats.path()))
    tools = await graph_agent.default_tools(stack)
    return graph_agent.build(tools, stream_tokens=True, checkpointer=checkpointer)


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # 인증(AUTH_SECRET)이 없으면 이 PC에서만 열 수 있다
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        auth.check_exposure(args.host, auth.secret())
        uploads.queued()  # 함께 쓸 수 없는 설정이면 켜기 전에 알린다
    except ValueError as e:
        parser.error(str(e))
    telemetry.setup("agent-api")
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
