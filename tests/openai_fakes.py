"""OpenAI Responses의 가짜 응답과 스트림 (실제 SDK 타입)."""

from collections.abc import Iterator

from openai.types.responses import Response, ResponseErrorEvent, ResponseTextDeltaEvent
from openai.types.responses.response_stream_event import (
    ResponseCompletedEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
)

REASONING = {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "암호"}
_ENDS = {
    "completed": ResponseCompletedEvent,
    "incomplete": ResponseIncompleteEvent,
    "failed": ResponseFailedEvent,
}


def response(
    content=None, tool_calls=(), refusal=None, stopped=None, error=None, usage=None, reasoning=False
) -> Response:
    """stopped: 끝내지 못한 이유. error: (code, message). tool_calls: (id, 이름, 인자)"""
    parts = []
    if content:
        parts.append({"type": "output_text", "text": content, "annotations": []})
    if refusal:
        parts.append({"type": "refusal", "refusal": refusal})
    output = [REASONING] if reasoning else []
    if parts:
        output.append(
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": parts,
            }
        )
    output += [
        {"type": "function_call", "call_id": id_, "name": name, "arguments": args}
        for id_, name, args in tool_calls
    ]
    return Response.model_validate(
        {
            "id": "resp_1",
            "object": "response",
            "created_at": 0,
            "model": "gpt-test",
            "status": "failed" if error else "incomplete" if stopped else "completed",
            "incomplete_details": {"reason": stopped} if stopped else None,
            "error": {"code": error[0], "message": error[1]} if error else None,
            "output": output,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": usage,
        }
    )


def stream(*pieces: str, end: Response | None = None, error: str | None = None) -> Iterator:
    """글 조각들과 끝. end도 error도 없으면 중간에 끊긴 스트림"""
    for n, piece in enumerate(pieces):
        yield ResponseTextDeltaEvent(
            type="response.output_text.delta",
            delta=piece,
            sequence_number=n,
            item_id="msg_1",
            output_index=0,
            content_index=0,
            logprobs=[],
        )
    if error:
        yield ResponseErrorEvent(type="error", message=error, sequence_number=99)
    if end:
        yield _ENDS[end.status](
            type=f"response.{end.status}", response=end, sequence_number=len(pieces)
        )
