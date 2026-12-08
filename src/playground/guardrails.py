"""가드레일: 에이전트가 다루는 텍스트에 거는 간단한 검사.

- find_secret: API 키·토큰처럼 보이는 문자열. 티켓 같은 외부 시스템에 비밀값을 적지 않게 막는다
- clip: 도구 결과 길이 제한. 큰 결과가 대화 기록에 쌓여 매 턴 다시 보내지는 비용을 막는다

정규식이라 완벽하지 않다. 흔한 형식을 잡아 실수를 줄이는 정도다.
"""

from __future__ import annotations

import re

_SECRET_PATTERNS = {
    "Anthropic API 키": r"sk-ant-[A-Za-z0-9_-]{20,}",
    "OpenAI 형식 API 키": r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}",
    "Google API 키": r"\bAIza[0-9A-Za-z_-]{35}\b",
    "GitHub 토큰": r"\bgh[pousr]_[A-Za-z0-9]{36,}\b",
    "AWS 액세스 키": r"\bAKIA[0-9A-Z]{16}\b",
    "Langfuse 비밀 키": r"\bsk-lf-[A-Za-z0-9-]{20,}",
    "개인 키": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
}


def find_secret(text: str) -> str | None:
    """비밀값처럼 보이는 것이 있으면 그 종류, 없으면 None. 값 자체는 돌려주지 않는다."""
    for kind, pattern in _SECRET_PATTERNS.items():
        if re.search(pattern, text):
            return kind
    return None


def clip(text: str, limit: int) -> str:
    """limit자보다 길면 자르고 잘랐다고 적는다."""
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n…(결과가 길어 {len(text) - limit}자를 잘랐습니다)"
