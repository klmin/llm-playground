"""API 요청의 사용자를 JWT(HS256)로 확인한다. agent-api와 jobs-api가 같이 쓴다.

    uv run auth-token kim              # AUTH_SECRET으로 서명한 kim의 토큰 (기본 1시간)
    curl -H "Authorization: Bearer <토큰>" ...

- AUTH_SECRET이 없으면 인증을 끈다. 모든 요청이 익명(None)이라 ACL을 켜면 누구나에게 열린
  문서만 찾는다. 이 PC 밖(127.0.0.1이 아닌 주소)에 열려면 AUTH_SECRET이 있어야 한다
- AUTH_SECRET이 있으면 토큰이 없거나, 서명·만료가 틀리거나, sub가 없으면 401. 이유는 응답에
  적지 않는다(어느 검사에서 막혔는지 알려 주지 않게)
- 알고리즘은 HS256만 받는다. 토큰 헤더의 alg를 믿으면 none 같은 값으로 서명 검사를 피할 수 있다
- 사용자는 요청 본문이 아니라 토큰에서만 읽는다. 본문으로 받으면 누구나 다른 사람인 척할 수 있다
"""

from __future__ import annotations

import argparse
import ipaddress
import os
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

import jwt
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request

load_dotenv()

ALGORITHM = "HS256"
MIN_SECRET_BYTES = 32  # HS256 키는 해시 출력(32바이트)보다 짧으면 무차별 대입에 약하다

# 요청의 사용자. None이면 익명(인증을 끈 경우)
User = str | None


def secret() -> str | None:
    """AUTH_SECRET. 비어 있으면 None(인증 끔). 너무 짧으면 ValueError"""
    value = os.getenv("AUTH_SECRET") or None
    if value is not None and len(value.encode()) < MIN_SECRET_BYTES:
        raise ValueError(f"AUTH_SECRET은 {MIN_SECRET_BYTES}바이트 이상이어야 합니다")
    return value


def issue(user: str, key: str, ttl: timedelta = timedelta(hours=1)) -> str:
    now = datetime.now(UTC)
    return jwt.encode({"sub": user, "iat": now, "exp": now + ttl}, key, algorithm=ALGORITHM)


class InvalidToken(Exception):
    pass


def verify(token: str, key: str) -> str:
    """토큰의 사용자(sub). 서명·만료·필수 값이 틀리면 InvalidToken"""
    try:
        claims = jwt.decode(token, key, algorithms=[ALGORITHM], options={"require": ["sub", "exp"]})
    except jwt.InvalidTokenError as e:
        raise InvalidToken(type(e).__name__) from None
    user = claims["sub"]
    if not isinstance(user, str) or not user.strip():
        raise InvalidToken("sub")
    return user


LINK = "file-link"  # 링크의 aud. aud가 있는 토큰은 verify가 받지 않아 로그인에 쓸 수 없다


def issue_link(user: str, path: str, key: str, ttl: timedelta = timedelta(minutes=5)) -> str:
    """user가 path 파일 하나를 여는 표. 새 탭으로 열 때는 Authorization 헤더를 붙일 수 없어
    주소에 넣는다. 주소는 기록에 남으므로 곧 만료되고 다른 데 쓸 수 없는 것으로 만든다"""
    claims = {"sub": user, "path": path, "aud": LINK, "exp": datetime.now(UTC) + ttl}
    return jwt.encode(claims, key, algorithm=ALGORITHM)


def verify_link(ticket: str, path: str, key: str) -> str:
    """표를 받은 사용자. 만료됐거나 다른 파일의 표면 InvalidToken"""
    required = {"require": ["sub", "exp", "aud", "path"]}
    try:
        claims = jwt.decode(ticket, key, algorithms=[ALGORITHM], audience=LINK, options=required)
    except jwt.InvalidTokenError as e:
        raise InvalidToken(type(e).__name__) from None
    if claims["path"] != path:
        raise InvalidToken("path")
    return claims["sub"]


DEFAULT: Any = object()  # install의 기본값: AUTH_SECRET을 읽는다


def install(app: FastAPI, key: Any = DEFAULT) -> None:
    """app의 요청을 key로 인증하게 한다. 기본은 AUTH_SECRET, None이면 인증 끔(모두 익명)"""
    app.state.auth_key = secret() if key is DEFAULT else key


def current_user(request: Request) -> User:
    """FastAPI 의존성: 요청의 사용자. 인증을 껐으면 늘 None(익명)"""
    key = request.app.state.auth_key
    if key is None:
        return None
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    try:
        if scheme.lower() != "bearer" or not token:
            raise InvalidToken("missing")
        return verify(token.strip(), key)
    except InvalidToken:
        raise HTTPException(
            401, "인증이 필요합니다", headers={"WWW-Authenticate": "Bearer"}
        ) from None


CurrentUser = Annotated[User, Depends(current_user)]


def check_exposure(host: str, key: str | None) -> None:
    """인증 없이 이 PC 밖에 열려고 하면 ValueError (서버 main이 시작 전에 부른다)"""
    if key is not None or host == "localhost":
        return
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    if not loopback:
        raise ValueError(f"인증 없이 {host}에 열 수 없습니다. AUTH_SECRET을 설정하세요")


def main() -> None:
    parser = argparse.ArgumentParser(description="개발용 토큰을 만든다 (AUTH_SECRET으로 서명)")
    parser.add_argument("user")
    parser.add_argument("--ttl", type=int, default=3600, help="유효 시간(초)")
    args = parser.parse_args()
    try:
        key = secret()
    except ValueError as e:
        parser.error(str(e))
    if key is None:
        parser.error("AUTH_SECRET이 없습니다 (.env)")
    if args.ttl <= 0 or not args.user.strip():
        parser.error("user는 비어 있으면 안 되고 --ttl은 1 이상이어야 합니다")
    print(issue(args.user, key, timedelta(seconds=args.ttl)))


if __name__ == "__main__":
    main()
