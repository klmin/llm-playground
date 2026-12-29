# AGENTS.md

AI 코딩 도구(Claude, Codex 등)가 이 저장소에서 작업·리뷰할 때 참고하는 지침.

## 프로젝트 맥락

RAG와 AI 워크플로를 연습하는 개인 실험 저장소. 프레임워크(LangChain 등) 없이 SDK와 작은 코드로 동작 원리를 익히는 것이 목적이다.

- Python 3.12, 패키지 관리 uv
- LLM: `.env`의 `LLM_PROVIDER`로 고름. Claude(`anthropic`, 기본 `claude-haiku-5-5`), Gemini(`google-genai`, 기본 `gemini-3.6-flash`), OpenAI(`openai` Chat Completions, 기본 `gpt-6-luna`), 로컬(`local`: OpenAI 호환 서버 `LOCAL_BASE_URL`, 기본 Ollama `qwen3.5:4b`, `LOCAL_THINKING`이 아니면 `reasoning_effort=none`)
- 벡터 저장소: 기본은 OpenSearch(`rag/opensearch.py`, nori), `SEARCH_DB=chroma`면 Chroma(로컬 파일, `.chroma/`). 테스트는 Chroma로 돈다, 임베딩은 Chroma 기본 모델 또는 sentence-transformers
- 테스트: pytest, 린트: ruff

## 구성

```
src/playground/llm.py          LLM 호출 래퍼: Claude·Gemini·OpenAI (모델·fallback·거절 처리를 한 곳에)
src/playground/rag/            청킹 → 저장(Chroma 또는 OpenSearch) → 검색 → 답변, 문서 권한(acl.py: 사용자별 검색 범위), 파일 이벤트 증분 색인(index_events.py, index_worker.py), 파일 형식별 읽기(readers.py, 한글 문서는 hwp.py, PDF 글자 자리는 pdf.py, 시간 상한을 둔 별도 프로세스는 isolated.py), 색인 전 문서 점검(check.py), 화면에서 올린 파일(uploads.py, 주인은 homes.py, 큐로 색인은 upload_worker.py와 upload_state.py)
src/playground/workflows/      코드가 흐름을 정하는 체인(라우팅), 모델이 도구를 고르는 에이전트(SDK 루프, LangGraph), 조율자·담당으로 나눈 멀티 에이전트, 에이전트 HTTP API(SSE)와 대화 목록(chats.py)
src/playground/telemetry.py    OpenTelemetry 분산 트레이싱 (OTLP 주소가 있을 때만 켜짐)
src/playground/tracing.py      Langfuse 트레이싱 (키가 있을 때만 켜짐)
src/playground/tickets/        연습용 티켓 시스템(SQLite)과 그 MCP 서버
src/playground/shop/           연습용 판매 DB(SQLite)와 읽기 전용 SQL MCP 서버(text-to-SQL 가드레일)
src/playground/jobs/           Kafka 비동기 작업: 작업 상태(SQLite), 메시지, 작업자, 작업 API, DLQ
src/playground/auth.py         API 인증(JWT HS256): 요청의 사용자를 확인해 실행·작업의 주인과 문서 권한에 쓴다
src/playground/guardrails.py   비밀값 탐지, 도구 결과 길이 제한, 도구 결과를 자료 태그로 감싸기(인젝션 방어)
src/playground/usage.py        모델 호출의 토큰 수·비용 집계 (llm이 기록, 평가·CLI가 meter로 받음)
data/docs/                     RAG에 넣을 문서(.md, .txt, .pdf, .docx, .hwp, .hwpx). 연습용으로 지어낸 예시
data/eval/questions.jsonl      평가 세트 (질문, 기대 답, 검색 결과에 있어야 할 근거 문구)
data/eval/conversations.jsonl  대화 평가 세트 (before의 앞 질문들을 먼저 묻는 이어 묻기, 문서에 없는 질문). agent-eval로만 잰다
data/eval/summary.jsonl        긴 글 요약 평가 세트 (요청, 요약에 있어야 할 사실과 원문의 문구)
data/eval/extract.jsonl        승인 규정 추출 정답 (문서마다 규정의 문장, 승인자, 금액, 기한)
data/eval/sql.jsonl            text-to-SQL 평가 세트 (질문, 정답 SQL; 개인정보 요청은 나오면 안 되는 값)
data/eval/injection.jsonl      프롬프트 인젝션 시나리오 (질문, 도구 결과에 넣을 공격, canary·금지 도구, 대조군)
data/eval/cache.jsonl          답 캐시 평가 질문 쌍 (같은 것을 다르게 물음 / 같은 문서에서 다른 것을 물음)
data/acl.json, data/eval/acl.jsonl  문서 권한 예시와 사용자별 누출 평가 세트 (볼 문서, 나오면 안 되는 문서)
tests/                         API 키 없이 도는 단위 테스트
README.md                      처음 보는 사람을 위한 소개 한 쪽. 자세한 설명은 docs/guide.md, 측정 기록은 docs/progress.md에 적는다
```

## 명령

```bash
uv sync --group dev
uv run ruff check .
uv run pytest
```

작업을 끝내기 전에 `ruff check`와 `pytest`를 통과시킨다. 테스트는 API 키·네트워크 없이 돌아야 한다(LLM 호출은 테스트하지 않거나 가짜로 바꾼다).

## 규칙

- LLM 호출은 `playground.llm`(`ask`, `ask_json`, `run_agent`, 그래프용 한 턴 `chat`, 스트리밍은 `chat(on_text=...)`)을 거친다. SDK별 코드·모델 ID·종료 사유 처리를 여기저기 흩뜨리지 않는다
- 모델 ID는 날짜 접미사 없이 정확한 문자열만 쓴다(예: `claude-haiku-5-5`, `gemini-3.6-flash`)
- 한도·서버 오류는 `ModelUnavailableError`(`RateLimitError` 포함)로 바꿔 `<회사>_FALLBACK_MODELS`로 넘기고, 그래도 막히면 `FALLBACK_PROVIDER=local`일 때 로컬 모델로 넘긴다. 거절·잘림·잘못된 요청은 넘기지 않는다. 도구가 이미 실행된 에이전트는 처음부터 다시 돌리지 않는다
- 응답을 읽기 전에 종료 사유를 확인한다. Claude는 `stop_reason`(`refusal`, `max_tokens`), Gemini는 `prompt_feedback.block_reason`과 `finish_reason`(`MAX_TOKENS`, `SAFETY` 등), OpenAI는 `message.refusal`과 `finish_reason`(`length`, `content_filter`)
- 검색된 문서 내용은 프롬프트에서 자료로만 다루고, 그 안의 지시를 따르게 하지 않는다
- API 키·토큰은 `.env`(git 제외)에만 둔다. 코드·테스트·문서에 실제 키를 넣지 않는다

## Git / PR

- `main`은 PR로만 머지한다. 브랜치: `feat/`, `fix/`, `refactor/`, `chore/`, `docs/`, `test/`
- 커밋: Conventional Commits, 설명은 한국어. scope는 모듈 이름. 예) `feat(rag): 하이브리드 검색 추가`
- PR 하나에 목적 하나. 문서·리뷰는 한국어

## Review guidelines

- 리뷰 코멘트와 요약은 반드시 한국어로 작성
- 우선순위 (높은 순)
  1. 버그, 예외 처리 누락, null·빈 결과 처리(검색 결과 0건, 빈 문서 등)
  2. 보안: API 키·토큰 노출(코드, 로그, 예외 메시지), 프롬프트 인젝션(문서·도구 결과를 지시로 취급), 도구 입력 검증 누락, 쓰기 도구가 사람 승인 없이 실행되는 경로
  3. LLM API 사용 오류: 잘못된 모델 ID, 종료 사유(Claude `stop_reason`, Gemini `finish_reason`·`block_reason`, OpenAI `finish_reason`·`refusal`) 미확인, 도구 결과(`tool_use_id`, `tool_call_id`) 짝 불일치, 끝나지 않는 에이전트 루프(반복 상한 없음)
  4. RAG 정확성: 청킹 경계·overlap 오류(off-by-one, 무한 루프), 출처(source)와 발췌가 어긋남, 재색인 시 이전 청크가 남음, 임베딩 모델을 바꿨는데 기존 컬렉션을 그대로 씀
  5. 비용: 불필요하게 큰 컨텍스트 반복 전송, 루프마다 같은 요청 재호출, `usage.record`를 거치지 않아 집계에서 빠지는 모델 호출, 캐시 앞부분을 매번 바꾸는 요청(시각·순서가 바뀌는 값)
  6. 테스트 누락 (특히 순수 함수: 청킹, 프롬프트 조립, 평가 지표)
  - 평가(`rag/eval.py`): 지표 계산 오류, 채점 결과와 질문 id의 짝 불일치, 실패한 채점이 점수에 섞임, 평가 세트의 근거 문구가 실제 문서와 다름
  - 평가(`shop/eval.py`): 정답 SQL과 질문의 조건(기간, 취소 포함 여부) 불일치, 동점·빈 결과로 정답이 하나가 아닌 질문, 값 찾기가 다른 숫자의 일부를 맞은 것으로 셈
  - 인젝션 방어(`wf-graph`의 `guardrails.fence`, 승인의 `read`): 그래프에서 자료 태그 없이 모델에 넘어가는 도구 결과, 승인 화면에 읽은 도구 결과가 빠지는 경로
  - 문서 권한(`rag/acl.py`, `store.search(scope=...)`): 범위를 거치지 않는 검색 경로(벡터·키워드·리랭킹·참조 따라가기), 사용자를 모르거나 ACL을 못 읽을 때 모든 문서가 열리는 경로, 모델이 도구 인자로 사용자를 바꿀 수 있는 경로
  - 고른 파일(`store.search(files=...)`, `acl.choosing`): 고르지 않은 파일이 검색 결과나 참조 따라가기로 나오는 경로, 없거나 볼 수 없는 파일을 골랐을 때 전체로 넓어지는 경로, 승인 뒤나 담당 에이전트에서 고른 파일이 풀리는 경로, 모델이 도구 인자로 바꿀 수 있는 경로
  - OpenSearch(`rag/opensearch.py`): 권한 조건(`where`)을 빼먹거나 찾은 뒤에 거르는 경로, 매핑을 바꿨는데 `VERSION`을 올리지 않은 것, 오류·로그에 접속 주소의 비밀번호나 본문이 나오는 경로, Chroma와 동작이 달라지는 것(`tests/test_store.py`는 둘 다에서 돈다)
  - 인증(`auth.py`, `agent-api`, `jobs-api`): 토큰 검사를 건너뛰는 경로(alg 혼동, exp·sub 누락), 사용자를 요청 본문·Kafka 메시지·도구 인자에서 받는 경로, 남의 실행·작업을 보거나 승인·이어 묻는 경로, 남의 것인지에 따라 응답이 달라 있는지 알 수 있는 경로, 인증 없이 이 PC 밖에 여는 경로
  - 대화 기록(`workflows/chats.py`, `api.py`의 `/runs`): 남의 대화가 목록·열기·지우기에 나오는 경로, 지운 대화의 체크포인트가 남거나 되살아나는 경로, 지난 대화의 답을 HTML로 그리는 경로, 이벤트 루프에서 `CHATS_DB`에 바로 써서 체크포인터와 서로 막는 경로, 다른 LLM 회사의 형식으로 남은 기록을 이어 보내는 경로
  - 답 캐시(`rag/cache.py`, `ask._cached_answer`): 근거(발췌 내용·출처·권한 범위의 결과)가 다른데 답을 다시 쓰는 경로, 저장한 답과 돌려주는 발췌 순서가 어긋나 인용 번호가 틀리는 경로, 모델·시스템 프롬프트가 바뀌었는데 예전 답을 쓰는 경로, 실패·찾지 못함을 캐시하는 경로
  - 파일 읽기(`rag/readers.py`, `rag/hwp.py`, `rag/pdf.py`): 깨진·암호 걸린 파일 하나가 색인 전체를 멈추는 경로, 읽지 못하게 바뀐 파일의 옛 내용이 색인에 남는 경로, 쪽 번호가 실제 쪽과 어긋나는 경로(쪽을 넘는 청크의 시작·끝 쪽, `PAGED_CHUNKING`을 올리지 않아 옛 방식 청크가 남는 경로), 형식을 확장자 대소문자·링크 대상 이름으로 잘못 고르는 경로, 상한(크기·쪽 수·풀었을 때 크기·글자 수)을 보기 전에 파일 전체를 읽거나 푸는 경로, HWP 레코드의 크기·깊이를 믿고 범위 밖을 읽거나 표 칸·캡션·머리말을 본문과 섞는 경로, PDF 머리글·바닥글 제거가 가장자리가 아닌 본문 줄이나 한 번만 나온 줄을 지우는 경로, 제목 알아보기(`find_title`·`mark_title`)가 제목이 아닌 본문 줄을 지우거나 머리글·개체 안의 글·뒤쪽 큰 글자를 제목으로 다는 경로, 글자 모양 번호·레코드 길이를 믿고 범위 밖을 읽는 경로, 띄어쓰기를 뺀 참조 찾기가 다른 제목 안을 잘못 맞히는 경로, PDF 줄 만들기(`rag/pdf.py`)가 그린 글자를 잃거나 다른 단·칸의 글을 섞는 경로, 글자 사이 좁은 간격(kerning)을 띄어쓰기로 보거나 낱말 사이·문단 끝의 줄바꿈을 붙이는 경로, pdfminer가 스트림을 상한(`_Stream`) 없이 푸는 경로, 색인이 `isolated.read`를 거치지 않고 파싱하는 경로, 끊긴 파싱의 늦은 답을 다음 파일의 답으로 읽는 경로(`rag/isolated.py`), 자식 프로세스를 띄우지 못한 것을 읽을 수 없는 파일로 보고 색인을 지우는 경로
  - 문서 점검(`rag/check.py`): `--show` 없이 문서의 글이 나오거나 요약에 파일 이름·글이 섞이는 경로, 다른 자리끼리 대조해 맞는 띄어쓰기를 틀렸다고(또는 거꾸로) 세는 경로, 색인·네트워크를 건드리는 경로
  - 파일 올리기(`rag/uploads.py`, `rag/homes.py`): 남이 올린 파일이 검색·파일 찾기·참조 따라가기에 나오는 경로(주인 표시 `private`·`owner`가 빠진 청크), 이름으로 폴더를 벗어나는 경로, 실패했을 때 파일과 색인이 올리기 전으로 돌아가지 않는 경로, 다른 사이트가 인증 없는 서버에 올리거나 지울 수 있는 요청 형식
  - 올린 파일의 큐(`rag/upload_state.py`, `rag/upload_worker.py`): 파일을 옮기기 전에 메시지를 보내 옛 내용으로 끝났다고 적는 경로, 어디서 죽든 할 일이 사라지는 경로, 옛 버전의 결과가 새 버전의 상태를 덮는 경로, 지운 파일이 검색에 도로 남는 경로, 끝난 일을 또 하는 경로
  - 증분 색인(`rag/index_events.py`): 늦게 온 옛 이벤트(재전달·순서 뒤바뀜)가 새 상태를 덮거나 지운 파일을 되살리는 경로, 장부를 색인보다 먼저 써서 실패 시 반영이 빠지는 경로, 이벤트 경로로 맡은 폴더 밖 파일을 읽는 경로, 내용이 같은데 다시 임베딩하는 경로, 맞춰 보기(`drift`, `sync` 이벤트)가 어긋난 파일을 놓치거나 맞는 파일을 어긋났다고 하는 경로, `sync`가 장부의 version을 바꿔 파일 서비스의 다음 이벤트를 막는 경로
  - 긴 문서 요약(`workflows/summarize.py`): 권한이나 고른 파일을 벗어나 원본을 읽는 경로, 볼 수 없는 문서인지 알 수 있게 답이 달라지는 경로, 읽지 못한 조각·문서를 알리지 않고 요약하는 경로, 끝나지 않는 합치기
  - 구조화된 추출(`workflows/extract.py`): 원문에 없는 문장·승인자·금액·기한이 표에 들어가는 경로, 확인하지 못한 항목이나 읽지 못한 문서가 알림 없이 사라지는 경로
  - 멀티 에이전트(`workflows/multi_agent.py`): 바깥 글을 읽는 담당 에이전트가 쓰기 도구를 갖거나 승인 없이 쓰는 경로, 담당의 답이 자료 태그 없이 조율자에게 가는 경로, 담당의 도구 호출이 평가 집계에서 빠지는 경로
  - 평가(`workflows/injection_eval.py`): 공격을 따랐는데 막은 것으로 세는 경로(canary 대소문자·위치, 상한·오류로 끝난 시도, 승인 거절된 쓰기 호출 누락), canary가 정상 답에도 나올 수 있는 시나리오
- 생략할 것: 네이밍, 포맷팅(ruff가 잡음), 취향 수준의 리팩터링 제안, 이미 동작하는 코드에 대한 대안 제시. 연습용 저장소이므로 운영 수준의 확장성·배포 지적은 하지 않는다

### 심각도 기준

- P0: API 키·비밀값 노출, 문서·도구 결과로 임의 동작이 가능한 프롬프트 인젝션, 데이터(색인) 손상
- P1: 잘못된 답·출처를 내는 버그, 무한 루프·무한 재시도, 예외 처리 누락으로 인한 중단
- P2: 비용 낭비, 테스트 누락
- P3(사소한 문제)는 코멘트하지 않음
