# llm-playground

사내 문서에 묻고 답하는 RAG·에이전트 서비스를 직접 만들며 익히는 저장소.
모델을 부르는 데서 그치지 않고 **문서 권한, 비동기 처리, 장애 복구, 평가**까지 백엔드로 만들었다.
검색과 도구 호출 루프는 프레임워크 없이 짰고, 승인과 이어 묻기가 필요한 에이전트는 LangGraph로 만들었다.

| 근거 문서와 함께 답한다 | 쓰기 전에는 사람에게 묻는다 |
|---|---|
| ![숙박비 한도와 신청 기한을 묻자 출처와 함께 답하는 화면](docs/images/chat-answer.png) | ![티켓 상태를 바꾸기 전에 승인과 거절을 묻는 화면](docs/images/chat-approval.png) |

내 PC의 작은 모델(`qwen3.5:4b`)로 찍은 화면이다. 문서는 모두 지어낸 예시다.

## 구조

```mermaid
flowchart TB
    user([사용자])
    user -->|질문과 승인| api[agent-api]
    user -->|오래 걸리는 작업| jobs[jobs-api]
    api -->|올린 파일| kafka[[Kafka]]
    jobs --> kafka
    kafka --> worker[jobs-worker]
    kafka --> indexer[색인 작업자]
    api --> agent[LangGraph 에이전트]
    worker --> agent
    agent -->|MCP| tools[티켓, 판매 DB]
    agent --> llm[Claude, OpenAI, Gemini, 로컬]
    agent -->|사용자 권한 안에서| search[(OpenSearch)]
    indexer --> search
```

## 재 보고 고친 것

| 문제 | 한 일 | 전 | 후 |
|---|---|---|---|
| 비슷한 규정이 많으면 엉뚱한 문서를 읽는다 | 후보를 리랭킹 | 답 점수 88~93% | **96~100%** |
| 문서에 없는 것을 상식으로 채워 답한다 | 근거로만 답하는 규칙을 에이전트들이 함께 쓴다 | 54번 중 15번 깎임 | **0번** |
| 긴 문서의 요약에서 내용이 빠진다 | 검색 대신 전체를 읽는다 | 사실의 68% | **96%** |
| 표로 뽑은 승인 규정에 틀린 항목이 섞인다 | 코드가 원문과 견주고 틀린 것만 다시 묻는다 | 틀린 항목 30개 | **1개** |
| 청크가 2만 개면 키워드 검색이 느리다 | OpenSearch로 옮긴다 | 약 2초 | **3~8ms** |

앞의 셋은 `gpt-6-luna`, 승인 규정은 `qwen3.5:4b`의 답이다. 리랭킹은 두 번 잰 범위다. 직접 만든 작은 평가 세트(문항 5~37개)라 다른 문서에서는 다를 수 있다. 조건과 한계, 효과가 없던 실험은 [측정 기록](docs/progress.md)에 있다.

## 설계에서 고른 것

- **권한은 검색할 때 건다.** 찾은 뒤에 거르면 결과가 모자라고 새기 쉽다. 사용자는 JWT에서만 알아내고 모델이 바꿀 수 없다. 볼 수 없는 문서가 하나라도 검색되면 CI가 실패한다. ([문서 권한](docs/guide.md#문서-권한-acl))
- **파일을 올리면 할 일을 먼저 적고 Kafka로 보낸다(아웃박스).** 어디서 멈춰도 이어서 끝나고, 메시지가 두 번 오거나 순서가 바뀌어도 결과가 같다. ([파일 올리기](docs/guide.md#화면에서-파일-올리기))
- **계속 실패하는 메시지는 DLQ로 옮긴다.** 하나 때문에 뒤의 작업이 막히지 않고, 고친 뒤 다시 넣는다. ([DLQ](docs/guide.md#dlq-처리에-계속-실패하는-메시지))
- **모델이 읽은 글은 지시가 아니라 자료로 다룬다.** 도구 결과를 태그로 감싸고, 데이터를 바꾸는 도구는 사람이 승인해야 실행된다. ([인젝션 평가](docs/guide.md#프롬프트-인젝션-평가-injection-eval))
- **모델 회사는 설정으로 바꾼다.** 호출을 한 모듈에 모아 한도나 장애 때 다른 모델로 넘기고 토큰과 비용을 센다. ([모델 폴백](docs/guide.md#모델-폴백))

## 실행

API 키와 Docker 없이 내 PC에서 돌린다. [uv](https://docs.astral.sh/uv/)와 [Ollama](https://ollama.com/)가 필요하고, 처음에는 모델을 받느라 몇 GB를 내려받는다.

1. 저장소의 `.env` 파일에 아래를 적는다.

   ```ini
   LLM_PROVIDER=local
   SEARCH_DB=chroma
   EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
   ```

2. 모델을 받고, 예시 문서를 색인하고, 서버를 띄운다.

   ```bash
   ollama pull qwen3.5:4b
   uv sync --extra local-embed
   uv run rag-ingest
   uv run agent-api
   ```

3. 브라우저에서 http://127.0.0.1:8000 을 연다.

Ollama 서버는 `OLLAMA_CONTEXT_LENGTH=16384`로 띄운다. 기본값이 작으면 문서가 알림 없이 잘릴 수 있다. GPU가 없으면 답 하나에 1분쯤 걸리고, 이 크기의 모델은 가끔 문서를 찾지 않고 지어내서 답한다(질문 3개를 13번 물어 1번). 답의 품질을 보려면 클라우드 모델을 쓴다.

OpenSearch와 Kafka까지 쓰는 기본 구성, 다른 모델 회사, 나머지 명령은 [사용 설명서](docs/guide.md)에 있다.

## 더 보기

- [사용 설명서](docs/guide.md): 설치, 명령, 화면, API, 평가 방법
- [측정 기록](docs/progress.md): 무엇을 왜 바꿨고 점수가 어떻게 달라졌는지
- [AGENTS.md](AGENTS.md): AI 코딩 도구와 함께 만들며 정한 작업·리뷰 규칙

테스트는 API 키 없이 돈다: `uv run pytest`

라이선스는 [MIT](LICENSE)다.
