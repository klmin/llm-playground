# llm-playground

RAG와 AI 워크플로를 프레임워크 없이 직접 만들어 보는 연습 저장소.
작업·리뷰 규칙은 [AGENTS.md](AGENTS.md)를 본다.

| 명령 | 하는 일 | 코드 |
|---|---|---|
| `rag-ingest` | 문서를 청크로 쪼개 벡터 DB(Chroma)에 저장 | `src/playground/rag/ingest.py` |
| `rag-ask` | 질문과 가까운 청크를 찾아 그 내용만 근거로 답 | `src/playground/rag/ask.py` |
| `wf-chain` | 요청을 분류해서 갈래별로 처리 (코드가 흐름을 정함) | `src/playground/workflows/chain.py` |
| `wf-agent` | 모델이 검색 도구를 필요한 만큼 불러 답 (에이전트) | `src/playground/workflows/agent.py` |

## 준비

1. Python 3.12와 uv 설치

   ```powershell
   winget install Python.Python.3.12
   winget install astral-sh.uv
   ```

2. 의존성 설치

   ```powershell
   uv sync --group dev
   ```

3. LLM 키: `.env.example`을 `.env`로 복사하고 `LLM_PROVIDER`로 쓸 모델 회사를 고른다.

   | `LLM_PROVIDER` | 키 | 비용 |
   |---|---|---|
   | `gemini` | [AI Studio](https://aistudio.google.com/apikey)에서 발급해 `GEMINI_API_KEY`에 | 무료 등급(호출 제한, 입력이 학습에 쓰일 수 있음) |
   | `claude` (기본) | `ant auth login`으로 로그인하거나 Console에서 발급해 `ANTHROPIC_API_KEY`에 | 선불 크레딧 |

   나머지 코드는 `playground.llm`의 `ask` / `ask_json` / `run_agent`만 부르므로 이 값만 바꾸면 된다.

4. (한국어 문서라면 권장) 다국어 임베딩 모델 사용

   ```powershell
   uv sync --group dev --extra local-embed
   ```

   `.env`에 `EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`를 넣는다. 기본 모델은 영어 위주라 한국어 검색 품질이 떨어진다.

## 실행

```powershell
uv run rag-ingest                                  # data/docs 의 문서를 색인
uv run rag-ask "연차는 며칠이야?"
uv run wf-chain "회의록: 민수는 금요일까지 견적서 보내기로 함. 할 일만 뽑아줘"
uv run wf-agent "연차랑 병가 규정을 비교해줘"
```

`data/docs`에 `.md`나 `.txt`를 넣고 `rag-ingest`를 다시 돌리면 내 문서로 바뀐다. 임베딩 모델을 바꿨다면 `.chroma` 폴더를 지우고 다시 색인한다.

## 흐름

```
RAG       문서 → 청킹 → 임베딩 → Chroma 저장
          질문 → 임베딩 → 가까운 청크 k개 → 프롬프트에 넣어 답
체인      요청 → [분류: low effort, JSON 출력] → question / summary / todo 갈래로
에이전트  질문 → 모델이 search_docs를 몇 번 부를지 스스로 정함 → 답 (반복 상한 6회)
```

## 다음에 해 볼 실험

- `rag-ask` 와 `wf-agent` 에 여러 주제가 섞인 질문을 던져 답 차이 보기
- 청크 크기·overlap(`chunking.py`)을 바꿔 가며 같은 질문의 결과 비교
- BM25 키워드 검색을 더해 하이브리드 검색 만들기, 검색 결과를 리랭킹하기
- 질문 20개와 기대 답으로 평가 세트를 만들어 바꾼 게 실제로 나아졌는지 재기
- PDF 읽기(`pypdf`) 추가

## 테스트

```powershell
uv run ruff check .
uv run pytest
```

테스트는 API 키 없이 돈다. PR을 열면 CI와 Codex 리뷰가 자동으로 돈다.
