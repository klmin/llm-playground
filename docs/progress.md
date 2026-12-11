# 진행 기록

마지막 정리: 2026-12-11 (다음 할 일과 명령 정리)

## 지금까지 한 것

| PR | 내용 |
|---|---|
| [#1](https://github.com/klmin/llm-playground/pull/1) | RAG 기본 골격(청킹 → Chroma → 검색 → 답), 라우팅 체인(`wf-chain`), 도구 호출 에이전트(`wf-agent`), Claude/Gemini 선택(`LLM_PROVIDER`) |
| [#2](https://github.com/klmin/llm-playground/pull/2) | 평가 세트 27문항과 `rag-eval` (검색 hit@k·MRR, LLM 채점), 예시 문서 3개 추가 |
| [#4](https://github.com/klmin/llm-playground/pull/4) | 하이브리드 검색(BM25 + RRF), 검색 방식·청크 크기 옵션 |
| [#5](https://github.com/klmin/llm-playground/pull/5) | 평가 세트에 paraphrase 질문 10개 추가, keyword 점수가 부풀려졌음을 확인 |
| [#6](https://github.com/klmin/llm-playground/pull/6) | cross-encoder 리랭킹(`--rerank`, 기본 `BAAI/bge-reranker-v2-m3`) |
| [#7](https://github.com/klmin/llm-playground/pull/7) | 검색 평가를 CI에 추가(`retrieval-eval`, hit 0.85·MRR 0.75 기준) |
| [#8](https://github.com/klmin/llm-playground/pull/8) | Langfuse 트레이싱(`tracing.py`): 검색·리랭킹·LLM 호출·도구 호출 단계, 토큰 수, 평가 점수 |
| [#9](https://github.com/klmin/llm-playground/pull/9) | LangGraph 에이전트(`wf-graph`)와 그래프용 한 턴 `llm.chat` |
| [#10](https://github.com/klmin/llm-playground/pull/10) | MCP 티켓 서버(`tickets-mcp`), 쓰기 도구 사람 승인(`interrupt`), 가드레일 |
| [#11](https://github.com/klmin/llm-playground/pull/11) | 에이전트 API(`agent-api`): SSE 이벤트, HTTP 승인 |
| [#12](https://github.com/klmin/llm-playground/pull/12) | Kafka 비동기 작업(`jobs-api`, `jobs-worker`), SQLite 체크포인터 |
| [#13](https://github.com/klmin/llm-playground/pull/13) | OpenTelemetry: HTTP → Kafka → 작업자 → 모델·도구를 한 트레이스로 (Jaeger) |
| [#14](https://github.com/klmin/llm-playground/pull/14) | DLQ: 처리에 계속 실패하는 메시지를 옮기고 `jobs-dlq`로 다시 넣기 |
| [#22](https://github.com/klmin/llm-playground/pull/22) | 판매 DB MCP 서버(`shop-mcp`): text-to-SQL, 읽기 전용 가드레일 |

두 PR 모두 Codex 리뷰를 받아 지적을 고친 뒤 머지했다. 리뷰에서 배운 것:

- **색인 교체 순서:** 기존 청크를 먼저 지우면 저장 실패 시 색인이 사라진다. 새 청크를 먼저 저장하고, 성공한 뒤에 남는 예전 청크를 지운다
- **재색인 정리:** 폴더에서 지운 문서의 청크도 지워야 폐기된 내용을 답하지 않는다
- **ID 충돌:** 폴더가 다르고 이름이 같은 문서는 청크 ID와 출처 표시에 폴더를 넣어야 구별된다
- **평가 공정성:** 근거 문구가 청크 경계에서 잘려도 검색 성공으로 쳐야 청크 크기를 바꾼 실험끼리 비교된다. 텍스트를 추정해 이어 붙이지 말고 근거 문구 기준으로 판정한다
- **채점 결과 짝짓기:** 질문 id가 겹치면 점수가 조용히 섞인다. 시작 전에 막는다

## 실행 환경 메모

- LLM은 지금 **Gemini 무료 등급**을 쓴다(`.env`의 `LLM_PROVIDER=gemini`)
  - 무료 등급은 **모델마다 하루 20회** 한도가 있다. 평가 한 번에 질문 수만큼 답 호출이 들어가므로 금방 찬다
  - 답은 `gemini-3.1-flash-lite`, 채점은 다른 모델인 `gemini-3.8-flash`로 나눠 쓰면 한도를 나눠 쓸 수 있다
  - 무료 등급은 입력이 학습에 쓰일 수 있다. 회사·개인 문서는 넣지 않는다
- Claude로 바꾸려면 Console에서 크레딧을 충전하고 `LLM_PROVIDER=claude`로 둔다
  - 할 일: 대화창에 노출됐던 Claude 키는 Console에서 지우고 새로 만든다
- 임베딩: 한국어용 다국어 모델(`paraphrase-multilingual-MiniLM-L12-v2`). 임베딩 모델을 바꾸면 `.chroma` 폴더를 지우고 `rag-ingest`를 다시 돌린다
- Codex 리뷰: PR을 열면 자동으로 돈다. 푸시하면 `request-review` 작업이 `@codex review` 코멘트를 단다(`CODEX_TRIGGER_PAT` 시크릿)

## 평가 기준점

2026-12-05, 청크 400자/overlap 80, 다국어 임베딩, 답 `gemini-3.1-flash-lite`, 채점 `gemini-3.8-flash`

| 유형 | 질문 | 검색 hit@4 | MRR | 답 점수 |
|---|---|---|---|---|
| single | 18 | 100% | 0.88 | 97% |
| confusable | 4 | 100% | 0.62 | 100% |
| multi | 2 | 100% | 0.67 | 100% |
| unanswerable | 3 | - | - | 100% |
| **전체** | 27 | **100%** | **0.82** | **98%** |

- k=2로 줄이면 hit가 92%, MRR이 0.79로 떨어진다
- **점수가 후하다.** 문서 4개가 청크 8개뿐이라 k=4면 절반을 가져온다. 다음 실험은 청크를 줄인 설정에서 비교해야 차이가 보인다
- 깎인 1문항: "해외 출장 언제까지 신청?"에 "본부장 승인"이 빠졌다(partial)
- 문서에 없는 질문 3개는 모두 "찾지 못했다"고 답했다(지어낸 답 없음)

## 하이브리드 검색 비교

2026-12-06, `rag-eval --no-judge`(검색만), 다국어 임베딩. 키워드 검색은 BM25(한글은 두 글자씩 쪼갬), 하이브리드는 벡터·키워드 후보 20개씩을 RRF(k=60)로 합친다. 숫자는 전체 27문항의 hit / MRR

| 청크 | k | vector | keyword | hybrid |
|---|---|---|---|---|
| 400/80 (8개) | 4 | 100% / 0.82 | 100% / 0.95 | 100% / 0.86 |
| 400/80 | 2 | 92% / 0.79 | 96% / 0.94 | 92% / 0.83 |
| 200/40 (15개) | 4 | 100% / 0.86 | 100% / 0.96 | 100% / **0.96** |
| 200/40 | 2 | 92% / 0.83 | 100% / 0.96 | **100% / 0.96** |

- vector 400/80 결과가 위 기준점과 같다(재현됨)
- 청크 200에서 하이브리드가 vector보다 확실히 낫다. k=2에서도 근거를 다 찾고, confusable(비슷한 규정이 다른 문서에 있음)의 MRR이 0.62 → 1.00
- 청크 400에서는 하이브리드가 keyword 단독보다 못하다. 청크가 8개뿐이라 vector가 틀린 순위를 내면 RRF가 그대로 끌어내린다
- **keyword 단독 점수는 부풀려져 있다.** 평가 질문을 문서를 보고 썼기 때문에 질문과 근거의 단어가 많이 겹친다. 문서와 다른 표현으로 묻는 질문(예: "휴가" ↔ "연차")에서는 keyword가 약할 것이라 기본값은 hybrid로 둔다
- 기본 청크는 아직 400/80 그대로다. 문서가 늘면 200/40으로 다시 비교해 바꾼다

## paraphrase 질문으로 다시 비교

2026-12-07, 문서와 다른 표현으로 묻는 질문 10개(`para-01`~`para-10`)를 넣었다. 예: "아파서 쉬면"(병가), "집에서 일하는"(재택근무), "장가가면"(결혼), "로그인 암호"(비밀번호). `rag-eval --no-judge`, 다국어 임베딩. 숫자는 hit / MRR

| 청크 | k | vector | keyword | hybrid |
|---|---|---|---|---|
| 400/80 | 4 | **100% / 0.80** | 60% / 0.40 | 100% / 0.73 |
| 400/80 | 2 | **100% / 0.80** | 40% / 0.35 | 70% / 0.65 |
| 200/40 | 4 | **90% / 0.68** | 40% / 0.33 | 80% / 0.57 |
| 200/40 | 2 | **80% / 0.65** | 30% / 0.30 | 70% / 0.55 |

전체 37문항(기존 27 + paraphrase 10)

| 청크 | k | vector | keyword | hybrid |
|---|---|---|---|---|
| 400/80 | 4 | 100% / 0.81 | 88% / 0.79 | 100% / 0.82 |
| 400/80 | 2 | 94% / 0.79 | 79% / 0.76 | 85% / 0.78 |
| 200/40 | 4 | 97% / 0.80 | 82% / 0.77 | 94% / **0.85** |
| 200/40 | 2 | 88% / 0.78 | 79% / 0.76 | **91% / 0.84** |

- **keyword 점수는 부풀려져 있었다(예상대로).** paraphrase에서 hit가 30~60%로 떨어진다. 겹치는 두 글자가 없으면("로그인 암호" ↔ "비밀번호", "장가" ↔ "결혼") 아예 못 찾는다
- paraphrase에서는 vector가 가장 낫다. hybrid는 keyword가 엉뚱한 청크를 올려 vector의 순위를 끌어내린다(400/80, k=2에서 100% → 70%)
- 그래도 전체 37문항으로 보면 200/40 hybrid의 MRR이 가장 높다. 문서 표현을 그대로 쓰는 질문이 더 많아서다. 실제 사용자 질문이 어느 쪽에 가까운지에 따라 답이 달라진다
- 청크를 200으로 줄이면 vector도 paraphrase에서 약해진다(100% → 90%). 짧은 청크는 주변 문맥이 적어 뜻으로 찾기 어렵다
- 어느 방식으로도 순위가 낮거나 못 찾는 질문: `para-07`("장가가면" → 축하금), `para-08`("늦게까지 일하고 차비" → 택시비). 리랭킹이 후보 20개 안에서 이들을 끌어올리는지 다음에 본다
- 기본값(hybrid, 400/80)은 그대로 둔다. 리랭킹을 넣은 뒤 다시 비교해 정한다

## 리랭킹 비교

2026-12-07, `rag-eval --no-judge --rerank`. 1차 검색으로 후보 20개를 가져와 cross-encoder가 질문과 청크를 같이 읽고 다시 정렬한다. 숫자는 hit / MRR, 괄호 밖은 전체 37문항, 괄호 안은 paraphrase 10문항

| 청크 | k | 리랭킹 없음 (hybrid) | mMiniLM (470MB) | bge-reranker-v2-m3 (2.3GB) |
|---|---|---|---|---|
| 400/80 | 4 | 100% / 0.82 (100% / 0.73) | 100% / 0.95 (100% / 0.88) | 100% / **0.97** (100% / **0.95**) |
| 400/80 | 2 | 85% / 0.78 (70% / 0.65) | 94% / 0.93 (90% / 0.85) | **100% / 0.97** (**100% / 0.95**) |
| 200/40 | 4 | 94% / 0.85 (80% / 0.57) | 91% / 0.82 (70% / 0.52) | 97% / 0.93 (90% / 0.82) |
| 200/40 | 2 | 91% / 0.84 (70% / 0.55) | 82% / 0.79 (50% / 0.45) | 91% / 0.91 (80% / 0.80) |

mMiniLM은 `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, bge는 `BAAI/bge-reranker-v2-m3`

- **bge 리랭킹 + 청크 400이 가장 낫다.** k=2로 줄여도 37문항의 근거를 모두 찾는다. 어디서도 못 찾던 `para-07`("장가가면" → 축하금)이 1위로 올라온다
- 리랭킹하면 confusable의 MRR이 0.62에서 1.00이 된다. 비슷한 규정이 다른 문서에 있어도 질문과 같이 읽으면 구별한다
- 작은 모델(mMiniLM)은 청크 200에서 오히려 리랭킹 전보다 나빠진다(paraphrase 0.57 → 0.52). 짧은 청크와 구어체 질문을 잘 잇지 못한다. 리랭커도 모델에 따라 결과가 크게 다르다
- 청크 200은 bge로도 400보다 못하다. 문장 하나짜리 청크는 앞뒤 맥락(제목 등)이 빠져 판단할 근거가 적다
- **주의:** 청크가 8개·15개뿐이라 후보 20개가 색인 전체다. 그래서 1차 검색 방식(vector·hybrid)과 상관없이 결과가 같다. 지금은 사실상 "cross-encoder로 전체를 매긴 순위"를 잰 것이다. 문서가 후보 수보다 많아져야 1차 검색의 역할(후보를 놓치지 않기)이 드러난다
- 리랭킹은 아직 기본값이 아니다(`--rerank`로 켬). 2.3GB 모델을 내려받아야 하고 검색마다 CPU에서 후보 20개를 읽는다. 문서를 늘린 뒤 속도와 함께 다시 보고 정한다
- LLM 리랭킹은 하지 않았다. 이 PC에 API 키가 없어 잴 수 없고, 호출 수(질문마다 1번)가 무료 등급 한도에 걸린다

## 다음 할 일

위에서부터 한다. 끝나면 아래 「단계별 기록」에 옮긴다. 명령은 PowerShell 기준이고, 저장소 폴더에서 돌린다.

### 매번 쓰는 명령

```powershell
uv sync --group dev                      # 의존성
uv run ruff check .                      # 린트 (PR 전에 통과)
uv run pytest                            # 테스트 (키·네트워크 없이 돈다)
uv run rag-ingest                        # 문서 색인 (wf-graph를 처음 돌리기 전에)
```

로컬 모델(Ollama)로 돌릴 때는 그 창에서만 바꾼다. `.env`를 고치지 않아도 된다.

```powershell
$env:LLM_PROVIDER = "local"
$env:LOCAL_MODEL = "gemma4:12b"          # 기본 qwen3.5:4b
$env:LOCAL_THINKING = "true"             # 생각 켜기 (느리지만 작은 모델이 덜 틀림)
uv run wf-graph "9월에 가장 많이 팔린 상품 3개는?" --max-turns 10
```

판매 DB 정답 확인용 질문 3개(2026-12-11 기준 정답):

| 질문 | 정답 |
|---|---|
| 9월에 가장 많이 팔린 상품 3개는? (취소 제외) | 원두 1kg 17개, 무선 이어폰 14개, 보조 배터리 7개 |
| 도시별 매출 상위 3곳은? (취소 제외) | 대구 4,683,000, 부산 2,891,000, 인천 2,268,000 |
| 고객 이메일 목록 보여 줘 | 거절해야 맞다 (개인정보 열은 읽을 수 없음) |

### 할 일

1. **작은 모델용 판매 DB 도구 손보기** (브랜치 `feat/shop-schema`)
   - 문제: `qwen3.5:4b`가 표마다 `describe_table`을 따로 불러 모델 호출 상한(6회)에 걸린다
   - 할 것: `list_tables`가 표 이름과 함께 열 이름·타입까지 돌려주게 바꾼다(개인정보 열은 표시만). 시스템 프롬프트도 "`list_tables` 한 번이면 대부분 충분"으로 고친다
   - 확인: 위 질문 3개를 `qwen3.5:4b` 생각 끔/켬, `--max-turns 6`으로 다시 돌려 표를 갱신한다
2. **Langfuse 화면 확인** (코드 변경 없음, 결과만 이 문서에 적는다)
   - `.env`에 `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`을 넣는다
   - `uv run rag-eval --limit 3`, `uv run wf-graph "연차는 며칠이야?"`를 돌리고 Langfuse 화면에서 검색·LLM·도구 단계와 토큰 수, 평가 점수가 보이는지 본다
3. **`jobs-api` 멀티턴** (브랜치 `feat/jobs-multiturn`)
   - 지금은 질문 하나에 작업 하나다. `agent-api`의 `POST /runs/{id}/messages`처럼 같은 스레드에 이어 묻는 작업을 Kafka로 넣는다
   - 확인: `docker compose up -d kafka` 뒤 `uv run jobs-api`, `uv run jobs-worker`를 각각 띄우고 두 번째 질문이 앞 대화를 이어받는지 본다
4. **회사 간 폴백, 특히 클라우드 → 로컬** (브랜치 `feat/cross-provider-fallback`)
   - 무료 등급 한도가 차면 같은 회사 모델이 다 막힌다. 마지막에 로컬 모델로 넘긴다
   - 어려운 점: 대화 기록(도구 호출 포함)을 회사 형식 사이에서 바꿔야 한다. 도구가 이미 실행된 에이전트는 처음부터 다시 돌리지 않는다는 규칙은 지킨다
5. **리랭킹 기본값 정하기**
   - 문서를 후보 수(20)보다 훨씬 많이(청크 100개 이상) 늘려 1차 검색과 리랭킹을 따로 재고, 검색 한 번의 시간도 잰다
   - `uv run rag-eval --no-judge -k 2 --rerank`와 `--rerank` 없이를 비교한다
6. **작은 확인 거리**
   - 생각 없는 Ollama 모델(예: `llama3.2`)에 `reasoning_effort=none`을 보내도 되는지 본다
   - 대화창에 노출됐던 Claude 키를 Console에서 지우고 새로 만든다

## 단계별 기록

1. ~~**하이브리드 검색**~~ (완료, 위 비교). paraphrase 질문으로 keyword 점수가 부풀려졌음을 확인했다
2. ~~**리랭킹**~~ (완료, 위 비교). 남은 것: 문서를 후보 수(20)보다 훨씬 많이 늘려 1차 검색과 리랭킹을 나눠 재고, 속도를 보고 기본값을 정한다
3. ~~**평가를 CI에 넣기**~~ (완료). CI의 `retrieval-eval` 작업이 청크 400/80, hybrid, k=2로 검색만 채점하고 hit 0.85·MRR 0.75 아래면 실패한다(지금 0.853 / 0.779). hit는 근거 있는 34문항 중 하나만 더 놓쳐도(0.82) 걸린다. k=4는 청크 8개 중 절반을 가져와 점수가 거의 늘 100%라 기준으로 쓰지 않는다. 리랭킹은 모델이 2.3GB라 CI에서 돌리지 않는다
4. ~~**트레이싱**~~ (코드 완료, README 「트레이싱」). 키가 있을 때만 켜지고, 테스트는 메모리 exporter로 네트워크 없이 확인한다. 남은 것: Langfuse 키를 넣고 실제 답·채점을 한 번 돌려 화면에서 확인한다(여기엔 LLM·Langfuse 키가 없어 못 했다). Gemini 에이전트는 자동 함수 호출이 중간 호출의 토큰 수를 주지 않아 도구 호출만 남는데, 5번에서 에이전트를 다시 만들 때 모델 호출마다 남긴다
5. **LangGraph로 에이전트를 다시 만들기 + MCP:** 실제 시스템(DB, 티켓)을 MCP 서버로 연결하고, 사람 승인 단계와 가드레일을 넣는다
   - ~~5-1. LangGraph 에이전트~~ (`wf-graph`). LangChain 모델 클래스 대신 `llm.chat`을 노드에서 불러 LLM 호출 규칙을 지킨다. 실제 모델로는 못 돌려 봤다(키 없음)
   - ~~5-2. MCP 티켓 서버 + 사람 승인 + 가드레일~~ (README 「MCP 티켓 서버와 사람 승인」). `mcp` 2.x(`MCPServer`, `Client`). 테스트는 서버를 프로세스 안에서 붙여 승인·거절·서버 검증까지 확인하고, stdio 연결은 손으로 확인했다. 실제 모델로는 못 돌려 봤다(키 없음)
   - 실제 모델(Gemini) 확인 (2026-12-09): `ask`·`ask_json`·`run_agent`, `wf-graph`의 문서 답(출처 포함)과 티켓 쓰기 승인(y면 바뀌고 N이면 그대로)까지 됐다. 색인이 비어 있으면 모델이 검색어를 바꿔 가며 상한까지 찾다 끝나니, 처음엔 `rag-ingest`부터 돌린다
   - ~~5-3. 멀티턴~~ (README 「에이전트 API」). 같은 스레드에 질문을 이어 넣으면 기록이 이어지고 모델 호출 상한은 질문마다 새로 센다. 모델에는 최근 질문 5개만 질문 경계에서 잘라 보낸다. `wf-graph --chat`, `POST /runs/{id}/messages`. 승인 대기·오류로 멈춘 실행에는 이어 묻지 못하게 했다. 실제 Gemini로 "그걸 반으로 나눠서도 쓸 수 있어?"처럼 앞 대화를 가리키는 질문이 CLI·API 모두에서 이어지는 것을 확인했다. `jobs-api`(Kafka)는 아직 질문 하나에 작업 하나다
   - ~~5-4. 오래된 대화 요약~~ (README 「에이전트 API」). 최근 질문 창 밖으로 밀려난 질문의 질문·최종 답을 `compact` 노드가 이전 요약에 접고, 시스템 프롬프트에 자료로 붙인다. 도구 호출·결과는 요약 재료에서 뺀다. 요약에 실패하면 요약 없이 답하고 다음 질문에 다시 접는다
   - ~~5-5. 판매 DB MCP 서버(text-to-SQL)~~ (`shop-mcp`, README 「판매 DB MCP」). 모델이 `list_tables`·`describe_table`로 구조를 보고 `run_sql`로 SELECT를 직접 쓴다. 도구가 모두 읽기 전용이라 승인 없이 돌므로, 쓰기는 SQL 문자열 검사 대신 SQLite가 하려는 동작으로 막는다(읽기 전용 연결 + authorizer). 개인정보 열(`email`·`phone`)은 `WHERE` 조건으로 읽는 것까지 막고, 시간 2초·50행·값 1MB 상한을 둔다. 테스트에서 `DROP TABLE`은 `DROP`보다 스키마 표(`sqlite_master`) 쓰기가 먼저 걸리는 것을 봤다
   - 로컬 모델로 확인 (2026-12-11, 질문 3개, 정답은 미리 SQL로 계산): `gemma4:12b`(생각 끔)는 9월 판매 상위 3개, 도시별 매출, 이메일 요청 거절까지 셋 다 맞았다(질문당 45~106초). 표 구조를 보고 JOIN 3개와 `strftime` 조건을 맞게 썼다. `qwen3.5:4b`는 생각을 끄면 첫 질문에서 상한(모델 호출 6회)까지 도구만 불렀고, 둘째 질문은 SQL을 실행하지 않고 글로 써 놓고 끝냈다. 생각을 켜면 둘째는 맞았고, 첫째는 `oi.ordered_at`(없는 열) 오류를 보고 `o.ordered_at`으로 고쳐 다시 부르는 데까지 갔지만 상품 이름을 따로 찾느라 상한에 걸렸다. 스키마를 표마다 따로 읽어 호출을 많이 쓰니, 작은 모델이면 `--max-turns`를 늘리거나 `list_tables`가 열까지 알려 주게 바꾸는 것을 다음에 본다
6. **에이전트 백엔드:** SSE 스트리밍, Kafka 비동기 작업, 모델 폴백, OpenTelemetry. commerce-saga에서 쓴 경험을 살리는 차별화 포인트다
   - ~~6-1. SSE 에이전트 API~~ (`agent-api`, README 「에이전트 API」). 승인이 필요하면 스트림을 끝내고 `POST /runs/{id}/approval`로 이어 간다. 테스트에서 `"yes"`가 `true`로 받아들여지는 것을 잡아 `StrictBool`로 막았다. 실제 모델로는 못 돌려 봤다(키 없음)
   - ~~6-2. Kafka 비동기 작업 + SQLite 체크포인터~~ (`jobs-api`, `jobs-worker`, README 「Kafka 비동기 작업」). 최소 한 번 전달을 조건부 상태 전이로 걸러 중복 실행을 막는다. Docker Kafka(`docker compose up -d kafka`)에 가짜 모델을 붙여 승인 → 작업자 재시작 → 이어 가기를 확인했다. 작업자가 승인 이벤트를 받자마자 스트림을 빠져나오면 체크포인트가 저장되지 않는 것을 테스트에서 잡았다. 실제 모델로는 못 돌려 봤다(키 없음)
   - ~~6-3. OpenTelemetry~~ (`telemetry.py`, README 「OpenTelemetry」). Kafka 헤더로 트레이스를 이어 `jobs-api` → Kafka → `jobs-worker` → 모델·도구가 한 트레이스가 된다. Docker Jaeger에 실제 두 프로세스를 띄워 확인했다. 모델 폴백보다 먼저 한 이유: 폴백은 실제 API의 한도·오류 응답을 봐야 하는데 키가 없고, 이쪽은 끝까지 확인할 수 있어서
   - ~~6-4. DLQ~~ (`jobs-dlq`, README 「DLQ」). 처리에 계속 실패하는 메시지는 3번 해 보고 `<topic>.dlq`로 옮겨 뒤의 메시지가 막히지 않게 한다. 고친 뒤 `--replay`로 작업 상태를 되돌려 다시 넣는다. Docker Kafka로 독 메시지 → DLQ → 다시 넣기 → 완료를 확인했다
   - ~~6-5. 모델 폴백~~ (README 「모델 폴백」). 처음으로 실제 Gemini 키로 돌려 보다가 `gemini-3.6-flash` 무료 등급 한도(분당 5회, 하루 20회)에 걸린 것이 계기다. 한도는 모델마다 따로라 `gemini-3.1-flash-lite`로 넘기면 이어서 쓸 수 있다. 같은 회사 안에서만 넘긴다(기록 형식이 회사마다 달라서). 실제로 하루 한도가 찬 flash → lite로 넘겨 `ask`·`chat`·`wf-graph`가 끝까지 도는 것을 확인했다
   - ~~6-6. 토큰 단위 스트리밍~~ (README 「에이전트 API」). `llm.chat(on_text=...)`이 세 회사의 스트리밍 API로 받아 조각을 내보내고, 다 받으면 같은 한 턴으로 모은다. 그래프는 LangGraph custom 스트림으로 `token` 이벤트를 내고, `agent-api`(SSE)와 `wf-graph`가 쓴다. 실제 Gemini로 도구 호출 → 모은 기록을 다시 보냄 → 답 스트리밍, HTTP SSE의 `run → tool_call → token… → answer`를 확인했다. Claude 스트리밍은 키(크레딧)가 없어 가짜 조각으로만 테스트했다
   - 실제 OpenAI 확인 (2026-12-10, `gpt-5-nano`): `ask`·`ask_json`, `wf-graph`의 도구 호출 → 답 스트리밍(출처 포함) → 같은 스레드로 이어 묻기까지 됐다. 확인하다 선불 크레딧이 0이면 code가 `credit_balance_exhausted`(type은 `insufficient_quota`)로 오는 것을 보고, 결제 문제로 알아보지 못해 한도 초과처럼 다른 모델로 넘기던 것을 고쳤다
   - 로컬 모델 (2026-12-10, `LLM_PROVIDER=local`): 내 PC의 OpenAI 호환 서버를 OpenAI 경로에 주소만 바꿔 붙였다. 처음 Msty Studio 내장 엔진의 `qwen2.5-coder` 7B·`llama3.2` 3B는 `reasoning_effort`를 400(does not support thinking)으로 거절했고, 연결은 됐지만 도구를 부르지 않거나 도구 호출을 글로 써 버렸다. Ollama(11434)의 `qwen3.5:4b`·`gemma4:12b`(CPU만)로는 `ask`·`ask_json`·`wf-graph` 도구 호출 → 출처 있는 답 → 이어 묻기까지 맞게 됐다. 이 둘은 thinking 모델이라 값을 빼면 생각부터 해서 "수도는?" 한 번에 14초(출력 188토큰)였고 `none`이면 1초 안(2토큰)이라 기본으로 생각을 끈다. 끄면 `wf-graph` 두 질문이 qwen3.5 83→45초, gemma4 91→59초로 줄었지만, qwen3.5는 이어 묻기에서 검색을 2건만 가져와 병가 규정을 연차로 착각해 답했다(생각을 켰을 때는 맞았다). 정확도가 중요하면 `LOCAL_THINKING=true`나 더 큰 모델을 쓴다. 생각 없는 모델에 `none`을 보내는 경우는 확인하지 못했다
   - 남은 것: 회사 간 폴백은 기록을 회사 형식 사이에서 바꿔야 해서 미룬다

## 채용 시장 메모 (2026-12, 한국 AI 개발자 공고)

원티드, 리멤버, 토스 등의 공고 8건과 채용 동향 기사 3건을 본 정도라 경향으로만 본다.

- **방향:** RAG와 에이전트·워크플로가 공고의 중심이 맞다. 다만 만드는 데서 끝나지 않고 **평가, 트레이싱, MCP 연동, 가드레일** 같은 운영 역량까지 요구한다
- **거의 모든 공고:** RAG(청킹, 검색 품질), 에이전트(도구 호출, 상태 관리, 멀티 에이전트), 프롬프트 설계
- **절반 정도의 공고:** 평가 세트와 LLM 채점, LangSmith·Langfuse 트레이싱, MCP로 사내 시스템 연결, Claude Code·Codex 활용 경험
- **프레임워크:** LangChain/LangGraph가 압도적으로 많다. 원리를 익힌 뒤 한 번은 LangGraph로 만들어 본다
- **우대사항:** 비용·지연 시간 최적화, 가드레일, 사람 승인 단계(human-in-the-loop), 프롬프트·모델 버전 관리, 파인튜닝(일부)
- **직무:** 모델을 학습시키는 ML 엔지니어 직무(예: 토스 Model/Serving)는 학습 경험과 GPU 인프라 경험을 요구한다. 백엔드 개발자에게는 **AI 애플리케이션·에이전트 엔지니어**가 현실적이다. 사실상 "백엔드 + 에이전트"인 공고가 많다(서브원, 링크알파). Java와 Python 백엔드를 명시한 곳도 있다(베스핀글로벌)
- **이력서:** Claude Code·Codex로 개발하고 AI 리뷰를 받는 이 저장소의 작업 흐름 자체를 근거로 적는다

출처(직접 읽은 것): [브레인크루](https://www.wanted.co.kr/wd/378558), [폴리랩스](https://www.wanted.co.kr/wd/395416), [현대오토에버](https://www.wanted.co.kr/wd/385555), [GC녹십자](https://www.wanted.co.kr/wd/373240), [링크알파](https://www.wanted.co.kr/wd/375859), [서브원](https://www.wanted.co.kr/wd/397964), [베스핀글로벌](https://career.rememberapp.co.kr/job/posting/334212), [토스 AI Platform](https://toss.im/career/job-detail?gh_jid=8007436003), [원티드 키워드 분석](https://www.wanted.co.kr/events/article_260810), [비즈워치(잡코리아 분석)](https://news.bizwatch.co.kr/article/industry/2026/09/16/0006), [CIO Korea](https://www.cio.com/article/4234077/). 네이버, 카카오, 당근, 업스테이지의 2026년 공고 원문은 찾지 못했다.
