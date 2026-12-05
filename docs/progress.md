# 진행 기록

마지막 정리: 2026-12-06

## 지금까지 한 것

| PR | 내용 |
|---|---|
| [#1](https://github.com/klmin/llm-playground/pull/1) | RAG 기본 골격(청킹 → Chroma → 검색 → 답), 라우팅 체인(`wf-chain`), 도구 호출 에이전트(`wf-agent`), Claude/Gemini 선택(`LLM_PROVIDER`) |
| [#2](https://github.com/klmin/llm-playground/pull/2) | 평가 세트 27문항과 `rag-eval` (검색 hit@k·MRR, LLM 채점), 예시 문서 3개 추가 |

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

## 다음 할 일 (순서대로)

1. **하이브리드 검색:** 벡터 검색에 BM25 키워드 검색을 더하고, 두 결과를 RRF로 합친다. 청크를 200자 정도로 줄인 설정에서 `rag-eval`로 비교한다
2. **리랭킹:** 후보를 20개 가져와 LLM이나 cross-encoder로 다시 순위를 매긴다
3. **평가를 CI에 넣기:** 검색 전용 평가(`--no-judge`, LLM 호출 없음)의 점수가 기준점보다 떨어지면 실패하게 한다
4. **트레이싱:** Langfuse를 붙여 호출별 프롬프트, 지연 시간, 토큰 수를 본다
5. **LangGraph로 에이전트를 다시 만들기 + MCP:** 실제 시스템(DB, 티켓)을 MCP 서버로 연결하고, 사람 승인 단계와 가드레일을 넣는다
6. **에이전트 백엔드:** SSE 스트리밍, Kafka 비동기 작업, 모델 폴백, OpenTelemetry. commerce-saga에서 쓴 경험을 살리는 차별화 포인트다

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
