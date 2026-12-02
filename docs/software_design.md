# Gateway 기반 간호노트 자동화 소프트웨어 설계

요구사항은 [requirements.md](requirements.md)의 `R-*`를 따른다. 각 설계 결정의 상태 표기(`구현 완료`, `부분 구현`, `미구현`)는 같은 문서의 정의를 쓴다. 기준 시점은 2026-12-02 작업 트리다.

## 적용한 설계 관점과 이유

| 관점 | 이 프로젝트에서 고른 이유 | 적용한 결정 |
|---|---|---|
| Adapter·Gateway 경계 | MCP 서버, STT·LLM 제공자, 저장소가 배포 환경(SaaS / 폐쇄망 GPU)마다 바뀐다. 외부 시스템을 어댑터 뒤에 두면 도메인 흐름을 고치지 않고 교체할 수 있다. MCP는 Gateway 하나로 모아 네트워크 노출과 도구 허용 범위를 한 곳에서 통제한다. | D-1, D-2, D-6, D-13 |
| 결정적 검증 우선 | STT·LLM·NER은 틀릴 수 있다. 출력이 기록에 들어가기 전에 offset 대조, 수치 대조, 필수 항목 판정 같은 코드 검증을 통과시켜 모델이 규칙을 우회하지 못하게 한다. | D-7, D-8, D-9 |
| 사람 승인과 감사(human-in-the-loop) | 간호기록은 법적·임상적 책임이 있는 문서다. 후보는 자동 반영하지 않고, LLM에는 읽기 전용 도구만 준다. 확정은 간호사가 하고 그 결정을 revision과 감사 이력으로 남긴다. | D-6, D-12, D-13 |
| 데이터 최소화·비식별화 경계 | 음성·전사문·EMR에 환자 식별 정보가 있다. 외부로 나가는 모든 경로(Gateway, LLM, 응답, 로그) 앞에 비식별화를 두고, 원문은 작업 메모리에만 둔다. | D-3, D-4, D-16 |
| schema/DTO 데이터 계약 | 양식이 7종이고 버전이 바뀐다. 양식을 versioned 데이터로 두고 LLM 출력을 strict JSON schema로 받으면, 양식 추가가 코드 변경 없이 되고 출력 구조를 기계적으로 검증할 수 있다. 계층 간 전달은 `contracts/`의 불변 dataclass로 고정한다. | D-5, D-6, D-14 |
| 비동기 작업과 멱등성 | STT와 LLM 호출이 수십 초 걸리고 양식 여러 개를 함께 만든다. HTTP 요청과 작업 실행을 분리하고 중복 접수를 막아야 재시도와 화면 이탈에도 상태가 일관된다. | D-10, D-11 |

고르지 않은 관점: DDD의 aggregate·repository 계층은 도입하지 않았다. 도메인 규칙이 초안 검토·확정 한 곳(D-12)에 모여 있고, 그 외는 외부 호출을 잇는 흐름이라 계층을 더 나눌 이득이 작다. 서비스 분리(마이크로서비스)도 AI 서비스 안에서는 하지 않는다. MCP 서버를 Gateway 뒤 별도 컨테이너로 둔 것이 이미 그 경계다.

## 구성

```mermaid
flowchart LR
  Client[화면/백엔드] --> API[AI Service API]
  Bridge[bridge] -->|EMR JSON, 핸드오프 조회| API
  API --> STT[STT: OpenAI 또는 로컬]
  API --> LLM[LLM: OpenAI 또는 로컬]
  API --> GW[Gateway /mcp]
  GW --> K[표준국어 MCP]
  GW --> M[의학용어 MCP]
  GW --> R[보고서 검증 MCP]
  API --> DB[(SQLite 상태 저장소)]
  API --> FS[(확정본 JSON·PDF)]
```

네트워크: 외부망 `n-note-edge`에는 AI 서비스만 붙는다. AI 서비스–Gateway는 internal `ai-gateway-network`, Gateway–MCP는 internal `mcp-gateway-network`다. Gateway만 두 내부망에 붙으므로 AI 서비스는 MCP에 직접 닿을 수 없고 외부에서는 Gateway에 닿을 수 없다(근거: `docker-compose.yml`, `tests/test_docker_gateway_configuration.py`).

코드 배치: `api/`(HTTP 입력·응답), `services/`(도메인 규칙과 흐름), `adapters/`(외부 시스템), `contracts/`(계층 간 불변 계약). 서비스는 어댑터를 `contracts/ai_provider.py` 같은 계약으로만 참조하고, 구체 어댑터는 `api/deps.py`·`api/state.py`가 조립한다.

## 주요 흐름

비동기 초안 생성(`POST /v1/nursing-note-workflows`, `services/nursing_note_workflow.py`):

1. 접근 검사와 active 양식 확인(`context_flow`, `access_policy`).
2. 공통 단계(작업당 한 번): 음성 전처리 → STT → 비식별화(전사문 + EMR) → Gateway catalog 조회 → 전사문 용어 검토. 용어 검토는 `N_NOTE_TERM_HINT_BUDGET_SECONDS`까지만 기다리고, 넘으면 힌트 없이 다음 단계로 간다.
3. 양식별 단계(`schema_ids`면 병렬): LLM 초안 생성 → 보호 토큰 제거 → 녹음 시각 채움 → 수치 대조 → 초안 용어 검토 → 완결성 검증 → 초안 저장.
4. 각 단계 진행은 작업 상태와 SSE로 알리고, 먼저 끝난 양식은 바로 `draft_id`를 낸다.

녹음 세션 경로는 2의 STT를 청크마다 미리 해 두고 종료 시 3부터 잇는다. `/internal/v1`은 2를 거친 뒤 백엔드가 보낸 서식별로 필드 추출만 동기로 한다.

## 설계 결정

### D-1. MCP는 Gateway 하나로만 호출한다
- 상태: 구현 완료
- 연결: R-4
- 책임: `McpGatewayClient`가 Streamable HTTP MCP(`initialize`, `tools/list`, `tools/call`)와 Gateway 확장 일괄 호출(`/v1/tools/batch-call`)을 맡는다. 세션 만료(404)면 한 번 다시 초기화한다. 일괄 호출이 404면 개별 `tools/call`로 대체한다.
- 인터페이스/데이터 계약: 도구 이름은 `<service_id>__<tool_name>`. catalog는 `MCP_GATEWAY_CATALOG_TTL_SECONDS`(기본 300초) 동안 재사용하고, 일부 upstream이 빠진 catalog는 15초만 재사용한다. 도구 오류는 `structuredContent.error`(`code`·`message`·`retryable`)다.
- 근거: `services/mcp_gateway_client.py`, `docker-compose.yml`
- 대안과 선택 이유: MCP 서버별 직접 연결은 서비스마다 주소·인증·timeout을 관리해야 하고 AI 서비스에 MCP 네트워크를 노출한다. Gateway 하나로 모으면 허용 도구와 네트워크 경계를 한 곳에서 바꿀 수 있다. Gateway timeout(`GATEWAY_UPSTREAM_TIMEOUT_SECONDS`, 5초)은 AI 서비스 timeout(`MCP_GATEWAY_TIMEOUT_SECONDS`, 15초)보다 작게 유지해, upstream 지연이 Gateway 오류로 먼저 드러나게 한다.

### D-2. STT는 OpenAI 호환 어댑터 하나와 전처리로 구성한다
- 상태: 구현 완료
- 연결: R-1
- 책임: `model_providers`가 설정에 따라 OpenAI 또는 로컬 서버용 STT를 만든다. `audio_preprocessing`이 16kHz mono 변환, 에너지 기반 VAD, 환각 문장·반복 제거를 한다. `recording_time`이 녹음 시각을 정한다.
- 인터페이스/데이터 계약: `contracts/audio.py`의 `AudioInput` → 전사 결과. `N_NOTE_REQUIRE_LOCAL_STT=true`이면 로컬 주소 없이는 기동하지 않는다(`LocalSttRequired`).
- 근거: `adapters/model_providers.py`, `adapters/openai_stt.py`, `adapters/audio_preprocessing.py`
- 대안과 선택 이유: 엔진별 SDK 대신 OpenAI 호환 API 하나로 통일해, SaaS와 폐쇄망 vLLM·Whisper를 설정만으로 바꾼다.

### D-3. 외부 경계 앞에서 결정적 비식별화를 한다
- 상태: 구현 완료
- 연결: R-2
- 책임: `TranscriptRedactor`가 정규식·라벨·호칭 규칙과 요청 식별자로 보호 토큰을 만든다. `N_NOTE_NER_MODEL`을 켜면 로컬 NER(`transformers_ner`)이 문맥상 이름을 더 찾는다. `draft_token_scrub`이 LLM 초안에 남은 토큰을 지운다.
- 인터페이스/데이터 계약: `contracts/privacy.py`. 보호 토큰의 원문 복원값은 저장·응답·외부 전송 대상이 아니다. 후보 offset은 비식별 텍스트 기준이다.
- 근거: `services/transcript_redaction.py`, `services/draft_token_scrub.py`
- 대안과 선택 이유: 일반 이름·날짜·임상 용어까지 추정 치환하면 약품명·진단명 오탐으로 임상 의미가 바뀐다. 그래서 규칙은 명시적 식별자로 좁히고, 문맥상 이름은 선택 NER로 보완한다. NER이 실패하면 덜 가린 채 진행하지 않고 작업을 중단한다.

### D-4. EMR은 필드 매칭 없이 비식별 참고 문맥으로 쓴다
- 상태: 구현 완료(식별 키 목록은 실데이터 재확인 필요)
- 연결: R-3
- 책임: `emr_context`가 검증(크기·항목·깊이) → 식별 키 값 제거 → 평탄화 → 값 비식별화를 한다. 제거한 이름은 전사문 비식별화에도 넘긴다(`redact(known_names=)`).
- 인터페이스/데이터 계약: 입력은 작업 multipart, 녹음 세션 종료 본문, `/internal/v1` part의 선택 `emr`. LLM payload의 `emr_context`로 들어가고 근거는 `emr:<key>`. 원본 EMR은 작업 메모리로만 다니고 저장하지 않는다. 초안에는 비식별 `emr_context`만 저장한다.
- 근거: `services/emr_context.py`, `settings.DEFAULT_EMR_IDENTIFIER_KEYS`
- 대안과 선택 이유: EMR 키를 양식 필드에 매칭하는 방식(`fact_id`)은 bridge EMR 형식이 고정되지 않아 맞지 않았다. 전체를 참고 문맥으로 주면 형식 변화에 덜 민감하다. 대신 식별 키 목록이 실제 키와 맞는지가 개인정보 경계를 좌우한다.

### D-5. 양식은 versioned 데이터와 승인 상태 전이로 관리한다
- 상태: 부분 구현(구조 완료, 운영 양식 5종 미등록)
- 연결: R-6
- 책임: `form_definition_loader`가 `forms/<id>/form.json`과 선택 PDF 양식을 읽는다. `schema_review`가 등록·검토·승인·활성화를 관리하고 활성 version을 양식당 하나로 유지한다. `N_NOTE_ENABLED_FORMS`·`N_NOTE_DEFAULT_FORM`으로 고른다.
- 인터페이스/데이터 계약: `contracts/form_schema.py`의 `FormSchema`(`template_id`, `version`, `status`, 섹션, 필드 자료형, 필수 여부, LLM 허용 여부, PDF 배치, `validation_criteria`, `bridge_mapping`). 승인·활성화는 `/v1/form-templates/{schema_id}/{version}/approve|activate`.
- 근거: `contracts/form_schema.py`, `services/schema_review.py`, `api/routes/templates.py`, `forms/README.md`
- 대안과 선택 이유: 양식마다 코드를 두면 7종·버전 변경마다 배포가 필요하다. 데이터로 두면 운영자가 파일 추가와 승인만으로 바꾼다.

### D-6. LLM 호출은 Pydantic AI 계층 하나로, 도구는 허용 목록과 상한으로 제한한다
- 상태: 구현 완료(로컬 GPU 모델 실서버 검증 전)
- 연결: R-7
- 책임: `pydantic_ai_completion`이 구조화 출력 요청을 보낸다. Responses API는 `store=False`, Chat(로컬)은 도구 단계와 구조화 출력 단계를 나눈다. `draft_generation`이 양식 schema로 출력 계약을 만들고, `llm_payload`가 LLM에 줄 최소 입력만 만든다. 프롬프트는 `prompts/prompts.toml`에 있고 `version`이 초안의 `prompt_version`으로 남는다.
- 인터페이스/데이터 계약: 출력은 strict JSON schema(`NativeOutput(strict=True)`). 도구는 Gateway catalog 중 `N_NOTE_LLM_TOOLS`에 있는 읽기 전용 사전 도구만 `strict=False`로 준다(MCP 입력 schema가 strict 규칙과 맞지 않음). 호출 인수는 Gateway schema로 다시 검증한다. 요청 수는 `UsageLimits(1 + 왕복 수)`로 막아 `tool_choice`를 무시하는 모델에도 상한이 걸린다.
- 근거: `adapters/pydantic_ai_completion.py`, `adapters/llm_completion.py`, `adapters/draft_generation.py`, `services/llm_payload.py`
- 대안과 선택 이유: OpenAI SDK 직접 호출 계층(native)을 두 갈래로 유지하던 것을 2026-11-23 삭제했다. 한 계층으로 줄이면 추적과 도구 제한을 한 곳에서 적용할 수 있다. 대신 로컬 vLLM·Gemma·Qwen에서 이 경로를 실제로 확인하는 일이 남았다(P-19).

### D-7. 용어 후보는 Gateway 구조화 결과 중 offset이 맞는 것만 쓴다
- 상태: 구현 완료
- 연결: R-5
- 책임: `GatewayTermVerificationFlow`가 표준국어 `findings[]`, 의학용어 `candidates[]`·`suggestions[]`를 검증해 검토 artifact로 바꾼다. 예전 의학용어 MCP의 `structuredContent.result` 감싸기도 푼다. 표준국어 10,000자 제한에 맞춰 줄 경계로 나누고 offset을 원문 기준으로 환산한다(`N_NOTE_TERM_REVIEW_CHUNK_CHARS`). 초안은 `draft_document`가 양식 순서의 문서 텍스트로 만들어 한 번에 검토한 뒤, 후보를 필드 기준 offset으로 바꾸고 필드 경계를 넘는 후보는 버린다.
- 인터페이스/데이터 계약: `contracts/gateway_payloads.py`(입력), `contracts/term_verification.py`(출력). 후보에 Gateway 도구 이름과 phase를 남기고 `auto_apply=false`. 상태는 `unsupported`(불일치·자유 텍스트·알 수 없는 schema)와 `unavailable`(Gateway·도구 오류)로 나눈다.
- 근거: `services/gateway_term_verification.py`, `services/draft_document.py`

### D-8. 초안 수치는 전사문과 LLM에 준 사실로 대조한다
- 상태: 구현 완료
- 연결: R-8
- 책임: `numeric_verification`이 초안의 숫자를 전사문·EMR 문맥과 대조한다. 한글 수사("삼십팔 점 이", "오후 두 시")를 숫자로 읽는다. 한 자리 정수와 초안에 한글로 쓴 숫자는 대조하지 않는다.
- 인터페이스/데이터 계약: `contracts/numeric_verification.py`의 `findings`. 남은 표시는 확정 시 `numeric_review_confirmed`를 요구한다(D-12).
- 근거: `services/numeric_verification.py`, `NursingNoteWorkflow.numeric_sources`

### D-9. 필수 항목은 로컬에서, 양식별 추가 기준은 보고서 검증 MCP로 판정한다
- 상태: 구현 완료
- 연결: R-9
- 책임: `FormReportValidationFlow.completeness`가 섹션별 필수 필드를 직접 판정한다. 양식의 `validation_criteria`가 있으면 `report-validation-standard` 형식과 초안 citation을 보고서 검증 MCP에 보낸다.
- 인터페이스/데이터 계약: `contracts/report_validation.py`. 도구 설정이 비면 추가 기준만 생략한다.
- 근거: `services/report_validation.py`
- 대안과 선택 이유: 필수 항목까지 MCP에 맡기면 Gateway 장애 때 확정 가능 여부를 판단할 수 없다. 확정을 막는 규칙은 서비스가 직접 판정한다.

### D-10. 초안 생성은 작업 큐와 작업 전용 이벤트 루프에서 실행한다
- 상태: 구현 완료
- 연결: R-10, R-11
- 책임: `JobStore`가 작업 상태·단계를 저장하고 SSE 구독자에게 알린다. `JobRunner`가 동시 실행 수(`N_NOTE_JOB_CONCURRENCY`)와 대기열 상한(`N_NOTE_JOB_MAX_PENDING`, 넘으면 429)을 지킨다. 작업은 worker당 하나인 `work_loop` 이벤트 루프에서 돌고, 동기 경계(STT·비식별화·Gateway·SQLite)는 같은 루프의 스레드 풀에서 실행한다. 여러 양식은 `agenerate_many`가 공통 단계를 한 번 하고 양식별 단계를 `N_NOTE_FORM_CONCURRENCY`만큼 병렬로 돌린다.
- 인터페이스/데이터 계약: `POST /v1/nursing-note-workflows`(202, `Idempotency-Key`), `GET /v1/nursing-note-jobs/{id}`, `.../events`(SSE). 오류 코드 `stt_unavailable`, `redaction_failed`, `draft_generation_unavailable`, `interrupted` 등. 갱신이 `N_NOTE_JOB_TIMEOUT_SECONDS` 동안 없으면 `interrupted`.
- 근거: `services/jobs.py`, `services/work_loop.py`, `services/nursing_note_workflow.py`, `api/routes/workflow_jobs.py`
- 대안과 선택 이유: 동기 HTTP는 수십 초 응답과 재시도 중복을 만든다. 양식마다 작업을 따로 만들면 STT·비식별화·전사문 검토가 양식 수만큼 반복된다. 공통 단계 한 번 + 양식별 fan-out이 비용과 지연을 함께 줄인다. worker당 LLM 동시 호출은 최대 `JOB_CONCURRENCY × FORM_CONCURRENCY`다.

### D-11. 녹음 세션은 청크 전사를 모아 두고 종료 시 작업으로 넘긴다
- 상태: 구현 완료(프로세스 메모리, worker 1개 전제)
- 연결: R-12
- 책임: `recording_sessions`가 세션별 누적 전사문을 보관한다. 청크마다 STT·비식별화를 하고, 종료 요청(`.../workflows`)은 모은 전사문으로 D-10 작업을 만든다.
- 인터페이스/데이터 계약: `/v1/recording-sessions`, `.../chunks`, `.../workflows`, 삭제.
- 근거: `services/recording_sessions.py`, `api/routes/recording_sessions.py`
- 대안과 선택 이유: 세션을 메모리에 두어 구현이 단순하지만, worker를 늘리려면 `N_NOTE_STATE_DB`와 세션 단위 sticky 라우팅이 필요하다.

### D-12. 검토·확정은 revision 기반 불변 기록으로 관리한다
- 상태: 구현 완료(PDF 다운로드 권한·보존 정책은 승인 필요)
- 연결: R-13, R-14
- 책임: `draft_review`가 후보 결정(`pending`·`accepted`·`rejected`·`stale`)과 직접 편집을 revision으로 남긴다. 승인한 후보는 고른 제안어(목록 밖 값은 거부)로 필드 범위를 치환하고 뒤쪽 후보 offset을 옮긴다. `finalize`는 필수 항목·수치 확인을 검사한 뒤 불변 확정본을 `note_artifact_store`(`N_NOTE_ARTIFACT_DIR/<note_id>/note.json`)에 쓰고 `pdf_renderer`로 PDF를 만든다.
- 인터페이스/데이터 계약: `contracts/draft_review.py`. `expected_revision` 불일치 409, 확정 후 수정 409, 필수 누락·수치 미확인 422. PDF는 양식 PDF의 AcroForm 필드·좌표에 값을 그리고 위젯을 평면화하며, 넘치는 항목은 "추가 기록" 쪽에 싣는다. 한글 TrueType 글꼴을 넣는다.
- 근거: `services/draft_review.py`, `api/routes/nursing_notes.py`, `adapters/note_artifact_store.py`, `adapters/pdf_renderer.py`
- 대안과 선택 이유: 초안을 덮어쓰면 누가 어떤 후보를 받아들였는지 남지 않는다. revision과 불변 확정본으로 책임 추적을 남긴다.

### D-13. 상태는 JSON 문서 저장소에 두고, 행위자는 앞단 인증 헤더로 정한다
- 상태: 구현 완료
- 연결: R-15
- 책임: `DocumentStore`가 초안·작업·핸드오프·감사 이력·양식 상태를 JSON 문서로 저장한다. `N_NOTE_STATE_DB`가 없으면 메모리, 있으면 SQLite다. 확정 전 초안은 `N_NOTE_DRAFT_RETENTION_HOURS`가 지나면 지우고, 감사 이력(식별자·동작·시각, 본문 없음)은 남긴다. `N_NOTE_USER_HEADER`가 있으면 본문의 `edited_by`·`finalized_by`·`operator_id` 대신 쓰고, 다르면 403.
- 근거: `adapters/document_store.py`, `services/audit.py`, `api/deps.py`
- 대안과 선택 이유: 별도 DB 서버 대신 SQLite 파일을 써서 폐쇄망 단일 서버 배포를 단순하게 했다. 여러 서버로 확장할 때는 저장소 어댑터를 바꾼다.

### D-14. 백엔드용 동기 서식 추출은 공통 준비 단계를 재사용한다
- 상태: 구현 완료
- 연결: R-16
- 책임: `/internal/v1`이 `TranscriptPreparation`(D-2~D-4, 전사문 검토)을 거친 뒤 `form_extraction`이 백엔드가 보낸 `schemaDefinition`별로 필드 값과 근거 문장을 추출하고 수치를 대조한다. 서식은 세마포어로 동시 실행한다.
- 인터페이스/데이터 계약: 요청 multipart(`audio`, `templates`, 선택 `emr`·`recorded_at`). 응답 `transcript`, `recordedAt`, `forms[]`(`templateType`, `templateName`, `fields`, `relatedSentences`, `numericVerification`). 준비 실패는 415(디코딩)·503(STT·비식별화), Gateway 검토 불가도 503.
- 근거: `api/routes/internal_stt.py`, `services/form_extraction.py`
- 대안과 선택 이유: 백엔드가 서식을 직접 관리하므로 D-5의 active 양식 대신 요청에 온 정의를 쓴다. 공통 준비 단계는 D-10과 같은 코드를 써서 비식별화 경계가 갈라지지 않게 했다.

### D-15. bridge 핸드오프는 조회·회신형 큐로 둔다
- 상태: 구현 완료(`bridge_mapping` 사용처 없음)
- 연결: R-17
- 책임: `HandoffStore`가 핸드오프를 저장하고 상태별로 조회하게 한다. bridge가 가져가 처리하고 확인을 회신한다. AI 서비스는 EMR에 쓰지 않는다.
- 인터페이스/데이터 계약: `/v1/bridge/handoffs`(접수 202, 조회, `/{id}/acknowledgements`, 삭제).
- 근거: `api/routes/bridge.py`, `api/handoff_store.py`
- 대안과 선택 이유: AI 서비스가 EMR에 직접 쓰면 쓰기 권한과 실패 복구 책임을 함께 진다. 큐로 두면 쓰기 책임은 bridge에 남는다.

### D-16. 관측은 본문 없는 로그와 선택 추적으로 한다
- 상태: 구현 완료
- 연결: R-18
- 책임: `observability`가 JSON 구조화 로그와 OpenTelemetry span을 만든다. 작업 → 단계 → 양식별 초안 → LLM 호출 → 모델 요청·도구 호출 순으로 span이 이어진다.
- 인터페이스/데이터 계약: 기본으로 추적 ID·단계·소요 시간·오류 유형만 남긴다. `N_NOTE_OTEL_ENABLED`로 켜고 `OTEL_EXPORTER_OTLP_*`로 보낸다. 본문은 `N_NOTE_OTEL_CAPTURE_CONTENT=true`(합성 데이터 환경 전용)일 때만 남긴다.
- 근거: `observability.py`, `docker-compose.observability.yml`

### D-17. 모델 교체는 프로필로, 효과는 합성 사례 평가로 확인한다
- 상태: 부분 구현(도구 완료, 실 GPU 측정 미완료)
- 연결: R-19
- 책임: `deploy/models/<profile>.env`가 STT·LLM 서버와 모델 옵션을 묶는다. `scripts/smoke-test.sh`가 실제 서버에서 전사·녹음 세션·초안 생성을 호출한다. `run_model_eval`이 `eval/cases/`를 실행·채점하고 프로필별로 비교한다.
- 근거: `run_model_eval.py`, `run_smoke_test.py`, `deploy/models/README.md`
- 대안과 선택 이유: 평가기는 개발 환경 전용이며 운영 이미지에 넣지 않는다.

## 결정적·확률적 경계

| 기능 | 성격 | 보호 방법 |
|---|---|---|
| STT, LLM 초안, NER | 확률적 | 출력 schema 강제, 아래 결정적 검증, 간호사 검토, `eval/cases` 비교 |
| 비식별화 규칙, offset 대조, 수치 대조, 필수 항목, 상태 전이, revision 충돌, 도구 허용 목록 | 결정적 | 코드 검증과 단위 테스트. 모델 출력으로 우회 불가 |
| 보고서 검증 MCP의 추가 기준 | 외부 판정 | 결과는 표시만 하고 확정 차단에는 쓰지 않음 |

## 실패와 fallback

| 실패 | 처리 |
|---|---|
| Gateway·MCP 오류 | 용어 후보·추가 기준 검증을 `unavailable`로 표시하고 초안은 도구 없이 생성. `/internal/v1`은 503 |
| 전사문 용어 검토 지연 | 힌트 예산을 넘으면 힌트 없이 초안 생성, 후보는 나중에 응답에 담음 |
| STT·LLM 오류 | SDK 재시도(`N_NOTE_MODEL_MAX_RETRIES`) 후 작업 실패 코드 |
| NER 실패 | 외부 호출 없이 작업 중단 |
| 도구 상한 도달 | 도구 없이 초안 출력 |
| 작업 정체·재시작 | 갱신 timeout 후 `interrupted` |
| PDF 글꼴 없음 | 확정본만 저장, PDF `unavailable` |

## 가정, 확인 필요, 승인 지점

[requirements.md](requirements.md)의 같은 섹션을 따른다. 설계에 직접 걸린 항목은 다음과 같다.

- 확인 필요: EMR 식별 키 목록(D-4), `bridge_mapping` 필요 여부(D-5, D-15), 로컬 모델에서 Pydantic AI 경로의 도구·구조화 출력 동작(D-6).
- 승인 지점: 외부 STT·upstream MCP로의 실환자 데이터 전송(D-2, D-1), PDF 권한·보존(D-12), 운영 양식 active 전환(D-5).
