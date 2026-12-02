# Gateway 기반 간호노트 자동화 구현 계획

[requirements.md](requirements.md)의 `R-*`와 [software_design.md](software_design.md)의 `D-*`를 구현 Step(`P-*`)으로 나눈다. 기준 시점은 2026-12-02 작업 트리다. `uv run pytest` 결과는 329 통과, 1 건너뜀이다.

## 진행 현황

| Step | 작업 | 연결 | 상태 |
|---|---|---|---|
| P-1 | 계층 간 불변 계약 | 전체 | 구현 완료 |
| P-2 | Gateway client와 네트워크 경계 | R-4 / D-1 | 구현 완료 |
| P-3 | STT 어댑터와 음성 전처리 | R-1 / D-2 | 구현 완료 |
| P-4 | 전사문 비식별화와 보호 토큰 제거 | R-2 / D-3 | 구현 완료 |
| P-5 | EMR 참고 문맥 | R-3 / D-4 | 구현 완료 |
| P-6 | 양식 정의 로더와 승인·활성화 API | R-6 / D-5 | 구현 완료 |
| P-7 | LLM 호출 계층과 프롬프트 파일 | R-7 / D-6 | 구현 완료 |
| P-8 | 용어 후보 검증 | R-5 / D-7 | 구현 완료 |
| P-9 | 초안 수치 대조 | R-8 / D-8 | 구현 완료 |
| P-10 | 양식 완결성 검증 | R-9 / D-9 | 구현 완료 |
| P-11 | workflow 조립, 비동기 작업, 여러 양식 | R-10, R-11 / D-10 | 구현 완료 |
| P-12 | 녹음 세션 실시간 전사 | R-12 / D-11 | 구현 완료 |
| P-13 | 검토 revision, 확정, PDF | R-13, R-14 / D-12 | 구현 완료 |
| P-14 | 상태 저장소, 감사, 사용자 헤더 | R-15 / D-13 | 구현 완료 |
| P-15 | 백엔드용 동기 서식 추출 API | R-16 / D-14 | 구현 완료 |
| P-16 | bridge 핸드오프 큐 API | R-17 / D-15 | 구현 완료 |
| P-17 | 구조화 로그와 OpenTelemetry 추적 | R-18 / D-16 | 구현 완료 |
| P-18 | 모델 프로필, smoke test, 비교 평가 도구 | R-19 / D-17 | 구현 완료 |
| P-19 | 로컬 GPU 모델 실서버 검증 | R-7, R-19 / D-6, D-17 | 미구현 |
| P-20 | LLM 사전 도구 루프 조정 | R-7 / D-6 | 미구현 |
| P-21 | EMR 식별 키 목록 실데이터 재확인 | R-3 / D-4 | 미구현 |
| P-22 | 운영 양식 등록과 활성화 | R-6 / D-5 | 미구현(승인 필요) |

남은 일은 P-19~P-22다. P-19와 P-21은 다른 Step에 의존하지 않으므로 먼저 할 수 있다. P-20은 P-19의 기준 결과가 있어야 비교할 수 있다. P-22는 양식 소유자와 임상 책임자의 확정이 선행 조건이다.

## 실행 명령

근거: README.md "검증", "모델 비교 평가".

```bash
uv run pytest                                                   # 루트 테스트 전체
(cd mcp_servers/<server> && uv run python -m unittest discover -s tests)   # MCP 서버별
scripts/smoke-test.sh <profile>                                 # GPU 서버 실제 호출
uv run python -m n_note_ai_service_layers.run_model_eval run --profile <profile>
uv run python -m n_note_ai_service_layers.run_model_eval compare
```

## 완료된 Step

완료된 Step은 위치와 검증만 적는다. 동작 설명은 설계서의 해당 `D-*`에 있다.

### P-1. 계층 간 불변 계약
- 상태: 구현 완료
- 연결: R-1~R-19, D-1~D-17
- 작업 및 변경 파일: `src/n_note_ai_service_layers/contracts/*.py`(음성, 비식별화, 양식 schema, 초안, 검토, 용어·수치·보고서 검증, Gateway payload, codec)
- 완료 조건: 서비스와 어댑터가 이 계약으로만 데이터를 주고받는다.
- 검증: 전체 `uv run pytest`

### P-2. Gateway client와 네트워크 경계
- 상태: 구현 완료
- 연결: R-4, D-1
- 작업 및 변경 파일: `services/mcp_gateway_client.py`, `docker-compose.yml`(세 네트워크)
- 선행 의존성: P-1
- 완료 조건: 개별 MCP 주소 참조 없음. 일괄 호출 404 시 `tools/call` 대체. catalog TTL 재사용.
- 검증: `tests/test_mcp_gateway_client.py`, `tests/test_docker_gateway_configuration.py`

### P-3. STT 어댑터와 음성 전처리
- 상태: 구현 완료
- 연결: R-1, D-2
- 작업 및 변경 파일: `adapters/model_providers.py`, `adapters/openai_stt.py`, `adapters/audio_preprocessing.py`, `services/recording_time.py`, `api/routes/transcription.py`
- 선행 의존성: P-1
- 완료 조건: 로컬·OpenAI STT 설정 전환, VAD·환각 제거, 로컬 STT 강제 설정 동작.
- 검증: `tests/test_audio_preprocessing.py`, `tests/test_transcription_api.py`, `tests/test_local_model_providers.py`, `tests/test_recording_time.py`

### P-4. 전사문 비식별화와 보호 토큰 제거
- 상태: 구현 완료
- 연결: R-2, D-3
- 작업 및 변경 파일: `services/transcript_redaction.py`, `adapters/transformers_ner.py`, `services/draft_token_scrub.py`
- 선행 의존성: P-1
- 완료 조건: 명시적 식별자 치환, 선택 NER, NER 실패 시 중단, 초안 잔여 토큰 제거.
- 검증: `tests/test_transcript_redaction.py`, `tests/test_draft_token_scrub.py`, `tests/test_operational_hardening.py`(실제 NER 모델은 `N_NOTE_TEST_NER_MODEL` 지정 시)
- 위험/승인/가역성: 외부 STT로 음성이 나가는 경계는 이 Step으로 막히지 않는다. 운영은 `N_NOTE_REQUIRE_LOCAL_STT=true`(승인 필요).

### P-5. EMR 참고 문맥
- 상태: 구현 완료
- 연결: R-3, D-4
- 작업 및 변경 파일: `services/emr_context.py`, `api/deps.py`(`parse_request_emr`), `settings.py`(`DEFAULT_EMR_IDENTIFIER_KEYS`), 프롬프트 `draft-v4`·`form-extraction-v2`
- 선행 의존성: P-4
- 완료 조건: 세 입력 경로에서 `emr`을 받고, 식별 키 값 제거·평탄화·비식별화 후 `emr_context`로 전달. 상한 초과 422.
- 검증: `tests/test_emr_context.py`, eval 사례 `eval/cases/daily-emr-glucose`

### P-6. 양식 정의 로더와 승인·활성화 API
- 상태: 구현 완료(예시 양식 2종)
- 연결: R-6, D-5
- 작업 및 변경 파일: `adapters/form_definition_loader.py`, `services/schema_review.py`, `services/schema_validation.py`, `services/context_flow.py`, `api/routes/templates.py`, `forms/nursing-daily-note/`, `forms/sbar-handoff/`
- 선행 의존성: P-1
- 완료 조건: active 양식만 사용, 양식당 활성 version 하나, 설정으로 선택.
- 검증: `tests/test_form_definitions_and_validation.py`, `tests/test_template_and_draft_review_api.py`

### P-7. LLM 호출 계층과 프롬프트 파일
- 상태: 구현 완료(OpenAI 경로와 가짜 HTTP 서버로 확인, 로컬 GPU는 P-19)
- 연결: R-7, D-6
- 작업 및 변경 파일: `adapters/pydantic_ai_completion.py`, `adapters/llm_completion.py`, `adapters/draft_generation.py`, `services/llm_payload.py`, `prompts/prompts.toml`, `prompts/__init__.py`
- 선행 의존성: P-2, P-6
- 완료 조건: strict 출력, 허용 도구만 노출, `UsageLimits`로 요청 수 상한, `store=False`, 프롬프트 `version` 기록.
- 검증: `tests/test_pydantic_ai_engine.py`, `tests/test_openai_mcp_tool_loop.py`, `tests/test_openai_adapters.py`, `tests/test_prompt_catalog.py`

### P-8. 용어 후보 검증
- 상태: 구현 완료
- 연결: R-5, D-7
- 작업 및 변경 파일: `services/gateway_term_verification.py`, `services/draft_document.py`, `contracts/gateway_payloads.py`
- 선행 의존성: P-2
- 완료 조건: offset 불일치 `unsupported`, 오류 `unavailable`, 청크 분할 offset 환산, 필드 경계 넘는 후보 제외, `auto_apply=false`.
- 검증: `tests/test_gateway_term_verification.py`

### P-9. 초안 수치 대조
- 상태: 구현 완료
- 연결: R-8, D-8
- 작업 및 변경 파일: `services/numeric_verification.py`
- 선행 의존성: P-1
- 완료 조건: 한글 수사 해석, EMR 문맥 포함 대조, 미확인 수치 시 확정 차단(P-13).
- 검증: `tests/test_numeric_verification.py`

### P-10. 양식 완결성 검증
- 상태: 구현 완료
- 연결: R-9, D-9
- 작업 및 변경 파일: `services/report_validation.py`
- 선행 의존성: P-2, P-6
- 완료 조건: 필수 항목 로컬 판정, `validation_criteria`만 MCP 판정, 도구 미설정 시 추가 기준 생략.
- 검증: `tests/test_form_definitions_and_validation.py`

### P-11. workflow 조립, 비동기 작업, 여러 양식
- 상태: 구현 완료
- 연결: R-10, R-11, D-10
- 작업 및 변경 파일: `services/nursing_note_workflow.py`, `services/jobs.py`, `services/work_loop.py`, `api/routes/workflow_jobs.py`
- 선행 의존성: P-3~P-10
- 완료 조건: 202 접수, `Idempotency-Key`, 429, SSE, `interrupted`, 공통 단계 1회 + 양식별 병렬.
- 검증: `tests/test_job_runner.py`, `tests/test_multi_form_workflow.py`, `tests/test_api.py`, `tests/test_operational_hardening.py`

### P-12. 녹음 세션 실시간 전사
- 상태: 구현 완료(worker 1개 전제)
- 연결: R-12, D-11
- 작업 및 변경 파일: `services/recording_sessions.py`, `api/routes/recording_sessions.py`
- 선행 의존성: P-3, P-4, P-11
- 완료 조건: 청크별 누적 비식별 전사문, 종료 시 STT 재실행 없이 작업 생성.
- 검증: `tests/test_recording_sessions.py`

### P-13. 검토 revision, 확정, PDF
- 상태: 구현 완료
- 연결: R-13, R-14, D-12
- 작업 및 변경 파일: `services/draft_review.py`, `api/routes/nursing_notes.py`, `adapters/note_artifact_store.py`, `adapters/pdf_renderer.py`
- 선행 의존성: P-8, P-9, P-10
- 완료 조건: 후보 적용·`stale`, 409/422 규칙, 불변 확정본, 양식 PDF 합성 또는 섹션형 PDF.
- 검증: `tests/test_template_and_draft_review_api.py`, `tests/test_draft_finalize_and_pdf.py`
- 위험/승인/가역성: PDF 다운로드 API에 권한 검사가 없다. 운영 전 권한·보존 정책 승인 필요(Two-way, 정책·설정).

### P-14. 상태 저장소, 감사, 사용자 헤더
- 상태: 구현 완료
- 연결: R-15, D-13
- 작업 및 변경 파일: `adapters/document_store.py`, `services/audit.py`, `api/state.py`, `api/deps.py`
- 선행 의존성: P-1
- 완료 조건: 메모리/SQLite 전환, 초안 보관 시간 경과 삭제, 감사 이력 본문 없음, 헤더 사용자 403/401.
- 검증: `tests/test_document_store.py`, `tests/test_operational_hardening.py`

### P-15. 백엔드용 동기 서식 추출 API
- 상태: 구현 완료
- 연결: R-16, D-14
- 작업 및 변경 파일: `api/routes/internal_stt.py`, `services/form_extraction.py`
- 선행 의존성: P-3, P-4, P-5, P-8, P-9
- 완료 조건: 서식별 필드·근거 문장·수치 대조 응답, 415/422/503 구분.
- 검증: `tests/test_internal_stt_api.py`(pytest fixture 사용, `pytest`로만 실행)

### P-16. bridge 핸드오프 큐 API
- 상태: 구현 완료
- 연결: R-17, D-15
- 작업 및 변경 파일: `api/routes/bridge.py`, `api/handoff_store.py`
- 선행 의존성: P-14
- 완료 조건: 접수·조회·확인 회신·삭제.
- 검증: `tests/test_api.py`

### P-17. 구조화 로그와 OpenTelemetry 추적
- 상태: 구현 완료
- 연결: R-18, D-16
- 작업 및 변경 파일: `observability.py`, `docker-compose.observability.yml`
- 선행 의존성: P-11
- 완료 조건: 기본 로그·span에 본문 없음, 본문 기록은 별도 설정.
- 검증: `tests/test_observability.py`

### P-18. 모델 프로필, smoke test, 비교 평가 도구
- 상태: 구현 완료(도구). 실측은 P-19
- 연결: R-19, D-17
- 작업 및 변경 파일: `deploy/models/*.env`, `scripts/compose-model.sh`, `scripts/smoke-test.sh`, `run_smoke_test.py`, `run_model_eval.py`, `eval/cases/`
- 선행 의존성: P-7, P-11
- 완료 조건: 프로필 실행, 사례 채점과 프로필별 비교표.
- 검증: `tests/test_model_eval.py`, `tests/test_smoke_test.py`

## 남은 Step

### P-19. 로컬 GPU 모델 실서버 검증
- 상태: 미구현
- 연결: R-7, R-19, D-6, D-17
- 작업 및 변경 파일: 코드 변경 없음이 목표. 결과는 `eval/results/<profile>/<시각>/`. 문제가 나오면 `adapters/pydantic_ai_completion.py` 또는 `deploy/models/<profile>.env`를 고친다.
- 선행 의존성: P-18, A100 서버 접근
- 완료 조건: 사용할 프로필마다 `scripts/smoke-test.sh <profile>`이 통과하고, `run_model_eval run --profile <profile>` 결과가 남는다. 예전 native 결과(`eval/results/`의 `llm_engine` 열)와 비교해 필수 항목 작성률·금지어가 나빠지지 않았는지 확인한다.
- 검증: `run_model_eval compare` 표, smoke test 로그
- 위험/승인/가역성: 합성 사례만 쓴다. 실환자 데이터로 실행하지 않는다.

### P-20. LLM 사전 도구 루프 조정
- 상태: 미구현
- 연결: R-7, D-6
- 작업 및 변경 파일: `N_NOTE_LLM_MAX_TOOL_ROUNDS`·`N_NOTE_LLM_MAX_TOOL_CALLS` 기본값(`settings.py`), 필요 시 `prompts/prompts.toml`(바꾸면 섹션 `version`을 올린다)
- 선행 의존성: P-19(같은 프로필의 기준 결과), 테스트용 Gateway
- 완료 조건: 왕복 수 0·1·2를 같은 사례로 비교하고, 핵심어 포함률·금지어·처리 시간 근거로 기본값을 정한다. 결정과 비교 결과를 README "모델 비교 평가"에 남긴다.
- 검증: README의 `for rounds in 0 1 2` 비교 절차, `uv run pytest`
- 위험/승인/가역성: Two-way(환경 변수로 되돌림).

### P-21. EMR 식별 키 목록 실데이터 재확인
- 상태: 미구현
- 연결: R-3, D-4
- 작업 및 변경 파일: `settings.py`(`DEFAULT_EMR_IDENTIFIER_KEYS`), `tests/test_emr_context.py`
- 선행 의존성: bridge 운영자에게 실제 EMR 키 목록(값 없이 키만)을 받는다.
- 완료 조건: 실제 키 중 식별 정보 키가 모두 목록에 있고, 임상 키(예: `medName`)는 빠져 있다. 새 키마다 테스트를 추가한다.
- 검증: `tests/test_emr_context.py`, `uv run pytest`
- 위험/승인/가역성: 키 목록 누락은 식별 정보가 LLM으로 나가는 결과로 이어진다. 실제 EMR 값은 요청하거나 저장하지 않는다.

### P-22. 운영 양식 등록과 활성화
- 상태: 미구현(승인 필요)
- 연결: R-6, D-5
- 작업 및 변경 파일: `forms/<양식 ID>/form.json`과 선택 PDF 양식 5종(간호정보조사지 `nursing-information-survey` 포함), `forms/README.md` 형식 준수
- 선행 의존성: 양식 소유자가 field ID·필수성·선택지·PDF 배치를 확정. 간호정보조사지는 `data_sample/간호정보조사지.xlsx`의 122개 컬럼 중 반복 항목(약물·과거력·알레르기)의 배열 구조 확정.
- 완료 조건: 7종이 로더 검증을 통과하고, 승인·활성화 API로 active가 된다. 양식별 eval 사례를 하나 이상 추가한다.
- 검증: `tests/test_form_definitions_and_validation.py`, `run_model_eval run`
- 위험/승인/가역성: active 전환은 임상 책임자 승인 필요. Two-way(이전 version 재활성화).

## 운영 전제

- Gateway `GATEWAY_UPSTREAM_TIMEOUT_SECONDS`(기본 5초)는 AI 서비스 `MCP_GATEWAY_TIMEOUT_SECONDS`(기본 15초)보다 작게 유지한다.
- Gateway 운영자는 읽기 전용·후보 제시 MCP만 등록한다. 상태를 바꾸는 도구가 catalog에 있어도 AI 서비스는 LLM에 주지 않는다.
- `N_NOTE_WORKERS=1`을 유지한다. 2 이상은 `N_NOTE_STATE_DB`와 녹음 세션 sticky 라우팅이 함께 필요하다.
- 운영에서는 `N_NOTE_STATE_DB`, `N_NOTE_REQUIRE_LOCAL_STT=true`, `N_NOTE_REQUIRE_AUTHENTICATED_USER=true`를 설정한다.

## 문서 검증 결과

- 모든 `R-*`는 `D-*`, `P-*`, 검증으로 연결된다(requirements.md 추적성 표).
- 남은 확인 필요: EMR 식별 키(P-21), `bridge_mapping` 필요 여부(계획 Step 없음, 필요하다고 정해지면 R-17에 요구사항을 추가한다), 모델 평가 합격 기준.
- 남은 승인: 외부 STT·upstream MCP로의 실환자 데이터 전송, PDF 권한·보존 정책, 운영 양식 active 전환, NER 모델 라이선스.
