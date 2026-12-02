# Gateway 기반 간호노트 자동화 요구사항

기준 시점: 2026-12-02, `main` 작업 트리(마지막 커밋 `9d08a68`). 구현 상태는 코드와 `uv run pytest` 결과(329 통과, 1 건너뜀)로 확인했다.

상태 표기:

- `구현 완료`: 코드와 자동 테스트가 있다. 운영 전제가 남아 있으면 비고에 적는다.
- `부분 구현`: 동작은 있으나 요구사항 일부(데이터, 실환경 검증)가 남아 있다.
- `미구현`: 아직 코드가 없다.

## 목적

간호사가 구술한 음성을 전사하고, 선택한 간호기록 양식에 맞는 초안을 만든다. 표준어·의학용어 보정 후보와 양식 완결성 검증 결과를 함께 보여주고, 간호사가 검토·확정한 기록만 불변 확정본과 PDF로 남긴다. 모델 출력은 간호사 검토 없이 기록에 반영되지 않는다.

## 범위

### In scope

- 음성 전사(STT)와 전처리, 녹음 중 실시간 전사
- 전사문·EMR 입력의 비식별화
- 선택한 양식(하나 또는 여러 개)의 구조화 초안 생성
- MCP Gateway를 통한 표준어·의학용어 후보와 양식 추가 기준 검증
- 초안 수치 대조, 필수 항목 판정
- 검토·수정 revision, 확정, PDF 렌더링
- 백엔드용 동기 서식 추출 API(`/internal/v1`), bridge 핸드오프 큐 API
- 상태 저장, 감사 이력, 구조화 로그와 선택 추적
- STT·LLM 모델 교체(OpenAI / OpenAI 호환 로컬 서버)와 비교 평가

### Out of scope

- EMR 쓰기. bridge가 핸드오프를 가져가 처리하며, 이 서비스는 큐만 제공한다.
- 의학용어 사전 데이터, 검색 index, snapshot, 원본 DB. 의학용어 MCP의 책임이다.
- 사용자 인증 자체. 앞단이 인증한 사용자 헤더를 받기만 한다(R-15).
- MCP 서버와 Gateway의 내부 구현(`mcp_servers/`). 이 문서는 AI 서비스가 의존하는 계약만 다룬다.
- 성능 벤치마크. `docs/benchmark_*.md`에서 따로 다룬다.

## 핵심 용어와 외부 계약

| 용어 | 의미 |
|---|---|
| 보호 토큰 | 식별 정보를 치환한 `[[TYPE_n]]`. 원문으로 복원하지 않는다 |
| 후보 | Gateway 용어 도구가 제안한 교정. 항상 `auto_apply=false` |
| 양식(schema) | `forms/<id>/form.json`의 versioned 정의. `draft → review → approved → active` |
| 작업(job) | 음성 → 초안 생성의 비동기 실행 단위. `queued → running → succeeded \| failed` |
| 확정본 | 간호사가 확정한 불변 기록(`note.json`)과 PDF |

| Gateway 도구 | 용도 |
|---|---|
| `korean__review_standard_korean_text` | 전사문·초안 표준어 후보 |
| `medic__analyze_document_terms` | 전사문·초안 의학용어 후보 |
| `korean__lookup_standard_dictionary`, `medic__search_medical_terms` | 초안 생성 중 LLM 사전 조회(읽기 전용) |
| `report__evaluate_report_against_standard` | 양식별 추가 기준 검증 |

근거: README.md "Gateway 도구" 표, `settings.py`의 `N_NOTE_LLM_TOOLS`·`N_NOTE_TERM_REVIEW_TOOLS`·`N_NOTE_REPORT_VALIDATION_TOOL`.

## 요구사항

| ID | 요구사항 | 우선순위 | 수용 기준 또는 검증 | 상태 |
|---|---|---|---|---|
| R-1 | 음성을 OpenAI 또는 OpenAI 호환 로컬 STT로 전사한다. 로컬 STT에서는 16kHz mono 변환, 무음 구간 제거, 환각 문장·반복 제거를 한다. | Must | 말소리 없는 음성은 STT에 보내지 않는다. `N_NOTE_REQUIRE_LOCAL_STT=true`인데 로컬 주소가 없으면 기동하지 않는다. STT 실패는 작업 오류 `stt_unavailable`. | 구현 완료 |
| R-2 | STT 이후의 Gateway·LLM·API 응답에는 비식별 전사문만 쓴다. 주민번호·전화번호·이메일, 라벨·호칭이 붙은 이름, 한글로 읽은 전화번호, 요청의 `patient_id`·`encounter_id`를 보호 토큰으로 바꾼다. 일반 날짜·임상 용어는 추정 치환하지 않는다. | Must | 보호 토큰은 후보 자동 처리에서 제외되고, 초안에 남은 토큰은 지운다. NER을 켰는데 실패하면 외부 호출 없이 작업을 중단한다(`redaction_failed`). | 구현 완료. 외부 STT로 음성이 나가는 경계는 승인 필요 |
| R-3 | bridge가 선택으로 보낸 EMR JSON(중첩·배열)을 필드 매칭 없이 초안 생성의 참고 문맥으로 쓴다. 식별 키 값은 빼고, 뺀 이름은 전사문에서도 가린다. | Must | 크기·항목·깊이 상한을 넘으면 422. 식별 키 값은 LLM payload에 없다. 초안 근거는 `emr:<key>`로 남는다. | 구현 완료. 식별 키 목록은 실데이터로 재확인 필요 |
| R-4 | AI 서비스는 MCP Gateway(`MCP_GATEWAY_URL`)만 호출한다. 도구 목록은 Gateway `tools/list`에서 동적으로 받고, 검토 호출은 일괄 호출(`/v1/tools/batch-call`)을 쓰되 404면 `tools/call`로 대체한다. | Must | 개별 MCP 주소가 코드·설정·네트워크에 없다. Gateway 장애는 작업 실패가 아니라 각 결과의 `status: unavailable`이다. | 구현 완료 |
| R-5 | 전사문과 초안의 용어 후보는 Gateway가 돌려준 `structuredContent` 중 offset과 원문이 현재 텍스트와 일치하는 것만 반환한다. 후보는 자동 반영하지 않는다. | Must | 불일치·자유 텍스트·알 수 없는 schema는 `unsupported`. 수정이 필요 없는 결과와 조사·어미 차이, 표준국어 사전 일치 단어와 겹치는 의학용어 유사어 후보는 제외한다. 모든 후보는 `auto_apply=false`. | 구현 완료 |
| R-6 | 운영자는 양식 정의를 versioned 파일로 배포하고 설정으로 선택한다. 양식은 등록·검토·승인·활성화를 거치며 활성 version은 양식당 하나다. 운영 양식은 7종이다. | Must | active 양식만 초안 생성에 쓰인다. 승인·활성화 API(`/v1/form-templates`)가 상태 전이를 검사한다. | 부분 구현. 예시 2종(`nursing-daily-note`, `sbar-handoff`)만 등록, 간호정보조사지 등 5종 미등록 |
| R-7 | 선택한 active 양식의 strict schema에 맞는 초안을 만든다. 전사문 용어 후보는 힌트로, 구술 시각은 기준 시각으로 넣고, 허용된 읽기 전용 사전 도구만 LLM에 준다. | Must | 도구 왕복·호출 수 상한에 닿으면 도구 없이 초안을 받는다. LLM이 힌트로 바꾼 표기는 `llm_applied_term_hints`에 남는다. 상태 변경 도구는 catalog에 있어도 LLM에 주지 않는다. | 구현 완료(OpenAI 경로). 로컬 GPU 모델 실서버 미검증 |
| R-8 | 초안의 수치(활력징후, 점수, 용량, 시각, 날짜)를 전사문·EMR·LLM에 준 사실과 대조한다. | Must | 없는 수치는 `numeric_verification.findings`로 표시한다. 표시가 남은 채 확정하려면 `numeric_review_confirmed=true`가 필요하고(없으면 422), 확정본의 `confirmed_numeric_findings`에 남는다. | 구현 완료 |
| R-9 | 양식 완결성을 검증한다. 섹션별 필수 항목은 서비스가 직접 판정하고, 양식별 추가 기준은 보고서 검증 MCP로 판정한다. | Must | 필수 항목이 비면 확정 불가(422). 검증 도구를 비우면 추가 기준만 생략한다. | 구현 완료 |
| R-10 | 초안 생성은 비동기 작업으로 접수하고, 상태와 단계를 조회·SSE로 제공한다. | Must | 접수는 `202` + `job_id`. `Idempotency-Key`로 중복 접수를 막는다. 대기열 상한을 넘으면 429. 갱신 없이 시간이 지나면 `interrupted`. 실패는 `error.code`로 구분한다. | 구현 완료 |
| R-11 | 음성 하나로 여러 양식 초안을 만든다(`schema_ids`). | Should | STT·비식별화·전사문 검토는 한 번만 하고 양식별 초안만 병렬로 만든다. 먼저 끝난 양식은 `forms[].draft_id`로 바로 열 수 있다. 양식 수 상한을 넘으면 거부한다. | 구현 완료 |
| R-12 | 녹음 중 청크를 받아 누적 비식별 전사문을 돌려주고, 녹음이 끝나면 다시 STT 하지 않고 초안 작업을 시작한다. | Should | 녹음 중에는 LLM을 호출하지 않는다. 세션 종료 본문으로 EMR을 받을 수 있다. | 구현 완료. 세션은 프로세스 메모리라 worker 1개 전제 |
| R-13 | 간호사는 후보를 승인(제안어 선택)·거절하거나 필드를 직접 편집하며, 각 변경은 revision으로 남는다. | Must | 승인한 후보는 필드 값에 반영되고 뒤쪽 후보 offset이 이동한다. 겹치는 후보와 직접 편집한 필드의 후보는 `stale`. `expected_revision` 불일치는 409. | 구현 완료 |
| R-14 | 확정은 최신 revision을 불변 확정본으로 저장하고 PDF로 렌더링한다. | Must | 확정본에 확정자·시각·template version·후보 결정이 있다. 확정 후 수정은 409. 양식 PDF가 있으면 그 위에, 없으면 섹션형으로 그린다. 글꼴이 없으면 확정본만 저장하고 PDF는 `unavailable`. | 구현 완료. 다운로드 권한·보존 정책은 승인 필요 |
| R-15 | 초안·핸드오프·감사 이력·양식 상태를 저장하고, 앞단이 인증한 사용자 헤더로 행위자를 기록한다. | Must | `N_NOTE_STATE_DB`를 지정하면 SQLite에 저장한다. 확정 전 초안은 보관 시간이 지나면 지운다. 헤더의 사용자와 본문 값이 다르면 403, 필수 설정인데 헤더가 없으면 401. | 구현 완료 |
| R-16 | 백엔드가 보낸 서식 정의(`templates`)에 맞춰 음성에서 필드 값과 근거 문장을 동기로 추출한다(`POST /internal/v1`). | Must | 응답에 전사문, 녹음 시각, 서식별 필드·근거 문장·수치 대조가 있다. 공통 단계 실패는 415/503, 잘못된 서식은 422. | 구현 완료 |
| R-17 | 검토가 끝난 핸드오프를 bridge가 조회하고 처리 결과를 회신할 수 있는 큐 API를 제공한다(`/v1/bridge/handoffs`). | Should | 접수(202), 상태별 조회, 확인 회신, 삭제가 된다. | 구현 완료. 양식의 `bridge_mapping`을 쓰는 코드는 없음(확인 필요) |
| R-18 | 로그와 추적에는 식별자·단계·소요 시간·오류 유형만 남긴다. 추적은 설정으로 켜고, 프롬프트·응답 본문은 별도 설정일 때만 남긴다. | Must | 로그에 전사문·필드 값·예외 메시지가 없다. `N_NOTE_OTEL_CAPTURE_CONTENT`는 기본 `false`. | 구현 완료 |
| R-19 | STT·LLM을 설정만으로 OpenAI와 로컬 모델 서버 사이에서 바꾸고, 같은 합성 사례로 모델을 비교 평가한다. | Should | 모델 프로필(`deploy/models/<profile>.env`)로 실행된다. `run_model_eval run/compare`가 필수 항목 작성률·핵심어·금지어·CER·처리 시간을 낸다. | 부분 구현. 도구는 완료, A100 실측·Pydantic AI 경로의 로컬 모델 검증 미완료 |

## AI·확률적 기능의 평가 기준

STT, 초안 생성, NER은 확률적 기능이다. 이들의 출력이 기록에 들어가기 전에는 결정적 검증(R-5, R-8, R-9)과 간호사 검토(R-13)를 반드시 거친다.

- 평가셋: `eval/cases/`의 합성 사례(일지 4종, SBAR 인계 1종, STT 입원 1종, EMR 혈당 1종).
- 지표: 필수 항목 작성률, 핵심어 포함률, 금지어(구술에 없는 날짜·수치) 검출, STT 문자 오류율, 처리 시간.
- 합격 기준: `확인 필요`. 현재는 모델·프롬프트 비교용이며 배포 합격선은 정해지지 않았다.
- 미달 시 처리: 확률적 출력은 결정적 검증에서 `findings`·`unsupported`로 표시되고, 확정 전 간호사가 고친다.

## 가정

- Gateway는 표준국어·의학용어·보고서 검증 MCP를 읽기 전용으로 등록한다.
- 앞단(백엔드 또는 프록시)이 사용자를 인증하고 `N_NOTE_USER_HEADER` 헤더를 붙인다.

## 확인 필요

- EMR 식별 키 기본 목록(64개)이 실제 bridge EMR 키와 맞는지. 현재 근거는 합성 샘플이다.
- 양식의 `bridge_mapping`(출력 매핑)이 필요한지. 계약만 있고 쓰는 코드는 없다.
- 모델 평가의 배포 합격 기준.
- 운영 양식 5종의 field ID·필수성·선택지, 간호정보조사지 122개 컬럼 중 반복 항목의 배열 구조와 PDF 배치.

## 승인 필요

| 항목 | 승인 주체 | 가역성 |
|---|---|---|
| 실환자 음성을 외부 STT(OpenAI)로 보내는 것. 운영에서는 `N_NOTE_REQUIRE_LOCAL_STT=true` 권장 | 개인정보·보안 책임자 | One-way(전송된 데이터는 회수 불가) |
| 실환자 비식별 전사문·초안을 Gateway upstream MCP에 보내는 것 | 개인정보·보안 책임자 | One-way |
| PDF의 법적 원본 여부, 보관 위치·기간, 다운로드 권한 | 의무기록·임상 책임자 | Two-way(정책·설정) |
| 운영 양식의 active 전환 | 임상 책임자 | Two-way(이전 version 재활성화) |
| 로컬 NER 모델의 운영 반입(모델 카드에 라이선스 표기 없음) | 법무·보안 | Two-way |

## 추적성

| R-ID | 설계 결정 | 구현 Step | 검증 |
|---|---|---|---|
| R-1 | D-2 | P-3 | `test_audio_preprocessing`, `test_transcription_api`, `test_local_model_providers` |
| R-2 | D-3 | P-4 | `test_transcript_redaction`, `test_draft_token_scrub`, `test_operational_hardening` |
| R-3 | D-4 | P-5, P-21 | `test_emr_context`, eval `daily-emr-glucose` |
| R-4 | D-1 | P-2 | `test_mcp_gateway_client`, `test_docker_gateway_configuration` |
| R-5 | D-7 | P-8 | `test_gateway_term_verification` |
| R-6 | D-5 | P-6, P-22 | `test_form_definitions_and_validation`, `test_template_and_draft_review_api` |
| R-7 | D-6 | P-7, P-19, P-20 | `test_pydantic_ai_engine`, `test_openai_mcp_tool_loop`, `test_prompt_catalog` |
| R-8 | D-8 | P-9 | `test_numeric_verification` |
| R-9 | D-9 | P-10 | `test_form_definitions_and_validation` |
| R-10 | D-10 | P-11 | `test_job_runner`, `test_api`, `test_operational_hardening`(멱등성·429) |
| R-11 | D-10 | P-11 | `test_multi_form_workflow` |
| R-12 | D-11 | P-12 | `test_recording_sessions`, `test_recording_time` |
| R-13 | D-12 | P-13 | `test_template_and_draft_review_api` |
| R-14 | D-12 | P-13 | `test_draft_finalize_and_pdf` |
| R-15 | D-13 | P-14 | `test_document_store`, `test_operational_hardening` |
| R-16 | D-14 | P-15 | `test_internal_stt_api` |
| R-17 | D-15 | P-16 | `test_api` |
| R-18 | D-16 | P-17 | `test_observability` |
| R-19 | D-17 | P-18, P-19 | `test_model_eval`, `test_smoke_test`, `scripts/smoke-test.sh` |
