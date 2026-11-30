# Claude용 설계·구현 지침 (Skill)

기존 GPT용 설계·구현 지침을 Claude Code skill 구조로 옮긴 것이다. 대상 모델은 Claude Opus 5.5와 Claude Fable 5.2다.

## 구성

```
.claude/skills/
├── README.md
├── design-docs/                     # 요청 → 문서 3종
│   ├── SKILL.md
│   └── references/templates.md      # 문서별 섹션·표 형식
└── implement-from-design-docs/      # 문서 3종 → 구현·검증
    ├── SKILL.md
    └── references/report-template.md
```

두 skill은 `R-*`(요구사항) → `D-*`(설계 결정) → `P-*`(구현 Step) ID 체계로 연결된다. `design-docs`가 만든 문서를 `implement-from-design-docs`가 그대로 입력으로 쓴다.

## 사용

이 폴더는 프로젝트 skill 위치이므로 저장소를 받으면 별도 설치 없이 바로 인식된다. 요청 내용에 따라 자동으로 선택되며, `/design-docs`, `/implement-from-design-docs`로 직접 호출할 수도 있다.

다른 프로젝트에서도 쓰려면 개인 skill 위치로 복사한다. 단, 두 skill에는 이 저장소 전용 내용(`docs/` 문서 관례, `eval/` 골든셋, 환자 데이터 취급)이 있으므로 복사한 뒤 그 부분을 고친다.

```bash
cp -R .claude/skills/design-docs .claude/skills/implement-from-design-docs ~/.claude/skills/
```

## 원본 대비 바꾼 점과 이유

| 변경 | 이유 |
|---|---|
| 본문(SKILL.md)과 템플릿(references/)을 분리 | skill 본문은 호출될 때마다 컨텍스트에 들어간다. 표 형식은 문서를 쓸 때만 읽으면 되므로 분리해 토큰을 줄였다. |
| GPT-5.6 / Astra 전용 섹션 삭제 | 다른 모델의 행동을 보정하던 문장은 Claude에서는 근거 없는 규칙이 된다. |
| "내부적으로만 수행하고 추론은 출력하지 않는다" 삭제 | 현재 Claude는 thinking이 항상 켜져 있고 추론을 따로 처리한다. 추론을 지시하거나 숨기라는 문장은 필요 없다. |
| 금지 규칙마다 이유를 붙이고 강조 표현을 줄임 | 현재 Claude 모델은 지시를 문자 그대로 강하게 따른다. 이유 없는 금지와 과한 강조는 지나치게 보수적인 행동을 만든다. |
| 승인 필요 행위와 승인 없이 해도 되는 행위를 모두 명시 | Fable 5.2는 승인 규칙을 적힌 그대로 적용한다. 범위가 모호하면 재시도·로컬 테스트 같은 일상 작업까지 멈추고 묻는다. |
| 구현 skill에 "끝까지 진행하기" 섹션 추가 | Fable 5.2는 긴 작업에서 남은 일 목록만 남기고 멈추는 경향이 있다. 보통의 장애물과 의도된 차단 요소를 구분해 계속 진행하게 한다. |
| 코드 소유 관계 명시("사용자가 소유, 필요한 만큼만 변경") | 원본의 최소 변경 원칙과 맞추기 위함이다. Fable 5.2는 이 문장이 없거나 반대일 때 구조 변경 범위가 달라진다. |
| subagent 사용 조건에 비용을 먼저 적음 | 위임을 권하는 문장이 있으면 Fable 5.2는 subagent를 쉽게 늘린다. 독립적이고 큰 작업에만 쓰도록 했다. |
| 최종 보고 작성 기준 추가 | 보고서를 읽는 사람은 작업 과정을 보지 못했다는 전제로, 결론 먼저·자체 완결적으로 쓰게 했다. |
| 이 저장소 맥락 소량 반영 | 기능별 접두사 문서(`docs/benchmark_*.md`), 골든셋 위치(`eval/`), 환자·간호 데이터의 개인정보 취급을 명시했다. |

## 권장 실행 설정

- 문서 작성(`design-docs`): effort `medium`~`high`
- 구현(`implement-from-design-docs`): effort `high`. `xhigh`는 효과가 측정된 어려운 작업에만 쓴다.
- Opus 5.5의 기본 effort는 `medium`이므로, 긴 구현 작업은 세션에서 effort를 명시적으로 올리는 것이 좋다.

## 유지 관리

- Codex용 지침은 [설계 문서 작성](../../.agents/skills/generate-docs-from-request/SKILL.md)과 [설계 문서 기반 구현](../../.agents/skills/implement-from-design-docs/SKILL.md)에 있다. 두 환경에 공통으로 적용할 규칙을 수정할 때는 Codex용 지침도 함께 확인한다.
- 규칙을 추가할 때는 "최근 대부분의 세션에 도움이 되는가"를 먼저 따진다. 한 번의 실수를 영구 규칙으로 만들면 skill이 점점 보수적으로 변한다.
