# M0 가정 검증 결과 (2026-12-08)

`PRD-forgeai-final.md` 18장의 가정을 공식 문서와 웹 검색으로 확인한 결과이다. 실제 API 키로 호출해 본 항목은 없다(6번, 3번의 실측 부분은 M1 이후).

## 요약

| # | 가정 | 결과 | PRD 영향 |
|---|---|---|---|
| 1 | Agent SDK 서브에이전트/ultracode 노출 | **확인됨.** 서브에이전트는 SDK로 사용 가능. 앱의 ultracode 키워드 자체는 SDK 옵션이 아니고, 대신 TypeScript SDK에 `Workflow` 도구가 있음(Python은 해당 내용 미확인) | claude_sdk 워커는 서브에이전트 활용 가능. 병렬 오케스트레이션은 자체 구현(이미 설계됨) |
| 2 | 구독 로그인 자동 호출 약관 | **불허(원칙적).** "승인받지 않은 제3자 개발자는 claude.ai 로그인이나 구독 한도를 자기 제품에 제공할 수 없다. API 키 인증을 쓰라"고 명시 | claude_sdk 워커는 **API 키 전용**으로 확정 |
| 3 | NVIDIA 무료 제한 | **부분 확인.** 공식 수치 미공개, 커뮤니티 보고 기본 약 40 RPM, 모델별로 다르고 계정 화면(상단 우측)에 표시. 크레딧제는 폐지되고 속도 제한제로 운영 | 기본 동시성/요청 한도를 보수적으로(사용자 확인값 40 RPM 기준), 429 백오프+폴백 필수. 실측은 키 발급 후 |
| 4 | 외부 CLI 에이전트 헤드리스 지원 | **대체로 가능**(아래 표). 단 버전별 차이가 커서 어댑터 구현 시 설치 버전으로 재확인 | cli_agent 워커 후보: Codex, OpenCode, Pi, Hermes, OpenClaw 모두 가능성 있음 |
| 5 | 소형 모델 도구 호출 준수율 | 미검증(M3 이후 실측) | 변경 없음 |
| 6 | Windows git worktree | 미검증(M2 프로토타입) | 변경 없음 |

## 1. Claude Agent SDK

출처: https://code.claude.com/docs/en/agent-sdk/overview , https://code.claude.com/docs/en/agent-sdk/subagents

- Python/TypeScript 라이브러리. Claude Code의 도구, 에이전트 루프, 권한, 훅, 서브에이전트, MCP, 세션을 그대로 제공. 다른 언어는 `claude -p --output-format json` 서브프로세스로 호출.
- 서브에이전트: `ClaudeAgentOptions(agents={...: AgentDefinition(description, prompt, tools, model, maxTurns, effort, ...)})`. 서브에이전트별 모델(`opus/sonnet/haiku/fable` 또는 전체 ID), 도구 제한, 컨텍스트 격리(부모 대화는 전달 안 됨, 최종 메시지만 반환), 병렬 실행 지원.
- 통제 장치: `max_budget_usd`(비용 상한), 서브에이전트 깊이(`CLAUDE_CODE_MAX_SUBAGENT_SPAWN_DEPTH`, 기본 3), 동시 수(`CLAUDE_CODE_MAX_CONCURRENT_SUBAGENTS`, 기본 20 이상), `maxTurns`.
- ultracode: 공식 문서에 "ultracode가 활성화된 세션은 동시 서브에이전트 제한에서 제외"라고 언급될 뿐, SDK 옵션으로 켜는 방법은 이 조사에서 확인하지 못함. 대규모 오케스트레이션용 `Workflow` 도구는 TypeScript SDK(v0.3.149+)에서 사용 가능하다고 문서화됨. Python SDK의 동등 기능은 미확인.
- **브랜딩**: "Claude Code"/"Claude Code Agent" 명칭과 Claude Code를 흉내 낸 시각 요소는 사용 금지. "Claude Agent", "{YourAgentName} Powered by Claude"는 허용. → 제품 UI/문서에서 "Claude Code"를 제품 이름이나 모방 형태로 쓰지 말 것.
- 약관: Anthropic Commercial Terms 적용.

### 설계에 주는 의미
- claude_sdk 워커 구현은 현실적이고, 서브에이전트 모델/도구/턴/비용 제한을 우리 라우터와 Gateway 정책에 매핑할 수 있다.
- **주의**: SDK 서브에이전트는 SDK 내부 Claude 모델만 쓴다. 비Claude 모델(무료 모델 등)을 서브에이전트로 쓰려면 우리 native 워커를 써야 한다. 즉 "모델 혼합 오케스트레이션"은 우리 오케스트레이터의 몫이다(PRD 설계와 일치).
- **주의**: SDK 에이전트는 자체 도구(Read/Edit/Bash)와 권한 체계를 가진다. 우리 Gateway를 통과시키려면 SDK의 권한/훅(`hooks`, `permissions`)에 Gateway를 연결하거나, 격리 worktree 안에서만 실행시키고 결과를 Diff로 받는 방식이 필요하다. M8에서 설계 확정.

## 2. 구독 로그인 약관

출처: Agent SDK overview 문서의 공지

> 사전 승인이 없는 한, Anthropic은 제3자 개발자가 자사 제품(Claude Agent SDK로 만든 에이전트 포함)에 claude.ai 로그인이나 rate limit을 제공하는 것을 허용하지 않는다. 대신 API 키 인증을 사용하라.

→ 이 제품의 claude_sdk 워커와 Anthropic 어댑터는 **사용자 본인의 API 키**만 지원한다. 구독 로그인 연동은 구현하지 않는다. (사용자가 본인 PC에서 자기 구독의 Claude Code CLI를 직접 쓰는 것과 다른 문제이므로, 이 점은 사용자에게 안내한다. 법적 해석은 하지 않으며 약관 원문을 따른다.)

## 3. NVIDIA build 무료 체험

출처: NVIDIA 개발자 포럼 다수 글(예: https://forums.developer.nvidia.com/t/is-nim-free/369368 , https://forums.developer.nvidia.com/t/nvidia-nim-faq/300317 )

- 공식 수치 비공개. 커뮤니티 보고: 기본 40 RPM, 429 발생, 증액 요청 다수.
- NVIDIA 직원 답변: 크레딧제가 아닌 속도 제한제, 모델별로 다르며 동시 사용자 수에 영향, 계정 상단 우측에서 확인.
- 이용 약관: API Trial Terms of Service(체험용). 상용/대량 사용은 유료/엔터프라이즈 경로.
- 설계 반영: 모델별 속도 제한 설정값(기본 보수적), 429 시 Retry-After 준수+지터 백오프, 폴백 체인, 병렬도 상한. 실제 RPM은 사용자가 계정에서 확인해 설정에 입력.

## 4. 외부 CLI 에이전트 헤드리스 실행

| 에이전트 | 헤드리스 명령(조사 결과) | JSON 출력 | 비고 |
|---|---|---|---|
| Claude Code | `claude -p "<prompt>" --output-format json` | 있음 | 구독 로그인 사용 시 약관 문제(2번). API 키만 |
| Codex | `codex exec "<prompt>"` | `--json` (JSON Lines 이벤트) | 기본 read-only 샌드박스, `--sandbox workspace-write`, 비대화형은 `--ask-for-approval never`, `--full-auto`는 제거됨. 위험 우회 플래그는 격리 환경에서만 |
| OpenCode | `opencode run "<prompt>"` | `--format json` (NDJSON) | `--model provider/model`, 문서상 run은 권한 자동 승인(제3자 설명, 검증 필요). 구버전 Go 프로젝트(opencode-ai/opencode)와 플래그가 달라 혼동 주의 |
| Pi | 인터랙티브/print/JSON/RPC 모드, TypeScript SDK 제공 | 있음(JSON 모드) | 패키지명이 버전별로 바뀜(@mariozechner → @earendil-works). 기본 도구 read/write/edit/bash, 서브에이전트 없음 |
| Hermes Agent | `hermes chat -q "<query>"` 또는 `-z`, `--oneshot`, `--query-file` | 확인 안 됨 | 비TTY 입출력이면 자동 원샷 |
| OpenClaw | `openclaw agent exec "<prompt>"` (`--json`, `--cwd`, `--message-file`) | `--json` | 종료 코드 0/1/2, 버전별 인터페이스 변동 큼 |

주의
- 위 정보는 웹 검색 결과이며 일부는 제3자 미러/버전 스냅샷이다. **어댑터 구현 시 사용자 설치 버전으로 `--help`와 공식 문서를 재확인**한다.
- 이들 CLI는 대개 자체 권한 체계가 있어 우리 Gateway와 이중이다. 모든 cli_agent 워커는 **격리 worktree에서만 실행**하고, 결과를 Diff로 받아 우리 승인 흐름을 거치게 한다.
- 이 CLI들이 각자 자기 모델/키를 쓰므로 비용 집계가 어렵다. cli_agent 워커의 비용은 "추정/미집계"로 표시한다.

## 결정/변경 사항 (PRD에 반영)
1. claude_sdk 워커와 Anthropic 어댑터: **API 키 전용**.
2. 제품명/UI에 "Claude Code" 사용 금지, 모방 시각 요소 금지(ForgeAI는 가칭이므로 이 규칙과 충돌하지 않음).
3. NVIDIA 한도는 **사용자 확인: 40 RPM**. 기본 설정값 40 RPM, 클라이언트는 여유를 두어 약 36 RPM(90%)으로 스로틀하고 429 시 Retry-After 준수.
4. cli_agent 후보를 Codex, OpenCode 우선(헤드리스+JSON 확인), Pi/Hermes/OpenClaw는 후순위.
5. 미확인으로 남김: ultracode의 SDK 노출 방식(특히 Python), 소형 모델 도구 호출 준수율, Windows worktree 동작.

## 다음 단계 (M1 시작 전 사용자 확인 필요)
- 실측용 API 키 준비 여부(NVIDIA, 그리고 쓸 경우 Anthropic/Gemini). 키는 환경변수로만 제공.
- M1 구현을 이 저장소(`/home/user/claud`)에 할지, 별도 저장소/디렉터리에 할지(현재 저장소에는 LearnBox 프로젝트가 있음).
