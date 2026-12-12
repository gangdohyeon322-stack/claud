# ForgeAI 인수인계 (오케스트레이터 세션 상태, 2026-12-12)

> 새 세션/압축 후 이 문서를 먼저 읽고 이어서 진행한다. 사용자는 한국어로 대화한다(코드·주석·커밋 메시지는 영어). 오케스트레이터 세션 ID: `session_01MXFXa78sgxQZPBvTkE1Qrs`.

## 1. 제품과 저장소
- **ForgeAI**: 터미널(CLI/TUI) 기반 다중 에이전트 코딩 어시스턴트(Python 3.11+, Windows 우선). 유료/무료 모델을 역할별로 섞고, Solo/Team/(예정) Swarm 모드, Gateway 승인 구조(격리 작업공간 + Diff 승인 후에만 프로젝트 반영)가 핵심. 최종 PRD: `docs/PRD-forgeai-final.md`. 가정 검증: `docs/M0-verification.md`.
- 저장소: `gangdohyeon322-stack/forgeai`(비공개). 로컬 체크아웃 `/home/user/forgeai`(venv `.venv`). 다른 저장소 `claud`(LearnBox)는 이 작업과 무관.
- 마일스톤: M1 모델 어댑터(+RPM 사용자 설정), M2 Gateway/격리/반영·undo, M3 Solo 에이전트+`forge` CLI, M4 Team 모드, M5 라우터·비용·예산·폴백(+고정 모델은 사용자가 `fallback`을 적은 경우에만 폴백). **남은 로드맵**: M6 Swarm+통합 모델(Opus high 추천), M7 TUI·명시적 세션, M8 외부 워커(Claude Agent SDK는 API 키 전용), M9 안정화·Windows 패키징.

## 2. 브랜치 상태
| 브랜치 | 내용 | 테스트 |
|---|---|---|
| `main` | M1~M5 + 고정 모델 폴백 + 리뷰 결과 문서(`e6978a4`) | 951 |
| `review-fixes` | main + 수정 묶음 B(7), A(9), B2(6), A2(3). 헤드 `7e96066` | 1318 (세션 보고) |
| `m2-gateway`, `m3-solo`, `m4-team`, `smoke-nvidia` | 이미 main에 합쳐진 옛 브랜치(smoke-nvidia는 보고서만) | 정리 대상(사용자 승인 필요) |
- `review-fixes`는 **아직 main에 합치지 않았다**(Haiku 재검토 후, 사용자 승인 필요).
- 간헐 실패 테스트: `test_m3_sigint`(부하 시 한 번 시간 초과, 단독 실행은 통과).

## 3. 사용자 선호와 합의된 작업 규칙
- 비용 의식이 강함. 사용량을 자주 묻고 5시간 사용 한도에 한 번 걸렸다. **묶음/단계마다 시작 전 승인**을 받고, 모델·노력은 **사용자가 정한다**(추천은 제시). ultracode/Workflow는 지금은 쓰지 않는다(필요 시 사용자가 허용).
- 에이전트/세션이 끝날 때마다 **토큰·비용을 보고**하고(서브에이전트는 task-notification의 `subagent_tokens`, 세션은 get_session의 usage), 예상의 2배를 넘으면 멈추고 묻는다.
- 오류·실패는 숨기지 않고 보고한다. 에이전트의 "문제 없음"은 약하게 받아들이고, 발견은 재현 전까지 "미확인"이라고 표시한다.
- 수정 세션 규칙(문서 `docs/REVIEW-haiku-m1-m5.md`): 항목마다 실패 테스트 먼저, 재현 안 되면 고치지 않고 보고, 최소 변경, 기존 단언문 변경 금지, 안전 약화 금지, 항목당 커밋, `review-fixes`에 쌓기(main 푸시 금지, PR 금지), 하위 에이전트·Workflow 금지, 끝나면 한국어 보고.
- 커밋 트레일러(2줄): `Co-Authored-By: Claude <모델> <noreply@anthropic.com>` + `Claude-Session: https://claude.ai/code/session_01MXFXa78sgxQZPBvTkE1Qrs`.
- 검증은 수정 세션이 아니라 **Haiku**로 한꺼번에 한다(아래 6절).
- 새 앱 현황판(아티팩트) `https://claude.ai/artifact/Fiukkk4dsYLLUSxdA1phmv`(slug `7739f264-f7c2-41e9-9dea-0f5041825545`)를 에이전트/세션이 끝날 때마다 갱신한다: `docs/orchestration/status-page/{index.html,data.json}`가 원본, `data.json`만 고쳐 `publish_files`(patch, `base_version`은 `get_artifact`로 최신값 확인)로 올린다. (빈 "Data" 유형 아티팩트 `9V6UZGSkvuxqUBUMD8J43r`는 불필요: 사용자 요청 시 삭제.)

## 4. 수정 묶음 진행표 (원본: `docs/REVIEW-haiku-m1-m5.md`)
Haiku 리뷰 12명(M1~M5, 합계 1,683,432 토큰): 77건(치명1/높음16/중간31/낮음29), 66건 재현. 원인 묶음 10개로 수정한다.
| 묶음 | 내용 | 상태 | 모델 | 비용 |
|---|---|---|---|---|
| B | SAFE 명령이 보호 파일을 읽음 (치명 포함) | **완료 7/7** | Opus high | 미집계 |
| A | 승인 화면 무결성 | **완료 9/9** | Opus medium | 미집계 |
| B2 | git 내용 출력 blob 기준 판별 등 6건 | **완료** | Opus medium | 미집계 |
| A2 | 보이지 않는 문자·예외 출력·오탐 3건 | **완료** | Sonnet high | 약 $2.27 |
| D | 프로젝트 설정으로 한도·신뢰 약화, 예산·가격 무결성 (#2 nan, #17, #46, #47, #48, #63, #75, #76, #77) | **대기** (모델 미정, 추천 Opus high) | | |
| E | Team 거짓 성공 (#14, #15, #16, #45, #71, #73, #74) | 대기 | | |
| C | 비밀 값 가리기 (#11, #12, #13, #19, #24, #27, #36) + 이름 바뀐 .env를 `cat`/`read_file`로 읽는 경우(B2 잔여) | 대기 | | |
| H | 반영 기록 서명(#4), apply↔diff digest 묶기(#34), undo --session(#35), 잘림 정책(#10 #25 #29), 작업공간 생성/정리 | 대기 | | |
| F | 취소·멈춤·자원 (#7, 37~40, 42, 43, 65~68, 70) | 대기 | | |
| G1 | 속도 제한기 (#3, 22, 23, 54~57) | 대기 | | |
| G2 | 공급자 스트림 견고성 (#18, 20, 21, 49~53) | 대기 | | |
| I | 패치 엔진 정확성 (#30, 31, 32, 60, 61) | 대기 | | |
| L | 남은 독립적인 낮음 (안전 핵심 파일 제외) | 대기 | Haiku (xhigh, 미지원이면 high) | |
- 정책 결정(승인됨): #22 모델별 RPM은 공급자 한도와 합산, #34 apply는 diff digest에 묶기, #48 가격 모르는 호출은 USD 알림만·토큰 한도는 항상 적용, #40 수정이 있었으면 진행 없음 감지 초기화, #45 Tester는 지정한 테스트 명령만 성공 인정, #4 journal은 프로젝트 밖 키로 서명.
- 수정 세션 생성 방법: `create_session`(source_url=forgeai, `source_revision`="review-fixes", `outcome_branch`="review-fixes", model/effort는 사용자가 정한 값). 프롬프트는 이전 세션들을 본떠 `docs/REVIEW-haiku-m1-m5.md`의 규칙과 해당 항목 번호를 가리키고, 최종 보고서 항목(고침/재현 안 됨/보류, 테스트 수, 단언문 변경, 미검증, 잔여 위험, 결정 필요)을 요구한다. 이미 끝난 수정 세션들: B `session_01MXFXa5dreyRrA5daJi67ir`, A `session_01MXFXa8o8rccA6zVTLu2Hwg`, B2 `session_01MXFXa9ZWq3YGLLL3Mp6Wcv`, A2 `session_01MXFXa8S7ZNEgJEJ2p6RJUQ`(보관 처리 안 함).

## 5. 대기 중인 사용자 결정 (순서)
1. **B2·A2 수정분 Haiku 재검토 승인**(V2/RB2/RA2, medium, 순서대로, 에이전트별 토큰 보고). 예상 약 40만 토큰·수십 센트.
2. **경로 정책(`paths.py`)**: 비-Cf 채움·빈 점자 계열(U+3164, 115F/1160, FFA0, 2800, 034F, 17B4/5, 180B~E)이 든 경로 거부 여부. 추천: 거부하고 U+3000/NBSP는 표시 이스케이프만.
3. **잘림 정책(#10 #25 #29)**: 알림+전체 단어 승인으로 충분한가, 아니면 `forge diff --full`의 digest 없이는 승인 불가로 할 것인가(묶음 H에서 #34와 함께). 현재 구현은 전자.
4. **묶음 D의 모델**(추천 Opus 5.5 high) 및 이후 묶음 순서 E → C → H → F → G1 → G2 → I → L. 각 묶음 시작 전 승인.
5. `review-fixes` → `main` 합치기(재검토 후 승인), 옛 브랜치 정리, 아티팩트 정리.

## 6. Haiku 검증 절차 (재사용)
- 프롬프트 원본: `docs/orchestration/prompts/` (리뷰 12개 영역 프롬프트 + V/RB/RA 검증 프롬프트). 검증 대상 브랜치의 새 clone 사용: `git clone --branch review-fixes https://github.com/gangdohyeon322-stack/forgeai <scratch>/rf-check`, venv 만들고 `pip install -e ".[dev]"`; 프롬프트 안의 경로·헤드 커밋을 새 값으로 바꿔 쓴다.
- 구성: V(기계적 확인: 전체 테스트, 기존 단언문 변경 여부, 재현 스크립트 재실행, 평소 명령/평범한 승인 화면 회귀), RB(우회·오탐 탐색 B 계열), RA(A 계열). Haiku 5.5 medium(노력 지정은 사용자 합의 값), 읽기 전용, 한 번에 하나, `Agent` 도구로 `model: "haiku"`, `run_in_background`. 에이전트 결과는 JSON 파일(임시 폴더)과 요약으로 오고, 끝나면 task-notification에 `subagent_tokens`가 온다.
- 이번 검증(B, A분) 결과: 테스트 1150 통과, 단언문 변경 0, 재현 16건 중 13건 해결/3건 정책 부분; 새 문제 8건 → B2, A2로 처리. 원본 `docs/review-haiku-m1-m5/verification/`.
- Haiku는 심각도를 한쪽으로 치우치게 매기는 경향(승인 화면 위조는 낮게, journal 위조는 높게)이 있어 제가 재평가한다. 기계적 결과(테스트 수 등)는 신뢰, "우회 못 찾음"은 약하게.

## 7. 키·환경 메모
- 실제 모델 스모크 테스트(`scripts/smoke_*.py`)는 **한 번도 성공하지 못했다**. NVIDIA 키(`nvapi-…`)가 환경의 Network secrets에서 `api.openai.com` 칸에 잘못 들어갔고 `integrate.api.nvidia.com` 칸 값은 잘못되어 프록시가 헤더를 덮어써 401. 사용자가 환경 설정에서 **두 항목을 삭제**하고 환경 변수 `NVIDIA_API_KEY`(선택: `ANTHROPIC_API_KEY`)에 키를 넣고 **새 세션**을 열어야 한다. Claude 키는 Network secrets에 못 넣고 환경 변수만 가능. 키는 채팅에 붙이지 않는다.
- NVIDIA build 무료 한도는 사용자 확인 기준 **40 RPM**(설정 가능, `safety_margin` 0.9).
- 사용 한도: 5시간 한도 한 번 걸림(Sonnet/Opus 동시 40여 개일 때). 지금은 한 번에 한 세션/에이전트.
- Windows 실행·실제 터미널 렌더링은 한 번도 검증하지 못했다(분류기·문자열 수준만). 사용자 PC 검증 체크리스트는 `docs/M2-design.md` 13절.

## 8. 이어서 할 일 (제안 순서)
1. 사용자에게 5절 1~2번 확인 → B2·A2 Haiku 재검토 → 결과 보고·현황판 갱신.
2. 5절 4번(D 모델 등) 승인 → 묶음 D 세션 → … (묶음마다 승인).
3. 모든 묶음 후 최종 Haiku 재검토 → `main` 합치기 승인 → M6 시작 시점 결정.
