# 자체 언어 모델(SLM) 추가 기능 진행 현황

기준: Qwen 같은 독립형 대화 AI를 목표로 한다. Colab CPU·T4·TPU에서 외부 AI·웹 검색·RAG 없이 동작해야 한다.
이미 있던 기능은 새로 만들지 않고 개선했다. 표시: ✅ 구현 · 🟡 일부 · ⬜ 아직.

## 1단계 (완료): 대화 가능한 자체 모델의 핵심

| 분류 | 항목 | 상태 | 위치 |
|---|---|---|---|
| 1. 자체 언어 모델 | 자체 BPE · 바이트 폴백(바이트 수준) · 어휘 크기 지정 | ✅ | `learnbox/bpe.py` |
| | 한국어 특화 사전 분할(한글·라틴·숫자·기호) | ✅ | `bpe.pre_tokenize` |
| | 대화 특수 토큰(`<|system|>` `<|user|>` `<|assistant|>` `<|end|>`) | ✅ | `bpe.CHAT_SPECIALS` |
| | Decoder-only · RoPE · RMSNorm · SwiGLU · GQA · SDPA · Weight Tying | ✅ | `learnbox/slm.py` |
| | QK Normalization · Sliding Window Attention · KV Cache | ✅ | `slm.py` |
| | 문맥 길이 확장(생성 중 RoPE 표 확장, 다시 채우기) | 🟡 | 학습 문맥 점진 확장은 아직 |
| | 구조 사용자 지정 · 파라미터 자동 계산 · 규모별 구조 자동 설정 | ✅ | `resolve_arch` · `count_params` · `auto_arch` |
| | 어휘 늘리기(기존 가중치 보존) | ✅ | `SLM.resize_vocab` |
| | 점진적 모델 확장(층·너비 늘리기) | ⬜ | |
| 2. 학습 | 무작위 가중치 사전 학습 · 지속 사전 학습 | ✅ | `slm.train(init_from=)` |
| | SFT(전체 가중치) · 선택적 레이어 학습 · 망각 방지 복습 | ✅ | `learnbox/slm_chat.py` |
| | 자체 모델 LoRA/QLoRA · DPO · RLVR · 증류 · 자기 학습 · 커리큘럼 | ⬜ | 2단계 |
| 5. 대화 | 스트리밍 · 다중 턴 · 시스템 프롬프트 · 이름·성격·말투 | ✅ | `/api/chat/stream` · [대화] 탭 |
| | 생성 중단 · 재생성 · 이어서 생성 · 복사 · 내보내기 · 기록 저장(브라우저) | ✅ | `web/app.js` |
| | 문맥 자동 압축 · Markdown 코드 블록 · 모델 전환 | ✅ | `slm_chat.fit_history` |
| | 대화 기록 검색 · 제목 자동 생성 · 분기 · 질문 수정 · 수식 · JSON 출력 | ⬜ | 2단계 |
| 6. 생성 엔진 | Temperature · Top-K · Top-P · Min-P · Typical · Greedy · Beam | ✅ | `slm.sample_next` · `beam_search` |
| | Repetition · Frequency · Presence 벌점 · no-repeat n-gram | ✅ | |
| | 최대·최소 토큰 · 종료 문자열 · 반복 감지 · 무한 생성 방지 · 문장 끝맺음 | ✅ | `GenConfig` |
| | 문법 제한 생성 · Speculative Decoding | ⬜ | |
| 7. 학습 데이터 | 정체성 대화 · 문서 규칙 합성 대화 · 품질 검사 · 직접 편집 · 버전 관리 | ✅ | `slm_chat` · `/api/slm/sft-data` |
| | 수학·논리·코딩 문제 생성과 자동 검증 · 선호도 데이터 | ⬜ | 2단계 |
| 8. 데이터 품질 | 정확한 중복 제거 · Unicode 정규화 · 특수문자 정리 · 95/4/1 분리 · 토큰 수 | ✅ | `slm.prepare` |
| | 유사 문서 제거 · 개인정보 제거 · 언어 감지 · 품질 점수 | 🟡 | 기존 9-10 자료 정제와 연결 필요 |
| 9. 학습 최적화 | AdamW · Fused AdamW 검사 · Warmup · Cosine · 누적 · Clipping · Gradient Checkpointing | ✅ | `slm.train` |
| | 혼합 정밀도 · NaN/Inf · 폭주·소실 감지 · Early Stopping · 최적 가중치 · 토큰/초 · ETA | ✅ | `TrainMonitor` |
| | 배치 자동 최적화 · 데이터 패킹 · 하이퍼파라미터 탐색 · 8비트 옵티마이저 | ⬜ | |
| 10~12. 장치 | CPU FP32 · 스레드 제한 · T4 FP16+GradScaler · TPU BF16 · Pinned Memory | ✅ | `accel` 재사용 |
| | VRAM 기반 배치 · TPU 재컴파일 최소화 · INT8/INT4 추론 | ⬜ | |
| 13. 저장·복구 | 시간·단계 체크포인트 · 옵티마이저·학습률·난수 상태 · SHA-256 · 손상 시 이전 저장 복구 | ✅ | `_save_ckpt` · `load_checkpoint` |
| | Drive 저장(코랩 설정) · CPU·GPU·TPU 간 재개 | ✅ | 기존 기능 |
| | 체크포인트 압축 · 비동기 저장 | ⬜ | |
| 16. 모델 관리 | PyTorch · Safetensors 저장 · SHA-256 · 학습 이력(info.json) | ✅ | `slm.save_model` |
| | ONNX · GGUF · 양자화 · 병합 · 가지치기 · 모델 카드 · ZIP | ⬜ | 2단계 |
| 19. 독립성 | 외부 가중치·토크나이저 없음 기록 · 초기화 기록 · 가중치 해시 | ✅ | `info.init` · `info.sha256` |

## 2단계 (완료): 추론 · 고급 학습 · 평가 · 내보내기

| 분류 | 항목 | 상태 | 위치 |
|---|---|---|---|
| 4. 추론 모드 | Instant · Thinking Low/Medium/High/Extra High · Auto · 난이도 자동 판단 | ✅ | `learnbox/slm_reason.py` |
| | 추론 토큰 예산 · 최대 시간 · 과정 표시 · 후보 비교 · 반복 횟수 제한 · 조기 종료 | ✅ | |
| | 추론 중 오류 감지 · 답변 전 자체 검토(계산식 검증) · 불확실성 표현 · 답변 보류 | ✅ | |
| | 추론 모드별 성능 평가 | 🟡 | 평가에 모드 비교 추가 예정 |
| 7. 데이터 | 수학·논리 문제 자동 생성 · 정답 자동 검증 · 정답/오답 비교 · 선호도 데이터 · 합성 비율 제한 | ✅ | `learnbox/slm_tasks.py` |
| | 코딩 문제 · 코드 실행 검증 | ⬜ | |
| 2. 학습 | DPO · RLVR(GRPO 방식, KL 벌점) | ✅ 실험 | `learnbox/slm_rl.py` |
| 15. 평가 | 퍼플렉시티 · 수학·논리 · 지시 수행(형식) · 정체성 · 한글 비율 · 반복 · 암기 · 개인정보 · 속도 · 첫 토큰 · 버전 비교 | ✅ | `learnbox/slm_eval.py` |
| 16. 내보내기 | ONNX(검증) · FP16 · BF16 · INT8/INT4 가중치 양자화 · 양자화 전후 비교 · CPU INT8 추론 | ✅ | `learnbox/slm_export.py` |
| | 모델 카드 · ZIP · 독립 실행형 추론 코드 | ✅ | |
| | GGUF · 병합 · 가지치기 | ⬜ | |

## 속도·정확성 최적화 (완료)

| 항목 | 상태 | 위치 |
|---|---|---|
| torch.compile · VRAM 기반 배치 자동 설정 · 메모리 부족 자동 대응 · 문맥 길이 점진 확장 | ✅ | `slm.train` · `probe_batch` |
| 학습률 자동 탐색(하이퍼파라미터 탐색) | ✅ | `slm.search_lr` |
| 유사 문서 제거(MinHash·LSH) · 저품질 제거 · 언어 감지 · 보이지 않는 문자 제거 | ✅ | `learnbox/slm_quality.py` |
| Speculative Decoding (자체 소형 보조 모델, Greedy 결과 동일) | ✅ | `slm.generate_speculative` |
| 추론 최적화: QKV 합치기 · 복사 없는 GQA · 합쳐진 RMSNorm · Top-K 안 샘플링 | ✅ | `slm.py` |
| 생성 프리셋 · 대화 CPU INT8 · 다중 턴 문서 합성 대화 | ✅ | |

## 3단계 이후 (예정)

- 자체 모델 LoRA, 자기 증류, 커리큘럼, 점진적 모델 확장
- 코딩 문제와 코드 실행 검증, 유사 문서 제거·개인정보 제거 연결
- 학습 대시보드(실시간 손실 그래프·하드웨어 사용량), 체크포인트 관리 화면
- 연구 기능(MoE, SSM, NAS 등)은 실험용으로 따로 검증한다.

※ 강화학습, MoE, 고급 추론 모드, 자기 학습은 실험 기능이다. 실제로 지능이 나아지는지는 평가로 따로 확인해야 한다.
