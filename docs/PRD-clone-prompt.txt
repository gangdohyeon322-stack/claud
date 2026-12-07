# LearnBox 복제용 PRD 프롬프트 (다른 AI 모델에게 그대로 붙여 넣는 문서)

## 사용 방법 (사람이 읽는 부분)

1. 아래 `=====` 사이의 본문 전체를 AI 모델의 첫 메시지로 붙여 넣습니다.
2. 가능하면 이 저장소의 `README.md`, `docs/PRD.md`, `docs/SPEC.md`, `docs/PRD-chatbot.md`, `docs/PRD-tpu-training.md`, `docs/SPEC-pause-resume.md`를 같이 첨부합니다. 본문은 "첨부 문서가 있으면 그것이 우선"이라고 정해 두었습니다. 첨부가 없어도 본문만으로 만들 수 있게 핵심 수치를 모두 적었습니다.
3. 한 번에 다 만들라고 하지 말고, 본문 끝의 **단계(Phase)** 순서대로 한 단계씩 시키세요. 단계마다 테스트가 통과하는지 확인하고 다음으로 넘어가세요.
4. 결과 비교는 본문 끝의 **수락 기준(체크리스트)** 으로 합니다. 같은 체크리스트를 모든 모델에 똑같이 적용하세요.
5. API 키나 PIN 같은 비밀값은 프롬프트에 넣지 마세요.

=====

# 역할과 목표

너는 시니어 풀스택 엔지니어다. 아래 요구사항대로 **LearnBox**라는 한국어 개인용 학습 도구를 처음부터 구현한다.
목표는 "기존 LearnBox와 기능·화면·명령·설정·수치가 최대한 같은 프로그램"이다. 새로운 기능을 임의로 추가하거나 빼지 마라. 모호하면 질문하지 말고 아래의 기본값을 따르고, 판단한 내용은 `DECISIONS.md`에 한 줄씩 적어라.

## 작업 규칙

- 한 번에 한 단계(Phase)만 한다. 단계가 끝나면 변경한 파일 목록, 실행한 테스트와 결과, 남은 문제를 보고하고 멈춘다.
- 테스트를 실제로 실행해서 통과를 확인한 것만 "통과"라고 보고한다. 실행하지 못한 것은 "실행 못 함"이라고 쓴다.
- 사용자 화면의 모든 글자는 **한국어**다. 코드 식별자와 주석은 영어나 한국어 어느 쪽이든 좋지만 한 가지로 통일한다.
- API 키, PIN, 토큰을 코드·로그·예시에 넣지 마라. 설정 파일과 환경변수로만 받는다.
- 외부 서비스로 자료를 보내는 기능은 반드시 화면에 경고 문구를 붙인다.

# 제품 한 줄 설명

인터넷 자료를 **허용된 시간에만** 조금씩 모으고, 내 파일도 가져와서, **학습한 파일 안에서 검색**하고, 그 자료로 **내 모델을 학습**해 **질문에 답하게** 하는 개인용 도구. 끝낼 때는 배운 내용을 파일로 내보내고 알림으로 알려 주며, 관리자는 결과를 외장 저장장치에도 저장한다. PC와 휴대폰이 같은 웹 화면, 같은 기능, 같은 데이터를 쓴다.

```
[PC: LearnBox 엔진] ── 수집(허용 시간대만) ─┐
   ├ 내 파일 가져오기 (txt·md·csv·json·pdf·docx …) ─┤→ 정제 → 검색 인덱스(SQLite FTS5 + 임베딩)
   │                                                ├→ 학습: 소형 AI 모델(처음부터) / LoRA(공개 모델 + 내 자료)
   │                                                ├→ 자율 학습 ─ 학습 종료 ─→ 결과 파일 + ZIP + 알림
   │                                                └→ 관리자 내보내기 → 외장 저장장치
   ├── PC 브라우저        ┐
   └── 휴대폰 브라우저    ┘ 같은 웹 화면 (같은 Wi-Fi)
         └ 기기에 저장: 자료 사본(오프라인 검색) + 소형 AI 모델(온보드: 인터넷 없이 실행)
```

# 기술 제약 (반드시 지킬 것)

- 언어: Python 3.10 이상. 서버는 **표준 라이브러리 `http.server` 기반**(웹 프레임워크 없음). 웹 화면은 **프레임워크 없는 순수 HTML/CSS/JS**(빌드 단계 없음).
- 저장소: **SQLite**(전문 검색은 FTS5). 데이터 폴더는 기본 `./data`, `--data` 옵션이나 `LEARNBOX_DATA` 환경변수로 바꾼다.
- 필수 의존성은 최소화한다: `requirements.txt`(tzdata, pypdf)만으로 수집·검색·웹 화면이 동작해야 한다. 학습·의미 검색·온라인 모델은 `requirements-train.txt`(torch, transformers, peft, onnx, onnxscript, onnxruntime, anthropic)가 있을 때만 동작하고, 없으면 해당 기능만 "설치가 필요합니다" 안내를 띄운다. 무거운 패키지는 **함수 안에서 지연 import** 한다.
- TPU 의존성(`torch_tpu`, `torch_xla`)은 별도 파일로 두고 TPU 런타임일 때만 설치한다.
- 휴대폰 브라우저에서도 같은 화면이 돌아가야 한다(반응형, PWA: `manifest.webmanifest`, `sw.js`).

# 디렉터리 구조 (이 이름과 책임을 따를 것)

```
learnbox/
  __main__.py     명령줄 진입점(서브커맨드)
  server.py       HTTP 서버, 정적 파일, 인증, 로그인 잠금
  app.py          작업 연결(API 핸들러), 설정·권한 확인
  config.py       설정 기본값, 깊은 병합 update, PIN 해시
  db.py           SQLite 스키마와 질의
  fetcher.py      웹 가져오기(robots.txt, 간격, 내부망 차단)
  collector.py    링크·검색 수집 작업
  search_providers.py  위키백과 / SearXNG / Brave
  extract.py      HTML에서 본문 뽑기
  timegate.py     수집 허용 시간대 판단(요청마다)
  ingest.py       내 파일 가져오기
  search.py       키워드 + 의미 검색, 핵심 문장, 문서 보기
  tinylm.py       소형 AI(글자 단위 GPT) 정의·학습·ONNX 내보내기
  train_pc.py     LoRA 학습, 답변(RAG), 대화
  chat.py         대화형 챗봇(이름·말투·정체성)
  online.py       온라인 모델(Claude API)
  autolearn.py    자율 학습
  results.py      학습 결과 파일(JSONL/CSV/MD/TXT/ONNX/보고서/ZIP)
  export.py       외장 저장 내보내기·검증·가져오기
  jobs.py         작업 큐(레인), 일시정지/재개/중단
  checkpoint.py   중간 저장·이어서 재개
  devices.py      PC 성능 진단, 모델 크기 추천
  accel.py        학습 장치 선택(cuda/tpu/xpu/mps/cpu), 정밀도 정책
  setup_accel.py  TPU 패키지 설치 도우미
  dataset.py, lbw.py(휴대폰 모델 형식)
web/  index.html app.js style.css onboard.js trainer.js sw.js manifest.webmanifest icon.svg
colab/ start.sh stop.sh backup_drive.py pc_backup_hdd.py   (코랩 운영 스크립트)
tests/
docs/
start-windows.bat  setup-gpu-windows.bat  start.sh
requirements.txt  requirements-train.txt  requirements-tpu.txt  requirements-tpu-xla.txt
```

# 사용자와 권한

PIN 두 개. 해시는 솔트와 함께 `config.json`의 `auth`에 저장한다(원문 저장 금지).

- **사용자 PIN**(4자 이상): 검색, 질문, 파일 가져오기, 수집, 진행 상황, 알림.
- **관리자 PIN**(6자 이상, 사용자 PIN과 달라야 함): 위 기능 + 모델 학습, 자율 학습 시작·종료, 결과 파일 받기, 외장 저장 내보내기, 설정 변경, 문서 삭제, 감사 기록.
- 로그인은 토큰 발급(`Authorization: Bearer <token>`). 로그인 실패가 **최근 300초 안에 8회 이상**이면 429로 잠그고, 가장 오래된 실패가 5분 지나면 풀린다(접속자 주소 기준).
- `init` 명령: `python -m learnbox init [--user-pin X --admin-pin Y]` (생략하면 입력 프롬프트).

# 화면 구성 (탭 7개)

| 탭 | 내용 |
|---|---|
| 검색 | 검색창, 답변 방식(검색만/소형 AI/LoRA/온보드/온라인), 자료 종류, 검색 방식, 핵심 문장, 답변과 인용, 문서 보기, 이 기기에 저장(오프라인 사본) |
| 대화 | 챗봇과 여러 번 주고받는 대화(LoRA), 학습 자료 참고 켜기/끄기, 새 대화, 이름·말투 설정(관리자) |
| 자료 | 파일 가져오기(끌어다 놓기, 폴더 경로), 링크 수집, 실시간 검색 수집, 예약 목록, 문서 목록 |
| 학습 | 기기 성능과 추천, 자율 학습, 소형 AI 학습(크기·장치), LoRA 학습(장치·정밀도·대화 데이터), 의미 검색 색인, Q&A 학습 데이터, 대화 학습 데이터, 학습 결과 파일 |
| 모델 | 모델 카드(크기·손실·단계·파일), 이 기기로 받기, 이 기기에서 실행(온보드), PC에서 생성 |
| 작업 | 진행 중/끝난 작업, 일시정지·재개·지금까지 저장하고 끝내기, 마지막 중간 저장, 끊긴 학습 이어서 재개 |
| 관리(관리자) | 외장 저장 내보내기, 설정(온라인 모델·의미 검색·자율 학습 기본값·중간 저장 등), 감사 기록 |

상단 **종 모양 알림**: 학습 종료 같은 소식이 쌓이고(읽지 않은 수 표시, 15초마다 확인), 허용했다면 브라우저 알림도 보낸다.

# 기능 요구사항

## 1. 자료 모으기

- **지정 링크**: 링크와 깊이(0~2)를 받아 본문을 가져와 저장·색인. 같은 사이트 안 링크를 따라간다. 한글이 들어간 주소도 처리한다. 위키백과의 메뉴·언어 목록·분류·편집 링크·수식 원문(LaTeX)은 본문에서 뺀다.
- **실시간 검색 수집**: 검색어로 웹을 검색하고 결과 페이지를 가져와 저장. 제공자: 위키백과(키 불필요, 기본), SearXNG, Brave Search API, none.
- **수집 시간 제한**: 요일·시간대를 정해 그때만 접속. **요청 하나하나마다** 시각을 확인하고 시간이 끝나면 진행 중이던 수집도 즉시 멈춘다. 시작이 끝보다 늦으면 자정을 넘기는 구간(예: 22:00~06:00). 기본은 매일 00:00~24:00, 시간대 `Asia/Seoul`.
- **수집 예절·안전**: robots.txt 준수, 같은 사이트 요청 간격(기본 3초), 최대 페이지 수/작업(기본 20), 허용·차단 도메인(허용 목록이 비면 전체), **내부망 주소 차단**, 페이지 크기 제한, `user_agent` 설정.
- **HTTP 429**: 서버가 알려 준 Retry-After가 60초 이내면 기다렸다가 한 번만 재시도, 그래도 거절되면 작업을 실패로 표시.
- **예약 수집**(`auto_collect`, 기본 꺼짐, 60분 간격): 등록한 검색어·링크를 허용 시간대에 하나씩 수집. 자율 학습 중에는 자율 학습이 대신한다.
- 수집한 페이지는 본문 글자가 `min_text_chars`(200) 이상이어야 저장한다. 같은 URL은 `content_hash`로 바뀌었는지만 비교한다.

## 2. 내 파일 가져오기 (ingest)

- 지원 확장자: `.txt .md .markdown .csv .tsv .json .jsonl .html .htm .xml .pdf .docx .srt .log` (`.gz`는 지원하지 않음).
- 처리 규칙:
  - txt·md·srt·log: 글자 코드(UTF-8/CP949) 자동 판별, 한 파일 = 문서 하나.
  - csv·tsv: 표 전체를 문서 하나로(각 행은 `머리글: 값` 줄).
  - json·jsonl: `text`·`content`·`body`·`article` 칸이 있는 기록이면 기록 하나 = 문서 하나.
  - html·xml: 본문 글자만. pdf: 글자가 든 PDF만(`pypdf`). docx: 문단 글자.
- 한도: 파일 하나 기본 50MB(`ingest.max_file_mb`), 파일 하나당 문서 5,000개(`ingest.max_docs_per_file`). 문서 최소 길이 20자.
- **중복 방지**: 파일 내용의 SHA-256(`files.sha256`)이 같으면 이름이 달라도 한 번만 저장.
- LearnBox 자신의 데이터 폴더는 가져오지 않는다.
- 웹: 끌어다 놓기(여러 개, 파일마다 진행 표시). 관리자는 PC 폴더 경로로 폴더째 가져오기. 명령줄: `ingest <파일 또는 폴더>`.

## 3. 검색 (이 도구의 중심 기능)

- 키워드(한국어 부분 일치, 한 글자·두 글자 낱말도) + 의미 검색 통합.
- 검색어 문법: 여러 낱말은 모두 포함한 문서 우선, `"구문"`은 그대로, `-제외어`는 제외. 모두 포함한 문서가 없으면 조사를 뗀 낱말로 넓혀 찾는다.
- 자료 종류 필터: 전체 · 웹(지정 링크) · 검색수집 · 파일 · 자율.
- 검색 방식: 통합 · 키워드 · 의미. 의미 색인이 없으면 키워드로 자동 대체. 통합은 두 순위를 RRF로 합치고 **문서당 가장 알맞은 부분 하나**를 보여 준다.
- 핵심 문장: 질문과 가장 겹치는 문장 몇 개를 출처와 함께.
- 문서 보기: 일치 위치 강조, 이전/다음 일치 이동.
- 의미 색인: 기본 모델 `intfloat/multilingual-e5-small`(약 0.5GB, 처음 한 번 내려받음), CPU로 계산, 벡터는 DB에 float32로 저장, 새 자료만 추가 색인. `embeddings` 설정으로 끌 수 있다. 조각 길이 약 800자, 50자 미만 조각은 버린다.

## 4. 답변 방식 5가지 (`[검색]` 탭)

학습한 자료에서 먼저 근거를 찾고 그 근거로 답한다. 답변의 `[1]` `[2]`를 누르면 근거 자료로 이동한다.

| 방식 | 실행 위치 | 필요한 것 | 특징 |
|---|---|---|---|
| 검색만 | PC | 없음 | 핵심 문장을 출처와 함께 |
| 소형 AI 모델 | PC | train 패키지, 학습한 소형 모델 | 내 자료만으로 처음부터 학습한 글자 단위 GPT. 가장 알맞은 문장에 이어서 글을 씀. 사실을 지어낼 수 있음(화면에 경고) |
| LoRA 모델 | PC | train 패키지, LoRA 어댑터 | 공개 모델 + 내 자료 추가 학습. 검색 근거로 답하고 인용 번호 |
| 온보드 모델 | 휴대폰/PC 브라우저 안 | 기기에 저장한 모델·자료 사본 | 인터넷 없이 동작. 기기 안 검색 + 소형 AI 이어 쓰기. 처음 한 번 onnxruntime-web을 받음 |
| 온라인 모델 | Anthropic 서버 | API 키 | 검색된 자료만 근거로, **문장별 인용**. 자료 일부가 외부로 전송되고 비용이 든다는 경고 표시 |

## 5. 소형 AI 모델 (처음부터 학습, 글자 단위 GPT)

프리셋(차원/층/헤드/문맥/글자 수). 파라미터 수는 이 값으로 정확히 맞춰라(검증용).

| 크기 | 차원/층/헤드/문맥/글자 수 | 파라미터 | 대상 |
|---|---|---|---|
| 나노 `nano` | 128 / 2 / 4 / 128 / 2000 | 669,184 | 저사양 휴대폰 |
| 미니 `mini` | 256 / 4 / 4 / 192 / 3000 | 3,976,704 | 고사양 휴대폰 |
| 스몰 `small` | 384 / 6 / 6 / 256 / 4000 | 12,281,856 | PC CPU |
| 베이스 `base` | 512 / 8 / 8 / 384 / 6000 | 28,488,704 | PC GPU |
| 라지 `large` | 768 / 12 / 12 / 512 / 8000 | 91,593,216 | 고성능 GPU(VRAM 16GB 이상) |
| 직접 `custom` | 차원 32~2048, 층 1~48, 헤드 1~32, 문맥 16~2048, 글자 100~20000 | 계산 | 차원은 헤드 수로 나누어떨어져야 함 |

- 입력하는 즉시 파일 크기(fp32/int8)·학습 메모리·실행 가능 기기를 예상해 보여 준다.
- 저장물: `model.pt`, `model.onnx`(fp32), `model.int8.onnx`(int8), `vocab.json`, `info.json`. ONNX는 만든 뒤 PyTorch 결과와 비교해 검증한다.
- 이어 학습: 구조가 같은 모델을 고르면 단계가 누적된다. 새로 나타난 글자는 `<unk>`.
- 기본 학습값(`tiny_training`): preset `auto`(이 PC 성능으로 선택), 1500단계, 배치 32.

## 6. LoRA 학습 (공개 모델 + 내 자료)

- 기본 기반 모델 `Qwen/Qwen2.5-0.5B-Instruct`. 목록: 0.5B(RAM 4GB/VRAM 2GB, Apache-2.0), 1.5B(8/4, Apache-2.0), 3B(14/8, **Qwen Research 비상업**), 7B(30/16, Apache-2.0). 다른 Hugging Face 모델 id도 직접 입력 가능(라이선스 확인 경고).
- 기본값(`lora_training`): 200단계, lr 2e-4, 문맥 512, 배치 2, grad_accum 4, `lora_r` 8, `lora_alpha` 16, `use_qa` 켬, `use_chat` 켬, `amp` auto. 어댑터는 모든 Linear 층(`all-linear`), dropout 0.05.
- 수집·가져온 자료로 말뭉치(`data/datasets/corpus-*`)를 만들고(50자 미만 조각 제외), 어댑터를 `data/models/lora-*`에 저장한다. Q&A 데이터(`data/datasets/qa.jsonl`)가 있으면 함께 학습.
- 학습 전후 **평가 손실**을 기록한다.
- 학습 전에 RAM/VRAM·어댑터 크기를 예상해 보여 준다(`estimate --kind lora`).

## 7. 학습 장치와 정밀도

- 장치: `auto`(기본) · `cuda` · `tpu` · `xpu` · `mps` · `cpu`. `auto` 순서는 cuda → tpu → xpu → mps → cpu(TPU는 TPU 런타임 신호가 있을 때만). 별칭 `gpu`·`rocm`→cuda, `arc`→xpu, `mac`→mps.
- 정하는 순서: 학습 요청의 장치(웹 폼, `--device`) → 환경변수 `LEARNBOX_DEVICE` → 설정 `training_device` → auto. 고른 장치를 쓸 수 없으면 CPU로 학습하고 이유를 모델 카드에 남긴다.
- LoRA 정밀도 `auto`: bf16 지원 GPU는 bf16, 지원하지 않는 GPU(T4 등)는 **fp16 혼합 정밀도 + 기울기 스케일러**, TPU는 항상 bf16(fp16 없음), mps/cpu는 정밀도 설정 없음. 값: auto·fp16·off·fp32. 순서: 요청(`--amp`) → `LEARNBOX_AMP` → 설정 `lora_training.amp` → auto.
- fp16에서 손실이 nan/inf로 건너뛴 단계가 **20번 연속**이면 중간 저장 후 안내 문구와 함께 멈춘다(이어서 재개 가능).
- **TPU 특수 규칙**: 코랩 v5e-1(칩 1개, 메모리 16GB). `torch_tpu`로 먼저 열고 안 되면 `torch_xla`. **TPU는 한 프로세스만** 쓸 수 있으므로 서버가 학습 중일 때 다른 프로세스가 TPU를 잡으면 안내와 함께 CPU로 폴백. 입력 모양을 `[batch, seq_len]`으로 고정해 재컴파일을 막는다. 첫 단계는 컴파일로 몇 분 걸린다는 안내 문구. 답변·의미 색인은 TPU를 쓰지 않고 CPU.
- 체크포인트는 어느 장치에서든 읽을 수 있게 CPU 텐서로 저장하고, 이어서 재개는 **지금 런타임의 장치**에서 한다(TPU↔T4↔CPU 이동 가능).
- LoRA 어댑터를 TPU에서 불러올 때는 가중치 파일을 **CPU로 읽어야** 한다(장치 이름 `tpu`를 파일 로더에 넘기면 오류).

## 8. 학습 일시정지 · 중간 저장 · 이어서 재개

- 기본 10분마다(`training_checkpoint.every_minutes`) 중간 저장, 단계 간격 옵션, 저장 위치 `dir`(비우면 `data/checkpoints`).
- 작업 탭: 일시정지/재개/지금까지 저장하고 끝내기, 마지막 중간 저장 표시, 끊긴 학습 이어서 재개.
- 명령줄에서 Ctrl+C: 지금 단계를 마치고 중간 저장한 뒤 멈추고 `resume-job <작업 번호>`로 이어간다. 서버에서 Ctrl+C: 학습 중이면 저장하고 '중단됨'으로 남긴 뒤 종료(한 번 더 누르면 저장 없이 종료).
- **취소**하면 체크포인트를 지운다. 실패·중단은 보존한다.
- 저장장치가 빠지거나 전원이 나가도 마지막 저장 지점부터 이어서 재개한다. 이어서 재개할 때는 체크포인트에 저장된 설정(r, alpha, 문맥 등)을 그대로 쓴다.

## 9. 대화형 챗봇 (LoRA 기반)

- 이름·소개·말투·추가 지시(`chatbot.name/intro/style/extra`, 기본 이름 `LearnBox`, 존댓말), `use_context`(기본 켬), `max_history`(12).
- 이름은 **시스템 지시문**으로 매번 넣어 학습 전에도 이름으로 답한다. 지시문이 없으면 기반 모델의 원래 정체(예: Qwen)를 말한다.
- `build-chat`: 정체성 질문·인사·여러 턴 대화를 규칙으로 만들어 `data/datasets/chat.jsonl`을 만들고(Q&A가 있으면 대화로 변환), LoRA 학습 때 `use_chat`으로 함께 학습(답변 부분에만 손실). 학습이 끝나면 **정체성 시험**을 자동으로 보고 작업 카드에 `정체성 시험 N%`를 표시.
- 대화는 화면에만 남기고 서버에 저장하지 않는다. 관련 자료 3개를 찾아 넣고 근거 문장에 `[n]`을 붙인다.

## 10. 자율 학습

- 허용 시간대에 스스로 조금씩 수집(주제도 스스로 찾음)하고, 새 자료가 쌓이면 이어서 학습한다. 대상: `tiny, lora, embeddings, qa`.
- 설정: 수집 간격, 페이지 수, 시간당 상한, 학습 기준(새 글자 수/간격), 주기당 단계, `train_outside_window`, `final_train`, `formats`, `results_export_target`.
- 명령: `autolearn start|status|stop|run [--until-end] [--stop-after 초] [--interval 초]`. `run`은 서버 없이 이 창에서 직접 돌린다(서버와 같은 데이터 폴더에 동시에 쓰지 않음).
- 종료: 마지막 학습과 결과 내보내기가 끝날 때까지 기다린다.

## 11. 학습 종료 → 결과 파일 + 알림

- 마지막 학습 뒤 JSONL · CSV · Markdown · TXT · 검색 색인 · 모델(ONNX 포함) · 보고서 · ZIP으로 내보내고 앱 알림으로 알린다. 결과에는 수집 원문이 그대로 들어간다는 경고 문구.
- 명령: `results`(목록), `models`(모델 목록).

## 12. 외장 저장 내보내기 (관리자 전용)

- 자료·인덱스·모델·말뭉치를 복사하고 **파일별 SHA-256을 `manifest.json`** 에 기록, 감사 기록을 남긴다.
- 명령: `drives`(저장장치 목록), `export <경로>`, `verify <폴더>`(무결성 검사), `import <폴더>`(다른 PC로 가져오기. 문서를 병합하고 임베딩 색인은 가져오지 않음).

## 13. 온라인 모델 (Claude API)

- 공식 `anthropic` SDK만 사용(지연 import). 설정 `online`: 켜짐, 모델 `claude-opus-5-5`, effort `medium`, API 키(선택), `base_url`(선택).
- 인증: 설정의 API 키 → 환경변수 `ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` → SDK 기본 순서. 키는 응답과 로그에 절대 노출하지 않는다.
- 검색된 자료만 근거로 답하고 문장별 인용을 붙인다. 401/403/404/429에 각각 사람이 읽을 수 있는 한국어 안내를 낸다.

## 14. 휴대폰·온보드

- 휴대폰은 메모리·코어로 모델 형식(int8/fp32), 자료 사본 크기, 생성 길이를 자동 조절한다. PC는 CPU·메모리·GPU·TPU로 모델 크기·학습량을 추천(`device`, `devices.py`).
- 온보드 엔진(`web/onboard.js`, `window.Onboard`): onnxruntime-web으로 소형 모델 실행, 자료 사본으로 오프라인 검색.
- 휴대폰에서 직접 학습(`web/trainer.js`): 나노급 글자 단위 GPT를 브라우저가 학습(PC 모델에서 이어서/처음부터), 벤치마크·체크포인트·발열/배터리 보호, 결과를 PC로 올리기.

# 데이터 모델 (SQLite, 최소 요구)

- `documents`(id, url 또는 파일 출처, 제목, 본문, 종류[web/search/file/auto], content_hash, 수집 시각 …).
- `chunks`: **FTS5 가상 테이블**(title, content, doc_id UNINDEXED, `tokenize='trigram'`) — 한국어 부분 일치 검색용 조각 색인.
- `embeddings`(문서·조각 id, 벡터 float32 BLOB, 모델 이름) — 의미 검색.
- `files`(sha256 UNIQUE, 이름, 크기, 가져온 시각) — 파일 단위 중복 방지.
- `jobs`(id, kind, 상태[queued/running/paused/interrupted/failed/done/canceled], 진행, 파라미터 JSON, 체크포인트 경로, 메시지).
- `models`(id, 종류[tiny/lora], 경로, info JSON), `watchlist`(예약 수집 목록), `notifications`(알림), `learn_sessions`(자율 학습 세션), `audit`(감사 기록).
- 앱을 껐다 켜면 실행 중이던 작업은 `interrupted`로 표시하고, 체크포인트가 남은 학습은 "이어서 재개 가능"이라고 알린다.
- 백업 호환: 단일 파일 DB(`journal_mode=DELETE` 상태로 복사 가능), `PRAGMA integrity_check`로 검사 가능해야 한다.

# 설정 (`data/config.json`, indent=2, 깊은 병합으로 갱신)

`allowed_windows`, `timezone`, `chatbot`, `allowed_domains`, `user_agent`, `request_interval_sec`(3), `max_pages_per_job`(20), `search.provider`(wikipedia), `auto_collect`, `tiny_training`, `lora_training`, `training_device`(auto), `training_checkpoint`, `online`, `embeddings`(켜짐, multilingual-e5-small, batch_size 32), `ingest.max_file_mb`(50), `ingest.max_docs_per_file`(5000), `autolearn`, `auth`.
관리 탭에서 수정하되 잘못된 값(예: 없는 장치 이름)은 저장하지 않는다.

# HTTP API 원칙

- JSON, `Authorization: Bearer <token>`. 로그인·상태(`/api/info`)·검색·질문·가져오기·수집·작업·학습·모델·결과·내보내기·설정·알림 엔드포인트를 만든다. 요청이 100초를 넘는 업로드는 조각으로 나눠 받을 수 있게(프록시 제한 대응) 한다.
- 권한이 없으면 403, 로그인 잠금은 429, 입력 오류는 400과 한국어 메시지.

# 명령줄 (서브커맨드 이름과 옵션을 그대로)

```
python -m learnbox init | serve [--port N] [--lan] | status
python -m learnbox collect <URL...> [--depth 1]
python -m learnbox websearch "검색어"
python -m learnbox ingest <파일 또는 폴더>
python -m learnbox search "검색어" [--sources file,link] [--mode hybrid|keyword|semantic] [--limit N] [--offset N]
python -m learnbox chat [--model-id N] [--no-context] [-m "메시지" ...]
python -m learnbox build-chat [--no-qa]
python -m learnbox ask "질문" [--engine search|tiny|lora|online] [--model-id N]
python -m learnbox estimate [--preset nano|mini|small|base|large|custom] [--d-model N --n-layer N --n-head N --seq-len N --vocab-size N] [--batch-size N] [--device 장치]
python -m learnbox estimate --kind lora [--base-model ID] [--lora-r N] [--seq-len N] [--batch-size N] [--device 장치]
python -m learnbox device [--json]
python -m learnbox train-tiny [--preset ...] [--d-model ...] [--steps N] [--batch-size N] [--lr X] [--resume 모델번호] [--checkpoint-minutes N] [--device 장치]
python -m learnbox train-lora [--base-model ID] [--lora-r N] [--max-steps N] [--seq-len N] [--resume 모델번호] [--no-qa] [--checkpoint-minutes N] [--device 장치] [--amp auto|fp16|off|fp32]
python -m learnbox jobs [--limit N] | resume-job <작업 번호> [--device 장치] [--amp ...]
python -m learnbox index-embeddings
python -m learnbox build-qa [--limit-chunks N] [--per-chunk N]
python -m learnbox autolearn start|status|stop|run ...
python -m learnbox results | models
python -m learnbox drives | export <경로> | verify <폴더> | import <폴더>
python -m learnbox.setup_accel [--check] [--dry-run] [--force] [--backend auto|torch_tpu|torch_xla] [--torch-build]
```

`train-mobile`, `train-pc`는 `train-tiny`, `train-lora`의 옛 이름으로 동작해야 한다. `build-qa`는 온라인 모델로 질문-답변 학습 데이터를 만든다(API 키 필요, 외부 전송 경고).

# 코랩 운영 스크립트 (`colab/`)

사용자는 구글 코랩(T4 GPU, TPU v5e-1)에서 돌리고, 데이터는 구글 드라이브에 백업한다.

- `start.sh`: 패키지 설치 → 백업 검사·복원(작업 DB가 이미 있으면 덮어쓰지 않음) → 체크포인트 위치를 드라이브로 맞춤 → 서버 백그라운드 시작(HTTP 200 대기) → cloudflared 터널과 외부 주소 출력. 복원 우선순위: 드라이브 `LearnBox/최신` 백업 → `LearnBox/data.zip`(한 겹 들어간 `data/data` 구조 자동 수정) → 환경변수 `LB_USER_PIN`/`LB_ADMIN_PIN`으로 빈 상태 시작. 문제가 있으면 "중단: …"으로 멈추고 데이터·백업을 건드리지 않는다. 환경변수 `LB_CODE, LB_DATA, LB_DRIVE, LB_LOGDIR, LB_PORT, LB_SKIP_INSTALL, LB_SKIP_TUNNEL`.
- `stop.sh`: 터널·서버 끄기 → 꺼진 것 확인(30초) → `backup_drive.py` 실행(`--force` 전달).
- `backup_drive.py`: `sqlite3.backup()`으로 DB를 복사하고 `PRAGMA integrity_check`, 단일 파일로 정리(`-wal/-shm` 제거). 드라이브 `LearnBox/최신`에 `learnbox.db, config.json, models/, files/, datasets/*.jsonl, results/, 백업시각.txt`(한국 시간, 문서 수). 하루 한 번 직전 최신을 `이전_YYYY-MM-DD`로 보관(최근 3개). **안전장치**: 작업 DB가 없거나 읽을 수 없으면 중단, 문서 수가 기존 백업의 절반 미만이면 중단(`--force`로 강제). 체크포인트는 백업 대상이 아니며 드라이브 밖이면 경고.
- `pc_backup_hdd.py <드라이브 최신> <외장하드> [--force] [--ckpt <폴더>] [--clean-drive] [--dry-run]`: PC에서 드라이브 백업을 외장하드로 복사(원본 DB 검사, 급감 검사, 이전 세트 3개, 바뀐 파일만 복사, 복사본 재검사). `--clean-drive`는 검사가 모두 통과한 뒤에만, 폴더 이름이 `최신`일 때만 드라이브의 `이전_*` 폴더를 지운다(`--dry-run`은 목록만).
- 주의: 코랩의 `!` 명령은 `$변수`·`{변수}`를 노트북 변수로 치환하므로 셸 변수 이름을 조심하고, `pkill -f "[l]earnbox --data"`처럼 대괄호로 자기 자신을 제외한다.

# 비기능 요구사항

- **안전**: 내부망 주소 차단, 파일 업로드 크기 제한, 경로 탈출(`..`) 방지, PIN 해시(솔트), 로그인 잠금, 감사 기록(관리자 작업).
- **견고함**: DB 쓰기 중 종료되어도 깨지지 않게(WAL 또는 트랜잭션), 작업은 재시작 후 상태가 일관돼야 한다.
- **성능**: 수만 문서에서 키워드 검색 1초 안팎. 서버·검색·수집은 CPU만으로 충분해야 한다.
- **법적·윤리적 문구**: 이용약관·저작권·개인정보·온라인 모델 전송·모델 라이선스 주의 문구를 README와 화면에 둔다.
- **알려진 한계를 숨기지 마라**: 소형 AI는 사실을 지어낼 수 있음, CPU에서 LoRA는 느림, 스캔 PDF 불가 등을 화면에 표시.

# 단계(Phase) — 한 번에 하나씩 진행

1. **뼈대**: 디렉터리, `config.py`(기본값·깊은 병합·PIN 해시), `db.py`, `__main__.py`(`init/serve/status`), `server.py`(정적 파일·로그인·권한·잠금), 최소 웹 화면. 테스트: 설정 병합, PIN 해시, 로그인 잠금, 권한 403.
2. **수집**: `fetcher/extract/timegate/collector/search_providers`. 테스트: 허용 시간대(자정 넘김 포함), robots.txt, 내부망 차단, 429 재시도, 위키백과 본문 정제.
3. **가져오기**: `ingest.py`. 테스트: 확장자별 처리, 인코딩 판별, SHA-256 중복, 한도, 업로드 조각.
4. **검색**: `search.py`. 테스트: 한국어 부분 일치, 구문·제외어, 조사 제거 확장, RRF, 문서당 한 조각, 의미 색인 없음 폴백.
5. **작업 시스템**: `jobs.py`, `checkpoint.py`. 테스트: 상태 전이, 재시작 시 interrupted, 취소 시 체크포인트 삭제.
6. **소형 AI**: `tinylm.py`, `devices.py`, `accel.py`. 테스트: 프리셋 파라미터 수 일치, ONNX 검증, 이어 학습, 장치 선택 순서, 정밀도 정책, 체크포인트 재개.
7. **LoRA·챗봇·온라인 모델**: `train_pc.py`, `chat.py`, `online.py`. 테스트: 어댑터 저장·재개, 정체성 시험, 인증 오류 문구, TPU 어댑터 CPU 로드.
8. **자율 학습·결과·내보내기**: `autolearn.py`, `results.py`, `export.py`. 테스트: 시간대 밖 동작, 결과 파일 구성, manifest 검증, import 병합.
9. **웹 화면 완성·온보드·휴대폰 학습**: 7개 탭, 알림, PWA, `onboard.js`, `trainer.js`.
10. **코랩 스크립트·문서**: `colab/*`, 설치 도우미, `README.md`, 한국어 코랩 매뉴얼.

# 수락 기준 (모델 간 비교용 체크리스트)

각 항목을 통과/실패/실행 못 함으로 표시한다.

- [ ] `requirements.txt`만 설치하고 `init` → `serve` → 로그인 → 검색까지 동작한다.
- [ ] 사용자 PIN으로 관리자 기능(학습 시작, 설정 변경, 삭제)이 403이다.
- [ ] 로그인 실패 8회 뒤 429, 5분 뒤 해제.
- [ ] 허용 시간대 밖에서는 수집이 시작되지 않고, 수집 중 시간이 끝나면 즉시 멈춘다.
- [ ] 내부망 주소(127.0.0.1, 192.168.x.x 등) 수집이 거부된다.
- [ ] 같은 파일을 이름만 바꿔 두 번 가져오면 한 번만 저장된다. `.gz`는 거부된다.
- [ ] `"구문"`과 `-제외어`가 동작하고, 두 글자 낱말도 검색된다.
- [ ] 소형 모델 5개 프리셋의 파라미터 수가 669,184 / 3,976,704 / 12,281,856 / 28,488,704 / 91,593,216 이다.
- [ ] 소형 모델 학습 → ONNX 내보내기 → PyTorch와 출력 비교 검증이 통과한다.
- [ ] 학습 중 Ctrl+C → 중간 저장 → `resume-job`으로 이어서 재개된다. 취소하면 체크포인트가 지워진다.
- [ ] 선택한 장치를 쓸 수 없으면 CPU로 학습하고 이유가 모델 카드에 남는다.
- [ ] 백업 스크립트: 작업 DB가 없으면 중단, 문서 수가 절반 미만이면 중단, `--force`로 통과, `-wal/-shm` 잔여 파일 없음.
- [ ] `pc_backup_hdd.py --clean-drive --dry-run`은 아무것도 지우지 않고, 검사 실패 시 지우지 않는다.
- [ ] 온라인 모델 사용 시 외부 전송 경고가 보이고, API 키가 어디에도 출력되지 않는다.
- [ ] 화면의 모든 문구가 한국어이고, 휴대폰 폭에서도 7개 탭이 쓸 수 있다.
- [ ] `python -m unittest discover -s tests`가 통과한다(테스트 수와 결과를 그대로 보고).

=====
