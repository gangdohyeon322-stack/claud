# LearnBox 코랩(Google Colab) 매뉴얼

코랩에서 LearnBox 서버를 켜고, 웹 화면으로 자료 수집·검색·학습을 하는 방법을 처음부터 끝까지 정리했습니다.
명령은 모두 코랩 **코드 셀**에 붙여 넣고 실행합니다(셀 왼쪽 ▶ 또는 `Shift + Enter`).

---

## 빠른 시작

**드라이브에 백업(`LearnBox/최신`)이 이미 있을 때: 셀 하나로 시작, 셀 하나로 끝내기**
1. 런타임을 고르고(3장) 아래 **한 셀**을 실행합니다(드라이브 연결 → 프로그램 받기 → 설치 → 백업 검사·복원 → 체크포인트 위치 → 서버 → 외부 주소):
```
from google.colab import drive
drive.mount('/content/drive')
BRANCH = "claude/vibe-scraping-ai-engine-din8fn"   # 브랜치 이름이 바뀌면 이 줄만 고칩니다
!git clone -q -b {BRANCH} https://github.com/gangdohyeon322-stack/claud.git /content/claud 2>/dev/null || git -C /content/claud pull -q
!bash /content/claud/colab/start.sh
```
2. 마지막에 나온 `준비 끝. 브라우저에서 여세요: https://…trycloudflare.com` 주소를 열고 PIN으로 로그인합니다.
3. 끝낼 때(학습·색인·가져오기가 끝난 뒤)는 이 **한 셀**로 서버를 끄고 드라이브에 백업합니다:
```
!bash /content/claud/colab/stop.sh
```

자세한 설명은 [14장](#14-자주-쓰는-셀-모음)에 있습니다. 백업이 없는 처음이라면 2장 → [4-0](#4-0-가장-쉬운-방법-셀-하나로-처음-시작) 순서로 하세요.

## 무엇을 하려면 어디를 보나

| 하려는 일 | 볼 곳 |
|---|---|
| 처음 설치 | [2장](#2-드라이브-준비-pc에서-한-번만) → [4장](#4-처음-시작하기) |
| 다음날 이어서 켜기 | [5장](#5-다음날-이어서-시작하기) 또는 [14장](#14-자주-쓰는-셀-모음) |
| GPU·TPU·CPU 고르기 | [3장](#3-런타임-고르기-gpu--tpu--cpu) |
| 소형 AI·LoRA 학습 | [7장](#7-학습하기) |
| 자체 언어 모델(SLM) 학습 (외부 AI 없음) | [7-3-3](#7-3-3-자체-언어-모델slm-학습) |
| 자체 언어 모델 대화 학습·대화 | [7-3-4](#7-3-4-자체-언어-모델-대화-학습sft과-대화) |
| 추론 모드·DPO·RLVR·평가·내보내기 | [7-3-5](#7-3-5-추론-모드--고급-학습--평가--내보내기-자체-언어-모델) |
| 학습·대답 속도와 정확성 높이기 | [7-3-6](#7-3-6-자체-언어-모델-속도정확성-최적화) |
| 학습 일시정지·다음날 이어서 | [8장](#8-일시정지--중간-저장--이어서-재개) |
| 큰 파일(jsonl 등) 가져오기 | [9-3](#9-3-파일-가져오기) |
| 의미 검색 색인 | [9-4](#9-4-의미-검색-색인-뜻이-비슷한-글-찾기) |
| 챗봇과 대화 | [9-8](#9-8-챗봇과-대화하기-lora) |
| Q&A 데이터·API 키 | [9-9](#9-9-qa-학습-데이터와-api-키) |
| 중복 문장 제거·정제 | [9-10](#9-10-자료-정제-중복-제거) |
| 자율 학습(스스로 수집·학습) | [9-11](#9-11-자율-학습) |
| 예약 수집, 수집 허용 시간 | [9-12](#9-12-예약-수집과-수집-허용-시간) |
| 셀 명령으로 검색·질문·크기 예상 | [9-13](#9-13-셀-명령-모음-검색질문예상결과) |
| 내보내기·검증·다른 곳으로 가져오기 | [9-14](#9-14-내보내기검증가져오기-export--import) |
| 휴대폰·브라우저에서 학습·검색·생성 | [9-15](#9-15-이-기기브라우저-기능) |
| 드라이브·외장하드 백업 | [10장](#10-백업), 코드는 [14-3](#14-3-백업복원-코드-드라이브외장하드) |
| 오류가 났을 때 | [12장](#12-문제-해결) |

---

## 목차

0. [빠른 시작](#빠른-시작) · [무엇을 하려면 어디를 보나](#무엇을-하려면-어디를-보나)
1. [먼저 알아둘 것](#1-먼저-알아둘-것)
2. [드라이브 준비 (PC에서, 한 번만)](#2-드라이브-준비-pc에서-한-번만)
3. [런타임 고르기 (GPU / TPU / CPU)](#3-런타임-고르기-gpu--tpu--cpu)
4. [처음 시작하기](#4-처음-시작하기)
5. [다음날 이어서 시작하기](#5-다음날-이어서-시작하기)
6. [웹 화면 접속과 사용](#6-웹-화면-접속과-사용)
7. [학습하기](#7-학습하기)
8. [일시정지 · 중간 저장 · 이어서 재개](#8-일시정지--중간-저장--이어서-재개)
9. [부가 기능](#9-부가-기능)
10. [백업](#10-백업)
11. [종료와 요금 절약](#11-종료와-요금-절약)
12. [문제 해결](#12-문제-해결)
13. [보안과 주의 사항](#13-보안과-주의-사항)
14. [자주 쓰는 셀 모음](#14-자주-쓰는-셀-모음)

---

## 1. 먼저 알아둘 것

- **코랩 디스크(`/content`)는 임시입니다.** 세션이 끝나거나 런타임을 바꾸면 모두 지워집니다. 오래 남길 것은 반드시 **구글 드라이브**에 백업합니다.
- **서버는 코랩 안에서 돌고, 웹 화면은 외부 주소(cloudflared)로 엽니다.** 이 주소는 인터넷에 공개되므로 PIN을 길게 정하고, 다 쓰면 끕니다.
- **데이터베이스(`learnbox.db`)는 드라이브에서 직접 쓰지 않습니다.** 드라이브에서 쓰면 불안정할 수 있어서, 코랩 디스크로 복사해 쓰고 끝날 때 드라이브로 백업합니다.
- **백업은 서버와 작업이 모두 끝난 뒤, 10장의 백업 스크립트로만 하세요.** 쓰는 중인 DB를 `cp`로 복사하면 백업이 깨질 수 있습니다(`database disk image is malformed`). 백업 뒤에는 검사까지 합니다.
- **여러 줄 코드는 `!python -c "..."`에 넣지 마세요.** 따옴표와 줄바꿈 때문에 오류가 납니다. `%%writefile 파일이름` 셀로 저장한 뒤 `!python 파일이름`으로 실행합니다(이 매뉴얼의 여러 줄 코드가 모두 이 방식입니다).
- **셀은 위에서부터 하나씩** 실행하고, 각 셀의 "확인" 결과가 나온 뒤 다음으로 넘어갑니다.

이 매뉴얼에서 쓰는 경로:

| 이름 | 경로 |
|---|---|
| 프로그램 코드 | `/content/claud` |
| 작업 데이터 | `/content/data` |
| 드라이브 폴더 | `/content/drive/MyDrive/LearnBox` |
| 백업(최신본) | `/content/drive/MyDrive/LearnBox/최신` |
| 체크포인트 | `/content/drive/MyDrive/LearnBox/ckpt` |

---

## 2. 드라이브 준비 (PC에서, 한 번만)

### 2-1. 데이터 압축

1. PC의 LearnBox 프로젝트 폴더에서 **`data` 폴더**를 찾습니다(`learnbox`, `web` 폴더가 있는 곳).
2. `data` 폴더를 **더블클릭해서 안으로 들어간 뒤**, 안의 파일·폴더를 **모두 선택(Ctrl+A) → 우클릭 → 압축(zip)** 합니다. 만든 파일 이름을 `data.zip`으로 바꿉니다.
   - `data` 폴더 자체를 우클릭해 압축하면 zip 안에 `data` 폴더가 한 겹 더 생깁니다. 그렇게 만들었어도 4-5 셀이 자동으로 바로잡지만, 안의 내용을 압축하는 쪽이 확실합니다.
3. 용량이 너무 크면(1GB 이상) `data` 폴더 안에서 `learnbox.db`와 `config.json` **두 파일만** 선택해 압축해도 됩니다.

### 2-2. 드라이브에 올리기

1. https://drive.google.com 에서 **내 드라이브 → 새로 만들기 → 새 폴더 → `LearnBox`**
2. `LearnBox` 폴더 안에 `data.zip`을 업로드합니다. 100%가 될 때까지 기다립니다.

최종 모습:

```
내 드라이브/
  LearnBox/
    data.zip
```

> 폴더 이름은 **대소문자까지** 정확히 `LearnBox`여야 합니다. 위치가 헷갈리면 4-5의 `find` 셀로 찾을 수 있습니다.

> `data.zip`은 LearnBox 서버를 **끈 상태에서** 압축하세요. 켜 놓고 압축하면 DB가 깨질 수 있습니다. 1GB가 넘는 원본 자료 파일(jsonl 등)은 `data.zip`에 넣지 말고 [9-3](#9-3-파일-가져오기)의 방법으로 따로 가져옵니다.

---

## 3. 런타임 고르기 (GPU / TPU / CPU)

메뉴 **런타임 → 런타임 유형 변경**에서 고릅니다.

| 목적 | 런타임 | 이유 |
|---|---|---|
| 학습(소형 AI, LoRA), 의미 검색 색인을 빨리 | **T4 GPU** | 빠르지만 요금(컴퓨팅 단위)이 더 듦 |
| 학습(소형 AI, LoRA)을 TPU로 | **v5e-1 TPU** | TPU 칩 1개(메모리 16GB), bf16으로 학습. TPU 패키지(`torch_tpu`)가 이미 깔려 있음. 첫 학습은 컴파일 때문에 첫 단계가 몇 분 걸림 |
| 서버·검색·자료 수집만 | **CPU** | 요금이 적음, 학습은 느림 |

- TPU는 **학습에만** 씁니다. TPU 런타임에서 답변(LoRA·소형 AI)과 의미 검색 색인은 TPU를 쓰지 않고 CPU로 합니다.
- 일반 LoRA와 소형 모델은 TPU와 T4 사이에서 이어서 학습할 수 있습니다([8-4](#8-4-다른-런타임에서-이어서-재개-tpu--t4)). QLoRA 체크포인트는 CUDA GPU가 필요합니다.

> **런타임을 바꾸면 `/content`가 모두 지워집니다.** 바꾸기 전에 반드시 [10. 백업](#10-백업)을 하세요.

---

## 4. 처음 시작하기

### 4-0. 가장 쉬운 방법: 셀 하나로 처음 시작

2장(드라이브 준비)을 마쳤다면 아래 **한 셀**이 4-1~4-11을 대신합니다. 안 되거나 하나씩 확인하고 싶을 때만 4-1부터 따라 하세요.

`LearnBox/data.zip`이 있으면 그 데이터로, 없으면 아래 PIN으로 빈 상태에서 시작합니다. PIN만 본인 값으로 바꾸세요(따옴표는 지우지 않음).
```
from google.colab import drive
drive.mount('/content/drive')
import os
os.environ["LB_USER_PIN"] = "사용자PIN"    # 4자 이상
os.environ["LB_ADMIN_PIN"] = "관리자PIN"   # 6자 이상, 사용자 PIN과 다르게
BRANCH = "claude/vibe-scraping-ai-engine-din8fn"
!git clone -q -b {BRANCH} https://github.com/gangdohyeon322-stack/claud.git /content/claud 2>/dev/null || git -C /content/claud pull -q
!bash /content/claud/colab/start.sh
```
- start.sh가 알아서 고릅니다: ① 드라이브 `LearnBox/최신` 백업이 있으면 복원 → ② 없고 `LearnBox/data.zip`이 있으면 풀기(PC 데이터 올린 경우, 한 겹 들어간 구조도 자동 수정) → ③ 둘 다 없으면 위 PIN으로 빈 상태 시작.
- PIN은 ③일 때만 쓰입니다. 시작한 뒤 이 셀의 PIN 줄은 지워 두세요(노트북에 PIN이 남지 않게).
- 끝에 `준비 끝. 브라우저에서 여세요: 주소`가 나오면 성공입니다.

### 4-1. GPU 확인 (GPU 런타임일 때만)

```
!nvidia-smi
```
**확인:** `Tesla T4` 같은 GPU 이름이 보이면 성공. CPU 런타임이면 건너뜁니다.
TPU 런타임이면 이 셀 대신 4-4의 **TPU 확인** 셀을 실행합니다(프로그램을 받은 뒤에 확인할 수 있음).

### 4-2. 드라이브 연결

```
from google.colab import drive
drive.mount('/content/drive')
```
**확인:** 권한 창에서 허용 → `Mounted at /content/drive`

### 4-3. 프로그램 받기

```
BRANCH = "claude/vibe-scraping-ai-engine-din8fn"   # 브랜치 이름이 바뀌면 이 줄만 고칩니다
!git clone -b {BRANCH} https://github.com/gangdohyeon322-stack/claud.git /content/claud
!ls /content/claud
```
**확인:** `learnbox`, `web`, `requirements.txt`가 보이면 성공.
`already exists` 오류는 이미 받아 둔 것이므로 무시해도 됩니다.
- 프로그램 브랜치가 바뀌면 첫 줄의 `BRANCH = "…"`만 고치면 됩니다(코랩은 `!` 명령 안의 `{BRANCH}`를 변수 값으로 바꿔 줍니다). 14장의 셀도 같습니다.

### 4-4. 패키지 설치 (몇 분 걸림)

```
!pip install -q -r /content/claud/requirements.txt -r /content/claud/requirements-train.txt
```
- 셀 아이콘이 돌고 있으면 **끝날 때까지 기다립니다.**
- CPU로 서버·검색만 할 때는 `requirements.txt`만 설치해도 됩니다.

**torchao 충돌 해결 (`Found an incompatible version of torchao` 오류가 날 때)**
코랩에 미리 깔린 `torchao`가 `transformers`·`peft`와 맞지 않으면 학습 시작 때 위 오류가 납니다. `torchao`는 LearnBox가 쓰지 않으므로 지우면 됩니다.
```
!pip uninstall -y torchao
```
```
!pip install -q -r /content/claud/requirements.txt -r /content/claud/requirements-train.txt
```
- 지운 뒤에는 **런타임 → 세션 다시 시작**을 누르고, 4-4 설치 셀을 **한 번만** 다시 실행하세요. 설치를 바꾼 뒤 세션을 다시 시작하지 않으면 새 버전이 적용되지 않아 같은 오류가 납니다.
- `torchao`는 **지우는 방법만** 쓰세요. `pip install -U torchao`로 최신 버전을 깔면 다른 라이브러리와 또 충돌할 수 있습니다.
- LoRA가 갑자기 막히면 `torch`, `torch_tpu`, `torchao`를 따로 다시 깔지 마세요. 세션을 다시 시작한 뒤 4-4 설치 셀 한 번만 실행합니다.
- 설치 뒤 확인: `!cd /content/claud && python -c "import torch, transformers, peft; print('OK', transformers.__version__, peft.__version__)"`

TPU 패키지 확인과 설치 (모든 런타임에서 실행해도 됨):
```
!cd /content/claud && python -m learnbox.setup_accel
```
- TPU 런타임: 코랩에 기본으로 깔린 `torch_tpu`가 있으면 `TPU 준비됨: torch_tpu … · torch …`만 출력하고 아무것도 설치하지 않습니다. 없으면 TPU 패키지를 설치합니다.
- GPU·CPU 런타임: `TPU 런타임이 아니라 건너뜁니다.`가 나오고 아무것도 하지 않습니다.
- 위의 `pip install`은 `torch>=2.2`라서 코랩 TPU 런타임에 깔린 torch를 바꾸지 않습니다(그래야 `torch_tpu`가 유지됨). **torch를 따로 다시 설치하지 마세요.**

설치 확인:
```
!cd /content/claud && python -c "import learnbox; print('learnbox OK')"
```

TPU 확인 (TPU 런타임일 때만, 서버를 켜기 전에):
```
!cd /content/claud && python -m learnbox device
```
**확인:** `가속:` 줄에 `TPU v5e` 같은 TPU 이름과 `자동 선택 tpu`가 보이면 성공.
`TPU … 감지 (TPU 패키지 필요: python -m learnbox.setup_accel)`가 나오면 위의 `setup_accel` 셀을 다시 실행합니다. 자세한 상태는 `!cd /content/claud && python -m learnbox.setup_accel --check`로 봅니다(설치하지 않고 JSON으로 보여 줌).

> **TPU는 한 프로세스만 쓸 수 있습니다.** 서버(4-8)가 TPU로 학습하므로, 노트북 셀에서 `import torch`로 TPU를 쓰지 마세요.

### 4-5. 데이터 풀기

`data.zip` 위치 확인:
```
!find /content/drive/MyDrive -maxdepth 3 -name "data.zip"
```

압축 풀기 (항상 `/content/data` 안에 풀기):
```
!mkdir -p /content/data
!unzip -q -o "/content/drive/MyDrive/LearnBox/data.zip" -d /content/data
!if [ ! -f /content/data/config.json ] && [ -f /content/data/data/config.json ]; then mv /content/data/data/* /content/data/ && rmdir /content/data/data && echo "한 겹 들어간 data 폴더를 바로잡았습니다"; fi
!ls /content/data
```
**확인:** `config.json`, `learnbox.db` (그리고 `datasets`, `models`)가 보이면 성공. `data` 폴더만 보이고 `config.json`이 없으면 zip 구조가 다른 것이니 2-1대로 다시 압축하세요.

> `-o`는 질문 없이 덮어쓰기입니다. `replace …? [y]es, [n]o, [A]ll, [N]one` 질문이 나오면 `N`을 입력하고, 위 명령을 다시 실행하세요.

### 4-6. PIN 설정 (데이터가 없을 때만)

`data.zip`을 풀었다면 PIN이 이미 들어 있으므로 **건너뜁니다.** 빈 상태로 시작할 때만:
```
!cd /content/claud && python -m learnbox --data /content/data init --user-pin 사용자PIN --admin-pin 관리자PIN
```
- 사용자 PIN 4자 이상, 관리자 PIN 6자 이상, 서로 달라야 합니다.

### 4-7. 체크포인트를 드라이브에 저장하도록 설정 (필수)

```
!cd /content/claud && python -c "from learnbox.config import Config; c=Config('/content/data'); c.update({'training_checkpoint': {'dir': '/content/drive/MyDrive/LearnBox/ckpt'}}); print('저장 위치 변경 완료')"
```
학습이 끊겨도 드라이브에 중간 저장분이 남습니다.
- **이 설정을 하지 않으면** 체크포인트가 `/content/data/checkpoints`에 저장됩니다. 이 폴더는 세션이 끝나면 지워지고 [10장 백업](#10-백업)에도 들어가지 않습니다(백업 스크립트가 경고를 띄웁니다). 그러면 다음날 **이어서 재개**를 할 수 없습니다.
- 설정은 `config.json`에 저장되므로 백업·복원하면 다음 세션에도 유지됩니다. 확인: `!grep -A 4 '"training_checkpoint"' /content/data/config.json`에서 `"dir": "/content/drive/MyDrive/LearnBox/ckpt"`가 보이면 됩니다.

### 4-8. 서버 켜기

```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data serve --port 8750 > /content/server.log 2>&1 < /dev/null &
```
> `setsid … < /dev/null`이 꼭 있어야 셀이 끝나도 서버가 꺼지지 않습니다.

**정밀도와 장치 (환경변수, 선택)**
- 정밀도 기본값은 **`auto`**이고, 장치에 맞춰 고릅니다: **T4**(bf16 미지원) → fp16 혼합 정밀도, **TPU** → bf16, **bf16을 지원하는 GPU**(L4·A100 등) → bf16, CPU → 예전과 같음. 그래서 T4에서도 `LEARNBOX_AMP=fp16`을 붙일 필요가 없습니다(붙이면 GPU에서 fp16으로 고정).
- 예전 방식으로 되돌리려면 `LEARNBOX_AMP=off`, 장치를 정해 두려면 `LEARNBOX_DEVICE=tpu`(또는 `cuda`, `cpu`)를 씁니다.
- 웹에서 시작하는 학습은 **서버가** 정밀도와 장치를 정하므로, 환경변수는 다른 셀이 아니라 **서버 명령 앞에** 붙여야 합니다:
```
!cd /content/claud && LEARNBOX_AMP=off setsid nohup python -m learnbox --data /content/data serve --port 8750 > /content/server.log 2>&1 < /dev/null &
```
- 환경변수 대신 웹 [학습] 탭 폼의 **장치**·**정밀도** 선택을 써도 됩니다. 폼에서 고른 값이 가장 먼저 쓰이고, '자동'이면 환경변수 → 설정(`training_device`, `lora_training.amp`) 순서로 정합니다. 설정은 4-7처럼 서버를 켜기 전에 바꿀 수 있습니다:
```
!cd /content/claud && python -c "from learnbox.config import Config; c=Config('/content/data'); c.update({'lora_training': {'amp': 'off'}}); print('설정 변경 완료')"
```

### 4-9. 서버 확인 (다음 셀에서)

```
!sleep 15 && timeout 10 curl -s -o /dev/null -w "서버 응답 코드: %{http_code}\n" http://127.0.0.1:8750/api/info
```
**확인:** `서버 응답 코드: 200` → 성공. `000`이면 [12. 문제 해결](#12-문제-해결) 참고.
처음 켤 때는 1분쯤 걸릴 수 있습니다. 로그로 상태 보기:
```
!tail -n 10 /content/server.log
```
`LearnBox 실행 중: http://127.0.0.1:8750`이 보이면 켜진 것입니다.

### 4-10. 외부 주소 도구(cloudflared) 설치 (세션마다 한 번)

```
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
!dpkg -i cloudflared-linux-amd64.deb > /dev/null
!which cloudflared
```
**확인:** `/usr/local/bin/cloudflared` 같은 경로가 한 줄 나오면 성공.

### 4-11. 외부 주소 만들기

```
!setsid nohup cloudflared tunnel --url http://127.0.0.1:8750 > /content/tunnel.log 2>&1 < /dev/null &
```
다음 셀에서 주소 확인:
```
!sleep 15 && grep -o "https://[a-z0-9.-]*trycloudflare.com" /content/tunnel.log | head -1
```
**확인:** `https://…trycloudflare.com` 주소가 나오면 성공. 이 주소를 브라우저에서 엽니다.

**휴대폰으로 열기: QR 코드 (선택)**
```
!pip install -q "qrcode[pil]"
```
```
import re, qrcode
from IPython.display import Image, display
m = re.search(r"https://[a-z0-9.-]*trycloudflare\.com", open("/content/tunnel.log", encoding="utf-8", errors="ignore").read())
if m:
    qrcode.make(m.group(0)).save("/content/url_qr.png")
    print(m.group(0))
    display(Image("/content/url_qr.png"))
else:
    print("주소가 아직 없습니다. 15초 뒤 다시 실행하세요.")
```
- 휴대폰 카메라로 찍으면 바로 열립니다. QR 화면을 캡처해 남에게 보내지 마세요(주소를 아는 사람은 누구나 로그인 화면을 열 수 있음).

---

## 5. 다음날 이어서 시작하기

> **가장 쉬운 방법:** [14-1](#14-1-한-셀로-시작--끝내기-권장)의 셀 하나로 아래 과정을 한 번에 합니다. 아래는 셀을 하나씩 실행하는 방법입니다.

새 세션은 `/content`가 비어 있으므로 다음 순서로 다시 준비합니다. **PIN 설정(4-6)은 하지 않습니다.**

1. 런타임 선택 (3장)
2. 드라이브 연결 (4-2)
3. 프로그램 받기 (4-3)
4. 패키지 설치 (4-4)
5. **백업에서 복원** (아래)
6. 체크포인트 위치 확인 (4-7, 필수) — 백업한 `config.json`에 이미 들어 있으면 다시 설정할 필요는 없고, 4-7의 `grep`으로 확인만 합니다
7. 서버 켜기·확인 (4-8, 4-9)
8. cloudflared 설치·주소 (4-10, 4-11)

### 백업에서 복원

**먼저 백업 DB가 멀쩡한지 검사합니다.** 깨진 백업을 복원하면 같은 오류가 반복됩니다.
```
!python -c "import sqlite3; c=sqlite3.connect('/content/drive/MyDrive/LearnBox/최신/learnbox.db'); print(c.execute('PRAGMA integrity_check').fetchone()[0]); print('문서', c.execute('SELECT COUNT(*) FROM documents').fetchone()[0])"
```
`ok`와 문서 수가 나오면 복원합니다. 오류가 나면 그 백업은 쓰지 말고 [12장](#12-문제-해결)의 `database disk image is malformed`를 보세요.

```
!mkdir -p /content/data
!cp "/content/drive/MyDrive/LearnBox/최신/learnbox.db" "/content/drive/MyDrive/LearnBox/최신/config.json" /content/data/
!cp -r "/content/drive/MyDrive/LearnBox/최신/models" /content/data/ 2>/dev/null
!cp -r "/content/drive/MyDrive/LearnBox/최신/files" /content/data/ 2>/dev/null
!cp -r "/content/drive/MyDrive/LearnBox/최신/results" /content/data/ 2>/dev/null
!mkdir -p /content/data/datasets && cp "/content/drive/MyDrive/LearnBox/최신/datasets/"*.jsonl /content/data/datasets/ 2>/dev/null
!ls /content/data
```
**확인:** `config.json`, `learnbox.db`와 `models` 폴더가 보이면 성공(`datasets`에는 Q&A·대화 학습 데이터가 들어 있습니다. 만든 적이 없으면 비어 있습니다). 복원한 DB도 한 번 더 검사하세요:
```
!python -c "import sqlite3; c=sqlite3.connect('/content/data/learnbox.db'); print(c.execute('PRAGMA integrity_check').fetchone()[0])"
```

> 최신 백업이 잘못된 상태라면 위 경로의 `최신`을 `이전_날짜`(예: `이전_2026-11-29`, 10-1 참고)로 바꿔 같은 방법으로 복원합니다.

> 예전에 `LearnBox/backup` 폴더에 백업했다면 위 경로의 `최신`을 `backup`으로 바꿔 같은 방법으로 복원합니다. 이 경우에도 먼저 검사하세요. 예전 백업에서 모델 폴더(`tiny-…`)가 `backup/` 바로 아래에 있다면 `!cp -r /content/drive/MyDrive/LearnBox/backup/tiny-* /content/data/models/`로 옮깁니다.

---

## 6. 웹 화면 접속과 사용

1. 4-11의 주소를 PC나 휴대폰 브라우저에서 엽니다.
2. **사용자 PIN** 또는 **관리자 PIN**으로 로그인합니다.
   - 관리자: 학습, 일시정지, 설정, 내보내기 가능
3. 처음 몇 초는 `502`가 날 수 있습니다. 20~30초 뒤 새로고침하세요.

| 탭 | 할 수 있는 일 |
|---|---|
| 검색 | 자료 검색, 질문하기(검색만·소형 AI·자체 언어·LoRA·온라인·온보드), 이 기기에 저장(오프라인 검색 사본) |
| 대화 | 챗봇과 여러 번 주고받는 대화(LoRA 또는 자체 언어 모델), 실시간 스트리밍·생성 중단·다시 만들기·이어서 생성, 추론 강도(Instant~Thinking Extra High·Auto), 생성 설정(프리셋·보조 모델·INT8), 챗봇 이름·말투 설정(관리자) |
| 자료 | 링크 수집, 실시간 검색 수집, 파일 올리기, 가져온 파일 목록, 예약 수집 목록, 문서 삭제(관리자) |
| 학습 | 학습 기기 확인, 자율 학습, 소형 AI 학습, 자체 언어 모델 학습(속도·정확성 옵션)·대화 학습(SFT)·고급 학습(DPO·RLVR), LoRA 학습, 의미 검색 색인, Q&A·대화 학습 데이터 만들기, 학습 결과 파일, 이 기기에서 학습(브라우저) |
| 모델 | 학습한 모델 보기(자체 언어 모델은 자료 정리·학습 속도·최적 가중치 표시), 평가하기, 내보내기·ZIP 받기, 이 모델과 대화, 이 기기로 받기, 이 기기에서 생성(온보드) |
| 작업 | 진행 상황, **일시정지 · 재개 · 지금까지 저장하고 끝내기 · 취소 · 이어서 재개** |
| 관리 | 설정(수집 허용 시간, 검색 제공자, 온라인 모델·API 키, CPU 사용 제한, **자체 언어 모델 기본값**(torch.compile·배치 자동·문맥 점진 확장·학습률 탐색·저품질/유사 문서 제거·대화 프리셋·보조 모델·INT8), 학습 중간 저장 위치 등), 외장 저장장치로 내보내기, 감사 기록 |

---

## 7. 학습하기

### 7-1. 어떤 크기를 고를까 (소형 AI)

| 크기 | 차원·층·헤드 | 대략 파라미터 | 언제 |
|---|---|---|---|
| 나노 | 128·2·4 | 약 67만 | 시험용, 휴대폰용 |
| 미니 | 256·4·4 | 약 400만 | 자료 수백만 글자 이하에서 안전한 시작 |
| 스몰 | 384·6·6 | 약 1,200만 | 자료를 정리한 뒤 |
| 베이스 | 512·8·8 | 약 2,800만 | 자료가 많을 때, 학습률 5e-4~1e-3 |
| 라지 | 768·12·12 | 약 9,200만 | 자료가 아주 많을 때만, T4에서 배치 8 이하 |

- 자료가 정리되지 않았으면(영어 조각, 표, 수식 섞임) 크기를 키워도 좋아지지 않습니다. **자료 정리가 먼저**입니다.
- 평가 손실(전 → 후)이 **내려가는지**로 판단합니다. 학습 손실만 내려가고 평가 손실이 오르면 외우는 중이니 멈춥니다.
- 직접 설정할 때 **차원은 헤드 수로 나누어떨어져야** 합니다(예: 192는 헤드 8·12 가능, 193은 불가).

### 7-2. 웹 화면에서 학습 (권장: 일시정지 가능)

[학습] 탭 → **소형 AI 모델 학습** → 크기·단계·배치 입력 → 시작 → [작업] 탭에서 진행 확인.

자체 언어 모델은 [학습] 탭 → **자체 언어 모델 학습 (SLM)** → 크기·Epoch 입력 → 시작입니다. 같은 카드에서 **학습률 자동 탐색**, **저품질·유사 문서 제거**, **속도 최적화**를 켜고 끌 수 있습니다. 기본값은 [관리] 탭 **자체 언어 모델 기본값**에서 바꿉니다. 끝나면 **자체 언어 모델 대화 학습 (SFT)** 카드로 대화를 가르칩니다.

### 7-3. 셀 명령으로 학습

> **TPU 런타임에서는 웹 화면(7-2)으로 학습하세요.** TPU는 한 프로세스만 쓸 수 있어서, 서버가 켜져 있을 때 셀 명령(`train-tiny`, `train-lora`, `resume-job`)을 따로 실행하면 "다른 프로세스가 TPU를 쓰고 있습니다" 안내와 함께 CPU로 학습하거나 오류가 납니다. 셀 명령을 쓰려면 먼저 서버를 끕니다(`!pkill -f "[l]earnbox --data"`).

소형 AI (베이스, 1000단계 예):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-tiny --preset base --steps 1000 --batch-size 16 --lr 0.0005 --checkpoint-minutes 5 > /content/train.log 2>&1 < /dev/null &
```

직접 크기 지정 예:
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-tiny --preset custom --d-model 640 --n-layer 10 --n-head 10 --seq-len 512 --vocab-size 8000 --steps 1000 --batch-size 16 --lr 0.0005 --checkpoint-minutes 5 > /content/train.log 2>&1 < /dev/null &
```

LoRA (지시형 모델, T4 또는 TPU 권장):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-lora --base-model Qwen/Qwen2.5-0.5B-Instruct --max-steps 300 --checkpoint-minutes 5 > /content/lora.log 2>&1 < /dev/null &
```

T4에서 3B LoRA (환경변수 없이 fp16으로 학습):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-lora --base-model Qwen/Qwen2.5-3B-Instruct --max-steps 300 --checkpoint-minutes 5 > /content/lora.log 2>&1 < /dev/null &
```
- T4는 bf16을 하드웨어로 지원하지 않아서 정밀도 `auto`(기본)가 fp16 혼합 정밀도를 고릅니다. 예전처럼 `LEARNBOX_AMP=fp16`을 붙일 필요가 없습니다.
- 끄려면 `--amp off`(예전 방식) 또는 `--amp fp32`를 붙입니다.
- Qwen2.5-3B는 비상업 라이선스입니다.

TPU(v5e-1)에서 LoRA (서버를 먼저 끈 뒤):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-lora --base-model Qwen/Qwen2.5-1.5B-Instruct --max-steps 300 --device tpu --checkpoint-minutes 5 > /content/lora.log 2>&1 < /dev/null &
```
- TPU는 bf16으로 학습합니다(`--amp`는 쓰지 않음). 첫 단계는 컴파일 때문에 몇 분 걸릴 수 있습니다.
- 측정 전까지는 1.5B를 권장합니다. 3B는 메모리(16GB)가 빠듯할 수 있습니다.
- `--device`를 빼도 TPU 런타임에서는 자동으로 TPU를 고릅니다.

CPU에서 학습할 때는 작게:
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-tiny --preset mini --steps 500 --batch-size 8 --lr 0.001 --checkpoint-minutes 5 > /content/train.log 2>&1 < /dev/null &
```

진행 확인:
```
!tail -n 5 /content/train.log
!nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
```
- GPU 사용률이 높고 메모리가 올라가 있으면 정상입니다. 메모리를 다 쓰지 않아도(예: 16GB 중 5GB) 사용률이 100%면 GPU를 꽉 쓰고 있는 것입니다.
- TPU 런타임에는 `nvidia-smi`가 없습니다. 로그(`tail`)나 [작업] 탭으로 확인하고, `tpu-info`가 있으면 `!tpu-info`로 TPU 사용량을 봅니다.
- 셀 명령으로 시작한 학습에는 **일시정지 버튼이 없습니다.** 대신 중간 저장됩니다(위 예시들은 `--checkpoint-minutes 5`라 5분마다, 이 옵션을 빼거나 웹 화면에서 시작한 학습은 기본 **10분**마다). 4-7 설정을 했으면 드라이브에 저장됩니다. 일시정지가 필요하면 웹 화면(7-2)으로 시작하세요.

### 7-3-1. GPU QLoRA와 평가 설정

QLoRA는 NVIDIA GPU에서 기반 모델을 4비트 NF4로 불러와 메모리 사용량을 줄이는 선택 기능입니다. 속도나 답변 품질이 반드시 좋아지는 것은 아닙니다. **TPU에서는 지원하지 않으므로 끄고 일반 LoRA를 사용합니다.** QLoRA를 켠 체크포인트는 재개할 때도 CUDA GPU와 관련 패키지가 필요합니다.

아래는 **웹에서 새 LoRA 학습을 시작하는 경우**입니다. 서버는 시작할 때 설정을 읽으므로 진행 중인 작업이 없을 때 서버를 중지하고, 설정을 바꾼 뒤 서버를 다시 시작하세요. 백업을 복원하는 시작 스크립트를 사용한다면 복원 완료 후 설정하세요. 서버와 별도 학습 프로세스가 켜진 채로 `config.json`을 동시에 수정하지 마세요.

1. 코랩 런타임을 T4 같은 NVIDIA GPU로 선택하고, 서버를 중지한 뒤 필요한 패키지를 설치합니다. 새 런타임에서는 패키지를 다시 설치해야 합니다.

```python
!pkill -f "[l]earnbox --data"
!pip install bitsandbytes accelerate
!nvidia-smi
```

2. `/content/data`가 준비된 상태에서 다음 셀로 설정합니다. 기존 PIN과 다른 설정은 유지됩니다.

```python
from learnbox.config import Config
c = Config('/content/data')
c.update({'lora_training': {'qlora': True, 'sft_ratio': 0.5, 'eval_every_steps': 50}})
print(c['lora_training'])
```

이 셀에서 `ModuleNotFoundError`가 나면 먼저 `%cd /content/claud`를 실행하세요. `qlora: True`는 QLoRA를 켭니다. `sft_ratio: 0.5`는 일반 문서와 Q&A·대화 자료가 모두 있을 때 Q&A·대화 배치를 고를 확률이 50%라는 뜻입니다. 0~1을 입력하거나 `None`으로 두어 자동으로 정할 수 있습니다. 한 종류만 있으면 그 자료만 사용합니다. `eval_every_steps: 50`은 독립 평가 자료가 있을 때 50단계마다 평가한다는 뜻입니다.

3. [4-8](#4-8-서버-켜기) 명령으로 서버를 다시 시작한 뒤 웹 [학습]에서 LoRA 학습을 시작합니다. `colab/start.sh`를 다시 실행하면 백업의 설정으로 복원될 수 있으니 주의하세요. 학습에 쓰이지 않은 평가 자료가 있으면 중간 평가에서 손실이 가장 낮았던 가중치를 결과로 저장합니다. 독립 평가 자료가 없으면 평가 손실은 표시되지 않고 마지막 가중치를 저장합니다. 손실이 낮아져도 답변이 사실이라는 보장은 없습니다. 중단 후 체크포인트를 재개하면 저장 당시 QLoRA·혼합 비율·평가 간격을 사용합니다.

TPU로 새 학습을 하거나 일반 LoRA로 돌아갈 때는 **서버를 중지하고** 다음 셀을 실행한 뒤 다시 시작합니다. 이미 만든 QLoRA 체크포인트의 재개 방식은 이 설정으로 바뀌지 않습니다.

```python
from learnbox.config import Config
c = Config('/content/data')
c.update({'lora_training': {'qlora': False}})
```

### 7-3-2. 학습 전후 답변 비교

학습에 사용하지 않은 질문과 근거를 직접 준비합니다. 아래는 형식 예시입니다. 실제 평가는 학습 자료와 겹치지 않는 질문·근거를 여러 개 준비하고, 기대 답변도 직접 검토해 넣으세요. 같은 문서의 조각과 정확히 같은 조각은 말뭉치 분리 때 함께 묶지만, 비슷한 문서나 별도로 만든 Q&A의 중복은 자동으로 모두 제거하지 않습니다.

```python
%%writefile /content/questions.jsonl
{"question":"수업은 언제 시작하나요?","contexts":[{"title":"일정","content":"수업은 월요일 오전 9시에 시작합니다."}],"reference":"월요일 오전 9시"}
```

아래의 모델 이름과 어댑터 경로를 본인의 값으로 바꾸세요. 어댑터 폴더는 학습 결과의 `data/models/lora-...` 경로입니다. 결과 파일이 이미 있으면 덮어쓰지 않으므로 다른 이름을 지정하세요.

```python
%cd /content/claud
!python -m learnbox.evaluate_qa /content/questions.jsonl --base-model Qwen/Qwen2.5-0.5B-Instruct --adapter /content/data/models/lora-여기에모델폴더 --output /content/eval-results.jsonl
!cat /content/eval-results.jsonl
```

결과에는 질문·근거·참고 답변과 기반 모델(`before`), LoRA 적용 모델(`after`)의 답변이 기록됩니다. 자동 채점은 하지 않으므로 사실 정확성, 근거 활용과 모르는 질문에 대한 답변을 사람이 비교하세요. `/content`의 결과는 세션 종료 시 사라지므로 필요한 경우 드라이브에 복사하세요.

### 7-3-3. 자체 언어 모델(SLM) 학습

외부 AI 모델·API 없이 내 자료만으로 토크나이저(자체 BPE, 어휘 8,192)와 모델을 처음부터 학습합니다. 정제·중복 제거 → 95/4/1 분할 → 토크나이저 → 토큰 수 측정 → 학습 → 검증·테스트 평가까지 한 번에 합니다.

- 크기: `slm-5m`(약 650만, 기본) → `slm-10m`(약 960만) → 필요하면 `slm-20m`(약 2,100만).
- 정밀도는 자동: T4 = FP16, TPU = BF16, CPU = FP32.
- 웹 화면: [학습] 탭 → **자체 언어 모델 학습 (SLM)** → 크기·Epoch 입력 → 시작.
- 판단: 모델 카드의 **검증 손실(전 → 후)**과 **테스트 손실**, 예시 생성을 비교합니다. slm-10m의 검증 손실이 slm-5m보다 낮을 때만 키웁니다.
- 7,800만 자(토큰 약 2,000만~5,000만)는 T4에서 slm-5m 1 Epoch가 수십 분 안팎입니다. 시간은 [작업] 탭의 남은 시간을 보세요.

### 7-3-4. 자체 언어 모델 대화 학습(SFT)과 대화

순서: 7-3-3으로 사전 학습 → 대화 학습(SFT) → [대화] 탭에서 **자체 언어 모델** 선택.

- 대화 학습 데이터는 외부 AI 없이 만듭니다. 챗봇 이름·말투 정체성 대화, 직접 쓴 `sft.jsonl`, 문서 제목·첫 문단 합성 대화를 씁니다.
- 복습 비율(기본 0.2)만큼 사전 학습 자료를 섞어 기존 지식이 지워지는 것을 줄입니다.
- 대화 화면 기능: 실시간 스트리밍, 생성 중단, 답변 다시 만들기, 이어서 생성, 생성 설정(Temperature·Top-P·Min-P·벌점·Beam).
- 소형 모델은 문장이 어색할 수 있습니다. 검증 손실이 내려가는지와 예시 답변을 보고 Epoch나 자료를 늘리세요.

### 7-3-5. 추론 모드 · 고급 학습 · 평가 · 내보내기 (자체 언어 모델)

- 추론 모드: [대화] 탭 → 자체 언어 모델 → **추론 강도**(Instant·Auto·Thinking Low~Extra High). 후보를 여러 개 만들어 가장 나은 답을 고릅니다. 강도가 높을수록 느립니다.
- 권장 순서: 사전 학습 → 대화 학습(SFT, 수학·논리 합성 포함) → **평가하기** → 필요하면 DPO나 RLVR(실험) → 다시 평가해 비교.
- 평가와 내보내기는 [모델] 탭 모델 카드의 버튼으로 합니다. 내보낸 ZIP은 **ZIP 받기**로 받습니다.

### 7-3-6. 자체 언어 모델 속도·정확성 최적화

- T4에서는 torch.compile, VRAM 배치 자동 설정, 문맥 점진 확장이 자동으로 켜집니다. 첫 단계는 컴파일 때문에 1~2분 걸릴 수 있습니다.
- 저품질·유사 문서 제거는 기본으로 켜져 있습니다. 제거된 수는 작업 결과의 `cleaning.quality`에서 봅니다.
- 학습률 자동 탐색은 시작 전 몇 분을 더 쓰지만 정확도에 도움이 됩니다(`--lr-search`).
- 대답을 빠르게: 같은 데이터로 작은 모델(예: `--target-params 1000000`)을 하나 더 학습하고, [대화] → 생성 설정 → **보조 모델**로 고르세요. 매번 고르기 싫으면 [관리] → 자체 언어 모델 기본값 → **기본 보조 모델**에 저장합니다. 대화 아래 통계의 **보조 모델 수락률**이 높을수록 빨라집니다(30% 미만이면 효과가 작음).
- 사실 위주 질문은 생성 설정 **프리셋 → 사실 위주**가 좋습니다. [관리]에서 기본 프리셋으로 저장할 수 있습니다.
- CPU INT8은 큰 모델에서만 빨라집니다. 1,000만 파라미터 안팎에서는 오히려 느릴 수 있어 기본은 꺼져 있습니다.
- 효과 확인: [모델] 탭 모델 카드의 **자료 정리**(지운 중복·유사·저품질 문서 수), **학습 속도**(토큰/초), **속도 최적화**(torch.compile·문맥 점진 확장), **배치 × 누적**, **학습률(자동 탐색)** 줄을 봅니다.

### 7-4. 학습 결과 보관

완료된 모델은 `/content/data/models`에 저장됩니다. [10. 백업](#10-백업)으로 드라이브에 옮기세요.

---

## 8. 일시정지 · 중간 저장 · 이어서 재개

### 8-1. 일시정지와 재개 (웹 화면)

[작업] 탭의 학습 카드에서:
- **일시정지**: 그 시점까지 체크포인트를 저장하고 멈춤
- **재개**: 이어서 학습
- **지금까지 저장하고 끝내기**: 남은 단계를 건너뛰고 지금 상태로 모델 저장
- **취소**: 버림 (체크포인트도 삭제)

> 일시정지해도 서버는 저장장치를 쓰고 있습니다. 세션을 끝내려면 백업 후 종료하세요.

### 8-2. 다음날 이어서 재개

1. 오늘: 일시정지(또는 그냥 두기, 기본 10분마다 자동 저장, 셀 명령에 `--checkpoint-minutes 5`를 주면 5분마다) → **[10. 백업](#10-백업)** (작업 기록이 든 `learnbox.db` 필수)
2. 내일: [5장](#5-다음날-이어서-시작하기) 순서로 준비 → 서버·주소 열기
3. 관리자 로그인 → [작업] 탭 → 해당 학습 카드의 **이어서 재개 (N/M단계부터)**

셀 명령으로 이어서 할 때:
```
!cd /content/claud && python -m learnbox --data /content/data jobs --limit 5
!cd /content/claud && setsid nohup python -m learnbox --data /content/data resume-job 작업번호 > /content/resume.log 2>&1 < /dev/null &
```
TPU 런타임에서 셀 명령으로 이어서 할 때는 서버를 먼저 끕니다(7-3의 주의). 웹 화면의 **이어서 재개**를 쓰면 그럴 필요가 없습니다.

### 8-3. 꼭 지킬 것

- 체크포인트 저장 위치가 **드라이브**(`/content/drive/MyDrive/LearnBox/ckpt`)여야 다음날 남아 있습니다(4-7).
- 데이터 폴더 경로(`/content/data`)를 바꾸지 마세요. 체크포인트는 학습 자료 경로를 기억합니다.

### 8-4. 다른 런타임에서 이어서 재개 (TPU ↔ T4)

일반 LoRA와 소형 모델은 TPU 세션이 끝난 뒤 T4에서, 또는 T4에서 TPU나 CPU로 이어서 할 수 있습니다. QLoRA 체크포인트는 CUDA GPU에서만 재개할 수 있습니다.

1. 학습을 시작한 뒤 [10. 백업](#10-백업)을 해 둡니다(작업 기록이 든 `learnbox.db`가 있어야 [작업] 탭에 이어서 재개가 나옴). 체크포인트는 드라이브에 있어야 합니다(4-7).
2. 새 런타임(T4 또는 v5e-1 TPU)을 고르고 [5장](#5-다음날-이어서-시작하기) 순서로 준비합니다.
3. [작업] 탭에서 **이어서 재개**를 누릅니다.

- 체크포인트는 TPU에서도 CPU 텐서로 저장되므로 어느 장치에서나 읽을 수 있습니다.
- 이어서 재개는 원래 장치를 이어받지 않고 **지금 런타임의 장치**(자동 선택)에서 합니다. 셀 명령으로 장치를 정하려면 `resume-job 작업번호 --device tpu`(또는 `cuda`, `cpu`)를 씁니다.
- 장치가 바뀌면 LoRA 정밀도는 새 장치 기준으로 다시 고릅니다(TPU는 bf16, T4는 fp16). 안내 문구로 알려 줍니다.
- 결과는 끊기지 않은 학습과 비트 단위로 같지는 않습니다(장치가 바뀐 재개라서).

---

## 9. 부가 기능

### 9-1. 실시간 검색 수집 (GPU 불필요)

웹: [자료] 탭 → **실시간 검색 후 수집** → 낱말 입력 → 검색 · 수집 → [작업] 탭에서 "새 문서 ○개" 확인.

셀 명령:
```
!cd /content/claud && python -m learnbox --data /content/data websearch "고구려" --limit 5
```

### 9-2. 지정 링크 수집

```
!cd /content/claud && python -m learnbox --data /content/data collect "https://ko.wikipedia.org/wiki/고구려" --depth 1
```
- `--depth`는 같은 사이트 안에서 따라갈 링크 단계(0~2)입니다.

### 9-3. 파일 가져오기

웹: [자료] 탭 → 파일 선택(끌어다 놓기). txt, md(markdown), csv, tsv, json, jsonl, html(htm), xml, pdf(글자가 있는 PDF만), docx(본문 문단만), srt, log 지원. `.doc`, `.hwp`, 스캔 PDF, `.pptx`는 안 됩니다(먼저 docx나 txt로 바꾸세요).

**한도 (기본값)**
- 파일 하나 최대 **50MB**
- 파일 하나당 최대 **5,000개 문서** (jsonl은 한 줄이 문서 하나입니다. 넘는 부분은 가져오지 않고 `문서가 너무 많아 처음 5000개만 가져왔습니다.` 안내가 나옵니다.)
- 너무 짧은 글은 저장하지 않습니다: 파일에서 가져온 문서는 **20자 미만**, 웹 수집(9-1, 9-2) 페이지는 본문 **200자 미만**이면 버립니다.

**웹으로 올릴 때**
- 웹 업로드는 코랩 외부 주소(터널)를 거치므로 큰 파일은 `올리지 못했습니다 (연결이 끊겼습니다)`로 실패합니다. 한도 설정을 올려도 해결되지 않습니다.
- 그래서 **10MB 안팎으로 나눈 조각**을 올리세요. 큰 조각은 처리에 100초가 넘게 걸려 `HTTP 524`로 실패할 수 있습니다(터널이 100초가 넘는 요청을 끊음, 가져오기 자체는 서버에서 계속될 수 있으니 [자료] 탭에서 문서 수를 먼저 확인). 조각 하나가 4,000문서를 넘지 않게 나누면 한도 설정을 바꿀 필요가 없습니다. 아주 큰 파일은 아래의 **경로로 가져오기**가 가장 확실합니다.
- 같은 조각을 두 번 올려도 괜찮습니다(아래).

**같은 파일을 올리면**
- 내용이 바이트까지 같은 파일은 이름이 달라도 `이미 가져온 파일입니다`로 건너뜁니다(저장하지 않음).
- 내용만 같은 다른 파일(예: txt와 docx로 따로 저장), 같은 문장이 여러 파일에 있는 경우는 **걸러지지 않습니다.** 문장 단위 중복 제거는 [9-10](#9-10-자료-정제-중복-제거)에서 합니다.

**큰 파일은 경로로 가져오기 (코랩)**
코랩은 PC의 디스크를 볼 수 없습니다. 파일을 먼저 **구글 드라이브에 직접** 올리세요(drive.google.com 또는 Google Drive 데스크톱 앱, LearnBox 웹 화면 말고). 그다음:

1. 서버를 끄고 한도를 올립니다.
```
!pkill -f "[l]earnbox --data"
```
```
%%writefile /content/set_ingest.py
from learnbox.config import Config
c = Config('/content/data')
c.update({'ingest': {'max_file_mb': 2048, 'max_docs_per_file': 2000000}})
print(c['ingest'])
```
```
!cd /content/claud && PYTHONPATH=/content/claud python /content/set_ingest.py
```
`{'max_file_mb': 2048, 'max_docs_per_file': 2000000}`이 나오면 적용된 것입니다.

2. 드라이브에서 `/content`로 복사하고 가져옵니다(고RAM 런타임 권장).
```
!mkdir -p /content/input
!cp "/content/drive/MyDrive/LearnBox/raw_crawled.jsonl" /content/input/
!ls -lh /content/input
!cd /content/claud && python -m learnbox --data /content/data ingest "/content/input/raw_crawled.jsonl"
```
- `cp`에서 `No such file`이 나오면 파일 위치가 다른 것입니다: `!find /content/drive/MyDrive -name "raw_crawled*" 2>/dev/null`
- 이름이 `.gz`로 끝나면 `!gunzip -k 파일이름.gz`로 먼저 풉니다(`.gz`는 가져올 수 없음).
- 명령에 공백이 있는 경로는 큰따옴표로 감쌉니다.

3. 메모리가 부족해 멈추면 나눠서 가져옵니다(한도를 올리지 않아도 됩니다).
```
!cd /content/input && split -l 4000 -d raw_crawled.jsonl part_
!cd /content/claud && ls /content/input/part_* | xargs -n 1 python -m learnbox --data /content/data ingest
```
- 조각마다 차례로 가져옵니다. 하나가 실패해도 다음 조각으로 넘어갑니다.

4. 끝나면 확인하고, 백업합니다([10장](#10-백업)).
```
!cd /content/claud && python -m learnbox --data /content/data status
```
- 가져오기가 끝나기 전에는 서버를 켜지 마세요(같은 DB를 동시에 쓰면 깨질 수 있음).
- 한도는 끝난 뒤 되돌려도 되고(`max_file_mb` 50, `max_docs_per_file` 5000) 그대로 둬도 됩니다.

**문서는 지웠는데 같은 파일이 "이미 가져온 파일"로 막힐 때**
문서를 지워도 파일 기록(지문)이 남아 있어서입니다. 서버를 끄고, 문서가 없는 파일 기록만 지웁니다.
```
%%writefile /content/fix_files.py
import sqlite3
c = sqlite3.connect('/content/data/learnbox.db')
n = c.execute('DELETE FROM files WHERE id NOT IN (SELECT file_id FROM documents WHERE file_id IS NOT NULL)').rowcount
c.commit()
print('지운 파일 기록', n)
```
```
!pkill -f "[l]earnbox --data"
!python /content/fix_files.py
```
- `database is locked`가 나오면 [12장](#12-문제-해결)을 보세요. 이 작업 전에 현재 DB를 백업해 두세요.

### 9-4. 의미 검색 색인 (뜻이 비슷한 글 찾기)

```
!cd /content/claud && python -m learnbox --data /content/data index-embeddings
```
- 학습과 별개입니다. 검색 품질과 LoRA·대화의 자료 참고 품질을 높입니다. 학습 결과에는 영향이 없습니다.
- 중간에 멈춰도 다시 실행하면 이어서 만듭니다. 자료를 추가했으면 다시 실행하세요(새 부분만 계산).
- 색인은 `learnbox.db`에 들어가므로 백업하면 같이 보관됩니다.

**GPU로 하려면 (중요)**
기본 설정은 CPU로 색인합니다. GPU 런타임이어도 설정이 없으면 GPU를 쓰지 않습니다. 서버를 끄고 설정을 바꾸세요.
```
%%writefile /content/set_emb.py
from learnbox.config import Config
c = Config('/content/data')
c.update({'embeddings': {'device': 'auto'}})
print(c['embeddings'])
```
```
!pkill -f "[l]earnbox --data"
!cd /content/claud && PYTHONPATH=/content/claud python /content/set_emb.py
```
색인을 돌리는 동안 다른 셀에서 GPU 사용을 확인합니다:
```
!nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
```
- 걸리는 시간(추정): T4에서 약 16만 조각이 30분~1시간, CPU에서는 몇 시간~하루. 먼저 조금 돌려 1,000개에 걸린 시간을 재면 전체 시간을 계산할 수 있습니다.
- **TPU는 색인에 쓰이지 않습니다.** TPU 런타임이라면 색인은 CPU로 합니다. 색인은 학습을 마친 뒤 T4 런타임에서 따로 돌리는 것을 권합니다.

### 9-5. 질문하기

웹: [검색] 탭 → 질문 입력 → 답변 모델 선택 → 질문하기.

| 답변 모델 | 특징 |
|---|---|
| 검색만 | 자료와 핵심 문장 그대로 |
| 소형 AI | 자료의 말투 흉내, 사실 답변은 어려움 |
| LoRA | 지시형 모델 기반, 자연스러움, GPU 권장 |
| 온라인 | Claude API, API 키 필요, 자료 일부가 외부로 전송 |

### 9-6. 상태 확인

```
!cd /content/claud && python -m learnbox --data /content/data status
!cd /content/claud && python -m learnbox --data /content/data models
```

### 9-7. 모델을 휴대폰에서 쓰기

[모델] 탭 → **이 기기로 받기** → 휴대폰 브라우저에서 생성. (외부 주소로 휴대폰에서 접속)

### 9-8. 챗봇과 대화하기 (LoRA)

웹: [대화] 탭에서 이름을 정하고(관리자, '챗봇 이름·말투') 말을 걸면 됩니다. "안녕 넌 누구야" → "저는 ○○입니다".

이름을 모델에 학습시키려면 (학습 전에도 지시문으로 이름은 적용됨):
1. [학습] 탭 → **대화 학습 데이터 만들기** (외부 전송 없음)
2. LoRA 학습 ('대화 학습 데이터도 사용'이 켜져 있으면 함께 학습)
3. 작업 카드의 **정체성 시험 N%** 확인 (시스템 지시문 없이도 이름을 말하는 비율)

- 정체성 질문은 같은 답을 반복해서 학습하므로 **외우는** 성격이 큽니다. 질문 표현이 달라도 비슷하게 답하지만, 같은 답만 나오면 단계를 줄이세요.
- 이름을 바꿨으면 대화 학습 데이터를 다시 만들고 다시 학습하세요.
- 같은 문장이 반복되는 적은 자료로 단계를 많이 돌리면 모델이 자료를 그대로 외워 되풀이합니다. 평가 손실이 0에 가깝게 떨어지면 단계를 줄이세요.
- 0.5B 모델은 한국어 대화가 서툽니다. 1.5B 이상을 권합니다(3B는 비상업 라이선스).

셀 명령 (서버를 끈 상태에서):
```
!cd /content/claud && python -m learnbox --data /content/data build-chat
!cd /content/claud && python -m learnbox --data /content/data chat -m "안녕 넌 누구야" -m "고구려 수도는 어디였어?"
```

### 9-9. Q&A 학습 데이터와 API 키

[학습] 탭의 **Q&A 학습 데이터 만들기**는 온라인 모델(Claude)이 자료 조각마다 질문·답변을 만듭니다. **자료 일부가 외부로 전송되고 요금이 듭니다.**

| 항목 | 추천 | 설명 |
|---|---|---|
| 조각 수 | 처음 **50**, 확인 뒤 300~500 | 조각 하나는 약 800자입니다. 자료가 크면 전부 만들면 비용이 큽니다. |
| 조각당 질문 | **2** | 3 이상이면 데이터는 늘지만 비용과 중복도 늘어납니다. |
| 모델 | `claude-opus-5-5`(기본) | 질문·답변 품질이 대화 품질에 직접 영향을 줍니다. |
| 추론 강도(effort) | `medium`(기본), 품질이 부족하면 `high` | |

- **비용 감각:** 조각 하나마다 온라인 모델을 **한 번** 부릅니다. 조각 50개면 약 50번 호출, 조각당 질문 2개면 Q&A 약 100쌍이 만들어집니다(조각 300개면 약 300번 호출, 약 600쌍).

처음에는 작게 만들어 `qa.jsonl`의 질문·답변이 자료에 맞는지 10~20개 확인한 뒤 늘리세요.

**API 키**
- 키는 이 매뉴얼에도, 채팅에도, 셀에도 **직접 붙여 넣지 마세요.**
- 웹 [관리] 탭 → 설정 → 온라인 모델 → **API 키**에 입력하고 저장합니다(저장 뒤 `********`로 보임).
- 또는 코랩 왼쪽 🔑(보안 비밀)에 `ANTHROPIC_API_KEY`를 저장하고, **서버를 켜기 전에** 아래 셀을 실행합니다.
```
import os
from google.colab import userdata
os.environ["ANTHROPIC_API_KEY"] = userdata.get("ANTHROPIC_API_KEY")
```
확인: `!echo ${ANTHROPIC_API_KEY:+설정됨}`에서 `설정됨`이 나오면 됩니다.
- 키를 **비워 두면** 온라인 질문과 Q&A 만들기만 안 됩니다. 검색·LoRA·소형 AI·대화는 키 없이 동작합니다.
- **Gemini 등 다른 회사의 키는 쓸 수 없습니다.** Claude(Anthropic) 키만 지원합니다.

### 9-10. 자료 정제 (중복 제거)

LearnBox는 같은 **파일**만 걸러내고, 깨진 글자·너무 짧거나 긴 문장·중복 문장은 걸러내지 않습니다. 필요하면 **가져오기 전에** 정제한 파일을 만드세요.

정제 스크립트용 **추천값**(아래 코드가 쓰는 값):

| 항목 | 값 |
|---|---|
| 최소 문장 길이 | 15자 |
| 최대 문장 길이 | 300자 (넘는 줄은 표·목록·깨진 줄바꿈인 경우가 많음) |
| 정상 문자 비율(한글·영문·숫자·공백) | 0.85 이상 |
| 자모만 나열된 줄(`ㅋㅋㅋㅋ`, 키보드 오입력) | 제거 |
| 중복 문장 | 제거 |
| 주제 유사도(선택) | 의미 비교 기준 0.75 (단어 겹침 TF-IDF라면 0.1 안팎에서 조정) |

LearnBox **자체 기준**은 이와 별개입니다: 파일 문서 20자 미만은 저장 안 함, 웹 수집 페이지는 본문 200자 미만이면 버림, 소형 AI 학습 자료를 만들 때 50자 미만 조각은 뺌. 15자 문장도 가져올 수는 있지만, 짧은 줄만 모인 문서는 20자 기준에 걸릴 수 있습니다.

정제 + 중복 제거 코드(드라이브의 jsonl 또는 txt를 읽어 `/content/final_clean.txt`를 만듭니다):
```
%%writefile /content/clean.py
import json, re, hashlib
src = "/content/drive/MyDrive/LearnBox/raw_crawled.jsonl"   # 파일 위치에 맞게 바꾸세요
dst = "/content/final_clean.txt"
rx_ws = re.compile(r"\s+")
rx_jamo = re.compile(r"[ㄱ-ㅎㅏ-ㅣ]{2,}")
rx_ok = re.compile(r"[가-힣a-zA-Z0-9\s]")
def ok(s):
    return 15 <= len(s) <= 300 and not rx_jamo.search(s) and len(rx_ok.findall(s)) / len(s) >= 0.85
seen = set()
kept = drop = total = 0
with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as g:
    for row in f:
        try:
            text = json.loads(row).get("text", "")
        except Exception:
            text = row
        for ln in re.split(r"[\n.!?]+", text):
            s = rx_ws.sub(" ", ln).strip()
            total += 1
            if not ok(s):
                drop += 1
                continue
            h = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
            if h in seen:
                drop += 1
                continue
            seen.add(h)
            g.write(s + "\n")
            kept += 1
print(f"전체 {total:,}문장 / 남김 {kept:,} / 제거 {drop:,}")
```
```
!python /content/clean.py
!head -n 10 /content/final_clean.txt
```
- 1GB가 넘는 파일은 메모리를 많이 씁니다. 고RAM 런타임에서 실행하세요.
- 정확히 같은 문장만 중복으로 봅니다(공백 차이는 무시).
- 문장은 `[\n.!?]+`로 나누므로 `3.14`, `U.S.` 같은 소수점·약어에서도 잘립니다. 줄이려면 코드의 `re.split(r"[\n.!?]+", text)`를 한국어 문장 끝(`다.`, `요.`, `음.`, `임.`)과 줄바꿈에서만 나누는 `re.split(r"(?<=[다요음임])[.!?]\s*|\n+", text)`로 바꿉니다(대신 영어 문장은 덜 나뉩니다).
- 결과 파일은 `split -l 100000 -d`로 나눠 [9-3](#9-3-파일-가져오기)처럼 가져옵니다.
- 이미 LearnBox에 가져온 자료의 중복을 보려면 서버를 끈 뒤 `documents`의 `content_hash`가 같은 문서를 세어 봅니다(문서가 겹치면 [자료] 탭에서 관리자가 삭제). 문장 단위 중복은 정리한 파일을 새로 가져와야 반영됩니다.

### 9-11. 자율 학습

허용된 시간대에 조금씩 스스로 자료를 수집하고, 새 자료가 모이면 이어서 학습합니다. 끝낼 때 **학습 종료**를 누르면 마지막 학습 뒤 배운 내용(문서·검색 색인·모델·보고서)을 `results/`에 파일로 만듭니다.

웹: [학습] 탭 → **자율 학습**(관리자) → 학습 대상(소형 AI, LoRA, 의미 검색 색인, Q&A 데이터)·크기·주기를 고르고 **자율 학습 시작** → 끝낼 때 **학습 종료** → [학습] 탭 아래 **학습 결과 파일**에서 확인.

- **서버가 켜져 있는 동안에만** 돕니다. 코랩 세션이 끊기면 멈추므로, 오래 돌리려면 중간중간 [10장](#10-백업) 백업을 하세요.
- **TPU 런타임에서는 학습 대상 중 의미 검색 색인이 CPU로 돕니다**(TPU는 소형 AI·LoRA 학습에만 씁니다). 학습 장치는 폼에서 고를 수 있고 '자동'이면 런타임에 맞춥니다.
- 끝내기 전에 코랩을 닫으면 결과 파일이 만들어지지 않습니다. 반드시 **학습 종료**를 누르고 완료될 때까지 기다린 뒤 백업하세요.
- 결과 파일은 `/content/data/results`에 만들어지고 백업에 포함됩니다. 학습 종료 때 결과를 다른 폴더(예: 드라이브 `/content/drive/MyDrive/LearnBox_results`)로 복사하려면 [관리] 탭 → 설정 → **자율 학습 기본값 → 학습 종료 시 결과 복사 위치**에 적습니다(비우면 복사 안 함).

셀 명령(서버를 끈 상태에서, 한 창에서 직접 돌리기):
```
!cd /content/claud && python -m learnbox --data /content/data autolearn status
!cd /content/claud && python -m learnbox --data /content/data results
```
- `autolearn status`는 지금 단계와 다음 수집·학습 시각을, `results`는 만들어진 결과 파일 목록을 보여 줍니다.
- 셀에서 `autolearn run`으로 직접 돌릴 수도 있지만 서버와 동시에 쓰면 안 되고 셀이 길게 묶이므로, 코랩에서는 웹 화면 쓰기를 권합니다.

### 9-12. 예약 수집과 수집 허용 시간

- **예약 수집 목록**: [자료] 탭 → 종류(검색어 또는 링크)와 내용을 넣고 **추가**합니다(목록에서 지울 수 있습니다). **자동 수집은 기본으로 꺼져 있습니다.** [관리] 탭 → 설정에서 **예약 목록 자동 수집**을 켜고 간격(기본 60분)을 정하면, 서버가 켜져 있는 동안 허용 시간에 목록을 하나씩 조금씩 수집합니다(학습은 하지 않음). 자율 학습 중에는 자율 학습이 같은 일을 하므로 이 수집기는 쉽니다.
- **수집 허용 시간**: [관리] 탭 → 설정에서 요일·시간대와 시간대(기본 `Asia/Seoul`, 매일 00:00~24:00)를 정합니다. 허용 시간 밖에서는 수집 명령이 `수집 허용 시간이 아닙니다`로 멈춥니다. 코랩은 UTC가 아니라 설정의 시간대로 판단합니다.
- 수집은 robots.txt를 지킵니다([13장](#13-보안과-주의-사항)). 허용 도메인을 정하면 그 도메인만 수집합니다(비우면 모두 허용, 차단 목록은 항상 적용).

### 9-13. 셀 명령 모음 (검색·질문·예상·결과)

웹 화면 없이 셀에서 바로 확인할 때 씁니다(안전하게 **서버를 끈 상태**에서 실행하세요).
```
!cd /content/claud && python -m learnbox --data /content/data search "고구려 수도" --limit 5
!cd /content/claud && python -m learnbox --data /content/data ask "고구려 수도는 어디였어?" --engine search
!cd /content/claud && python -m learnbox --data /content/data estimate --kind tiny --preset base
```
- `search`: 키워드·의미 검색. `--mode keyword|semantic|hybrid`(기본 hybrid, 의미 검색 색인이 없으면 키워드로 찾습니다), `--sources link,search,file`.
- `ask`: `--engine search`(자료 그대로)·`tiny`·`lora`·`online`. `tiny`·`lora`는 `--model-id 번호`를 주면 그 모델로, 생략하면 가장 최근 모델로 답합니다(번호는 `models`로 확인, 9-6). `online`은 API 키가 필요합니다(9-9).
- `estimate`: 소형 AI 크기(`--preset`)나 LoRA(`--kind lora --base-model …`)의 파라미터 수, 파일 크기, 학습 메모리를 미리 계산합니다. 학습을 돌리기 전에 T4 16GB에 들어가는지 볼 때 씁니다.
- Q&A 학습 데이터는 셀에서도 만듭니다(온라인 모델 사용, 요금): `!cd /content/claud && python -m learnbox --data /content/data build-qa --limit-chunks 50 --per-chunk 2`

### 9-14. 내보내기·검증·가져오기 (export · import)

[10장 백업](#10-백업)과 다른 기능입니다. 백업은 LearnBox를 통째로 되살리는 용도, 내보내기는 **자료·모델·학습 말뭉치를 체크섬(manifest.json)과 함께 한 폴더로 묶어 다른 곳에 옮기는 용도**입니다.

웹: [관리] 탭 → **외장 저장장치로 내보내기** → 저장 위치를 입력 → 포함할 것(자료·인덱스, 모델, 학습 말뭉치) 선택. 코랩에서는 저장 위치를 드라이브 폴더로 씁니다(예: `/content/drive/MyDrive/LearnBox_export`, 데이터 폴더 `/content/data` 안은 안 됩니다).

셀 명령:
```
!mkdir -p /content/drive/MyDrive/LearnBox_export
!cd /content/claud && python -m learnbox --data /content/data export /content/drive/MyDrive/LearnBox_export --include database models datasets --admin-pin 관리자PIN
```
- 결과는 `LearnBox-export-날짜-시각` 폴더입니다. `--admin-pin`을 쓰면 셀에 PIN이 남으니 웹 화면 내보내기를 권하고, 셀로 했다면 실행 뒤 그 셀의 PIN을 지우세요.
- 포함 항목을 줄이려면 `--include`에 원하는 것만 적습니다(`database models datasets` 중).
- **내보내기에는 `config.json`(PIN)이 들어가지 않습니다.** 설정과 PIN까지 되살리려면 백업(10장)을 쓰세요.

내보낸 폴더 검사와 다른 LearnBox로 가져오기:
```
!cd /content/claud && python -m learnbox --data /content/data verify "/content/drive/MyDrive/LearnBox_export/LearnBox-export-날짜-시각"
!cd /content/claud && python -m learnbox --data /content/data import "/content/drive/MyDrive/LearnBox_export/LearnBox-export-날짜-시각"
```
- `verify`는 모든 파일의 체크섬이 맞는지 보고, `import`는 검사에 통과한 폴더만 가져옵니다.
- 가져오기는 **문서를 합치고**(이미 있는 문서는 건너뜀) 모델·말뭉치 폴더는 이름이 겹치지 않는 것만 복사합니다. 의미 검색 색인은 가져오지 않으므로 [9-4](#9-4-의미-검색-색인-뜻이-비슷한-글-찾기)를 다시 실행하세요.
- 가져오기 전에 현재 `learnbox.db`를 [10장](#10-백업)으로 백업해 두세요. 서버를 끈 상태에서 하세요.

### 9-15. 이 기기(브라우저) 기능

코랩이 아니라 **보고 있는 PC·휴대폰 브라우저 안에서** 도는 기능입니다. 코랩 GPU·TPU를 쓰지 않습니다.
- **오프라인 검색 사본**: [검색] 탭 → **이 기기에 저장** → 크기(자동·작게·보통·크게)를 고르고 **사본 받기 / 갱신**. 인터넷 없이 검색할 수 있습니다.
- **이 기기에서 학습(온디바이스)**: [학습] 탭 → 브라우저 안에서 아주 작은 글자 단위 모델을 직접 학습합니다. 느리고 학습 중에는 화면을 켜 둬야 합니다(코랩 학습이 아닙니다). 누구나 쓸 수 있습니다.
- **이 기기에서 생성(온보드)**: [모델] 탭 → 소형 AI 모델의 **이 기기로 받기** 후 시작 문장을 넣어 생성합니다(9-7).
- 이 기능들의 결과는 브라우저에 저장되므로 코랩 백업에 들어가지 않습니다.

---

## 10. 백업

**원칙**
- 백업은 **서버와 모든 작업(학습·색인·가져오기)이 끝난 뒤에만** 합니다. 쓰는 중인 DB를 복사하면 깨진 백업이 만들어집니다.
- 파일을 `cp`로 직접 복사하지 말고 아래 스크립트(SQLite 공식 백업 방식)를 씁니다.
- 백업은 **검사를 통과한 것만** 남깁니다. 검사에 실패하거나, 작업 DB가 없거나, 문서 수가 기존 백업의 절반 아래로 줄었으면 멈추고 기존 백업은 그대로 둡니다(빈 DB로 덮어쓰는 사고 방지).
- 백업은 항상 같은 폴더(`LearnBox/최신`)를 갱신합니다. 바뀐 모델·파일만 복사하므로 두 번째부터 빠릅니다.
- 하루에 한 번, 갱신하기 전의 `최신`을 `이전_날짜` 폴더로 복사해 둡니다(최근 3개만 남김). 잘못된 상태로 백업해도 전날 상태로 돌아갈 수 있습니다.

### 10-1. 백업 스크립트 만들기 (세션마다 한 번)

> 14-1의 `stop.sh`를 쓰면 이 셀은 필요 없습니다(저장소의 `colab/backup_drive.py`가 같은 내용입니다). 셀을 하나씩 실행할 때만 아래로 만듭니다.

```
%%writefile /content/backup_drive.py
import sqlite3, shutil, os, sys, json, datetime
data = "/content/data"
base = "/content/drive/MyDrive/LearnBox"
dst_root = os.path.join(base, "최신")
KEEP_PREV = 3   # 날짜별 이전 세트를 몇 개 남길지 (0이면 만들지 않음)
FORCE = "--force" in sys.argv   # 문서 수가 크게 줄어도 백업 (일부러 지웠거나 새로 시작했을 때만)
now = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=9)))   # 한국 시간

# 0) 작업 DB가 정상인지 먼저 확인 (없는 DB를 열면 빈 DB가 새로 생겨 백업을 덮어씀)
src_db = os.path.join(data, "learnbox.db")
def doc_count(path):
    if not os.path.exists(path):
        return None
    try:
        c = sqlite3.connect(path)
        n = c.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        c.close()
        return n
    except sqlite3.Error:
        return None
new_n = doc_count(src_db)
if new_n is None:
    print("중단: /content/data/learnbox.db가 없거나 읽을 수 없습니다. 기존 백업은 그대로 둡니다.")
    print("      새 세션이면 5장으로 복원부터 하세요. 처음 시작했다면 서버를 한 번 켰다 끈 뒤 백업하세요.")
    sys.exit(1)
old_n = doc_count(os.path.join(dst_root, "learnbox.db"))
if old_n and new_n < old_n / 2 and not FORCE:
    print(f"중단: 문서 수가 기존 백업 {old_n:,}개 → 지금 {new_n:,}개로 절반 넘게 줄었습니다. 기존 백업은 그대로 둡니다.")
    print("      복원을 빠뜨린 것이 아닌지 확인하세요. 일부러 지웠거나 새로 시작했다면: !python /content/backup_drive.py --force")
    sys.exit(1)

# 1) 하루 한 번, 갱신 전의 최신을 이전_날짜로 남김
prev = os.path.join(base, "이전_" + now.date().isoformat())
if KEEP_PREV > 0 and os.path.isdir(dst_root) and not os.path.exists(prev):
    shutil.copytree(dst_root, prev, ignore=shutil.ignore_patterns("*.tmp"))
    print("이전 세트 보관:", prev)
olds = sorted(d for d in os.listdir(base) if d.startswith("이전_"))
for d in olds[:max(0, len(olds) - KEEP_PREV)]:
    shutil.rmtree(os.path.join(base, d))
    print("오래된 이전 세트 삭제:", d)
os.makedirs(dst_root, exist_ok=True)

# 2) DB: SQLite 백업 → 검사 → 통과한 것만 교체
tmp_db = os.path.join(dst_root, "learnbox.db.tmp")
for p in (tmp_db, tmp_db + "-wal", tmp_db + "-shm", tmp_db + "-journal"):
    if os.path.exists(p):
        os.remove(p)
s = sqlite3.connect(src_db); d = sqlite3.connect(tmp_db)
s.backup(d)
d.execute("PRAGMA journal_mode=DELETE")   # 백업을 파일 하나로 (-wal·-shm 파일 없이)
d.close(); s.close()

cc = sqlite3.connect(tmp_db)
check = cc.execute("PRAGMA integrity_check").fetchone()[0]
cc.close()
if check != "ok":
    os.remove(tmp_db)
    print("백업 검사 실패, 기존 백업은 그대로 둡니다:", check)
    sys.exit(1)
os.replace(tmp_db, os.path.join(dst_root, "learnbox.db"))

# 3) 설정·모델·원본 파일·학습 데이터(datasets): 바뀐 것만 복사
def sync_file(src, dst):
    if not os.path.exists(src):
        return
    if (not os.path.exists(dst)) or os.path.getsize(src) != os.path.getsize(dst) \
            or os.path.getmtime(src) > os.path.getmtime(dst):
        shutil.copy2(src, dst)

sync_file(os.path.join(data, "config.json"), os.path.join(dst_root, "config.json"))
for sub in ("models", "files", "results"):
    src_dir = os.path.join(data, sub)
    if not os.path.isdir(src_dir):
        continue
    for root, _, files in os.walk(src_dir):
        rel = os.path.relpath(root, data)
        os.makedirs(os.path.join(dst_root, rel), exist_ok=True)
        for f in files:
            sync_file(os.path.join(root, f), os.path.join(dst_root, rel, f))
ds = os.path.join(data, "datasets")
if os.path.isdir(ds):
    os.makedirs(os.path.join(dst_root, "datasets"), exist_ok=True)
    for f in os.listdir(ds):
        if f.endswith(".jsonl"):
            sync_file(os.path.join(ds, f), os.path.join(dst_root, "datasets", f))

# 4) 체크포인트 위치 확인 (체크포인트는 백업하지 않음)
try:
    ck = json.load(open(os.path.join(data, "config.json"), encoding="utf-8")).get("training_checkpoint", {}).get("dir", "")
except Exception:
    ck = ""
if not os.path.abspath(ck or os.path.join(data, "checkpoints")).startswith("/content/drive/"):
    print("경고: 체크포인트가 드라이브가 아닌 곳(" + (ck or "/content/data/checkpoints") + ")에 저장됩니다.")
    print("      세션이 끝나면 사라지고 이 백업에도 들어가지 않습니다. 4-7 설정을 하세요.")

open(os.path.join(dst_root, "백업시각.txt"), "w", encoding="utf-8").write(now.strftime("%Y-%m-%d %H:%M") + f" (한국 시간, 문서 {new_n:,}개)")
print(f"드라이브 백업 갱신 완료 (문서 {new_n:,}개)")
```

### 10-2. 백업 실행

작업이 끝날 때, 런타임을 바꾸기 전, 자기 전에 **항상** 실행합니다.
```
!pkill cloudflared
!pkill -f "[l]earnbox --data"
!sleep 5 && ps aux | grep "[l]earnbox" | head -3
```
아무 줄도 나오지 않으면(프로세스가 모두 꺼짐) 백업합니다:
```
!python /content/backup_drive.py
!cat "/content/drive/MyDrive/LearnBox/최신/백업시각.txt"
```
- `드라이브 백업 갱신 완료 (문서 N개)`가 나와야 합니다. `백업 검사 실패`가 나오면 DB가 이미 손상된 것이니 [12장](#12-문제-해결)을 보세요.
- `중단: …learnbox.db가 없거나 읽을 수 없습니다`: 새 세션에서 복원(5장)을 안 하고 백업한 경우입니다. 복원부터 하세요.
- `중단: 문서 수가 … 절반 넘게 줄었습니다`: 복원을 빠뜨렸거나 자료가 지워진 경우입니다. LearnBox를 **일부러 초기화했거나 문서를 지운 것이 맞을 때만** `!python /content/backup_drive.py --force`로 백업합니다.
- 백업에 들어가는 것: `learnbox.db`(자료·작업 기록·의미 검색 색인), `config.json`(설정과 PIN 해시), `models/`(학습한 모델), `files/`(가져온 원본 파일), `datasets/`(Q&A·대화 학습 데이터 `qa.jsonl`, `chat.jsonl`), `results/`(자율 학습을 끝냈을 때 만든 결과 파일, 9-11).
- 체크포인트는 백업에 들어가지 않습니다. 4-7 설정으로 드라이브(`LearnBox/ckpt`)에 바로 저장되게 해 두세요. 설정이 안 되어 있으면 백업 때 `경고:`가 나옵니다.
- 학습이나 색인이 **끝난 뒤** 백업해야 결과가 모두 들어갑니다.
- 드라이브 공간이 DB·모델·결과 파일 크기만큼 남아 있어야 합니다(`results/`는 자율 학습을 쓰면 커질 수 있습니다).
- 날짜별 이전 세트(`이전_2026-11-30` 등)는 모델까지 복사하므로 드라이브 공간을 그만큼 더 씁니다. 공간이 부족하면 스크립트의 `KEEP_PREV`를 1로 줄이거나 0으로 끕니다. 날짜는 한국 시간 기준이고 그날 처음 백업할 때만 만들어지므로, 같은 날 잘못된 상태로 두 번 백업하면 그날 첫 백업 전 상태(`이전_오늘날짜`)로만 돌아갈 수 있습니다.

### 10-3. 복원

[5장](#5-다음날-이어서-시작하기)의 "백업에서 복원"을 따릅니다. 복원 전에 백업 DB를 검사합니다.

### 10-4. 외장하드에도 보관하기

외장하드는 PC에 연결되어 있고 코랩은 PC의 디스크에 쓸 수 없습니다. 그래서 2단계로 나눕니다.

1. **코랩 → 드라이브**: 위 10-2로 `LearnBox/최신`을 갱신합니다.
2. **드라이브 → 외장하드(PC에서)**:
   - **Google Drive 데스크톱 앱**을 쓰면 `LearnBox\최신`이 PC에 동기화됩니다(앱 설정에서 이 폴더를 **내 컴퓨터에 파일 저장(미러링)**으로). 동기화가 **끝난 뒤** 아래 한 줄로 외장하드에 복사합니다. 코드는 [14-3](#14-3-백업복원-코드-드라이브외장하드)에 있습니다.
   - 앱이 없으면 드라이브 웹에서 `최신` 폴더를 내려받아 외장하드에 덮어씁니다.
   - 한 줄 복사 스크립트(`colab/pc_backup_hdd.py`)는 DB를 검사해 깨졌으면 멈추고, 갱신 전 상태를 `이전_날짜`로 남기고(최근 3개), 바뀐 파일만 복사하고, 복사한 DB를 다시 검사합니다.

**PC에서 LearnBox를 직접 쓰는 경우**
외장하드(예: `E:`)로 바로 갱신 백업할 수 있습니다. LearnBox 폴더에 `backup.py`를 만들고 아래를 넣습니다(서버를 끈 뒤 실행).
```python
import sqlite3, shutil, os, sys, datetime
base = r"E:\LearnBox_backup"                # 외장하드 경로(드라이브 문자에 맞게 수정)
dst_root = os.path.join(base, "최신")
KEEP_PREV = 3                                # 날짜별 이전 세트 개수 (0이면 만들지 않음)
FORCE = "--force" in sys.argv                # 문서 수가 크게 줄어도 백업 (일부러 지웠을 때만)
src_db = os.path.join("data", "learnbox.db")
def doc_count(path):
    if not os.path.exists(path):
        return None
    try:
        c = sqlite3.connect(path); n = c.execute("SELECT COUNT(*) FROM documents").fetchone()[0]; c.close()
        return n
    except sqlite3.Error:
        return None
new_n = doc_count(src_db)
if new_n is None:
    print("중단: data\\learnbox.db가 없거나 읽을 수 없습니다. LearnBox 폴더에서 실행했는지 확인하세요."); sys.exit(1)
old_n = doc_count(os.path.join(dst_root, "learnbox.db"))
if old_n and new_n < old_n / 2 and not FORCE:
    print(f"중단: 문서 수가 {old_n:,} → {new_n:,}로 절반 넘게 줄었습니다. 일부러 지웠다면 backup.py --force"); sys.exit(1)
os.makedirs(base, exist_ok=True)
prev = os.path.join(base, "이전_" + datetime.date.today().isoformat())
if KEEP_PREV > 0 and os.path.isdir(dst_root) and not os.path.exists(prev):
    shutil.copytree(dst_root, prev, ignore=shutil.ignore_patterns("*.tmp"))
olds = sorted(d for d in os.listdir(base) if d.startswith("이전_"))
for d in olds[:max(0, len(olds) - KEEP_PREV)]:
    shutil.rmtree(os.path.join(base, d))
os.makedirs(dst_root, exist_ok=True)
tmp_db = os.path.join(dst_root, "learnbox.db.tmp")
for p in (tmp_db, tmp_db + "-wal", tmp_db + "-shm", tmp_db + "-journal"):
    if os.path.exists(p):
        os.remove(p)
s = sqlite3.connect(src_db); d = sqlite3.connect(tmp_db)
s.backup(d); d.execute("PRAGMA journal_mode=DELETE"); d.close(); s.close()   # 백업을 파일 하나로
cc = sqlite3.connect(tmp_db); check = cc.execute("PRAGMA integrity_check").fetchone()[0]; cc.close()
if check != "ok":
    os.remove(tmp_db); print("백업 검사 실패, 기존 백업은 그대로 둡니다"); sys.exit(1)
os.replace(tmp_db, os.path.join(dst_root, "learnbox.db"))
def sync_file(src, dst):
    if os.path.exists(src) and ((not os.path.exists(dst)) or os.path.getsize(src) != os.path.getsize(dst)
                                or os.path.getmtime(src) > os.path.getmtime(dst)):
        shutil.copy2(src, dst)
sync_file(os.path.join("data", "config.json"), os.path.join(dst_root, "config.json"))
for sub in ("models", "files", "results"):
    sd = os.path.join("data", sub)
    if os.path.isdir(sd):
        for root, _, files in os.walk(sd):
            rel = os.path.relpath(root, "data")
            os.makedirs(os.path.join(dst_root, rel), exist_ok=True)
            for f in files:
                sync_file(os.path.join(root, f), os.path.join(dst_root, rel, f))
ds = os.path.join("data", "datasets")
if os.path.isdir(ds):
    os.makedirs(os.path.join(dst_root, "datasets"), exist_ok=True)
    for f in os.listdir(ds):
        if f.endswith(".jsonl"):
            sync_file(os.path.join(ds, f), os.path.join(dst_root, "datasets", f))
open(os.path.join(dst_root, "백업시각.txt"), "w", encoding="utf-8").write(datetime.datetime.now().strftime("%Y-%m-%d %H:%M"))
print(f"백업 갱신 완료 (문서 {new_n:,}개)")
```
```
.venv\Scripts\python backup.py
```
- 코랩 스크립트와 같이 `datasets/`를 넣고, 하루 한 번 `이전_날짜` 세트를 남기며, DB가 없거나 문서 수가 절반 넘게 줄면 멈춥니다. 체크포인트(`data\checkpoints`)는 넣지 않습니다(학습이 끝나면 필요 없음).

---

## 11. 종료와 요금 절약

### 11-1. 끄는 순서 (셀을 각각 따로 실행)

세션을 끝내기 전에 **먼저 [10장](#10-백업)의 백업**(서버 끄기 → 백업 스크립트)을 합니다. 백업 없이 세션을 종료하면 `/content`의 자료와 모델이 사라집니다.


```
!pkill cloudflared
```
```
!pkill -f "[l]earnbox --data"
```
그다음 **런타임 → 세션 관리 → 종료**.

> `pkill -f "learnbox --data"`처럼 대괄호 없이 쓰면 **셀 자신까지 꺼져서** `^C`만 나옵니다. 반드시 `[l]earnbox`로 쓰세요.

### 11-2. 요금 줄이기

- 학습이 끝나면 바로 **CPU로 바꾸거나 세션을 종료**합니다(바꾸기 전 백업).
- 서버·검색·수집은 CPU로 충분합니다. TPU도 학습에만 쓰이므로 학습이 없을 때는 CPU 런타임을 씁니다.
- 큰 모델은 자료가 충분할 때만 돌립니다.
- 자리를 오래 비우면 연결이 끊깁니다. 끊김을 억지로 막는 자동 클릭 스크립트는 이용 약관 위반이 될 수 있어 권하지 않습니다. 대신 중간 저장(8장)을 믿고 이어서 하세요.

---

## 12. 문제 해결

먼저 로그를 한 번에 봅니다:
```
!echo "--- 프로세스 ---"; ps aux | grep -E "[l]earnbox|[c]loudflared" | head -5
!echo "--- 서버 로그 ---"; tail -n 20 /content/server.log
!echo "--- 터널 로그 ---"; tail -n 5 /content/tunnel.log
```

로그 파일이 너무 커졌을 때(세션을 오래 켜 두면 커짐, 50MB가 넘는 로그를 마지막 2,000줄만 남기고 줄임). **서버·학습·터널을 끈 뒤** 실행합니다:
```
!for LOGF in /content/*.log; do [ -f "$LOGF" ] && [ $(stat -c%s "$LOGF") -gt 52428800 ] && tail -n 2000 "$LOGF" > "$LOGF.tmp" && mv "$LOGF.tmp" "$LOGF"; done; ls -lh /content/*.log
```
- 켜 둔 채로 줄이면 프로그램이 지워진 옛 파일에 계속 써서, 그 뒤 로그가 `tail`에 보이지 않습니다.
- 로그는 서버·학습을 다시 켤 때 `>`로 새로 쓰므로 보통은 필요 없습니다.

| 증상 | 원인 | 해결 |
|---|---|---|
| `No such file or directory: /content/claud` | 프로그램을 안 받음 (새 세션) | 4-3 실행 |
| `No such file or directory: /content/data` | 데이터를 안 풂 | 4-5 또는 5장 복원 |
| `No module named learnbox` | `cd /content/claud` 없이 실행 / 설치 안 됨 | 명령 앞에 `cd /content/claud &&` 붙이기, 4-4 설치 |
| `fatal: destination path ... already exists` | 이미 받아 둠 | 무시하고 진행 |
| 서버 응답 `000` | 서버가 꺼져 있음 | `!tail -n 30 /content/server.log`로 원인 확인 후 4-8 다시 |
| 로그에 `종료합니다.` | 셀이 끝나며 서버가 같이 꺼짐 | `setsid … < /dev/null`을 붙인 4-8 명령 사용 |
| 로그에 `먼저 PIN을 설정하세요` | 빈 데이터 폴더 | 4-6 PIN 설정 또는 데이터 복원 |
| `Address already in use` | 서버가 이미 떠 있음 | 그대로 쓰거나 `!pkill -f "[l]earnbox --data"` 후 4-8 |
| `^C`만 나오고 다음 출력 없음 | 이전 셀이 아직 돌고 있음 / `pkill`이 자기 자신을 끔 | **런타임 → 실행 중단**(Ctrl+M, I) 후 그 셀만 다시. `pkill`은 `[l]earnbox`로 |
| 주소는 나오는데 `502` | 터널이 서버에 못 붙음 | 4-9가 200인지 확인 → 20~30초 뒤 새로고침 |
| 주소가 안 나옴 | 터널이 아직 준비 중 / 설치 실패 | `!tail -n 10 /content/tunnel.log`, `!which cloudflared` 확인 |
| `replace /content/config.json? [y]es, [n]o…` | zip을 `/content`에 바로 풂 | `N` 입력 → 4-5처럼 `-d /content/data`, `-o` 사용 |
| 압축을 풀었는데 `/content/data`에 `data` 폴더만 있음 | `data` 폴더 자체를 압축함 | 4-5 셀을 다시 실행(자동으로 바로잡음), 다음부터 2-1처럼 폴더 안의 내용을 압축 |
| 백업 때 `중단: …없거나 읽을 수 없습니다` / `중단: 문서 수가 … 줄었습니다` | 복원 전에 백업함 / 자료가 지워짐 | 10-2의 설명 참고. 일부러 초기화했을 때만 `--force` |
| `cp: … backup/: Not a directory` | `backup`이 파일로 생김 | `!mv …/LearnBox/backup …/LearnBox/backup_old.db` 후 `mkdir -p …/backup` |
| `find`에 `data.zip`이 두 개 | 다른 폴더에도 올림 | `LearnBox/data.zip` 쪽을 사용 |
| 모델 목록이 비어 있음 | 모델 복원 누락 | 5장 복원의 models 복사 → 서버 재시작 |
| 학습 중인데 GPU 메모리 0, RAM도 안 씀 | 학습이 실제로 안 돎 / CPU 런타임 | `!ps aux \| grep "[t]rain"`, 로그 확인, 런타임이 T4/TPU인지 확인 (TPU는 `nvidia-smi` 대신 [작업] 탭이나 `!tpu-info`) |
| 학습 패키지가 없다는 메시지 | `requirements-train.txt` 미설치 | 4-4 설치 |
| `TPU 패키지(torch_tpu 또는 torch_xla)가 없어 CPU로 학습했습니다` | TPU 런타임인데 TPU 패키지가 없음 | `!cd /content/claud && python -m learnbox.setup_accel` 실행 → 서버 끄고(`!pkill -f "[l]earnbox --data"`) 4-8로 다시 켜기 |
| TPU 학습이 첫 단계에서 몇 분째 그대로 | 처음 한 번 컴파일 중 (`TPU 컴파일 중(처음 한 번, 몇 분 걸릴 수 있음)`) | 기다리기. 그 뒤로는 빠름 |
| `다른 프로세스가 TPU를 쓰고 있습니다` | 노트북 셀이나 다른 학습 명령이 TPU를 먼저 잡음 (TPU는 한 프로세스만 씀) | 셀 명령 학습 끄기(`!ps aux \| grep "[t]rain"`로 확인), 노트북에서 `import torch`를 했다면 **런타임 → 세션 다시 시작**(파일은 남음). 그다음 서버를 다시 켜고(4-8) 웹 화면에서 학습 |
| `torch …와 torch_xla …의 버전이 맞지 않습니다` / `torch_tpu …는 torch 2.11 이상이 필요한데…` | torch를 따로 다시 설치했거나 `torch_xla`를 직접 설치해 짝이 깨짐 | torch·torch_xla를 따로 설치하지 않기. 새 세션에서 4장 순서대로(코랩 기본 `torch_tpu` 사용), 필요하면 `setup_accel` |
| `fp16 학습에서 손실이 20단계 연속 nan/inf입니다` | T4의 fp16(정밀도 `auto`가 고른 값)에서 수치가 넘침 | 서버를 `LEARNBOX_AMP=off`로 다시 켜고(4-8) [작업] 탭에서 **이어서 재개**, 또는 학습률 낮추기. 셀 명령이면 `resume-job 작업번호 --amp off`(웹 폼에서 정밀도를 fp16으로 직접 골랐던 작업은 이 방법만 됨) |
| `ONNX 결과가 PyTorch와 다릅니다 (최대 오차 1.39e-03)` | 큰 모델의 계산 오차가 검사 기준(0.001)을 조금 넘음 | 모델은 정상, 그대로 사용 가능 (온보드 결과가 PC와 약간 다를 수 있음) |
| 생성 문장이 뒤섞이고 엉뚱함 | 평가 손실이 높음 / 자료에 영어·표·수식 섞임 | 자료 정리, 주제 집중, 미니·스몰부터 |
| 평가 손실이 7 근처에서 안 내려감 | 학습률이 높거나 자료 부족 | `--lr 0.0005`, 크기 낮추기 |
| 다음날 [작업] 탭에 이어서 재개가 없음 | `learnbox.db` 백업·복원 안 함 / 체크포인트가 `/content`에 있었음 | 10장 백업과 4-7 설정을 다음부터 지키기 |
| 연결이 자주 끊김 | 자리 비움, 무료 시간 제한 | 중간 저장을 믿고 8-2로 이어서 재개 |
| 자체 언어 모델 학습 첫 단계가 1~2분 멈춘 듯함 (T4) | torch.compile이 처음 한 번 컴파일 중 | 기다리기. 그 뒤로 빨라짐. 싫으면 `--no-compile` 또는 [관리]에서 torch.compile 끔 |
| 메모에 `torch.compile 실행 실패로 일반 실행으로 바꿨습니다` | 런타임의 컴파일러가 맞지 않음 | 그대로 사용 가능 (속도만 일반 실행). 계속 나오면 torch.compile 끔 |
| 메모에 `메모리가 부족해 …단계에서 배치를 …로 줄였습니다` | VRAM 부족을 자동으로 처리함 | 정상. 학습은 같은 토큰 수로 계속됨 |
| 메모에 `VRAM에 맞춰 배치를 …로 바꿨습니다` | 배치 자동 설정이 켜짐 | 정상 (단계당 토큰 수는 그대로) |
| `학습할 자료가 너무 적습니다 (정제 후 문서 3개 이상 필요)` | 자료가 없거나 저품질·유사 문서 제거로 거의 다 빠짐 | 자료를 더 가져오기. 모델 카드·작업 결과의 **자료 정리**에서 지운 수 확인, 너무 많이 지워지면 `--no-quality-filter` |
| `대화 학습 데이터가 너무 적습니다` | 대화 데이터가 없음 | [학습] 탭 **대화 학습 데이터 만들기** 또는 `sft.jsonl` 작성, 문서 합성 대화 켜기 |
| `보조 모델은 같은 토크나이저를 쓰는 자체 언어 모델이어야 합니다` | 보조 모델을 다른 데이터로 학습함 | 보조 모델을 `--data-dir`로 같은 데이터 폴더를 써서 다시 학습 |
| 보조 모델을 골랐는데 빠르지 않음 | 수락률이 낮음 (두 모델이 다르게 예측) | 보조 모델을 더 학습하거나 보조 모델 끄기 |
| 자체 언어 모델 답이 엉뚱함 | 학습 부족 / 대화 학습 안 함 / Temperature 높음 | 대화 학습(SFT), 프리셋 **사실 위주**, 추론 강도 **Auto**·**Medium**, [모델] → 평가하기로 확인 |
| `모델 파일이 손상되었습니다 (SHA-256 불일치)` / 체크포인트 손상 | 복사 중 끊김 등 | 백업에서 다시 복원. 체크포인트는 자동으로 이전 저장에서 이어서 함 |
| `database disk image is malformed` | DB 파일 손상 (쓰는 중에 서버가 꺼졌거나, 쓰는 중인 DB를 복사한 백업) | 서버·작업을 모두 끄고 `!python -c "import sqlite3; print(sqlite3.connect('/content/data/learnbox.db').execute('PRAGMA integrity_check').fetchone()[0])"`로 검사. `ok`가 아니면 `최신` 백업도 같은 방법으로 검사해 `ok`인 것을 복원(5장). 둘 다 깨졌으면 새 데이터 폴더(`init`)를 만들고 원본 자료를 다시 가져옴(9-3). 손상된 파일은 지우지 말고 이름을 바꿔 보관 |
| `database is locked` | 다른 프로세스(서버, 중단된 명령)가 DB를 쓰는 중 | `!pkill -f "[l]earnbox"`, `!pkill cloudflared`, `!sleep 5` 후 다시. 그래도 같으면 **런타임 → 세션 다시 시작**(파일은 남음) |
| `unable to open database file` | `/content/data/learnbox.db`가 없음 (런타임이 바뀌어 `/content`가 지워짐) | `!ls /content/data` 확인 → 5장으로 백업 복원 |
| 웹 업로드에서 `올리지 못했습니다 (연결이 끊겼습니다)` | 파일이 한도(50MB)를 넘거나 큰 파일이 터널에서 끊김 | 10MB 안팎 조각으로 나눠 올리거나, 드라이브에 올린 뒤 경로로 가져오기(9-3) |
| `실패: HTTP 524` | 요청 처리가 100초를 넘어 터널(cloudflared)이 끊음. 큰 파일 가져오기·긴 작업에서 남 | 서버에서는 계속 처리 중일 수 있으니 1~2분 뒤 [자료]·[작업] 탭을 새로고침해 결과부터 확인. 업로드는 더 작은 조각(10MB 안팎)으로, 큰 파일은 경로로 가져오기(9-3) |
| PIN이 맞는데 `로그인 실패가 많습니다` | 외부 주소로 들어오면 모든 접속이 같은 주소(127.0.0.1)로 보여서, 누구든 5분 안에 8번 틀리면 **모두** 잠김. 그 실패들 중 첫 실패로부터 5분이 지나면 풀림(최대 5분) | 최대 5분 기다린 뒤 다시. 주소가 남에게 알려졌다면 `!pkill cloudflared` 후 4-11로 새 주소 만들기(13장) |
| `이미 가져온 파일입니다`인데 자료가 없음 | 문서를 지워도 파일 기록이 남음 | 9-3 마지막의 `fix_files.py` |
| 의미 검색 색인 중 GPU를 안 씀 (`nvidia-smi` 메모리 0) | 색인 장치 설정이 기본 `cpu` | 9-4의 `set_emb.py`로 `device: auto` |
| `Found an incompatible version of torchao` | 코랩에 미리 깔린 `torchao` 충돌 | 4-4의 `torchao` 해결 |
| 노트북 `저장하지 못함 (Google Drive에 파일이 없어…)` | 노트북 파일이 삭제되었거나 읽기 전용 | **파일 → 사본 저장**으로 새 노트를 만들어 사용 (LearnBox 데이터와 무관) |
| `unrecognized arguments: …` (명령에 한글·공백 경로) | 경로를 따옴표로 감싸지 않음 / 실제 파일 이름과 다름 | 경로를 큰따옴표로 감싸고 `!ls`로 이름 확인 |

---

## 13. 보안과 주의 사항

- **외부 주소는 누구나 열 수 있습니다.** 주소를 공유하지 말고, 관리자 PIN은 길고 복잡하게 정하세요. 다 쓰면 `!pkill cloudflared`.
- **외부 주소(터널)로 들어오는 접속은 서버에 모두 `127.0.0.1`로 보입니다.** 그래서 로그인 잠금(최근 5분 안에 8번 틀리면 잠기고, 첫 실패로부터 5분이 지나면 풀림)이 사람별이 아니라 **전체**에 걸립니다. 누군가 PIN을 계속 틀리면 나도 최대 5분간 못 들어가고, 작업 기록의 접속 주소도 모두 `127.0.0.1`로 남습니다.
- 외부 주소를 쓰는 동안에는 **사용자 PIN도 6자 이상**으로 정하세요(최소 4자이지만 짧으면 맞히기 쉬움). 바꾸려면 서버를 끄고 `!cd /content/claud && python -m learnbox --data /content/data init --user-pin 새사용자PIN --admin-pin 새관리자PIN`.
- **온라인 모델**을 쓰면 질문과 검색된 자료 일부가 외부(Anthropic)로 전송됩니다.
- **수집**은 robots.txt와 수집 허용 시간대를 지킵니다. 사이트 약관과 저작권(위키백과 CC BY-SA, 나무위키 CC BY-NC-SA 등)을 확인하세요.
- **드라이브에 올린 자료는 구글 계정에 저장됩니다.** 민감한 자료는 올리지 마세요.
- 코랩에서 코드를 직접 고치면 세션이 끝날 때 사라집니다. 수정은 PC에서 하고 저장소에 반영하세요.

---

## 14. 자주 쓰는 셀 모음

**초기 세팅(2~4장)을 이미 끝낸 사람이 매일 쓰는 셀**만 모았습니다. 드라이브에 `LearnBox/최신` 백업이 있다는 전제입니다.
설명 없이 위에서부터 복사해 붙여 넣으세요. 셀 안의 `#` 줄은 주석입니다. 처음이라면 [4-0](#4-0-가장-쉬운-방법-셀-하나로-처음-시작)부터 하세요.

**하루 순서:** ① 14-1 시작 → ② 웹에서 작업(14-4 자료, 14-5 학습) → ③ 14-1 끝내기(백업). 외장하드 보관은 14-3(PC에서).


### 14-1. 한 셀로 시작 · 끝내기 (권장)

시작 (새 세션):
```
from google.colab import drive
drive.mount('/content/drive')
BRANCH = "claude/vibe-scraping-ai-engine-din8fn"
!git clone -q -b {BRANCH} https://github.com/gangdohyeon322-stack/claud.git /content/claud 2>/dev/null || git -C /content/claud pull -q
!bash /content/claud/colab/start.sh
```

끝내기 (서버·터널 끄고 백업):
```
# 학습·색인·가져오기가 모두 끝난 뒤에만
!bash /content/claud/colab/stop.sh
```

끝내기, 일부러 초기화했을 때:
```
!bash /content/claud/colab/stop.sh --force
```

### 14-2. 서버·터널

다시 켜기:
```
!bash /content/claud/colab/start.sh
```

서버만 끄기:
```
!pkill cloudflared
!pkill -f "[l]earnbox --data"
!sleep 5 && ps aux | grep "[l]earnbox" | head -3
```

상태·로그:
```
!cd /content/claud && python -m learnbox --data /content/data status
!tail -n 20 /content/server.log
```

### 14-3. 백업·복원 코드 (드라이브·외장하드)

코랩 → 드라이브:
```
!bash /content/claud/colab/stop.sh
```

드라이브 백업 확인:
```
%%writefile /content/check_backup.py
import sqlite3, os
d = "/content/drive/MyDrive/LearnBox"
for name in sorted(x for x in os.listdir(d) if x == "최신" or x.startswith("이전_")):
    p = os.path.join(d, name, "learnbox.db")
    if not os.path.exists(p):
        print(name, "-> learnbox.db 없음"); continue
    try:
        c = sqlite3.connect(p)
        r = c.execute("PRAGMA integrity_check").fetchone()[0]
        n = c.execute("SELECT COUNT(*) FROM documents").fetchone()[0] if r == "ok" else "-"
        stamp = os.path.join(d, name, "백업시각.txt")
        t = open(stamp, encoding="utf-8").read().strip() if os.path.exists(stamp) else "-"
        print(name, "->", r[:40], "| 문서", n, "|", t)
    except sqlite3.Error as e:
        print(name, "-> 오류:", e)
```
```
!python /content/check_backup.py
```

드라이브 → 외장하드 (PC 명령 프롬프트, Drive 앱 동기화가 끝난 뒤, 드라이브 문자는 PC에 맞게):
```
python colab\pc_backup_hdd.py "G:\내 드라이브\LearnBox\최신" "E:\LearnBox_backup"
```

체크포인트까지 외장하드로 (PC):
```
python colab\pc_backup_hdd.py "G:\내 드라이브\LearnBox\최신" "E:\LearnBox_backup" --ckpt "G:\내 드라이브\LearnBox\ckpt"
```
드라이브 공간 비우기 — 외장하드 복사·검사가 모두 통과한 뒤에만 드라이브의 `이전_날짜` 폴더를 지웁니다 (PC). 먼저 미리보기:
```
python colab\pc_backup_hdd.py "G:\내 드라이브\LearnBox\최신" "E:\LearnBox_backup" --clean-drive --dry-run
```
미리보기가 맞으면 `--dry-run`을 빼고 실제로:
```
python colab\pc_backup_hdd.py "G:\내 드라이브\LearnBox\최신" "E:\LearnBox_backup" --clean-drive
```
- 드라이브의 `최신`(다음 코랩 세션이 복원에 씀)과 `ckpt`는 지우지 않습니다. 폴더 이름이 `최신`이 아니면 아무것도 지우지 않습니다.
- Drive 앱이 미러링 모드라면 드라이브에서 지운 것이 PC 쪽 드라이브 폴더에서도 사라집니다(외장하드 복사본은 그대로).
- 용량에 반영되려면 구글 드라이브 웹에서 휴지통을 비워야 할 수 있습니다.


외장하드 백업 확인 (PC):
```
python -c "import sqlite3; c=sqlite3.connect(r'E:\LearnBox_backup\최신\learnbox.db'); print(c.execute('PRAGMA integrity_check').fetchone()[0], c.execute('SELECT COUNT(*) FROM documents').fetchone()[0])"
```

외장하드에서 되살리기: 외장하드의 `최신` 폴더를 드라이브 `LearnBox/`에 올린 뒤 14-1의 시작 셀 실행.

### 14-4. 자료 가져오기

드라이브 `LearnBox/새자료`에 올린 파일 가져오기 (서버를 끈 상태):
```
!pkill -f "[l]earnbox --data"
!sleep 5
!mkdir -p /content/input && cp /content/drive/MyDrive/LearnBox/새자료/*.json* /content/input/
!ls -lh /content/input
!ls /content/input/*.json* | xargs -n 1 python -m learnbox --data /content/data ingest
```

파일이 크거나 문서가 5,000개를 넘을 때 한도 올리기:
```
%%writefile /content/set_ingest.py
from learnbox.config import Config
c = Config('/content/data')
c.update({'ingest': {'max_file_mb': 2048, 'max_docs_per_file': 2000000}})
print(c['ingest'])
```
```
!cd /content/claud && PYTHONPATH=/content/claud python /content/set_ingest.py
```

가져온 문서 수 확인:
```
!cd /content/claud && python -m learnbox --data /content/data status
```

의미 검색 색인:
```
!cd /content/claud && python -m learnbox --data /content/data index-embeddings
```

### 14-5. 학습

서버를 끈 뒤 실행합니다.
```
!pkill -f "[l]earnbox --data"
!sleep 5
```

소형 AI (베이스):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-tiny --preset base --steps 1000 --batch-size 16 --lr 0.0005 --checkpoint-minutes 5 > /content/train.log 2>&1 < /dev/null &
```

자체 언어 모델 (시험 학습, slm-5m · 1 Epoch):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-slm --preset slm-5m --epochs 1 --checkpoint-minutes 5 > /content/slm.log 2>&1 < /dev/null &
```

자체 언어 모델 (slm-10m · 2 Epoch, 앞에서 만든 데이터 다시 쓰기):
```
!ls -d /content/data/datasets/slm-data-* | tail -1
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-slm --preset slm-10m --epochs 2 --data-dir "$(ls -d /content/data/datasets/slm-data-* | tail -1)" --checkpoint-minutes 5 > /content/slm.log 2>&1 < /dev/null &
```

자체 언어 모델 끊긴 학습 이어서:
```
!ls -d /content/drive/MyDrive/LearnBox/ckpt/slm-job-*
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-slm --resume-checkpoint "$(ls -d /content/drive/MyDrive/LearnBox/ckpt/slm-job-* | tail -1)" > /content/slm.log 2>&1 < /dev/null &
```

자체 언어 모델 대화 학습 (가장 최근 SLM에서, 3 Epoch):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-slm-sft --epochs 3 > /content/sft.log 2>&1 < /dev/null &
```

자체 언어 모델 대화 학습 진행 확인:
```
!tail -n 5 /content/sft.log
```

자체 언어 모델 목표 크기 자동 설정 (약 800만, Early Stopping 3):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-slm --target-params 8000000 --epochs 2 --early-stop 3 --checkpoint-minutes 5 > /content/slm.log 2>&1 < /dev/null &
```

자체 언어 모델 평가 (가장 최근 SLM):
```
!cd /content/claud && python -m learnbox --data /content/data slm-eval
```

자체 언어 모델 평가 비교표:
```
!cd /content/claud && python -m learnbox --data /content/data slm-eval --compare
```

자체 언어 모델 RLVR (실험, 200단계):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-slm-rlvr --steps 200 > /content/rlvr.log 2>&1 < /dev/null &
```

자체 언어 모델 DPO (실험):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-slm-dpo --pairs 2000 > /content/dpo.log 2>&1 < /dev/null &
```

자체 언어 모델 내보내기 (ZIP을 드라이브로 복사):
```
!cd /content/claud && python -m learnbox --data /content/data slm-export
!cp /content/data/models/slm-*/export.zip /content/drive/MyDrive/LearnBox/ 2>/dev/null; ls -la /content/drive/MyDrive/LearnBox/*.zip
```

자체 언어 모델 학습 (학습률 자동 탐색 포함, 최적화 전부 켬):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-slm --preset slm-10m --epochs 2 --lr-search --early-stop 3 --checkpoint-minutes 5 > /content/slm.log 2>&1 < /dev/null &
```

보조 모델 (Speculative Decoding용 작은 모델, 같은 데이터 다시 쓰기):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-slm --target-params 1000000 --epochs 2 --data-dir "$(ls -d /content/data/datasets/slm-data-* | tail -1)" > /content/draft.log 2>&1 < /dev/null &
```

자체 언어 모델 진행 확인:
```
!tail -n 5 /content/slm.log
```

LoRA, TPU (v5e-1, 1.5B 권장. 메모리 부족이면 웹 화면에서 배치 1·문맥 384로):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-lora --base-model Qwen/Qwen2.5-1.5B-Instruct --max-steps 300 --device tpu --checkpoint-minutes 5 > /content/lora.log 2>&1 < /dev/null &
```

LoRA (T4는 1.5B 권장):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-lora --base-model Qwen/Qwen2.5-1.5B-Instruct --max-steps 300 --checkpoint-minutes 5 > /content/lora.log 2>&1 < /dev/null &
```

모델 번호와 작업 번호 확인:
```
!cd /content/claud && python -m learnbox --data /content/data models
!cd /content/claud && python -m learnbox --data /content/data jobs --limit 5
```

끝난 모델에 이어서 학습 (소형 AI):
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data train-tiny --resume 모델번호 --steps 1000 --checkpoint-minutes 5 > /content/train.log 2>&1 < /dev/null &
```

끊긴 학습 이어서 재개:
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data resume-job 작업번호 > /content/resume.log 2>&1 < /dev/null &
```

진행 확인:
```
!tail -n 5 /content/train.log
!nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv
```

### 14-6. 셀을 하나씩 실행하기 (14-1이 안 될 때)

```
from google.colab import drive
drive.mount('/content/drive')
```
```
BRANCH = "claude/vibe-scraping-ai-engine-din8fn"
!git clone -b {BRANCH} https://github.com/gangdohyeon322-stack/claud.git /content/claud
!pip install -q -r /content/claud/requirements.txt -r /content/claud/requirements-train.txt
!cd /content/claud && python -m learnbox.setup_accel
```
```
!python -c "import sqlite3; c=sqlite3.connect('/content/drive/MyDrive/LearnBox/최신/learnbox.db'); print(c.execute('PRAGMA integrity_check').fetchone()[0]); print('문서', c.execute('SELECT COUNT(*) FROM documents').fetchone()[0])"
```
```
# 위 결과가 ok일 때만
!mkdir -p /content/data
!cp "/content/drive/MyDrive/LearnBox/최신/learnbox.db" "/content/drive/MyDrive/LearnBox/최신/config.json" /content/data/
!cp -r "/content/drive/MyDrive/LearnBox/최신/models" /content/data/ 2>/dev/null
!cp -r "/content/drive/MyDrive/LearnBox/최신/files" /content/data/ 2>/dev/null
!cp -r "/content/drive/MyDrive/LearnBox/최신/results" /content/data/ 2>/dev/null
!mkdir -p /content/data/datasets && cp "/content/drive/MyDrive/LearnBox/최신/datasets/"*.jsonl /content/data/datasets/ 2>/dev/null
!ls /content/data
```
```
!python -c "import sqlite3; print(sqlite3.connect('/content/data/learnbox.db').execute('PRAGMA integrity_check').fetchone()[0])"
!grep -A 4 '"training_checkpoint"' /content/data/config.json | grep '"dir"'
```
```
!cd /content/claud && setsid nohup python -m learnbox --data /content/data serve --port 8750 > /content/server.log 2>&1 < /dev/null &
```
```
!sleep 15 && timeout 10 curl -s -o /dev/null -w "서버 응답 코드: %{http_code}\n" http://127.0.0.1:8750/api/info
```
```
!wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb
!dpkg -i cloudflared-linux-amd64.deb > /dev/null
!setsid nohup cloudflared tunnel --url http://127.0.0.1:8750 > /content/tunnel.log 2>&1 < /dev/null &
```
```
!sleep 15 && grep -o "https://[a-z0-9.-]*trycloudflare.com" /content/tunnel.log | head -1
```
끝낼 때:
```
!pkill cloudflared
!pkill -f "[l]earnbox --data"
!sleep 5 && ps aux | grep "[l]earnbox" | head -3
```
```
!python /content/backup_drive.py
!cat "/content/drive/MyDrive/LearnBox/최신/백업시각.txt"
```
(`backup_drive.py`는 10-1의 셀로 먼저 만듭니다.)

