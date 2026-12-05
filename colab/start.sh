#!/usr/bin/env bash
# LearnBox 코랩 하루 시작 (매뉴얼 14장 "한 셀로 시작")
#   설치 → 백업 검사·복원 → 체크포인트 위치 → 서버 → 외부 주소
# 사용 (드라이브 연결 뒤): !bash /content/claud/colab/start.sh
# 서버와 터널은 백그라운드로 띄우므로 이 스크립트가 끝나도 계속 돌고, 다음 셀을 바로 실행할 수 있습니다.
set -u

CODE="${LB_CODE:-/content/claud}"
DATA="${LB_DATA:-/content/data}"
DRIVE="${LB_DRIVE:-/content/drive/MyDrive/LearnBox}"
LOGDIR="${LB_LOGDIR:-/content}"
PORT="${LB_PORT:-8750}"
BK="$DRIVE/최신"
CKPT="$DRIVE/ckpt"

say() { echo; echo "== $* =="; }
stop() { echo; echo "중단: $*"; exit 1; }

[ -d "$(dirname "$DRIVE")" ] || stop "드라이브가 연결되지 않았습니다. 같은 셀 맨 위의 drive.mount를 먼저 실행하세요."
cd "$CODE" || stop "$CODE 가 없습니다. 같은 셀의 git clone 줄을 확인하세요."

# 1) 패키지
if [ -z "${LB_SKIP_INSTALL:-}" ]; then
  say "1/6 패키지 설치 (몇 분 걸림)"
  pip install -q -r requirements.txt -r requirements-train.txt || stop "패키지 설치 실패. 위 오류를 확인하세요."
  if pip show -q torchao >/dev/null 2>&1; then
    # LearnBox는 torchao를 쓰지 않음. 코랩에 깔린 torchao가 transformers·peft와 충돌하는 일이 있어 지움.
    pip uninstall -y -q torchao && echo "torchao를 지웠습니다 (LearnBox는 쓰지 않음, 충돌 방지)"
  fi
  python -m learnbox.setup_accel
else
  say "1/6 패키지 설치 건너뜀 (LB_SKIP_INSTALL)"
fi

# 2) 복원 (이미 작업 DB가 있으면 덮어쓰지 않음)
say "2/6 백업 검사·복원"
dbcheck() {  # 파일이 있을 때만 연다 (없는 파일을 열면 빈 DB가 생김)
  python - "$1" <<'PY'
import sqlite3, sys
try:
    c = sqlite3.connect(sys.argv[1])
    r = c.execute("PRAGMA integrity_check").fetchone()[0]
    n = c.execute("SELECT COUNT(*) FROM documents").fetchone()[0] if r == "ok" else -1
    print(r, n)
except sqlite3.Error as e:
    print("오류(" + str(e).replace(" ", "_") + ")", -1)
PY
}
if [ -f "$DATA/learnbox.db" ]; then
  echo "이미 $DATA/learnbox.db 가 있어 복원하지 않습니다 (같은 세션에서 다시 실행한 경우)."
elif [ -f "$BK/learnbox.db" ]; then
  read -r R N <<<"$(dbcheck "$BK/learnbox.db")"
  [ "$R" = "ok" ] || stop "백업 DB 검사 실패($R). 매뉴얼 5장의 이전_날짜 백업이나 12장 'database disk image is malformed'를 보세요."
  echo "백업 검사 ok, 문서 $N개"
  mkdir -p "$DATA/datasets"
  cp "$BK/learnbox.db" "$DATA/" || stop "learnbox.db 복사 실패"
  [ -f "$BK/config.json" ] && cp "$BK/config.json" "$DATA/"
  [ -d "$BK/models" ] && cp -r "$BK/models" "$DATA/"
  [ -d "$BK/files" ] && cp -r "$BK/files" "$DATA/"
  [ -d "$BK/results" ] && cp -r "$BK/results" "$DATA/"
  cp "$BK/datasets/"*.jsonl "$DATA/datasets/" 2>/dev/null
  read -r R2 _ <<<"$(dbcheck "$DATA/learnbox.db")"
  [ "$R2" = "ok" ] || stop "복원한 DB 검사 실패($R2). 다시 실행해 보세요."
  echo "복원 완료: $(ls "$DATA" | tr '\n' ' ')"
elif [ -f "$DRIVE/data.zip" ]; then
  # 백업은 없고 PC에서 올린 data.zip이 있는 처음 시작 (매뉴얼 2장·4-5)
  echo "백업이 없어 $DRIVE/data.zip 을 풉니다."
  mkdir -p "$DATA"
  unzip -q -o "$DRIVE/data.zip" -d "$DATA" || stop "data.zip 풀기 실패. 파일이 다 올라갔는지 확인하세요."
  if [ ! -f "$DATA/config.json" ] && [ -f "$DATA/data/config.json" ]; then
    mv "$DATA"/data/* "$DATA"/ && rmdir "$DATA/data" && echo "한 겹 들어간 data 폴더를 바로잡았습니다"
  fi
  if [ -f "$DATA/learnbox.db" ]; then
    read -r R3 N3 <<<"$(dbcheck "$DATA/learnbox.db")"
    [ "$R3" = "ok" ] || stop "data.zip 안의 DB 검사 실패($R3). PC에서 서버를 끈 채 다시 압축해 올리세요."
    echo "data.zip 검사 ok, 문서 $N3개"
  fi
elif [ -n "${LB_USER_PIN:-}" ] && [ -n "${LB_ADMIN_PIN:-}" ]; then
  echo "백업도 data.zip도 없어 빈 상태로 새로 시작합니다."
  mkdir -p "$DATA/datasets"
  PYTHONPATH="$CODE" python -m learnbox --data "$DATA" init --user-pin "$LB_USER_PIN" --admin-pin "$LB_ADMIN_PIN" \
    || stop "PIN 설정 실패(사용자 4자 이상, 관리자 6자 이상, 서로 다르게)."
else
  stop "백업($BK/learnbox.db)도 $DRIVE/data.zip 도 없습니다. 빈 상태로 시작하려면 셀에서 LB_USER_PIN, LB_ADMIN_PIN을 정해 주세요(매뉴얼 14-1)."
fi
[ -f "$DATA/config.json" ] || stop "$DATA/config.json 이 없습니다(PIN 미설정). 매뉴얼 4-6을 보세요."

# 3) 체크포인트 위치 (드라이브가 아니면 드라이브로 맞춤. 서버가 켜져 있으면 바꾸지 않고 알림만)
say "3/6 체크포인트 위치"
code() { timeout 5 curl -s -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/api/info" 2>/dev/null; }
RUNNING=0; [ "$(code)" = "200" ] && RUNNING=1
PYTHONPATH="$CODE" python - "$DATA" "$CKPT" "$RUNNING" <<'PY'
import sys
from learnbox.config import Config
c = Config(sys.argv[1])
d = str((c["training_checkpoint"] or {}).get("dir") or "")
if d == sys.argv[2] or d.startswith("/content/drive/"):
    print("체크포인트 위치:", d)
elif sys.argv[3] == "1":
    print("경고: 체크포인트 위치가 드라이브가 아닙니다(" + (d or "비어 있음") + "). 서버가 켜져 있어 바꾸지 않았습니다.")
    print("      stop.sh로 끄고 백업한 뒤 start.sh를 다시 실행하면 드라이브로 맞춥니다.")
else:
    c.update({"training_checkpoint": {"dir": sys.argv[2]}})
    print("체크포인트 위치를 드라이브로 바꿨습니다:", sys.argv[2], "(예전 값:", d or "비어 있음", ")")
PY

# 4) 서버
say "4/6 서버 켜기"
if [ "$(code)" = "200" ]; then
  echo "서버가 이미 켜져 있습니다."
else
  setsid nohup python -m learnbox --data "$DATA" serve --port "$PORT" > "$LOGDIR/server.log" 2>&1 < /dev/null &
  for i in $(seq 1 45); do
    [ "$(code)" = "200" ] && break
    sleep 2
  done
  [ "$(code)" = "200" ] || { tail -n 20 "$LOGDIR/server.log"; stop "서버가 90초 안에 켜지지 않았습니다. 위 로그를 보세요."; }
  echo "서버 응답 200"
fi

# 5) 외부 주소 도구
if [ -n "${LB_SKIP_TUNNEL:-}" ]; then
  say "5/6, 6/6 외부 주소 건너뜀 (LB_SKIP_TUNNEL)"; echo; echo "준비 끝 (로컬: http://127.0.0.1:$PORT)"; exit 0
fi
say "5/6 외부 주소 도구(cloudflared)"
if ! command -v cloudflared >/dev/null 2>&1; then
  wget -q -O /tmp/cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb \
    && dpkg -i /tmp/cloudflared.deb >/dev/null || stop "cloudflared 설치 실패"
fi
echo "설치됨: $(command -v cloudflared)"

# 6) 외부 주소
say "6/6 외부 주소 만들기"
url() { grep -o "https://[a-z0-9.-]*trycloudflare\.com" "$LOGDIR/tunnel.log" 2>/dev/null | head -1; }
if ! pgrep -x cloudflared >/dev/null; then
  setsid nohup cloudflared tunnel --url "http://127.0.0.1:$PORT" > "$LOGDIR/tunnel.log" 2>&1 < /dev/null &
fi
for i in $(seq 1 30); do
  [ -n "$(url)" ] && break
  sleep 2
done
[ -n "$(url)" ] || { tail -n 10 "$LOGDIR/tunnel.log"; stop "주소가 60초 안에 나오지 않았습니다. 이 셀을 한 번 더 실행해 보세요."; }
echo
echo "준비 끝. 브라우저에서 여세요: $(url)"
