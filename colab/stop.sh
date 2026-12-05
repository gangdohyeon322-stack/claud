#!/usr/bin/env bash
# LearnBox 코랩 하루 끝 (매뉴얼 14장 "한 셀로 끝내기"): 터널·서버 끄기 → 꺼진 것 확인 → 드라이브 백업
# 사용: !bash /content/claud/colab/stop.sh          (일부러 초기화·삭제했을 때만 --force)
# 학습·색인·가져오기가 진행 중이면 같이 꺼집니다. [작업] 탭에서 끝났는지 먼저 확인하세요.
set -u
CODE="${LB_CODE:-/content/claud}"

pkill cloudflared 2>/dev/null
pkill -f "[l]earnbox --data" 2>/dev/null
for i in $(seq 1 30); do
  pgrep -f "[l]earnbox --data" >/dev/null || break
  sleep 1
done
if pgrep -f "[l]earnbox --data" >/dev/null; then
  ps aux | grep "[l]earnbox --data" | head -3
  echo "중단: LearnBox가 30초 안에 꺼지지 않아 백업하지 않았습니다(쓰는 중인 DB 복사 방지). 잠시 뒤 다시 실행하세요."
  exit 1
fi
echo "서버·터널 꺼짐. 백업합니다."
python "$CODE/colab/backup_drive.py" "$@"
