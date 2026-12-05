# LearnBox 코랩 백업: /content/data → 드라이브 LearnBox/최신 (매뉴얼 10장)
# 사용: python /content/claud/colab/backup_drive.py [--force]
import sqlite3, shutil, os, sys, json, datetime
data = os.environ.get("LB_DATA", "/content/data")
base = os.environ.get("LB_DRIVE", "/content/drive/MyDrive/LearnBox")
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
    print("      복원을 빠뜨린 것이 아닌지 확인하세요. 일부러 지웠거나 새로 시작했다면: !bash /content/claud/colab/stop.sh --force")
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
