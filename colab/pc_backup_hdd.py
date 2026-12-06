#!/usr/bin/env python3
"""LearnBox 드라이브 백업(최신 폴더)을 PC의 외장하드로 복사한다 (매뉴얼 10-4, 14-3).

사용 (PC, LearnBox 폴더에서):
  python colab/pc_backup_hdd.py "G:\\내 드라이브\\LearnBox\\최신" "E:\\LearnBox_backup"
  python colab/pc_backup_hdd.py <드라이브 최신 폴더> <외장하드 폴더> [--force] [--ckpt <드라이브 ckpt 폴더>]
                                [--clean-drive] [--dry-run]

하는 일
  1. 드라이브 쪽 learnbox.db를 검사(무결성·문서 수). 깨졌거나 없으면 멈춤(외장하드 백업은 그대로).
  2. 외장하드 문서 수보다 절반 넘게 줄었으면 멈춤(--force로 강제).
  3. 하루 한 번 갱신 전 최신을 이전_날짜로 보관(최근 3개), 최신은 바뀐 파일만 복사.
  4. 복사한 learnbox.db를 다시 검사하고 백업시각을 남김.
5. --clean-drive: 위 검사가 모두 통과한 뒤에만, 드라이브의 "이전_날짜" 폴더들을 지워 드라이브 공간을 비움.
   드라이브의 "최신"(다음 코랩 세션이 복원에 쓰는 것)과 ckpt는 지우지 않음.
   --dry-run을 같이 주면 무엇을 지울지만 보여 주고 아무것도 지우지 않음.
Google Drive 앱의 동기화가 끝난 뒤, 코랩에서 서버를 끄고 백업한 뒤에 실행하세요.
"""
import datetime
import os
import shutil
import sqlite3
import sys

KEEP_PREV = 3


def doc_count(path):
    """(무결성 결과, 문서 수). 파일이 없거나 열 수 없으면 (None, None)."""
    if not os.path.isfile(path):
        return None, None
    try:
        c = sqlite3.connect(path)
        r = c.execute("PRAGMA integrity_check").fetchone()[0]
        n = c.execute("SELECT COUNT(*) FROM documents").fetchone()[0] if r == "ok" else None
        c.close()
        return r, n
    except sqlite3.Error as e:
        return f"오류: {e}", None


def sync_file(src, dst):
    if (not os.path.exists(dst)) or os.path.getsize(src) != os.path.getsize(dst) \
            or os.path.getmtime(src) > os.path.getmtime(dst) + 1:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(src, dst)
        return True
    return False


def folder_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def clean_drive(drive_base, dry_run):
    """드라이브의 이전_날짜 폴더만 지운다 (최신·ckpt는 건드리지 않음). 반환: 지운(또는 지울) 개수."""
    names = sorted(d for d in os.listdir(drive_base)
                   if d.startswith("이전_") and os.path.isdir(os.path.join(drive_base, d)))
    if not names:
        print("드라이브에 지울 이전_날짜 폴더가 없습니다.")
        return 0
    total = 0
    for d in names:
        path = os.path.join(drive_base, d)
        size = folder_size(path)
        total += size
        if dry_run:
            print(f"[미리보기] 지울 폴더: {path} ({size / 1024 ** 3:.2f}GB)")
        else:
            shutil.rmtree(path)
            print(f"드라이브에서 삭제: {path} ({size / 1024 ** 3:.2f}GB)")
    print(("[미리보기] 지우면 " if dry_run else "비운 공간 ") + f"약 {total / 1024 ** 3:.2f}GB (구글 드라이브 휴지통을 비워야 용량에 반영될 수 있음)")
    return len(names)


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    force = "--force" in argv
    clean = "--clean-drive" in argv
    dry_run = "--dry-run" in argv
    ckpt = None
    if "--ckpt" in argv:
        i = argv.index("--ckpt")
        ckpt = argv[i + 1] if i + 1 < len(argv) else None
        args = [a for a in args if a != ckpt]
    if len(args) != 2:
        print(__doc__)
        return 2
    src_root, base = args
    dst_root = os.path.join(base, "최신")
    if not os.path.isdir(src_root):
        print(f"중단: 드라이브 폴더가 없습니다: {src_root}\nGoogle Drive 앱이 켜져 있고 '내 컴퓨터에 파일 저장(미러링)'인지 확인하세요.")
        return 1

    # 1) 원본 DB 검사
    r, new_n = doc_count(os.path.join(src_root, "learnbox.db"))
    if new_n is None:
        print(f"중단: 드라이브의 learnbox.db를 쓸 수 없습니다 ({r or '파일 없음'}). 외장하드 백업은 그대로 둡니다.")
        print("      동기화가 끝나지 않았거나(앱 상태 확인) 코랩 백업이 깨진 것입니다.")
        return 1
    stamp_file = os.path.join(src_root, "백업시각.txt")
    stamp = open(stamp_file, encoding="utf-8").read().strip() if os.path.exists(stamp_file) else "백업시각 없음"
    print(f"드라이브 백업: {stamp} · 문서 {new_n:,}개 · 검사 ok")

    # 2) 급감 검사
    _, old_n = doc_count(os.path.join(dst_root, "learnbox.db"))
    if old_n and new_n < old_n / 2 and not force:
        print(f"중단: 문서 수가 외장하드 {old_n:,}개 → 드라이브 {new_n:,}개로 절반 넘게 줄었습니다.")
        print("      일부러 초기화했다면 --force를 붙여 다시 실행하세요.")
        return 1

    # 3) 이전 세트 보관, 정리
    os.makedirs(base, exist_ok=True)
    today = datetime.date.today().isoformat()
    prev = os.path.join(base, "이전_" + today)
    if KEEP_PREV > 0 and os.path.isdir(dst_root) and not os.path.exists(prev):
        shutil.copytree(dst_root, prev, ignore=shutil.ignore_patterns("*.tmp"))
        print("이전 세트 보관:", prev)
    olds = sorted(d for d in os.listdir(base) if d.startswith("이전_"))
    for d in olds[:max(0, len(olds) - KEEP_PREV)]:
        shutil.rmtree(os.path.join(base, d))
        print("오래된 이전 세트 삭제:", d)
    os.makedirs(dst_root, exist_ok=True)

    # 4) DB: 임시 파일로 복사 → 검사 → 교체
    tmp = os.path.join(dst_root, "learnbox.db.tmp")
    shutil.copy2(os.path.join(src_root, "learnbox.db"), tmp)
    r2, n2 = doc_count(tmp)
    if n2 != new_n:
        os.remove(tmp)
        print(f"중단: 복사한 DB 검사 실패({r2}). 외장하드 백업은 그대로 둡니다. 다시 실행해 보세요.")
        return 1
    os.replace(tmp, os.path.join(dst_root, "learnbox.db"))

    # 5) 나머지 파일: 바뀐 것만 복사
    copied = 0
    for root, _, files in os.walk(src_root):
        rel = os.path.relpath(root, src_root)
        for f in files:
            if f in ("learnbox.db", "백업시각.txt") or f.endswith((".tmp", ".tmp-wal", ".tmp-shm")):
                continue
            copied += sync_file(os.path.join(root, f), os.path.normpath(os.path.join(dst_root, rel, f)))
    print(f"복사한 파일 {copied}개")
    if os.path.exists(stamp_file):
        shutil.copy2(stamp_file, os.path.join(dst_root, "백업시각.txt"))

    # 6) 체크포인트(선택): 학습 중인 것을 보관하고 싶을 때
    if ckpt:
        if os.path.isdir(ckpt):
            n = 0
            for root, _, files in os.walk(ckpt):
                rel = os.path.relpath(root, ckpt)
                for f in files:
                    n += sync_file(os.path.join(root, f), os.path.normpath(os.path.join(base, "ckpt", rel, f)))
            print(f"체크포인트 복사 {n}개 → {os.path.join(base, 'ckpt')}")
        else:
            print("체크포인트 폴더가 없어 건너뜁니다:", ckpt)

    # 7) 최종 확인
    r3, n3 = doc_count(os.path.join(dst_root, "learnbox.db"))
    if n3 != new_n:
        print(f"경고: 외장하드의 DB 최종 검사 이상({r3}). 외장하드 상태를 확인하세요.")
        return 1
    print(f"외장하드 백업 완료: {dst_root} (문서 {n3:,}개, 검사 ok)")

    # 8) 드라이브 정리 (검사를 모두 통과한 뒤에만)
    if clean:
        print("\n--- 드라이브 정리 (최신·ckpt는 남기고 이전_날짜만) ---")
        if os.path.basename(os.path.abspath(src_root)) != "최신":
            print("건너뜀: 드라이브 폴더 이름이 '최신'이 아니라서 안전을 위해 아무것도 지우지 않습니다.")
        else:
            clean_drive(os.path.dirname(os.path.abspath(src_root)), dry_run)
    elif dry_run:
        print("(--dry-run은 --clean-drive와 함께 쓸 때만 의미가 있습니다)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
