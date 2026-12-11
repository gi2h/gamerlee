#!/usr/bin/env python3
"""Worker Gamerlee terpisah dari scrapper_grid.

Satu proses, satu akun, direct/home IP. Lock mencegah dua instance Gamerlee
berjalan bersamaan (misalnya sisa thread grid + worker manual).
"""
import fcntl
import os
import sys

HOME = os.path.dirname(os.path.abspath(__file__))
LOCK = f"{HOME}/fp/gamerlee_runner.lock"
ACCOUNT = os.environ.get("GAMERLEE_ACCOUNT", "chusmyoh@gmail.com")


def main():
    os.makedirs(f"{HOME}/fp", exist_ok=True)
    lock = open(LOCK, "a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"gamerlee_runner: already running ({LOCK})", flush=True)
        return 1
    lock.seek(0)
    lock.truncate()
    lock.write(f"{os.getpid()}\n")
    lock.flush()

    # Sementara: auto YOLO v2 hanya untuk puzzle true (size/tilted/upside
    # dengan margin lolos). V4 tetap harus lolos audit label sebelum dipakai.
    os.environ.setdefault("GAMERLEE_GATE_MODE", "auto")
    # Guard ranker label: LYING butuh auto+ranker setuju; UPSIDE margin
    # rendah diveto saat ranker tidak setuju. Bisa dimatikan dengan
    # GAMERLEE_RANKER_GUARD=off saat start.
    os.environ.setdefault("GAMERLEE_RANKER_GUARD", "lying_upside")
    from gamerlee_bot import run_gamerlee_bot

    print(f"gamerlee_runner: start {ACCOUNT} pid={os.getpid()} "
          f"gate_mode={os.environ.get('GAMERLEE_GATE_MODE')} "
          f"ranker_guard={os.environ.get('GAMERLEE_RANKER_GUARD')}",
          flush=True)
    try:
        run_gamerlee_bot(ACCOUNT)
    except KeyboardInterrupt:
        print("gamerlee_runner: stop", flush=True)
        return 0
    finally:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
