#!/usr/bin/env python3
"""Refill klaim Gamerlee via YouTube task (widget Aviso).

Alur: cek yg_check -> bila need: ambil widget Aviso dari
/arena/youtube -> selesaikan task (urutan ads -> like -> sub)
pakai modul claimclicks_youtube -> poll yg_check sampai
need=false -> verifikasi rwForm kembali di /play/ltc.
"""
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Inventory task Aviso per-platform: widget di HP mengirim
# navigator.platform "Linux aarch64"; Win32 kosong di sesi ini.
os.environ.setdefault("CC_YT_PLATFORM", "Linux aarch64")
import claimclicks_youtube as yt  # noqa: E402

HOME = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_TASKS = 6


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] yt_refill: {msg}", flush=True)


def make_session():
    ua = None
    imp = "chrome150"
    cookies = {}
    for fn in ("gamerlee_cookies.txt", "gamerlee_session.txt"):
        try:
            for ln in open(f"{HOME}/fp/{fn}"):
                ln = ln.strip()
                if ln.startswith("UA="):
                    ua = ln[3:]
                elif ln.startswith("imp="):
                    imp = ln[4:]
                elif "=" in ln and not ln.startswith("proxy="):
                    k, v = ln.split("=", 1)
                    cookies[k] = v
        except FileNotFoundError:
            pass
    from curl_cffi import requests as creq
    s = creq.Session(impersonate=imp)
    s.headers.update({
        "User-Agent": ua or "",
        "Accept": "application/json,text/html,*/*",
        "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
        "Referer": "https://gamerlee.com/play/ltc",
        "X-Requested-With": "XMLHttpRequest"})
    for k, v in cookies.items():
        s.cookies.set(k, v)
    return s


def yg_check(s):
    try:
        r = s.get("https://gamerlee.com/arena/rewards/yg_check",
                  timeout=40)
        return r.json()
    except Exception as e:
        return {"error": str(e)[:140]}


def wait_refilled(s, max_sec=120):
    t0 = time.time()
    while time.time() - t0 < max_sec:
        st = yg_check(s)
        log(f"yg_check -> {st}")
        if st.get("need") is False:
            return True
        time.sleep(10)
    return False


def main():
    s = make_session()
    st = yg_check(s)
    log(f"awal yg_check -> {st}")
    if st.get("need") is False:
        log("tidak perlu refill")
        print("RESULT " + json.dumps({"refilled": True, "already": True}))
        return
    page = s.get("https://gamerlee.com/arena/youtube", timeout=40)
    w = yt.parse_widget(page.text or "")
    if not w:
        log("widget Aviso tidak ditemukan")
        print("RESULT " + json.dumps({"refilled": False,
                                      "error": "no_widget"}))
        return
    w["origin"] = "https://gamerlee.com"
    w["referer"] = "https://gamerlee.com/arena/youtube"
    log(f"widget user_id={w.get('user_id')}")

    done_tasks = 0
    tried = set()
    for typ in ("ads", "like", "sub"):
        if done_tasks >= MAX_TASKS:
            break
        res = yt.available(w, typ)
        tasks = [t for t in (res.get("data") or {}).get(typ) or []
                 if isinstance(t, dict)]
        log(f"type={typ} available ok={res.get('ok')} "
            f"tasks={len(tasks)}")
        for task in tasks:
            if done_tasks >= MAX_TASKS:
                break
            tid = str(task.get("id") or "")
            if not tid or tid in tried:
                continue
            tried.add(tid)
            started = None
            for attempt in range(2):
                sr = yt.start_task(w, task, None)
                sd = sr.get("data") or {}
                log(f"start {typ}/{tid} ok={sr.get('ok')} -> "
                    f"{str(sd)[:220]}")
                if sr.get("ok") and sd.get("attemptId"):
                    started = sd
                    break
                if sd.get("timer") is not None and attempt == 0:
                    wait_s = min(int(sd["timer"]) + 2, 300)
                    log(f"start ditunda timer={sd['timer']}s, "
                          f"tunggu {wait_s}s lalu retry")
                    time.sleep(wait_s)
                    continue
                break
            if not started:
                continue
            aid = started.get("attemptId")
            duration = int(started.get("duration") or
                           task.get("duration") or 1)
            duration = max(1, min(duration, yt.MAX_WAIT))
            source = str(task.get("sourceTraffic") or
                         started.get("sourceTraffic") or "").lower()
            if source != "blogspot":
                yt.timer_status(w, aid, "start", candidate=None)
            wait_for = duration + random.uniform(yt.JITTER_MIN,
                                                 yt.JITTER_MAX)
            log(f"task {tid} aid={aid} duration={duration}s "
                f"source={source} tunggu {wait_for:.0f}s")
            time.sleep(wait_for)
            if source != "blogspot":
                cr = yt.timer_status(w, aid, "complete", duration,
                                     candidate=None)
                log(f"timer complete -> ok={cr.get('ok')} "
                    f"{str(cr.get('data'))[:160]}")
            done = None
            for retry_no in range(3):
                done = yt.complete_task(w, aid, None)
                log(f"complete {tid} try={retry_no + 1} "
                    f"ok={done.get('ok')} data="
                    f"{str(done.get('data'))[:220]}")
                if done.get("ok"):
                    break
                time.sleep(2 + retry_no * 2)
            done_tasks += 1
            if done and done.get("ok"):
                if wait_refilled(s, max_sec=90):
                    s.headers.pop("X-Requested-With", None)
                    r = s.get("https://gamerlee.com/play/ltc",
                              timeout=40)
                    has_form = "rwForm" in (r.text or "")
                    log(f"REFILLED rwForm={has_form} "
                        f"status={r.status_code}")
                    print("RESULT " + json.dumps(
                        {"refilled": True, "tasks_done": done_tasks,
                         "rwForm": has_form}))
                    return
                log(f"task {tid} complete tapi yg_check masih need")
            else:
                log(f"task {tid} complete gagal")
        # lanjut type berikutnya bila yg_check masih need
        if yg_check(s).get("need") is False:
            break

    st = yg_check(s)
    log(f"akhir yg_check -> {st} tasks_done={done_tasks}")
    print("RESULT " + json.dumps({"refilled": st.get("need") is False,
                                  "tasks_done": done_tasks,
                                  "final": st}))


if __name__ == "__main__":
    main()
