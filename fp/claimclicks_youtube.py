#!/usr/bin/env python3
"""ClaimClicks YouTube tasks (Aviso widget) automation, HTTP-only.

Alur yang dipakai:

1. Ambil atribut ``#aviso-widget`` dari halaman ``/youtube-tasks`` memakai sesi
   ClaimClicks yang sudah login.
2. Panggil API Aviso ``/youtube/tasks/available`` untuk task ``ads``.
3. Untuk tiap task: ``/start`` -> tunggu ``duration`` + jitter -> ``/complete``.
4. Tidak membuka / memutar video sama sekali; ini simulasi view via API.

Modul ini sengaja dipisah dari ``claimclicks_module.py`` supaya bisa dipakai
sendiri, tetapi runner ClaimClicks memanggilnya lewat ``run_youtube_all``.
"""

from __future__ import annotations

import os
import random
import re
import threading
import time
from urllib.parse import urlparse
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

DEFAULT_ENDPOINT = os.getenv("CC_YT_ENDPOINT", "https://aviso.bz/api/v1").rstrip("/")
UA = os.getenv(
    "CC_YT_UA",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
)
JITTER_MIN = float(os.getenv("CC_YT_JITTER_MIN", "1"))
JITTER_MAX = float(os.getenv("CC_YT_JITTER_MAX", "4"))
GAP_MIN = float(os.getenv("CC_YT_GAP_MIN", "0.5"))
GAP_MAX = float(os.getenv("CC_YT_GAP_MAX", "2"))
MAX_WAIT = int(os.getenv("CC_YT_MAX_WAIT", "300"))
MAX_TASKS = int(os.getenv("CC_YT_MAX_TASKS", "0"))  # 0 = semua
PASSES = int(os.getenv("CC_YT_PASSES", "3"))
COMPLETE_RETRIES = int(os.getenv("CC_YT_COMPLETE_RETRIES", "3"))
TASK_TYPES = [
    x.strip().lower()
    for x in os.getenv("CC_YT_TYPES", "ads").split(",")
    if x.strip()
] or ["ads"]

_TASK_LOCK = threading.Lock()
_INFLIGHT: set[str] = set()


# --------------------------------------------------------------------------- #
# Widget / request helpers
# --------------------------------------------------------------------------- #

def _is_hash(value: str) -> bool:
    return bool(re.fullmatch(r"[0-9a-f]{64}", value or "", re.I))


def parse_widget(html: str) -> Optional[Dict[str, str]]:
    """Ambil konfigurasi Aviso dari HTML halaman /youtube-tasks."""
    m = re.search(r'<div\b[^>]*\bid=["\']aviso-widget["\'][^>]*>', html or "", re.I)
    if not m:
        return None
    tag = m.group(0)
    attrs = {k.lower(): v for k, v in re.findall(r'([\w-]+)=["\']([^"\']*)["\']', tag)}
    api_key = (attrs.get("data-api-key") or attrs.get("data-key")
               or os.getenv("CC_YT_API_KEY", "")).strip()
    raw_id = (attrs.get("data-user-hash") or attrs.get("data-hash")
              or attrs.get("data-user-email") or "").strip()
    if not api_key or not raw_id:
        return None
    identity = raw_id.lower() if _is_hash(raw_id) else raw_id
    return {
        "endpoint": (attrs.get("data-api-endpoint") or DEFAULT_ENDPOINT).rstrip("/"),
        "api_key": api_key,
        "identity": identity,
        "user_id": (attrs.get("data-user-id") or attrs.get("data-uid") or "").strip(),
        "user_sig": (attrs.get("data-user-sig") or attrs.get("data-sig") or "").strip(),
    }


def _identity_body(widget: Dict[str, str]) -> Dict[str, str]:
    ident = widget.get("identity", "")
    return {"hash": ident.lower()} if _is_hash(ident) else {"email": ident}


def _platform() -> str:
    return os.getenv("CC_YT_PLATFORM", "Win32")


def _identity_params(widget: Dict[str, str]) -> Dict[str, str]:
    return _identity_body(widget)


def _new_session(candidate: Optional[Dict[str, Any]]) -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept-Language": "en"})
    proxy = (candidate or {}).get("proxy")
    if proxy:
        s.proxies.update(proxy)
    return s


def _request(method: str, widget: Dict[str, str], path: str,
             candidate: Optional[Dict[str, Any]] = None,
             params: Optional[Dict[str, Any]] = None,
             payload: Optional[Dict[str, Any]] = None,
             timeout: int = 30) -> Dict[str, Any]:
    headers = {
        "X-API-Key": widget.get("api_key", ""),
        "Accept-Language": "en",
    }
    if payload is not None:
        headers.update({
            "Content-Type": "application/json",
            "Origin": widget.get("origin") or "https://claimclicks.com",
            "Referer": widget.get("referer") or "https://claimclicks.com/youtube-tasks",
        })
    url = widget.get("endpoint") or DEFAULT_ENDPOINT
    url += path
    try:
        s = _new_session(candidate)
        r = s.request(method, url, headers=headers, params=params,
                      json=payload, timeout=timeout)
    except Exception as exc:
        return {"ok": False, "status": 0, "data": {"error": str(exc)[:160]}}
    try:
        data = r.json()
    except Exception:
        data = {}
    if not isinstance(data, dict):
        data = {}
    return {"ok": bool(r.ok), "status": r.status_code, "data": data}


def available(widget: Dict[str, str], task_type: str = "ads",
              candidate: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    params = _identity_params(widget)
    if task_type and task_type != "all":
        params["type"] = task_type
    params["platform"] = _platform()
    return _request("GET", widget, "/youtube/tasks/available", candidate, params=params)


def counters(widget: Dict[str, str],
             candidate: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    params = _identity_params(widget)
    params["platform"] = _platform()
    return _request("GET", widget, "/youtube/tasks/counters", candidate, params=params)


def start_task(widget: Dict[str, str], task: Dict[str, Any],
               candidate: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "taskId": task.get("id"),
        **_identity_body(widget),
        "type": task.get("type") or "ads",
        "platform": _platform(),
    }
    if widget.get("user_id"):
        payload["userId"] = widget["user_id"]
    if widget.get("user_sig"):
        payload["userSig"] = widget["user_sig"]
    return _request("POST", widget, "/youtube/tasks/start", candidate, payload=payload)


def timer_status(widget: Dict[str, str], attempt_id: Any, action: str,
                 watched_time: Optional[int] = None,
                 candidate: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"attemptId": attempt_id, "action": action}
    if watched_time is not None:
        payload["watchedTime"] = watched_time
    return _request("POST", widget, "/youtube/tasks/timer-status", candidate,
                    payload=payload)


def complete_task(widget: Dict[str, str], attempt_id: Any,
                  candidate: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    return _request("POST", widget, "/youtube/tasks/complete", candidate,
                    payload={"attemptId": attempt_id})


def sleep_while_working(seconds: float, stop_fn: Optional[Callable[[], bool]] = None) -> None:
    end = time.time() + max(0.0, seconds)
    while time.time() < end:
        if stop_fn and stop_fn():
            return
        time.sleep(min(0.5, max(0.0, end - time.time())))


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #

def run_youtube_all(cc_session: requests.Session, email: str, *,
                    log_fn: Optional[Callable[..., None]] = None,
                    stop_fn: Optional[Callable[[], bool]] = None,
                    candidates: Optional[List[Dict[str, Any]]] = None,
                    rotate_fn: Optional[Callable[[int], Any]] = None,
                    max_tasks: Optional[int] = None,
                    passes: Optional[int] = None,
                    task_types: Optional[List[str]] = None,
                    widget_path: str = "/youtube-tasks") -> Dict[str, Any]:
    """Claim semua task YouTube view yang tersedia untuk satu akun ClaimClicks."""
    def out(msg: str, level: str = "INF") -> None:
        if log_fn:
            try:
                log_fn(msg, email, level)
                return
            except TypeError:
                pass
        print(f"[{email}] {msg}", flush=True)

    def stopped() -> bool:
        return bool(stop_fn and stop_fn())

    limit = MAX_TASKS if max_tasks is None else max_tasks
    npass = PASSES if passes is None else passes
    types = TASK_TYPES if task_types is None else task_types
    cands = candidates or [{"proxy": None, "tor_index": None}]
    result: Dict[str, Any] = {
        "claimed": 0, "failed": 0, "skipped": 0, "earned": 0.0, "details": [],
    }

    if stopped():
        result["status"] = "stopped"
        return result

    try:
        page = cc_session.get(
            widget_path if widget_path.startswith("http") else "https://claimclicks.com" + widget_path,
            timeout=60,
        )
    except Exception as exc:
        result["status"] = "page_error"
        result["message"] = str(exc)[:160]
        return result

    widget = parse_widget(page.text)
    if widget:
        full_url = widget_path if str(widget_path).startswith("http") else \
            "https://claimclicks.com" + widget_path
        parsed = urlparse(full_url)
        widget["origin"] = f"{parsed.scheme}://{parsed.netloc}"
        widget["referer"] = full_url
    if not widget:
        result["status"] = "no_widget"
        result["message"] = "Aviso widget tidak ditemukan di /youtube-tasks"
        out("YouTube skip: widget Aviso tidak ditemukan", "DBG")
        return result

    def rotate(candidate: Optional[Dict[str, Any]]) -> None:
        if not candidate or not rotate_fn:
            return
        idx = candidate.get("tor_index")
        if idx is None:
            return
        try:
            rotate_fn(int(idx))
        except Exception:
            pass

    def extract_tasks(data: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        data = data or {}
        tasks: List[Dict[str, Any]] = []
        for typ in types:
            for task in (data.get(typ) or []):
                if isinstance(task, dict):
                    tasks.append(task)
        return tasks

    query_type = types[0] if len(types) == 1 else "all"

    def choose() -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        fallback: Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]] = (None, None)
        for cand in cands:
            if stopped():
                break
            res = available(widget, query_type, cand)
            data = res.get("data") or {}
            tasks = extract_tasks(data)
            if res.get("ok") and tasks:
                if not data.get("vpn"):
                    return cand, data
                if fallback[0] is None:
                    fallback = (cand, data)
            else:
                rotate(cand)
        return fallback

    chosen, initial = choose()
    if not chosen or not extract_tasks(initial):
        result["status"] = "no_tasks"
        out(f"YouTube: tidak ada task {'/'.join(types)} yang tersedia", "DBG")
        return result

    out(f"YouTube widget OK: tasks={len(extract_tasks(initial))} "
        f"types={','.join(types)} vpn={bool(initial.get('vpn'))}")
    seen: set[str] = set()
    for pass_no in range(max(1, npass)):
        if stopped() or (limit and result["claimed"] >= limit):
            break
        if pass_no == 0:
            data = initial
            cand = chosen
        else:
            cand, data = choose()
            if not cand or not extract_tasks(data):
                break

        tasks = [t for t in extract_tasks(data)
                 if str(t.get("id") or "") not in seen]
        if not tasks:
            break

        for task in tasks:
            if stopped() or (limit and result["claimed"] >= limit):
                break
            tid = str(task.get("id") or "")
            if not tid:
                continue
            with _TASK_LOCK:
                if tid in _INFLIGHT:
                    continue
                _INFLIGHT.add(tid)
            try:
                ordered = [cand] + [c for c in cands if c is not cand]
                started: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None
                for c in ordered:
                    if stopped():
                        break
                    res = start_task(widget, task, c)
                    sd = res.get("data") or {}
                    if res.get("ok") and sd.get("attemptId"):
                        started = (c, sd)
                        break
                    if sd.get("timer") is not None:
                        out(f"YouTube {tid} start ditunda {sd.get('timer')}s", "DBG")
                        break
                    rotate(c)
                if not started:
                    result["failed"] += 1
                    result["details"].append({"status": "start_failed", "task_id": tid})
                    continue

                use_cand, sd = started
                aid = sd.get("attemptId")
                duration = int(sd.get("duration") or task.get("duration") or 1)
                duration = max(1, min(duration, MAX_WAIT))
                jitter = random.uniform(JITTER_MIN, JITTER_MAX)
                wait_for = min(MAX_WAIT, duration + jitter)
                source = str(task.get("sourceTraffic") or sd.get("sourceTraffic") or "").lower()

                if source != "blogspot":
                    timer_status(widget, aid, "start", candidate=use_cand)
                sleep_while_working(wait_for, stop_fn)
                if stopped():
                    result["details"].append({"status": "stopped", "task_id": tid})
                    break
                if source != "blogspot":
                    timer_status(widget, aid, "complete", duration, candidate=use_cand)

                done_cand = use_cand
                done: Optional[Dict[str, Any]] = None
                for retry_no in range(max(1, COMPLETE_RETRIES)):
                    if stopped():
                        break
                    if retry_no:
                        out(f"YouTube {tid} complete retry "
                            f"{retry_no + 1}/{COMPLETE_RETRIES}", "DBG")
                    done = complete_task(widget, aid, done_cand)
                    if done.get("ok"):
                        break
                    if retry_no + 1 < COMPLETE_RETRIES:
                        rotate(done_cand)
                        nxt = next((c for c in ordered if c is not done_cand), None)
                        if nxt is not None:
                            done_cand = nxt
                        sleep_while_working(0.4 + retry_no * 0.6, stop_fn)

                if stopped():
                    result["details"].append({"status": "stopped", "task_id": tid})
                    break
                dd = (done or {}).get("data") or {}
                if done and done.get("ok"):
                    earned = dd.get("earned")
                    try:
                        earned_f = float(earned) if earned is not None else float(task.get("amount") or 0)
                    except (TypeError, ValueError):
                        earned_f = 0.0
                    result["claimed"] += 1
                    result["earned"] += earned_f
                    seen.add(tid)
                    result["details"].append({
                        "status": "success", "task_id": tid,
                        "attempt_id": aid, "earned": earned_f,
                        "waited": round(wait_for, 2), "source": source,
                    })
                    out(f"YouTube {tid} OK +{earned_f:g} coins "
                        f"(wait={wait_for:.1f}s attempt={aid})")
                else:
                    msg = str(dd.get("error") or dd.get("state") or "")[:120]
                    result["failed"] += 1
                    result["details"].append({
                        "status": "rejected", "task_id": tid,
                        "attempt_id": aid, "message": msg,
                    })
                    out(f"YouTube {tid} gagal: {msg}", "WRN")

                sleep_while_working(random.uniform(GAP_MIN, GAP_MAX), stop_fn)
            finally:
                with _TASK_LOCK:
                    _INFLIGHT.discard(tid)

    result["status"] = "stopped" if stopped() else "ok"
    return result
