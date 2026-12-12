#!/usr/bin/env python3
"""Bot klaim Gamerlee (play/ltc) — siklus penuh meniru browser:
GET page -> bait tokens + abs/ok + report -> ag/open passed -> PoW mine ->
dv fingerprint -> POST /play/ltc/go (dwell >=15s sejak GET).
Cookie sesi dari fp/gamerlee_cookies.txt + fp/gamerlee_session.txt +
fp/gamerlee_auth.json (snapshot browser terverifikasi, prioritas tertinggi).
Mode gate default manual sampai YOLO v4 lolos audit label.
Bila clearance mati (403), proses menunggu solve ulang dari user.
"""
import base64
import hashlib
import json
import os
import random
import re
import threading
import time
from urllib.parse import urljoin, urlparse

import cv2
import numpy as np

from curl_cffi import requests as creq

try:
    import cloudscraper
except Exception:  # pragma: no cover
    cloudscraper = None

import warnings as _warnings
_warnings.filterwarnings("ignore", message="Unsupported platform.*")
try:
    import onnxruntime as _ort
except Exception:  # pragma: no cover
    _ort = None

HOME = os.path.dirname(os.path.abspath(__file__))
CF_RETRY_DELAY = 10
CF_MAX_TRIES = 3
CF_IMPERSONATE = "chrome131"
WORKDIR = os.environ.get("GAMERLEE_WORKDIR", f"{HOME}/fp")
PROXY_URL = os.environ.get("GAMERLEE_PROXY_URL", "").strip() or None
SELEDROID_PROXY = os.environ.get("GAMERLEE_SELEDROID_PROXY", "").strip() or None
BROWSER_URL = os.environ.get("GAMERLEE_BROWSER_URL",
                             "http://127.0.0.1:8766").strip().rstrip("/")
LOCAL_CAPTURE = os.environ.get("GAMERLEE_LOCAL_CAPTURE", "").strip() or \
    f"{WORKDIR}/local_browser_capture.json"
ARCHIVE_LABELS = f"{HOME}/fp/puzzle_gid_labels.json"
ARCHIVE_HASH_INDEX = f"{HOME}/fp/bank_image_hash_index.json"
ARCHIVE_KINDS_OK = {"size", "upside-down", "tilted", "stripes",
                    "no-head-item", "no-wings"}
# Urutan fallback coin saat klaim tidak credited (pool per-coin kosong,
# terbukti 11/12: LTC+SOL reject diam-diam, ETH credited). BTC tidak
# masuk: /play/btc redirect dashboard tanpa form (terverifikasi).
# Flow coin (instruksi user 11/12): kerjakan coin selama masih
# credited; pindah HANYA jika popup insufficient (pool kosong);
# try again (saldo ada) -> ulangi coin sama. Popup Toast.fire:
# success "has been send", warning "does not have sufficient funds
# for this transaction" (LTC/SOL kosong terbukti 11/12).
_ANDROID_UA = ("Mozilla/5.0 (Linux; Android 12; M2010J19SG "
             "Build/SKQ1.211202.001; wv) AppleWebKit/537.36 "
             "(KHTML, like Gecko) Version/4.0 Chrome/158.0.8127.92 "
             "Mobile Safari/537.36")
COIN_FALLBACK_ORDER = ["ltc", "sol", "eth", "bnb", "dash", "usdt",
                       "doge", "ton", "zec", "trx", "fey", "dgb",
                       "bch", "pepe", "trump", "xrp", "pol", "ada",
                       "xlm", "usdc", "xmr"]
GAMERLEE_AUTH_JSON = f"{WORKDIR}/gamerlee_auth.json"
GAMERLEE_PAUSE = os.environ.get("GAMERLEE_PAUSE_FILE",
                                 f"{WORKDIR}/gamerlee_pause")


def _mask_proxy(u):
    try:
        _p = urlparse(u)
        return f"{_p.scheme}://{_p.hostname}:{_p.port}"
    except Exception:
        return "?"
# Gate vision is intentionally manual until YOLO v4 is validated. Set
# GAMERLEE_GATE_MODE=auto only after the v4 model passes the label audit.
GATE_MODE = os.environ.get("GAMERLEE_GATE_MODE", "manual").strip().lower()
MANUAL_GATE = GATE_MODE != "auto"
YOLO_ONNX_PATH = f"{HOME}/fp/yolo_runs/monster_v10bw/weights/best.onnx"
YOLO_IMGSZ = 512
YOLO_CONF = 0.25
YOLO_BW_MODE = True  # v5bw dilatih BW dinamis; inferensi wajib BW sama
UA = ("Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/140.0.0.0 Safari/537.36")
SEC = {
    "User-Agent": UA,
    "Accept": ("text/html,application/xhtml+xml,application/xml;q=0.9,"
               "image/avif,image/webp,image/apng,*/*;q=0.8,"
               "application/signed-exchange;v=b3;q=0.7"),
    "Accept-Language": "id-ID,id;q=0.9,en-US;q=0.8,en;q=0.7",
    "Cache-Control": "max-age=0",
    "Priority": "u=0, i",
    "Sec-Fetch-User": "?1",
    "Upgrade-Insecure-Requests": "1",
    "Origin": "https://gamerlee.com",
    "Referer": "https://gamerlee.com/play/ltc",
    "sec-ch-ua": '"Mises";v="141", "Not?A_Brand";v="8", "Chromium";v="141"',
    "sec-ch-ua-arch": '""',
    "sec-ch-ua-bitness": '""',
    "sec-ch-ua-full-version": '"141.0.7390.108"',
    "sec-ch-ua-full-version-list": '"Mises";v="141.0.7390.108", '
                                  '"Not?A_Brand";v="8.0.0.0", '
                                  '"Chromium";v="141.0.7390.108"',
    "sec-ch-ua-mobile": "?1",
    "sec-ch-ua-model": '"M2010J19SG"',
    "sec-ch-ua-platform": '"Android"',
    "sec-ch-ua-platform-version": '"12.0.0"',
}
AUTO_SOLVE = False  # submit otomatis generik selalu dimatikan
# Jangan pernah submit gate dari YOLO sebelum v4 diaudit. Mode manual
# menulis pending image + menunggu jawaban manusia/helper.
TEMPLATE_AUTO_SOLVE = not MANUAL_GATE
YOLO_ONLY_MODE = True  # skip template advice di jalur solve; contour hanya untuk analyzer/harvester
TEMPLATE_AUTO_KINDS = {"size", "upside-down", "tilted",
                       "with-wings", "no-head-item", "head-most",
                       "no-wings"}
                       # KINDS terbaik terukur (gold 114 + submit live):
                       # size 100% hybrid / 98.7% live, upside 100% / 89.8%
                       # -> auto penuh. tilted 91.7% gold (YOLO menang
                       # atas kontur 66.7%) -> auto HANYA via ranker guard.
                       # stripes/no-wings: belum ada gold, historis 0 ok
                       # -> refresh/harvest. no-head-item: dual-signal
                       # YOLO+kontur wajib sepakat (3/5 gold; margin saja
                       # 33-42% live). head-most/with-wings: belum ada
                       # kasus live, tetap gate confidence >=0.25.
TEMPLATE_REFRESH_MAX = 30  # maks putaran refresh dalam satu siklus (jeda acak ~10s)
TEMPLATE_MIN_SAME_KEY = 2  # minimal template analisis sekey untuk percaya
# Guard ranker label (fitur kontur) untuk auto. Default off; runner auto
# memakai lying_upside setelah audit label. Guard tidak mengganti pilihan
# auto: hanya menambah izin LYING saat auto+ranker setuju dan mem-veto
# UPSIDE margin rendah saat ranker tidak setuju.
RANKER_GUARD_MODE = os.environ.get(
    "GAMERLEE_RANKER_GUARD", "off").strip().lower()
RANKER_GUARD_ACTIVE = RANKER_GUARD_MODE in ("lying", "lying_upside", "full")
RANKER_GUARD_LIVE = f"{HOME}/fp/puzzle_ranker_guard_live.jsonl"
_RANKER_GUARD_CACHE = {"by_key": None, "ts": 0.0, "warned": False}


def _record_guard_live(ag, det, guard, template_ok, yolo_ok):
    """Simpan keputusan guard untuk audit presisi setelah solve."""
    if not guard or det is None:
        return
    try:
        row = {
            "ts": int(time.time()),
            "gid": ag.get("gid"),
            "key": ag.get("key"),
            "kind": det.get("kind"),
            "decision": guard.get("decision"),
            "reason": guard.get("reason"),
            "auto_boxes": guard.get("auto_boxes"),
            "ranker_boxes": guard.get("ranker_boxes"),
            "auto_points": det.get("sel"),
            "ranker_points": guard.get("ranker_points"),
            "ranker_conf": guard.get("ranker_conf"),
            "ranker_gap": guard.get("ranker_gap"),
            "auto_margin": guard.get("auto_margin"),
            "template_ok": bool(template_ok),
            "yolo_ok": bool(yolo_ok),
            "will_submit": bool(template_ok and yolo_ok),
        }
        with open(RANKER_GUARD_LIVE, "a") as f:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    except Exception as e:  # pragma: no cover
        _log(f"gamerlee: guard live record gagal: {str(e)[:90]}", "WRN")


def _ranker_guard(ag, det, img):
    """Kembalikan keputusan guard atau None. Tidak pernah mengubah sel."""
    if not RANKER_GUARD_ACTIVE or det is None:
        return None
    gid = ag.get("gid")
    key = ag.get("key")
    if not gid or key not in ("LYING ON THEIR SIDE", "UPSIDE DOWN"):
        return None
    now = time.time()
    cache = _RANKER_GUARD_CACHE
    if cache["by_key"] is None or now - cache["ts"] > 300:
        try:
            import gamerlee_ranker_guard as G
            labels = G.R.load_labels()
            # Guard live hanya memakai label verified server. Koreksi
            # manual visual tetap terpisah sampai dikonfirmasi.
            cache["by_key"] = {
                k: [r for r in v if r.get("verified")]
                for k, v in labels.items()
            }
            cache["ts"] = now
            cache["G"] = G
        except Exception as e:
            if not cache["warned"]:
                _log(f"gamerlee: ranker guard load gagal: {str(e)[:100]}",
                     "WRN")
                cache["warned"] = True
            return None
    try:
        G = cache.get("G")
        if G is None:
            import gamerlee_ranker_guard as G
            cache["G"] = G
        pseudo = {
            "gid": gid, "key": key,
            "analysis": {
                "kind": det.get("kind"),
                "sel": det.get("sel"),
                "margin": det.get("margin"),
                "confident": None,
            },
        }
        return G.decide(gid, pseudo, cache["by_key"], img)
    except Exception as e:
        if not cache["warned"]:
            _log(f"gamerlee: ranker guard error: {str(e)[:100]}", "WRN")
            cache["warned"] = True
        return None
BITMEDIA = ("eyJmaWQiOiI5MWY4YjFiYjYxMWQ2Yjc4YjNmYjBhOGNhZDRkYWU3NSIsImZpZG5vdWEiOiIwNzMxYjQxYm"
            "YzM2QyM2JlNWYwZDYwYmE1M2ZhM2FiNSJ9")


def _log(msg, lvl="INF"):
    # Railway: stdout saja (tanpa simpan file log), minimalis.
    if lvl == "INF" and not any(
            k in msg for k in ("START", "PAUSED", "sudah login")):
        return
    print(f"[{lvl}] {msg}", flush=True)


def text_of(h):
    t = re.sub(r"<script.*?</script>", " ", h, flags=re.S | re.I)
    t = re.sub(r"<style.*?</style>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", t)


def mine_pow(prefix, bits):
    if not bits:
        return 0
    n = 0
    while True:
        h = hashlib.sha256(f"{prefix}{n}".encode()).digest()
        lead = 0
        for b in h:
            if b == 0:
                lead += 8
                continue
            lead += 8 - b.bit_length()
            break
        if lead >= bits:
            return n
        n += 1


def make_dv():
    obj = {
        "v": 1, "wd": 0, "tz": "Asia/Jakarta", "tzo": 420,
        "lg": "id-ID,id,en-US,en", "pf": "Linux armv81", "mob": 1,
        "udp": "Android", "hc": 8, "dm": 4, "mtp": 5,
        "sw": 393, "sh": 851, "aw": 393, "ah": 851, "cd": 24,
        "dpr": 2.75, "ow": 393, "oh": 719, "iw": 392, "ih": 718,
        "glv": "Google Inc. (Qualcomm)",
        "glr": "ANGLE (Qualcomm, Adreno (TM) 610, OpenGL ES 3.2)",
        "glp": "59c4a5c9", "gl": 1, "glc": 0, "cv": "21520c2f",
        "fo": "10001100000000011100", "pl": 0, "pdf": 0, "cr": 1,
        "ptr": "c", "hv": 1, "cookie": 1,
        "t": int(time.time() * 1000), "au": "131.978176",
    }
    return base64.b64encode(
        json.dumps(obj, separators=(",", ":")).encode()).decode()


def claims_info(h):
    # Angka >=1000 tampil "1,000" — regex \d+ lama berhenti di koma
    # dan terbaca 1 terus (bug era counter>=1000, 11/12 03:02+).
    m = re.search(r"Faucet Claims</span><b>([\d,]+)</b>", h)
    if not m:
        m = re.search(r"Faucet Claims\s*([\d,]+)", text_of(h))
    e = re.search(r"Faucet Earnings</span><b>([^<]+)</b>", h) or \
        re.search(r"Faucet Earnings\s*\$?([0-9.]+)", text_of(h))
    return (int(m.group(1).replace(",", "")) if m else None,
            e.group(1) if e else "?")


def parse_C(h):
    ci = h.find("var C=")
    if ci < 0:
        return {}
    bj = h.find("{", ci)
    depth = 0
    in_str = False
    esc = False
    end = -1
    for i in range(bj, len(h)):
        ch = h[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = i
                break
    if end < 0:
        return {}
    try:
        return json.loads(h[bj:end + 1])
    except Exception:
        return {}


def rnd10():
    return ''.join(random.choices('abcdefghijklmnopqrstuvwxyz0123456789', k=10))


def _cf_managed(resp):
    """Challenge Cloudflare tipe managed (butuh browser/cf_clearance baru)."""
    if resp is None:
        return False
    txt = (getattr(resp, "text", "") or "").lower().replace(" ", "")
    return ("ctype:'managed'" in txt or 'ctype:"managed"' in txt)


def _cf_blocked(resp):
    """Cloudflare challenge / 403 / 429 / 503, termasuk halaman 200 'Just a moment'."""
    if resp is None:
        return False
    if getattr(resp, "status_code", 0) in (403, 429, 503):
        return True
    if getattr(resp, "headers", {}).get("cf-mitigated", "").lower() == "challenge":
        return True
    txt = (getattr(resp, "text", "") or "").lower()
    # Jangan pakai 'challenge-platform' sendirian: script Cloudflare Insights
    # juga ada di halaman normal.
    return ("just a moment" in txt or "<title>just a moment" in txt or
            "_cf_chl_opt" in txt or "cf-browser-verification" in txt)


_TMPL_LIB_CACHE = None


def _load_template_lib_nowings():
    global _TMPL_LIB_CACHE
    if _TMPL_LIB_CACHE is not None:
        return _TMPL_LIB_CACHE
    _p = f"{HOME}/fp/template_lib_nowings.npz"
    if not os.path.exists(_p):
        return None
    _d = np.load(_p)
    _TMPL_LIB_CACHE = (_d["X"].astype(np.float32),
                       _d["y"].astype(np.float32))
    return _TMPL_LIB_CACHE


class GamerleeBot:
    def __init__(self, email):
        self.email = email
        self.key = f"{email}@gamerlee"
        self.sess = creq.Session(impersonate=CF_IMPERSONATE)
        self.sess.headers.update(SEC)
        self.px = {"up": 0, "down": 0, "n": 0}
        self._cookie_sig = None
        self._cs = None
        self._cs_try_sig = None
        self._sel_try_sig = None
        self._pw_try_sig = None
        self._impersonate_override = None
        self._proxy_url = None
        self._yolo_sess = None
        self._yolo_failed = False
        try:
            os.makedirs(WORKDIR, exist_ok=True)
        except Exception:
            pass
        try:
            from ltcscrapper_flow import _wrap_traffic
            _wrap_traffic(self.sess, self.px)
        except Exception:
            pass
        self._load_cookies(force=True)

    def _load_cookies(self, force=False):
        """Merge cookie files ke sesi yang sama.

        Prioritas: cookies.txt lama -> session.txt -> auth.json terverifikasi.
        auth.json adalah snapshot browser yang berhasil klaim, jadi harus
        menang atas file lama. Cookie runtime (gl_sid/gl_c) tetap dipertahankan.
        """
        paths = [f"{WORKDIR}/gamerlee_cookies.txt",
                 f"{WORKDIR}/gamerlee_session.txt"]
        sig = []
        for p in paths + [GAMERLEE_AUTH_JSON]:
            try:
                st = os.stat(p)
                sig.append((p, st.st_mtime_ns, st.st_size))
            except FileNotFoundError:
                sig.append((p, 0, 0))
        if not force and tuple(sig) == self._cookie_sig:
            return
        ua = None
        imp = None
        proxy_url = None
        have_bitmedia = False
        # File teks lama dulu; file yang lebih baru menimpa yang lama.
        existing = [p for p in paths if os.path.exists(p)]
        existing.sort(key=lambda p: os.path.getmtime(p))
        for p in existing:
            try:
                for ln in open(p):
                    ln = ln.strip()
                    if "=" not in ln:
                        continue
                    k, v = ln.split("=", 1)
                    if k == "UA":
                        ua = v
                    elif k == "imp":
                        imp = v
                    elif k == "proxy":
                        proxy_url = v or None
                    else:
                        self.sess.cookies.set(k, v)
                        if k == "bitmedia_fid":
                            have_bitmedia = True
            except Exception:
                pass
        # JSON terverifikasi selalu terakhir dan menang.
        try:
            auth = json.load(open(GAMERLEE_AUTH_JSON))
            if isinstance(auth.get("cookies"), dict) and auth["cookies"]:
                # Snapshot terverifikasi harus persis; cookie challenge lama
                # (mis. cf_chl_rc_ni) jangan ikut terbawa.
                try:
                    self.sess.cookies.clear()
                except Exception:
                    pass
                have_bitmedia = False
                for k, v in auth["cookies"].items():
                    self.sess.cookies.set(str(k), str(v))
                    if k == "bitmedia_fid":
                        have_bitmedia = True
            ua = auth.get("ua") or ua
            imp = auth.get("imp") or imp
            proxy_url = auth.get("proxy") or proxy_url
        except Exception:
            pass
        if not have_bitmedia:
            self.sess.cookies.set("bitmedia_fid", BITMEDIA)
        self.sess.cookies.set("CoinTrafficPnd_pop_0", "1")
        self.sess.cookies.set("gl_cap", "agate")
        if ua:
            self.sess.headers["User-Agent"] = ua
            _m = re.search(r"Chrome/(\d+)\.", ua)
            _major = _m.group(1) if _m else "157"
            _desktop = any(x in ua for x in ("X11", "Windows", "Macintosh"))
            if _desktop:
                self.sess.headers["sec-ch-ua"] = (
                    f'"Google Chrome";v="{_major}", '
                    f'"Chromium";v="{_major}", "Not?A_Brand";v="24"')
                self.sess.headers["sec-ch-ua-mobile"] = "?0"
                self.sess.headers["sec-ch-ua-platform"] = '"Linux"'
                # Jangan bawa client hint Android/mobile yang lama.
                for _h in ("sec-ch-ua-arch", "sec-ch-ua-bitness",
                           "sec-ch-ua-full-version",
                           "sec-ch-ua-full-version-list",
                           "sec-ch-ua-model",
                           "sec-ch-ua-platform-version"):
                    try:
                        self.sess.headers.pop(_h)
                    except Exception:
                        pass
        if imp:
            self._impersonate_override = imp
        self._proxy_url = PROXY_URL or proxy_url
        if self._proxy_url:
            self.sess.proxies = {"http": self._proxy_url,
                                 "https": self._proxy_url}
        self._cookie_sig = tuple(sig)

    def _sync_to_cloudscraper(self):
        jar = getattr(self.sess.cookies, "jar", self.sess.cookies)
        for c in jar:
            try:
                self._cs.cookies.set(c.name, c.value,
                                     domain=c.domain or ".gamerlee.com",
                                     path=c.path or "/")
            except Exception:
                pass

    def _sync_from_cloudscraper(self):
        jar = getattr(self._cs.cookies, "jar", self._cs.cookies)
        for c in jar:
            try:
                self.sess.cookies.set(c.name, c.value, domain=".gamerlee.com")
            except Exception:
                pass

    def _cloudscraper_get(self, url, timeout=40):
        if cloudscraper is None:
            return None
        if getattr(self, "_proxy_url", None):
            return None
        try:
            if self._cs is None:
                common = dict(
                    browser={"browser": "chrome", "platform": "android",
                             "mobile": True, "desktop": False},
                    delay=CF_RETRY_DELAY)
                try:
                    self._cs = cloudscraper.create_scraper(
                        interpreter="nodejs", **common)
                except Exception:
                    self._cs = cloudscraper.create_scraper(
                        interpreter="native", **common)
                self._cs.headers.update(SEC)
            self._sync_to_cloudscraper()
            r = self._cs.get(url, timeout=timeout)
            self._sync_from_cloudscraper()
            return r
        except Exception as e:
            _log(f"gamerlee: cloudscraper gagal {str(e)[:100]}", "WRN")
            return None

    def _direct_login(self):
        """Login langsung POST /arena/access/enter: form loginForm +
        token fresh /jnr/fresh + dv fingerprint + uid visitor stabil
        per akun + private_ip. Browser hanya untuk CF block.
        True bila /play/ltc terverifikasi login (rwForm + logout)."""
        _email = os.environ.get("GAMERLEE_EMAIL", self.email)
        self._impersonate_override = "chrome150"
        try:
            self.sess.headers["User-Agent"] = _ANDROID_UA
        except Exception:
            pass
        for _attempt in range(2):
            _r = self._request("GET", "https://gamerlee.com/", timeout=40)
            _h = _r.text or ""
            if _r.status_code != 200 or "just a moment" in _h.lower():
                if _attempt == 0 and self._browser_cf_clearance():
                    continue
                _log("gamerlee: direct login home kena CF", "WRN")
                return False
            _fm = re.search(r'<form[^>]*id="loginForm"[^>]*>(.*?)</form>',
                            _h, re.S | re.I)
            if not _fm:
                _t = self._request("GET", "https://gamerlee.com/play/ltc",
                                   timeout=40).text or ""
                _low = _t.lower()
                if "logout" in _low and ("rwform" in _low or
                                         "faucet ltc" in _low):
                    self._save_session()
                    return True
                _log("gamerlee: direct login form tidak ketemu", "WRN")
                return False
            _f = {}
            for _tag in re.findall(r"<input[^>]*>", _fm.group(1)):
                _nm = re.search(r'name="([^"]+)"', _tag)
                _vm = re.search(r'value="([^"]*)"', _tag)
                if _nm:
                    _f[_nm.group(1)] = _vm.group(1) if _vm else ""
            try:
                _fr = self._request(
                    "GET", "https://gamerlee.com/jnr/fresh?_=1", timeout=30,
                    headers={"X-Requested-With": "XMLHttpRequest"})
                _j = json.loads(_fr.text or "{}")
                if _j.get("ok") and _j.get("f") and _j.get("n"):
                    _f[_j["f"]] = _j["n"]
            except Exception:
                pass
            _f["fp_email"] = _email
            _f["dv"] = make_dv()
            _f["uid"] = base64.b64encode(
                hashlib.md5(_email.encode()).digest()).decode(
                ).replace("=", "")[:32]
            _f["private_ip"] = "192.168.1.10"
            _f["website_url"] = ""
            _hcf = any(c.name == "cf_clearance" and c.value
                       for c in self.sess.cookies.jar)
            _log(f"gamerlee: direct login POST cf_clearance="
                 f"{'ada' if _hcf else 'TIDAK'}", "WRN")
            _r2 = self._request(
                "POST", "https://gamerlee.com/arena/access/enter", data=_f,
                timeout=40, headers={"Referer": "https://gamerlee.com/"})
            _toasts = " ".join(re.findall(
                r"Toast\.fire\(\s*\{(.{0,400}?)\}\s*\)",
                _r2.text or "", re.S)).lower()
            if "banned" in _toasts and "multi-account" in _toasts:
                _log("gamerlee: direct login DITOLAK ban multi-account "
                     "(IP/device ini)", "ALERT")
                return False
            _t = self._request("GET", "https://gamerlee.com/play/ltc",
                               timeout=40).text or ""
            _low = _t.lower()
            if "logout" in _low and ("rwform" in _low or
                                     "faucet ltc" in _low) and \
                    "just a moment" not in _low:
                self._save_session()
                _log("gamerlee: direct login OK "
                     "(POST /arena/access/enter)", "OK")
                return True
            if "browser verification failed" in _toasts:
                _log("gamerlee: direct login verifikasi browser gagal",
                     "WRN")
            else:
                _log(f"gamerlee: direct login belum terverifikasi "
                     f"status={_r2.status_code} "
                     f"toasts={_toasts[:220]!r}", "WRN")
            return False
        return False

    def _browser_cf_clearance(self):
        """Hanya selesaikan CF challenge via Chromium headful, export
        cookie cf_* ke sesi. Tanpa login. Gagal -> False."""
        if os.environ.get("GAMERLEE_HEADLESS_LOGIN", "1") == "0":
            return False
        driver = None
        try:
            from selenium import webdriver
            from selenium.webdriver.chrome.options import Options
            opts = Options()
            opts.add_argument("--no-sandbox")
            opts.add_argument("--disable-dev-shm-usage")
            opts.add_argument("--disable-gpu")
            opts.add_argument("--window-size=1280,900")
            opts.add_argument("--disable-blink-features=AutomationControlled")
            opts.add_argument("--disable-blink-features=AutomationControlled")
            if os.environ.get("GAMERLEE_HEADLESS", "0") == "1":
                opts.add_argument("--headless=new")
            elif not os.environ.get("DISPLAY"):
                try:
                    import subprocess as _sp
                    _sp.Popen(["Xvfb", ":99", "-screen", "0",
                               "1280x900x24"], stdout=_sp.DEVNULL,
                              stderr=_sp.DEVNULL)
                    os.environ["DISPLAY"] = ":99"
                    time.sleep(2)
                except Exception:
                    pass
            driver = webdriver.Chrome(options=opts)
            try:
                driver.execute_cdp_cmd(
                    "Page.addScriptToEvaluateOnNewDocument",
                    {"source": "Object.defineProperty(navigator,"
                     "'webdriver',{get:()=>undefined});"})
            except Exception:
                pass
            driver.set_page_load_timeout(90)
            driver.get("https://gamerlee.com/")
            _t0 = time.time()
            while time.time() - _t0 < 120:
                _title = ""
                try:
                    _title = (driver.title or "").lower()
                except Exception:
                    pass
                _cks = {}
                try:
                    _cks = {c.get("name"): c.get("value")
                            for c in driver.get_cookies()}
                except Exception:
                    pass
                if "just a moment" not in _title and \
                        "checking" not in _title and \
                        _cks.get("cf_clearance"):
                    for _k, _v in _cks.items():
                        if _k.startswith("cf_"):
                            try:
                                self.sess.cookies.set(_k, _v)
                            except Exception:
                                pass
                    self._save_session()
                    _log("gamerlee: browser CF clearance OK", "OK")
                    return True
                time.sleep(3)
            _log("gamerlee: browser CF clearance timeout", "WRN")
            return False
        except Exception as e:
            _log(f"gamerlee: browser CF gagal: {str(e)[:110]}", "WRN")
            return False
        finally:
            if driver is not None:
                try:
                    driver.quit()
                except Exception:
                    pass

    def _headless_login(self):
        """Login/CF via Chromium headless (Railway): tunggu challenge
        selesai, isi form login email (+password env GAMERLEE_PASSWORD
        bila ada), verifikasi di /play/ltc, export snapshot cookie ke
        GAMERLEE_AUTH_JSON dan merge ke sesi. Gagal -> False.
        Matikan dengan GAMERLEE_HEADLESS_LOGIN=0."""
        if os.environ.get("GAMERLEE_HEADLESS_LOGIN", "1") == "0":
            return False
        driver = None
        try:
            from selenium import webdriver
            from selenium.webdriver.chrome.options import Options
            from selenium.webdriver.common.by import By
            opts = Options()
            # Headful default (headless=False) per instruksi user:
            # rendering nyata di Xvfb lebih bisa diinteraksi.
            # Headless hanya bila GAMERLEE_HEADLESS=1.
            if os.environ.get("GAMERLEE_HEADLESS", "0") == "1":
                opts.add_argument("--headless=new")
            opts.add_argument("--no-sandbox")
            opts.add_argument("--disable-dev-shm-usage")
            opts.add_argument("--disable-gpu")
            opts.add_argument("--window-size=1280,900")
            _ua = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                   "Chrome/131.0.0.0 Safari/537.36")
            if os.environ.get("GAMERLEE_HEADLESS", "0") != "1" and \
                    not os.environ.get("DISPLAY"):
                try:
                    import subprocess as _sp
                    _sp.Popen(["Xvfb", ":99", "-screen", "0",
                               "1280x900x24"], stdout=_sp.DEVNULL,
                              stderr=_sp.DEVNULL)
                    os.environ["DISPLAY"] = ":99"
                    time.sleep(2)
                except Exception:
                    pass
            driver = webdriver.Chrome(options=opts)
            try:
                driver.execute_cdp_cmd(
                    "Page.addScriptToEvaluateOnNewDocument",
                    {"source": "Object.defineProperty(navigator,"
                     "'webdriver',{get:()=>undefined});"})
            except Exception:
                pass
            driver.set_page_load_timeout(90)
            _log("gamerlee: headless login mulai (Chromium)", "WRN")
            driver.get("https://gamerlee.com/")
            _t0 = time.time()
            while time.time() - _t0 < 120:
                try:
                    _title = (driver.title or "").lower()
                except Exception:
                    _title = ""
                if "just a moment" not in _title and "checking" not in _title:
                    _cks = {c.get("name") for c in driver.get_cookies()}
                    if "cf_clearance" in _cks:
                        break
                time.sleep(3)
            _email = os.environ.get("GAMERLEE_EMAIL", self.email)
            _pass = os.environ.get("GAMERLEE_PASSWORD", "")
            _sel = ("input[name='fp_email'], input[name='email'], "
                    "input[name='wallet'], input[type='email']")
            _inp = None
            _cands = []
            for _try_i in range(5):
                try:
                    _cands = driver.find_elements(By.CSS_SELECTOR, _sel)
                except Exception:
                    _cands = []
                for _el in _cands:
                    try:
                        if _el.is_displayed() and _el.is_enabled():
                            _inp = _el
                            break
                    except Exception:
                        pass
                if _inp is not None:
                    break
                try:
                    driver.execute_script(
                        "var els=document.querySelectorAll('a,button');"
                        "for(var i=0;i<els.length;i++){var e=els[i];"
                        "var t=((e.textContent||'')+' '+"
                        "(e.getAttribute('href')||'')+' '+"
                        "(e.getAttribute('title')||'')).toLowerCase();"
                        "if(t.indexOf('login')>=0||"
                        "t.indexOf('sign in')>=0||"
                        "t.indexOf('masuk')>=0){e.click();return true;}}"
                        "return false;")
                except Exception:
                    pass
                time.sleep(3)
            if _inp is None and _cands:
                try:
                    driver.execute_script(
                        "var e=arguments[0];var n=e;"
                        "while(n){if(n.style)n.style.display='block';"
                        "if(n.classList)n.classList.remove('hidden');"
                        "n=n.parentElement;}", _cands[0])
                    time.sleep(1)
                    if _cands[0].is_displayed():
                        _inp = _cands[0]
                except Exception:
                    pass
            if _inp is None:
                _dbg = []
                for _e2 in driver.find_elements(By.TAG_NAME, "input")[:20]:
                    try:
                        _dbg.append(
                            f"{_e2.get_attribute('type')}/"
                            f"{(_e2.get_attribute('name') or '')[:20]}"
                            f"/vis={_e2.is_displayed()}")
                    except Exception:
                        pass
                _log(f"gamerlee: headless login form email tidak "
                     f"ketemu title={driver.title[:40]!r} "
                     f"inputs={_dbg}", "WRN")
                return False
            _npw = 0
            try:
                _npw = len([e for e in driver.find_elements(
                    By.CSS_SELECTOR, "input[type='password']")
                    if e.is_displayed()])
            except Exception:
                pass
            _log(f"gamerlee: headless login pakai input "
                 f"name={_inp.get_attribute('name')!r} "
                 f"type={_inp.get_attribute('type')!r} "
                 f"pass_env={'ada' if _pass else 'kosong'} "
                 f"pw_fields={_npw}", "WRN")
            try:
                _inp.click()
                _inp.clear()
                _inp.send_keys(_email)
            except Exception:
                driver.execute_script(
                    "arguments[0].focus();"
                    "arguments[0].value=arguments[1];"
                    "arguments[0].dispatchEvent(new Event('input',"
                    "{bubbles:true}));"
                    "arguments[0].dispatchEvent(new Event('change',"
                    "{bubbles:true}));", _inp, _email)
            if _pass:
                try:
                    for _el in driver.find_elements(
                            By.CSS_SELECTOR,
                            "input[name='password'], "
                            "input[type='password']"):
                        if _el.is_displayed() and _el.is_enabled():
                            _el.click()
                            _el.clear()
                            _el.send_keys(_pass)
                            break
                except Exception:
                    pass
            try:
                _t0 = time.time()
                while time.time() - _t0 < 6:
                    _dvv = driver.execute_script(
                        "var d=document.querySelector('input[name=\"dv\"]');"
                        "var u=document.querySelector('input[name=\"uid\"]');"
                        "return [d?d.value:'', u?u.value:''];")
                    if _dvv and _dvv[0] and _dvv[1]:
                        break
                    time.sleep(0.5)
            except Exception:
                pass
            _clicked = False
            try:
                _form = _inp.find_element(By.XPATH, "./ancestor::form[1]")
                for _b in _form.find_elements(
                        By.CSS_SELECTOR,
                        "button[type='submit'], input[type='submit'], "
                        "button"):
                    if _b.is_displayed() and _b.is_enabled():
                        driver.execute_script(
                            "arguments[0].click();", _b)
                        _clicked = True
                        break
            except Exception:
                pass
            if not _clicked:
                try:
                    _inp.submit()
                except Exception:
                    pass
            time.sleep(8)
            driver.get("https://gamerlee.com/play/ltc")
            _t0 = time.time()
            _ok = False
            while time.time() - _t0 < 90:
                try:
                    _body = driver.find_element(
                        By.TAG_NAME, "body").text.lower()
                except Exception:
                    _body = ""
                if "logout" in _body and (
                        "faucet ltc" in _body or "claim now" in _body or
                        "collect your reward" in _body):
                    _ok = True
                    break
                time.sleep(3)
            if not _ok:
                _hints = [ln.strip()[:160] for ln in _body.split("\n")
                          if any(k in ln.lower() for k in
                                  ("invalid", "wrong", "error",
                                   "password", "captcha", "faucetpay",
                                   "not exist", "incorrect", "failed"))
                          ][:6]
                _log(f"gamerlee: headless login belum terverifikasi "
                     f"url={driver.current_url[:90]!r} "
                     f"title={driver.title[:50]!r} "
                     f"hints={_hints}", "WRN")
                return False
            _cookies = {c["name"]: c["value"]
                        for c in driver.get_cookies()
                        if "gamerlee" in (c.get("domain") or "")}
            if "cf_clearance" not in _cookies and \
                    "gl_sid" not in _cookies:
                _log("gamerlee: headless login cookie sesi tidak "
                     "lengkap", "WRN")
                return False
            _ua2 = driver.execute_script(
                "return navigator.userAgent") or _ua
            _snap = {"ua": _ua2, "cookies": _cookies,
                     "imp": "chrome150", "proxy": None,
                     "saved_at": int(time.time())}
            with open(GAMERLEE_AUTH_JSON, "w") as f:
                json.dump(_snap, f, indent=1)
            for _k, _v in _cookies.items():
                try:
                    self.sess.cookies.set(_k, _v)
                except Exception:
                    pass
            self._save_session()
            _log(f"gamerlee: headless login OK ({len(_cookies)} "
                 f"cookies)", "OK")
            return True
        except Exception as e:
            _log(f"gamerlee: headless login gagal: {str(e)[:120]}", "WRN")
            return False
        finally:
            if driver is not None:
                try:
                    driver.quit()
                except Exception:
                    pass

    def _curl_login(self, target_url="https://gamerlee.com/play/ltc"):
        """Login langsung pakai sesi curl ini (tanpa browser).

        Buka home -> cari form berisi fp_email/wallet -> POST email
        -> GET target. Berhasil hanya bila target memuat form claim
        (rwForm / action go) DAN logout — kriteria login penuh.
        Bila kena challenge (403/just a moment) atau form tidak
        ditemukan, kembalikan False supaya pemanggil fallback ke
        browser lokal/Seledroid. Tidak mengubah cookie sesi utama
        kecuali loginnya benar-benar berhasil (disimpan via
        _save_session setelah validasi).
        """
        try:
            # Sudah login? Langsung sukses tanpa menyentuh form.
            _chk = self.sess.get(target_url, timeout=30)
            _b = (_chk.text or "").lower()
            if _chk.status_code == 200 and \
                    ("rwform" in _b or "faucet ltc" in _b) and \
                    "logout" in _b and "just a moment" not in _b:
                self._save_session()
                _log("gamerlee curl-login: sesi sudah login "
                     "(cek target) — browser tidak diperlukan", "INF")
                return True
        except Exception:
            pass
        try:
            home = self.sess.get("https://gamerlee.com/", timeout=30)
        except Exception as e:
            _log(f"gamerlee curl-login: home gagal {str(e)[:120]}", "WRN")
            return False
        h = home.text or ""
        if home.status_code != 200 or "just a moment" in h.lower():
            _log("gamerlee curl-login: home kena challenge — "
                 "fallback browser", "WRN")
            return False
        fm = re.search(r'<form[^>]*>((?:(?!</form>).)*'
                       r'(?:name="fp_email"|name="wallet"|'
                       r'type="email").*?)</form>', h, re.S | re.I)
        if not fm:
            _log("gamerlee curl-login: form email tidak ditemukan "
                 "di home — fallback browser", "WRN")
            return False
        form_tag = re.search(r'<form[^>]*>', fm.group(0), re.I)
        action_m = re.search(r'action="([^"]*)"', form_tag.group(0)) \
            if form_tag else None
        action = action_m.group(1) if action_m else "/"
        action_url = urljoin("https://gamerlee.com/", action)
        fields = {}
        for tag in re.findall(r"<input[^>]*>", fm.group(1)):
            nm = re.search(r'name="([^"]+)"', tag)
            if not nm:
                continue
            vm = re.search(r'value="([^"]*)"', tag)
            fields[nm.group(1)] = vm.group(1) if vm else ""
            if nm.group(1) in ("fp_email", "wallet"):
                fields[nm.group(1)] = self.email
        if "fp_email" not in fields and "wallet" not in fields and \
                "email" not in fields:
            fields["fp_email"] = self.email
        elif "fp_email" in fields:
            fields["fp_email"] = self.email
        elif "wallet" in fields:
            fields["wallet"] = self.email
        elif "email" in fields:
            fields["email"] = self.email
        try:
            r = self.sess.post(action_url, data=fields, timeout=30,
                               allow_redirects=True)
        except Exception as e:
            _log(f"gamerlee curl-login: POST gagal {str(e)[:120]}", "WRN")
            return False
        if r.status_code != 200 or "just a moment" in (r.text or "").lower():
            _log(f"gamerlee curl-login: POST status={r.status_code} "
                 f"kena challenge — fallback browser", "WRN")
            return False
        try:
            t = self.sess.get(target_url, timeout=30)
        except Exception as e:
            _log(f"gamerlee curl-login: GET target gagal "
                 f"{str(e)[:120]}", "WRN")
            return False
        body = (t.text or "").lower()
        logged = (t.status_code == 200 and
                  ("rwform" in body or "faucet ltc" in body) and
                  "logout" in body and
                  "just a moment" not in body)
        if not logged:
            _log("gamerlee curl-login: sesi belum login setelah "
                 "POST — fallback browser", "WRN")
            return False
        self._save_session()
        _log("gamerlee curl-login OK — sesi login langsung, "
             "browser tidak diperlukan", "INF")
        return True

    def _local_browser_cf_refresh(self, url):
        """Refresh via browser lokal persisten (BROWSER_URL).

        Satu POST /cf ke worker yang browsernya hidup terus: inject
        cookie sesi (kecuali cf lama) -> home/target -> poll sesi
        sama tanpa reload -> login JS bila perlu -> export cookie.
        Sukses hanya bila respons ok=true DAN cookie hasil lolos
        trial langsung ke url target dengan UA+imp sesi ini.
        Worker proxy: cookies dikirim ke worker agar browsernya
        memakai IP yang sama; tanpa proxy kirim kosong (profil
        persisten worker sudah login sendiri).
        """
        import urllib.request
        payload = {"url": url, "timeout_sec": 360}
        if getattr(self, "_proxy_url", None):
            payload["cookies"] = {
                c.name: c.value
                for c in getattr(self.sess.cookies, "jar",
                                 self.sess.cookies)
                if c.name != "cf_clearance"}
        elif os.path.exists(f"{WORKDIR}/seledroid_fetch_capture.json"):
            payload["cookies"] = {}
        try:
            req = urllib.request.Request(
                BROWSER_URL + "/cf",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST")
            with urllib.request.urlopen(req, timeout=420) as r:
                res = json.loads(r.read() or b"{}")
        except Exception as e:
            _log(f"gamerlee: local browser endpoint gagal "
                 f"{str(e)[:140]} — fallback Seledroid", "WRN")
            return False
        if not res.get("ok"):
            _log(f"gamerlee: local browser belum lolos "
                 f"{str(res)[:200]}", "WRN")
            return False
        cap_path = LOCAL_CAPTURE
        try:
            cap = json.load(open(cap_path))
            exp = cap.get("cookies") or {}
        except Exception as e:
            _log(f"gamerlee: capture local browser gagal dibaca "
                 f"{str(e)[:100]}", "WRN")
            return False
        if not exp:
            _log("gamerlee: capture local browser kosong", "WRN")
            return False
        for k, v in exp.items():
            if k == "cf_clearance" and v:
                self.sess.cookies.set(k, v)
            elif k != "cf_clearance":
                self.sess.cookies.set(k, v)
        self._save_session()
        try:
            r = self.sess.get(url, timeout=30)
            t = (r.text or "").lower()
            # Login penuh = form claim + logout (kriteria detektor).
            # Homepage publik juga 200 tanpa challenge, jadi status
            # saja tidak cukup — itu yang membuat loop palsu sebelumnya.
            _logged = ("rwform" in t or "faucet ltc" in t) and \
                "logout" in t
            if r.status_code != 200 or "just a moment" in t or \
                    not _logged:
                _log(f"gamerlee: trial curl pasca local-browser "
                     f"gagal status={r.status_code} "
                     f"logged_in={_logged}", "WRN")
                return False
        except Exception as e:
            _log(f"gamerlee: trial curl pasca local-browser error "
                 f"{str(e)[:100]}", "WRN")
            return False
        _log("gamerlee: local browser refresh OK — cookie digabung "
             "ke sesi", "INF")
        return True

    def _archive_answer(self, ag, det, raw=None):
        """Jawaban tersimpan per-gid dari arsip label.

        Aturan (dari benchmark):
        - verified/manual: langsung dipakai (sudah terbukti).
        - vision_hybrid: hanya bila picks live YOLO saat ini SAMA
          persis dengan arsip (dua jalur independen sepakat).
        - hash gambar (raw): bila MD5 gambar live cocok dengan hash
          bank milik gid terverifikasi lain, jawabannya dipakai
          langsung (gambar identik = jawaban identik).
        Mengembalikan (sel, sumber) atau (None, "").
        """
        gid = ag.get("gid") or ""
        if not gid:
            return None, ""
        kind = (det or {}).get("kind", "")
        if kind not in ARCHIVE_KINDS_OK:
            return None, ""
        try:
            labels = json.load(open(ARCHIVE_LABELS))
        except Exception:
            return None, ""
        row = labels.get(gid) or {}
        pts = row.get("target_points") or []
        if not pts and raw:
            try:
                h = hashlib.md5(raw).hexdigest()
                idx = json.load(open(ARCHIVE_HASH_INDEX))
                for ogid in idx.get(h, []):
                    orow = labels.get(ogid) or {}
                    if orow.get("verified") and \
                            orow.get("target_points"):
                        row = orow
                        pts = row["target_points"]
                        src0 = ",".join(row.get("source", []))
                        return ([[round(float(x), 4), round(float(y), 4)]
                                 for x, y in pts],
                                f"archive_by_image_hash:{ogid[:10]}:{src0}")
            except Exception:
                pass
        if not pts or not isinstance(pts, list):
            return None, ""
        want = int(ag.get("need") or len(pts))
        if len(pts) != want:
            return None, ""
        src = ",".join(row.get("source", []))
        if row.get("verified"):
            return [[round(float(x), 4), round(float(y), 4)]
                    for x, y in pts], f"archive_verified:{src}"
        if "vision_hybrid" in src and det and det.get("sel"):
            def _match(a, b, tol=0.08):
                if len(a) != len(b):
                    return False
                used, ok = set(), True
                for p_ in a:
                    bj = min((j for j in range(len(b)) if j not in used),
                             key=lambda j: ((p_[0]-b[j][0])**2 +
                                            (p_[1]-b[j][1])**2))
                    if ((p_[0]-b[bj][0])**2 +
                            (p_[1]-b[bj][1])**2) ** 0.5 > tol:
                        ok = False; break
                    used.add(bj)
                return ok
            if _match(det["sel"], pts):
                return [[round(float(x), 4), round(float(y), 4)]
                        for x, y in pts], f"archive_hybrid_agree:{src}"
        return None, ""

    def _selenium_cf_refresh(self, url, prefer_local=False):
        """Coba refresh cf_clearance via Seledroid/Selenium Chromium Android.

        Dipanggil sekali per set cookie saat kena managed challenge.
        Sukses hanya bila halaman target lolos dari 'Just a moment'.
        Cookie hasil browser digabung ke sesi curl yang sama.
        """
        _lock_path = f"{HOME}/fp/.seledroid.lock"
        _acquired = False
        for _try_lock in range(2):
            try:
                _fd = os.open(_lock_path,
                              os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(_fd, str(os.getpid()).encode())
                os.close(_fd)
                _acquired = True
                break
            except FileExistsError:
                try:
                    if time.time() - os.path.getmtime(_lock_path) > 180:
                        os.remove(_lock_path)
                        continue
                except Exception:
                    pass
                _log("gamerlee: Seledroid sedang dipakai proses lain — "
                     "fallback dilewati", "WRN")
                return False
        driver = None
        try:
            # 1) Seledroid (Android WebDriver/Chromium APK) bila terpasang.
            _is_seledroid = False
            if not prefer_local:
                try:
                    from seledroid import webdriver as _seledroid_wd
                    try:
                        import shlex as _shlex
                        from seledroid.webdriver.chrome import webdriver as _cwd
                        _cwd.WebDriver.command = staticmethod(
                            lambda action, name, data="":
                            f"am {action} -n {name} -d {_shlex.quote(data)} "
                            f"> /dev/null")
                    except Exception:
                        pass
                    for _attempt_conn in range(3):
                        try:
                            # Paksa layar/activity Seledroid ke depan sebisa
                            # mungkin: ADB wireless (shell UID, tidak kena BAL)
                            # bila ter-pairing, lalu fallback input Termux.
                            try:
                                os.system("timeout 15 adb shell input keyevent "
                                          "WAKEUP >/dev/null 2>&1")
                                os.system(
                                    "timeout 15 adb shell am start "
                                    "--activity-brought-to-front "
                                    "-n com.luanon.seledroid.chromium/"
                                    ".SplashActivity >/dev/null 2>&1")
                            except Exception:
                                pass
                            try:
                                os.system("/system/bin/input keyevent 224 "
                                          ">/dev/null 2>&1")
                            except Exception:
                                pass
                            time.sleep(1)
                            try:
                                driver = _seledroid_wd.Chrome(
                                    accept_time_out=60)
                            except TypeError:
                                driver = _seledroid_wd.Chrome()
                            break
                        except Exception as _e_conn:
                            _log(f"gamerlee: Seledroid connect gagal "
                                 f"(attempt {_attempt_conn + 1}/3): "
                                 f"{type(_e_conn).__name__}: "
                                 f"{str(_e_conn)[:140]}", "WRN")
                            driver = None
                            time.sleep(4)
                    if driver is not None:
                        _is_seledroid = True
                        _log("gamerlee: CF refresh via Seledroid", "WRN")
                        try:
                            _pu = getattr(self, "_proxy_url", None)
                            _pu = SELEDROID_PROXY or _pu
                            if _pu:
                                _pp = urlparse(_pu)
                                if _pp.hostname and _pp.port and \
                                        not _pp.username:
                                    _r = driver.set_proxy(
                                        _pp.hostname, _pp.port)
                                    _log("gamerlee: Seledroid proxy "
                                         f"{_pp.hostname}:{_pp.port} -> "
                                         f"{str(_r)[:60]}", "WRN")
                                else:
                                    _log("gamerlee: proxy tidak "
                                         "kompatibel set_proxy (butuh "
                                         "host:port tanpa auth)", "WRN")
                            else:
                                _r = driver.set_proxy("", 0)
                                _log("gamerlee: Seledroid proxy "
                                     f"dibersihkan -> "
                                     f"{str(_r)[:60]}", "WRN")
                        except Exception as _e_px:
                            _log("gamerlee: Seledroid set_proxy gagal "
                                 f"{str(_e_px)[:100]}", "WRN")
                except Exception as _e_sel:
                    if not prefer_local:
                        _log(f"gamerlee: Seledroid tidak tersedia: "
                             f"{type(_e_sel).__name__}: {str(_e_sel)[:140]}",
                             "WRN")
                    driver = None
            # 2) Selenium lokal Chromium (Termux) sebagai fallback.
            if driver is None:
                from selenium import webdriver
                from selenium.webdriver.chrome.options import Options
                from selenium.webdriver.chrome.service import Service
                opts = Options()
                opts.binary_location = \
                    "/data/data/com.termux/files/usr/bin/chromium-browser"
                for _a in ("--headless=new", "--no-sandbox",
                           "--disable-dev-shm-usage",
                           "--window-size=393,851", "--lang=id-ID",
                           "--disable-popup-blocking",
                           "--disable-notifications",
                           "--disable-blink-features=AutomationControlled",
                           f"--user-agent={self.sess.headers.get('User-Agent', UA)}"):
                    opts.add_argument(_a)
                opts.add_experimental_option(
                    "excludeSwitches", ["enable-automation"])
                opts.add_experimental_option("useAutomationExtension", False)
                if getattr(self, "_proxy_url", None):
                    opts.add_argument(
                        f"--proxy-server={self._proxy_url}")
                    _log("gamerlee: Selenium via proxy " +
                         _mask_proxy(self._proxy_url), "WRN")
                svc = Service(
                    "/data/data/com.termux/files/usr/bin/chromedriver")
                driver = webdriver.Chrome(service=svc, options=opts)
                _log("gamerlee: CF refresh via Selenium Chromium", "WRN")
            try:
                driver.execute_cdp_cmd(
                    "Page.addScriptToEvaluateOnNewDocument",
                    {"source": "Object.defineProperty(navigator,"
                               "'webdriver',{get:()=>undefined});"})
            except Exception:
                pass
            try:
                driver.set_page_load_timeout(45)
            except Exception:
                pass
            def _nav(_url):
                try:
                    driver.get(_url)
                except Exception:
                    pass
                time.sleep(1)
                try:
                    _cur = driver.current_url or ""
                except Exception:
                    _cur = ""
                if "gamerlee.com" not in _cur:
                    try:
                        driver.execute_script(
                            "(function(){location.href=" +
                            json.dumps(_url) + ";return 'nav';})()")
                    except Exception:
                        pass
                    time.sleep(2)

            if True:
                # Alur lengkap semua driver browser: inject cookie sesi
                # (kecuali cf lama) -> home -> login bila perlu -> target.
                # Jangan inject cf terminal yang expired; itu membuat
                # challenge WebView menggantung.
                try:
                    for _c in getattr(self.sess.cookies, "jar",
                                      self.sess.cookies):
                        if _c.name == "cf_clearance":
                            continue
                        try:
                            driver.set_cookie(
                                _c.name, _c.value,
                                url="https://gamerlee.com/")
                        except Exception:
                            pass
                    try:
                        driver.override_js_function(
                            "window.open=function(){return null};")
                    except Exception:
                        pass
                    _nav("https://gamerlee.com/")
                except Exception:
                    pass
                for _ in range(30):
                    time.sleep(2)
                    try:
                        _src_h = (driver.page_source or "").lower()
                    except Exception:
                        _src_h = ""
                    if "just a moment" not in _src_h and _src_h:
                        break
                try:
                    _src_h = (driver.page_source or "").lower()
                except Exception:
                    _src_h = ""
                if "fp_email" in _src_h and "logout" not in _src_h:
                    _js_home = ("(function(){var e=document.querySelector("
                                "'input[name=\"fp_email\"],input[name=\"wallet\"],"
                                "input[type=\"email\"]');if(!e)return 'no_email';"
                                "e.focus();e.value=" + json.dumps(self.email) + ";"
                                "e.dispatchEvent(new Event('input',{bubbles:true}));"
                                "e.dispatchEvent(new Event('change',{bubbles:true}));"
                                "var f=e.form;if(!f)return 'no_form';"
                                "var b=f.querySelector('button[type=\"submit\"],"
                                "input[type=\"submit\"],button');"
                                "if(b){b.click();return 'clicked';}"
                                "if(f.requestSubmit){f.requestSubmit();"
                                "return 'requestSubmit';}f.submit();"
                                "return 'submitted';})()")
                    _log("gamerlee: browser belum login — inject JS "
                         "login email di home", "WRN")
                    try:
                        _r = driver.execute_script(_js_home)
                        _log(f"gamerlee: login inject home -> "
                             f"{str(_r)[:80]}", "WRN")
                    except Exception as _e:
                        _log(f"gamerlee: login inject home gagal "
                             f"{str(_e)[:100]}", "WRN")
                    time.sleep(3)
            else:
                try:
                    driver.get("https://gamerlee.com/arena/referrals")
                except Exception:
                    pass
            for c in getattr(self.sess.cookies, "jar", self.sess.cookies):
                if c.name == "cf_clearance":
                    continue
                try:
                    if hasattr(driver, "set_cookie"):
                        driver.set_cookie(c.name, c.value,
                                          url="https://gamerlee.com/")
                    else:
                        driver.add_cookie({
                            "name": c.name, "value": c.value,
                            "domain": ".gamerlee.com", "path": "/"})
                except Exception:
                    pass
            _nav(url)
            ok = False
            if _is_seledroid:
                # Jangan restart/reload sesi saat CF berjalan: biarkan
                # challenge di WebView yang sama selesai sendiri.
                _deadline = time.time() + 360
                _empty = 0
                _polls = 0
                while time.time() < _deadline:
                    time.sleep(2)
                    _polls += 1
                    try:
                        src = driver.page_source or ""
                        title = driver.title or ""
                    except Exception:
                        src, title = "", ""
                    low = (src + " " + title).lower()
                    if "just a moment" not in low and \
                            ("rwform" in low or "faucet ltc" in low):
                        ok = True
                        break
                    if not title.strip() and not src.strip():
                        _empty += 1
                    else:
                        _empty = 0
                    if _empty >= 3:
                        _log("gamerlee: halaman Seledroid kosong — "
                             "reload sekali", "WRN")
                        try:
                            _nav(url)
                        except Exception:
                            pass
                        _empty = 0
                    elif _polls % 15 == 0:
                        _log(f"gamerlee: CF masih berjalan di Seledroid — "
                             f"tunggu sesi sama (poll {_polls})", "WRN")
            else:
                _max_tries = 6
                for _attempt in range(_max_tries):
                    for _ in range(5):
                        time.sleep(2)
                        try:
                            src = driver.page_source or ""
                            title = driver.title or ""
                        except Exception:
                            src, title = "", ""
                        low = (src + " " + title).lower()
                        if "just a moment" not in low and \
                                ("rwform" in low or "faucet ltc" in low):
                            ok = True
                            break
                    if ok:
                        break
                    _log(f"gamerlee: CF belum lolos — refresh sesi sama "
                         f"(try {_attempt + 2}/{_max_tries + 1})", "WRN")
                    try:
                        _nav(url)
                    except Exception:
                        pass
            if not ok:
                _log("gamerlee: Selenium/Seledroid belum lolos CF", "WRN")
                return False
            # Lolos CF tapi belum login? Inject JS login email, muat ulang
            # halaman, baru export cookie sesi yang sudah login.
            try:
                _gc0 = driver.get_cookies()
                _names0 = []
                if isinstance(_gc0, str):
                    _names0 = [p.strip().split("=", 1)[0]
                               for p in _gc0.split(";") if "=" in p]
                elif _gc0:
                    for _c in _gc0:
                        _names0.append(_c.get("name", "")
                                       if isinstance(_c, dict) else "")
                _src0 = (driver.page_source or "").lower()
                if "gl_acc" not in _names0 and "rwform" not in _src0:
                    _log("gamerlee: Seledroid lolos CF tapi belum login — "
                         "inject JS login email", "WRN")
                    _js = ("(function(){var e=document.querySelector("
                           "'input[name=\"fp_email\"],input[name=\"wallet\"],"
                           "input[type=\"email\"]');if(!e)return 'no_email';"
                           "e.focus();e.value=" + json.dumps(self.email) + ";"
                           "e.dispatchEvent(new Event('input',{bubbles:true}));"
                           "e.dispatchEvent(new Event('change',{bubbles:true}));"
                           "var f=e.form;if(!f)return 'no_form';"
                           "var b=f.querySelector('button[type=\"submit\"],"
                           "input[type=\"submit\"],button');"
                           "if(b){b.click();return 'clicked';}"
                           "if(f.requestSubmit){f.requestSubmit();"
                           "return 'requestSubmit';}f.submit();"
                           "return 'submitted';})()")
                    try:
                        _r = driver.execute_script(_js)
                        _log(f"gamerlee: login inject -> {str(_r)[:80]}",
                             "WRN")
                    except Exception as _e:
                        _log(f"gamerlee: login inject gagal "
                             f"{str(_e)[:100]}", "WRN")
                    time.sleep(3)
                    try:
                        _nav(url)
                    except Exception:
                        pass
                    for _ in range(5):
                        time.sleep(2)
                        try:
                            _src1 = (driver.page_source or "").lower()
                        except Exception:
                            _src1 = ""
                        if "rwform" in _src1 or \
                                "faucet ltc" in _src1:
                            break
            except Exception:
                pass
            if _is_seledroid:
                # Pasang penangkap fetch lalu picu ag/open persis seperti
                # ag.js; hasilnya dipakai sebagai bukti fetch lengkap sesi.
                try:
                    _cap_js = (
                        "(function(){window.__cap=[];"
                        "var of=window.fetch;"
                        "window.fetch=function(){try{window.__cap.push("
                        "{u:String(arguments[0]),"
                        "m:(arguments[1]&&arguments[1].method)||'GET'});}"
                        "catch(e){}return of.apply(this,arguments);};"
                        "var x=new XMLHttpRequest();"
                        "x.open('POST','/ag/open',false);"
                        "x.setRequestHeader('X-Ag-Req','1');"
                        "var fd=new FormData();fd.append('zone','claim');"
                        "fd.append('p','1');"
                        "try{x.send(fd);}catch(e){"
                        "return JSON.stringify({err:String(e)});}"
                        "return JSON.stringify({status:x.status,"
                        "resp:(x.responseText||'').slice(0,500),"
                        "hdrs:x.getAllResponseHeaders(),cap:window.__cap});"
                        "})()")
                    _cap_r = driver.execute_script(_cap_js)
                    self._last_fetch_capture = _cap_r
                    _log(f"gamerlee: fetch capture -> "
                         f"{str(_cap_r)[:200]}", "WRN")
                except Exception as _e:
                    _log(f"gamerlee: fetch capture gagal "
                         f"{str(_e)[:100]}", "WRN")
            changed = False
            _exported = {}
            try:
                _gc = driver.get_cookies()
            except TypeError:
                _gc = driver.get_cookies(url="https://gamerlee.com/")
            if isinstance(_gc, str):
                for _part in _gc.split(";"):
                    if "=" in _part:
                        _k, _v = _part.strip().split("=", 1)
                        # Seledroid bisa mengembalikan cf_clearance ganda
                        # (lama + baru); yang baru cenderung lebih panjang.
                        if _k == "cf_clearance" and _k in _exported and \
                                len(_v) <= len(_exported[_k]):
                            continue
                        _exported[_k] = _v
            elif isinstance(_gc, dict):
                _exported = dict(_gc)
            elif _gc:
                for _c in _gc:
                    if isinstance(_c, dict) and _c.get("name"):
                        _exported[_c["name"]] = _c.get("value", "")
            for _k in ("cf_clearance", "gl_sid", "gl_c", "gl_acc",
                       "cf_chl_rc_ni"):
                if _k in _exported:
                    self.sess.cookies.set(_k, _exported[_k],
                                          domain=".gamerlee.com")
                    changed = True
            if changed:
                # Adopsi UA browser yang lolos CF agar transfer cookie cocok
                # fingerprint-nya (mis. Seledroid Chrome157 -> chrome150).
                try:
                    _exp_ua = getattr(driver, "user_agent", None) or \
                        driver.execute_script("return navigator.userAgent")
                except Exception:
                    _exp_ua = None
                if _exp_ua:
                    self.sess.headers["User-Agent"] = _exp_ua
                    _m = re.search(r"Chrome/(\d+)\.([0-9.]+)", _exp_ua)
                    if _m:
                        _major = int(_m.group(1))
                        self.sess.headers["sec-ch-ua-full-version"] = \
                            f'"{_m.group(1)}.{_m.group(2)}"'
                        if _major >= 150:
                            self._impersonate_override = "chrome150"
                        elif _major >= 142:
                            self._impersonate_override = "chrome142"
                        elif _major >= 136:
                            self._impersonate_override = "chrome136"
                        elif _major >= 131:
                            self._impersonate_override = "chrome131"
                self._save_session()
                try:
                    _jar = {}
                    for _c in getattr(self.sess.cookies, "jar",
                                      self.sess.cookies):
                        if _c.name == "cf_clearance" and \
                                _c.name in _jar and \
                                len(_c.value) <= len(_jar[_c.name]):
                            continue
                        _jar[_c.name] = _c.value
                    _cap_path = f"{WORKDIR}/seledroid_fetch_capture.json"
                    with open(_cap_path, "w") as _f:
                        json.dump({
                            "ua": self.sess.headers.get("User-Agent", UA),
                            "imp": self._impersonate_override or
                            CF_IMPERSONATE,
                            "cookies": _jar,
                            "fetch_result": getattr(
                                self, "_last_fetch_capture", None),
                        }, _f, indent=1)
                    os.chmod(_cap_path, 0o600)
                except Exception:
                    pass
                _log("gamerlee: Selenium/Seledroid refresh OK — "
                     "cookie digabung ke sesi", "INF")
            return changed
        except Exception as e:
            _log(f"gamerlee: Selenium/Seledroid refresh gagal "
                 f"{str(e)[:100]}", "WRN")
            return False
        finally:
            if driver is not None:
                try:
                    if hasattr(driver, "set_proxy"):
                        driver.set_proxy("", 0)
                except Exception:
                    pass
                try:
                    driver.quit()
                except Exception:
                    try:
                        driver.close()
                    except Exception:
                        pass
            if _acquired:
                try:
                    os.remove(_lock_path)
                except Exception:
                    pass

    def _playwright_cf_refresh(self):
        """Refresh CF via Playwright di Proot Ubuntu (profile persisten).

        Script fp/playwright_cf_refresh.py hanya menyimpan sesi bila
        trial curl-nya lolos; di sini cukup cek marker SAVED_SESSION.
        """
        if getattr(self, "_proxy_url", None):
            _log("gamerlee: Playwright fallback dilewati (worker "
                 "proxy)", "WRN")
            return False
        try:
            import subprocess
            r = subprocess.run(
                ["proot-distro", "login", "ubuntu", "--", "python3",
                 f"{HOME}/fp/playwright_cf_refresh.py"],
                timeout=300, capture_output=True, text=True)
            out = (r.stdout or "") + (r.stderr or "")
            for ln in out.splitlines()[-6:]:
                if any(k in ln for k in ("PLAYWRIGHT_PLAY_PASS",
                                         "SAVED_SESSION",
                                         "login inject")):
                    _log(f"gamerlee playwright: {ln[:160]}", "WRN")
            if "SAVED_SESSION" in out:
                _log("gamerlee: Playwright CF refresh OK", "INF")
                return True
            _log(f"gamerlee: Playwright CF refresh gagal "
                 f"rc={r.returncode}", "WRN")
            return False
        except Exception as e:
            _log(f"gamerlee: Playwright CF refresh error "
                 f"{str(e)[:100]}", "WRN")
            return False

    def _request(self, method, url, **kwargs):
        """Request dengan retry 10s pada sesi yang sama + fallback cloudscraper."""
        self._load_cookies()
        last = None
        for attempt in range(1, CF_MAX_TRIES + 1):
            try:
                _kw = dict(kwargs)
                if self._impersonate_override and \
                        "impersonate" not in _kw:
                    _kw["impersonate"] = self._impersonate_override
                r = self.sess.request(method, url, **_kw)
            except Exception as e:
                last = e
                r = None
            if r is not None and not _cf_blocked(r):
                return r
            if r is not None:
                _log(f"gamerlee: CF block {r.status_code} {url.split('?')[0]} "
                     f"(try {attempt}/{CF_MAX_TRIES})", "WRN")
            else:
                _log(f"gamerlee: request error {url.split('?')[0]} "
                     f"(try {attempt}/{CF_MAX_TRIES})", "WRN")
            if r is not None and _cf_managed(r):
                # Managed challenge tidak bisa diselesaikan cloudscraper.
                # Beri jeda 10s agar user bisa menaruh cf_clearance segar.
                _log("gamerlee: CF managed challenge — cloudscraper tidak bisa; "
                     "butuh cf_clearance segar dari browser", "ALERT")
                if attempt == 1:
                    time.sleep(CF_RETRY_DELAY)
                    old_sig = self._cookie_sig
                    self._load_cookies(force=True)
                    if self._cookie_sig != old_sig:
                        continue
                    # Fallback Selenium/Seledroid Android sekali per cookie set.
                    if method.upper() == "GET" and \
                            self._sel_try_sig != self._cookie_sig and \
                            "gamerlee.com" in url:
                        self._sel_try_sig = self._cookie_sig
                        if self._local_browser_cf_refresh(url):
                            continue
                        if self._selenium_cf_refresh(url, prefer_local=True):
                            continue
                    # Fallback terakhir: Playwright Proot Ubuntu, sekali
                    # per set cookie. Script-nya menyimpan sesi hanya bila
                    # trial curl-nya lolos.
                    if method.upper() == "GET" and \
                            self._pw_try_sig != self._cookie_sig and \
                            "gamerlee.com" in url:
                        self._pw_try_sig = self._cookie_sig
                        if self._playwright_cf_refresh():
                            self._load_cookies(force=True)
                            continue
                return r
            # cloudscraper hanya untuk GET halaman; POST /ag tetap pakai sesi cffi.
            # Cukup sekali per set cookie agar tidak menambah pressure ke CF.
            if method.upper() == "GET" and attempt == 1 \
                    and self._cs_try_sig != self._cookie_sig:
                self._cs_try_sig = self._cookie_sig
                csr = self._cloudscraper_get(url, kwargs.get("timeout", 40))
                if csr is not None and not _cf_blocked(csr):
                    _log("gamerlee: cloudscraper refresh OK", "INF")
                    self._save_session()
                    return csr
            if attempt < CF_MAX_TRIES:
                _log(f"gamerlee: refresh sesi sama dalam {CF_RETRY_DELAY}s", "WRN")
                time.sleep(CF_RETRY_DELAY)
                # user bisa drop cf_clearance segar ke file saat jeda ini
                self._load_cookies(force=True)
        if isinstance(last, Exception):
            raise last
        return r

    def _persist_px(self):
        try:
            from ltcscrapper_flow import _PX_LOCK
            with _PX_LOCK:
                p = f"{HOME}/fp/px_totals.json"
                try:
                    allx = json.load(open(p))
                except Exception:
                    allx = {}
                allx[self.key] = self.px
                json.dump(allx, open(p, "w"))
        except Exception:
            pass

    def _save_session(self):
        try:
            cks = {c.name: c.value for c in self.sess.cookies.jar
                   if c.name != "cf_chl_rc_ni"}
            if not cks:
                return
            ua = self.sess.headers.get("User-Agent", UA)
            imp = self._impersonate_override or CF_IMPERSONATE
            with open(f"{WORKDIR}/gamerlee_session.txt", "w") as f:
                f.write(f"UA={ua}\n")
                f.write(f"imp={imp}\n")
                if getattr(self, "_proxy_url", None):
                    f.write(f"proxy={self._proxy_url}\n")
                for k, v in cks.items():
                    f.write(f"{k}={v}\n")
            os.chmod(f"{WORKDIR}/gamerlee_session.txt", 0o600)
            # Auth JSON ikut diperbarui agar reload tidak mengembalikan
            # cf_clearance lama setelah refresh yang berhasil.
            with open(GAMERLEE_AUTH_JSON, "w") as f:
                json.dump({"ua": ua, "cookies": cks, "imp": imp,
                           "proxy": getattr(self, "_proxy_url", None),
                           "saved_at": int(time.time())}, f, indent=1)
            os.chmod(GAMERLEE_AUTH_JSON, 0o600)
        except Exception:
            pass

    def _ag_post(self, path, fields):
        """POST multipart ke /ag/<path> persis ag.js post() (zone + X-Ag-Req)."""
        bnd = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
        parts = [f'--{bnd}\r\nContent-Disposition: form-data; name="zone"\r\n\r\nclaim\r\n']
        for k, v in fields.items():
            parts.append(f'--{bnd}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n')
        parts.append(f"--{bnd}--\r\n")
        body = "".join(parts).encode()
        return self._request(
            "POST", f"https://gamerlee.com/ag/{path}", data=body,
            headers={"X-Ag-Req": "1",
                     "Content-Type": f"multipart/form-data; boundary={bnd}",
                     "sec-fetch-dest": "empty",
                     "sec-fetch-mode": "cors",
                     "sec-fetch-site": "same-origin",
                     "priority": "u=1, i"}, timeout=40)

    def _save_template(self, ag, raw):
        """Simpan puzzle yang hanya di-load (tanpa submit) ke bank template."""
        try:
            gid = ag.get("gid") or ""
            if not gid:
                return
            bank = f"{HOME}/fp/puzzle_bank"
            os.makedirs(bank, exist_ok=True)
            img_path = f"{bank}/{gid}.jpg"
            json_path = f"{bank}/{gid}.json"
            is_new = not os.path.exists(img_path)
            if is_new:
                with open(img_path, "wb") as f:
                    f.write(raw)
            if not os.path.exists(json_path):
                meta = dict(ag)
                meta["_saved"] = int(time.time())
                meta["_source"] = "loaded_no_submit"
                meta["_result"] = "loaded"
                with open(json_path, "w") as f:
                    json.dump(meta, f, indent=1)
            if is_new:
                with open(f"{bank}/manifest.jsonl", "a") as f:
                    f.write(json.dumps({
                        "gid": gid, "key": ag.get("key"),
                        "title": ag.get("title"), "sub": ag.get("sub"),
                        "need": ag.get("need"), "mode": ag.get("mode"),
                        "exp": ag.get("exp"), "ts": int(time.time()),
                    }, separators=(",", ":")) + "\n")
                _log(f"gamerlee: template SAVED {gid[:10]} "
                     f"key={ag.get('key')!r}")
        except Exception as e:
            _log(f"gamerlee: simpan template gagal {str(e)[:90]}", "WRN")

    def _to_bw(self, img):
        """Konversi BW dinamis (sama persis dengan build_bw_dataset.py):
        stretch persentil 2-98 + gain kontras menuju std 60 (0.7-1.8)
        + CLAHE bila std masih < 45. Dipakai inferensi YOLO v5 BW."""
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lo, hi = np.percentile(g, 2), np.percentile(g, 98)
        if hi - lo < 30:
            hi = lo + 30
        g = np.clip((g.astype(np.float32) - float(lo)) * 255.0 /
                    (float(hi) - float(lo)), 0, 255)
        mean = float(g.mean())
        std = float(g.std())
        if std > 1:
            gain = min(1.8, max(0.7, 60.0 / std))
            g = np.clip((g - mean) * gain + mean, 0, 255)
        if float(g.std()) < 45:
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            g = clahe.apply(g.astype(np.uint8)).astype(np.float32)
        return cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8),
                            cv2.COLOR_GRAY2BGR)

    def _yolo_detections(self, img):
        """Deteksi YOLO v1 (ONNX) sebagai pendukung; gagal -> [] (fallback kontur)."""
        if _ort is None or self._yolo_failed:
            return []
        try:
            if self._yolo_sess is None:
                if not os.path.exists(YOLO_ONNX_PATH):
                    self._yolo_failed = True
                    return []
                opts = _ort.SessionOptions()
                opts.log_severity_level = 3
                self._yolo_sess = _ort.InferenceSession(
                    YOLO_ONNX_PATH, sess_options=opts,
                    providers=["CPUExecutionProvider"])
            H, W = img.shape[:2]
            if YOLO_BW_MODE:
                img = self._to_bw(img)
            _shape = self._yolo_sess.get_inputs()[0].shape
            S = int(_shape[2]) if len(_shape) >= 3 and \
                isinstance(_shape[2], int) else YOLO_IMGSZ
            scale = min(S / W, S / H)
            nw, nh = int(round(W * scale)), int(round(H * scale))
            px, py = (S - nw) // 2, (S - nh) // 2
            canvas = np.full((S, S, 3), 114, np.uint8)
            canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh))
            x = np.transpose(canvas, (2, 0, 1))[None].astype(np.float32) / 255.0
            inp = self._yolo_sess.get_inputs()[0].name
            pred = self._yolo_sess.run(None, {inp: x})[0][0].T
            cand = {0: [], 1: [], 2: []}
            for row in pred:
                cx, cy, w, h = [float(v) for v in row[:4]]
                sc = row[4:]
                cls = int(np.argmax(sc))
                conf = float(sc[cls])
                if conf < (0.10 if cls in (3, 4) else YOLO_CONF):
                    continue
                bx = ((cx - w / 2) - px) / scale
                by = ((cy - h / 2) - py) / scale
                cand.setdefault(cls, []).append(
                    ([float(bx), float(by), float(w / scale), float(h / scale)],
                     conf))
            dets = []
            for cls, items in cand.items():
                if not items:
                    continue
                _ct = 0.10 if cls in (3, 4) else YOLO_CONF
                idx = cv2.dnn.NMSBoxes([b for b, _s in items],
                                       [s for _b, s in items],
                                       _ct, 0.45)
                flat = np.array(idx).flatten().tolist() if len(idx) else []
                for i in flat:
                    b, s = items[int(i)]
                    dets.append({"cls": int(cls), "conf": float(s),
                                 "box": [round(float(v), 1) for v in b]})
            return dets
        except Exception as e:
            self._yolo_failed = True
            _log(f"gamerlee: YOLO v1 gagal ({str(e)[:80]}) — fallback kontur",
                 "WRN")
            return []

    def _detect_picks(self, ag, img):
        """Deteksi pilihan puzzle dari gambar (tanpa submit). Dipakai solver + analyzer template."""
        need = int(ag.get("need") or 1)
        H, W = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 90, 60]), np.array([180, 255, 255]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
        mons = []
        for i in range(1, n):
            a = int(stats[i, cv2.CC_STAT_AREA])
            if a < 1200:
                continue
            x, y, w, hh = [int(v) for v in stats[i, :4]]
            pad = 28
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(W, x + w + pad), min(H, y + hh + pad)
            crop = img[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]
            body = (lab[y0:y1, x0:x1] == i).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(body, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            filled = np.zeros_like(body)
            if cnts:
                cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)],
                                 -1, 255, -1)
            chsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            # sklera putih di DALAM badan -> wajah (mata): faceY & slope pasangan mata
            white = cv2.inRange(chsv, np.array([0, 0, 185]),
                                np.array([180, 70, 255]))
            white = cv2.bitwise_and(white, filled)
            nn, ll, st, ct = cv2.connectedComponentsWithStats(white, 8)
            scl = []
            for j in range(1, nn):
                a2 = int(st[j, cv2.CC_STAT_AREA])
                ww, hh2 = int(st[j, 2]), int(st[j, 3])
                if a2 < 30 or a2 > 0.3 * ch * cw or ww < 5 or hh2 < 5:
                    continue
                if not (0.4 <= ww / max(hh2, 1) <= 2.4):
                    continue
                scl.append((float(ct[j][0]) / cw, float(ct[j][1]) / ch,
                              float(ct[j][1]), a2))
            faceY = None
            slope = None
            if scl:
                top = sorted(scl, key=lambda e: -e[3])[:2]
                _ys = np.where((filled > 0).any(axis=1))[0]
                _r05 = float(np.percentile(_ys, 5)) if len(_ys) else 0.0
                _r95 = (float(np.percentile(_ys, 95)) if len(_ys)
                        else float(ch))
                faceY = ((sum(e[2] for e in top) / len(top)) - _r05) / \
                    max(_r95 - _r05, 1.0)
                if len(top) == 2 and top[0][3] <= 4 * max(top[1][3], 1):
                    dx = abs(top[0][0] - top[1][0])
                    dy = abs(top[0][1] - top[1][1])
                    slope = dy / max(dx, 0.02)
            # sayap: piksel putih di luar badan (zona samping), versi lama
            # yang terbukti lebih baik daripada komponen non-border.
            _dil = cv2.dilate(body, np.ones((15, 15), np.uint8))
            _outside = cv2.bitwise_and(_dil, cv2.bitwise_not(body))
            _side = cv2.bitwise_and(white, _outside)
            _band = _side[int(ch * 0.15):int(ch * 0.85), :]
            wing = float((_band > 0).sum()) / max(1, int((body > 0).sum()))
            # stripe: energi periodik profil baris grayscale di dalam badan.
            _gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
            _rows = []
            for _r in range(ch):
                _sel = filled[_r] > 0
                if _sel.sum() > 8:
                    _rows.append(float(_gray[_r][_sel].mean()))
            stripe_score = 0.0
            if len(_rows) >= 24:
                _prof = np.asarray(_rows, dtype=np.float32)
                _prof = _prof - _prof.mean()
                _spec = np.abs(np.fft.rfft(
                    _prof * np.hanning(len(_prof)))) ** 2
                _freqs = np.fft.rfftfreq(len(_prof), d=1.0)
                _bp = _spec[(_freqs >= 1 / 28) & (_freqs <= 1 / 4)].sum()
                stripe_score = float(_bp / max(_spec.sum(), 1e-9))
            # head-item: saturasi + keragaman hue di pita atas badan.
            _top_h = max(1, int(ch * 0.18))
            _top_mask = filled[:_top_h] > 0
            head_item_score = 0.0
            if _top_mask.sum() > 50:
                _hues = chsv[:_top_h][:, :, 0][_top_mask].astype(np.float32)
                _sats = chsv[:_top_h][:, :, 1][_top_mask].astype(np.float32)
                head_item_score = float(
                    (_sats > 80).mean() * (_hues.std() / 90.0))
            mons.append({
                "area": a, "cx": int(cent[i][0]), "cy": int(cent[i][1]),
                "faceY": faceY, "slope": slope, "aspect": w / max(hh, 1),
                "wing": round(float(wing), 4),
                "stripe": round(float(stripe_score), 4),
                "head_item": round(float(head_item_score), 4),
                "bbox": (x, y, w, hh),
            })
        if len(mons) < need:
            _log(f"gamerlee: puzzle monster={len(mons)} < need={need} — skip", "WRN")
            return None
        text_all = (str(ag.get("title", "")) + " " + str(ag.get("key", "")) +
                    " " + str(ag.get("sub", ""))).lower()
        key_all = (str(ag.get("title", "")) + " " +
                   str(ag.get("key", ""))).lower()

        def _has(*words, src=None):
            t = text_all if src is None else src
            return any(w_ in t for w_ in words)

        picked = None
        kind = "?"
        margin = 0.0
        thresh = 0.05
        byname = lambda idxs: [mons[k] for k in idxs]  # noqa: E731
        if _has("biggest", "largest", "smallest", "tiny", "huge", "giant",
                "mini") or ("big" in text_all and "small" in text_all):
            kind = "size"
            order_area = sorted(range(len(mons)), key=lambda k: -mons[k]["area"])
            areas = [mons[k]["area"] for k in order_area]
            if _has("biggest", "largest") and _has("smallest", "tiny", "mini"):
                picked = byname([order_area[0], order_area[-1]])[:need] \
                    if need == 2 else byname([order_area[0]])
                margin = min(areas[0] / max(areas[1], 1),
                             areas[-2] / max(areas[-1], 1))
                thresh = 1.08
            elif _has("smallest", "tiny", "mini"):
                idx = order_area[::-1][:need]
                picked = byname(idx)
                margin = (areas[-need - 1] / max(areas[-need], 1)
                          if len(areas) > need else 9)
                thresh = 1.08
            else:  # biggest saja / big+small umum
                if "small" in text_all and need == 2:
                    picked = byname([order_area[0], order_area[-1]])
                    margin = min(areas[0] / max(areas[1], 1),
                                 areas[-2] / max(areas[-1], 1))
                else:
                    picked = byname(order_area[:need])
                    margin = (areas[need - 1] / max(areas[need], 1)
                              if len(areas) > need else 9)
                thresh = 1.08
        elif _has("side", "lying", "laying", "tilt", "rotat", "diagonal",
                  src=key_all) and not _has("upside", src=key_all):
            kind = "tilted"
            for m in mons:
                m["_tilt"] = (m["slope"] if m["slope"] is not None else 0.0) \
                    + max(0.0, m["aspect"] - 1.0) * 2.0
            idx = sorted(range(len(mons)), key=lambda k: -mons[k]["_tilt"])
            picked = byname(idx[:need])
            margin = (mons[idx[need - 1]]["_tilt"] - mons[idx[need]]["_tilt"]
                      if len(idx) > need else 9)
            thresh = 0.8
        elif _has("upside", "invert", "on their head", src=key_all) or \
                _has("upside", "invert"):
            kind = "upside-down"
            idx = sorted(range(len(mons)),
                         key=lambda k: -(mons[k]["faceY"] or 0.5))
            picked = byname(idx[:need])
            margin = ((mons[idx[need - 1]]["faceY"] or 0.5) -
                      (mons[idx[need]]["faceY"] or 0.5)
                      if len(idx) > need else 9)
            thresh = 0.08
        elif "stripe" in text_all:
            kind = "stripes"
            idx = sorted(range(len(mons)), key=lambda k: -mons[k]["stripe"])
            picked = byname(idx[:need])
            margin = (mons[idx[need - 1]]["stripe"] -
                      mons[idx[need]]["stripe"]
                      if len(idx) > need else 9)
            thresh = 0.03
        elif "wing" in text_all:
            if "no wing" in text_all or "without wing" in text_all or \
                    "wingless" in text_all:
                kind = "no-wings"
                idx = sorted(range(len(mons)), key=lambda k: mons[k]["wing"])
                margin = (mons[idx[need]]["wing"] - mons[idx[need - 1]]["wing"]
                          if len(idx) > need else 9)
            else:
                kind = "with-wings"
                idx = sorted(range(len(mons)), key=lambda k: -mons[k]["wing"])
                margin = (mons[idx[need - 1]]["wing"] - mons[idx[need]]["wing"]
                          if len(idx) > need else 9)
            picked = byname(idx[:need])
            thresh = 0.05
        else:
            # generik: 2 yang paling menyimpang dari kebanyakan
            # (deviasi faceY + ukuran + kemiringan dari median)
            kind = "outlier"

            def _med(vals):
                s = sorted(vals)
                return s[len(s) // 2] if s else 0.0

            feats = []
            for m in mons:
                feats.append((
                    m["faceY"] if m["faceY"] is not None else 0.5,
                    float(np.log(m["area"])),
                    min(m["slope"] or 0.0, 3.0),
                ))
            med = [_med([f[j] for f in feats]) for j in range(3)]
            rng = [(max(f[j] for f in feats) - min(f[j] for f in feats)) or 1.0
                   for j in range(3)]
            devs = []
            for k, f in enumerate(feats):
                devs.append(sum(abs(f[j] - med[j]) / rng[j] for j in range(3)))
            idx = sorted(range(len(mons)), key=lambda k: -devs[k])
            picked = byname(idx[:need])
            margin = (devs[idx[need - 1]] - devs[idx[need]]
                      if len(idx) > need else 9)
            thresh = 99.0  # generik: selalu manual (anti-penalti)
        sel = [[round(m["cx"] / W, 4), round(m["cy"] / H, 4)] for m in picked]
        _log(f"gamerlee puzzle: kind={kind} need={need} "
             f"picked={[(m['cx'], m['cy']) for m in picked]} margin={margin:.3f} "
             f"(thresh={thresh})")
        yolo_dets = self._yolo_detections(img)
        yolo_mon = [d for d in yolo_dets if d["cls"] == 0]
        yolo_matched = 0
        for m in picked:
            pxn, pyn = m["cx"] / W, m["cy"] / H
            for d in yolo_mon:
                bx, by, bw, bh = d["box"]
                if (bx / W <= pxn <= (bx + bw) / W and
                        by / H <= pyn <= (by + bh) / H):
                    yolo_matched += 1
                    break
        return {"kind": kind, "picked": picked, "sel": sel,
                "margin": float(margin), "thresh": float(thresh),
                "need": need, "W": W, "H": H,
                "yolo_monsters": len(yolo_mon),
                "yolo_matched": yolo_matched}

    def _headitem_score(self, img, box):
        """Skor head-item kontur per box (metode _detect_picks):
        saturasi + keragaman hue di pita atas badan terisi."""
        H, W = img.shape[:2]
        x, y, w, h = [int(v) for v in box]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 - x0 < 10 or y1 - y0 < 10:
            return 0.0
        crop = img[y0:y1, x0:x1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 90, 60]),
                           np.array([180, 255, 255]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((7, 7), np.uint8))
        n, lab, stats, _c = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1:
            return 0.0
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        body = (lab == i).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(body, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(body)
        if cnts:
            cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)],
                             -1, 255, -1)
        top_h = max(1, int(crop.shape[0] * 0.18))
        top_mask = filled[:top_h] > 0
        if top_mask.sum() <= 50:
            return 0.0
        hues = hsv[:top_h][:, :, 0][top_mask].astype(np.float32)
        sats = hsv[:top_h][:, :, 1][top_mask].astype(np.float32)
        return float((sats > 80).mean() * (hues.std() / 90.0))

    def _fft_stripe_score(self, img, box):
        """Skor stripe FFT per box monster, metode sama dengan kontur
        _detect_picks (mask jenuh + contour terisi terbesar) agar skala
        skor sebanding dengan kalibrasi bank/thresh lama."""
        H, W = img.shape[:2]
        x, y, w, h = [int(v) for v in box]
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 - x0 < 10 or y1 - y0 < 10:
            return 0.0
        crop = img[y0:y1, x0:x1]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 90, 60]),
                           np.array([180, 255, 255]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((7, 7), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1:
            return 0.0
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        body = (lab == i).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(body, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(body)
        if cnts:
            cv2.drawContours(filled, [max(cnts, key=cv2.contourArea)],
                             -1, 255, -1)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
        rows = []
        for r in range(filled.shape[0]):
            sel = filled[r] > 0
            if sel.sum() > 8:
                rows.append(float(gray[r][sel].mean()))
        if len(rows) < 24:
            return 0.0
        prof = np.asarray(rows, dtype=np.float32)
        prof = prof - prof.mean()
        spec = np.abs(np.fft.rfft(prof * np.hanning(len(prof)))) ** 2
        freqs = np.fft.rfftfreq(len(prof), d=1.0)
        bp = spec[(freqs >= 1 / 28) & (freqs <= 1 / 4)].sum()
        return float(bp / max(spec.sum(), 1e-9))

    def _refine_centroids(self, img, mons, picked):
        """Koreksi koordinat pilihan ke centroid kontur badan monster.

        Pilihan tile TIDAK diubah; hanya titik kliknya yang digeser
        dari pusat box YOLO ke centroid komponen kontur terdekat
        (dalam toleransi 0.12 ternormalisasi). Monster tanpa pasangan
        kontur mempertahankan pusat box-nya. Mengembalikan jumlah
        titik yang ter-refine.
        """
        H, W = img.shape[:2]
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array([0, 90, 60]),
                           np.array([180, 255, 255]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((7, 7), np.uint8))
        n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
        cons = []
        for i in range(1, n):
            if int(stats[i, cv2.CC_STAT_AREA]) < 1200:
                continue
            cons.append((float(cent[i][0]) / W, float(cent[i][1]) / H))
        if not cons:
            return 0
        used = set()
        n_ref = 0
        for m in picked:
            px, py = m.get("cx_n"), m.get("cy_n")
            if px is None:
                continue
            best, bj = 1e9, None
            for j, (cx, cy) in enumerate(cons):
                if j in used:
                    continue
                d = ((px - cx) ** 2 + (py - cy) ** 2) ** 0.5
                if d < best:
                    best, bj = d, j
            if bj is not None and best <= 0.12:
                used.add(bj)
                m["cx_n"], m["cy_n"] = cons[bj]
                n_ref += 1
        return n_ref

    def _detect_picks_yolo(self, ag, img):
        """Deteksi UTTAMA dari YOLO v2 saja (tanpa logika kontur JPG).

        Monster diambil dari box YOLO class monster; orientasi dari posisi
        mata/head di dalam box. Key tanpa class YOLO yang relevan
        (stripes/nothing/wing/outlier) -> None agar caller refresh/harvest.
        """
        need = int(ag.get("need") or 1)
        H, W = img.shape[:2]
        dets = self._yolo_detections(img)
        mons = []
        eyes_all = [d for d in dets if d["cls"] == 1]
        heads_all = [d for d in dets if d["cls"] == 2]
        striped_all = [d for d in dets if d["cls"] == 5]
        wing_all = [d for d in dets if d["cls"] == 3]
        headitem_all = [d for d in dets if d["cls"] == 4]
        for d in dets:
            if d["cls"] != 0:
                continue
            x, y, w, h = [float(v) for v in d["box"]]
            cx, cy = x + w / 2, y + h / 2
            eyes = []
            for e in eyes_all:
                ex, ey, ew, eh = [float(v) for v in e["box"]]
                ecx, ecy = ex + ew / 2, ey + eh / 2
                if (x - 0.15 * w <= ecx <= x + 1.15 * w and
                        y - 0.15 * h <= ecy <= y + 1.15 * h):
                    eyes.append({"cx": ecx, "cy": ecy, "conf": e["conf"]})
            heads = []
            for hd in heads_all:
                hx, hy, hw, hh = [float(v) for v in hd["box"]]
                hcx, hcy = hx + hw / 2, hy + hh / 2
                if (x - 0.15 * w <= hcx <= x + 1.15 * w and
                        y - 0.15 * h <= hcy <= y + 1.15 * h):
                    heads.append({"cx": hcx, "cy": hcy, "conf": hd["conf"]})
            faceY = None
            slope = None
            if eyes:
                faceY = (sum(e["cy"] for e in eyes) / len(eyes) - y) / \
                    max(h, 1.0)
                if len(eyes) >= 2:
                    top = sorted(eyes, key=lambda e: -e["conf"])[:2]
                    dxn = abs(top[0]["cx"] - top[1]["cx"]) / W
                    dyn = abs(top[0]["cy"] - top[1]["cy"]) / H
                    slope = dyn / max(dxn, 0.02)
            elif heads:
                faceY = (sum(e["cy"] for e in heads) / len(heads) - y) / \
                    max(h, 1.0)
            striped_conf = 0.0
            for sd in striped_all:
                sx, sy, sw, sh = [float(v) for v in sd["box"]]
                scx, scy = sx + sw / 2, sy + sh / 2
                if (x - 0.15 * w <= scx <= x + 1.15 * w and
                        y - 0.15 * h <= scy <= y + 1.15 * h):
                    striped_conf = max(striped_conf, float(sd["conf"]))
            wing_conf = 0.0
            for wd in wing_all:
                sx, sy, sw, sh = [float(v) for v in wd["box"]]
                scx, scy = sx + sw / 2, sy + sh / 2
                if (x - 0.15 * w <= scx <= x + 1.15 * w and
                        y - 0.15 * h <= scy <= y + 1.15 * h):
                    wing_conf = max(wing_conf, float(wd["conf"]))
            headitem_conf = 0.0
            for hd in headitem_all:
                sx, sy, sw, sh = [float(v) for v in hd["box"]]
                scx, scy = sx + sw / 2, sy + sh / 2
                if (x - 0.15 * w <= scx <= x + 1.15 * w and
                        y - 0.15 * h <= scy <= y + 1.15 * h):
                    headitem_conf = max(headitem_conf, float(hd["conf"]))
            mons.append({
                "area": w * h, "cx": int(cx), "cy": int(cy),
                "cx_n": cx / W, "cy_n": cy / H,
                "faceY": faceY, "slope": slope,
                "aspect": w / max(h, 1.0), "box": [x, y, w, h],
                "striped_conf": striped_conf,
                "wing_conf": wing_conf,
                "headitem_conf": headitem_conf,
            })
        if len(mons) < need:
            _log(f"gamerlee: YOLO monster={len(mons)} < need={need}", "WRN")
            return None
        text_all = (str(ag.get("title", "")) + " " + str(ag.get("key", "")) +
                    " " + str(ag.get("sub", ""))).lower()
        key_all = (str(ag.get("title", "")) + " " +
                   str(ag.get("key", ""))).lower()

        def _has(*words, src=None):
            t = text_all if src is None else src
            return any(w_ in t for w_ in words)

        picked = None
        kind = "?"
        margin = 0.0
        thresh = 0.05
        byname = lambda idxs: [mons[k] for k in idxs]  # noqa: E731
        if _has("biggest", "largest", "smallest", "tiny", "huge", "giant",
                "mini") or ("big" in text_all and "small" in text_all):
            kind = "size"
            order_area = sorted(range(len(mons)),
                                key=lambda k: -mons[k]["area"])
            areas = [mons[k]["area"] for k in order_area]
            if _has("biggest", "largest") and _has("smallest", "tiny", "mini"):
                picked = byname([order_area[0], order_area[-1]])[:need] \
                    if need == 2 else byname([order_area[0]])
                margin = min(areas[0] / max(areas[1], 1),
                             areas[-2] / max(areas[-1], 1)) \
                    if len(areas) > 1 else 9
            elif _has("smallest", "tiny", "mini"):
                picked = byname(order_area[::-1][:need])
                margin = (areas[-need - 1] / max(areas[-need], 1)
                          if len(areas) > need else 9)
            else:
                if "small" in text_all and need == 2:
                    picked = byname([order_area[0], order_area[-1]])
                    margin = min(areas[0] / max(areas[1], 1),
                                 areas[-2] / max(areas[-1], 1)) \
                        if len(areas) > 1 else 9
                else:
                    picked = byname(order_area[:need])
                    margin = (areas[need - 1] / max(areas[need], 1)
                              if len(areas) > need else 9)
            thresh = 1.20
        elif _has("side", "lying", "laying", "tilt", "rotat", "diagonal",
                  src=key_all) and not _has("upside", src=key_all):
            kind = "tilted"
            for m in mons:
                m["_tilt"] = (m["slope"] if m["slope"] is not None else 0.0) \
                    + max(0.0, m["aspect"] - 1.0) * 2.0
            idx = sorted(range(len(mons)), key=lambda k: -mons[k]["_tilt"])
            picked = byname(idx[:need])
            margin = (mons[idx[need - 1]]["_tilt"] - mons[idx[need]]["_tilt"]
                      if len(idx) > need else 9)
            thresh = 0.8
        elif _has("upside", "invert", "on their head", src=key_all) or \
                _has("upside", "invert"):
            kind = "upside-down"
            idx = sorted(range(len(mons)),
                         key=lambda k: -(mons[k]["faceY"] or 0.5))
            picked = byname(idx[:need])
            margin = ((mons[idx[need - 1]]["faceY"] or 0.5) -
                      (mons[idx[need]]["faceY"] or 0.5)
                      if len(idx) > need else 9)
            thresh = 0.08
        elif "stripe" in text_all:
            kind = "stripes"
            # Skor stripe FFT langsung per box monster. Kelas
            # striped_monster YOLO recall-nya ambruk (label inkonsisten
            # antar-puzzle), jadi tidak dipakai untuk keputusan.
            _scores = [self._fft_stripe_score(img, m["box"])
                       for m in mons]
            idx = sorted(range(len(mons)), key=lambda k: -_scores[k])
            picked = byname(idx[:need])
            if len(idx) > need:
                margin = _scores[idx[need - 1]] - _scores[idx[need]]
            else:
                margin = _scores[idx[need - 1]]
            thresh = 0.03
        elif "nothing on the head" in key_all or "nothing on" in key_all:
            if not headitem_all:
                _log("gamerlee: YOLO head_item belum ada — refresh/harvest",
                     "WRN")
                return None
            kind = "no-head-item"
            idx = sorted(range(len(mons)),
                         key=lambda k: mons[k].get("headitem_conf", 0.0))
            picked = byname(idx[:need])
            if len(idx) > need:
                margin = (mons[idx[need]].get("headitem_conf", 0.0) -
                          mons[idx[need - 1]].get("headitem_conf", 0.0))
            else:
                margin = 0.5
            # Veto kontur dicabut 11/12: v8 ranking head_item terbukti
            # 97.4% di holdout val (37/38) vs kontur definisi lama yang
            # sering tidak sepakat. Pengaman tersisa = margin>=thresh.
            # Kalibrasi v10 (val294): @0.11 presisi 0.99 cov 0.82.
            pass
            thresh = 0.11
        elif "head" in key_all:
            if not headitem_all:
                _log("gamerlee: YOLO head_item belum ada — refresh/harvest",
                     "WRN")
                return None
            kind = "head-most"
            idx = sorted(range(len(mons)),
                         key=lambda k: -mons[k].get("headitem_conf", 0.0))
            if sum(1 for k in idx[:need]
                   if mons[k].get("headitem_conf", 0.0) >= 0.25) < need:
                return None
            picked = byname(idx[:need])
            if len(idx) > need:
                margin = (mons[idx[need - 1]].get("headitem_conf", 0.0) -
                          mons[idx[need]].get("headitem_conf", 0.0))
            else:
                margin = mons[idx[need - 1]].get("headitem_conf", 0.0)
            thresh = 0.10
        elif "wing" in text_all:
            if not wing_all:
                _log("gamerlee: YOLO wing belum ada — refresh/harvest",
                     "WRN")
                return None
            if "no wing" in text_all or "without wing" in text_all or \
                    "wingless" in text_all:
                kind = "no-wings"
                _tmpl_ok = False
                try:
                    _lib = _load_template_lib_nowings()
                except Exception:
                    _lib = None
                if _lib is not None:
                    _X, _y = _lib
                    _hog = cv2.HOGDescriptor((64, 128), (16, 16), (8, 8),
                                             (8, 8), 9)
                    _tw, _th = W // 4, H // 2
                    _scores = []
                    for _m in mons:
                        _col = min(3, max(0, int(_m["cx"] / max(_tw, 1))))
                        _row = 1 if _m["cy"] >= _th else 0
                        _crop = img[_row*_th:(_row+1)*_th,
                                    _col*_tw:(_col+1)*_tw]
                        _g = cv2.resize(
                            cv2.cvtColor(_crop, cv2.COLOR_BGR2GRAY),
                            (64, 128))
                        _v = _hog.compute(_g).flatten().astype(np.float32)
                        _n = np.linalg.norm(_v)
                        if _n > 0:
                            _v = _v / _n
                        _sims = _X @ _v
                        _top = np.argpartition(-_sims, 15)[:15]
                        _scores.append(float(_y[_top].mean()))
                    idx = sorted(range(len(mons)), key=lambda k: -_scores[k])
                    picked = byname(idx[:need])
                    margin = (_scores[idx[need - 1]] - _scores[idx[need]]
                              if len(idx) > need else 1.0)
                    # Kalibrasi template (val294): @0.10 presisi 1.00 cov 0.89.
                    thresh = 0.10
                    _tmpl_ok = True
                if not _tmpl_ok:
                    idx = sorted(range(len(mons)),
                                 key=lambda k: mons[k].get("wing_conf", 0.0))
                    picked = byname(idx[:need])
                    if len(idx) > need:
                        margin = (mons[idx[need]].get("wing_conf", 0.0) -
                                  mons[idx[need - 1]].get("wing_conf", 0.0))
                    else:
                        margin = 0.5
                    # Kalibrasi v10 (val294): @0.05 presisi 1.00 cov 0.68.
                    thresh = 0.05
            else:
                kind = "with-wings"
                idx = sorted(range(len(mons)),
                             key=lambda k: -mons[k].get("wing_conf", 0.0))
                if sum(1 for k in idx[:need]
                       if mons[k].get("wing_conf", 0.0) >= 0.25) < need:
                    return None
                picked = byname(idx[:need])
                margin = (mons[idx[need - 1]].get("wing_conf", 0.0) -
                          mons[idx[need]].get("wing_conf", 0.0)) \
                    if len(idx) > need else \
                    mons[idx[need - 1]].get("wing_conf", 0.0)
                thresh = 0.10
        else:
            _log(f"gamerlee: YOLO-only belum punya class untuk "
                 f"key={ag.get('key')!r} — refresh/harvest", "WRN")
            return None
        try:
            _nref = self._refine_centroids(img, mons, picked)
        except Exception:
            _nref = 0
        sel = [[round(m.get("cx_n", m["cx"] / W), 4),
                round(m.get("cy_n", m["cy"] / H), 4)] for m in picked]
        _log(f"gamerlee YOLO: kind={kind} need={need} "
             f"picked={[(m['cx'], m['cy']) for m in picked]} "
             f"refined={_nref} "
             f"margin={margin:.3f} (thresh={thresh})")
        return {"kind": kind, "picked": picked, "sel": sel,
                "margin": float(margin), "thresh": float(thresh),
                "need": need, "W": W, "H": H,
                "yolo_monsters": len(mons), "yolo_matched": len(picked)}

    def _expected_kinds(self, ag):
        text_all = (str(ag.get("title", "")) + " " + str(ag.get("key", "")) +
                    " " + str(ag.get("sub", ""))).lower()
        key_all = (str(ag.get("title", "")) + " " +
                   str(ag.get("key", ""))).lower()

        def _has(*words, src=None):
            t = text_all if src is None else src
            return any(w_ in t for w_ in words)

        if _has("biggest", "largest", "smallest", "tiny", "huge", "giant",
                "mini") or ("big" in text_all and "small" in text_all):
            return {"size"}
        if _has("side", "lying", "laying", "tilt", "rotat", "diagonal",
                src=key_all) and not _has("upside", src=key_all):
            return {"tilted"}
        if _has("upside", "invert", "on their head", src=key_all) or \
                _has("upside", "invert"):
            return {"upside-down"}
        if "stripe" in text_all:
            return {"stripes"}
        if "wing" in text_all:
            if "no wing" in text_all or "without wing" in text_all or \
                    "wingless" in text_all:
                return {"no-wings"}
            return {"with-wings"}
        if "head" in key_all:
            return {"no-head-item"} if "nothing" in key_all else \
                {"head-most"}
        return {"outlier"}

    def _template_lookup(self, ag, kind):
        bank = f"{HOME}/fp/puzzle_bank"
        key = ag.get("key") or ""
        gid = ag.get("gid") or ""
        path = f"{bank}/analysis.jsonl"
        try:
            mt = os.path.getmtime(path)
        except Exception:
            mt = None
        if getattr(self, "_tmpl_cache_mtime", None) != mt:
            all_rows = []
            try:
                for ln in open(path):
                    try:
                        all_rows.append(json.loads(ln))
                    except Exception:
                        continue
            except FileNotFoundError:
                pass
            self._tmpl_cache_rows = all_rows
            self._tmpl_cache_mtime = mt
        rows = [r for r in getattr(self, "_tmpl_cache_rows", [])
                if r.get("gid") != gid and r.get("key") == key]
        same = [r for r in rows if r.get("kind") == kind]
        margins = sorted(float(r["margin"]) for r in same
                         if isinstance(r.get("margin"), (int, float)))
        median = margins[len(margins) // 2] if margins else None
        return {"same_key": len(rows), "same_kind": len(same),
                "agreement": (len(same) / len(rows) if rows else 0.0),
                "median_margin": median,
                "expected_match": kind in self._expected_kinds(ag)}

    def _template_confident(self, ag, kind, margin, thresh, advice=None):
        if advice is None:
            advice = self._template_lookup(ag, kind)
        if float(thresh) >= 90:
            med = advice.get("median_margin")
            thresh_ok = med is not None and float(margin) >= 0.8 * float(med)
            min_same = 3
        else:
            thresh_ok = float(margin) >= float(thresh)
            min_same = TEMPLATE_MIN_SAME_KEY
        ok = bool(kind in TEMPLATE_AUTO_KINDS and
                  advice.get("expected_match") and
                  advice.get("same_kind", 0) >= min_same and
                  advice.get("agreement", 0) >= 0.5 and thresh_ok)
        return ok, advice, thresh_ok

    def _record_template_analysis(self, ag, kind, sel, margin, thresh,
                                  confident=False, yolo=None):
        try:
            gid = ag.get("gid") or ""
            if not gid:
                return
            bank = f"{HOME}/fp/puzzle_bank"
            os.makedirs(bank, exist_ok=True)
            row = {"gid": gid, "key": ag.get("key"),
                   "title": ag.get("title"), "sub": ag.get("sub"),
                   "need": ag.get("need"), "kind": kind, "sel": sel,
                   "margin": float(margin), "thresh": float(thresh),
                   "confident": bool(confident),
                   "yolo": yolo or {},
                   "expected": sorted(self._expected_kinds(ag)),
                   "ts": int(time.time())}
            apath = f"{bank}/analysis.jsonl"
            existing = set()
            if os.path.exists(apath):
                for ln in open(apath):
                    try:
                        existing.add(json.loads(ln).get("gid"))
                    except Exception:
                        pass
            if gid not in existing:
                with open(apath, "a") as f:
                    f.write(json.dumps(row, separators=(",", ":")) + "\n")
            jpath = f"{bank}/{gid}.json"
            data = {}
            if os.path.exists(jpath):
                try:
                    data = json.load(open(jpath))
                except Exception:
                    data = {}
            for kk in ("gid", "key", "title", "sub", "need", "mode", "exp",
                       "pen", "wrong"):
                if ag.get(kk) is not None:
                    data[kk] = ag.get(kk)
            data["gid"] = gid
            data.setdefault("_source", "loaded_no_submit")
            data.setdefault("_result", "loaded")
            data["analysis"] = {"kind": kind, "sel": sel,
                                "margin": float(margin),
                                "thresh": float(thresh),
                                "confident": bool(confident),
                                "yolo": yolo or {},
                                "expected": row["expected"],
                                "ts": row["ts"]}
            with open(jpath, "w") as f:
                json.dump(data, f, indent=1)
        except Exception as e:
            _log(f"gamerlee: catat analisis template gagal {str(e)[:90]}", "WRN")

    def _solve_puzzle(self, ag, t_puzzle=None):
        """Selesaikan puzzle tap: orientasi (terbalik/miring) & ukuran
        (paling besar/paling kecil). Bukan warna. Ragu -> manual pending."""
        if t_puzzle is None:
            t_puzzle = time.time()
        mode = ag.get("mode") or "tap"
        if mode != "tap":
            _log(f"gamerlee: puzzle mode={mode} belum didukung — skip", "WRN")
            return False
        if ag.get("ord"):
            _log("gamerlee: puzzle ordered — skip (anti-penalti)", "WRN")
            return False
        need = int(ag.get("need") or 1)
        pic_url = ag.get("pic") or ""
        if not pic_url:
            return False
        # PoW dimulai lebih awal, paralel dengan download + deteksi gambar.
        pow_s = str((ag.get("pow") or {}).get("s") or "")
        pow_b = int((ag.get("pow") or {}).get("b") or 0)
        pow_result = {}

        def _mine():
            t0 = time.time()
            try:
                n = mine_pow(f"{pow_s}/{ag.get('gid', '')}/", pow_b) if pow_b else 0
                pow_result["nonce"] = n
                pow_result["ms"] = int((time.time() - t0) * 1000)
            except Exception as e:  # pragma: no cover
                pow_result["error"] = str(e)[:90]

        miner = threading.Thread(target=_mine, daemon=True)
        miner.start()
        _cache = getattr(self, "_solve_cache", None)
        if _cache is None:
            _cache = {}
            self._solve_cache = _cache
        _gid_c = ag.get("gid", "")
        if _gid_c in _cache:
            det = _cache[_gid_c]
        else:
            try:
                raw = self._request("GET", urljoin("https://gamerlee.com/", pic_url),
                                    timeout=30).content
                # badge tidak dipakai untuk validasi solve; lewati agar hemat TTL
            except Exception as e:
                _log(f"gamerlee: puzzle pic gagal {str(e)[:90]}", "WRN")
                return False
            self._save_template(ag, raw)
            img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                return False
            det = self._detect_picks_yolo(ag, img) if YOLO_ONLY_MODE \
                else self._detect_picks(ag, img)
            if det is not None:
                if len(_cache) >= 128:
                    _cache.pop(next(iter(_cache)))
                _cache[_gid_c] = det
        if det is not None:
            W, H = det["W"], det["H"]
        else:
            W, H = img.shape[1], img.shape[0]
        manual_sel = None
        if det is None:
            _log("gamerlee: deteksi YOLO gagal (monster < need) — "
                 "fallback manual, bukan refresh gate", "WRN")
            if not MANUAL_GATE:
                return "refresh"
            manual_sel = self._wait_manual_answer(ag, raw, suggested=[],
                                                  wait_s=None)
            if manual_sel is None:
                return "manual_timeout"
            kind = "manual"
            sel = manual_sel
            margin = 0.0
            thresh = 0.0
            eff_thresh = 0.0
            advice = {}
            template_ok = False
            thresh_ok = False
            yolo_info = {"monsters": 0, "matched": 0}
            yolo_ok = False
        else:
            kind = det["kind"]
            sel = det["sel"]
            margin = det["margin"]
            thresh = det["thresh"]
            W = det["W"]
            H = det["H"]
            advice = self._template_lookup(ag, kind)
            if YOLO_ONLY_MODE:
                # Full YOLO: template/margin hanya dicatat, keputusan dari
                # matched YOLO + kind yang didukung geometri box/mata.
                # Thresh adaptif dari median bank (same_kind >= 10):
                # thresh absolut lama bisa lebih tinggi dari margin
                # tipikal (mis. upside-down), membuat template_ok
                # hampir selalu False padahal YOLO yakin.
                eff_thresh = float(thresh)
                _med = advice.get("median_margin")
                if _med is not None and \
                        advice.get("same_kind", 0) >= 10:
                    eff_thresh = max(0.5 * float(thresh),
                                     min(float(thresh),
                                         0.8 * float(_med)))
                thresh_ok = float(margin) >= eff_thresh
                # Gate margin WAJIB: submit percaya-YOLO tanpa margin
                # terbukti wrong (stripes FFT & no-wings margin 0).
                template_ok = bool(thresh_ok and
                                   kind in TEMPLATE_AUTO_KINDS)
            else:
                template_ok, advice, thresh_ok = self._template_confident(
                    ag, kind, margin, thresh, advice)
            yolo_info = {"monsters": det.get("yolo_monsters", 0),
                         "matched": det.get("yolo_matched", 0)}
            if YOLO_ONLY_MODE:
                yolo_ok = (yolo_info["monsters"] >= need and
                           yolo_info["matched"] >= need)
            else:
                yolo_ok = (yolo_info["monsters"] == 0 or
                           yolo_info["matched"] >= need)
            _arc_pts, _arc_src = self._archive_answer(ag, det, raw)
            if _arc_pts is not None:
                sel = _arc_pts
                template_ok = True
                thresh_ok = True
                yolo_ok = True
                _log(f"gamerlee: arsip gid cocok ({_arc_src}) — "
                     f"pakai titik arsip", "INF")
        # Guard ranker: hanya mengubah izin submit, bukan titik tap.
        guard_info = None
        if det is not None and RANKER_GUARD_ACTIVE:
            guard_info = _ranker_guard(ag, det, img)
            if guard_info:
                _log(f"gamerlee: RANKER GUARD mode={RANKER_GUARD_MODE} "
                     f"decision={guard_info.get('decision')} "
                     f"auto={guard_info.get('auto_boxes')} "
                     f"rank={guard_info.get('ranker_boxes')} "
                     f"conf={guard_info.get('ranker_conf')} "
                     f"margin={guard_info.get('auto_margin')} "
                     f"reason={guard_info.get('reason')}", "INF")
                if kind == "tilted":
                    # LYING: buka hanya jika auto+ranker sepakat dan margin
                    # auto cukup. Jika tidak, tetap harvest seperti biasa.
                    # PENGECUALIAN: arsip terverifikasi/hybrid yang sudah
                    # cocok TIDAK boleh diveto guard — dua sinyal
                    # independen itu lebih kuat dari ranker saja.
                    if _arc_pts is not None:
                        pass
                    elif guard_info.get("decision") == "guarded_submit":
                        template_ok = True
                        thresh_ok = True
                    else:
                        template_ok = False
                elif kind == "upside-down" and RANKER_GUARD_MODE in (
                        "lying_upside", "full"):
                    # UPSIDE: veto hanya pada margin auto rendah + ranker
                    # tidak setuju. Sebaliknya keep_auto (margin cukup
                    # atau ranker setuju) membuka izin walau margin
                    # auto di bawah eff_thresh: akurasi picks v5bw vs
                    # jawaban emas upside 33/33, margin live memang
                    # kecil secara sistematis.
                    if guard_info.get("decision") == "skip":
                        template_ok = False
                    elif guard_info.get("decision") == "keep_auto":
                        template_ok = True
        if det is not None:
            self._record_template_analysis(
                ag, kind, sel, margin, thresh,
                template_ok and yolo_ok, yolo_info)
            _record_guard_live(ag, det, guard_info, template_ok, yolo_ok)
        _log(f"gamerlee: template advice key={ag.get('key')!r} "
             f"same_key={advice.get('same_key')} "
             f"same_kind={advice.get('same_kind')} "
             f"median={advice.get('median_margin')} "
             f"eff={eff_thresh:.3f} thresh_ok={thresh_ok} "
             f"template_ok={template_ok} "
             f"yolo={yolo_info} yolo_ok={yolo_ok}")
        if template_ok and (AUTO_SOLVE or TEMPLATE_AUTO_SOLVE) and yolo_ok:
            pass  # template + YOLO yakin: submit di bawah
        elif manual_sel is not None:
            # Jawaban manual sudah diterima di fallback deteksi di atas.
            kind = kind + "+manual"
        else:
            if not MANUAL_GATE:
                # Mode auto: belum yakin -> cek jawaban manual yang sudah
                # ada sesaat, lalu refresh/harvest puzzle berikutnya.
                manual = self._wait_manual_answer(ag, raw, suggested=sel,
                                                  wait_s=0)
                if manual is None:
                    _log("gamerlee: auto belum yakin — refresh/harvest "
                         "puzzle berikutnya", "WRN")
                    return "refresh"
                sel = manual
                kind = kind + "+manual"
            else:
                # Mode manual: tunggu jawaban sampai dekat expiry. Timeout
                # harus menghentikan siklus, bukan membuka gate pengganti.
                manual = self._wait_manual_answer(ag, raw, suggested=sel,
                                                  wait_s=None)
                if manual is None:
                    _log("gamerlee: tidak ada jawaban manual — STOP siklus "
                         "(tidak buka gate baru)", "WRN")
                    return "manual_timeout"
                sel = manual
                kind = kind + "+manual"
        # Telemetri harus konsisten dengan waktu nyata: tap tidak boleh
        # berada di masa depan. Browser memakai T0 saat puzzle ditampilkan.
        exp_s = int(ag.get("exp") or 0)
        deadline = t_puzzle + max(5.0, exp_s - 2.0)
        # Submit di 2.8s terbukti wrong meski picks benar; tunggu seperti
        # manusia: sekitar 62% masa puzzle, tidak mepet deadline.
        if exp_s:
            target_done = t_puzzle + min(max(12.0, exp_s * 0.62),
                                         max(5.0, exp_s - 6.0))
        else:
            target_done = t_puzzle + 12.0
        now = time.time()
        if now < target_done:
            time.sleep(target_done - now)
        now = time.time()
        if exp_s and now >= deadline:
            _log(f"gamerlee: puzzle hampir kedaluwarsa "
                 f"({now - t_puzzle:.1f}s/{exp_s}s) — skip submit", "WRN")
            return False
        miner.join(timeout=max(0.5, deadline - time.time()))
        if miner.is_alive():
            _log("gamerlee: puzzle PoW timeout — skip submit", "WRN")
            return False
        if "error" in pow_result:
            _log(f"gamerlee: puzzle PoW error {pow_result['error']}", "WRN")
            return False
        nonce = int(pow_result.get("nonce") or 0)
        pow_ms = int(pow_result.get("ms") or 0)
        elapsed_ms = int((time.time() - t_puzzle) * 1000)
        # Tap terakhir 450-800 ms sebelum request; semua waktu <= elapsed.
        end_tap = max(700, elapsed_ms - random.randint(450, 800))
        step = random.randint(550, 850)
        first_tap = max(250, end_tap - step * (len(sel) - 1))
        disp_w = 320.0
        disp_h = disp_w * H / W
        moves = []
        taps = []
        _mt = 900
        while _mt < first_tap - 1200:
            moves.append([_mt,
                          round(random.uniform(20, disp_w - 20)),
                          round(random.uniform(20, disp_h - 20))])
            _mt += random.randint(1200, 2600)
        for i, (px, py) in enumerate(sel):
            tt = first_tap + i * step
            tx, ty = px * disp_w, py * disp_h
            for back, frac in ((random.randint(90, 180), 0.72),
                               (random.randint(25, 60), 0.92)):
                mt = max(80, tt - back)
                moves.append([mt,
                              round(tx * frac + random.uniform(-10, 10)),
                              round(ty * frac + random.uniform(-10, 10))])
            taps.append([tt, round(px * 1000), round(py * 1000), 1, "touch"])
        last_t = taps[-1][0] if taps else end_tap
        for _ in range(random.randint(1, 3)):
            mt = min(end_tap + 200, last_t + random.randint(120, 260))
            moves.append([mt, round(random.uniform(20, disp_w - 20)),
                          round(random.uniform(20, disp_h - 20))])
        moves.sort(key=lambda m: m[0])
        env = {"wd": 0, "lg": 4, "sw": 393, "sh": 851, "ow": 393, "tp": 5,
               "hc": 8, "dpr": 2.75, "tz": -420,
               "ac": len(moves) + len(taps) + random.randint(2, 8)}
        pw = max(1, pow_ms) if pow_b else 0
        tm = json.dumps({"v": 2, "t": taps, "m": moves, "e": env,
                         "pw": pw}, separators=(",", ":"))
        fields = {"gid": ag.get("gid", ""), "wk": str(nonce), "tm": tm,
                  "sel": json.dumps(sel, separators=(",", ":"))}
        _log(f"gamerlee: SUBMIT gid={ag.get('gid','')[:8]} bits={pow_b} wk={nonce} "
             f"pw={pw} ac={env['ac']} elapsed={elapsed_ms}ms "
             f"moves={len(moves)} taps={taps}", "WRN")
        try:
            r = self._ag_post("solve", fields)
            resp = r.json()
        except Exception as e:
            _log(f"gamerlee: solve post gagal {str(e)[:100]}", "WRN")
            return False
        _log(f"gamerlee: solve resp={str(resp)[:220]}")
        try:
            import os as _os
            _tdir = f"{HOME}/fp/puzzle_templates"
            _os.makedirs(_tdir, exist_ok=True)
            _picp = f"{_tdir}/{ag.get('gid', 'x')}.jpg"
            open(_picp, "wb").write(raw)
            with open(f"{_tdir}/dataset.jsonl", "a") as _f:
                _f.write(json.dumps({
                    "gid": ag.get("gid"), "title": ag.get("title"),
                    "key": ag.get("key"), "sub": ag.get("sub"),
                    "mode": mode, "need": need, "sel": sel, "kind": kind,
                    "result": resp.get("s"), "pen": resp.get("pen"),
                    "pic": _picp, "ts": int(time.time())}) + "\n")
        except Exception:
            pass
        if resp.get("s") == "ok":
            return True
        _log(f"gamerlee: SOLVE BUKAN ok resp={str(resp)[:220]} pen="
             f"{resp.get('pen')} — stop, JANGAN buka gate baru", "ALERT")
        return "wrong"

    def _wait_manual_answer(self, ag, raw, suggested=None, wait_s=None):
        """Tulis job puzzle ke dua antrean manual, lalu tunggu jawaban.

        Antrean:
          - fp/puzzle_pending.json  <- helper lama / user
          - fp/ag_api_pending.json  <- helper API
        Jawaban diterima dari fp/puzzle_answer.json atau
        fp/ag_api_answer.json dengan gid yang sama.
        Return daftar titik, atau None saat timeout. Caller harus
        menghentikan siklus saat None; jangan membuka gate baru.
        """
        gid = ag.get("gid", "")
        need = int(ag.get("need") or 1)
        t0 = time.time()
        try:
            pic_path = f"{WORKDIR}/puzzle_pic_{gid}.jpg"
            open(pic_path, "wb").write(raw)
            job = {"gid": gid, "mode": ag.get("mode"), "need": need,
                   "ord": ag.get("ord"), "title": ag.get("title"),
                   "key": ag.get("key"), "sub": ag.get("sub"),
                   "pic": pic_path, "badge": ag.get("badge"),
                   "needle": ag.get("needle"), "exp": ag.get("exp"),
                   "suggested": suggested, "t0": t0,
                   "opened_at": int(t0), "ts": t0}
            json.dump(job, open(f"{WORKDIR}/puzzle_pending.json", "w"))
            # Helper API memakai nama file ini; tulis job yang sama.
            json.dump(job, open(f"{WORKDIR}/ag_api_pending.json", "w"))
            _log(f"gamerlee: PUZZLE MENUNGGU INPUT gid={gid} "
                 f"title={ag.get('title')!r} key={ag.get('key')!r} "
                 f"need={need} -> fp/puzzle_pending.json + "
                 f"fp/ag_api_pending.json", "ALERT")
        except Exception as e:
            _log(f"gamerlee: tulis pending gagal {str(e)[:100]}", "WRN")
            return None

        def _read_answer():
            for ap in (f"{WORKDIR}/puzzle_answer.json",
                       f"{WORKDIR}/ag_api_answer.json"):
                try:
                    ans = json.load(open(ap))
                except Exception:
                    continue
                if ans.get("gid") != gid or \
                        not isinstance(ans.get("points"), list) or \
                        len(ans["points"]) != need:
                    continue
                try:
                    return [[round(float(x), 4), round(float(y), 4)]
                            for x, y in ans["points"]]
                except Exception:
                    return None
            return None

        if wait_s == 0:
            return _read_answer()
        _exp = int(ag.get("exp") or 45)
        _wait_total = max(8, min(_exp - 3, 55)) if wait_s is None else wait_s
        deadline = time.time() + _wait_total
        while time.time() < deadline:
            pts = _read_answer()
            if pts is not None:
                _log(f"gamerlee: jawaban manual diterima gid={gid} "
                     f"need={need} pts={pts}", "INF")
                return pts
            time.sleep(1.5)
        _log(f"gamerlee: puzzle manual timeout gid={gid} — STOP siklus, "
             f"tidak buka gate baru", "WRN")
        return None

    def _fetch_open_ag(self):
        """Ambil status gate: prefetch open {} dulu, fallback peek p=1."""
        ag = {}
        for open_fields in ({}, {"p": "1"}):
            r2 = self._ag_post("open", open_fields)
            if _cf_blocked(r2):
                return {"s": "__cf_blocked"}
            try:
                ag = r2.json()
            except Exception:
                ag = {}
            _log(f"ag/open {open_fields} -> {r2.status_code} "
                 f"{str(ag)[:180]}")
            if ag.get("s") in ("puzzle", "passed", "blocked", "wait"):
                break
        if ag.get("s") == "idle":
            rp = self._ag_post("open", {})
            if _cf_blocked(rp):
                return {"s": "__cf_blocked"}
            try:
                ag = rp.json()
            except Exception:
                ag = {}
            _log(f"ag/open (puzzle fetch) -> {rp.status_code} "
                 f"{str(ag)[:180]}")
        return ag

    def _adblock_bypass(self, h):
        """Lolos gate 'Ad blocker detected' murni HTTP, persis JS halaman.

        Ambil C dari HTML (nonce + 3 bait + asyncjs), kumpulkan 3 token,
        panggil abs/ok lalu asyncjs dengan 24-hex token. Server menandai
        sesi gl_sid sebagai bersih; fetch /play/ltc berikutnya berisi form.
        """
        C = parse_C(h)
        if not C:
            _log("gamerlee: adblock C tidak ketemu", "WRN")
            return False
        toks = []
        for entry in C.get("b", []):
            try:
                burl, bname = entry[1], entry[2]
            except Exception:
                continue
            got = ""
            for _try in range(2):
                try:
                    rr = self._request(
                        "GET", burl + "?n=" + C.get("n", "") + "&v=" +
                        bname + "&r=" + rnd10(), timeout=25)
                    mm = re.search(
                        r'window\.' + re.escape(bname) +
                        r'="([a-f0-9]{8})"', rr.text or "")
                    if mm:
                        got = mm.group(1)
                        break
                except Exception:
                    pass
            toks.append(got)
        tk = "".join(toks)
        cc, cv = C.get("c"), C.get("cv")
        if cc and cv:
            try:
                self._request("GET", cc + "?v=" + cv + "&r=" + rnd10(),
                              timeout=25)
            except Exception:
                pass
        q = C.get("q") or []
        if len(q) >= 3 and len(tk) == 24:
            try:
                self._request(
                    "GET", q[1] + "?n=" + C.get("n", "") + "&c=1&k=" +
                    tk + "&v=" + q[2] + "&r=" + rnd10(), timeout=25)
            except Exception:
                pass
        _log(f"gamerlee: adblock bypass tok={toks} tk="
             f"{'ok' if len(tk) == 24 else 'MISSING'}")
        return len(tk) == 24

    def cycle(self):
        """Satu siklus klaim. Return detik tidur sebelum siklus berikut."""
        fm = None
        _relogin_tried = False
        _form_src = None
        h = ""
        base_claims, base_earn = None, "?"
        t_get = time.time()
        for _form_try in range(3):
            t_get = time.time()
            self._load_cookies()  # muat cookie segar (cf_clearance baru)
            r = self._request("GET", "https://gamerlee.com/play/ltc",
                              timeout=40)
            h = r.text or ""
            if r.status_code != 200 or "just a moment" in h.lower():
                if not _relogin_tried and self._browser_cf_clearance():
                    _relogin_tried = True
                    continue
                _log("gamerlee: clearance mati (403) — headless login "
                     "gagal, tunggu siklus berikut", "ALERT")
                return 300
            base_claims, base_earn = claims_info(h)
            tm = re.search(r'id="global-timer"[^>]*data-seconds="(\d+)"',
                           h) or re.search(r'data-seconds="(\d+)"', h)
            timer_s = int(tm.group(1)) if tm else 0
            if timer_s > 0:
                _log(f"gamerlee: timer {timer_s}s — tunggu siklus berikut")
                return min(timer_s, 900) + 5
            fm = re.search(r'<form[^>]*id="rwForm"[^>]*>(.*?)</form>',
                           h, re.S | re.I) or \
                re.search(r'<form[^>]*action="[^"]*/play/ltc/go"[^>]*>'
                          r'(.*?)</form>', h, re.S | re.I)
            _form_src = None
            if fm:
                _form_src = "rwForm" if 'id="rwForm"' in fm.group(0) \
                    else "action/go"
            if not fm:
                if not _relogin_tried and \
                        "Home | Gamerlee.com" in h[:3000]:
                    # Sesi hilang (IP berganti / expired): halaman
                    # faucet me-redirect ke homepage. Relogin via
                    # browser (home -> login -> LTC) sekali per cycle.
                    _relogin_tried = True
                    _log("gamerlee: sesi hilang (homepage) — relogin "
                         "via browser", "WRN")
                    # 1) Login biasa pakai curl dulu (tanpa browser).
                    #    Berhasil -> langsung lanjut, tidak perlu
                    #    Seledroid/worker lokal sama sekali.
                    if self._direct_login():
                        continue
                    if self._headless_login():
                        continue
                    if self._local_browser_cf_refresh(
                            "https://gamerlee.com/play/ltc"):
                        continue
                    if self._selenium_cf_refresh(
                            "https://gamerlee.com/play/ltc",
                            prefer_local=True):
                        continue
                    return 300
                if "refill your faucet" in h.lower() or \
                        ("used all" in h.lower() and
                         "claims" in h.lower()):
                    _log("gamerlee: claim habis — jalankan YouTube "
                         "task untuk refill +50", "ALERT")
                    try:
                        import subprocess as _sp
                        _r = _sp.run(
                            [sys.executable,
                             f"{HOME}/fp/gamerlee_yt_refill.py"],
                            timeout=600, capture_output=True, text=True)
                        _out = (_r.stdout or "") + (_r.stderr or "")
                        for _ln in _out.splitlines()[-4:]:
                            _log(f"gamerlee yt_refill: {_ln[:160]}",
                                 "WRN")
                        if '"refilled": true' in _out:
                            continue
                    except Exception as _e:
                        _log(f"gamerlee yt_refill error "
                             f"{str(_e)[:120]}", "WRN")
                    return 60
                if "ad blocker" in h.lower():
                    _log("gamerlee: adblock gate — bypass bait/asyncjs", "WRN")
                    self._adblock_bypass(h)
                    if _form_try < 2:
                        time.sleep(2 + random.randint(0, 1))
                    continue
                fm = re.search(
                    r'<form[^>]*>(?:(?!</form>).)*'
                    r'(?:name="gate_sel"|name="ag_cp"|name="ag_trap")'
                    r'.*?</form>', h, re.S | re.I)
                if fm:
                    _form_src = "gate-fields"
            if fm:
                break
            _title_m = re.search(r'<title[^>]*>(.*?)</title>', h,
                                 re.S | re.I)
            _title = (_title_m.group(1).strip() if _title_m else "")
            _nforms = len(re.findall(r'<form[^>]*>', h, re.I))
            _snip = text_of(h)[:120].replace("\n", " ")
            _log(f"gamerlee: form tidak ketemu (try {_form_try + 1}/3) "
                 f"title={_title!r} forms={_nforms} snip={_snip!r}", "WRN")
            if _form_try < 2:
                time.sleep(7 + random.randint(0, 2))
        if not fm:
            _log("gamerlee: form tidak ketemu setelah 3 try "
                 "(adblock gate?) — tidur 30s", "WRN")
            return 30
        if _form_src not in (None, "rwForm"):
            _log(f"gamerlee: form claim terdeteksi via {_form_src}", "INF")
        fields = {}
        qval = None
        for tag in re.findall(r"<input[^>]*>", fm.group(1)):
            nm = re.search(r'name="([^"]+)"', tag)
            vm = re.search(r'value="([^"]*)"', tag)
            if nm:
                fields[nm.group(1)] = vm.group(1) if vm else ""
                if "data-ct" in tag:
                    qval = fields[nm.group(1)]
        _m = re.search(r'var N="([^"]+)",A="([^"]+)",B="([^"]+)"', h)
        uwg = (_m.group(1), _m.group(2) + _m.group(3)[::-1] + ".") if _m else None

        # bait + abs/ok + report
        tk = ""
        C = parse_C(h)
        if C:
            toks = []
            for entry in C.get("b", []):
                try:
                    burl, bname = entry[1], entry[2]
                except Exception:
                    continue
                got = ""
                for _try in range(2):
                    try:
                        rr = self._request(
                            "GET", burl + '?n=' + C.get("n", "") + '&v=' + bname +
                            '&r=' + rnd10(), timeout=25)
                        mm = re.search(r'window\.' + re.escape(bname) +
                                       r'="([a-f0-9]{8})"', rr.text or '')
                        if mm:
                            got = mm.group(1)
                            break
                    except Exception:
                        pass
                toks.append(got)
            tk = "".join(toks)
            try:
                cc, cv = C.get("c"), C.get("cv")
                if cc and cv:
                    self._request("GET", cc + '?v=' + cv + '&r=' + rnd10(),
                                  timeout=25)
            except Exception:
                pass
            q = C.get("q") or []
            if len(q) >= 3 and len(tk) == 24:
                try:
                    self._request(
                        "GET", q[1] + '?n=' + C.get("n", "") + '&c=1&k=' + tk +
                        '&v=' + q[2] + '&r=' + rnd10(), timeout=25)
                except Exception:
                    pass
        _log(f"gamerlee: bait tk={'ok' if len(tk) == 24 else 'MISSING'}")

        # Prefetch-first: ag.js memanggil open {} di background (prefetch),
        # bukan selalu p=1 dulu. Peek p=1 bisa lambat ~28s dan memakan TTL.
        ag = self._fetch_open_ag()
        if ag.get("s") == "__cf_blocked":
            _log("gamerlee: clearance challenge di ag/open — tunggu cookie segar",
                 "ALERT")
            return 300
        if ag.get("s") == "wait":
            sec = int(ag.get("sec") or 60)
            _log(f"gamerlee: gate wait {sec}s", "WRN")
            return min(sec + 5, 900)
        if ag.get("s") not in ("puzzle", "passed", "blocked"):
            _log(f"gamerlee: puzzle fetch s={ag.get('s')!r} — tunggu 300s", "WRN")
            return 300
        if ag.get("s") == "passed":
            _log("gamerlee: gate passed tanpa puzzle — langsung submit "
                 "claim dari form", "INF")
        direct_claim = False
        if ag.get("s") == "puzzle":
            solved = False
            _gid_seen = {}
            for _attempt in range(1, TEMPLATE_REFRESH_MAX + 1):
                puzzle_at = time.time()
                res = self._solve_puzzle(ag, t_puzzle=puzzle_at)
                if res in ("manual_timeout", "wrong"):
                    # Timeout manual 30 menit tetap. Wrong: tidur 60s
                    # saja; pen server naik sendiri bila wrong beruntun.
                    _slp = 1800 if res == "manual_timeout" else 60
                    _log(f"gamerlee: {res} — hentikan siklus, "
                         f"tidur {_slp}s", "ALERT")
                    return _slp
                if res == "refresh" or not res:
                    exp_s = int(ag.get("exp") or 45)
                    base_wait = min(10, max(3, exp_s -
                                            int(time.time() - puzzle_at) + 1))
                    wait_s = max(3, base_wait + random.randint(-2, 3))
                    _g_now = ag.get("gid", "")
                    _first_seen = _gid_seen.setdefault(_g_now, time.time())
                    _remain = 40 - (time.time() - _first_seen)
                    if _remain > wait_s:
                        wait_s = min(45, int(_remain))
                    _log(f"gamerlee: refresh puzzle baru dalam {wait_s}s "
                         f"(attempt {_attempt}/{TEMPLATE_REFRESH_MAX})",
                         "WRN")
                    time.sleep(wait_s)
                    ag = self._fetch_open_ag()
                    if ag.get("s") == "__cf_blocked":
                        _log("gamerlee: clearance challenge di ag/open — "
                             "tunggu cookie segar", "ALERT")
                        return 300
                    if ag.get("s") == "wait":
                        return min(int(ag.get("sec") or 60) + 5, 900)
                    if ag.get("s") == "puzzle":
                        continue
                    break
                if not res:
                    return 600
                solved = True
                r2 = self._ag_post("open", {"p": "1"})
                try:
                    ag = r2.json()
                except Exception:
                    ag = {}
                _log(f"ag/open pasca-solve -> {r2.status_code} "
                     f"{r2.text[:200]}")
                if ag.get("s") == "idle" and \
                        int(ag.get("pen") or 0) == 0:
                    _log("gamerlee: pasca-solve idle pen=0 — langsung "
                         "claim dari form tanpa tunggu", "INF")
                    direct_claim = True
                    break
                if ag.get("s") != "passed":
                    _log(f"gamerlee: pasca-solve s={ag.get('s')!r} — "
                         f"tunggu 300s", "WRN")
                    return 300
                break
            if ag.get("s") == "puzzle" and not solved:
                _log("gamerlee: refresh template habis — tunggu siklus berikut",
                     "WRN")
                return 300
        if ag.get("s") == "blocked":
            _log(f"gamerlee: BLOCKED left={ag.get('left')}s pen={ag.get('pen')}", "WRN")
            return min(int(ag.get("left") or 300) + 15, 1800)
        if ag.get("s") != "passed" and not direct_claim:
            _log(f"gamerlee: ag/open s={ag.get('s')!r} — tunggu 120s", "WRN")
            return 120

        bits = int(ag.get("cb") or 0)
        _cd = 7 + random.randint(0, 2)
        _state_f = f"{WORKDIR}/gamerlee_coin_state.json"
        _idx = 0
        try:
            _st = json.load(open(_state_f))
            _idx = int(_st.get("idx", 0))
            if not (0 <= _idx < len(COIN_FALLBACK_ORDER)):
                _idx = 0
        except Exception:
            pass

        def _save_idx(i_):
            try:
                json.dump({"idx": i_,
                           "coin": COIN_FALLBACK_ORDER[i_]},
                          open(_state_f, "w"))
            except Exception:
                pass

        _try_n = 0
        while True:
            _coin = COIN_FALLBACK_ORDER[_idx]
            _url = f"https://gamerlee.com/play/{_coin}"
            self._load_cookies()
            _t_get = time.time()
            _rr = self._request("GET", _url, timeout=40)
            _hh = _rr.text or ""
            if _rr.status_code != 200 or "just a moment" in _hh.lower():
                _log(f"gamerlee: coin={_coin} GET gagal "
                     f"status={_rr.status_code} — siklus berikut", "WRN")
                return 300
            _base_c, _base_e = claims_info(_hh)
            _fm2 = re.search(
                r'<form[^>]*id="rwForm"[^>]*>(.*?)</form>', _hh,
                re.S | re.I) or re.search(
                rf'<form[^>]*action="[^"]*/play/{_coin}/go"[^>]*>'
                r'(.*?)</form>', _hh, re.S | re.I)
            if not _fm2:
                _log(f"gamerlee: coin={_coin} form tidak ada "
                     f"(tank/refill?) — siklus berikut", "WRN")
                return 300
            self._adblock_bypass(_hh)
            _fields = {}
            _qval = None
            for _tag in re.findall(r"<input[^>]*>", _fm2.group(1)):
                _nm = re.search(r'name="([^"]+)"', _tag)
                _vm = re.search(r'value="([^"]*)"', _tag)
                if _nm:
                    _fields[_nm.group(1)] = _vm.group(1) if _vm else ""
                    if "data-ct" in _tag:
                        _qval = _fields[_nm.group(1)]
            _m2 = re.search(r'var N="([^"]+)",A="([^"]+)",B="([^"]+)"',
                            _hh)
            _uwg = (_m2.group(1),
                    _m2.group(2) + _m2.group(3)[::-1] + ".") if _m2 \
                else None
            _nonce = mine_pow(f"ag/{_qval}/", bits) if _qval else 0
            _data = dict(_fields)
            _data["dv"] = make_dv()
            _data["gate_sel"] = "agate"
            _data["ag_trap"] = ""
            _data["ag_cp"] = str(_nonce)
            if _uwg:
                _data[_uwg[0]] = _uwg[1]
            _min_elapsed = 15 + random.randint(0, 2)
            _elapsed = time.time() - _t_get
            if _elapsed < _min_elapsed:
                time.sleep(_min_elapsed - _elapsed)
            _r3 = self._request(
                "POST", f"{_url}/go", data=_data, timeout=40,
                headers={"sec-fetch-dest": "document",
                         "sec-fetch-mode": "navigate",
                         "sec-fetch-site": "same-origin",
                         "Referer": _url})
            _h3 = _r3.text or ""
            _t3 = text_of(_h3)
            _blob0 = _h3 + " " + _t3
            _low0 = _blob0.lower()
            if "has been send" in _low0 or "has been sent" in _low0:
                _h4 = ""
                _new_c, _new_e = None, "?"
                _blob = _blob0
            else:
                _r4 = self._request("GET", _url, timeout=40)
                _h4 = _r4.text or ""
                _t4 = text_of(_h4)
                _new_c, _new_e = claims_info(_h4)
                _blob = _blob0 + " " + _h4 + " " + _t4
            self._save_session()
            self._persist_px()
            _low = _blob.lower()
            _toasts = re.findall(
                r"Toast\.fire\(\s*\{(.{0,900}?)\}\s*\)", _blob, re.S)
            _toast_low = " ".join(_toasts).lower()
            _amtm = re.search(r"([\d.]+\s*[A-Z]{2,6}) has been send",
                              _blob, re.I)
            _has_send = ("has been send" in _low or
                         "has been sent" in _low)
            _credited = bool(_new_c is not None and
                             _base_c is not None and
                             _new_c > _base_c) or _has_send or \
                "icon: 'success'" in _toast_low or \
                'icon: "success"' in _toast_low
            if _credited:
                _save_idx(_idx)
                _log(f"gamerlee: KLAIM OK coin={_coin} "
                     f"claims {_base_c}->{_new_c} "
                     f"amt={_amtm.group(1) if _amtm else '-'} "
                     f"— cooldown {_cd}s", "OK")
                _tm2 = re.search(r'data-seconds="(\d+)"', _h4)
                if _tm2 and int(_tm2.group(1)) > 30:
                    return min(int(_tm2.group(1)), 900) + 5
                return _cd
            _insufficient = ("sufficient" in _toast_low or
                             "does not have sufficient" in _low or
                             "sufficient funds for this transaction"
                             in _low)
            if _insufficient:
                _log(f"gamerlee: klaim tidak credited coin={_coin} "
                     f"(insufficient funds, pool kosong) "
                     f"— pindah coin berikutnya", "WRN")
                _idx += 1
                _try_n = 0
                if _idx >= len(COIN_FALLBACK_ORDER):
                    _idx = 0
                    _save_idx(_idx)
                    _log("gamerlee: semua coin pool kosong "
                         "— reset ke ltc, jeda 60s", "WRN")
                    return 60
                _save_idx(_idx)
                time.sleep(2)
                continue
            _try_n += 1
            _kind = ("try again, saldo ada"
                     if "try again" in _toast_low
                     else "popup tidak dikenal")
            _log(f"gamerlee: klaim tidak credited coin={_coin} "
                 f"({_kind}) — ulangi coin sama ({_try_n}/3)", "WRN")
            if _try_n >= 3:
                return 30
            time.sleep(3 + random.randint(0, 2))


def run_gamerlee_bot(email):
    bot = GamerleeBot(email)
    _log(f"START gamerlee {email}", "INF")
    while True:
        # Pause manual: proses tetap hidup, tapi tidak membuka gate/klaim.
        # Hapus fp/gamerlee_pause saat siap menjawab puzzle.
        if os.path.exists(GAMERLEE_PAUSE):
            _log(f"gamerlee: PAUSED (hapus {GAMERLEE_PAUSE} untuk lanjut)",
                 "INF")
            time.sleep(30)
            continue
        try:
            sleep_s = bot.cycle()
        except KeyboardInterrupt:
            raise
        except Exception as e:
            _log(f"gamerlee cycle error: {e}", "ERR")
            sleep_s = 120
        try:
            bot._persist_px()
        except Exception:
            pass
        time.sleep(max(1, sleep_s))
