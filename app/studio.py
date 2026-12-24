"""
H-Spatial Studio — 내 컴퓨터에서 사진·영상으로 3DGS 만들기 (로컬 전용)

실행하면 프로그램 창이 열립니다(윈도 WebView2 · 맥 WebKit). 처리는 이 컴퓨터 안에서만 — 결과는 '플랫폼에 올리기'를 누를 때만 밖으로 나갑니다.
창 안의 화면은 이 프로그램이 127.0.0.1 에서만 여는 작은 서버가 보여 줌 — 'H-Space에서 보기'(harangdrone.com)도 이 서버로 결과를 읽음.
  python studio.py [--port 8796] [--browser]   (--browser: 창 대신 기본 브라우저로 — 예전 방식)
                   [--no-window]               (서버만, 시험용)
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os

os.environ["ORT_DISABLE_TELEMETRY"] = "1"   # onnxruntime 이 사용 기록을 남기거나 보내지 않게(hd_segment.py 에서도) — 하위 프로세스에도 이어짐
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlencode, urlparse

import browsers
import engines
import extensions
import netcfg
import share
import winguard


SETTINGS = Path.home() / "HSpatialStudio" / "settings.json"


def _os_lang() -> str:
    """운영체제 언어가 한국어면 ko, 아니면 en."""
    try:
        if sys.platform.startswith("win"):
            import ctypes
            return "ko" if (ctypes.windll.kernel32.GetUserDefaultUILanguage() & 0x3FF) == 0x12 else "en"
        if sys.platform == "darwin":
            r = subprocess.run(["defaults", "read", "-g", "AppleLanguages"], capture_output=True, text=True, timeout=5)
            first = next((x.strip(' "(),') for x in r.stdout.split("\n") if x.strip(' "(),')), "")
            return "ko" if first.lower().startswith("ko") else "en"
    except Exception:  # noqa: BLE001
        pass
    import locale
    return "ko" if (locale.getlocale()[0] or os.environ.get("LANG", "")).lower().startswith("ko") else "en"


def save_setting(key: str, value):
    """사용자 폴더 HSpatialStudio/settings.json 의 한 칸(언어 · 최근 결과). 다른 칸은 그대로."""
    try:
        d = json.loads(SETTINGS.read_text(encoding="utf-8")) if SETTINGS.is_file() else {}
        d[key] = value
        SETTINGS.parent.mkdir(parents=True, exist_ok=True)
        SETTINGS.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:  # noqa: BLE001
        print("settings save failed:", e)


def save_lang(code: str):
    """화면에서 고른 언어를 저장(다음 실행에도)."""
    os.environ["HD_LANG"] = code
    save_setting("lang", code)


def _set_lang():
    """언어: --lang · HD_LANG · 화면에서 고른 값(settings.json) · 운영체제 언어 순. 프로그램 안에서 언제든 바꿀 수 있음."""
    for i, a in enumerate(sys.argv):
        if a == "--lang" and i + 1 < len(sys.argv):
            os.environ["HD_LANG"] = sys.argv[i + 1]
    if not os.environ.get("HD_LANG"):
        try:
            code = json.loads(SETTINGS.read_text(encoding="utf-8")).get("lang") if SETTINGS.is_file() else None
        except Exception:  # noqa: BLE001
            code = None
        os.environ["HD_LANG"] = code if code in ("en", "ko") else _os_lang()
    for cand in (Path(__file__).resolve().parent.parent / "recon", Path(__file__).resolve().parent / "recon"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


_set_lang()
import gpu  # noqa: E402
import media  # noqa: E402
from hd_i18n import lang, tr  # noqa: E402
from pipeline import PRESETS, STEPS, Job  # noqa: E402

VERSION = "0.7.2"
UI = engines.app_dir() / "ui"
if not UI.is_dir():
    UI = Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / "ui"

STATE = {"job": None, "result_dir": None, "window": None}

for _s in (sys.stdout, sys.stderr):   # 윈도 콘솔·리디렉션 인코딩에서 한글 출력이 죽지 않게
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass
SHARE = share.Share()          # 결과를 웹으로 넘기는 표 · 열쇠(share.py). 표가 없으면 어떤 웹 페이지도 결과를 못 읽음
TARGETS = {"space": "h_space_url", "spatial": "h_spatial_url", "platform": "platform_url"}


def pick_folder(title: str) -> str | None:
    """운영체제 폴더 고르기 창 (프로그램 창이 있으면 그 창의 대화 상자)."""
    w = STATE.get("window")
    if w is not None:
        try:
            import webview
            r = w.create_file_dialog(webview.FileDialog.FOLDER, directory="")
            return (r[0] if isinstance(r, (list, tuple)) else r) or None
        except Exception:  # noqa: BLE001
            pass
    try:
        if sys.platform == "darwin":
            r = subprocess.run(["osascript", "-e", f'POSIX path of (choose folder with prompt "{title}")'],
                               capture_output=True, text=True, timeout=600)
            return r.stdout.strip() or None
        if engines.IS_WIN:
            ps = ("Add-Type -AssemblyName System.Windows.Forms;"
                  "$f=New-Object System.Windows.Forms.FolderBrowserDialog;"
                  f"$f.Description='{title}';$f.ShowNewFolderButton=$true;"
                  "$w=New-Object System.Windows.Forms.Form;$w.TopMost=$true;"
                  "if($f.ShowDialog($w) -eq 'OK'){[Console]::OutputEncoding=[Text.Encoding]::UTF8;Write-Output $f.SelectedPath}")
            r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", ps], capture_output=True, text=True,
                               encoding="utf-8", timeout=600, creationflags=subprocess.CREATE_NO_WINDOW)
            return r.stdout.strip() or None
        r = subprocess.run(["zenity", "--file-selection", "--directory", f"--title={title}"], capture_output=True, text=True, timeout=600)
        return r.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


MEDIA_PATTERNS = "*.jpg;*.jpeg;*.png;*.tif;*.tiff;*.dng;*.heic;*.heif;*.mp4;*.mov;*.m4v;*.mkv;*.avi;*.insv;*.osv"
RESULT_EXT = (".ply", ".spz", ".splat", ".ksplat", ".sog")


def pick_files(title: str, kind: str = "media") -> list:
    """운영체제 파일 고르기 창(여러 개). kind='result' 면 3DGS 결과 파일 하나."""
    multi = kind != "result"
    pats = MEDIA_PATTERNS if kind != "result" else ";".join("*" + e for e in RESULT_EXT)
    label = tr("사진 영상", "Photos videos") if kind != "result" else tr("3DGS 결과", "3DGS results")      # pywebview 형식 이름은 글자·공백만
    w = STATE.get("window")
    if w is not None:
        try:
            import webview
            r = w.create_file_dialog(webview.FileDialog.OPEN, allow_multiple=multi,
                                     file_types=(f"{label} ({pats})", tr("모든 파일 (*.*)", "All files (*.*)")))
            return [x for x in (r or []) if x]
        except Exception:  # noqa: BLE001
            pass
    try:
        if sys.platform == "darwin":
            r = subprocess.run(["osascript", "-e", f'set fs to choose file with prompt "{title}"' + (" with multiple selections allowed" if multi else ""),
                                "-e", 'set out to ""', "-e", "if class of fs is not list then set fs to {fs}",
                                "-e", "repeat with f in fs", "-e", "set out to out & POSIX path of f & linefeed", "-e", "end repeat", "-e", "out"],
                               capture_output=True, text=True, timeout=600)
            return [x for x in r.stdout.splitlines() if x.strip()]
        if engines.IS_WIN:
            flt = f"{label}|{pats}|" + tr("모든 파일", "All files") + "|*.*"
            ps = ("Add-Type -AssemblyName System.Windows.Forms;"
                  f"$f=New-Object System.Windows.Forms.OpenFileDialog;$f.Title='{title}';$f.Filter='{flt}';$f.Multiselect=${str(multi).lower()};"
                  "$w=New-Object System.Windows.Forms.Form;$w.TopMost=$true;"
                  "if($f.ShowDialog($w) -eq 'OK'){[Console]::OutputEncoding=[Text.Encoding]::UTF8;$f.FileNames|%{Write-Output $_}}")
            r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", ps], capture_output=True, text=True,
                               encoding="utf-8", timeout=600, creationflags=subprocess.CREATE_NO_WINDOW)
            return [x for x in r.stdout.splitlines() if x.strip()]
        r = subprocess.run(["zenity", "--file-selection", "--multiple", "--separator=\n", f"--title={title}"], capture_output=True, text=True, timeout=600)
        return [x for x in r.stdout.splitlines() if x.strip()]
    except Exception:  # noqa: BLE001
        return []


def default_out(inputs: list) -> str:
    """결과 폴더 기본값: 폴더 하나면 그 옆 <폴더>_3dgs, 파일이면 첫 파일 옆 <파일 이름>_3dgs(여러 개면 <상위 폴더>_3dgs)."""
    ps = [Path(x) for x in inputs]
    if not ps:
        return ""
    first = ps[0]
    if len(ps) == 1 and first.is_dir():
        return str(first.parent / (first.name + "_3dgs"))
    if len(ps) == 1:
        return str(first.parent / (first.stem + "_3dgs"))
    base = first if first.is_dir() else first.parent
    return str(base.parent / (base.name + "_3dgs")) if first.is_dir() else str(base / (base.name + "_3dgs"))


def default_name(inputs: list) -> str:
    if not inputs:
        return ""
    p = Path(inputs[0])
    return p.name if p.is_dir() else (p.stem if len(inputs) == 1 else p.parent.name)


def find_result(path: str):
    """결과 폴더(model.ply 등) 또는 결과 파일 → (폴더, 파일 이름). 없으면 None."""
    p = Path(path)
    if p.is_file() and p.suffix.lower() in RESULT_EXT:
        return p.parent, p.name
    if p.is_dir():
        for name in ("model.ply", "model.spz"):
            if (p / name).is_file():
                return p, name
        cands = [f for f in p.iterdir() if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in RESULT_EXT]
        if cands:
            f = max(cands, key=lambda f: f.stat().st_size)
            return p, f.name
    return None


def reveal(path: str):
    p = Path(path)
    if sys.platform == "darwin":
        subprocess.Popen(["open", "-R", str(p)] if p.is_file() else ["open", str(p)])
    elif engines.IS_WIN:
        subprocess.Popen(["explorer", "/select,", str(p)] if p.is_file() else ["explorer", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p if p.is_dir() else p.parent)])


def inspect_folder(folder):
    """사진·영상 개수, GPS 비율(사진은 일부만 확인). folder = 폴더 · 파일 · 그 목록."""
    from pipeline import read_gps
    sc = media.scan(folder)
    info = media.summary(sc)
    sample = sc["photos"][:: max(1, len(sc["photos"]) // 20)][:20]
    info["gpsRatio"] = (sum(1 for f in sample if read_gps(f)) / len(sample)) if sample else 0
    info["count"] = info["photos"] + info["panos"]
    return info


def result_dir():
    return STATE["result_dir"]


def result_info():
    """지금 보고 있는 결과(방금 만든 것 · 다시 연 것)에 무엇이 있는지. 폴더를 옮겼으면 None."""
    rd, f = STATE["result_dir"], STATE.get("result_file") or "model.ply"
    return share.describe(rd, f) if rd and (Path(rd) / f).is_file() else None


RECENT_MAX = 8


def _recent_saved() -> list:
    try:
        v = json.loads(SETTINGS.read_text(encoding="utf-8")).get("recent") if SETTINGS.is_file() else []
        return [x for x in v if isinstance(x, dict) and isinstance(x.get("dir"), str) and isinstance(x.get("file"), str)] if isinstance(v, list) else []
    except (OSError, ValueError):
        return []


def remember(folder, file: str = "model.ply"):
    """최근 결과 목록(이 컴퓨터의 settings.json 에 폴더 자리만)."""
    d = str(folder)
    save_setting("recent", ([dict(dir=d, file=file)] + [x for x in _recent_saved() if (x["dir"], x["file"]) != (d, file)])[:RECENT_MAX])


def recent() -> list:
    """최근 결과 중 지금 있는 것만(외장 디스크를 뽑았으면 잠깐 안 보임 — 목록에서 지우지는 않음)."""
    return [share.describe(x["dir"], x["file"]) for x in _recent_saved() if (Path(x["dir"]) / x["file"]).is_file()]


def share_to(target, port) -> tuple:
    """보고 있는 결과를 웹 페이지로 — 표를 만들어 브라우저로 엶."""
    info = result_info()
    if target not in TARGETS or not info:
        return {"error": tr("먼저 결과를 열어 주세요", "Open a result first")}, 400
    if target == "spatial" and not (info["tiles"] or info["mesh"]):
        return {"error": tr("지도에 놓을 위치 정보(GPS)가 없는 결과입니다", "This result has no GPS position for the map")}, 400
    if target == "platform" and not info["studio"]:
        return {"error": tr("Studio 결과 폴더(model.ply)만 올릴 수 있습니다", "Only a Studio result folder (model.ply) can be uploaded")}, 400
    base = netcfg.get()[TARGETS[target]] + ("/library" if target == "platform" else "")
    t = SHARE.ticket(info["dir"], info["file"], netcfg.origin(base))
    q = urlencode({"studio": f"http://127.0.0.1:{port}", "t": t})
    browser = browsers.open_page(base + ("&" if "?" in base else "?") + q, needs_local=base.startswith("https:"))
    return {"ok": True, "browser": browser}, 200


class H(BaseHTTPRequestHandler):
    server_version = "HSpatialStudio/" + VERSION

    def log_message(self, *a):
        pass

    def _cors(self):
        """/share/ 만 — 표나 열쇠가 살아 있는 페이지, 또는 설정한 웹 주소(까닭을 읽을 수 있게)."""
        o = self.headers.get("Origin")
        if o and (o in SHARE.origins() or o in netcfg.web_origins()):
            self.send_header("Access-Control-Allow-Origin", o)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Private-Network", "true")
            self.send_header("Access-Control-Expose-Headers", "Accept-Ranges, Content-Range")

    def _json(self, obj, code=200, cors=False):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        if cors:
            self._cors()
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(b)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    def _local_only(self):
        # 다른 사이트가 이 서버의 API 와 결과를 읽지 못하게 (웹에는 /share/ 만, 표가 있을 때만)
        o = self.headers.get("Origin")
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("127.0.0.1", "localhost") and (o is None or o == "http://" + self.headers["Host"])   # 이 화면과 똑같은 주소만

    @staticmethod
    def _inputs_info(paths):
        return dict(info=inspect_folder(paths), defaultOut=default_out(paths), defaultName=default_name(paths))

    def do_OPTIONS(self):
        self.send_response(204)
        if self.path.startswith("/share/"):
            self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, HEAD, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Range, Content-Type")
        self.end_headers()

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/api/net":                       # 바깥 연결 설정(오프라인 · 받을 파일 폴더 · 웹 뷰어 주소)
            if not self._local_only():
                return self._json({"error": "forbidden"}, 403)
            return self._json(netcfg.get())
        if u.path == "/api/state":
            if not self._local_only():
                return self._json({"error": "forbidden"}, 403)
            since = int(parse_qs(u.query).get("since", ["0"])[0])
            j = STATE["job"]
            if j and j.state == "done" and STATE.get("shown") is not j:     # 처리가 끝나면 오른쪽 뷰어에 바로 그 결과
                STATE["result_dir"], STATE["result_file"], STATE["shown"] = j.out, "model.ply", j
                remember(j.out)
            st = dict(version=VERSION, lang=lang(), engines=engines.describe(), presets=PRESETS, steps=STEPS,
                      job=j.snapshot(since) if j else None, window=bool(STATE["window"]),
                      result=result_info())
            ext = extensions.state()
            if ext is not None:            # 확장이 없으면 이 칸 자체가 없음
                st["ext"] = ext
            return self._json(st)
        if u.path == "/api/gpu":
            if not self._local_only():
                return self._json({"error": "forbidden"}, 403)
            return self._json(gpu.describe())
        if u.path == "/api/window-guard":              # 창 주소 검사 상태(시험용): 막은 주소 · SmartScreen 설정
            if not self._local_only():
                return self._json({"error": "forbidden"}, 403)
            return self._json({k: winguard.STATE[k] for k in ("base", "blocked", "reputation", "test")} | {"attached": bool(winguard.STATE["guard"])})
        if u.path == "/api/guard-redirect" and os.environ.get("HD_GUARD_TEST") == "1":   # 시험용: 바깥 주소로 가는 리디렉션
            self.send_response(302)
            self.send_header("Location", "https://example.com/redirect")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return None
        if u.path == "/api/selfcheck":                 # 묶음 확인(시험용): 분류에 쓰는 onnxruntime 이 불리는지 · 쓸 수 있는 실행기
            if not self._local_only():
                return self._json({"error": "forbidden"}, 403)
            try:
                import onnxruntime as ort
                if hasattr(ort, "disable_telemetry_events"):
                    ort.disable_telemetry_events()
                return self._json({"onnxruntime": ort.__version__, "providers": ort.get_available_providers()})
            except Exception as e:  # noqa: BLE001
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
        if u.path.startswith("/api/ext/"):
            if not self._local_only():
                return self._json({"error": "forbidden"}, 403)
            r = extensions.handle("GET", u.path, parse_qs(u.query))
            return self._json(*r) if r else self._json({"error": "not found"}, 404)
        if u.path == "/api/recent":
            if not self._local_only():
                return self._json({"error": "forbidden"}, 403)
            return self._json({"recent": recent()})
        if u.path.startswith("/share/"):
            return self._share(u)
        if u.path.startswith("/result/"):
            return self._result(unquote(u.path[len("/result/"):]))
        rel = "index.html" if u.path in ("/", "") else unquote(u.path.lstrip("/"))
        f = (UI / rel).resolve()
        if not str(f).startswith(str(UI.resolve())) or not f.is_file():
            self.send_error(404); return
        b = f.read_bytes()
        if f.suffix == ".html":        # 화면 언어: 처음 그릴 때부터 맞도록 <html lang> 에 넣음
            b = b.replace(b'<html lang="ko">', f'<html lang="{lang()}">'.encode())
        self.send_response(200)
        self.send_header("Content-Type", (mimetypes.guess_type(f.name)[0] or "application/octet-stream") + ("; charset=utf-8" if f.suffix in (".html", ".js", ".css") else ""))
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_HEAD(self):
        u = urlparse(self.path)
        if u.path.startswith("/share/") and u.path != "/share/open":
            return self._share(u)
        self.send_error(404)

    def _share(self, u):
        """웹 페이지에 결과를 넘김(share.py) — 표 하나로 목록을, 열쇠로 그 결과의 파일만."""
        origin = self.headers.get("Origin")
        if (self.headers.get("Host") or "").split(":")[0] not in ("127.0.0.1", "localhost"):
            return self._json({"error": "forbidden"}, 403)
        if u.path == "/share/open":
            r = SHARE.open(parse_qs(u.query).get("t", [""])[0], origin, VERSION)
            return self._json(r, cors=True) if r else self._json({"error": "ticket"}, 403, cors=True)
        key, _, rel = u.path[len("/share/"):].partition("/")
        f, why = SHARE.file(key, unquote(rel), origin)
        if not f:
            return self._json({"error": why}, 404 if why == "missing" else 403, cors=True)
        self._send_file(f, cors=True)

    def _result(self, rel):
        """프로그램 화면의 3D 뷰어만 읽음."""
        rd = result_dir()
        if not rd or not self._local_only():
            self.send_error(404 if self._local_only() else 403); return
        base = Path(rd).resolve()
        f = (base / rel).resolve()
        if not f.is_relative_to(base) or not f.is_file() or f.suffix.lower() not in RESULT_EXT + (".json",):
            self.send_error(404); return
        self._send_file(f)

    def _send_file(self, f: Path, cors=False):
        size = f.stat().st_size
        rng = share.parse_range(self.headers.get("Range"), size)
        if rng is False:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.send_header("Content-Length", "0")
            if cors:
                self._cors()
            self.end_headers(); return
        a, b = rng or (0, size - 1)
        self.send_response(206 if rng else 200)
        self.send_header("Content-Type", "application/json" if f.suffix.lower() == ".json" else "application/octet-stream")
        self.send_header("Content-Length", str(b - a + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        if rng:
            self.send_header("Content-Range", f"bytes {a}-{b}/{size}")
        if cors:
            self._cors()
        self.end_headers()
        if self.command == "HEAD":
            return
        left = b - a + 1
        with open(f, "rb") as fh:
            fh.seek(a)
            while left > 0 and (chunk := fh.read(min(left, 1 << 20))):
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                left -= len(chunk)

    def do_POST(self):
        if not self._local_only():
            return self._json({"error": "forbidden"}, 403)
        u = urlparse(self.path)
        b = self._body()
        if u.path == "/api/pick":
            kind = b.get("kind")
            if kind == "files":
                paths = pick_files(b.get("title") or tr("사진·영상 파일 선택", "Select photos / videos"))
            else:
                p = pick_folder(b.get("title") or tr("폴더 선택", "Select folder"))
                paths = [p] if p else []
            if kind in ("photos", "files") and paths:
                return self._json(dict(paths=paths, path=paths[0], **self._inputs_info(paths)))
            return self._json(dict(paths=paths, path=paths[0] if paths else None))
        if u.path == "/api/inspect":
            paths = [x for x in (b.get("paths") or ([b["path"]] if b.get("path") else [])) if x and os.path.exists(x)]
            if not paths:
                return self._json(dict(paths=[], info=None))
            return self._json(dict(paths=paths, **self._inputs_info(paths)))
        if u.path == "/api/start":
            j = STATE["job"]
            if j and j.state == "running":
                return self._json({"error": tr("이미 처리 중입니다", "Already processing")}, 409)
            inputs = [x for x in (b.get("inputs") or ([b["photos"]] if b.get("photos") else [])) if x and os.path.exists(x)]
            if not inputs:
                return self._json({"error": tr("사진·영상 폴더나 파일을 골라 주세요", "Choose a folder or files of photos / videos")}, 400)
            out = b.get("out") or default_out(inputs)
            if not b.get("overwrite") and (Path(out) / "model.ply").is_file():      # 앞 결과를 묻지 않고 덮어쓰지 않음
                return self._json({"exists": True, "out": out})
            fe = b.get("frameEvery")
            job = Job(inputs if len(inputs) > 1 else inputs[0], Path(out), b.get("preset", "normal"), b.get("name") or "",
                      frame_every=float(fe) if fe else None, mesh=bool(b.get("mesh")),
                      segment=bool(b.get("segment")))
            STATE["job"] = job
            job.start()
            return self._json({"ok": True, "out": out})
        if u.path == "/api/open-result":
            p = b.get("path")
            if not p:
                if b.get("kind") == "file":
                    fs = pick_files(tr("3DGS 결과 파일 선택 (.ply · .spz 등)", "Select a 3DGS result file (.ply, .spz …)"), kind="result")
                    p = fs[0] if fs else None
                else:
                    p = pick_folder(tr("결과 폴더 선택 (model.ply 가 있는 폴더)", "Select a result folder (with model.ply)"))
            r = find_result(p) if p else None
            if r:
                STATE["result_dir"], STATE["result_file"] = r
                remember(r[0], r[1])
                return self._json(dict(ok=True, result=result_info(), path=str(r[0] / r[1]), file=r[1], name=r[0].name if r[1].startswith("model.") else Path(r[1]).stem))
            return self._json(dict(ok=False, path=p, error=tr("3DGS 결과(model.ply · .spz 등)가 있는 폴더나 파일을 골라 주세요", "Choose a folder or file with a 3DGS result (model.ply, .spz …)") if p else None))
        if u.path == "/api/share":                    # 'Space에서 보기' · 'Spatial에서 보기' · '플랫폼에 올리기'
            return self._json(*share_to(b.get("target"), self.headers["Host"].rpartition(":")[2]))
        if u.path == "/api/lang":                     # 화면 위 언어 단추 → 저장하고 화면을 다시 그림
            code = b.get("lang")
            if code in ("en", "ko"):
                save_lang(code)
            return self._json(dict(ok=True, lang=lang()))
        if u.path == "/api/gpu/set":
            ok = gpu.set_high_performance(b.get("path") or "")
            return self._json(dict(ok=ok, gpu=gpu.describe()))
        if u.path == "/api/open-url":
            url = b.get("url") or ""
            if netcfg.web_allowed(url) or url.startswith("https://github.com/harangdrone/H-SpatialStudio/releases/"):
                webbrowser.open(url)
            return self._json({"ok": True})
        if u.path == "/api/net":
            ch = {k: v for k, v in b.items() if k in netcfg.DEFAULTS}
            if b.get("pick") == "packages":
                p = pick_folder(tr("엔진·모델 파일이 있는 폴더 선택", "Select the folder with the engine / model files"))
                if not p:
                    return self._json(dict(ok=False, net=netcfg.get()))
                ch["packages"] = p
            return self._json(dict(ok=True, net=netcfg.save(ch)))
        if u.path == "/api/engines/install":
            if b.get("folder"):                     # 폴더에서 설치 — 고른 폴더를 받을 파일 폴더로 기억하고 설치
                p = pick_folder(tr("엔진 파일(COLMAP · Brush 압축 파일)이 있는 폴더 선택", "Select the folder with the engine files (COLMAP · Brush archives)"))
                if not p:
                    return self._json({"ok": False})
                netcfg.save({"packages": p})
            if engines.INSTALL["state"] != "running":
                threading.Thread(target=engines.install_engines, daemon=True).start()
            return self._json({"ok": True})
        if u.path == "/api/answer":                   # 처리 중 물음(빠진 입력 등)에 답함
            return self._json({"ok": bool(STATE["job"] and STATE["job"].answer(str(b.get("value") or "")))})
        if u.path == "/api/cancel":
            if STATE["job"]:
                STATE["job"].cancel()
            return self._json({"ok": True})
        if u.path == "/api/reveal":
            p = b.get("path")
            if p and os.path.exists(p):
                reveal(p)
            return self._json({"ok": True})
        r = extensions.handle("POST", u.path, b) if u.path.startswith("/api/ext/") else None
        if r:
            return self._json(*r)
        self._json({"error": "not found"}, 404)


def _serve(port: int):
    """127.0.0.1 에서만. 포트를 다른 프로그램이 쓰고 있으면 다음 번호로."""
    last = None
    for p in range(port, port + 10):
        try:
            return ThreadingHTTPServer(("127.0.0.1", p), H), p
        except OSError as e:
            last = e
    raise SystemExit(tr("포트를 열 수 없습니다: ", "Cannot open a port: ") + str(last))


def _log_file():
    """창 프로그램(콘솔 없음)에서도 출력이 남게 — 사용자 폴더의 HSpatialStudio/studio.log."""
    if sys.stdout is not None and sys.stdout.isatty():
        return
    d = Path.home() / "HSpatialStudio"
    d.mkdir(exist_ok=True)
    f = open(d / "studio.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    sys.stdout = sys.stderr = f


def open_window(url: str) -> bool:
    """프로그램 창. pywebview(윈도 WebView2 · 맥 WebKit) 가 없거나 실패하면 False → 브라우저로."""
    try:
        import webview
    except Exception as e:  # noqa: BLE001
        print("창을 열 수 없어 브라우저로 엽니다:", e)
        return False
    if engines.IS_WIN:
        # 창 안 3D 뷰어가 외장 그래픽카드를 쓰도록 (노트북 내장+외장 그래픽). Chromium 의 고성능 GPU 옵션
        os.environ.setdefault("WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", "--force_high_performance_gpu --enable-gpu-rasterization")

    class Api:
        def open_external(self, link):
            if netcfg.web_allowed(link):
                webbrowser.open(link)

    win = webview.create_window(f"H-Spatial Studio {VERSION}", url, js_api=Api(), width=1440, height=900, min_size=(980, 640),
                                background_color="#050608", text_select=True)
    STATE["window"] = win
    try:                                                   # 창은 이 화면의 주소만 열 수 있음(바깥 주소 이동 · 새 창 · 리디렉션 · 프레임을 막음)
        winguard.install(webview, url)
    except Exception as e:  # noqa: BLE001
        print("창 주소 검사를 붙이지 못했습니다:", e)

    def on_closing():
        j = STATE["job"]
        if j and j.state == "running":
            if not win.create_confirmation_dialog("H-Spatial Studio", tr("처리 중입니다. 닫으면 작업이 멈춥니다. 닫을까요?", "Processing is running. Closing will stop it. Close anyway?")):
                return False
            j.cancel()
        return True
    win.events.closing += on_closing

    def on_drop(e):
        # 끌어다 놓은 파일·폴더의 실제 경로(웹 화면은 경로를 모름 → pywebview 가 알려 줌) → 화면이 놓은 자리에 맞게 처리
        files = (e.get("dataTransfer") or {}).get("files") or []
        paths = [f.get("pywebviewFullPath") for f in files if f.get("pywebviewFullPath")]
        try:
            win.evaluate_js(f"window.hdNativeDrop && window.hdNativeDrop({json.dumps(paths, ensure_ascii=False)})")
        except Exception as ex:  # noqa: BLE001
            print("끌어다 놓기 전달 실패:", ex)

    def on_loaded():
        err = winguard.attach(win)                         # 윈도: 검사를 붙인 뒤에만 이 창의 SmartScreen 을 끔
        if err:
            print("창 주소 검사를 붙이지 못했습니다(SmartScreen 은 그대로):", err)
        try:
            from webview.dom import DOMEventHandler
            win.dom.document.events.drop += DOMEventHandler(on_drop, prevent_default=True)
        except Exception as ex:  # noqa: BLE001
            print("끌어다 놓기를 켤 수 없습니다:", ex)
        if os.environ.get("HD_GUARD_TEST") == "1" and not STATE.get("guard_test"):   # 시험용: 창 주소 검사를 실제로 시도해 봄
            STATE["guard_test"] = True
            threading.Thread(target=winguard.selftest, args=(win,), daemon=True).start()
    win.events.loaded += on_loaded
    try:
        webview.start(private_mode=False, storage_path=str(Path.home() / "HSpatialStudio" / "webview"))
    except Exception as e:  # noqa: BLE001
        print("창 오류:", e)
        STATE["window"] = None
        return False
    j = STATE["job"]
    if j and j.state == "running":
        j.cancel()
    return True


def main():
    ap = argparse.ArgumentParser(description="H-Spatial Studio")
    ap.add_argument("--port", type=int, default=int(os.environ.get("HD_STUDIO_PORT", 8796)))
    ap.add_argument("--browser", action="store_true", help="프로그램 창 대신 기본 브라우저로")
    ap.add_argument("--no-window", "--no-browser", dest="no_window", action="store_true", help="서버만 (시험용)")
    ap.add_argument("--lang", choices=["en", "ko"], help="화면 언어 (영어 · 한국어)")
    a = ap.parse_args()
    _log_file()
    extensions.load()
    srv, port = _serve(a.port)
    url = f"http://127.0.0.1:{port}/"
    e = engines.describe()
    print(f"H-Spatial Studio {VERSION}  {url}")
    print(f"  COLMAP: {e['colmap'] or '없음'}\n  Brush : {e['brush'] or '없음'}")
    if a.no_window:
        srv.serve_forever()
        return
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    if not a.browser and open_window(url):
        srv.shutdown()
        return
    print("  이 창을 닫으면 프로그램이 끝납니다.")
    threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
