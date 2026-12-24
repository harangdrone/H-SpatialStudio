"""바깥 연결을 한곳에서 — 내려받을 주소, 내려받는 대신 읽을 폴더, 오프라인 전환, 결과를 여는 웹 뷰어 주소.

프로그램이 바깥으로 연결하는 곳은 아래 두 가지뿐(업데이트 확인·사용 통계는 없음):
  1. 처음 한 번 엔진(COLMAP · Brush)과 자동 분류 모델 받기 — 주소는 engines.engine_assets · hd_segment.MODEL_FILES
  2. 'Space에서 보기' · 'Spatial에서 보기' · '플랫폼에 올리기' 버튼이 브라우저로 여는 웹 주소(결과는 그 페이지가 이 컴퓨터에서 읽음 — share.py)와
     사용 설명서 링크(누를 때만 브라우저로 엶)

이 프로그램은 사용 정보를 보내지 않고 업데이트도 확인하지 않습니다. 윈도에서는 프로그램 창을 Microsoft Edge WebView2 로 띄웁니다. WebView2 는 윈도의 '진단 데이터' 설정에 따라 Microsoft 로 진단 정보를 보낼 수 있습니다.
프로그램 창은 이 프로그램의 화면(127.0.0.1 의 그 포트)만 열 수 있음(winguard.py).

설정은 사용자 폴더 HSpatialStudio/settings.json 의 "net", 환경 변수가 있으면 그것이 먼저:
  HD_OFFLINE=1            바깥으로 연결하지 않음(받을 파일은 아래 폴더에서만 찾음)
  HD_PACKAGES=<폴더>      엔진 압축 파일·분류 모델 파일을 먼저 찾을 폴더
  HD_PLATFORM_URL=<주소>  플랫폼 주소(예: 사내 플랫폼 http://192.168.0.10:8787). 정하면 아래 두 주소도 여기서 만듦(/h-space · /h-spatial)
  HD_H_SPACE_URL=<주소>   H-Space 페이지 주소를 따로 정할 때
  HD_H_SPATIAL_URL=<주소> H-Spatial 페이지 주소를 따로 정할 때
폴더는 설정한 곳 → 프로그램 옆 packages → 사용자 폴더 HSpatialStudio/packages 순서로 찾음.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlparse

SETTINGS = Path.home() / "HSpatialStudio" / "settings.json"
DEFAULTS = {
    "offline": False,
    "packages": "",
    "platform_url": "https://spatial.harangdrone.com",
    "h_space_url": "https://harangdrone.com/h-space.html",
    "h_spatial_url": "https://harangdrone.com/h-spatial.html",
}
MANUAL = "https://harangdrone.com/manual"
URLS = ("platform_url", "h_space_url", "h_spatial_url")
_ENV = {"offline": "HD_OFFLINE", "packages": "HD_PACKAGES", "platform_url": "HD_PLATFORM_URL", "h_space_url": "HD_H_SPACE_URL", "h_spatial_url": "HD_H_SPATIAL_URL"}


def _read() -> dict:
    try:
        return json.loads(SETTINGS.read_text(encoding="utf-8")) if SETTINGS.is_file() else {}
    except Exception:  # noqa: BLE001
        return {}


def _web(url) -> str | None:
    """http·https 주소만(그 밖은 버림)."""
    if not isinstance(url, str):
        return None
    u = urlparse(url.strip())
    return url.strip() if u.scheme in ("http", "https") and u.netloc else None


def get() -> dict:
    """지금 설정 + 어디서 정해졌는지(locked = 환경 변수라 화면에서 못 바꿈)."""
    saved = _read().get("net") or {}
    out, locked, own = dict(DEFAULTS), [], set()
    for k in DEFAULTS:
        if k in saved:
            out[k] = saved[k]
            own.add(k)
        env = os.environ.get(_ENV[k])
        if env not in (None, ""):
            out[k] = env
            locked.append(k)
            own.add(k)
    out["offline"] = str(out["offline"]).strip().lower() in ("1", "true", "yes", "on")
    out["packages"] = str(out["packages"] or "")
    for k in URLS:
        if not _web(out[k]):
            out[k] = DEFAULTS[k]
            own.discard(k)
    out["platform_url"] = out["platform_url"].rstrip("/")
    if "platform_url" in own:                                  # 플랫폼 주소를 정했으면 두 페이지도 그 플랫폼에서(따로 정한 것은 그대로)
        for k, page in (("h_space_url", "/h-space"), ("h_spatial_url", "/h-spatial")):
            if k not in own:
                out[k] = out["platform_url"] + page
    out["locked"] = locked
    out["own"] = sorted(own & set(URLS))                       # 직접 정한 주소(나머지는 기본값이거나 플랫폼 주소에서 만든 것)
    # 사용 설명서: 사내 플랫폼을 정했으면 그곳, 아니면 홈페이지. 오프라인이고 정한 플랫폼이 없으면 빈 값(화면에서 링크를 숨김)
    out["manual_url"] = out["platform_url"] + "/manual" if "platform_url" in own else "" if out["offline"] else MANUAL
    return out


def save(changes: dict) -> dict:
    """화면에서 바꾼 값 저장(알려진 키만, 웹 주소는 http·https 만, 빈 주소는 기본값으로)."""
    d = _read()
    net = dict(d.get("net") or {})
    for k, v in (changes or {}).items():
        if k == "offline":
            net[k] = bool(v)
        elif k == "packages":
            net[k] = str(v or "")
        elif k in URLS:
            if not v:
                net.pop(k, None)
            elif _web(v):
                net[k] = _web(v)
    d["net"] = net
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return get()


def offline() -> bool:
    return get()["offline"]


def package_dirs() -> list[Path]:
    from engines import app_dir
    cands = [get()["packages"], app_dir() / "packages", Path.home() / "HSpatialStudio" / "packages"]
    out = []
    for c in cands:
        if c and Path(c).is_dir() and Path(c).resolve() not in [x.resolve() for x in out]:
            out.append(Path(c))
    return out


def find_package(name: str) -> Path | None:
    """받을 파일 이름으로 폴더에서 찾음(폴더 바로 아래, 없으면 한 단계 아래까지)."""
    for d in package_dirs():
        if (d / name).is_file():
            return d / name
        for sub in sorted(x for x in d.iterdir() if x.is_dir()):
            if (sub / name).is_file():
                return sub / name
    return None


def origin(url) -> str | None:
    """주소 → 브라우저가 보내는 Origin 모양(소문자, 기본 포트 뺌). http·https 가 아니거나 잘못된 주소는 None."""
    try:
        u = urlparse(url)
        host, port = (u.hostname or "").lower(), u.port
    except (TypeError, ValueError, AttributeError):
        return None
    if u.scheme not in ("http", "https") or not host:
        return None
    if ":" in host:
        host = f"[{host}]"
    return f"{u.scheme}://{host}" + (f":{port}" if port and port != {"http": 80, "https": 443}[u.scheme] else "")


def web_origins() -> set[str]:
    """버튼이 브라우저로 열어도 되는 곳 — 설정한 웹 주소의 출처(+ 기본 사이트)."""
    s = get()
    out = {"https://harangdrone.com", "https://www.harangdrone.com"}
    for k in URLS:
        out.add(origin(s[k]))
    out.discard(None)
    return out


def web_allowed(url) -> bool:
    o = origin(url) if isinstance(url, str) else None
    return bool(o and o in web_origins())
