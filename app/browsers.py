"""결과를 넘길 웹 페이지 열기 — 보통은 기본 브라우저.

사파리는 https 페이지가 이 컴퓨터(127.0.0.1)의 파일을 읽는 것을 막음. 맥에서 기본 브라우저가 사파리인데
크롬 · 엣지 · 웨일이 있으면 그쪽으로 열고, 없으면 사파리로 열되 화면에서 다른 방법을 알림.
"""
from __future__ import annotations

import plistlib
import subprocess
import sys
import webbrowser
from pathlib import Path

CHROMIUM = ("Google Chrome", "Microsoft Edge", "Naver Whale")
HANDLERS = Path.home() / "Library/Preferences/com.apple.LaunchServices/com.apple.launchservices.secure.plist"


def mac_default() -> str:
    """https 를 여는 기본 앱의 이름표(bundle id). 따로 정한 적이 없으면 사파리."""
    try:
        for h in plistlib.loads(HANDLERS.read_bytes()).get("LSHandlers", []):
            if h.get("LSHandlerURLScheme") == "https" and h.get("LSHandlerRoleAll"):
                return h["LSHandlerRoleAll"].lower()
    except Exception:  # noqa: BLE001
        pass
    return "com.apple.safari"


def open_page(url: str, needs_local: bool = True) -> str:
    """연 브라우저: 'default' · 'chromium' · 'safari'(결과를 못 읽을 수 있음)."""
    if needs_local and sys.platform == "darwin" and mac_default() == "com.apple.safari":
        for name in CHROMIUM:
            if any((root / f"{name}.app").is_dir() for root in (Path("/Applications"), Path.home() / "Applications")):
                if subprocess.run(["open", "-a", name, url], capture_output=True, timeout=20).returncode == 0:
                    return "chromium"
        webbrowser.open(url)
        return "safari"
    webbrowser.open(url)
    return "default"
