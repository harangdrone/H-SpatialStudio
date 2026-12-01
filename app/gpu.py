"""
그래픽카드 확인 · 윈도 '앱별 그래픽 기본 설정'(고성능 GPU) 설정

웹 페이지는 어느 그래픽카드를 쓸지 스스로 고를 수 없음 — 윈도에서는 브라우저 프로그램마다 운영체제가 정함
(설정 > 시스템 > 디스플레이 > 그래픽). 그 설정과 같은 곳(HKCU\\Software\\Microsoft\\DirectX\\UserGpuPreferences)에
'GpuPreference=2;'(고성능)를 써 넣는 기능. 이 컴퓨터 사용자 계정에만 적용되고, 윈도 설정 화면에서 그대로 보이고 되돌릴 수 있음.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def tr(ko: str, en: str) -> str:
    """화면에 보일 문장 — 한글판·영문판 (recon/hd_i18n)."""
    from hd_i18n import tr as _tr
    return _tr(ko, en)

IS_WIN = sys.platform.startswith("win")
KEY = r"Software\Microsoft\DirectX\UserGpuPreferences"
PREF = {0: ("윈도가 결정", "Let Windows decide"), 1: ("절전(내장 그래픽)", "Power saving (integrated)"), 2: ("고성능(외장 그래픽)", "High performance (discrete)")}


def _browser_paths():
    pf, pf86, local = os.environ.get("ProgramFiles", r"C:\Program Files"), os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"), \
        os.environ.get("LOCALAPPDATA", "")
    cands = [
        ("Microsoft Edge", [rf"{pf86}\Microsoft\Edge\Application\msedge.exe", rf"{pf}\Microsoft\Edge\Application\msedge.exe"]),
        ("Google Chrome", [rf"{pf}\Google\Chrome\Application\chrome.exe", rf"{pf86}\Google\Chrome\Application\chrome.exe",
                           rf"{local}\Google\Chrome\Application\chrome.exe"]),
        (tr("네이버 웨일", "Naver Whale"), [rf"{pf}\Naver\Naver Whale\Application\whale.exe", rf"{pf86}\Naver\Naver Whale\Application\whale.exe",
                     rf"{local}\Naver\Naver Whale\Application\whale.exe"]),
        ("Firefox", [rf"{pf}\Mozilla Firefox\firefox.exe", rf"{pf86}\Mozilla Firefox\firefox.exe"]),
    ]
    out = []
    for name, paths in cands:
        p = next((x for x in paths if x and Path(x).is_file()), None)
        if p:
            out.append((name, p))
    return out


def _get_pref(path: str) -> int:
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, KEY) as k:
            v, _ = winreg.QueryValueEx(k, path)
    except OSError:
        return 0
    for part in str(v).split(";"):
        if part.strip().startswith("GpuPreference="):
            try:
                return int(part.split("=")[1])
            except ValueError:
                return 0
    return 0


def set_high_performance(path: str) -> bool:
    """브라우저 한 개를 고성능 GPU 로. 다른 설정값(있으면)은 그대로 둠."""
    if not IS_WIN:
        return False
    import winreg
    known = {p for _, p in _browser_paths()}
    if path not in known:                       # 화면에 보여 준 브라우저만 바꿈
        return False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, KEY) as k:
            old, _ = winreg.QueryValueEx(k, path)
    except OSError:
        old = ""
    parts = [x for x in str(old).split(";") if x.strip() and not x.strip().startswith("GpuPreference=")]
    val = ";".join(["GpuPreference=2"] + parts) + ";"
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, KEY) as k:
        winreg.SetValueEx(k, path, 0, winreg.REG_SZ, val)
    return True


def list_gpus():
    try:
        if IS_WIN:
            r = subprocess.run(["powershell", "-NoProfile", "-Command",
                                "[Console]::OutputEncoding=[Text.Encoding]::UTF8;(Get-CimInstance Win32_VideoController).Name"],
                               capture_output=True, text=True, encoding="utf-8", timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
            return [x.strip() for x in r.stdout.splitlines() if x.strip()]
        if sys.platform == "darwin":
            r = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True, timeout=20)
            return [ln.split(":", 1)[1].strip() for ln in r.stdout.splitlines() if "Chipset Model" in ln]
    except Exception:  # noqa: BLE001
        pass
    return []


def is_discrete(name: str) -> bool:
    n = name.lower()
    return any(k in n for k in ("nvidia", "geforce", "quadro", "rtx", "radeon rx", "radeon pro", "intel arc", "arc a", "arc b"))


def describe():
    gpus = list_gpus()
    browsers = [dict(name=n, path=p, pref=_get_pref(p), prefLabel=tr(*PREF.get(_get_pref(p), ("", "")))) for n, p in _browser_paths()] if IS_WIN else []
    return dict(gpus=gpus, discrete=[g for g in gpus if is_discrete(g)], browsers=browsers, windows=IS_WIN)
