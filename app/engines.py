"""외부 엔진(COLMAP · Brush) 찾기 — 프로그램 옆 engines/ 폴더 → 환경 변수 → PATH 순서."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path


def tr(ko: str, en: str) -> str:
    """화면에 보일 문장 — 한글판·영문판 (recon/hd_i18n)."""
    from hd_i18n import tr as _tr
    return _tr(ko, en)

IS_WIN = sys.platform.startswith("win")
EXE = ".exe" if IS_WIN else ""


def app_dir() -> Path:
    """실행 파일(PyInstaller) 또는 이 소스 파일이 있는 폴더."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _first(paths):
    for p in paths:
        if p and Path(p).is_file():
            return str(Path(p))
    return None


def cpu_has_avx2() -> bool:
    """윈도에서 이 CPU 와 운영체제가 AVX2 를 쓸 수 있는지. 다른 운영체제에서는 묻지 않으므로 False."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))      # PF_AVX2_INSTRUCTIONS_AVAILABLE
    except Exception:
        return False


def find_colmap() -> str | None:
    """engines/colmap 은 우리 빌드(H-Spatial-Builds — BUILD-INFO.txt 가 든 것)만 씀. 예전에 받은 다른 배포판 폴더는 없는 것으로 보고 다시 받음.
    윈도 묶음에는 프로그램이 둘: AVX2 가 있는 CPU 면 사진 맞추기가 빠른 colmap-avx2, 없으면 colmap(결과는 같음)."""
    e = app_dir() / "engines" / "colmap"
    ours = [e / "bin" / f"colmap{EXE}"] if (e / "BUILD-INFO.txt").is_file() else []
    if ours and cpu_has_avx2():
        ours.insert(0, e / "bin" / f"colmap-avx2{EXE}")
    other = [] if engine_assets()["colmap"] else [shutil.which("colmap")]     # 우리 빌드가 없는 운영체제에서만 깔려 있는 COLMAP 을 씀
    return _first([os.environ.get("HD_COLMAP"), *ours, *other])


def memory_gb() -> tuple[float, float]:
    """(이 컴퓨터의 메모리, 지금 쓸 수 있는 메모리) GB. 알 수 없으면 (0, 0)."""
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                            ("tpage", ctypes.c_ulonglong), ("apage", ctypes.c_ulonglong), ("tvirt", ctypes.c_ulonglong), ("avirt", ctypes.c_ulonglong),
                            ("ext", ctypes.c_ulonglong)]
            m = MS()
            m.n = ctypes.sizeof(MS)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return 0.0, 0.0
            return m.total / 2**30, m.avail / 2**30
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
        if sys.platform == "darwin":                       # 맥은 '빈 메모리'가 늘 작게 나오므로(파일 캐시) 전체에서 어림
            return total, max(total - 4.0, total * 0.5)
        return total, os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    except Exception:
        return 0.0, 0.0


# 특징점 뽑기(CPU SIFT)가 스레드 하나에 쓰는 메모리 어림. COLMAP 은 긴 변이 3200px 를 넘는 사진을 3200px 로 줄여 뽑으므로
# '뽑을 때의 화소 수'에 비례: 4096x3072 → 3200x2400(7.7백만 화소)에서 윈도 2.6 GB · 맥 2.1 GB 를 쟀음(2026-12-24) → 백만 화소당 0.34,
# 여유를 두어 0.36. 원본을 읽어 들이는 몫은 원본 백만 화소당 0.01 (스레드 1개로 잰 12.6 → 48.8백만 화소 차이는 0.1 GB, 줄 서 있는 원본 몇 장 몫을 더함).
FEATURE_MAX_SIDE = 3200
FEATURE_GB_PER_MEGAPIXEL = 0.36
FEATURE_GB_PER_SOURCE_MEGAPIXEL = 0.01


def feature_threads(megapixels: float, long_side: int = 0, cores: int | None = None, memory: tuple[float, float] | None = None) -> int:
    """특징점 뽑기에 쓸 스레드 수: 코어 수와, 쓸 수 있는 메모리의 70% 를 스레드 하나가 쓰는 양으로 나눈 것 가운데 작은 쪽. 적어도 1.
    megapixels · long_side = 가장 큰 사진의 화소 수(백만)와 긴 변(px, 모르면 0)."""
    cores = cores or os.cpu_count() or 4
    total, avail = memory if memory is not None else memory_gb()
    if total <= 0:
        return max(1, min(cores, 4))                     # 메모리를 모르면 조심해서
    budget = min(avail, total) * 0.7
    mp = max(megapixels, 0.1)
    used = mp * min(1.0, (FEATURE_MAX_SIDE / long_side) ** 2) if long_side > 0 else mp
    per = max(0.3, FEATURE_GB_PER_MEGAPIXEL * used + FEATURE_GB_PER_SOURCE_MEGAPIXEL * mp + 0.1)
    return max(1, min(cores, int(budget / per)))


# 메모리가 모자라 죽은 것으로 보이는 종료 코드(윈도: 스택 검사 · 메모리 없음 · 커밋 한도 · 잘못된 접근, 그 밖: 강제 종료 · 중단)
MEMORY_CODES = {0xC0000409, 0xC0000017, 0xC000012D, 0xC0000005, -9, -6, 137, 134}
MEMORY_CODES |= {c - (1 << 32) for c in list(MEMORY_CODES) if c > 0x7FFFFFFF}


def colmap_that_starts(colmap: str, env: dict | None = None) -> tuple[str, str]:
    """(쓸 프로그램, 알릴 글). AVX2 프로그램이 이 PC 에서 시작하지 못하면 한 번만 첫 프로그램으로 되돌림."""
    p = Path(colmap)
    if not p.stem.endswith("-avx2"):
        return colmap, ""
    plain = p.with_name(p.name.replace("-avx2", ""))
    try:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        code = subprocess.run([colmap, "help"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, timeout=60, creationflags=flags).returncode
    except Exception as e:
        code = repr(e)
    if code == 0 or not plain.is_file():
        return colmap, ""
    return str(plain), f"{p.name} did not start ({code}) - using {plain.name}"


def find_media() -> str | None:
    """hs-media — H.265 영상 · HEIC 사진을 운영체제 해독기로 읽는 작은 프로그램(app/osmedia.py 가 부름)."""
    e = app_dir() / "engines" / "media"
    return _first([os.environ.get("HD_MEDIA"), e / f"hs-media{EXE}"])


def find_brush() -> str | None:
    """하랑드론 포크 Brush(brush-cli, H-Spatial-Brush 릴리스) → 공식 배포판 brush_app 순서."""
    e = app_dir() / "engines" / "brush"
    cands = [os.environ.get("HD_BRUSH"), e / f"brush-cli{EXE}", e / f"brush_app{EXE}", e / f"brush{EXE}"]
    if e.is_dir():
        cands += sorted(e.rglob(f"brush-cli{EXE}")) + sorted(e.rglob(f"brush_app{EXE}"))
    cands += [shutil.which("brush-cli"), shutil.which("brush_app")]
    return _first(cands)


_BRUSH_FLAGS: dict[str, set] = {}


def brush_flags(brush: str) -> set:
    """이 Brush 가 받는 옵션 이름들 (버전마다 다름: v0.3 --total-steps → 최신 --total-train-iters)."""
    if brush not in _BRUSH_FLAGS:
        import re
        import subprocess
        try:
            r = subprocess.run([brush, "--help"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
                               **({"creationflags": subprocess.CREATE_NO_WINDOW} if IS_WIN else {}))
            _BRUSH_FLAGS[brush] = set(re.findall(r"--([a-z0-9][a-z0-9-]+)", r.stdout + r.stderr))
        except Exception:  # noqa: BLE001
            _BRUSH_FLAGS[brush] = set()
    return _BRUSH_FLAGS[brush]


def colmap_env(colmap: str) -> dict:
    """윈도 배포판 COLMAP 은 같은 폴더의 lib/plugins 를 PATH 에 넣어야 실행됨."""
    env = dict(os.environ)
    root = Path(colmap).resolve().parent
    if root.name.lower() == "bin":
        root = root.parent
    extra = [str(root / "lib"), str(root / "bin"), str(root)]
    env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    if IS_WIN:
        env.setdefault("QT_PLUGIN_PATH", str(root / "plugins"))
    return env


def has_nvidia() -> bool:
    if not IS_WIN and sys.platform == "darwin":
        return False
    return bool(shutil.which("nvidia-smi")) or Path(r"C:\Windows\System32\nvidia-smi.exe").exists()


def gpu_memory_gb() -> float | None:
    """학습에 쓸 수 있는 그래픽 메모리(GB). NVIDIA 는 nvidia-smi 의 전체 메모리, 맥은 통합 메모리의 65%
    (Metal 이 한 프로그램에 허용하는 작업 크기 권장값 근처, 가정값). 모르면 None."""
    import subprocess
    try:
        if sys.platform == "darwin":
            r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=10)
            return int(r.stdout.strip()) / 1024 ** 3 * 0.65
        smi = shutil.which("nvidia-smi") or (r"C:\Windows\System32\nvidia-smi.exe" if IS_WIN else None)
        if smi and Path(smi).exists():
            r = subprocess.run([smi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                               timeout=20, **({"creationflags": subprocess.CREATE_NO_WINDOW} if IS_WIN else {}))
            vals = [float(x) for x in r.stdout.split() if x.replace(".", "", 1).isdigit()]
            if vals:
                return max(vals) / 1024
    except Exception:  # noqa: BLE001
        pass
    return None


def gpu_total_gb() -> float | None:
    """처음 상한 식·--gpu-mem-budget 에 넘길 그래픽 메모리(GB): NVIDIA = 카드 전체 메모리, 맥(통합 메모리) = RAM × 0.67
    (엔진 문서 4-2 '처음 상한 식'과 같은 값). 모르면 None."""
    import subprocess
    if sys.platform == "darwin":
        try:
            r = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=10)
            return int(r.stdout.strip()) / 1024 ** 3 * 0.67
        except Exception:  # noqa: BLE001
            return None
    gb = gpu_memory_gb()
    return gb


# ── 처음 실행 때 엔진 내려받기 ──
# COLMAP · hs-media: 하랑드론 빌드 저장소(H-Spatial-Builds) 릴리스 — 소스에서 직접 빌드, 넣은 부품과 라이선스 원문은 묶음 안 licenses/ 에.
# Brush: 하랑드론 포크(H-Spatial-Brush, Apache-2.0) 릴리스 —
# upstream 고정 커밋 + 사진별 밝기·색 보정 + 3D 필터 중복 수정·화면 크기 분할 0.3(dev.2) + 큰 사진 노출 보정 장치 손실 수정(dev.3) + 메모리 지키기·체크포인트·이어서 학습(dev.4). 버전은 BRUSH_TAG 하나로 관리(포크 저장소 CHANGES.md 참고).
COLMAP_TAG = "4.2.1"
BUILDS_REPO = "harangdrone/H-Spatial-Builds"
BUILDS_TAGS = {"x86_64-pc-windows-msvc": "r3", "aarch64-apple-darwin": "r1"}      # 대상마다 그 묶음이 올라가 있는 릴리스
BRUSH_REPO, BRUSH_TAG = "harangdrone/H-Spatial-Brush", "hs-v1.0.0-dev.5"


TARGETS = ("win-cuda", "win-cpu", "mac-arm64")


def engine_assets(target: str | None = None):
    """이 컴퓨터(또는 target — 폐쇄망용 파일 폴더를 다른 컴퓨터에서 만들 때)에 맞는 엔진 파일 이름·주소."""
    import platform
    mac = sys.platform == "darwin" if not target else target.startswith("mac")
    win = IS_WIN if not target else target.startswith("win")
    if win:
        t = "x86_64-pc-windows-msvc"
    elif mac and (target == "mac-arm64" or platform.machine() == "arm64"):
        t = "aarch64-apple-darwin"
    elif mac:
        t = "x86_64-apple-darwin"
    else:
        t = "x86_64-unknown-linux-gnu"
    ext = "zip" if win else "tar.xz"
    ours = t in BUILDS_TAGS                                               # 우리 빌드가 있는 대상
    b = f"hs-brush-cli-{t}.{ext}"
    base = f"https://github.com/{BRUSH_REPO}/releases/download/{BRUSH_TAG}/{b}"
    builds = f"https://github.com/{BUILDS_REPO}/releases/download/{BUILDS_TAGS.get(t)}/"

    def built(name, lic):
        f = f"{name}-{t}.{ext}"
        return dict(url=builds + f, name=f, license=lic, sha256=builds + f + ".sha256", tag=BUILDS_TAGS[t]) if ours else None
    return {
        "colmap": built("hs-colmap", "BSD-3-Clause"),
        "media": built("hs-media", "Apache-2.0"),
        "brush": dict(url=base, name=b, license="Apache-2.0", sha256=base + ".sha256", tag=BRUSH_TAG),
    }


def _net():
    """recon/hd_net.py (HTTPS 인증서) — build.py 처럼 studio.py 없이 불려도 찾게."""
    try:
        import hd_net
    except ModuleNotFoundError:
        rec = Path(__file__).resolve().parent.parent / "recon"
        if not rec.is_dir():
            raise
        sys.path.insert(0, str(rec))
        import hd_net
    return hd_net


INSTALL = {"state": "idle", "kind": None, "done": 0, "total": 0, "error": None}


def _download(url: str, dst: Path, kind: str):
    import urllib.request

    hd_net = _net()
    req = urllib.request.Request(url, headers={"User-Agent": "HSpatialStudio"})
    with hd_net.urlopen(req, timeout=60) as r, open(dst, "wb") as f:
        INSTALL.update(kind=kind, done=0, total=int(r.headers.get("Content-Length") or 0))
        while chunk := r.read(1 << 20):
            f.write(chunk)
            INSTALL["done"] += len(chunk)


def _extract(arc: Path, dest: Path):
    import tarfile
    import zipfile
    tmp = dest.with_name(dest.name + "_tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    if arc.suffix == ".zip":
        with zipfile.ZipFile(arc) as z:
            z.extractall(tmp)
    else:
        with tarfile.open(arc) as t:
            t.extractall(tmp, filter="data") if sys.version_info >= (3, 12) else t.extractall(tmp)
    for junk in list(tmp.rglob("._*")):                                 # 맥에서 묶을 때 딸려 온 보조 파일
        if junk.is_file():
            junk.unlink()
    items = [x for x in tmp.iterdir() if x.name != "__MACOSX"]
    root = items[0] if len(items) == 1 and items[0].is_dir() and items[0].suffix != ".app" else tmp     # 맨 위 폴더 하나면 벗겨냄
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(root), dest)
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    if not IS_WIN:
        for f in dest.rglob("*"):
            if f.is_file() and not f.is_symlink() and (f.name in ("colmap", "brush_app", "brush-cli", "hs-media") or f.parent.name in ("bin", "MacOS")):
                f.chmod(f.stat().st_mode | 0o111)


def install_engines():
    """없는 엔진만 engines/ 에 풂. 받을 파일이 packages 폴더(netcfg)에 있으면 그것을 쓰고, 없으면 내려받음(오프라인이면 안 받음).
    진행 상황은 INSTALL."""
    import hashlib
    import urllib.request

    hd_net = _net()
    import netcfg
    INSTALL.update(state="running", error=None)
    try:
        eng = app_dir() / "engines"
        eng.mkdir(exist_ok=True)
        todo = [(k, engine_assets()[k]) for k, finder in (("colmap", find_colmap), ("brush", find_brush), ("media", find_media)) if not finder() and engine_assets()[k]]
        missing = [a["name"] for _, a in todo if not netcfg.find_package(a["name"])]
        if missing and netcfg.offline():
            raise RuntimeError(tr("오프라인 설정이라 내려받지 않습니다. 이 파일을 폴더에 두고 '폴더에서 설치'를 누르세요: ",
                                  "Offline mode is on, so nothing is downloaded. Put these files in a folder and choose 'Install from folder': ")
                               + ", ".join(missing))
        for kind, a in todo:
            local = netcfg.find_package(a["name"])
            arc = eng / a["name"]
            want = None
            if local:
                tagf = local.with_name(local.name + ".tag")   # build.py --packages 가 적어 둔 태그 — 옛 판 폴더면 깔지 않음
                have = tagf.read_text(encoding="utf-8").strip() if tagf.is_file() else None
                if have and a.get("tag") and have != a["tag"]:
                    raise RuntimeError(tr(f"폴더의 {a['name']} 은(는) 옛 판({have})입니다. 이 버전에는 {a['tag']} 이(가) 필요합니다.",
                                          f"{a['name']} in the folder is an older build ({have}); this version needs {a['tag']}."))
                INSTALL.update(kind=kind, done=0, total=local.stat().st_size)
                shutil.copyfile(local, arc)
                INSTALL["done"] = INSTALL["total"]
                side = local.with_name(local.name + ".sha256")
                if side.is_file():
                    want = side.read_text(encoding="utf-8").split()[0]
            else:
                _download(a["url"], arc, kind)
                if a.get("sha256"):
                    want = hd_net.urlopen(urllib.request.Request(a["sha256"], headers={"User-Agent": "HSpatialStudio"}), timeout=30).read().decode().split()[0]
            if want:
                got = hashlib.sha256(arc.read_bytes()).hexdigest()
                if want.lower() != got.lower():
                    arc.unlink()
                    raise RuntimeError(tr(f"{a['name']} 검증 실패 (sha256 불일치)", f"{a['name']} verification failed (sha256 mismatch)"))
            _extract(arc, eng / kind)
            arc.unlink()
        INSTALL.update(state="done", kind=None)
    except Exception as e:  # noqa: BLE001
        msg = str(e)
        if not netcfg.offline():
            msg += tr(" — 인터넷이 없으면 받을 파일을 폴더에 두고 '폴더에서 설치'를 누르세요.",
                      " — Without internet, put the files in a folder and choose 'Install from folder'.")
        INSTALL.update(state="failed", error=msg)


def describe():
    import netcfg
    return {"colmap": find_colmap(), "brush": find_brush(), "media": find_media(), "platform": sys.platform, "nvidia": has_nvidia(),
            "install": dict(INSTALL), "assets": engine_assets(), "net": netcfg.get()}
