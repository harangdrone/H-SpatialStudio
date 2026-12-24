"""
H-Spatial Studio 실행 파일 · 설치 파일 만들기

  python build.py                    → dist/HSpatialStudio/ (윈도) 또는 dist/HSpatialStudio.app (맥)
  python build.py --engines          → 위 + COLMAP(공식) · Brush(하랑드론 포크 릴리스)를 받아 안에 넣음 (설치 파일용)
  python build.py --engines --installer
                                     → 윈도: dist/HSpatialStudio-Setup-<버전>.exe (Inno Setup)
                                       맥  : dist/HSpatialStudio-<버전>-macos-arm64.dmg
  python build.py --engines --models --installer
                                     → 위 + 자동 분류 모델(약 880 MB)도 넣음 — 인터넷 없이 설치·실행하는 설치 파일
  python build.py --packages <폴더> [--target win-cuda|win-cpu|mac-arm64]
                                     → 프로그램은 만들지 않고, 인터넷 없는 컴퓨터로 옮길 엔진 압축 파일(+ .sha256)·분류 모델을
                                       폴더에 받음. 그 컴퓨터에서 '폴더에서 설치'(또는 연결 설정의 폴더)로 고르면 내려받지 않고 씀
  화면 언어(영어 · 한국어)는 프로그램 안에서 바꿈 — 설치 파일은 하나

COLMAP 은 공식 GitHub Releases 에서 그대로, Brush 는 하랑드론 포크(harangdrone/H-Spatial-Brush) 릴리스에서 받아(sha256 확인)
넣고, 라이선스 파일을 함께 둠.
"""
from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RECON = ROOT / "recon"
NAME = "HSpatialStudio"
IS_WIN, IS_MAC = sys.platform.startswith("win"), sys.platform == "darwin"

for _s in (sys.stdout, sys.stderr):   # 윈도 콘솔·리디렉션 인코딩에서 한글 출력이 죽지 않게
    try:
        _s.reconfigure(errors="replace")
    except Exception:  # noqa: BLE001
        pass


def version() -> str:
    return re.search(r'VERSION = "([^"]+)"', (HERE / "studio.py").read_text(encoding="utf-8")).group(1)


def make_icons(build: Path):
    """앱 아이콘(assets/icon-*.png) → .ico · .icns. 16 px 만 작은 크기용 그림."""
    from PIL import Image
    im = Image.open(ROOT / "assets" / "icon-1024.png").convert("RGBA")
    small = [Image.open(ROOT / "assets" / f"icon-{n}.png").convert("RGBA") for n in (16,)]
    ico, icns = build / "icon.ico", build / "icon.icns"
    im.save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)], append_images=small)
    mac = Image.new("RGBA", (1024, 1024))                      # 맥 아이콘 틀: 1024 안에 824 (둘레 여백)
    mac.alpha_composite(im.resize((824, 824), Image.LANCZOS), (100, 100))
    try:
        mac.save(icns)
    except Exception:  # noqa: BLE001
        icns = None
    return ico, icns


# 빌드에 넣지 않을 NVIDIA 런타임 DLL(onnxruntime 의 onnxruntime_providers_*.dll 은 우리 것이라 남김)
NVIDIA_DLL = re.compile(r"^(cudart|cublas|cublasLt|cufft|curand|cusparse|cusolver|cusolverMg|nvrtc|nvrtc-builtins|nvJitLink|cupti|"
                        r"cudnn[a-z_]*|nppc|nppi[a-z]*|npps|nvblas)64_\d+(_\d+)?\.dll$|^(nvinfer[a-z_]*|nvonnxparser)_\d+\.dll$", re.I)
WINDOWS_OWN = re.compile(r"(api-ms-win-.*|ucrtbase)\.dll$", re.I)   # Universal CRT: 윈도 10 이상에 들어 있음
NVIDIA_DIR = re.compile(r"NVIDIA GPU Computing Toolkit|[\\/]NVIDIA[\\/]CUDNN|[\\/]TensorRT", re.I)


def pyinstaller(dist: Path, build: Path, ext: Path | None = None):
    ico, icns = make_icons(build)
    sep = os.pathsep
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--onedir", "--windowed", "--name", NAME,
           "--paths", str(RECON), "--paths", str(HERE), "--add-data", f"{HERE / 'ui'}{sep}ui",
           "--icon", str(icns if (IS_MAC and icns) else ico),
           "--collect-all", "webview", "--collect-submodules", "av",
           "--hidden-import", "hd_finish", "--hidden-import", "hd_align", "--hidden-import", "hd_tiles", "--hidden-import", "hd_lod", "--hidden-import", "hd_partition",
           "--hidden-import", "hd_ply", "--hidden-import", "hd_colmap", "--hidden-import", "imu360",
           "--hidden-import", "hd_mesh", "--hidden-import", "hd_holes", "--hidden-import", "hd_texture", "--hidden-import", "hd_segment",
           "--hidden-import", "extensions", "--hidden-import", "hd_net", "--hidden-import", "certifi", "--collect-data", "certifi",
           "--collect-submodules", "skimage.measure", "--collect-all", "fast_simplification", "--collect-all", "onnxruntime",
           "--exclude-module", "PyInstaller", "--exclude-module", "altgraph", "--exclude-module", "macholib", "--exclude-module", "pefile",
           "--exclude-module", "win32ctypes", "--exclude-module", "setuptools", "--exclude-module", "pkg_resources", "--exclude-module", "_distutils_hack",
           "--exclude-module", "webview.__pyinstaller", "--exclude-module", "scipy.odr", "--exclude-module", "curses", "--exclude-module", "_curses", "--exclude-module", "_curses_panel", "--exclude-module", "readline", "--exclude-module", "tkinter", "--exclude-module", "matplotlib", "--exclude-module", "cv2",
           "--distpath", str(dist), "--workpath", str(build), "--specpath", str(build), str(HERE / "studio.py")]
    if IS_MAC:
        cmd += ["--osx-bundle-identifier", "com.hspatial.studio"]
    if ext:                    # 확장(hs_ext 패키지)이 든 폴더를 함께 — 없으면 지금 빌드 그대로
        if not (ext / "hs_ext" / "__init__.py").is_file():
            raise SystemExit(f"--with: {ext} 에 hs_ext 패키지가 없습니다")
        i = cmd.index(str(HERE / "studio.py"))
        cmd[i:i] = ["--paths", str(ext), "--hidden-import", "hs_ext", "--collect-all", "hs_ext"]
    print(" ".join(cmd))
    # NVIDIA DLL 은 넣지 않음(사용자 PC 에 깐 CUDA 12 · cuDNN 9 를 씀) — 빌드 PC 에 CUDA 가 깔려 있으면 PyInstaller 가
    # onnxruntime_providers_cuda.dll 의 의존 DLL 을 PATH 에서 집어 옴(12-17 윈도 시험: 앱 600 → 1,610 MB). PATH 에서 빼고, 남으면 지움.
    env = dict(os.environ)
    if ext:                    # PyInstaller 가 분석할 때 hs_ext 를 찾을 수 있게(--collect-all 은 빌드 파이썬에서 import 함)
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(ext), env.get("PYTHONPATH", "")) if p)
    if IS_WIN:
        env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if p and not NVIDIA_DIR.search(p))
    subprocess.check_call(cmd, env=env)
    app = dist / (NAME + ".app") if IS_MAC else dist / NAME
    if IS_WIN:
        gone = [f for f in app.rglob("*.dll") if NVIDIA_DLL.match(f.name)]
        for f in gone:
            f.unlink()
        print("NVIDIA DLL 뺌:", ", ".join(sorted(f.name for f in gone)) or "없음")
        # 윈도 10 · 11 이 제공하는 Universal CRT(api-ms-win-*.dll · ucrtbase.dll)는 넣지 않고 운영체제 것을 씀. 쓰지 않는 TensorRT 실행기도 뺌.
        # 다시 들어오면 scripts/check_bundle.py 가 멈춤(허용 목록에 없음).
        gone = [f for f in app.rglob("*.dll") if WINDOWS_OWN.match(f.name) or f.name.lower() == "onnxruntime_providers_tensorrt.dll"]
        for f in gone:
            f.unlink()
        print(f"운영체제 것을 쓰는 DLL · 안 쓰는 DLL 뺌: {len(gone)}개 —", ", ".join(sorted({f.name for f in gone})[:6]), "…" if len(gone) > 6 else "")
    # pywebview 의 빌드용 파일(PyInstaller 훅) — 앱은 쓰지 않음
    for d in [d for d in app.rglob("__pyinstaller") if d.is_dir()]:
        shutil.rmtree(d)
        print("빌드용 파일 뺌:", d.relative_to(app))
    # pywebview 가 싣고 오는 다른 플랫폼 파일을 뺌: 맥에는 윈도 DLL 전부, 윈도에는 안드로이드 파일 · 옛 IE 창용 x86 파일.
    # 윈도의 runtimes/win-arm64 · win-x64 · win-x86 은 셋 다 둠 — pywebview 가 창을 만들 때 세 폴더를 모두 찾고 하나라도 없으면 멈춤
    for lib in [d for d in app.rglob("webview/lib") if d.is_dir()]:
        drop = list(lib.iterdir()) if not IS_WIN else [lib / "pywebview-android.jar", lib / "WebBrowserInterop.x86.dll"]
        if IS_WIN:
            for r in ("win-arm64", "win-x64", "win-x86"):
                if not (lib / "runtimes" / r).is_dir():
                    raise SystemExit(f"pywebview 의 runtimes/{r} 폴더가 없습니다 — 창이 열리지 않습니다")
        for f in drop:
            if f.is_dir():
                shutil.rmtree(f)
            elif f.exists():
                f.unlink()
        print("pywebview: 다른 플랫폼 파일 뺌 —", ", ".join(sorted(f.name for f in drop)))
    # 엔진·문서가 놓일 곳: 윈도 = 실행 파일 옆, 맥 = .app/Contents/MacOS (실행 파일 옆)
    home = app / "Contents" / "MacOS" if IS_MAC else app
    (home / "engines").mkdir(exist_ok=True)
    for f in ("README.md", "THIRD_PARTY.md", "README.ko.md", "THIRD_PARTY.ko.md"):
        shutil.copy(HERE / f, home / f)
    for f in ("LICENSE", "NOTICE"):
        if (ROOT / f).is_file():
            shutil.copy(ROOT / f, home / f)
    # FFmpeg(PyAV 안) 라이선스 원문 · 빌드 내용 — 하랑드론 빌드(H-Spatial-Builds)의 PyAV 에만 들어 있음. 다른 PyAV 면 빌드를 멈춤
    import av
    lic = Path(av.__file__).resolve().parent / "ffmpeg-licenses"
    if not (lic / "FFMPEG-BUILD.txt").is_file():
        raise SystemExit("이 PyAV 는 H-Spatial-Builds 빌드가 아닙니다 — app/requirements.txt 대로 다시 설치하세요")
    shutil.copytree(lic, home / "licenses" / "ffmpeg", dirs_exist_ok=True)
    python_licenses(home / "licenses" / "python")
    # COLMAP · PyAV 묶음(H-Spatial-Builds r1)에 딸린 추가 고지 — 그 릴리스의 ADDITIONAL-NOTICES.txt 와 같은 파일
    shutil.copy(HERE / "license-texts" / "builds" / "ADDITIONAL-NOTICES-r1.txt", home / "licenses" / "ADDITIONAL-NOTICES.txt")
    # faiss(COLMAP 안)가 소스에서 이름을 든 프로젝트의 고지 — H-Spatial-Builds 의 licenses/faiss-adapted-code.txt 와 같은 파일
    shutil.copy(HERE / "license-texts" / "builds" / "faiss-adapted-code.txt", home / "licenses" / "faiss-adapted-code.txt")
    if IS_WIN:
        windows_notices(app, home / "licenses")
    return app, home


WEBVIEW2_VERSION = "1.0.3856.49"                        # app/license-texts/windows/ 의 WebView2 글이 맞는 DLL 버전
MS_RUNTIME = ("The msvcp140*.dll, vcruntime140*.dll, vcomp140.dll and concrt140.dll files in this program are the Microsoft Visual C++ "
              "runtime, as they come with Python and the Python packages of this program, distributed under the Microsoft Visual Studio license "
              "terms for distributable code. These files are Microsoft software and are not covered by the open source licenses of this program. "
              "You may use and pass them on only unmodified and together with this program. You may not reverse engineer, decompile or disassemble "
              "them, except where the law allows it, or remove Microsoft's notices. By using or passing on these files you agree to these terms.\n")


def windows_notices(app: Path, out: Path):
    """윈도 설치 폴더의 Microsoft 파일 고지: Visual C++ 런타임 문장, WebView2 SDK 글(DLL 버전이 받아 둔 글의 버전과 같을 때만), .NET 글."""
    src = HERE / "license-texts" / "windows"
    out.mkdir(parents=True, exist_ok=True)
    (out / "microsoft-visual-cpp-runtime.txt").write_text(MS_RUNTIME, encoding="utf-8")
    cores = list(app.rglob("Microsoft.Web.WebView2.Core.dll"))
    if cores:
        if WEBVIEW2_VERSION.encode("utf-16-le") not in cores[0].read_bytes():
            raise SystemExit(f"WebView2 DLL 이 {WEBVIEW2_VERSION} 이 아닙니다 — 그 버전 NuGet 패키지의 LICENSE.txt · NOTICE.txt 를 app/license-texts/windows/ 에 다시 받고 WEBVIEW2_VERSION 을 고치세요")
        for f in app.rglob("WebView2Loader.dll"):          # 세 CPU 용 로더도 같은 버전이어야 같은 글로 덮임
            if WEBVIEW2_VERSION.encode("utf-16-le") not in f.read_bytes():
                raise SystemExit(f"{f.relative_to(app)} 이 {WEBVIEW2_VERSION} 이 아닙니다 — WebView2 글과 WEBVIEW2_VERSION 을 그 버전으로 맞추세요")
        (out / "microsoft-webview2.txt").write_text(
            f"Microsoft WebView2 SDK {WEBVIEW2_VERSION} (WebView2Loader.dll, Microsoft.Web.WebView2.*.dll)\n\n"
            + (src / "microsoft-webview2-LICENSE.txt").read_text(encoding="utf-8") + "\n\n"
            + (src / "microsoft-webview2-NOTICE.txt").read_text(encoding="utf-8"), encoding="utf-8")
    if any(app.rglob("nethost.dll")):
        shutil.copy(src / "microsoft-dotnet-LICENSE.txt", out / "microsoft-dotnet.txt")


# 빌드에만 쓰고 설치 파일에 들어가지 않는 것. PyInstaller 는 부트로더 · 실행 시 훅이 들어가므로 글을 넣음
NEEDS_EXTRA = {"scipy", "numpy", "pywebview", "fast-simplification", "pillow", "packaging", "onnxruntime", "onnxruntime-gpu"}      # 안에 다른 프로젝트 코드가 들어 있고 그 글이 휠에 없는 패키지
BUILD_ONLY = {"altgraph", "macholib", "pefile", "pywin32-ctypes", "pip", "wheel", "pyinstaller-hooks-contrib", "setuptools"}   # 앱에 파일이 없는 것
# 휠에 라이선스 글이 없는 패키지 가운데, 같은 프로젝트의 다른 패키지 글을 쓰는 것 — (이름, 버전) → 글이 든 패키지 이름.
# 버전이 바뀌면 빌드가 멈춤: 새 버전의 휠 · 저장소를 다시 확인하고 고칠 것.
SAME_PROJECT = {("pyobjc-core", "13.1"): "pyobjc-framework-Cocoa", ("pyobjc-framework-Security", "13.1"): "pyobjc-framework-Cocoa",
                ("pyobjc-framework-UniformTypeIdentifiers", "13.1"): "pyobjc-framework-Cocoa"}
LIC_NAME = re.compile(r"^(licen[sc]e|copying|notice|authors|copyright|third.?party)", re.I)


def python_licenses(out: Path):
    """빌드 파이썬에 깔린 패키지(빌드 도구 빼고)의 라이선스 글을 설치 폴더 licenses/python/<패키지>-<버전>/ 에 그대로 복사,
    Python 자체의 LICENSE.txt 도. 글이 없는 패키지는 메타데이터만 보고 표준 글을 넣지 않고 빌드를 멈춤 — 소스 · 저장소를 확인한 것만 예외 목록(SAME_PROJECT ·
    app/license-texts/python/)에 버전과 함께 올림."""
    from importlib import metadata
    out.mkdir(parents=True, exist_ok=True)
    missing, n, later, done = [], 0, [], {}
    for d in sorted(metadata.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
        name = d.metadata["Name"] or ""
        if not name or name.lower().replace("_", "-") in BUILD_ONLY or name.lower() == "hs-ext":
            continue
        got = []
        for f in d.files or []:
            parts = f.parts
            if not parts or not parts[0].endswith((".dist-info", ".egg-info")):
                continue
            if "__pycache__" in parts or parts[-1].endswith((".pyc", ".pyo")):      # 설치할 때 생긴 컴파일 파일은 글이 아님
                continue
            if LIC_NAME.match(parts[-1]) or "licenses" in parts[1:-1] or "license_files" in parts[1:-1]:
                src = Path(d.locate_file(f))
                if src.is_file():
                    got.append((src, "_".join(parts[1:])))
        if not got:                                    # 패키지 폴더 맨 위에 둔 글(onnxruntime 의 LICENSE · ThirdPartyNotices.txt)
            tops = {f.parts[0] for f in d.files or [] if len(f.parts) > 1 and not f.parts[0].endswith((".dist-info", ".egg-info", ".data"))}
            for t in sorted(tops):
                td = Path(d.locate_file(t))
                if td.is_dir():
                    got += [(f, f"{t}_{f.name}") for f in sorted(td.iterdir()) if f.is_file() and LIC_NAME.match(f.name)]
        dst = out / f"{name}-{d.version}"
        if not got:
            later.append((name, d, dst))
            continue
        dst.mkdir(exist_ok=True)
        for src, as_name in got:
            shutil.copy(src, dst / as_name)
        done[name] = dst
        n += 1
    # 패키지 안에 든 다른 프로젝트 코드의 글 — 휠에는 없어 소스 묶음 · 저장소에서 받아 둔 것(app/license-texts/python-extra/<패키지>-<버전>/).
    # NEEDS_EXTRA 의 패키지는 깔린 버전의 폴더가 없으면 멈춤(버전을 올리면 글을 다시 받아 확인해야 함).
    norm = lambda x: x.lower().replace("_", "-")
    for d in metadata.distributions():
        name = d.metadata["Name"] or ""
        if norm(name) not in NEEDS_EXTRA:
            continue
        extra = next((e for e in (HERE / "license-texts" / "python-extra").iterdir() if norm(e.name) == norm(f"{name}-{d.version}")), None)
        if not extra or name not in done:
            missing.append(f"{name} {d.version} 안에 든 코드의 글(app/license-texts/python-extra/{name}-{d.version}/)")
            continue
        shutil.copytree(extra, done[name] / "bundled", dirs_exist_ok=True)
    for name, d, dst in later:                             # 글이 들어 있지 않은 패키지 — 소스 · 저장소를 확인해 예외 목록에 올린 것(버전까지 같을 때)만
        kept = HERE / "license-texts" / "python" / f"{name}-{d.version}"
        same = done.get(SAME_PROJECT.get((name, d.version), ""))
        if kept.is_dir():                                  # 저장소에서 받아 둔 글(app/license-texts/python/<패키지>-<버전>/)
            shutil.copytree(kept, dst, dirs_exist_ok=True)
        elif same:                                         # 같은 프로젝트의 다른 패키지에 든 글
            shutil.copytree(same, dst, dirs_exist_ok=True)
            (dst / "NOTE.txt").write_text(f"{name} {d.version} ships no license file; the files here are those of {same.name}, a package of the same project.\n", encoding="utf-8")
        else:
            missing.append(f"{name} {d.version}")
            continue
        n += 1
    py = [p for p in (Path(sys.base_prefix) / "LICENSE.txt", Path(sys.base_prefix) / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "LICENSE.txt",
                      Path(sys.base_prefix) / "LICENSE") if p.is_file()]
    if not py:
        missing.append("Python (LICENSE.txt)")
    else:
        (out / f"Python-{sys.version.split()[0]}").mkdir(exist_ok=True)
        shutil.copy(py[0], out / f"Python-{sys.version.split()[0]}" / "LICENSE.txt")
        # Python 에 포함된 다른 코드의 고지(그 판의 Doc/license.rst · 소스 파일 머리)와 딸려 오는 라이브러리(OpenSSL · SQLite 등)의 글 —
        # app/license-texts/python-runtime/<판>/ 의 common(있으면) + 이 운영체제 폴더. 판이 바뀌면 폴더가 없어 빌드가 멈춤:
        # 그 판의 소스 · 설치본에 든 라이브러리 판을 확인해 새로 받아야 함.
        ver = sys.version.split()[0]
        runtime = HERE / "license-texts" / "python-runtime" / ver
        osdir = runtime / ("windows" if IS_WIN else "macos")
        if not osdir.is_dir() or not any(osdir.iterdir()):
            missing.append(f"Python {ver} 과 딸린 라이브러리의 글(app/license-texts/python-runtime/{ver}/{osdir.name}/)")
        else:
            for d in (runtime / "common", osdir):
                for f in sorted(d.iterdir()) if d.is_dir() else []:
                    shutil.copy(f, out / f"Python-{ver}" / f.name)
            if not any((out / f"Python-{ver}").glob("python-*-license.rst")):
                missing.append(f"Python {ver} 의 Doc/license.rst")
    mpl = []                                               # MPL-2.0: 고치지 않고 쓰는 패키지의 버전과 그 버전 소스 주소
    for d in metadata.distributions():
        lic = " ".join([d.metadata.get("License-Expression") or "", (d.metadata.get("License") or "")[:60]] + (d.metadata.get_all("Classifier") or []))
        if re.search(r"\bMPL\b|Mozilla Public", lic) and (d.metadata["Name"] or "").lower() not in BUILD_ONLY:
            mpl.append(f"{d.metadata['Name']} {d.version}: https://pypi.org/project/{d.metadata['Name']}/{d.version}/#files")
    for f in sorted(out.glob("*/bundled/MPL-2.0-SOURCES.txt")):   # 패키지 안에 든 MPL-2.0 파일(그 패키지의 추가 고지 폴더에 적어 둔 주소)
        mpl += [x for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    (out / "MPL-2.0-SOURCES.txt").write_text("Packages, and parts of packages, under the Mozilla Public License 2.0, used unmodified. The source of the version in this program:\n"
                                             + "".join(f"  {x}\n" for x in sorted(mpl)), encoding="utf-8")
    for f in sorted(out.rglob("*")):                       # 뽑아 둔 고지(파일 머리 · 주석)가 제목만 있고 비어 있으면 멈춤
        if f.is_file() and f.name.endswith((".header.txt", ".notice.txt")):
            body = [x for x in f.read_text(encoding="utf-8", errors="replace").splitlines()[1:] if x.strip()]
            if len(body) < 2:
                missing.append(f"빈 고지 {f.relative_to(out)}")
    if missing:
        raise SystemExit("라이선스 글이 없는 패키지: " + ", ".join(missing) + " — 글을 찾아 넣거나 빌드에서 빼세요")
    print(f"파이썬 패키지 라이선스: {n}개 패키지 → {out}")


def check_bundle(app: Path):
    """넣어도 되는 부품만 들어 있는지(scripts/check_bundle.py) — 걸리면 빌드를 멈춤. 설치 파일을 만들기 전에 부름."""
    # HD_RELEASE=1: 넘겨줄 묶음 — 개인 폴더 경로가 든 파일 · 시험 빌드 엔진이 있으면 멈춤
    extra = ["--release"] if os.environ.get("HD_RELEASE") == "1" else []
    subprocess.check_call([sys.executable, str(ROOT / "scripts" / "check_bundle.py"), "--notices", *extra, str(app)])


def bundle_engines(home: Path):
    """COLMAP · hs-media(H-Spatial-Builds 릴리스) · Brush(하랑드론 포크 릴리스)를 받아 engines/ 에."""
    sys.path.insert(0, str(HERE))
    import engines
    engines.app_dir = lambda: home                         # 받은 엔진을 만들 프로그램 폴더에 풀도록
    for k in ("HD_COLMAP", "HD_BRUSH", "HD_MEDIA"):        # 빌드하는 컴퓨터의 시험용 설정을 따라가지 않게
        os.environ.pop(k, None)
    engines.install_engines()
    if engines.INSTALL["state"] != "done":
        raise SystemExit("엔진 받기 실패: " + str(engines.INSTALL["error"]))
    e = home / "engines"
    c, b, m = engines.find_colmap(), engines.find_brush(), engines.find_media()
    print("COLMAP:", c, "\nBrush :", b, "\nhs-media:", m)
    if not all(x and Path(x).resolve().is_relative_to(e.resolve()) for x in (c, b, m)):   # 이 컴퓨터에 깔린 다른 COLMAP 을 집지 않게
        raise SystemExit("엔진을 찾지 못했습니다")
    return c, b


def build_brush(home: Path, work: Path):
    """(개발용) 하랑드론 포크 Brush 를 소스에서 직접 빌드해 engines/brush/ 에 넣음 — 릴리스 대신 포크의 다른 브랜치·커밋을 시험할 때.
    기본은 engines.BRUSH_TAG, HD_BRUSH_REF 환경 변수로 바꿀 수 있음. Rust(cargo) 필요."""
    sys.path.insert(0, str(HERE))
    import engines
    ref = os.environ.get("HD_BRUSH_REF") or engines.BRUSH_TAG
    src = work / "brush-src"
    if not (src / ".git").exists():
        src.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["git", "init", "-q"], cwd=src)
        subprocess.check_call(["git", "remote", "add", "origin", f"https://github.com/{engines.BRUSH_REPO}.git"], cwd=src)
    subprocess.check_call(["git", "fetch", "-q", "--depth", "1", "origin", ref], cwd=src)
    subprocess.check_call(["git", "checkout", "-q", "--force", "FETCH_HEAD"], cwd=src)
    subprocess.check_call(["git", "clean", "-qfd"], cwd=src)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=src, text=True).strip()
    env = dict(os.environ, CARGO_TARGET_DIR=str(work / "brush-target"))
    subprocess.check_call(["cargo", "build", "--release", "--locked", "-p", "brush-cli"], cwd=src, env=env)
    exe = "brush-cli.exe" if IS_WIN else "brush-cli"
    out = home / "engines" / "brush"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    shutil.copy2(work / "brush-target" / "release" / exe, out / exe)
    for f in ("LICENSE", "CHANGES.md"):
        shutil.copy2(src / f, out / f)
    (out / "SOURCE.txt").write_text(
        f"H-Spatial build of Brush (Apache-2.0)\nSource: https://github.com/{engines.BRUSH_REPO} commit {commit} ({ref})\n"
        "Upstream: https://github.com/ArthurBrussee/brush\nChanges: see CHANGES.md\n", encoding="utf-8")
    print("Brush 빌드:", out / exe)
    return out / exe


def inno_setup(app: Path, dist: Path, ver: str, build: Path):
    iss = HERE / "installer" / "HSpatialStudio.iss"
    # winget 의 사용자 설치는 %LOCALAPPDATA%\Programs\Inno Setup 6 (PATH 에 안 들어감)
    places = [r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe", r"C:\Program Files\Inno Setup 6\ISCC.exe"]
    if os.environ.get("LOCALAPPDATA"):
        places.append(str(Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Inno Setup 6" / "ISCC.exe"))
    iscc = shutil.which("iscc") or next((p for p in places if Path(p).exists()), None)
    if not iscc:
        raise SystemExit("Inno Setup(ISCC.exe)이 없습니다 — https://jrsoftware.org/isinfo.php")
    subprocess.check_call([iscc, f"/DAppVersion={ver}", f"/DSourceDir={app}", f"/DOutDir={dist}",
                           f"/DIconFile={build / 'icon.ico'}", str(iss)])


def dmg(app: Path, dist: Path, ver: str):
    import plistlib                                  # PyInstaller 는 Info.plist 버전을 0.0.0 으로 둠 → 앱 버전으로(Finder '정보 가져오기')
    # 고지 글 폴더는 Contents/Resources 에 두고 Contents/MacOS 에는 링크만 — 실행 파일 자리에 '이름-1.2.3' 같은 폴더가 있으면 codesign 이 앱으로 잘못 읽어 멈춤
    lic, res = app / "Contents" / "MacOS" / "licenses", app / "Contents" / "Resources" / "licenses"
    if lic.is_dir() and not lic.is_symlink():
        if res.exists():
            raise SystemExit(f"이미 있음: {res}")
        shutil.move(str(lic), str(res))
        os.symlink("../Resources/licenses", lic)
    pl = app / "Contents" / "Info.plist"
    info = plistlib.loads(pl.read_bytes())
    info["CFBundleShortVersionString"] = info["CFBundleVersion"] = ver
    pl.write_bytes(plistlib.dumps(info))
    out = dist / f"{NAME}-{ver}-macos-{platform.machine()}.dmg"
    stage = dist / "dmg"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir()
    shutil.copytree(app, stage / app.name, symlinks=True)
    os.symlink("/Applications", stage / "Applications")
    subprocess.check_call(["codesign", "--force", "--deep", "--sign", "-", str(stage / app.name)])   # 임시 서명(인증서 없음)
    subprocess.check_call(["hdiutil", "create", "-volname", "H-Spatial Studio", "-srcfolder", str(stage), "-ov", "-format", "UDZO", str(out)])
    shutil.rmtree(stage, ignore_errors=True)
    return out


def fetch_packages(out: Path, target: str | None):
    """폐쇄망용 파일 폴더 — 엔진 압축 파일과 .sha256(Brush), 분류 모델 파일. 이미 있는 파일은 크기·해시가 맞으면 건너뜀."""
    import hashlib
    import urllib.request
    sys.path.insert(0, str(RECON))
    import engines
    import hd_segment
    out.mkdir(parents=True, exist_ok=True)
    for kind, a in engines.engine_assets(target).items():
        if not a:
            print(f"{kind}: 이 대상에는 받을 파일이 없음")
            continue
        dst = out / a["name"]
        want = None
        if a.get("sha256"):   # 엔진 파일 이름은 태그와 상관없이 같음 → 폴더에 남은 옛 판은 해시로 가려 다시 받음
            want = urllib.request.urlopen(urllib.request.Request(a["sha256"], headers={"User-Agent": "HSpatialStudio"}), timeout=30).read().decode()
        ok = lambda: not want or hashlib.sha256(dst.read_bytes()).hexdigest().lower() == want.split()[0].lower()  # noqa: E731
        if dst.is_file() and not ok():
            print("옛 판이라 다시 받음:", dst.name)
            dst.unlink()
        if not dst.is_file():
            print("받는 중", a["url"])
            engines._download(a["url"], dst, kind)
            if not ok():
                dst.unlink()
                raise SystemExit(f"{a['name']} sha256 불일치")
        if want:
            (out / (a["name"] + ".sha256")).write_text(want, encoding="utf-8")
        if a.get("tag"):
            (out / (a["name"] + ".tag")).write_text(a["tag"] + "\n", encoding="utf-8")
        print("ok", dst, a.get("tag") or "")
    hd_segment.download_models(out)
    print("완료:", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", action="store_true", help="COLMAP · Brush · hs-media 를 넣음")
    ap.add_argument("--brush-src", action="store_true", help="(개발용) Brush 를 하랑드론 포크 소스에서 직접 빌드해 넣음(릴리스 대신, HD_BRUSH_REF)")
    ap.add_argument("--installer", action="store_true", help="설치 파일(윈도 .exe · 맥 .dmg)까지")
    ap.add_argument("--models", action="store_true", help="자동 분류 모델(약 880 MB)도 engines/seg 에 넣음")
    ap.add_argument("--packages", metavar="DIR", help="프로그램은 만들지 않고 폐쇄망용 엔진·모델 파일만 DIR 에 받음")
    ap.add_argument("--with", dest="ext", metavar="DIR", help="확장(hs_ext 패키지)이 든 폴더를 함께 빌드 — 없으면 공개 판 그대로")
    ap.add_argument("--target", choices=("win-cuda", "win-cpu", "mac-arm64"), help="--packages 대상(기본: 이 컴퓨터)")
    a = ap.parse_args()
    if a.packages:
        return fetch_packages(Path(a.packages), a.target)
    dist, build = ROOT / "dist", ROOT / "build"
    for d in (dist, build):
        shutil.rmtree(d, ignore_errors=True)
    build.mkdir(parents=True)
    ver = version()
    app, home = pyinstaller(dist, build, Path(a.ext).resolve() if a.ext else None)
    if a.engines:
        bundle_engines(home)
    if a.brush_src:
        build_brush(home, ROOT / "build-cache")
    if a.models:
        sys.path.insert(0, str(RECON))
        import hd_segment
        hd_segment.download_models(home / "engines" / "seg")
    check_bundle(app)
    if a.installer:
        if IS_WIN:
            inno_setup(app, dist, ver, build)
        elif IS_MAC:
            print("만듦:", dmg(app, dist, ver))
    else:
        tag = {"Windows": "windows-x64", "Darwin": "macos-" + platform.machine()}.get(platform.system(), platform.system().lower())
        shutil.make_archive(str(dist / f"{NAME}-{ver}-{tag}"), "zip", dist, app.name)
    print("완료:", app)


if __name__ == "__main__":
    main()
