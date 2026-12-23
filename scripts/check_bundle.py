#!/usr/bin/env python3
"""Check that a built program folder contains only the allowed third-party components.

    python scripts/check_bundle.py <folder> [<folder> ...]

Run at the end of every build. It fails (exit code 1) when
  - a native library is not on the allowed list below (a new one must be reviewed and added on purpose),
  - a binary carries the marker of a component that is not allowed, or build options that are not allowed,
  - an engine folder has no license texts.
What a library says about its own license is not used.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

NATIVE = (".dylib", ".so", ".dll", ".pyd", ".exe")

# Native library names (lower case, version numbers and hashes removed) that may be in a build.
ALLOWED = {
    # program, Python, PyInstaller
    "hspatialstudio", "python", "python3", "python312", "libpython3.12", "vcruntime140", "vcruntime140_1", "msvcp140", "msvcp140_1",
    "msvcp140_2", "msvcp140_atomic_wait", "msvcp140_codecvt_ids", "vcruntime140_threads", "concrt140", "vcomp140", "ucrtbase", "libcrypto", "libssl", "libffi", "libsqlite3", "sqlite3", "liblzma", "libbz2", "libz",
    "libmpdec", "libncursesw", "libreadline", "libexpat", "tcl86t", "tk86t", "zlib1", "libintl",
    # FFmpeg (LGPL build, dynamically linked) for PyAV
    "libavcodec", "libavdevice", "libavfilter", "libavformat", "libavutil", "libswresample", "libswscale",
    "avcodec", "avdevice", "avfilter", "avformat", "avutil", "swresample", "swscale",
    # NumPy / SciPy / scikit-image / Pillow and what their wheels carry
    "libopenblas", "libscipy_openblas", "libscipy_openblas64_", "libgfortran", "libquadmath", "libgcc_s", "libgcc_s_seh", "libwinpthread",
    "libomp", "libiomp5", "msvcp140-", "libjpeg", "libpng16", "libtiff", "libwebp", "libwebpmux", "libwebpdemux", "libsharpyuv", "liblcms2",
    "libopenjp2", "libfreetype", "libharfbuzz", "libbrotlicommon", "libbrotlidec", "libxcb", "libxau", "libavif", "libz.1.3.1.zlib-ng",
    # ONNX Runtime
    "libonnxruntime", "onnxruntime", "onnxruntime_providers_shared", "onnxruntime_providers_cuda", "onnxruntime_pybind11_state",
    "directml", "libonnxruntime_providers_shared",
    # pywebview (Windows: WebView2 loader and pythonnet)
    "webview2loader", "microsoft.web.webview2.core", "microsoft.web.webview2.winforms", "python.runtime", "clrloader", "nethost", "webbrowserinterop.x64", "webbrowserinterop.x86",
    # engines
    "colmap", "brush-cli", "hs-media",
}

# Markers of components and build options that must not be in a build.
FORBIDDEN = [rb"--enable-gpl", rb"--enable-nonfree", rb"SiftMatchGPU", rb"GlobalUtil", rb"PyramidGL", rb"LSD Error", rb"CGAL ERROR",
             rb"cholmod_l?_super_numeric", rb"cholmod_l?_updown", rb"cholmod_l?_sdmult", rb"SuiteSparseQR_factorize", rb"spqr_assemble",
             rb"x265 \[info\]", rb"libx26[45]", rb"libmp3lame",
             rb"hevc native decoder", rb"Decoding VPS", rb"VVC_MAX_TILES_PER_AU", rb"libde265", rb"libheif"]
FORBIDDEN_RE = re.compile(b"|".join(b"(?:" + m + b")" for m in FORBIDDEN))


def base_name(p: Path) -> str:
    n = p.name.lower()
    for ext in NATIVE:
        if ext in n:
            n = n.split(ext)[0]
    n = re.sub(r"\.cpython-.*$|\.abi3$|\.cp3\d+-.*$", "", n)
    n = re.sub(r"-[0-9a-f]{16,}$", "", n)                # delvewheel hash
    n = re.sub(r"([-._]\d+)+$", "", n)                   # version numbers
    return n


def is_native(p: Path) -> bool:
    if p.suffix.lower() in NATIVE or ".so." in p.name or ".dylib" in p.name:
        return True
    if p.suffix or p.stat().st_size < 4096:
        return False
    with open(p, "rb") as f:
        head = f.read(4)
    return head in (b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe", b"\x7fELF") or head[:2] == b"MZ"


def is_python_module(p: Path) -> bool:
    return bool(re.search(r"\.(cpython-\d+[\w-]*|abi3|cp3\d+-[\w]+)\.(so|pyd)$", p.name.lower())) or p.suffix.lower() == ".pyd"


def check(root: Path) -> list:
    bad = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink() or not is_native(p):
            continue
        rel = p.relative_to(root)
        if not is_python_module(p) and base_name(p) not in ALLOWED:
            bad.append(f"not on the allowed list: {rel}")
        data = p.read_bytes()
        m = FORBIDDEN_RE.search(data)
        if m:
            bad.append(f"marker {m.group(0).decode('latin1')!r} in {rel}")
    for eng in root.rglob("engines/*"):
        if eng.is_dir() and not any(f.is_file() and re.search(r"licen[sc]e|copying|notice", f.name, re.I) for f in eng.rglob("*")):
            bad.append(f"no license texts in {eng.relative_to(root)}")
    return bad


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    code = 0
    for a in argv:
        root = Path(a)
        if not root.is_dir():
            print(f"{a}: not a folder")
            code = 1
            continue
        bad = check(root)
        for b in bad:
            print(f"{a}: {b}")
        print(f"{a}: {'FAILED, ' + str(len(bad)) + ' problem(s)' if bad else 'ok'}")
        code = code or bool(bad)
    return int(code)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
