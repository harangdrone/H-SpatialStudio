#!/usr/bin/env python3
"""Check that a built program folder contains only the allowed third-party components.

    python tools/check_bundle.py [--licenses] [--no-local-paths] <folder> [<folder> ...]

Run at the end of every build, before anything is uploaded. It fails (exit code 1) when
  - a native library is not on the allowed list below (a new one must be reviewed and added on purpose),
  - a binary carries the marker of a component that is not allowed, or build options that are not allowed,
  - an engine folder has no license texts, a COLMAP package (--licenses) lacks one of the required license files,
    or FFmpeg libraries come without the LGPL text and the build notes.
With --no-local-paths it also fails when a file (native or not) carries a path of the build machine: a home folder,
the name of the user who runs the check, or a Homebrew folder.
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
    "libmpdec", "libncursesw", "libexpat", "tcl86t", "tk86t", "zlib1", "libintl",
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

# Python extension modules (.so / .pyd) are allowed by the top-level package they belong to.
PY_PACKAGES = {"lib-dynload", "numpy", "fast_simplification", "scipy", "skimage", "PIL", "av", "onnxruntime", "webview", "objc", "AppKit", "Foundation", "CoreFoundation",
               "WebKit", "Quartz", "Security", "UniformTypeIdentifiers", "PyObjCTools", "clr_loader", "pythonnet", "cffi", "_cffi_backend",
               "charset_normalizer", "yaml", "markupsafe", "certifi", "tifffile", "imageio", "lazy_loader", "networkx", "packaging",
               "bottle", "proxy_tools", "typing_extensions", "win32", "win32com", "pywin32_system32", "pythonwin", "pywintypes", "pythoncom"}
PY_TOP = {"_cffi_backend", "pyexpat", "select", "unicodedata", "_ssl", "_hashlib", "_socket", "_ctypes", "_bz2", "_lzma", "_decimal", "_queue",
          "_asyncio", "_overlapped", "_multiprocessing", "_elementtree", "_sqlite3", "_uuid", "_wmi", "_zoneinfo", "winsound", "_tkinter",
          "pywintypes312", "pythoncom312", "win32api", "win32event", "win32file", "win32gui", "win32con", "win32process", "win32pipe",
          "win32security", "win32trace", "win32ui", "win32clipboard", "win32pdh", "win32print", "win32service", "_win32sysloader", "win32crypt",
          "_cffi_backend", "mfc140u"}

# Markers of components and build options that must not be in a build.
FORBIDDEN = [rb"--enable-gpl", rb"--enable-nonfree", rb"SiftMatchGPU", rb"GlobalUtil", rb"PyramidGL", rb"LSD Error", rb"CGAL ERROR",
             rb"cholmod_(?:l_)?(?:super_numeric|updown|sdmult)", rb"CHOLMOD[/\\](?:Supernodal|MatrixOps|Modify|GPU)[/\\]", rb"SuiteSparseQR_factorize", rb"spqr_assemble",
             rb"x265 \[info\]", rb"libx26[45]", rb"libmp3lame",
             rb"in hevc native decoder", rb"hevc native decoder", rb"Decoding VPS", rb"VVC_MAX_TILES_PER_AU", rb"libde265", rb"openh265", rb"libheif"]
# License files that a COLMAP package (--licenses) must contain.
REQUIRED_COLMAP = ["LGPL-2.1.txt", "LGPL-NOTICE.txt", "colmap.txt", "colmap-thirdparty-VLFeat.txt", "colmap-thirdparty-PoissonRecon.txt",
                   "suitesparse-cholmod.txt", "suitesparse-amd.txt", "suitesparse-camd.txt", "suitesparse-colamd.txt", "suitesparse-ccolamd.txt",
                   "suitesparse-config.txt", "metis.txt", "gklib.txt", "ceres.txt", "eigen3.txt", "glog.txt", "gflags.txt", "sqlite3.txt",
                   "openimageio.txt", "openexr.txt", "imath.txt", "libjpeg-turbo.txt", "libpng.txt", "tiff.txt", "zlib.txt", "fmt.txt",
                   "boost-graph.txt", "boost-program-options.txt", "faiss-LICENSE", "poselib-LICENSE", "_library-versions.txt"]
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


def local_path_re():
    import getpass
    pats = [rb"/Users/", rb"/home/[a-z]", rb"/opt/homebrew", rb"/usr/local/Cellar", rb"C:[\\/]Users[\\/]"]
    user = getpass.getuser()
    if len(user) > 3 and user not in ("runner", "root", "runneradmin"):
        pats.append(re.escape(user.encode()))
    return re.compile(b"|".join(pats))


def check(root: Path, paths: bool = False) -> list:
    bad = []
    if paths:
        lp = local_path_re()
        for p in sorted(root.rglob("*")):
            if p.is_file() and not p.is_symlink():
                hits = lp.findall(p.read_bytes())
                if hits:
                    bad.append(f"{len(hits)} local path(s) such as {hits[0].decode('latin1')!r} in {p.relative_to(root)}")
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink() or not is_native(p):
            continue
        rel = p.relative_to(root)
        if is_python_module(p):
            if not (set(rel.parts[:-1]) & PY_PACKAGES or base_name(p) in PY_TOP):
                bad.append(f"Python module not on the allowed list: {rel}")
        elif base_name(p) not in ALLOWED:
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
    need_licenses, paths = "--licenses" in argv, "--no-local-paths" in argv
    argv = [x for x in argv if x not in ("--licenses", "--no-local-paths")]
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
        bad = check(root, paths)
        if need_licenses:
            have = {f.name.lower() for f in (root / "licenses").glob("*")}
            bad += [f"license text is missing: licenses/{n}" for n in REQUIRED_COLMAP if n.lower() not in have]
            if "openblas.txt" in have and "openblas-gotoblas_00license.txt" not in have:
                bad.append("license text is missing: licenses/openblas-GotoBLAS_00License.txt")
            ms = root / "licenses" / "microsoft-visual-cpp-runtime.txt"
            if any(root.rglob("vcruntime140*.dll")) and not (ms.is_file() and "not covered by the open source licenses" in ms.read_text(encoding="utf-8-sig", errors="replace")):
                bad.append("the notice for the Microsoft runtime files is missing or old")
        for lib in root.rglob("*avcodec*"):               # FFmpeg libraries must come with the LGPL text and the build notes
            top = root / lib.relative_to(root).parts[0]
            names = {f.name for f in top.rglob("*") if f.is_file()} | {f.name for d in root.rglob("ffmpeg*") if d.is_dir() for f in d.rglob("*") if f.is_file()}
            bad += [f"FFmpeg license file is missing: {n}" for n in ("COPYING.LGPLv2.1", "FFMPEG-BUILD.txt") if n not in names]
            if any(root.rglob("libwinpthread*.dll")) and "COPYING.MinGW-w64-runtime.txt" not in names:
                bad.append("MinGW-w64 runtime notice is missing: COPYING.MinGW-w64-runtime.txt")
            break
        for b in bad:
            print(f"{a}: {b}")
        print(f"{a}: {'FAILED, ' + str(len(bad)) + ' problem(s)' if bad else 'ok'}")
        code = code or bool(bad)
    return int(code)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
