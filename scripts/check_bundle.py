#!/usr/bin/env python3
"""Check that a built program folder contains only the allowed third-party components.

    python tools/check_bundle.py [--licenses] [--no-local-paths] [--notices] [--release] <folder> [<folder> ...]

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
    "hspatialstudio", "python", "python3", "python312", "libpython3.12", "python314", "libpython3.14", "libzstd", "vcruntime140", "vcruntime140_1", "msvcp140", "msvcp140_1",
    "msvcp140_2", "msvcp140_atomic_wait", "msvcp140_codecvt_ids", "vcruntime140_threads", "concrt140", "vcomp140", "libcrypto", "libssl", "libffi", "libsqlite3", "sqlite3", "liblzma", "libbz2", "libz",
    "libmpdec", "libncursesw", "libexpat", "tcl86t", "tk86t", "zlib1", "libintl",
    # FFmpeg (LGPL build, dynamically linked) for PyAV
    "libavcodec", "libavdevice", "libavfilter", "libavformat", "libavutil", "libswresample", "libswscale",
    "avcodec", "avdevice", "avfilter", "avformat", "avutil", "swresample", "swscale",
    # NumPy / SciPy / scikit-image / Pillow and what their wheels carry
    "libopenblas", "libscipy_openblas", "libscipy_openblas64_", "libgcc_s_seh", "libwinpthread",
    "libomp", "libiomp5", "msvcp140-", "libjpeg", "libpng16", "libtiff", "libwebp", "libwebpmux", "libwebpdemux", "libsharpyuv", "liblcms2",
    "libopenjp2", "libfreetype", "libharfbuzz", "libbrotlicommon", "libbrotlidec", "libxcb", "libxau", "libavif", "libz.1.3.1.zlib-ng",
    # ONNX Runtime
    "libonnxruntime", "onnxruntime", "onnxruntime_providers_shared", "onnxruntime_providers_cuda", "onnxruntime_pybind11_state",
    "directml", "libonnxruntime_providers_shared",
    # pywebview (Windows: WebView2 loader and pythonnet)
    "webview2loader", "microsoft.web.webview2.core", "microsoft.web.webview2.winforms", "python.runtime", "clrloader", "nethost", "webbrowserinterop.x64", "webbrowserinterop.x86",
    # engines
    "colmap", "colmap-avx2", "brush-cli", "hs-media",
}

# Python extension modules (.so / .pyd) are allowed by the top-level package they belong to.
PY_PACKAGES = {"lib-dynload", "numpy", "fast_simplification", "scipy", "skimage", "PIL", "av", "onnxruntime", "webview", "objc", "AppKit", "Foundation", "CoreFoundation",
               "WebKit", "Quartz", "Security", "UniformTypeIdentifiers", "PyObjCTools", "clr_loader", "pythonnet", "cffi", "_cffi_backend",
               "charset_normalizer", "yaml", "markupsafe", "certifi", "tifffile", "imageio", "lazy_loader", "networkx", "packaging",
               "bottle", "proxy_tools", "typing_extensions", "win32", "win32com", "pywin32_system32", "pythonwin", "pywintypes", "pythoncom"}
PY_TOP = {"_cffi_backend", "pyexpat", "select", "unicodedata", "_ssl", "_hashlib", "_socket", "_ctypes", "_bz2", "_lzma", "_decimal", "_queue",
          "_asyncio", "_zstd", "_overlapped", "_multiprocessing", "_elementtree", "_sqlite3", "_uuid", "_wmi", "_zoneinfo", "winsound", "_tkinter",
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


# a library that can send usage data to its maker must not be in the package
REPORTING_RE = re.compile(rb"events\.data\.microsoft\.com|OneCollector", re.I)


def local_path_re():
    import getpass
    pats = [rb"/Users/", rb"/home/[a-z]", rb"/opt/homebrew", rb"/usr/local/Cellar", rb"C:[\\/]Users[\\/]"]
    user = getpass.getuser()
    if len(user) > 3 and user not in ("runner", "root", "runneradmin"):
        pats.append(re.escape(user.encode()))
    return re.compile(b"|".join(pats))


def check(root: Path, paths: bool = False) -> list:
    bad = []
    # the package with the operators that call outside services must not be in the program
    bad += [f"package that can call outside services: {p.relative_to(root)}" for p in sorted(root.rglob("*"))
            if p.name.lower().startswith(("onnxruntime_extensions", "onnxruntime-extensions"))]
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
        m = REPORTING_RE.search(data)
        if m:
            bad.append(f"address of a usage reporting service ({m.group(0).decode('latin1')}) in {rel}")
    for eng in root.rglob("engines/*"):
        if eng.is_dir() and not any(f.is_file() and re.search(r"licen[sc]e|copying|notice", f.name, re.I) for f in eng.rglob("*")):
            bad.append(f"no license texts in {eng.relative_to(root)}")
    return bad


# --notices: which license text in the program folder covers each native file. Patterns are relative to the folder that
# holds licenses/ ; PKG stands for licenses/python/<distribution>-<version>/ . A native file without an entry, or whose
# text is missing, fails the check.
PY = "licenses/python/Python-*/"
BY_PACKAGE = {  # folder of a Python package -> distribution name(s)
    "numpy": ["numpy"], "scipy": ["scipy"], "skimage": ["scikit-image", "scikit_image"], "PIL": ["pillow", "Pillow"], "av": ["av"],
    "onnxruntime": ["onnxruntime", "onnxruntime-gpu", "onnxruntime_gpu"], "webview": ["pywebview"], "fast_simplification": ["fast_simplification", "fast-simplification"],
    "objc": ["pyobjc-core", "pyobjc_core"], "PyObjCTools": ["pyobjc-core", "pyobjc_core"], "AppKit": ["pyobjc-framework-Cocoa", "pyobjc_framework_Cocoa"],
    "Foundation": ["pyobjc-framework-Cocoa", "pyobjc_framework_Cocoa"], "CoreFoundation": ["pyobjc-framework-Cocoa", "pyobjc_framework_Cocoa"],
    "WebKit": ["pyobjc-framework-WebKit", "pyobjc_framework_WebKit"], "Quartz": ["pyobjc-framework-Quartz", "pyobjc_framework_Quartz"],
    "Security": ["pyobjc-framework-Security", "pyobjc_framework_Security"],
    "UniformTypeIdentifiers": ["pyobjc-framework-UniformTypeIdentifiers", "pyobjc_framework_UniformTypeIdentifiers"],
    "clr_loader": ["clr_loader", "clr-loader"], "pythonnet": ["pythonnet"], "cffi": ["cffi"], "charset_normalizer": ["charset-normalizer", "charset_normalizer"],
    "yaml": ["PyYAML", "pyyaml"], "markupsafe": ["MarkupSafe", "markupsafe"], "win32": ["pywin32"], "win32com": ["pywin32"],
    "pywin32_system32": ["pywin32"], "pythonwin": ["pywin32"],
}
PILLOW = ["pillow", "Pillow"]
BY_NAME = {  # native file (as base_name gives it) -> patterns, any one of which must match
    "hspatialstudio": ["licenses/python/pyinstaller-*/*"],
    **{n: [PY + "LICENSE.txt"] for n in ("python", "python3", "python312", "libpython3.12", "python314", "libpython3.14")},
    "libzstd": [PY + "zstd-*"], "_zstd": [PY + "zstd-*"],
    "libz": ["licenses/ffmpeg/**/zlib/LICENSE"],                                      # zlib next to FFmpeg in the Windows PyAV wheel
    "libcrypto": [PY + "openssl-*"], "libssl": [PY + "openssl-*"], "_ssl": [PY + "openssl-*"], "_hashlib": [PY + "openssl-*"],
    "libffi": [PY + "libffi-*"], "_ctypes": [PY + "libffi-*"], "libsqlite3": [PY + "sqlite-*"], "sqlite3": [PY + "sqlite-*"], "_sqlite3": [PY + "sqlite-*"],
    "_lzma": [PY + "xz-*"], "_bz2": [PY + "bzip2-*"], "libmpdec": [PY + "mpdecimal-*"], "_decimal": [PY + "mpdecimal-*"],
    "libexpat": [PY + "expat-*"], "pyexpat": [PY + "expat-*"], "_elementtree": [PY + "expat-*"], "zlib1": [PY + "zlib-*"], "zlib": [PY + "zlib-*"],
    **{n: ["licenses/microsoft-visual-cpp-runtime.txt"] for n in ("vcruntime140", "vcruntime140_1", "vcruntime140_threads", "msvcp140", "msvcp140_1",
                                                                 "msvcp140_2", "msvcp140_atomic_wait", "msvcp140_codecvt_ids", "msvcp140-", "concrt140", "vcomp140")},
    **{n: ["licenses/ffmpeg/COPYING.LGPLv2.1"] for n in ("libavcodec", "libavdevice", "libavfilter", "libavformat", "libavutil", "libswresample", "libswscale",
                                                         "avcodec", "avdevice", "avfilter", "avformat", "avutil", "swresample", "swscale")},
    "libgcc_s_seh": ["licenses/ffmpeg/**/COPYING.RUNTIME"], "libwinpthread": ["licenses/ffmpeg/**/COPYING.MinGW-w64-runtime.txt"],
    **{n: [f"licenses/python/{d}-*/*" for d in PILLOW] for n in ("libjpeg", "libpng16", "libtiff", "libwebp", "libwebpmux", "libwebpdemux", "libsharpyuv", "liblcms2",
                                                                 "libopenjp2", "libfreetype", "libharfbuzz", "libbrotlicommon", "libbrotlidec", "libxcb", "libxau", "libavif",
                                                                 "libz.1.3.1.zlib-ng", "liblzma")},
    **{n: ["licenses/python/numpy-*/*", "licenses/python/scipy-*/*"] for n in ("libopenblas", "libscipy_openblas", "libscipy_openblas64_")},
    **{n: ["licenses/python/onnxruntime*/*"] for n in ("libonnxruntime", "onnxruntime", "onnxruntime_providers_shared", "onnxruntime_providers_cuda",
                                                       "onnxruntime_pybind11_state", "libonnxruntime_providers_shared", "directml")},
    **{n: ["licenses/microsoft-webview2.txt"] for n in ("webview2loader", "microsoft.web.webview2.core", "microsoft.web.webview2.winforms")},
    "python.runtime": ["licenses/python/pythonnet-*/*"], "clrloader": ["licenses/python/clr_loader-*/*", "licenses/python/clr-loader-*/*"],
    "nethost": ["licenses/microsoft-dotnet.txt"], "webbrowserinterop.x64": ["licenses/python/pywebview-*/*"],
    **{n: ["licenses/python/pywin32-*/*"] for n in ("pywintypes312", "pythoncom312", "mfc140u", "_win32sysloader")},
    "_cffi_backend": ["licenses/python/cffi-*/*"],
}


# Top-level Python modules that may be inside the executable (its PYZ archive), besides the standard library and the
# program's own modules (the .py files next to this script's repository, in app/ and recon/).
PYZ_OK = {"numpy", "scipy", "skimage", "PIL", "av", "onnxruntime", "webview", "fast_simplification", "flatbuffers", "packaging", "certifi", "bottle",
          "proxy_tools", "typing_extensions", "lazy_loader", "networkx", "tifffile", "imageio",
          "google", "objc", "PyObjCTools", "Foundation", "AppKit", "CoreFoundation", "WebKit", "Quartz", "Security", "UniformTypeIdentifiers",
          "clr", "clr_loader", "pythonnet", "cffi", "pycparser", "win32", "win32com", "win32api", "win32con", "pywintypes", "pythoncom", "pywin32_system32",
          "_win32typing", "winerror", "hs_ext"}
PYZ_NEVER = {"PyInstaller", "altgraph", "macholib", "pefile", "win32ctypes", "setuptools", "pkg_resources", "_distutils_hack"}      # build tools under the GPL or only needed for building


def check_pyz(root: Path) -> list:
    """The Python modules packed into the executable: only the standard library, the program and the allowed packages."""
    import sys
    try:
        from PyInstaller.archive.readers import CArchiveReader
    except ImportError:
        return ["cannot read the modules inside the executable: PyInstaller is not installed here"]
    repo = Path(__file__).resolve().parent.parent
    own = {f.stem for d in ("app", "recon") for f in (repo / d).glob("*.py")} | {"studio"}
    bad, found = [], False
    for exe in sorted(root.rglob("HSpatialStudio*")):
        if not exe.is_file() or exe.suffix not in ("", ".exe"):
            continue
        try:
            arc = CArchiveReader(str(exe))
        except Exception:  # noqa: BLE001  (not a PyInstaller executable)
            continue
        for name, entry in arc.toc.items():
            if entry[4] != "z":
                continue
            found = True
            tops = {n.split(".")[0] for n in arc.open_embedded_archive(name).toc}
            for t in sorted(tops):
                if t in PYZ_NEVER:
                    bad.append(f"build tool inside the executable: Python module {t}")
                elif not (t in sys.stdlib_module_names or t in own or t in PYZ_OK or t.startswith(("pyi_", "pyimod", "_pyi", "_sysconfigdata"))):
                    bad.append(f"Python module inside the executable is not on the allowed list: {t}")
            deep = sorted(n for n in arc.open_embedded_archive(name).toc if n.startswith("webview.__pyinstaller"))
            bad += [f"build file inside the executable: Python module {n}" for n in deep]
    return bad if found else bad + ["no module archive found in the executable"]


# --release: account names of the machines that built the files we take as they are (Python, wheels, hosted CI runners).
# A home-folder path with any other name means a file was built on somebody's own machine.
KNOWN_BUILDERS = {"runner", "runneradmin", "cloudtest", "sysadmin", "ronald", "barney", "user", "shared", "vsts", "vssadministrator", "buildbot"}
HOME_RE = re.compile(rb"(?:/Users/|/home/|[A-Za-z]:[\\/]Users[\\/])([A-Za-z0-9_.-]{1,32})[\\/]")
# The one web address in the engine notices whose path looks like a home folder (a comment in a source file, copied as it is).
NOT_A_PATH = (b"1024cores.net/home/lock-free-algorithms",)
# Paths of other people's build machines inside files we take as they are: only this file, with this content (sha256), and these names.
# Another version of the file, or another name in it, stops the check again. The files are not changed.
FOREIGN_BUILDERS = {
    # clr_loader 0.3.1: build path of the project's maintainer
    ("clrloader.dll", "07f62bcb1b70320f221ffb2cfc5ce6133815195f3e7cdb8d833222506188c2ac"): {"benedikt"},
    ("clrloader.dll", "3128381d133f4ff746add70100cfef713ce2d78f2b12c02ec24ec453c5dfab0d"): {"benedikt"},
    # onnxruntime-gpu 1.26.0 (the wheel for Python 3.14): build paths of its makers
    ("onnxruntime_providers_cuda.dll", "2903168e82973b59eae2d66d0c4ccd3b28dd079ccc1d568b936ecdb4031e1f45"):
        {"scratch.jdemouth_sw", "scratch.svc_compute_arch", "scratch.nkorobov_sw", "tlwu"},
}
# The engine's list of notices quotes a source comment of the pxfm crate with its author's path, as it is. The list changes with every
# engine build, so it is named without a hash.
FOREIGN_IN_NOTICES = {"third-party-licenses.txt": {"radzivon"}}


def home_names(data: bytes) -> set:
    """Names of home folders in paths found in the data, lower case."""
    out = set()
    for m in HOME_RE.finditer(data):
        if any(data[m.start() - u.find(b"/home/"):][:len(u)] == u for u in NOT_A_PATH if m.start() >= u.find(b"/home/")):
            continue
        out.add(m.group(1).decode().lower())
    return out


def foreign_ok(f: Path, data: bytes) -> set:
    import hashlib
    return FOREIGN_BUILDERS.get((f.name.lower(), hashlib.sha256(data).hexdigest()), set()) | FOREIGN_IN_NOTICES.get(f.name.lower(), set())


# The macOS app carries the Python runtime of the python.org installer as it is. Its files hold the build folder of that installer.
# One such path is passed over only when all of this holds: the path starts with PYORG_PATH, the file sits at one of PYORG_PLACES in
# the app, and the file is the same build (Mach-O UUID) as the file of that name in the Python installation used for this build.
# Any other path in the same file still stops the check. A new Python version has another path and stops the check until this is updated.
PYORG_PATH = b"/Users/nad/build_macos_installer-v3.14.11/"
PYORG_PLACES = (re.compile(r"Contents/Frameworks/Python\.framework/Versions/3\.14/Python"),
                re.compile(r"Contents/Frameworks/python3__dot__14/lib-dynload/[^/]+\.so"))


def macho_uuids(data: bytes) -> set:
    """LC_UUID of every architecture in a Mach-O file (thin or universal); empty when it is not one."""
    import struct

    def thin(d):
        if len(d) < 32 or d[:4] != b"\xcf\xfa\xed\xfe":
            return None
        ncmds, off = struct.unpack_from("<I", d, 16)[0], 32
        for _ in range(ncmds):
            if off + 8 > len(d):
                break
            cmd, size = struct.unpack_from("<II", d, off)
            if cmd == 0x1b and off + 24 <= len(d):
                return d[off + 8:off + 24].hex()
            if size < 8:
                break
            off += size
        return None

    out = set()
    if data[:4] in (b"\xca\xfe\xba\xbe", b"\xca\xfe\xba\xbf"):
        wide = data[:4] == b"\xca\xfe\xba\xbf"
        n = struct.unpack_from(">I", data, 4)[0]
        for i in range(min(n, 16)):
            if wide:
                o, z = struct.unpack_from(">QQ", data, 8 + i * 32 + 8)
            else:
                o, z = struct.unpack_from(">II", data, 8 + i * 20 + 8)
            u = thin(data[o:o + z])
            if u:
                out.add(u)
    else:
        u = thin(data)
        if u:
            out.add(u)
    return out


def pyorg_file(rel: str, data: bytes, py_home) -> bool:
    """True when the file is at a known place of the app and is the same build as the file of that name in py_home."""
    if not py_home or not any(r.fullmatch(rel) for r in PYORG_PLACES):
        return False
    ref = Path(py_home) / ("Python" if rel.endswith("/Python") else "lib/python3.14/lib-dynload/" + rel.rsplit("/", 1)[1])
    if not ref.is_file():
        return False
    mine = macho_uuids(data)
    return bool(mine) and mine <= macho_uuids(ref.read_bytes())


def unknown_homes(rel: str, data: bytes, py_home=None, name: str = "") -> set:
    """Names of home folders in the data that no rule accounts for."""
    names, pyorg = set(), None
    for m in HOME_RE.finditer(data):
        if any(data[m.start() - u.find(b"/home/"):][:len(u)] == u for u in NOT_A_PATH if m.start() >= u.find(b"/home/")):
            continue
        n = m.group(1).decode().lower()
        if n in KNOWN_BUILDERS:
            continue
        if data.startswith(PYORG_PATH, m.start()):
            if pyorg is None:
                pyorg = pyorg_file(rel, data, py_home)
            if pyorg:
                continue
        names.add(n)
    if names:
        names -= foreign_ok(Path(name or rel), data)
    return names


def check_release(root: Path, py_home=None) -> list:
    """For a package that is going to be handed out: no path of a personal home folder, no engine marked as a test build."""
    bad = []
    if py_home is None and root.suffix == ".app":
        py_home = sys.base_prefix
    for f in sorted(root.rglob("*")):
        if not f.is_file() or f.is_symlink():
            continue
        data = f.read_bytes()
        names = unknown_homes(f.relative_to(root).as_posix(), data, py_home, f.name)
        if names:
            bad.append(f"home-folder path of an unknown build account ({len(names)} name(s)) in {f.relative_to(root)}")
        if f.name == "SOURCE.txt" and b"not a release" in data:
            bad.append(f"test build, not a release: {f.relative_to(root)}")
    return bad


def check_notices(root: Path) -> list:
    """Every native file outside engines/ must be covered by a license text in the program folder."""
    homes = [p.parent.parent for p in root.rglob("licenses/python") if p.is_dir()]
    if not homes:
        return [f"no licenses/python folder in {root.name}"]
    home, bad, seen = homes[0], [], {}

    def has(pattern):
        if pattern not in seen:
            seen[pattern] = any(f.is_file() and f.stat().st_size > 0 for f in home.glob(pattern))
        return seen[pattern]

    for name in ("ADDITIONAL-NOTICES.txt", "faiss-adapted-code.txt"):       # notices that come with the COLMAP and PyAV packages
        if not has("licenses/" + name):
            bad.append(f"notice is missing: licenses/{name}")

    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.is_symlink() or not is_native(p) or "engines" in p.relative_to(root).parts:
            continue
        rel, name = p.relative_to(root), base_name(p)
        pats = BY_NAME.get(name)
        if pats is None:
            pkg = next((x for x in rel.parts[:-1] if x in BY_PACKAGE), None)
            if pkg:
                pats = [f"licenses/python/{d}-*/*" for d in BY_PACKAGE[pkg]]
            elif is_python_module(p) and ("lib-dynload" in rel.parts or name in PY_TOP or name.startswith("win32")):
                pats = ["licenses/python/pywin32-*/*"] if name.startswith("win32") else [PY + "LICENSE.txt"]
        if pats is None:
            bad.append(f"no license text is assigned to {rel}")
        elif not any(has(x) for x in pats):
            bad.append(f"license text missing for {rel}: {' or '.join(pats)}")
    return bad


def main(argv):
    need_licenses, paths, notices, release = "--licenses" in argv, "--no-local-paths" in argv, "--notices" in argv, "--release" in argv
    argv = [x for x in argv if x not in ("--licenses", "--no-local-paths", "--notices", "--release")]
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
        if release:
            bad += check_release(root)
        if notices:
            bad += check_notices(root)
            bad += check_pyz(root)
            bad += [f"build file in the package: {f.relative_to(root)}" for f in sorted(root.rglob("*"))
                    if f.is_file() and ("__pyinstaller" in f.parts or f.name.startswith(("hook-", "pyi_rth_", "rthook")) and f.suffix == ".py")]
            bad += [f"setuptools in the package (it contains LGPL code): {d.relative_to(root)}" for d in sorted(root.rglob("*"))
                    if d.name in ("setuptools", "pkg_resources", "_distutils_hack") or d.name.startswith("setuptools-") and d.suffix == ".dist-info"]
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
