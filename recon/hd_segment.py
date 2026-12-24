"""
학습이 끝난 3DGS(정렬된 model.ply) + 왜곡 보정 사진 → 가우시안마다 분류(건물·도로/바닥·차량·사람·나무/식생·하늘·기타)

  1) 사진마다 2D 분류 마스크 — Grounding DINO tiny(글로 찾는 검출기) 상자 → SAM 2.1 small 마스크, ONNX Runtime 으로 실행
  2) 촬영 위치마다 가우시안을 화면 타원으로 찍어(앞에서부터 남은 투과율 × 불투명도) 그 칸의 2D 분류에 표를 줌
  3) 가우시안마다 표가 가장 많은 분류 → segments.bin(uint8, model.ply 순서) · 확신도 segments_conf.bin(uint8, 1위 표 비율 × 255)
     + segments.json(형식 harangdrone.segments/1)

모델 파일은 처음 쓸 때 내려받음(MODEL_FILES). 외부 의존: numpy, Pillow, onnxruntime(MIT).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from hd_colmap import qvec2rotmat, read_images
from hd_mesh import read_cameras
from hd_ply import read_ply

FORMAT = "harangdrone.segments/1"
NC = 8                                   # 0 = 표 없음(미분류), 1..7
CLASSES = [  # id, 한국어, 영어, 색
    (1, "건물", "Building", (230, 120, 60)),
    (2, "도로/바닥", "Road / ground", (150, 150, 150)),
    (3, "차량", "Vehicle", (240, 220, 40)),
    (4, "사람", "Person", (230, 40, 90)),
    (5, "나무/식생", "Tree / vegetation", (60, 180, 70)),
    (6, "하늘", "Sky", (90, 160, 240)),
    (7, "기타", "Other", (120, 80, 200)),
]
# 검출기에 주는 글(고정) — 낱말과 분류, 토큰(BERT uncased: "building. roof. … sky.")
WORDS = ["building", "roof", "house", "road", "pavement", "parking lot", "sidewalk", "ground", "car", "truck", "bus",
         "motorcycle", "person", "tree", "grass", "bush", "sky"]
WCLS = np.array([1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 3, 4, 5, 5, 5, 6])
TOKENS = [101, 2311, 1012, 4412, 1012, 2160, 1012, 2346, 1012, 14271, 1012, 5581, 2843, 1012, 11996, 1012, 2598, 1012, 2482,
          1012, 4744, 1012, 3902, 1012, 9055, 1012, 2711, 1012, 3392, 1012, 5568, 1012, 5747, 1012, 3712, 1012, 102]
THR = {1: .30, 2: .16, 3: .30, 4: .30, 5: .18, 6: .38}    # 분류별 상자 점수 문턱
MIN_SCORE = .16
LONG = 1333                                               # 2D 마스크 긴 변(화소)
VOTE_SCALE = .5                                           # 표를 줄 때 화면 크기(마스크 대비)

MODELS = dict(detector="IDEA-Research/grounding-dino-tiny", segmenter="facebook/sam2.1-hiera-small")
MODEL_RELEASE = "https://github.com/harangdrone/H-SpatialStudio/releases/download/models-v1/"
_HF = "https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX/resolve/e0218acf80c8609ba2c7e53ef9666927653193fa/onnx/"
# 내려받을 파일: 이름 → (주소, SHA-256, 크기). 이름은 바꾸지 말 것(.onnx 안에 _data 파일 이름이 들어 있음).
# 검출기는 위 글로 고정해 내보낸 ONNX(입력 800×1066, scripts/export_gd_onnx.py) — 모델 전용 릴리스에 올림.
MODEL_FILES = {
    "gd.onnx": (MODEL_RELEASE + "gd.onnx", "9e16b2dfaa037b3b4c4576af22a2e982f2a11033d59e3f54a1e4f305a636412c", 700308731),
    "vision_encoder.onnx": (_HF + "vision_encoder.onnx", "aacf1f7137bb6fffcf6bf166abcfabe28f57a76059254f3fb611c4a64a208119", 467440),
    "vision_encoder.onnx_data": (_HF + "vision_encoder.onnx_data", "260fd1f0a34e72a3dc79a739e563b4facc0ba75504818b433a1f808e66637456", 162476288),
    "prompt_encoder_mask_decoder.onnx": (_HF + "prompt_encoder_mask_decoder.onnx", "079c59b261f723ff5c6a125e69b0170a957b21c58738c28d2b0394ecd0587d7f", 213114),
    "prompt_encoder_mask_decoder.onnx_data": (_HF + "prompt_encoder_mask_decoder.onnx_data", "f9e59a584ab8ced21fa812c211bc01084204db1c9e92a5ef4fb3a49972b4e864", 20958208),
}
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)

_wid, _k = [], 0
for _t in TOKENS:
    if _t in (101, 102):
        _wid.append(-1)
    elif _t == 1012:
        _wid.append(-1); _k += 1
    else:
        _wid.append(_k)
WID = np.array(_wid)


def _norm(a):
    return ((a.astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1)[None]


# ------------------------------------------------------------------ 모델
def models_ready(mdir: Path) -> bool:
    return all((mdir / n).is_file() and (mdir / n).stat().st_size == size for n, (_, _, size) in MODEL_FILES.items())


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def download_models(mdir: Path, log=print, check=lambda: None, tries: int = 5, find_local=lambda name: None, offline: bool = False):
    """빠진 모델 파일만 채움. find_local(이름) 이 돌려준 파일이 있으면 복사(크기·SHA-256 확인), 없으면 내려받음 —
    .part 로 받다 끊기면 이어 받고(Range), 크기·SHA-256 이 맞을 때만 이름을 바꿈. offline 이면 내려받지 않음."""
    import shutil
    import urllib.error
    import urllib.request

    import hd_net
    mdir.mkdir(parents=True, exist_ok=True)
    need = [n for n, (_, _, size) in MODEL_FILES.items() if not ((mdir / n).is_file() and (mdir / n).stat().st_size == size)]
    if offline:
        missing = [n for n in need if not find_local(n)]
        if missing:
            raise RuntimeError("offline: classification model files not found in the packages folder: " + ", ".join(missing))
    for name, (url, sha, size) in MODEL_FILES.items():
        dst = mdir / name
        if name not in need:
            continue
        local = find_local(name)
        if local and Path(local).stat().st_size == size:
            log(f"copy {name} from {Path(local).parent}")
            tmp = dst.with_suffix(dst.suffix + ".part")
            shutil.copyfile(local, tmp)
            if _sha256(tmp) == sha:
                tmp.replace(dst)
                continue
            tmp.unlink()
            log(f"{name} in the packages folder failed the checksum")
            if offline:
                raise RuntimeError(f"checksum mismatch: {local}")
        tmp = dst.with_suffix(dst.suffix + ".part")
        for attempt in range(tries):
            got = tmp.stat().st_size if tmp.exists() else 0
            if got > size:
                tmp.unlink(); got = 0
            if got < size:
                log(f"download {name} ({size / 1e6:.0f} MB)" + (f", resuming at {got / size * 100:.0f}%" if got else ""))
                req = urllib.request.Request(url, headers={"User-Agent": "HSpatialStudio", **({"Range": f"bytes={got}-"} if got else {})})
                try:
                    with hd_net.urlopen(req, timeout=60) as r:
                        if got and r.status != 206:              # 이어 받기를 안 받아 주면 처음부터
                            got = 0
                        with open(tmp, "ab" if got else "wb") as f:
                            last = time.time()
                            while True:
                                check()
                                b = r.read(1 << 20)
                                if not b:
                                    break
                                f.write(b); got += len(b)
                                if time.time() - last > 5:
                                    log(f"download {name} {got / size * 100:.0f}%"); last = time.time()
                except (urllib.error.URLError, OSError, TimeoutError) as e:
                    log(f"download {name} interrupted: {e}")
                    time.sleep(min(30, 2 ** attempt))
                    continue
            if tmp.stat().st_size == size and _sha256(tmp) == sha:
                tmp.replace(dst)
                break
            log(f"download {name}: checksum mismatch, starting over")
            tmp.unlink()
        else:
            raise RuntimeError(f"could not download {name}")


CUDA_HINT = ("NVIDIA CUDA 12 (12.8 or later 12.x) and cuDNN 9 are not installed or could not be loaded — classifying on the CPU. "
             "Installing them makes auto classification about 2.5x faster.")


# onnxruntime-gpu(CUDA 12 판)의 CUDA 실행기가 직접 필요로 하는 NVIDIA DLL — 하나라도 없으면 조용히 CPU 로 떨어짐
CUDA_DLLS = ("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll", "cufft64_11.dll", "cudnn64_9.dll")


def _ver(p):
    import re
    return [int(x) for x in re.findall(r"\d+", p)]


CUDA_MAJOR = 12   # 우리 onnxruntime-gpu(1.26) 는 CUDA 12 판 — 1.27 부터 CUDA 13 이 기본이 되면 CUDA_DLLS 와 함께 바꿈


def _cuda_tag(d):
    """폴더 이름에 붙은 CUDA 주 버전(CUDA\\v12.9 · CUDNN\\v9.29\\bin\\13.5\\x64 → 12 · 13), 없으면 None."""
    import re
    m = re.search(r"CUDA[\\/]v(\d+)\.\d+", d, re.I) or re.search(r"CUDNN[\\/]v\d+[^\\/]*[\\/]bin[\\/](\d+)\.\d+", d, re.I)
    return int(m.group(1)) if m else None


def cuda_dirs(others=None) -> list[str]:
    """윈도: 사용자가 깐 CUDA 12 · cuDNN 9 의 DLL 이 실제로 든 폴더(우리는 NVIDIA DLL 을 넣지 않음). 새 판이 앞.
    cuDNN 9 설치 파일은 판마다 DLL 자리가 다름(bin · bin\\12.x · bin\\12.x\\x64 등) — 정해 둔 모양 대신 CUDNN 폴더 아래에서
    cudnn64_9.dll 을 직접 찾음(12-16 윈도 시험: bin\\12.9 폴더는 있었지만 DLL 이 없어 CPU 로 떨어짐).
    CUDA 12 용 폴더만 고름 — cuDNN 9 는 CUDA 12 용·13 용 폴더에 이름이 같은 DLL(cudnn_ops64_9 등)을 두므로 둘 다 등록하면
    일부를 13 용에서 불러와 cublasLt64_13.dll 을 찾다 앱이 죽음(12-17 윈도 시험). 버전 표시 없는 옛 모양(bin)은 12 용이 없을 때만.
    others 에 리스트를 주면 다른 CUDA 판용 cuDNN 폴더를 담음(안내용)."""
    import glob
    import os
    if os.name != "nt":
        return []
    want = CUDA_MAJOR
    cand = []
    for k in sorted((k for k in os.environ if k.upper().startswith(f"CUDA_PATH_V{want}")), reverse=True):
        cand.append(os.path.join(os.environ[k], "bin"))
    cp = os.environ.get("CUDA_PATH")
    if cp and _cuda_tag(cp) == want:
        cand.append(os.path.join(cp, "bin"))
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    cand += sorted(glob.glob(os.path.join(pf, "NVIDIA GPU Computing Toolkit", "CUDA", f"v{want}.*", "bin")), key=_ver, reverse=True)
    for d in cand[:]:                                  # CUDA 12.x 의 bin\x64 (새 판 모양) 도
        cand.append(os.path.join(d, "x64"))
    cudnn = []
    for root in sorted(glob.glob(os.path.join(pf, "NVIDIA", "CUDNN", "v9.*")), key=_ver, reverse=True):
        for dp, dn, fn in os.walk(root):
            if dp[len(root):].count(os.sep) >= 4:
                dn[:] = []
            if any(f.lower() == "cudnn64_9.dll" for f in fn):
                cudnn.append(dp)
    mine = [d for d in cudnn if _cuda_tag(d) == want]
    plain = [d for d in cudnn if _cuda_tag(d) is None]
    if others is not None:
        others += [d for d in cudnn if _cuda_tag(d) not in (None, want)]
    cand += sorted(mine, key=_ver, reverse=True) or plain
    seen, res = set(), []
    for d in cand:
        if os.path.isdir(d) and d.lower() not in seen and any(
                os.path.isfile(os.path.join(d, f)) for f in CUDA_DLLS):
            seen.add(d.lower()); res.append(d)
    return res


def cuda_check(dirs=None) -> dict:
    """필요한 DLL 마다 찾은 자리(없으면 None) — 우리 폴더 다음 PATH 순서."""
    import os
    if os.name != "nt":
        return {}
    look = list(dirs if dirs is not None else cuda_dirs()) + [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    out = {}
    for f in CUDA_DLLS:
        out[f] = next((os.path.join(d, f) for d in look if os.path.isfile(os.path.join(d, f))), None)
    return out


def _prepare_cuda(ort, log):
    """CUDA·cuDNN DLL 을 찾게 함: 실제 DLL 이 든 폴더를 PATH 앞·DLL 검색 폴더에 더하고, 찾은 DLL 을 전체 경로로 미리 불러 둠
    (onnxruntime_providers_cuda.dll 의 의존 DLL 은 PATH 로 찾음 — 미리 불러 두면 이름만으로 잡힘). 없는 DLL 은 로그로 알림."""
    import os
    others = []
    dirs = cuda_dirs(others)
    # 다른 CUDA 판(13 등)의 CUDA·cuDNN 폴더는 이 프로그램의 PATH 에서 뺌(같은 이름 cuDNN DLL 이 섞이지 않게)
    keep = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and _cuda_tag(p) in (None, CUDA_MAJOR)]
    if dirs or len(keep) != len([p for p in os.environ.get("PATH", "").split(os.pathsep) if p]):
        os.environ["PATH"] = os.pathsep.join(dirs + keep)
        for d in dirs:
            try:
                os.add_dll_directory(d)
            except (OSError, AttributeError):
                pass
    found = cuda_check(dirs)
    if os.name == "nt":
        import ctypes
        for f, path in found.items():
            if path:
                try:
                    ctypes.WinDLL(path)
                except OSError as e:
                    log(f"CUDA DLL {f} could not be loaded ({e})")
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:  # noqa: BLE001
            pass
    missing = [f for f, v in found.items() if not v]
    if missing:
        hint = ""
        if "cudnn64_9.dll" in missing:
            hint = (" — cuDNN 9 is installed only for another CUDA version (" + ", ".join(others[:2]) + "); install cuDNN 9 for CUDA 12"
                    if others else " — cuDNN 9 for CUDA 12 is not installed (or its bin folder is elsewhere)")
        log("CUDA DLL not found: " + ", ".join(missing) + hint)
    return dirs, missing


class Labeller:
    """사진 → 2D 분류 마스크(uint8, 0 = 아무 것도 안 잡힘)."""

    def __init__(self, mdir: Path, threads: int = 0, provider: str = "auto", log=print):
        """provider: auto(설치된 onnxruntime 판에 있는 GPU 실행기 → CPU) | cpu | dml | cuda.
        pip 의 onnxruntime(CPU 판)에는 GPU 실행기가 없음 — CUDA 는 onnxruntime-gpu 판(윈도 배포판)이 필요하고, CUDA 12 · cuDNN 9 는
        사용자 PC 에 깔린 것을 씀(NVIDIA DLL 은 넣지 않음). CUDA 를 못 쓰면 CPU 로 끝까지(멈추지 않음) — cpu_hint 로 안내."""
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"          # 사용 기록을 남기거나 보내지 않음(불러오기 전에)
        import onnxruntime as ort
        if hasattr(ort, "disable_telemetry_events"):
            ort.disable_telemetry_events()
        so = ort.SessionOptions()
        self.cuda_missing = []
        if threads:
            so.intra_op_num_threads = threads
        have = ort.get_available_providers()
        want = {"cpu": [], "dml": ["DmlExecutionProvider"], "cuda": ["CUDAExecutionProvider"]}.get(
            provider, ["CUDAExecutionProvider", "DmlExecutionProvider"])   # CoreML 은 검출기 모양을 못 받아 뺌
        pv = [p for p in want if p in have] + ["CPUExecutionProvider"]
        if "DmlExecutionProvider" in pv:                   # DirectML 은 메모리 패턴·병렬 실행을 못 씀(ONNX Runtime 문서)
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        if "CUDAExecutionProvider" in pv:
            dirs, self.cuda_missing = _prepare_cuda(ort, log)
            log("CUDA/cuDNN folders: " + (", ".join(dirs) if dirs else "none found (using PATH)"))
        if provider in ("dml", "cuda") and len(pv) == 1:
            log(f"{provider} requested but this onnxruntime has only {', '.join(have)} — using CPU")
        try:
            self._open(ort, mdir, so, pv)
        except Exception as e:  # noqa: BLE001  — GPU 실행기를 못 열면 CPU 로 다시(멈추지 않게)
            if pv == ["CPUExecutionProvider"]:
                raise
            log(f"{pv[0]} failed ({str(e).splitlines()[0][:200]}) — using CPU")
            self._open(ort, mdir, so, ["CPUExecutionProvider"])
        self.SH, self.SW = self.gd.get_inputs()[0].shape[2:]
        self.used = self.gd.get_providers()[0]
        # onnxruntime-gpu 판인데 CPU 로 돌면(CUDA·cuDNN 없음·못 불러옴) 안내 — 화면 로그에도 보임
        self.cpu_hint = "CUDAExecutionProvider" in have and self.used == "CPUExecutionProvider" and provider != "cpu"
        log(f"onnxruntime {ort.__version__} ({', '.join(have)}) — running on {self.used}"
            + ("" if all(x.get_providers()[0] == self.used for x in (self.enc, self.dec)) else
               f" (segmenter: {self.enc.get_providers()[0]} / {self.dec.get_providers()[0]})"))
        if self.cpu_hint:
            log(CUDA_HINT)

    def _open(self, ort, mdir, so, pv):
        self.gd = ort.InferenceSession(str(mdir / "gd.onnx"), so, providers=pv)
        self.enc = ort.InferenceSession(str(mdir / "vision_encoder.onnx"), so, providers=pv)
        self.dec = ort.InferenceSession(str(mdir / "prompt_encoder_mask_decoder.onnx"), so, providers=pv)

    def detect(self, img):
        from PIL import Image
        W, H = img.size; SH, SW = self.SH, self.SW; s = min(SH / H, SW / W)
        w, h = min(SW, round(W * s)), min(SH, round(H * s))
        pix = np.zeros((SH, SW, 3), np.uint8); pix[:h, :w] = np.asarray(img.resize((w, h), Image.BILINEAR))
        pm = np.zeros((1, SH, SW), np.int64); pm[0, :h, :w] = 1
        lg, bx = self.gd.run(None, dict(pixel_values=_norm(pix), pixel_mask=pm))
        pr = 1 / (1 + np.exp(-lg[0, :, :len(TOKENS)]))
        ws = np.stack([pr[:, WID == i].max(1) for i in range(len(WORDS))], 1)      # 상자 × 낱말 점수
        b = bx[0].astype(np.float64); b[:, [0, 2]] *= W; b[:, [1, 3]] *= H
        box = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
        return ws, box

    def masks(self, img, boxes):
        from PIL import Image
        W, H = img.size
        e = self.enc.run(None, dict(pixel_values=_norm(np.asarray(img.resize((1024, 1024), Image.BILINEAR)))))
        out = []
        for k in range(0, len(boxes), 16):
            bb = np.array(boxes[k:k + 16], np.float32) * np.array([1024 / W, 1024 / H, 1024 / W, 1024 / H], np.float32)
            r = self.dec.run(None, {"input_points": np.zeros((1, 1, 0, 2), np.float32), "input_labels": np.zeros((1, 1, 0), np.int64),
                                    "input_boxes": bb[None], "image_embeddings.0": e[0], "image_embeddings.1": e[1], "image_embeddings.2": e[2]})
            pm, sc = r[1][0], r[0][0]
            for j in range(len(bb)):
                m = Image.fromarray(pm[j, int(sc[j].argmax())].astype(np.float32)).resize((W, H), Image.BILINEAR)
                out.append(np.asarray(m) > 0)
        return out

    def label(self, path: Path):
        from PIL import Image
        img = Image.open(path).convert("RGB")
        s = LONG / max(img.size)
        if s < 1:
            img = img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR)
        ws, box = self.detect(img)
        sc, wi = ws.max(1), ws.argmax(1)                  # 상자 이름 = 점수가 가장 높은 낱말
        cls = WCLS[wi]
        keep = [i for i in np.argsort(-sc) if sc[i] >= max(MIN_SCORE, THR.get(int(cls[i]), .3))][:220]
        lab = np.zeros(img.size[::-1], np.uint8)
        if not keep:
            return lab
        M = self.masks(img, box[keep].tolist())
        for j in sorted(range(len(keep)), key=lambda j: -M[j].sum()):     # 큰 마스크 먼저, 작은 물체가 위에
            lab[M[j]] = cls[keep[j]]
        return lab


# ------------------------------------------------------------------ 3D 표
def load_splats(ply: Path):
    """정렬된 PLY 전부(순서 그대로) → 위치, 3D 공분산(n×3×3, float32), 불투명도."""
    props, D, _ = read_ply(ply)
    ix = {p: i for i, p in enumerate(props)}
    xyz = D[:, [ix["x"], ix["y"], ix["z"]]].astype(np.float64)
    opa = (1 / (1 + np.exp(-D[:, ix["opacity"]].astype(np.float64)))).astype(np.float32)
    sc = np.exp(D[:, [ix["scale_0"], ix["scale_1"], ix["scale_2"]]].astype(np.float32))
    q = D[:, [ix["rot_0"], ix["rot_1"], ix["rot_2"], ix["rot_3"]]].astype(np.float32)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)
    w, x, y, z = q.T
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
                  np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
                  np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)
    M = R * sc[:, None, :]
    return xyz, M @ M.transpose(0, 2, 1), opa


def load_views(sparse: Path, align: dict):
    """COLMAP(학습 좌표) 카메라 → 정렬 좌표의 (중심 C, world→cam 회전 Rc, 내부값, 이름)."""
    s, R, t = align["scale"], np.array(align["rotation"]), np.array(align["translation"])
    cams = read_cameras(sparse / "cameras.bin")
    out = []
    for im in sorted(read_images(sparse / "images.bin"), key=lambda d: d["name"]):
        r = qvec2rotmat(im["q"])
        C = -r.T @ im["t"]
        out.append(dict(name=im["name"], C=s * (R @ C) + t, Rc=r @ R.T, **cams[im["cam"]]))
    return out


def _footprints(xyz, cov, opa, cam, H, W, chunk: int = 1 << 16):
    """한 시점(H×W 화면)에 가우시안을 앞에서부터 깊이 순 묶음으로 찍음 → 묶음마다 (가우시안 번호 g, 표본의 g 안 번호 jj,
    화소 p, 알파 al, 표본이 대신하는 칸 수 area, 그 화소에 남은 투과율 T). 같은 묶음 안의 앞뒤는 무시(앞 묶음까지의 투과율만 씀)."""
    sx, sy = W / cam["w"], H / cam["h"]
    fx, fy, cx, cy = cam["fx"] * sx, cam["fy"] * sy, cam["cx"] * sx, cam["cy"] * sy
    Rc = cam["Rc"].astype(np.float32)
    pc = ((xyz - cam["C"]) @ cam["Rc"].T).astype(np.float32)
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = fx * pc[:, 0] / z + cx
        v = fy * pc[:, 1] / z + cy
    idx = np.nonzero((z > 0.05) & (u > -50) & (u < W + 50) & (v > -50) & (v < H + 50))[0]
    idx = idx[np.argsort(z[idx], kind="stable")]
    logT = np.zeros(H * W, np.float32)
    for k0 in range(0, len(idx), chunk):
        g = idx[k0:k0 + chunk]
        x, y, zz = pc[g, 0], pc[g, 1], z[g]
        S = Rc[None] @ cov[g] @ Rc.T[None]
        J = np.zeros((len(g), 2, 3), np.float32)
        J[:, 0, 0] = fx / zz; J[:, 0, 2] = -fx * x / (zz * zz)
        J[:, 1, 1] = fy / zz; J[:, 1, 2] = -fy * y / (zz * zz)
        C2 = J @ S @ J.transpose(0, 2, 1)
        a, b, c = C2[:, 0, 0] + .3, C2[:, 0, 1], C2[:, 1, 1] + .3
        det = np.maximum(a * c - b * b, 1e-6)
        ia, ib, ic = c / det, -b / det, a / det
        mid = .5 * (a + c)
        r = 3 * np.sqrt(mid + np.sqrt(np.maximum(mid * mid - det, .01)))
        uu, vv, op = u[g], v[g], opa[g]
        parts = []
        for lo, hi, half in ((0, 1.5, 1), (1.5, 4, 2), (4, 1e9, 4)):
            j = np.nonzero((r >= lo) & (r < hi))[0]
            if not len(j):
                continue
            o = np.arange(-half, half + 1, dtype=np.float32)
            st = np.maximum(r[j] / half, 1.0)
            ox = (o[None, :, None] * st[:, None, None]).repeat(len(o), 2).reshape(len(j), -1)
            oy = (o[None, None, :] * st[:, None, None]).repeat(len(o), 1).reshape(len(j), -1)
            px = np.round(uu[j, None] + ox); py = np.round(vv[j, None] + oy)
            dx, dy = px - uu[j, None], py - vv[j, None]
            md = ia[j, None] * dx * dx + 2 * ib[j, None] * dx * dy + ic[j, None] * dy * dy
            al = np.minimum(op[j, None] * np.exp(-.5 * md), .99)
            ok = (px >= 0) & (px < W) & (py >= 0) & (py < H) & (al > 1 / 255)
            jj = np.broadcast_to(j[:, None], al.shape)[ok]
            parts.append((jj, (py * W + px)[ok].astype(np.int64), al[ok], np.broadcast_to((st * st)[:, None], al.shape)[ok]))
        if not parts:
            continue
        jj, p, al, area = (np.concatenate(t) for t in zip(*parts))
        yield g, jj, p, al, area, np.exp(logT[p])
        logT += np.bincount(p, weights=np.log1p(-al), minlength=H * W).astype(np.float32)


def vote_view(xyz, cov, opa, cam, lab, vote):
    """한 사진의 2D 분류(lab, H×W)로 가우시안마다 표: vote[g, 분류] += 남은 투과율 × 알파 × 표본이 대신하는 칸 수."""
    H, W = lab.shape
    labf = lab.reshape(-1).astype(np.int64)
    for g, jj, p, al, area, T in _footprints(xyz, cov, opa, cam, H, W):
        loc = np.bincount(jj * NC + labf[p], weights=T * al * area, minlength=len(g) * NC).reshape(len(g), NC)
        vote[g] += loc.astype(np.float32)


def render_labels(xyz, cov, opa, cam, seg, H, W):
    """분류된 가우시안(seg, uint8)을 한 시점에 그린 분류 화면(H×W, 0 = 아무 것도 안 그려짐). 채점·확인용.
    분류별로 남은 투과율 × 알파를 모으고 표본 사이 빈 칸은 5×5 합으로 메움."""
    acc = np.zeros(H * W * NC, np.float64)
    segl = seg.astype(np.int64)
    for g, jj, p, al, area, T in _footprints(xyz, cov, opa, cam, H, W):
        acc += np.bincount(p * NC + segl[g[jj]], weights=T * al, minlength=H * W * NC)
    A = acc.reshape(H, W, NC)
    P = np.pad(A, ((2, 2), (2, 2), (0, 0)))
    c = P.cumsum(0).cumsum(1)
    c = np.pad(c, ((1, 0), (1, 0), (0, 0)))
    box = c[5:, 5:] - c[:-5, 5:] - c[5:, :-5] + c[:-5, :-5]
    return np.where(box.sum(2) > .5, box.argmax(2), 0).astype(np.uint8)


def held_out(views, every: int):
    """채점용으로 투표에서 뺄 사진 — 이름 순 k 번째 중 k % every == every // 2 (정답 표시 사진과 같은 규칙)."""
    return {Path(v["name"]).stem for k, v in enumerate(views) if every and k % every == every // 2}


def segment(result: Path, sparse: Path, images: Path, mdir: Path, log=print, skip=(), masks_dir: Path | None = None,
            frac=lambda f: None, check=lambda: None, holdout: int = 0, provider: str = "auto"):
    """결과 폴더(model.ply · align.json)의 segments/ 에 segments.bin · segments_conf.bin · segments.json 을 씀.
    holdout=N(시험용): 이름 순 N장마다 1장(held_out)을 투표에서 빼 둠 — 그 사진으로 채점."""
    from PIL import Image
    t0 = time.time()
    align = json.loads((result / "align.json").read_text(encoding="utf-8"))
    views = load_views(sparse, align)
    skip = set(skip) | held_out(views, holdout)
    views = [v for v in views if Path(v["name"]).stem not in skip]
    xyz, cov, opa = load_splats(result / "model.ply")
    n = len(xyz)
    log(f"splats {n:,}, photos {len(views)}" + (f" ({len(skip)} held out)" if skip else ""))
    lab_of = None
    if masks_dir is None:
        lab_of = Labeller(mdir, provider=provider, log=log)
    vote = np.zeros((n, NC), np.float32)
    t2, tv = 0.0, 0.0
    for k, v in enumerate(views):
        check()                                           # 취소하면 여기서 예외
        t = time.time()
        if masks_dir is not None:
            lab = np.asarray(Image.open(masks_dir / (Path(v["name"]).stem + ".png")))
        else:
            try:
                lab = lab_of.label(images / v["name"])
            except Exception as e:  # noqa: BLE001  — GPU 에서 실행 중 오류(메모리 부족·DLL 판 안 맞음 등)면 CPU 로 바꿔 이어서
                if lab_of.used == "CPUExecutionProvider" or type(e).__name__ == "Cancelled":
                    raise
                log(f"{lab_of.used} error on {v['name']} ({str(e).splitlines()[0][:200]}) — switching to CPU")
                lab_of = Labeller(mdir, provider="cpu", log=log)
                lab_of.cpu_hint = True
                log(CUDA_HINT)
                lab = lab_of.label(images / v["name"])
        t2 += time.time() - t; t = time.time()
        H, W = lab.shape
        lab = np.asarray(Image.fromarray(lab).resize((round(W * VOTE_SCALE), round(H * VOTE_SCALE)), Image.NEAREST))
        vote_view(xyz, cov, opa, v, lab, vote)
        tv += time.time() - t
        frac((k + 1) / len(views))
        if (k + 1) % 20 == 0 or k + 1 == len(views):
            log(f"{k + 1}/{len(views)} photos (2D {t2 / (k + 1):.1f}s, vote {tv / (k + 1):.1f}s per photo)")
    tot = vote[:, 1:].sum(1)
    seg = np.where(tot > 0, vote[:, 1:].argmax(1) + 1, 0).astype(np.uint8)
    conf = np.where(tot > 0, np.round(vote[:, 1:].max(1) / np.maximum(tot, 1e-12) * 255), 0).astype(np.uint8)
    from hd_lod import SEG_DIR
    sd = result / SEG_DIR
    sd.mkdir(exist_ok=True)
    for f in ("segments.json", "segments.bin", "segments_conf.bin", "segments_lod.bin", "segments_lod_conf.bin",
              "segments_tiles.bin", "segments_tiles_conf.bin"):
        (result / f).unlink(missing_ok=True)           # 옛 배치(결과 폴더 맨 위)를 다시 돌린 경우
    seg.tofile(sd / "segments.bin"); conf.tofile(sd / "segments_conf.bin")
    counts = {int(c): int(x) for c, x in zip(*np.unique(seg, return_counts=True))}
    meta = dict(format=FORMAT, count=n, source="../model.ply", data="segments.bin", confidence="segments_conf.bin",
                classes=[dict(id=0, name="미분류", nameEn="Unclassified", color=[60, 60, 60])] +
                        [dict(id=c[0], name=c[1], nameEn=c[2], color=list(c[3])) for c in CLASSES],
                counts=counts, models=MODELS, views=len(views), heldOut=sorted(skip),
                runtime=lab_of.used if lab_of else None, cpuHint=bool(lab_of and lab_of.cpu_hint), seconds=dict(labels=round(t2), vote=round(tv)),
                createdAt=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (sd / "segments.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    from hd_lod import segments_to_lod
    if segments_to_lod(result):          # tiles · model.rad 잎 순서판(segments_lod.bin) — export 가 남긴 lod_order.bin 으로
        meta = json.loads((sd / "segments.json").read_text(encoding="utf-8"))
    log(f"done in {time.time() - t0:.0f}s")
    return meta


def colour_ply(result: Path, out: Path | None = None):
    """확인용: model.ply 의 색을 분류 색으로 바꾼 PLY(model_segments.ply) — H-Space 에 끌어다 놓으면 분류가 보임.
    밝기 변화(SH 1차 이상)는 0 으로, 위치·크기·불투명도는 그대로."""
    from hd_ply import write_ply
    props, D, comments = read_ply(result / "model.ply")
    from hd_lod import seg_meta_path
    mp = seg_meta_path(result)
    seg = np.fromfile(mp.parent / json.loads(mp.read_text(encoding="utf-8")).get("data", "segments.bin"), np.uint8)
    if len(seg) != len(D):
        raise ValueError("segments.bin does not match model.ply")
    col = np.zeros((NC, 3), np.float32); col[0] = (60, 60, 60)
    for c in CLASSES:
        col[c[0]] = c[3]
    rgb = col[seg] / 255
    ix = {p: i for i, p in enumerate(props)}
    D = D.copy()
    for k in range(3):
        D[:, ix[f"f_dc_{k}"]] = (rgb[:, k] - .5) / 0.28209479177387814
    for p in props:
        if p.startswith("f_rest_"):
            D[:, ix[p]] = 0
    out = out or result / "model_segments.ply"
    write_ply(out, props, D, comments=[*comments, "comment segments colour preview (harangdrone.segments/1)"])
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="3DGS 자동 분류 (결과 폴더에 segments.* 를 씀)")
    ap.add_argument("result"); ap.add_argument("sparse", nargs="?"); ap.add_argument("images", nargs="?")
    ap.add_argument("--models"); ap.add_argument("--masks"); ap.add_argument("--skip", default="")
    ap.add_argument("--holdout", type=int, default=0, help="이름 순 N장마다 1장을 투표에서 뺌(채점용, 정답 사진 규칙 = 8)")
    ap.add_argument("--provider", default="auto", choices=["auto", "cpu", "dml", "cuda"])
    ap.add_argument("--colour-ply", action="store_true", help="분류 색 PLY 만 만듦(model_segments.ply)")
    a = ap.parse_args()
    if a.colour_ply:
        print(colour_ply(Path(a.result)))
    else:
        mdir = Path(a.models or "")
        if not a.masks and not models_ready(mdir):
            download_models(mdir)
        segment(Path(a.result), Path(a.sparse), Path(a.images), mdir, skip=[s for s in a.skip.split(",") if s],
                masks_dir=Path(a.masks) if a.masks else None, holdout=a.holdout, provider=a.provider)
