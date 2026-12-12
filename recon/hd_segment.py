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


def download_models(mdir: Path, log=print, check=lambda: None, tries: int = 5):
    """빠진 모델 파일만 내려받음. .part 로 받다 끊기면 이어 받고(Range), 크기·SHA-256 이 맞을 때만 이름을 바꿈."""
    import urllib.error
    import urllib.request
    mdir.mkdir(parents=True, exist_ok=True)
    for name, (url, sha, size) in MODEL_FILES.items():
        dst = mdir / name
        if dst.is_file() and dst.stat().st_size == size:
            continue
        tmp = dst.with_suffix(dst.suffix + ".part")
        for attempt in range(tries):
            got = tmp.stat().st_size if tmp.exists() else 0
            if got > size:
                tmp.unlink(); got = 0
            if got < size:
                log(f"download {name} ({size / 1e6:.0f} MB)" + (f", resuming at {got / size * 100:.0f}%" if got else ""))
                req = urllib.request.Request(url, headers={"User-Agent": "HSpatialStudio", **({"Range": f"bytes={got}-"} if got else {})})
                try:
                    with urllib.request.urlopen(req, timeout=60) as r:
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


class Labeller:
    """사진 → 2D 분류 마스크(uint8, 0 = 아무 것도 안 잡힘)."""

    def __init__(self, mdir: Path, threads: int = 0):
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads:
            so.intra_op_num_threads = threads
        pv = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in ort.get_available_providers()] + ["CPUExecutionProvider"]
        self.gd = ort.InferenceSession(str(mdir / "gd.onnx"), so, providers=pv)
        self.enc = ort.InferenceSession(str(mdir / "vision_encoder.onnx"), so, providers=pv)
        self.dec = ort.InferenceSession(str(mdir / "prompt_encoder_mask_decoder.onnx"), so, providers=pv)
        self.SH, self.SW = self.gd.get_inputs()[0].shape[2:]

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


def vote_view(xyz, cov, opa, cam, lab, vote, chunk: int = 1 << 16):
    """한 사진의 2D 분류(lab, H×W)로 가우시안마다 표: vote[g, 분류] += 남은 투과율 × 알파 × 표본이 대신하는 칸 수.
    가우시안을 깊이 순 묶음으로 처리 — 같은 묶음 안의 앞뒤는 무시(앞 묶음까지의 투과율만 씀)."""
    H, W = lab.shape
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
    labf = lab.reshape(-1).astype(np.int64)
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
        w = np.exp(logT[p]) * al * area
        loc = np.bincount(jj * NC + labf[p], weights=w, minlength=len(g) * NC).reshape(len(g), NC)
        vote[g] += loc.astype(np.float32)
        logT += np.bincount(p, weights=np.log1p(-al), minlength=H * W).astype(np.float32)


def segment(result: Path, sparse: Path, images: Path, mdir: Path, log=print, skip=(), masks_dir: Path | None = None,
            frac=lambda f: None, check=lambda: None):
    """결과 폴더(model.ply · align.json)에 segments.bin · segments_conf.bin · segments.json 을 씀."""
    from PIL import Image
    t0 = time.time()
    align = json.loads((result / "align.json").read_text(encoding="utf-8"))
    views = [v for v in load_views(sparse, align) if Path(v["name"]).stem not in set(skip)]
    xyz, cov, opa = load_splats(result / "model.ply")
    n = len(xyz)
    log(f"splats {n:,}, photos {len(views)}")
    lab_of = None
    if masks_dir is None:
        lab_of = Labeller(mdir)
    vote = np.zeros((n, NC), np.float32)
    t2, tv = 0.0, 0.0
    for k, v in enumerate(views):
        check()                                           # 취소하면 여기서 예외
        t = time.time()
        if masks_dir is not None:
            lab = np.asarray(Image.open(masks_dir / (Path(v["name"]).stem + ".png")))
        else:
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
    seg.tofile(result / "segments.bin"); conf.tofile(result / "segments_conf.bin")
    counts = {int(c): int(x) for c, x in zip(*np.unique(seg, return_counts=True))}
    meta = dict(format=FORMAT, count=n, source="model.ply", data="segments.bin", confidence="segments_conf.bin",
                classes=[dict(id=0, name="미분류", nameEn="Unclassified", color=[60, 60, 60])] +
                        [dict(id=c[0], name=c[1], nameEn=c[2], color=list(c[3])) for c in CLASSES],
                counts=counts, models=MODELS, views=len(views), createdAt=time.strftime("%Y-%m-%dT%H:%M:%S"))
    (result / "segments.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"done in {time.time() - t0:.0f}s")
    return meta


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="3DGS 자동 분류 (결과 폴더에 segments.* 를 씀)")
    ap.add_argument("result"); ap.add_argument("sparse"); ap.add_argument("images")
    ap.add_argument("--models", required=True); ap.add_argument("--masks"); ap.add_argument("--skip", default="")
    a = ap.parse_args()
    segment(Path(a.result), Path(a.sparse), Path(a.images), Path(a.models), skip=[s for s in a.skip.split(",") if s],
            masks_dir=Path(a.masks) if a.masks else None)
