"""
360 원본(렌즈 2개 어안) — COLMAP 이 위치·렌즈 보정을 마친 어안 사진을 학습용 일반(핀홀) 사진 여러 장으로 펼침

COLMAP image_undistorter 는 어안 한 장을 일반 사진 한 장으로 펴므로 화각 180° 가까운 어안에는 맞지 않음(가장자리가 무한히 늘어남).
그래서 렌즈마다 가운데 1장 + 둘레 6장(렌즈 축에서 60° 기운 방향)의 90° 화각 사진으로 나누고, 렌즈 중심에서 MAX_DEG 밖은
마스크(학습에서 제외)로 둠. 각 사진의 위치·방향은 어안 사진의 위치 × 펼친 방향 회전으로 계산해 COLMAP 모델로 씀(Brush 가 읽음).
COLMAP OPENCV_FISHEYE: θ = atan(r), θd = θ(1 + k1θ² + k2θ⁴ + k3θ⁶ + k4θ⁸), u = fx·θd/r·a + cx (a = x/z, r = √(a²+b²)).
"""
from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np


def tr(ko: str, en: str) -> str:
    """화면에 보일 문장 — 한글판·영문판 (recon/hd_i18n)."""
    from hd_i18n import tr as _tr
    return _tr(ko, en)

VIEW_FOV = 90.0
RING_N, RING_TILT = 6, 60.0
MAX_DEG = 93.0        # 학습용 펼치기 범위(위치 계산은 media.FISH_MAX_DEG=88° 안쪽 특징점만) — 두 렌즈가 수평선 근처를 함께 덮게
CAMERA_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4), 3: ("RADIAL", 5), 4: ("OPENCV", 8),
                 5: ("OPENCV_FISHEYE", 8), 6: ("FULL_OPENCV", 12), 7: ("FOV", 5), 8: ("SIMPLE_RADIAL_FISHEYE", 4),
                 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12), 11: ("RAD_TAN_THIN_PRISM_FISHEYE", 16)}


def read_cameras(path: Path):
    out = {}
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            cid, model, w, h = struct.unpack("<IiQQ", f.read(24))
            k = CAMERA_MODELS[model][1]
            out[cid] = dict(model=CAMERA_MODELS[model][0], w=w, h=h, params=np.array(struct.unpack(f"<{k}d", f.read(8 * k))))
    return out


def write_cameras(path: Path, cams: dict):
    ids = {v[0]: k for k, v in CAMERA_MODELS.items()}
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(cams)))
        for cid, c in cams.items():
            f.write(struct.pack("<IiQQ", cid, ids[c["model"]], c["w"], c["h"]))
            f.write(struct.pack(f"<{len(c['params'])}d", *c["params"]))


def view_rotations():
    """각 펼친 사진의 cam_from_fisheye 회전. 0 = 렌즈 축, 1.. = 둘레(렌즈 축에서 RING_TILT 기움)."""
    out = [np.eye(3)]
    T = math.radians(RING_TILT)
    for i in range(RING_N):
        az = 2 * math.pi * i / RING_N
        z = np.array([math.sin(T) * math.cos(az), math.sin(T) * math.sin(az), math.cos(T)])   # 이 사진이 보는 방향(어안 좌표)
        x = np.array([-math.sin(az), math.cos(az), 0.0])                                    # 둘레 방향
        y = np.cross(z, x)                                                                  # x × y = z (오른손 좌표)
        out.append(np.stack([x, y, z], 1).T)                                                # cam_from_fish
    return out


class FishSplitter:
    def __init__(self, side: int):
        self.side = side
        self.f = side / (2 * math.tan(math.radians(VIEW_FOV) / 2))
        x, y = np.meshgrid(np.arange(side, dtype=np.float64) + 0.5, np.arange(side, dtype=np.float64) + 0.5)
        r = np.stack([(x - side / 2) / self.f, (y - side / 2) / self.f, np.ones_like(x)], -1).reshape(-1, 3)
        self.rays = r / np.linalg.norm(r, axis=1, keepdims=True)
        self.R = view_rotations()
        self._maps = {}

    def _map(self, key, cam):
        if key in self._maps:
            return self._maps[key]
        fx, fy, cx, cy, k1, k2, k3, k4 = cam["params"]
        W, H = cam["w"], cam["h"]
        maps = []
        for Rv in self.R:
            d = self.rays @ Rv                                   # 펼친 사진 광선 → 어안 카메라 좌표 (Rv = cam_from_fish → d·Rv = Rvᵀd)
            z = d[:, 2]
            theta = np.arccos(np.clip(z, -1, 1))
            rr = np.hypot(d[:, 0], d[:, 1])
            t2 = theta * theta
            td = theta * (1 + k1 * t2 + k2 * t2 ** 2 + k3 * t2 ** 3 + k4 * t2 ** 4)
            s = np.where(rr > 1e-12, td / np.maximum(rr, 1e-12), 0.0)
            u = fx * s * d[:, 0] + cx - 0.5
            v = fy * s * d[:, 1] + cy - 0.5
            ok = (theta <= math.radians(MAX_DEG)) & (u >= 0) & (v >= 0) & (u <= W - 1.001) & (v <= H - 1.001)
            u = np.clip(u, 0, W - 1.001); v = np.clip(v, 0, H - 1.001)
            x0, y0 = np.floor(u), np.floor(v)
            fxv, fyv = (u - x0).astype(np.float32), (v - y0).astype(np.float32)
            i00 = (y0 * W + x0).astype(np.int64)
            maps.append((i00, fxv, fyv, (ok * 255).astype(np.uint8).reshape(self.side, self.side), float(ok.mean())))
        self._maps[key] = maps
        return maps

    def split(self, img: np.ndarray, key, cam):
        H, W = img.shape[:2]
        flat = img.reshape(-1, img.shape[2]).astype(np.float32)
        for i, (i00, fx, fy, m, frac) in enumerate(self._map(key, cam)):
            fxe, fye = fx[:, None], fy[:, None]
            top = flat[i00] * (1 - fxe) + flat[i00 + 1] * fxe
            bot = flat[i00 + W] * (1 - fxe) + flat[i00 + W + 1] * fxe
            out = np.clip(top * (1 - fye) + bot * fye + 0.5, 0, 255).astype(np.uint8).reshape(self.side, self.side, -1)
            yield i, out, m, frac


def make_dataset(model: Path, img_root: Path, ds: Path, side: int, log=print, cancel=lambda: False):
    """COLMAP 모델(어안 카메라 + 일반 카메라 섞여도 됨) → Brush 용 dataset(images · masks · sparse/0).
    어안 사진은 펼치고, 일반 카메라 사진은 COLMAP 왜곡 보정 결과를 써야 하므로 여기서는 어안 전용 모델만 받음."""
    import sys
    from PIL import Image
    here = Path(__file__).resolve().parent
    for cand in (here.parent / "recon", here / "recon"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    from hd_colmap import qvec2rotmat, read_images, read_points, rotmat2qvec, write_images, write_points
    cams = read_cameras(model / "cameras.bin")
    imgs = read_images(model / "images.bin")
    sp = FishSplitter(side)
    out_imgs, n = [], 0
    (ds / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    for k, im in enumerate(sorted(imgs, key=lambda x: x["name"])):
        if cancel():
            return None
        cam = cams[im["cam"]]
        if cam["model"] != "OPENCV_FISHEYE":
            raise RuntimeError(tr("어안이 아닌 카메라가 섞여 있습니다: ", "Non-fisheye camera mixed in: ") + im["name"])
        arr = np.asarray(Image.open(img_root / im["name"]).convert("RGB"))
        Rw = qvec2rotmat(im["q"]); C = -Rw.T @ im["t"]
        stem = Path(im["name"])
        for i, view, m, frac in sp.split(arr, im["cam"], cam):
            if frac < 0.15:                                   # 거의 다 렌즈 밖인 방향은 버림
                continue
            rel = f"{stem.parent}/v{i}/{stem.stem}.jpg"
            dst = ds / "images" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(view).save(dst, quality=93)
            if frac < 0.999:
                mp = ds / "masks" / (rel + ".png")
                mp.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(m).save(mp)
            R = sp.R[i] @ Rw
            n += 1
            out_imgs.append(dict(id=n, q=rotmat2qvec(R), t=-R @ C, cam=1, name=rel, np2=0, raw=b""))
        if k % 20 == 0:
            log(tr(f"   펼치기 {k + 1}/{len(imgs)}", f"   splitting {k + 1}/{len(imgs)}"))
    write_cameras(ds / "sparse" / "0" / "cameras.bin",
                  {1: dict(model="PINHOLE", w=side, h=side, params=np.array([sp.f, sp.f, side / 2, side / 2]))})
    write_images(ds / "sparse" / "0" / "images.bin", out_imgs)
    ids, xyz, rgb, err, _ = read_points(model / "points3D.bin")
    write_points(ds / "sparse" / "0" / "points3D.bin", ids, xyz, rgb, err, [(0, b"")] * len(ids))
    return n


def rig_rotation(m0: Path, m1: Path, prefix0: str, prefix1: str):
    """렌즈 0·1 을 따로 계산한 두 모델에서 같은 순간 사진들의 '움직임 회전'을 비교해 렌즈1←렌즈0 회전 X 를 구함(손-눈 보정).
    두 모델의 좌표계·축척이 달라도 됨: 렌즈0 의 i→j 회전 A, 렌즈1 의 B 이면 B = X A Xᵀ → 회전축 b = X a.
    → (X, 회전축 어긋남 중앙값(°), 쌍 수) 또는 None(같은 순간 사진이 적거나 기체가 한 축으로만 돌아 정할 수 없을 때)."""
    import sys
    here = Path(__file__).resolve().parent
    for cand in (here.parent / "recon", here / "recon"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    from hd_colmap import qvec2rotmat, read_images

    def load(m, pre):
        return {Path(im["name"]).name: qvec2rotmat(im["q"]) for im in read_images(m / "images.bin") if im["name"].startswith(pre)}
    A, B = load(m0, prefix0), load(m1, prefix1)
    common = sorted(set(A) & set(B))
    if len(common) < 8:
        return None
    step = max(1, len(common) // 120)
    common = common[::step]
    P, Q = [], []
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            Ra = A[common[j]] @ A[common[i]].T
            ca = (np.trace(Ra) - 1) / 2
            if ca > math.cos(math.radians(8)):                 # 8° 넘게 돈 쌍만(작은 회전은 축이 불안정)
                continue
            Rb = B[common[j]] @ B[common[i]].T
            a = np.array([Ra[2, 1] - Ra[1, 2], Ra[0, 2] - Ra[2, 0], Ra[1, 0] - Ra[0, 1]])
            b = np.array([Rb[2, 1] - Rb[1, 2], Rb[0, 2] - Rb[2, 0], Rb[1, 0] - Rb[0, 1]])
            if np.linalg.norm(a) < 1e-6 or np.linalg.norm(b) < 1e-6:
                continue
            P.append(a / np.linalg.norm(a)); Q.append(b / np.linalg.norm(b))
    if len(P) < 20:
        return None
    P, Q = np.array(P), np.array(Q)
    sv = np.linalg.svd(P, compute_uv=False) / math.sqrt(len(P))
    if sv[1] < 0.08:                                           # 거의 한 축(기수)으로만 돎 → 그 축 둘레 각도를 정할 수 없음
        return None
    best = None
    for _ in range(3):                                          # 어긋난 쌍을 빼며 다시 맞춤
        idx = np.arange(len(P)) if best is None else best[2]
        U, _, Vt = np.linalg.svd(P[idx].T @ Q[idx])
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        X = Vt.T @ D @ U.T
        res = np.degrees(np.arccos(np.clip(np.sum((P @ X.T) * Q, 1), -1, 1)))
        keep = np.where(res <= max(3.0, 2.5 * np.median(res)))[0]
        best = (X, float(np.median(res[keep])), keep)
    return best[0], best[1], len(best[2])
