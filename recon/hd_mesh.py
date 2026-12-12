"""
학습이 끝난 3DGS(정렬된 model.ply) + 카메라 위치 → 좌표가 있는 3D 메시(꼭짓점 색)

  1) 촬영 위치마다 가우시안을 화면 타원으로 찍어 깊이 지도를 만듦(앞에서부터 쌓은 불투명도가 0.5 넘는 깊이),
     색은 같은 위치의 원본(왜곡 편) 사진에서
  2) 깊이 지도들을 TSDF(표면까지의 부호 거리)로 합침 — 깊이 근처 광선 구간만 칸(복셀)에 기록하는 성긴 방식
  3) 칸 묶음별로 마칭 큐브 → 이음매 꼭짓점 합치기 → 작은 조각 제거 → 면 수 줄이기
  4) mesh/model.glb(+ asset.extras.hdGeoref) · model.obj · tileset.json(지도에 끌어다 놓으면 제자리)

좌표: 정렬된 PLY(x=동, y=아래, z=북) — 3DGS tiles 와 같은 기준이라 지도에서 정확히 겹침.
외부 의존: numpy, scikit-image(BSD, 마칭 큐브), scipy(BSD, 연결 조각), fast-simplification(MIT, 면 줄이기).
"""
from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import numpy as np

from hd_colmap import qvec2rotmat, read_images
from hd_holes import fill_holes as fill_mesh_holes
from hd_ply import read_ply
from hd_tiles import FLIP_X, enu_to_ecef_matrix

CAMERA_PARAMS = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12}


def read_cameras(path: Path):
    out = {}
    with open(path, "rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            cid, model, w, h = struct.unpack("<IiQQ", f.read(24))
            k = CAMERA_PARAMS[model]
            p = struct.unpack(f"<{k}d", f.read(8 * k))
            fx, fy = (p[0], p[0]) if model == 0 else (p[0], p[1])
            cx, cy = (p[1], p[2]) if model == 0 else (p[2], p[3])
            out[cid] = dict(model=model, w=w, h=h, fx=fx, fy=fy, cx=cx, cy=cy)
    return out


def load_cameras(sparse: Path, align: dict):
    """COLMAP(학습 좌표) 카메라 → 정렬 좌표의 (중심 C, world→cam 회전 Rc, 내부값)."""
    s, R, t = align["scale"], np.array(align["rotation"]), np.array(align["translation"])
    cams = read_cameras(sparse / "cameras.bin")
    out = []
    for im in read_images(sparse / "images.bin"):
        r = qvec2rotmat(im["q"])
        C = -r.T @ im["t"]
        out.append(dict(name=im["name"], C=s * (R @ C) + t, Rc=r @ R.T, **cams[im["cam"]]))
    return out


def load_gaussians(ply: Path, min_opacity: float = 0.02, max_size: float = 20.0):
    """정렬된 PLY → 위치, 3D 공분산(6값: xx xy xz yy yz zz), 불투명도."""
    props, D, _ = read_ply(ply)
    ix = {p: i for i, p in enumerate(props)}
    opa = 1 / (1 + np.exp(-D[:, ix["opacity"]].astype(np.float64)))
    sc = np.exp(D[:, [ix["scale_0"], ix["scale_1"], ix["scale_2"]]].astype(np.float64))
    keep = (opa >= min_opacity) & (sc.max(1) <= max_size)
    D, opa, sc = D[keep], opa[keep], sc[keep]
    q = D[:, [ix["rot_0"], ix["rot_1"], ix["rot_2"], ix["rot_3"]]].astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], 1),
                  np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], 1),
                  np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], 1)], 1)
    M = R * sc[:, None, :]                                     # R·S
    S = M @ M.transpose(0, 2, 1)
    cov = np.stack([S[:, 0, 0], S[:, 0, 1], S[:, 0, 2], S[:, 1, 1], S[:, 1, 2], S[:, 2, 2]], 1).astype(np.float32)
    return D[:, [ix["x"], ix["y"], ix["z"]]].astype(np.float64), cov, opa.astype(np.float32)


def render_depth(cam, pos, cov, opa, width: int, zmin: float, zmax: float, bins: int = 96, rmax: int = 12, sigmas: float = 2.5):
    """3DGS 깊이 지도(광선 방향 z): 가우시안을 화면 타원으로 찍어 깊이 칸(로그 간격)마다 불투명도를 쌓고,
    앞에서부터 누적 불투명도가 0.5 를 넘는 칸의 가중 평균 깊이를 표면으로 씀(정렬 없이 bincount 만)."""
    k = width / cam["w"]
    W, H = width, int(round(cam["h"] * k))
    fx, fy, cx, cy = cam["fx"] * k, cam["fy"] * k, cam["cx"] * k, cam["cy"] * k
    Rc = cam["Rc"]
    Xc = (pos - cam["C"]) @ Rc.T
    z = Xc[:, 2]
    m = (z > zmin) & (z < zmax)
    u0 = fx * Xc[:, 0] / np.where(m, z, 1) + cx
    v0 = fy * Xc[:, 1] / np.where(m, z, 1) + cy
    m &= (u0 > -rmax) & (u0 < W + rmax) & (v0 > -rmax) & (v0 < H + rmax)
    idx = np.nonzero(m)[0]
    X, z, u0, v0, o = Xc[idx], z[idx], u0[idx], v0[idx], opa[idx]
    c6 = cov[idx].astype(np.float64)
    Sw = np.stack([c6[:, [0, 1, 2]], c6[:, [1, 3, 4]], c6[:, [2, 4, 5]]], 1)      # (n,3,3) 월드
    Sc = Rc @ Sw @ Rc.T                                                          # 카메라 좌표
    J = np.zeros((len(z), 2, 3))
    J[:, 0, 0] = fx / z; J[:, 0, 2] = -fx * X[:, 0] / z ** 2
    J[:, 1, 1] = fy / z; J[:, 1, 2] = -fy * X[:, 1] / z ** 2
    C2 = J @ Sc @ J.transpose(0, 2, 1)
    a_, b_, d_ = C2[:, 0, 0] + 0.3, C2[:, 0, 1], C2[:, 1, 1] + 0.3
    det = a_ * d_ - b_ * b_
    mid = 0.5 * (a_ + d_)
    lam = mid + np.sqrt(np.maximum(mid * mid - det, 0))
    r = np.ceil(sigmas * np.sqrt(lam)).astype(np.int64)
    ok = (det > 0) & (r <= rmax)
    ia, ib, id_ = d_ / det, -b_ / det, a_ / det                                  # 역행렬(conic)
    lz0, lz1 = np.log(zmin), np.log(zmax)
    zb = np.clip(((np.log(z) - lz0) / (lz1 - lz0) * bins).astype(np.int64), 0, bins - 1)
    A = np.zeros(W * H * bins); AZ = np.zeros(W * H * bins)
    for rr in range(1, rmax + 1):
        sel = np.nonzero(ok & (r == rr))[0]
        if not len(sel):
            continue
        g = np.arange(-rr, rr + 1)
        dx, dy = np.meshgrid(g, g); dx, dy = dx.ravel(), dy.ravel()
        for ch in np.array_split(sel, max(1, len(sel) * len(dx) // 20_000_000 + 1)):
            pu = np.floor(u0[ch])[:, None].astype(np.int64) + dx[None]
            pv = np.floor(v0[ch])[:, None].astype(np.int64) + dy[None]
            ex = pu + 0.5 - u0[ch][:, None]; ey = pv + 0.5 - v0[ch][:, None]
            pw = -0.5 * (ia[ch][:, None] * ex * ex + 2 * ib[ch][:, None] * ex * ey + id_[ch][:, None] * ey * ey)
            al = np.minimum(0.99, o[ch][:, None] * np.exp(pw))
            keep = (al > 1 / 255) & (pu >= 0) & (pu < W) & (pv >= 0) & (pv < H)
            tau = -np.log1p(-al[keep])                                           # 광학 두께
            rows = np.broadcast_to(np.arange(len(ch))[:, None], keep.shape)[keep]
            key = (pv[keep] * W + pu[keep]) * bins + zb[ch][rows]
            A += np.bincount(key, tau, W * H * bins)
            AZ += np.bincount(key, tau * z[ch][rows], W * H * bins)
    A = A.reshape(H * W, bins); AZ = AZ.reshape(H * W, bins)
    cum = np.cumsum(A, 1)
    hit = cum[:, -1] >= np.log(2)                                                 # 누적 불투명도 0.5 이상
    b = np.argmax(cum >= np.log(2), 1)
    rows = np.arange(H * W)
    lo, hi = np.maximum(b - 1, 0), np.minimum(b + 1, bins - 1)                    # 표면 칸 ±1 의 가중 평균 깊이
    num = AZ[rows, lo] + AZ[rows, b] * (b != lo) + AZ[rows, hi] * (hi != b)
    den = A[rows, lo] + A[rows, b] * (b != lo) + A[rows, hi] * (hi != b)
    depth = np.where(hit & (den > 0), num / np.maximum(den, 1e-12), np.inf).astype(np.float32)
    return depth.reshape(H, W), (fx, fy, cx, cy)


def load_photo(path: Path, W: int, H: int):
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB").resize((W, H), Image.BILINEAR), np.float32) / 255


class SparseTSDF:
    """칸 열쇠(int64) → (부호 거리 합, 가중치 합, 색 합). 묶음마다 모았다가 주기적으로 합침."""

    def __init__(self, voxel: float, trunc: float, origin: np.ndarray):
        self.v, self.trunc, self.o = voxel, trunc, origin
        self.keys = np.zeros(0, np.int64)
        self.acc = np.zeros((0, 5), np.float64)           # sdf, w, r, g, b
        self._pk, self._pa, self._pn = [], [], 0

    @staticmethod
    def pack(ijk):
        return ((ijk[:, 0] + (1 << 20)) << 42) | ((ijk[:, 1] + (1 << 20)) << 21) | (ijk[:, 2] + (1 << 20))

    @staticmethod
    def unpack(k):
        return np.stack([(k >> 42) - (1 << 20), ((k >> 21) & ((1 << 21) - 1)) - (1 << 20), (k & ((1 << 21) - 1)) - (1 << 20)], 1)

    def add(self, P, sdf, w, rgb):
        ijk = np.floor((P - self.o) / self.v).astype(np.int64)
        k = self.pack(ijk)
        a = np.empty((len(k), 5), np.float64)
        a[:, 0] = sdf * w; a[:, 1] = w; a[:, 2:] = rgb * w[:, None]
        self._pk.append(k); self._pa.append(a); self._pn += len(k)
        if self._pn > 40_000_000:
            self.flush()

    def flush(self):
        if not self._pk:
            return
        k = np.concatenate([self.keys] + self._pk)
        a = np.concatenate([self.acc] + self._pa)
        self._pk, self._pa, self._pn = [], [], 0
        uk, inv = np.unique(k, return_inverse=True)
        acc = np.zeros((len(uk), 5), np.float64)
        for j in range(5):
            acc[:, j] = np.bincount(inv, a[:, j], len(uk))
        self.keys, self.acc = uk, acc


def integrate(tsdf: SparseTSDF, depth, col, intr, cam, near: float, step_px: int = 1):
    """깊이 지도의 각 화소 광선에서 표면 앞뒤 ±trunc 구간만 칸에 기록(앞쪽 +, 뒤쪽 −).
    광선 무게 = 화소가 덮는 면적 / 칸 면적(최대 1) × 거리 감쇠 → 칸 하나가 사진 한 장에서 받는 무게가 약 1,
    칸 크기와 관계없이 '몇 장의 사진에서 봤는지'로 걸러낼 수 있음."""
    fx, fy, cx, cy = intr
    H, W = depth.shape
    vv, uu = np.mgrid[0:H:step_px, 0:W:step_px]
    d = depth[vv, uu].ravel()
    m = np.isfinite(d)
    vv, uu, d = vv.ravel()[m], uu.ravel()[m], d[m]
    c = col[vv, uu]
    ray = np.stack([(uu - cx) / fx, (vv - cy) / fy, np.ones_like(d)], 1)          # z=1 인 광선
    ray_w = ray @ cam["Rc"]                                                        # 월드 방향(z 거리 1당)
    foot = d * step_px / fx                                                        # 화소가 덮는 폭(m)
    w = (np.minimum(1.0, (foot / tsdf.v) ** 2) * np.minimum(1.0, near / d)).astype(np.float64)   # 먼 화소는 가볍게
    step = tsdf.v
    n_side = int(np.ceil(tsdf.trunc / step))
    for j in range(-n_side, n_side + 1):
        off = j * step                                                             # 표면에서 광선 방향으로(뒤 = +)
        dd = d + off / np.linalg.norm(ray, axis=1)
        P = cam["C"] + ray_w * dd[:, None]
        sdf = np.clip(-off / tsdf.trunc, -1, 1)
        tsdf.add(P, np.full(len(d), sdf), w, c)


def seen_through(P, cams, depths, intrs, voxel: float, min_views: int = 2):
    """점마다 '사진에서 그 자리 너머가 보이는가'(3DGS 깊이가 점보다 확실히 멀다) 투표.
    반환: (보이는 너머 표 수, 그 점을 화면 안에 담은 사진 수). 실제로 뚫린 곳(전선·난간 사이)을 막지 않으려고 씀."""
    through = np.zeros(len(P), np.int32); seen = np.zeros(len(P), np.int32)
    for cam, d, (fx, fy, cx, cy) in zip(cams, depths, intrs):
        H, W = d.shape
        X = (P - cam["C"]) @ cam["Rc"].T
        z = X[:, 2]
        ok = z > 0.5
        u = np.round(fx * X[:, 0] / np.where(ok, z, 1) + cx).astype(np.int64)
        v = np.round(fy * X[:, 1] / np.where(ok, z, 1) + cy).astype(np.int64)
        ok &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
        i = np.flatnonzero(ok)
        dd = d[v[i], u[i]]
        tol = np.maximum(4 * voxel, 0.02 * z[i])
        fin = np.isfinite(dd)
        seen[i[fin]] += 1
        through[i[fin & (dd > z[i] + tol)]] += 1
    return through, seen


def fill_gaps(keys, sdf, rgb, iters: int = 2):
    """관측 안 된 칸 중 관측된 이웃(6방향)이 2개 이상이면 그 평균으로 채움 — 광선 표본 사이 빈틈 메우기."""
    steps = np.array([1, -1, 1 << 21, -(1 << 21), 1 << 42, -(1 << 42)], np.int64)
    for _ in range(iters):
        cand = np.unique((keys[:, None] + steps[None]).ravel())
        cand = cand[~np.isin(cand, keys, assume_unique=True)]
        if not len(cand):
            break
        nk = cand[:, None] + steps[None]
        pos = np.searchsorted(keys, nk)
        pos = np.minimum(pos, len(keys) - 1)
        hit = keys[pos] == nk
        cnt = hit.sum(1)
        ok = cnt >= 2
        if not ok.any():
            break
        cand, hit, pos, cnt = cand[ok], hit[ok], pos[ok], cnt[ok]
        sd = (np.where(hit, sdf[pos], 0).sum(1) / cnt).astype(np.float32)
        cl = (np.where(hit[..., None], rgb[pos], 0).sum(1) / cnt[:, None]).astype(np.float32)
        k2 = np.concatenate([keys, cand]); o = np.argsort(k2, kind="stable")
        keys, sdf, rgb = k2[o], np.concatenate([sdf, sd])[o], np.concatenate([rgb, cl])[o]
    return keys, sdf, rgb


def extract_mesh(tsdf: SparseTSDF, min_weight: float, block: int = 32, fill: int = 2):
    """묶음(block³ 칸)별 마칭 큐브 → 전체 좌표 꼭짓점·면·색."""
    from skimage.measure import marching_cubes
    tsdf.flush()
    w = tsdf.acc[:, 1]
    ok = w >= min_weight
    keys, acc = tsdf.keys[ok], tsdf.acc[ok]
    sdf = (acc[:, 0] / acc[:, 1]).astype(np.float32)
    rgb = (acc[:, 2:] / acc[:, 1:2]).astype(np.float32)
    keys, sdf, rgb = fill_gaps(keys, sdf, rgb, fill)
    ijk = tsdf.unpack(keys)
    bk = np.floor_divide(ijk, block)
    # 한 칸 겹치게: 각 칸을 자기 묶음 + (경계면이면) 앞 묶음들에도 넣음
    entries = [(bk, ijk)]
    for dxyz in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]:
        d = np.array(dxyz)
        on = np.all((ijk % block == 0) | (d == 0), 1)
        entries.append((bk[on] - d, ijk[on]))
    B = np.concatenate([e[0] for e in entries]); I = np.concatenate([e[1] for e in entries])
    src = np.concatenate([np.arange(len(ijk))] + [np.nonzero(np.all((ijk % block == 0) | (np.array(d) == 0), 1))[0]
                                                  for d in [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)]])
    bkey = SparseTSDF.pack(B)
    o = np.argsort(bkey, kind="stable")
    bkey, I, src = bkey[o], I[o], src[o]
    starts = np.r_[0, np.nonzero(np.diff(bkey))[0] + 1, len(bkey)]
    Vs, Fs, Cs, nv = [], [], [], 0
    for a, b in zip(starts[:-1], starts[1:]):
        s_ = src[a:b]
        sd = sdf[s_]
        if sd.min() > 0 or sd.max() < 0 or b - a < 8:
            continue
        base = tsdf.unpack(bkey[a:a + 1])[0] * block
        loc = I[a:b] - base
        vol = np.ones((block + 1,) * 3, np.float32)
        msk = np.zeros((block + 1,) * 3, bool)
        cvol = np.zeros((block + 1,) * 3 + (3,), np.float32)
        vol[loc[:, 0], loc[:, 1], loc[:, 2]] = sd
        msk[loc[:, 0], loc[:, 1], loc[:, 2]] = True
        cvol[loc[:, 0], loc[:, 1], loc[:, 2]] = rgb[s_]
        # 칸 꼭짓점 8개가 모두 관측일 때만 면을 만듦. skimage 의 mask 는 칸의 '위 모서리'(+1,+1,+1) 값을 봄
        m8 = msk[:-1, :-1, :-1] & msk[1:, :-1, :-1] & msk[:-1, 1:, :-1] & msk[:-1, :-1, 1:] \
            & msk[1:, 1:, :-1] & msk[1:, :-1, 1:] & msk[:-1, 1:, 1:] & msk[1:, 1:, 1:]
        if not m8.any():
            continue
        mm = np.zeros_like(msk); mm[1:, 1:, 1:] = m8
        try:
            verts, faces, _, _ = marching_cubes(vol, 0.0, mask=mm, allow_degenerate=False)
        except (ValueError, RuntimeError):
            continue
        if not len(faces):
            continue
        vi = np.clip(np.round(verts).astype(np.int64), 0, block)
        Cs.append(cvol[vi[:, 0], vi[:, 1], vi[:, 2]])
        Vs.append(verts + base); Fs.append(faces + nv); nv += len(verts)
    V = np.concatenate(Vs) * tsdf.v + tsdf.o + tsdf.v / 2
    F = np.concatenate(Fs).astype(np.int64)
    C = np.concatenate(Cs)
    # 묶음 경계의 같은 꼭짓점 합치기
    q = np.round(V / (tsdf.v * 1e-3)).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    V, C, F = V[first], C[first], inv.ravel()[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return V, F, C


def keep_large(V, F, C, min_faces: int):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(V)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    fl = lab[F[:, 0]]
    cnt = np.bincount(fl, minlength=lab.max() + 1)
    F = F[cnt[fl] >= min_faces]
    used = np.unique(F)
    remap = np.full(n, -1, np.int64); remap[used] = np.arange(len(used))
    return V[used], remap[F], C[used]


def simplify(V, F, C, target_faces: int):
    if len(F) <= target_faces:
        return V, F, C
    import fast_simplification
    V2, F2 = fast_simplification.simplify(V.astype(np.float32), F.astype(np.int32), target_reduction=1 - target_faces / len(F))
    # 색은 가장 가까운 원래 꼭짓점에서 가져옴
    from scipy.spatial import cKDTree
    _, nn = cKDTree(V).query(V2)
    return V2.astype(np.float64), F2.astype(np.int64), C[nn]


def smooth(V, F, iters: int = 6, lam: float = 0.5, mu: float = -0.53):
    """Taubin 평활 — 표면의 자잘한 요철만 줄이고 전체 크기는 유지."""
    from scipy.sparse import coo_matrix, diags
    n = len(V)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    L = diags(1.0 / np.maximum(deg, 1)) @ A
    for _ in range(iters):
        V = V + lam * (L @ V - V)
        V = V + mu * (L @ V - V)
    return V


def write_glb(path: Path, V, F, C, extras: dict):
    """정렬 좌표(x=동, y=아래, z=북) → glTF(y-up: x=동, y=위, z=남), 꼭짓점 색, 법선."""
    P = (FLIP_X @ V.T).T.astype(np.float32)
    n = np.zeros_like(P)
    fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    lin = np.where(C <= 0.04045, C / 12.92, ((C + 0.055) / 1.055) ** 2.4)     # glTF 꼭짓점 색은 선형 색공간
    col = np.clip(np.round(lin * 255), 0, 255).astype(np.uint8)
    col4 = np.concatenate([col, np.full((len(col), 1), 255, np.uint8)], 1)
    idx = F.astype(np.uint32)
    blobs = [P.tobytes(), n.astype(np.float32).tobytes(), col4.tobytes(), idx.tobytes()]
    views, off = [], 0
    for i, b in enumerate(blobs):
        views.append(dict(buffer=0, byteOffset=off, byteLength=len(b), target=34963 if i == 3 else 34962))
        off += len(b) + (-len(b) % 4)
    accs = [dict(bufferView=0, componentType=5126, count=len(P), type="VEC3", min=P.min(0).tolist(), max=P.max(0).tolist()),
            dict(bufferView=1, componentType=5126, count=len(P), type="VEC3"),
            dict(bufferView=2, componentType=5121, normalized=True, count=len(P), type="VEC4"),
            dict(bufferView=3, componentType=5125, count=idx.size, type="SCALAR")]
    gltf = dict(asset=dict(version="2.0", generator="H-Spatial hd-recon", extras=extras),
                extensionsUsed=["KHR_materials_unlit"],                  # 색이 사진에서 와서 조명을 또 입히지 않음
                scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
                materials=[dict(pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, 1], metallicFactor=0, roughnessFactor=1), doubleSided=True,
                               extensions=dict(KHR_materials_unlit={}))],
                meshes=[dict(primitives=[dict(attributes=dict(POSITION=0, NORMAL=1, COLOR_0=2), indices=3, material=0, mode=4)])],
                buffers=[dict(byteLength=off)], bufferViews=views, accessors=accs)
    js = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + off))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", off, 0x004E4942))
        for b in blobs:
            f.write(b); f.write(b"\0" * (-len(b) % 4))
    return P


def write_obj(path: Path, P, F, C):
    """glTF 와 같은 좌표(y-up: x=동, y=위, z=남), 꼭짓점 색은 'v x y z r g b' 확장."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("# H-Spatial hd-recon mesh — y-up (x=east, y=up, z=south), metres; georef in model.json\n")
        np.savetxt(f, np.concatenate([P, C], 1), fmt="v %.4f %.4f %.4f %.3f %.3f %.3f")
        np.savetxt(f, F + 1, fmt="f %d %d %d")


def captured_of(align: dict) -> dict:
    """촬영 시각(align.json capturedAt·capturedEnd) — H-Spatial 이 asset.extras.hdGeoref.capturedAt 으로 읽음."""
    return {k: align[k] for k in ("capturedAt", "capturedEnd") if align.get(k)}


def write_tileset(out: Path, P, align: dict, name: str):
    geo = align.get("georef")
    enu = np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)
    lo, hi = enu.min(0), enu.max(0)
    c, h = (lo + hi) / 2, np.maximum((hi - lo) / 2, 0.01)
    ts = dict(asset=dict(version="1.1", generator="H-Spatial hd-recon",
                         extras=dict(hdGeoref=dict(mode=align["mode"], name=name, kind="mesh",
                                                   lat=geo["lat"] if geo else None, lon=geo["lon"] if geo else None,
                                                   groundUp=-align["groundY"], **captured_of(align)))),
              geometricError=float(np.linalg.norm(h) * 2),
              root=dict(boundingVolume=dict(box=[float(x) for x in (*c, h[0], 0, 0, 0, h[1], 0, 0, 0, h[2])]),
                        geometricError=0.0, refine="REPLACE", content=dict(uri="model.glb")))
    if geo:
        ts["root"]["transform"] = enu_to_ecef_matrix(geo["lat"], geo["lon"], 0.0).T.flatten().tolist()
    (out / "tileset.json").write_text(json.dumps(ts, ensure_ascii=False, indent=1), encoding="utf-8")


def total_ram() -> int:
    """이 컴퓨터의 전체 메모리(바이트). 모르면 16 GB 로 봄."""
    import os
    import sys
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                            ("avail", ctypes.c_ulonglong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                            ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ave", ctypes.c_ulonglong)]
            m = MS(); m.len = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return int(m.total)
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except Exception:  # noqa: BLE001
        return 16 << 30


BYTES_PER_CELL = 220          # TSDF 칸 하나가 합치기·면 만들기 중 가장 많이 쓰는 메모리(열쇠·누적값·정렬 사본 포함, 어림)
MAX_FUSE_CAMS = 600           # 깊이를 합칠 사진 수 상한 — 360 펼친 사진(원본 1장 → 7장)은 서로 많이 겹쳐 다 쓸 필요 없음


def plan_mesh(pos, cams, camh: float, crop, voxel: float, ram: int | None = None, max_cams: int = MAX_FUSE_CAMS):
    """미리 크기 추정 → (칸 크기, 쓸 사진, 추정 칸 수, 메모리 예산). 칸 수 ≈ 표면 넓이 / 칸² × 띠 두께(7칸).
    표면 넓이는 가우시안이 있는 1 m 칸 수로 어림(카메라에서 4 × 촬영 높이 안, 정리 범위 안)."""
    ram = ram or total_ram()
    budget = 0.4 * ram
    C = np.array([c["C"] for c in cams])
    P = pos
    if crop:
        cx, cz = crop["centerXZ"]
        P = P[np.hypot(P[:, 0] - cx, P[:, 2] - cz) <= crop["radius"]]
    from scipy.spatial import cKDTree
    near, _ = cKDTree(C).query(P, k=1, distance_upper_bound=4 * camh)
    P = P[np.isfinite(near)]
    area = len(np.unique(np.floor(P).astype(np.int64), axis=0)) if len(P) else 1
    est = lambda v: 7 * area / v ** 2
    v = voxel
    if est(v) * BYTES_PER_CELL > budget:
        v = float(np.ceil(np.sqrt(7 * area * BYTES_PER_CELL / budget) * 100) / 100)
    use = cams if len(cams) <= max_cams else [cams[i] for i in np.linspace(0, len(cams) - 1, max_cams).round().astype(int)]
    return v, use, int(est(v)), budget


def make_mesh(ply: Path, align_json: Path, sparse: Path, images: Path, out: Path, name: str = "3DGS", voxel: float | None = None,
              width: int = 640, target_faces: int = 1_000_000, keep_cache: bool = False, min_views: float = 1.0,
              fill_holes: float = 30.0, log=print):
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    align = json.loads(align_json.read_text(encoding="utf-8"))
    cams = load_cameras(sparse, align)
    crop = align.get("crop")
    pos, cov, opa = load_gaussians(ply)
    log(f"   cameras {len(cams)}, Gaussians {len(pos):,}")
    camh = align.get("camHeightAboveGround") or 100.0
    if not voxel:                                             # 촬영 높이에 맞춘 칸 크기(낮게 찍으면 더 촘촘히)
        voxel = float(np.clip(round(camh * 0.005, 2), 0.05, 0.5))
    # 미리 크기 추정 — 낮게 넓은 곳을 찍으면(360 FPV 10 m, 반경 270 m) 칸이 수억 개로 메모리가 모자라 몇 시간 뒤 실패함
    v0, n_all = voxel, len(cams)
    voxel, cams, n_est, budget = plan_mesh(pos, cams, camh, crop, voxel)
    if voxel > v0:
        log(f"   voxel {v0} m → {voxel} m to fit memory (about {n_est / 1e6:.0f} M cells, budget {budget / 2 ** 30:.1f} GB)")
    if len(cams) < n_all:
        log(f"   using {len(cams)} of {n_all} cameras for depth fusion")
    zmin, zmax = 0.05 * camh, 4 * camh
    origin = pos.min(0) - 10 * voxel
    tsdf = SparseTSDF(voxel, 3 * voxel, origin)              # 폭을 넓히면 구멍은 줄지만 전선·난간 같은 디테일이 뭉개짐
    log(f"   camera height {camh:.1f} m, voxel {voxel} m, band ±{tsdf.trunc:.2f} m")
    if crop:
        cx_, cz_ = crop["centerXZ"]
        rad = crop["radius"]                                  # 3DGS 를 자른 범위와 같게
    cache = out / "_tsdf.npz"
    z_ = np.load(cache) if cache.exists() else None
    if z_ is not None and "trunc" in z_ and np.isclose(float(z_["trunc"]), tsdf.trunc) and np.isclose(float(z_["voxel"]), voxel):
        tsdf.keys, tsdf.acc, tsdf.o = z_["keys"], z_["acc"], z_["origin"]
        depths = list(z_["depths"].astype(np.float32)); intrs = [tuple(r) for r in z_["intrs"]]
        cams_todo = []
    else:
        cams_todo = cams
        depths, intrs = [], []                                # 구멍 메움 검사용(사진마다 3DGS 깊이)
    for i, cam in enumerate(cams_todo):
        depth, intr = render_depth(cam, pos, cov, opa, width, zmin, zmax)
        depths.append(depth); intrs.append(intr)
        col = load_photo(images / cam["name"], depth.shape[1], depth.shape[0])
        integrate(tsdf, depth, col, intr, cam, near=1.5 * camh)
        if (i + 1) % 10 == 0:
            log(f"   fused {i + 1}/{len(cams)} ({time.time() - t0:.0f} s)")
    if cams_todo and keep_cache:
        tsdf.flush(); np.savez(cache, keys=tsdf.keys, acc=tsdf.acc, origin=tsdf.o, voxel=voxel, trunc=tsdf.trunc,
                                 depths=np.stack(depths).astype(np.float16), intrs=np.array(intrs))
    t1 = time.time()
    V, F, C = extract_mesh(tsdf, min_weight=min_views)                       # 사진 약 min_views 장 이상에서 본 칸만
    if crop:                                                  # 카메라가 다닌 범위 밖(먼 배경) 면 제거
        inside = np.hypot(V[:, 0] - cx_, V[:, 2] - cz_) <= rad
        F = F[inside[F].all(1)]
    log(f"   marching cubes: {len(V):,} vertices, {len(F):,} faces ({time.time() - t1:.0f} s)")
    V, F, C = keep_large(V, F, C, min_faces=200)
    V, F, C = simplify(V, F, C, target_faces)
    if fill_holes:                                            # 막힌 고리 모양 구멍만(바깥 테두리 제외)
        V, F, C, _ = fill_mesh_holes(V, F, C, edge=3 * voxel, max_extent=fill_holes, log=log,
                                     seen_through=lambda P: seen_through(P, cams, depths, intrs, voxel))
    V = smooth(V, F)
    log(f"   cleaned + simplified: {len(V):,} vertices, {len(F):,} faces")
    geo = align.get("georef")
    extras = dict(hdGeoref=dict(mode=align["mode"], name=name, kind="mesh", lat=geo["lat"] if geo else None,
                                lon=geo["lon"] if geo else None, groundUp=-align["groundY"], **captured_of(align),
                                frame="gltf y-up: x=east, y=up, z=south (metres, origin at lat/lon, height 0)"))
    P = write_glb(out / "model.glb", V, F, C, extras)
    write_obj(out / "model.obj", P, F, C)
    (out / "model.json").write_text(json.dumps(extras["hdGeoref"], ensure_ascii=False, indent=1), encoding="utf-8")
    write_tileset(out, P, align, name)
    info = dict(vertices=len(V), faces=len(F), seconds=round(time.time() - t0, 1),
                glbBytes=(out / "model.glb").stat().st_size, objBytes=(out / "model.obj").stat().st_size)
    log(f"   done {info}")
    return info


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="정렬된 3DGS PLY → 좌표가 있는 메시(GLB · OBJ · 3D Tiles)")
    ap.add_argument("ply", type=Path)
    ap.add_argument("align", type=Path)
    ap.add_argument("sparse", type=Path, help="학습에 쓴 COLMAP sparse/0 (cameras.bin · images.bin)")
    ap.add_argument("images", type=Path, help="학습에 쓴(왜곡 편) 사진 폴더 — 색을 여기서 가져옴")
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", default="3DGS")
    ap.add_argument("--voxel", type=float, default=None, help="칸 크기 m (기본: 촬영 높이 × 0.005)")
    ap.add_argument("--width", type=int, default=640, help="깊이 지도 가로 화소")
    ap.add_argument("--faces", type=int, default=1_000_000, help="최대 면 수")
    ap.add_argument("--keep-cache", action="store_true", help="합친 TSDF 를 out/_tsdf.npz 로 남김(다시 돌릴 때 재사용)")
    ap.add_argument("--min-views", type=float, default=1.0, help="이 장수(약) 이상의 사진에서 본 칸만 표면으로")
    ap.add_argument("--fill-holes", type=float, default=30.0, help="이 크기(m) 이하의 닫힌 구멍을 막음, 0 = 안 막음")
    a = ap.parse_args()
    make_mesh(a.ply, a.align, a.sparse, a.images, a.out, a.name, a.voxel, a.width, target_faces=a.faces, keep_cache=a.keep_cache,
              min_views=a.min_views, fill_holes=a.fill_holes)
