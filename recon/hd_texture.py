"""메시에 사진 텍스처 입히기 — 면마다 가장 잘 보이는 사진을 골라 그 사진 조각을 텍스처로.

  1) 면마다 사진 후보 점수 = 정면도(cos) × 해상도(초점거리/거리)² × 화면 가장자리 감점,
     가려짐은 3DGS 깊이 지도(메시 만들 때 만든 _tsdf.npz)로 확인
  2) 이웃 면과 같은 사진을 쓰도록 몇 번 다듬음(이음매·조각 수 줄이기)
  3) 같은 사진을 쓰는 이어진 면 = 조각. 조각의 UV = 그 사진에서의 화소 위치(줄임 비율만 곱함)
     → UV 펼치기 계산 없이 사진의 직사각형 영역을 잘라 텍스처 장(4096²)에 차곡차곡 붙임.
     같은 사진의 겹치는 영역은 한 번만 붙임
  4) 사진마다 밝기·색 차이는 메시 꼭짓점 색(여러 사진 평균)에 맞춰 보정
  5) model.glb(JPEG 내장, KHR_materials_unlit) · model.obj + .mtl + jpg · tileset.json · model.json

어느 사진에도 안 보이는 면(구멍 메움 등)은 꼭짓점 색 그대로 둠.
외부 의존: numpy, scipy, pillow.
"""
from __future__ import annotations

import io
import json
import struct
import time
from pathlib import Path

import numpy as np

from hd_mesh import captured_of, load_cameras, write_tileset
from hd_tiles import FLIP_X

PAGE = 4096


def read_glb(path: Path):
    """hd_mesh 가 쓴 GLB → 정렬 좌표 V(x=동, y=아래, z=북), F, sRGB 색 C(0..1)."""
    b = Path(path).read_bytes()
    jl = struct.unpack("<I", b[12:16])[0]
    js = json.loads(b[20:20 + jl])
    bin_ = b[20 + jl + 8:]

    def acc(i):
        a = js["accessors"][i]; v = js["bufferViews"][a["bufferView"]]
        dt = {5126: np.float32, 5125: np.uint32, 5121: np.uint8}[a["componentType"]]
        n = {"VEC3": 3, "VEC4": 4, "SCALAR": 1, "VEC2": 2}[a["type"]]
        return np.frombuffer(bin_, dt, a["count"] * n, v["byteOffset"] + a.get("byteOffset", 0)).reshape(a["count"], n)
    pr = js["meshes"][0]["primitives"][0]
    P = acc(pr["attributes"]["POSITION"]).astype(np.float64)
    F = acc(pr["indices"]).reshape(-1, 3).astype(np.int64)
    lin = acc(pr["attributes"]["COLOR_0"])[:, :3].astype(np.float64) / 255
    C = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return (FLIP_X @ P.T).T, F, C, js["asset"].get("extras", {})


def face_adjacency(F):
    """모서리를 같이 쓰는 면 쌍 (a, b)."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fid = np.tile(np.arange(len(F)), 3)
    key = np.sort(e, 1)
    k = key[:, 0] * (int(key.max()) + 1) + key[:, 1]
    o = np.argsort(k, kind="stable")
    k, fid = k[o], fid[o]
    same = np.flatnonzero(k[1:] == k[:-1])
    return np.stack([fid[same], fid[same + 1]], 1)


def srgb_to_lin(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


def small_photo(path: Path, cam, f: int = 8):
    """사진을 1/f 크기로(색 비교·밝기 보정용 — 흐린 사진)."""
    from PIL import Image
    with Image.open(path) as im:
        im.draft("RGB", (cam["w"] // f, cam["h"] // f))
        return np.asarray(im.convert("RGB").resize((cam["w"] // f, cam["h"] // f), Image.BOX), np.float64) / 255


def sample(img, u, v, f: int = 8):
    """1/f 사진에서 원래 화소 좌표 (u, v) 의 색(겹선형)."""
    h, w = img.shape[:2]
    x = np.clip(u / f - 0.5, 0, w - 1.001); y = np.clip(v / f - 0.5, 0, h - 1.001)
    x0 = x.astype(np.int64); y0 = y.astype(np.int64); ax = (x - x0)[:, None]; ay = (y - y0)[:, None]
    return (img[y0, x0] * (1 - ax) * (1 - ay) + img[y0, x0 + 1] * ax * (1 - ay)
            + img[y0 + 1, x0] * (1 - ax) * ay + img[y0 + 1, x0 + 1] * ax * ay)


def face_normals(V, F, adj, iters: int = 3):
    """면 법선을 이웃과 몇 번 평균(울퉁불퉁한 메시에서 사진 선택이 면마다 튀지 않게)."""
    T = V[F]
    nrm = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    for _ in range(iters):
        acc = nrm.copy()
        np.add.at(acc, adj[:, 0], nrm[adj[:, 1]]); np.add.at(acc, adj[:, 1], nrm[adj[:, 0]])
        nrm = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    return nrm


def patches_of(V, F, nrm, size: float):
    """면을 '약 size m 칸 × 향한 방향(6방향)' 구역으로 묶음 — 구역마다 사진 한 장을 고르려고."""
    cen = V[F].mean(1)
    cell = np.floor((cen - cen.min(0)) / size).astype(np.int64)
    ax = np.argmax(np.abs(nrm), 1)
    d = ax * 2 + (nrm[np.arange(len(nrm)), ax] > 0)
    key = np.concatenate([cell, d[:, None]], 1)
    _, pid = np.unique(key, axis=0, return_inverse=True)
    return pid.ravel()


def choose_views(V, F, nrm, Cf, cams, depths, intrs, voxel, images: Path, patch, K: int = 6, log=print):
    """면마다 사진 후보(번호, 점수) K+1 개 — 0번은 '구역 사진'(구역 넓이 합 점수가 가장 큰 사진), 나머지는 면 점수 상위.
    점수 0 = 안 보임. Cf = 면의 메시 색(여러 사진 평균): 그와 많이 다른 사진(유리 반사·지나가는 차 등)은 점수를 깎음."""
    T = V[F]
    cen = T.mean(1)
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    ref = srgb_to_lin(Cf)
    n = len(F)
    npch = int(patch.max()) + 1
    pscore = np.zeros((len(cams), npch), np.float32)
    seen = []
    best_s = np.zeros((n, K)); best_c = np.full((n, K), -1, np.int64)
    for ci, (cam, d, (dfx, dfy, dcx, dcy)) in enumerate(zip(cams, depths, intrs)):
        W, H, fx, fy, cx, cy = cam["w"], cam["h"], cam["fx"], cam["fy"], cam["cx"], cam["cy"]
        Xv = (V - cam["C"]) @ cam["Rc"].T
        zv = Xv[:, 2]
        okv = zv > 0.3
        u = fx * Xv[:, 0] / np.where(okv, zv, 1) + cx
        v = fy * Xv[:, 1] / np.where(okv, zv, 1) + cy
        okv &= (u >= 1) & (u <= W - 2) & (v >= 1) & (v <= H - 2)
        ok = okv[F].all(1)
        i = np.flatnonzero(ok)
        Xc = (cen[i] - cam["C"]) @ cam["Rc"].T
        z = Xc[:, 2]
        # 가려짐: 3DGS 깊이(작은 해상도)와 비교
        du = np.clip(np.round(dfx * Xc[:, 0] / z + dcx).astype(np.int64), 0, d.shape[1] - 1)
        dv = np.clip(np.round(dfy * Xc[:, 1] / z + dcy).astype(np.int64), 0, d.shape[0] - 1)
        dd = d[dv, du]
        vis = np.isfinite(dd) & (z <= dd + np.maximum(3 * voxel, 0.015 * z))
        i, z, Xc = i[vis], z[vis], Xc[vis]
        view = cam["C"] - cen[i]
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        cos = np.abs((nrm[i] * view).sum(1))
        uu = (fx * Xc[:, 0] / z + cx) / W * 2 - 1
        vv = (fy * Xc[:, 1] / z + cy) / H * 2 - 1
        edge = 1 - 0.35 * np.clip(uu * uu + vv * vv, 0, 2) / 2          # 가장자리(왜곡·주변 감광) 조금 감점
        s = np.where(cos > 0.15, cos * (fx / z) ** 2 * edge, 0)
        # 색 일치: 사진 전체 밝기 차이는 빼고 비교
        sm = small_photo(images / cam["name"], cam)
        ph = srgb_to_lin(sample(sm, fx * Xc[:, 0] / z + cx, fy * Xc[:, 1] / z + cy))
        gain = np.median(ref[i], 0) / np.maximum(np.median(ph, 0), 1e-3)
        dif = np.linalg.norm(lin_to_srgb(ph * gain) - Cf[i], axis=1)
        s *= np.maximum(0.03, np.exp(-(dif / 0.12) ** 2))
        pscore[ci] = np.bincount(patch[i], s * area[i], npch)
        seen.append((i.astype(np.int32), s.astype(np.float32)))
        # 상위 K 갱신
        cs = np.concatenate([best_s[i], s[:, None]], 1)
        cc = np.concatenate([best_c[i], np.full((len(i), 1), ci)], 1)
        o = np.argsort(-cs, 1)[:, :K]
        best_s[i] = np.take_along_axis(cs, o, 1); best_c[i] = np.take_along_axis(cc, o, 1)
    best_c[best_s <= 0] = -1
    # 구역 사진: 구역 안 면 점수 × 넓이 합이 가장 큰 사진(가려져 못 보는 면은 0 이라 전체가 잘 보이는 사진이 뽑힘)
    pc = np.argmax(pscore, 0)
    fc = pc[patch]
    fs = np.zeros(n)
    for ci, (i, s_) in enumerate(seen):
        m = fc[i] == ci
        fs[i[m]] = s_[m]
    best_s = np.concatenate([fs[:, None], best_s], 1)
    best_c = np.concatenate([np.where(fs > 0, fc, -1)[:, None], best_c], 1)
    log(f"   views: {np.mean(best_c[:, 1] >= 0) * 100:.1f}% of faces seen in a photo, {npch:,} patches")
    return best_s, best_c


def smooth_labels(best_s, best_c, adj, iters: int = 12, lam: float = 1.5):
    """후보 중에서 '점수(최고 대비) + lam × 같은 사진을 고른 이웃 비율'이 가장 큰 사진으로 — 조각을 크게.
    시작은 0번 후보(구역 사진), 없으면 면 최고 점수 사진."""
    n, K = best_s.shape
    rel = best_s / np.maximum(best_s.max(1, keepdims=True), 1e-12)
    lab = np.where(best_c[:, 0] >= 0, best_c[:, 0], best_c[:, 1])
    deg = np.bincount(adj.ravel(), minlength=n).astype(np.float64)
    for _ in range(iters):
        sc = rel.copy()
        for k in range(K):
            c = best_c[:, k]
            agree = np.zeros(n)
            m = lab[adj[:, 1]] == c[adj[:, 0]]
            np.add.at(agree, adj[m, 0], 1)
            m = lab[adj[:, 0]] == c[adj[:, 1]]
            np.add.at(agree, adj[m, 1], 1)
            sc[:, k] += lam * agree / np.maximum(deg, 1)
        sc[best_c < 0] = -1
        lab = np.take_along_axis(best_c, np.argmax(sc, 1)[:, None], 1)[:, 0]
    return lab


def charts_of(lab, adj, n):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    m = (lab[adj[:, 0]] == lab[adj[:, 1]]) & (lab[adj[:, 0]] >= 0)
    a = adj[m]
    _, comp = connected_components(coo_matrix((np.ones(len(a)), (a[:, 0], a[:, 1])), shape=(n, n)), directed=False)
    return comp


def merge_rects(rects, cell: float = 4.0):
    """겹치는 직사각형(같은 사진)을 합친 사각형으로 — 거친 칸 지도에 칠해 이어진 영역끼리 묶고, 묶음 사각형이 또 겹치면 반복.
    rects: (m,4) x0 y0 x1 y1 → (합친 사각형, 원래 → 합친 번호)."""
    from scipy import ndimage
    R = np.asarray(rects, np.float64)
    owner = np.arange(len(R))
    cur = R.copy()
    while True:
        g0 = np.floor(cur[:, :2].min(0) / cell).astype(int) - 1
        gi = np.floor(cur / cell).astype(int) - np.concatenate([g0, g0])
        shape = gi[:, 2:].max(0) + 2
        mask = np.zeros((shape[1], shape[0]), bool)
        for x0, y0, x1, y1 in gi:
            mask[y0:y1 + 1, x0:x1 + 1] = True
        lab, n = ndimage.label(mask)
        grp = lab[gi[:, 1], gi[:, 0]] - 1
        if n == len(cur):
            break
        nxt = np.empty((n, 4))
        for k in range(4):
            fn = np.minimum if k < 2 else np.maximum
            v = np.full(n, np.inf if k < 2 else -np.inf)
            fn.at(v, grp, cur[:, k]); nxt[:, k] = v
        owner = grp[owner]
        cur = nxt
    return cur, owner


def pack(sizes, page: int = PAGE):
    """선반 쌓기: sizes(m,2) w h → (page, x, y). 높이 큰 순으로 왼쪽→오른쪽, 줄이 차면 아래 줄, 장이 차면 새 장."""
    order = np.argsort(-sizes[:, 1], kind="stable")
    pos = np.zeros((len(sizes), 3), np.int64)
    pg, x, y, rowh = 0, 0, 0, 0
    for j in order:
        w, h = sizes[j]
        if x + w > page:
            x, y, rowh = 0, y + rowh, 0
        if y + h > page:
            pg, x, y, rowh = pg + 1, 0, 0, 0
        pos[j] = (pg, x, y)
        x += w; rowh = max(rowh, h)
    return pos, pg + 1


def texture_mesh(glb: Path, align_json: Path, sparse: Path, images: Path, cache: Path, out: Path, name: str = "3DGS",
                 gsd: float | None = None, max_pages: int = 6, quality: int = 88, patch_size: float = 1.5, log=print):
    from PIL import Image
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    align = json.loads(Path(align_json).read_text(encoding="utf-8"))
    cams = load_cameras(sparse, align)
    V, F, C, extras = read_glb(glb)
    z_ = np.load(cache)
    voxel = float(z_["voxel"])
    depths = z_["depths"].astype(np.float32); intrs = [tuple(r) for r in z_["intrs"]]
    log(f"   mesh {len(V):,} vertices, {len(F):,} faces, cameras {len(cams)}")
    adj = face_adjacency(F)
    Cf = C[F].mean(1)
    nrm = face_normals(V, F, adj)
    best_s, best_c = choose_views(V, F, nrm, Cf, cams, depths, intrs, voxel, images, patches_of(V, F, nrm, patch_size), log=log)
    lab = smooth_labels(best_s, best_c, adj)
    comp = charts_of(lab, adj, len(F))
    tex = np.flatnonzero(lab >= 0)
    log(f"   charts: {len(np.unique(comp[tex])):,} ({time.time() - t0:.0f} s)")

    # 조각마다 사진 화소 좌표
    fx_all = np.array([c["fx"] for c in cams])
    uv_pix = np.zeros((len(F), 3, 2))
    zf = np.zeros(len(F))
    for ci in np.unique(lab[tex]):
        cam = cams[ci]
        f = np.flatnonzero(lab == ci)
        X = (V[F[f]] - cam["C"]) @ cam["Rc"].T                         # (m,3,3)
        uv_pix[f, :, 0] = cam["fx"] * X[..., 0] / X[..., 2] + cam["cx"]
        uv_pix[f, :, 1] = cam["fy"] * X[..., 1] / X[..., 2] + cam["cy"]
        zf[f] = X[..., 2].mean(1)
    # 텍스처 해상도(m/텍셀): 정하지 않으면 장 수 안에 들어가게
    pad = 3
    cu, cinv = np.unique(comp[tex], return_inverse=True)
    ch_cam = np.zeros(len(cu), np.int64); ch_cam[cinv] = lab[tex]
    lo = np.full((len(cu), 2), np.inf); hi = np.full((len(cu), 2), -np.inf)
    np.minimum.at(lo, cinv, uv_pix[tex].min(1)); np.maximum.at(hi, cinv, uv_pix[tex].max(1))
    zc = np.zeros(len(cu)); np.maximum.at(zc, cinv, 0); zc = np.bincount(cinv, zf[tex], len(cu)) / np.bincount(cinv, minlength=len(cu))
    gsd_ch = zc / fx_all[ch_cam]                                         # 조각의 사진 해상도(m/화소)

    def layout(g):
        s = np.minimum(1.0, gsd_ch / g)                                  # 사진보다 촘촘하게는 안 함
        # 사진마다 한 비율(중앙값) — 같은 사진의 겹치는 조각을 합치려고
        s_cam = np.zeros(len(cams))
        for ci in np.unique(ch_cam):
            s_cam[ci] = np.median(s[ch_cam == ci])
        rects, owners, rcam = [], np.zeros(len(cu), np.int64), []
        for ci in np.unique(ch_cam):
            j = np.flatnonzero(ch_cam == ci)
            r = np.concatenate([np.floor(lo[j]) - 1, np.ceil(hi[j]) + 1], 1)
            # 텍셀로 줄였을 때 1~2 텍셀 차이는 붙여 합침
            m = pad / s_cam[ci]
            r[:, :2] -= m; r[:, 2:] += m
            R, own = merge_rects(r)
            R[:, :2] += m; R[:, 2:] -= m
            # 작은 사각형들의 넓이(여백 포함) 합이 전체를 덮는 사각형 하나보다 크면 하나로(조각난 메시에서 해상도가 크게 떨어지던 문제)
            sep = np.prod(np.ceil((R[:, 2:] - R[:, :2]) * s_cam[ci]) + 2 * pad + 2, 1).sum()
            U = np.concatenate([R[:, :2].min(0), R[:, 2:].max(0)])
            if len(R) > 1 and sep >= np.prod(np.ceil((U[2:] - U[:2]) * s_cam[ci]) + 2 * pad):
                R, own = U[None], np.zeros(len(j), np.int64)
            owners[j] = len(rects) + own
            rects.extend(R); rcam.extend([ci] * len(R))
        rects = np.array(rects); rcam = np.array(rcam)
        sr = s_cam[rcam]
        size = np.ceil((rects[:, 2:] - rects[:, :2]) * sr[:, None]).astype(np.int64) + 2 * pad
        size = np.minimum(size, PAGE)
        return rects, rcam, sr, size, owners

    if gsd is None:
        g = float(np.median(gsd_ch))
        while True:
            rects, rcam, sr, size, owners = layout(g)
            pos, npg = pack(size)
            if npg <= max_pages:
                break
            g *= 1.15
    else:
        g = gsd
        rects, rcam, sr, size, owners = layout(g)
        pos, npg = pack(size)
    log(f"   atlas: {len(rects):,} photo patches, {npg} page(s) of {PAGE}², {g * 100:.1f} cm/texel ({time.time() - t0:.0f} s)")

    # 밝기·색 맞춤: 조각 꼭짓점마다 '메시 색(여러 사진 평균) ÷ 이 사진의 흐린 색' 을 구해
    # 사각형 안에 부드러운 보정장(약 25 cm 폭)으로 펼쳐 곱함 → 사진 사이 이음매가 메시 색 기준으로 맞춰지고 세부는 사진 그대로
    from scipy.ndimage import gaussian_filter
    rf = owners[cinv]                                                    # 텍스처 면 → 사각형
    tex_cam = lab[tex]
    to_lin = srgb_to_lin(np.arange(256) / 255.0).astype(np.float32)
    pages = [np.zeros((PAGE, PAGE, 3), np.uint8) for _ in range(npg)]
    cell = 4
    for ci in np.unique(rcam):
        with Image.open(images / cams[ci]["name"]) as im:
            arr = np.asarray(im.convert("RGB"))
        EP = 64                                                          # 사진 밖으로 조금 나가는 여백은 가장자리 색으로
        photo = Image.fromarray(np.pad(arr, ((EP, EP), (EP, EP), (0, 0)), mode="edge"))
        sm = np.asarray(Image.fromarray(arr).reduce(8), np.float64) / 255
        sel = np.flatnonzero(tex_cam == ci)
        uvc = uv_pix[tex[sel]].reshape(-1, 2)
        tgt = srgb_to_lin(C[F[tex[sel]]].reshape(-1, 3))
        ph = srgb_to_lin(sample(sm, uvc[:, 0], uvc[:, 1]))
        lg = np.log(np.clip((tgt + 0.01) / (ph + 0.01), 0.4, 2.5))
        lmed = np.median(lg, 0)
        rr = np.repeat(rf[sel], 3)
        o = np.argsort(rr, kind="stable"); rs = rr[o]
        for r in np.flatnonzero(rcam == ci):
            x0, y0, x1, y1 = rects[r]
            w, h = int(size[r][0]), int(size[r][1])
            m = pad / sr[r]
            box = (x0 - m + EP, y0 - m + EP, x0 - m + EP + w / sr[r], y0 - m + EP + h / sr[r])
            box = (max(box[0], 0), max(box[1], 0), min(box[2], photo.width), min(box[3], photo.height))
            crop = to_lin[np.asarray(photo.resize((w, h), Image.BILINEAR, box=box))]
            k = o[np.searchsorted(rs, r):np.searchsorted(rs, r, "right")]
            gh, gw = h // cell + 2, w // cell + 2
            num = np.zeros((gh, gw, 3)); den = np.zeros((gh, gw))
            if len(k):
                q = (uvc[k] - rects[r, :2] + m) * sr[r] / cell
                ix = np.clip(q[:, 0].astype(np.int64), 0, gw - 1); iy = np.clip(q[:, 1].astype(np.int64), 0, gh - 1)
                np.add.at(num, (iy, ix), lg[k]); np.add.at(den, (iy, ix), 1)
                num = gaussian_filter(num, (2, 2, 0)); den = gaussian_filter(den, 2)
            field = (num + 0.02 * lmed) / (den[..., None] + 0.02)
            up = np.stack([np.asarray(Image.fromarray(field[..., c].astype(np.float32), "F").resize((gw * cell, gh * cell), Image.BILINEAR))[:h, :w]
                           for c in range(3)], -1)
            crop = lin_to_srgb(crop * np.exp(up))
            pg, x, y = pos[r]
            pages[pg][y:y + h, x:x + w] = np.round(crop * 255).astype(np.uint8)
    log(f"   painted ({time.time() - t0:.0f} s)")

    # UV: 조각의 사진 화소 → 텍스처 장 좌표. 꼭짓점은 조각마다 따로(이음매)
    r0 = rects[rf, :2]; srf = sr[rf]
    pf = pos[rf]
    m = pad / srf
    uvt = ((uv_pix[tex] - r0[:, None, :] + m[:, None, None]) * srf[:, None, None] + pf[:, None, 1:] ) / PAGE
    key = np.stack([F[tex].ravel(), np.repeat(rf, 3)], 1)
    uk, kinv = np.unique(key, axis=0, return_inverse=True)
    kinv = kinv.ravel()
    Vt = V[uk[:, 0]]
    UV = np.zeros((len(uk), 2)); UV[kinv] = uvt.reshape(-1, 2)
    Ft = kinv.reshape(-1, 3)
    page_of_face = pf[:, 0]
    page_of_vert = np.zeros(len(uk), np.int64); page_of_vert[kinv] = np.repeat(page_of_face, 3)
    # 사진 없는 면: 꼭짓점 색
    un = np.flatnonzero(lab < 0)
    uv_used = np.unique(F[un])
    remap = np.full(len(V), -1); remap[uv_used] = np.arange(len(uv_used))
    Vu, Cu, Fu = V[uv_used], C[uv_used], remap[F[un]]
    log(f"   untextured faces (vertex colour): {len(un):,}")

    jpgs = []
    for k, pgimg in enumerate(pages):
        b = io.BytesIO()
        Image.fromarray(pgimg).save(b, "JPEG", quality=quality, optimize=True)
        jpgs.append(b.getvalue())
        (out / f"texture_{k}.jpg").write_bytes(jpgs[-1])
    prims = []
    for k in range(npg):
        fk = Ft[page_of_face == k]
        vk = np.unique(fk)
        rm = np.full(len(Vt), -1); rm[vk] = np.arange(len(vk))
        prims.append(dict(V=Vt[vk], UV=UV[vk], F=rm[fk], tex=k))
    if len(un):
        prims.append(dict(V=Vu, C=Cu, F=Fu, tex=None))
    if isinstance(extras.get("hdGeoref"), dict):            # 촬영 시각은 align.json 기준으로
        extras["hdGeoref"].update(captured_of(align))
    write_textured_glb(out / "model.glb", prims, jpgs, extras)
    write_textured_obj(out, prims, npg)
    P_all = (FLIP_X @ V.T).T
    write_tileset(out, P_all, align, name)
    geo = align.get("georef")
    (out / "model.json").write_text(json.dumps(dict(mode=align["mode"], name=name, kind="mesh",
        lat=geo["lat"] if geo else None, lon=geo["lon"] if geo else None, groundUp=-align["groundY"],
        textured=True, pages=npg, cmPerTexel=round(g * 100, 2), **captured_of(align),
        frame="gltf y-up: x=east, y=up, z=south (metres, origin at lat/lon, height 0)"), ensure_ascii=False, indent=1), encoding="utf-8")
    info = dict(faces=len(F), textured=int(len(tex)), pages=npg, cmPerTexel=round(g * 100, 2), seconds=round(time.time() - t0, 1),
                glbBytes=(out / "model.glb").stat().st_size)
    log(f"   done {info}")
    return info


def write_textured_glb(path: Path, prims, jpgs, extras: dict):
    """정렬 좌표 → glTF(y-up). 텍스처 장마다 재질 하나(KHR_materials_unlit), 사진 없는 면은 꼭짓점 색 재질."""
    blobs, views, accs, meshes_p, mats = [], [], [], [], []
    off = 0

    def add(b, target=None):
        nonlocal off
        v = dict(buffer=0, byteOffset=off, byteLength=len(b))
        if target:
            v["target"] = target
        views.append(v); blobs.append(b); off += len(b) + (-len(b) % 4)
        return len(views) - 1

    for k, jp in enumerate(jpgs):
        add(jp)
    images = [dict(bufferView=k, mimeType="image/jpeg") for k in range(len(jpgs))]
    textures = [dict(sampler=0, source=k) for k in range(len(jpgs))]
    for k in range(len(jpgs)):
        mats.append(dict(pbrMetallicRoughness=dict(baseColorTexture=dict(index=k), metallicFactor=0, roughnessFactor=1),
                         doubleSided=True, extensions=dict(KHR_materials_unlit={})))
    vc_mat = None
    for p in prims:
        P = (FLIP_X @ p["V"].T).T.astype(np.float32)
        a = {}
        accs.append(dict(bufferView=add(P.tobytes(), 34962), componentType=5126, count=len(P), type="VEC3",
                         min=P.min(0).tolist(), max=P.max(0).tolist()))
        a["POSITION"] = len(accs) - 1
        if p["tex"] is not None:
            accs.append(dict(bufferView=add(p["UV"].astype(np.float32).tobytes(), 34962), componentType=5126, count=len(P), type="VEC2"))
            a["TEXCOORD_0"] = len(accs) - 1
            mat = p["tex"]
        else:
            lin = np.where(p["C"] <= 0.04045, p["C"] / 12.92, ((p["C"] + 0.055) / 1.055) ** 2.4)
            col = np.concatenate([np.clip(np.round(lin * 255), 0, 255).astype(np.uint8), np.full((len(P), 1), 255, np.uint8)], 1)
            accs.append(dict(bufferView=add(col.tobytes(), 34962), componentType=5121, normalized=True, count=len(P), type="VEC4"))
            a["COLOR_0"] = len(accs) - 1
            if vc_mat is None:
                mats.append(dict(pbrMetallicRoughness=dict(baseColorFactor=[1, 1, 1, 1], metallicFactor=0, roughnessFactor=1),
                                 doubleSided=True, extensions=dict(KHR_materials_unlit={})))
                vc_mat = len(mats) - 1
            mat = vc_mat
        idx = p["F"].astype(np.uint32)
        accs.append(dict(bufferView=add(idx.tobytes(), 34963), componentType=5125, count=idx.size, type="SCALAR"))
        meshes_p.append(dict(attributes=a, indices=len(accs) - 1, material=mat, mode=4))
    gltf = dict(asset=dict(version="2.0", generator="H-Spatial hd-recon", extras=extras),
                extensionsUsed=["KHR_materials_unlit"], scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
                materials=mats, meshes=[dict(primitives=meshes_p)], images=images, textures=textures,
                samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)],
                buffers=[dict(byteLength=off)], bufferViews=views, accessors=accs)
    js = json.dumps(gltf, separators=(",", ":"), ensure_ascii=False).encode()
    js += b" " * (-len(js) % 4)
    with open(path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + off))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", off, 0x004E4942))
        for b in blobs:
            f.write(b); f.write(b"\0" * (-len(b) % 4))


def write_textured_obj(out: Path, prims, npg: int):
    """glTF 와 같은 좌표(y-up). 재질 texture_k(jpg), 사진 없는 면은 'v x y z r g b' 꼭짓점 색."""
    with open(out / "model.mtl", "w", encoding="utf-8") as m:
        for k in range(npg):
            m.write(f"newmtl texture_{k}\nKa 1 1 1\nKd 1 1 1\nillum 0\nmap_Kd texture_{k}.jpg\n\n")
        m.write("newmtl vertex_colour\nKa 1 1 1\nKd 1 1 1\nillum 0\n")
    with open(out / "model.obj", "w", encoding="utf-8") as f:
        f.write("# H-Spatial hd-recon textured mesh — y-up (x=east, y=up, z=south), metres; georef in model.json\nmtllib model.mtl\n")
        nv = nt = 0
        for p in prims:
            P = (FLIP_X @ p["V"].T).T
            if p["tex"] is not None:
                np.savetxt(f, P, fmt="v %.4f %.4f %.4f")
                np.savetxt(f, np.stack([p["UV"][:, 0], 1 - p["UV"][:, 1]], 1), fmt="vt %.6f %.6f")
                f.write(f"usemtl texture_{p['tex']}\n")
                I = p["F"] + 1
                np.savetxt(f, np.concatenate([I[:, :1] + nv, I[:, :1] + nt, I[:, 1:2] + nv, I[:, 1:2] + nt, I[:, 2:] + nv, I[:, 2:] + nt], 1),
                           fmt="f %d/%d %d/%d %d/%d")
                nt += len(P)
            else:
                np.savetxt(f, np.concatenate([P, p["C"]], 1), fmt="v %.4f %.4f %.4f %.3f %.3f %.3f")
                f.write("usemtl vertex_colour\n")
                np.savetxt(f, p["F"] + 1 + nv, fmt="f %d %d %d")
            nv += len(P)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="hd_mesh 결과 메시에 사진 텍스처 입히기")
    ap.add_argument("glb", type=Path, help="hd_mesh 가 만든 model.glb")
    ap.add_argument("align", type=Path, help="align.json")
    ap.add_argument("sparse", type=Path, help="학습에 쓴 COLMAP sparse/0")
    ap.add_argument("images", type=Path, help="학습에 쓴(왜곡 편) 사진 폴더")
    ap.add_argument("out", type=Path, help="결과 폴더(새 이름)")
    ap.add_argument("--cache", type=Path, help="메시 만들 때 남긴 _tsdf.npz(기본: glb 옆)")
    ap.add_argument("--gsd", type=float, help="텍스처 해상도 m/텍셀(기본: 장 수에 맞춰 자동)")
    ap.add_argument("--pages", type=int, default=6, help="최대 텍스처 장 수(4096²)")
    ap.add_argument("--name", default="3DGS")
    a = ap.parse_args()
    texture_mesh(a.glb, a.align, a.sparse, a.images, a.cache or a.glb.parent / "_tsdf.npz", a.out, a.name, a.gsd, a.pages)
