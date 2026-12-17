"""
정렬된 3DGS PLY(+ align.json) → H-Spatial(Cesium) 지도용 3D Tiles 폴더

  tiles/tileset.json   지도 좌표(위도·경도) 기준 동·북·위 좌표계, 지면 높이 정보(asset.extras.hdGeoref)
  tiles/t*.glb         glTF 표준 가우시안 확장 KHR_gaussian_splatting (Khronos 비준) + SPZ 압축
                       위치로 나눈 단계형 타일(REPLACE): t.glb = 전체 미리보기, t0.glb·t01.glb … 아래로 갈수록 자세히
                       (Cesium 은 SPZ 한 덩어리를 약 1.6 GB 안에서 풀어서, 300만 개 넘는 장면을 한 파일로 두면 안 보임)

PLY 좌표(x=동, y=아래, z=북) → glTF(y-up: x=동, y=위, z=남) = X축 180° 회전.
3D Tiles 는 glTF 의 y-up 을 z-up 으로 돌려 (x=동, y=북, z=위) 가 되고, 그 위에 root.transform(동북위→지구 중심 좌표)을 곱함.

높이: 드론 기록 높이는 기체마다 기준이 제각각이라 믿지 않고, 모델의 지면(groundY)을 기록해 두면
H-Spatial 이 그 위치의 지형 높이에 맞춰 올려놓는다 (asset.extras.hdGeoref.groundUp).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

from hd_align import ecef2enu_mat, geo2ecef
from hd_lod import build_lod, lod_to_rad, save_lod_order
from hd_ply import big_mask, crop_mask, read_ply, sh_rotation

FLIP_X = np.diag([1.0, -1.0, -1.0])
SH_COUNTS = {0: 0, 3: 1, 8: 2, 15: 3}


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def encode_spz(pos, rot_xyzw, log_scale, alpha, dc, sh, frac_bits=12):
    """SPZ v2 (Niantic 공개 형식, MIT) — gzip(머리말 16바이트 + 위치·불투명도·색·크기·회전·SH).
    좌표는 그대로 저장(Cesium 은 coordinateSystem UNSPECIFIED 로 풀어 glTF 좌표로 씀)."""
    import gzip
    n = len(pos)
    deg = len(sh)
    head = struct.pack("<IIIBBBB", 0x5053474E, 2, n, deg, frac_bits, 0, 0)
    p = np.clip(np.round(pos * (1 << frac_bits)), -(1 << 23), (1 << 23) - 1).astype(np.int32)
    pb = np.stack([p & 0xFF, (p >> 8) & 0xFF, (p >> 16) & 0xFF], -1).astype(np.uint8).reshape(n, 9)
    a = np.clip(np.round(alpha * 255), 0, 255).astype(np.uint8)
    c = np.clip(np.round((dc * 0.15 + 0.5) * 255), 0, 255).astype(np.uint8)
    s = np.clip(np.round((log_scale + 10) * 16), 0, 255).astype(np.uint8)
    q = rot_xyzw / np.linalg.norm(rot_xyzw, axis=1, keepdims=True)
    q = q * np.where(q[:, 3:4] < 0, -1, 1)                       # w ≥ 0 로 맞추고 x y z 만 저장
    r = np.clip(np.round(q[:, :3] * 127.5 + 127.5), 0, 255).astype(np.uint8)
    parts = [head, pb.tobytes(), a.tobytes(), c.tobytes(), s.tobytes(), r.tobytes()]
    if deg:
        blocks = []
        for l, b in enumerate(sh):                               # b: (n, 2l+3, 3)
            bucket = 8 if l == 0 else 16                         # 1차 5비트, 2·3차 4비트
            v = np.round(b * 128) + 128
            v = np.floor((v + bucket / 2) / bucket) * bucket
            blocks.append(np.clip(v, 0, 255).astype(np.uint8).reshape(n, -1))
        parts.append(np.concatenate(blocks, 1).tobytes())       # 점마다 [계수][rgb]
    return gzip.compress(b"".join(parts), compresslevel=6)


def load_splats(ply: Path, max_sh: int = 3, min_opacity: float = 0.0, max_dist: float = 2000.0, crop: dict | None = None):
    """PLY → glTF 좌표(x=동, y=위, z=남)의 가우시안 배열. 위치·회전·크기·불투명도·색·SH(차수별 (n, 2l+3, 3))."""
    props, D, _ = read_ply(ply)
    ix = {p: i for i, p in enumerate(props)}
    col = lambda *k: D[:, [ix[x] for x in k]].astype(np.float64)
    opa = 1 / (1 + np.exp(-col("opacity")[:, 0]))
    xyz0 = col("x", "y", "z")
    keep = (opa >= min_opacity) & (np.abs(xyz0).max(1) < max_dist)   # SPZ 위치 범위(±2048 m) 밖 잡티 제거
    keep &= crop_mask(xyz0, crop)
    keep &= big_mask(col("scale_0", "scale_1", "scale_2"), crop, xyz=xyz0, opacity=col("opacity")[:, 0])   # model.ply 와 같은 규칙
    del xyz0
    D, opa = D[keep], opa[keep]
    pos = (FLIP_X @ col("x", "y", "z").T).T
    q = col("rot_0", "rot_1", "rot_2", "rot_3").T
    q = q / np.linalg.norm(q, axis=0, keepdims=True)
    q = _quat_mul(np.array([0.0, 1.0, 0.0, 0.0]), q)
    rot = np.stack([q[1], q[2], q[3], q[0]], 1)
    lsc = col("scale_0", "scale_1", "scale_2")
    dc = col("f_dc_0", "f_dc_1", "f_dc_2")
    rest = sorted([p for p in props if p.startswith("f_rest_")], key=lambda p: int(p[7:]))
    K = len(rest) // 3
    deg = min(SH_COUNTS.get(K, 0), max(max_sh, 0))
    sh = []
    if deg:
        Ms = sh_rotation(FLIP_X)
        o = 0
        for l in range(deg):
            w = 2 * l + 3
            R = np.stack([D[:, [ix[rest[ch * K + o + k]] for k in range(w)]] for ch in range(3)], 2).astype(np.float64)
            sh.append(np.einsum("ij,njc->nic", Ms[l], R).astype(np.float32))
            o += w
    return dict(pos=pos, rot=rot, lsc=lsc, opa=opa, dc=dc, sh=sh, deg=deg, src=np.nonzero(keep)[0])   # src = model.ply 번호


def write_glb(glb: Path, S: dict, idx: np.ndarray | None = None) -> int:
    """가우시안 묶음(S 의 idx 행) → KHR_gaussian_splatting + KHR_gaussian_splatting_compression_spz_2 glb (Cesium 1.135+)."""
    g = (lambda a: a) if idx is None else (lambda a: a[idx])
    pos = g(S["pos"])
    n, deg = len(pos), S["deg"]
    spz = encode_spz(pos, g(S["rot"]), g(S["lsc"]), g(S["opa"]), g(S["dc"]), [g(b) for b in S["sh"]])
    spz_pad = spz + b"\0" * (-len(spz) % 4)
    names = [("POSITION", "VEC3", 5126), ("COLOR_0", "VEC4", 5121),
             ("KHR_gaussian_splatting:SCALE", "VEC3", 5126), ("KHR_gaussian_splatting:ROTATION", "VEC4", 5126)]
    for l in range(deg):
        for k in range(2 * l + 3):
            names.append((f"KHR_gaussian_splatting:SH_DEGREE_{l + 1}_COEF_{k}", "VEC3", 5126))
    accs, prim_attrs = [], {}
    for i, (nm, typ, ct) in enumerate(names):
        a = dict(componentType=ct, count=n, type=typ)
        if ct == 5121:
            a["normalized"] = True
        if nm == "POSITION":
            a["min"] = pos.min(0).tolist(); a["max"] = pos.max(0).tolist()
        accs.append(a); prim_attrs[nm] = i
    gltf = dict(
        asset=dict(version="2.0", generator="H-Spatial hd-recon"),
        extensionsUsed=["KHR_gaussian_splatting", "KHR_gaussian_splatting_compression_spz_2"],
        extensionsRequired=["KHR_gaussian_splatting", "KHR_gaussian_splatting_compression_spz_2"],
        scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
        meshes=[dict(primitives=[dict(mode=0, attributes=prim_attrs, extensions=dict(KHR_gaussian_splatting=dict(
            kernel="ellipse", colorSpace="srgb_rec709_display",
            extensions=dict(KHR_gaussian_splatting_compression_spz_2=dict(bufferView=0)))))])],
        buffers=[dict(byteLength=len(spz_pad))], bufferViews=[dict(buffer=0, byteOffset=0, byteLength=len(spz))],
        accessors=accs)
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + len(spz_pad)
    with open(glb, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", len(spz_pad), 0x004E4942)); f.write(spz_pad)
    return total


def _enu(pos):
    """glTF (x=동, y=위, z=남) → 3D Tiles 타일 좌표 (동, 북, 위)."""
    return np.stack([pos[:, 0], -pos[:, 2], pos[:, 1]], 1)


def _box(enu):
    lo, hi = enu.min(0), enu.max(0)
    c, h = (lo + hi) / 2, np.maximum((hi - lo) / 2, 0.01)
    return [float(v) for v in (*c, h[0], 0, 0, 0, h[1], 0, 0, 0, h[2])], hi - lo


def _reach(L, idx, e):
    """타일 범위(동·북·위)를 가우시안 중심이 아니라 보이는 크기까지 — 반지름 = 가장 긴 축 σ × √(2·ln(255·α))
    (불투명도가 1/255 로 떨어지는 거리). 중심만으로 잡으면 큰 가우시안이 범위 밖으로 넘쳐, 범위가 화면 밖일 때
    지도가 타일째 빼서 그 자리가 비어 보일 수 있음(윈도 360 시험 2026-12-13). 하늘의 아주 큰 덩어리(3σ 수백 m)까지
    넣으면 모든 타일이 장면 전체가 되어 거르기가 안 되므로 양 끝 0.2% 는 빼고, 중심 범위는 항상 넣음."""
    sig = np.exp(L["lsc"][idx].max(1).astype(np.float64))
    a = np.clip(L["opa"][idx].astype(np.float64), 1e-6, 1.0)
    r = sig * np.sqrt(2 * np.log(np.maximum(255 * a, 1.0)))
    lo, hi = e.min(0), e.max(0)
    if len(e) > 0:
        lo = np.minimum(lo, np.quantile(e - r[:, None], 0.002, axis=0))
        hi = np.maximum(hi, np.quantile(e + r[:, None], 0.998, axis=0))
    return lo, hi


def build_tiles(S: dict, out: Path, leaf_max: int = 300_000, log=None, lod: dict | None = None):
    """가우시안 단계(hd_lod.build_lod)를 단계형 타일(REPLACE)로.
    - 위치를 개수 가운데에서 둘씩 나눈 균형 이진 트리 — 잎 타일 = 원본(타일당 leaf_max 이하, 합 = 원본 수).
    - 위 타일 = 바로 아래 두 타일의 가우시안을 둘씩 합친 것(개수 1/2) → 단계마다 타일 크기가 같고, 각 단계가 장면 전체.
    반환 (뿌리 타일, 통계, lod)."""
    lod = lod or build_lod(S, leaf_max=leaf_max, log=log)
    D, levels = lod["depth"], lod["levels"]
    stats = dict(tiles=0, maxPerTile=0, bytes=0, levels=D + 1)
    deg = S["deg"]

    def node(k, j, path):
        L = levels[k]
        lo, hi = lod["tiles"][k][j]
        idx = np.arange(lo, hi)
        e = _enu(L["pos"][idx])
        rlo, rhi = _reach(L, idx, e)
        if k == 0:
            kids = []
            elo, ehi = rlo, rhi
        else:
            kids = [node(k - 1, 2 * j + i, path + str(i)) for i in range(2) if 2 * j + i < len(lod["tiles"][k - 1])]
            elo = np.minimum.reduce([c["_lo"] for c in kids] + [rlo])
            ehi = np.maximum.reduce([c["_hi"] for c in kids] + [rhi])
        c, h = (elo + ehi) / 2, np.maximum((ehi - elo) / 2, 0.01)
        t = dict(boundingVolume=dict(box=[float(v) for v in (*c, h[0], 0, 0, 0, h[1], 0, 0, 0, h[2])]))
        if kids:
            ext = np.percentile(e, 99, axis=0) - np.percentile(e, 1, axis=0)
            s2 = np.sort(ext)[1:]                                      # 넓은 두 축 → 평균 간격
            n = max(len(idx), 1)
            spacing = float(np.sqrt(s2[0] * s2[1] / n)) if s2[0] > 0 else float(ext.max() / np.sqrt(n))
            t["geometricError"] = max(4 * spacing, 1.5 * max(c2["geometricError"] for c2 in kids))
        else:
            t["geometricError"] = 0.0
        name = f"t{path}.glb"
        stats["bytes"] += write_glb(out / name, dict(L, deg=deg), idx)
        stats["tiles"] += 1
        stats["maxPerTile"] = max(stats["maxPerTile"], len(idx))
        if log:
            log(f"   tile {name}: {len(idx):,}")
        t["refine"] = "REPLACE"
        t["content"] = dict(uri=name)
        stats.setdefault("content", []).append((name, k, int(lo), int(hi)))   # 분류를 타일 내용 순서로 옮길 때 씀
        if kids:
            for c2 in kids:
                c2.pop("_lo"); c2.pop("_hi")
            t["children"] = kids
        t["_lo"], t["_hi"] = elo, ehi
        return t

    root = node(D, 0, "")
    root.pop("_lo"); root.pop("_hi")
    return root, stats, lod


def to_ply_frame(pos, rot_xyzw, sh):
    """지도용 glTF 좌표(x=동, y=위, z=남) → 원래 PLY 좌표(x=동, y=아래, z=북) — X축 180° 회전을 되돌림(자기 자신이 역)."""
    pos = pos @ FLIP_X
    q = np.stack([rot_xyzw[:, 3], rot_xyzw[:, 0], rot_xyzw[:, 1], rot_xyzw[:, 2]])
    q = _quat_mul(np.array([0.0, 1.0, 0.0, 0.0]), q)
    rot = np.stack([q[1], q[2], q[3], q[0]], 1)
    Ms = sh_rotation(FLIP_X)
    sh = [np.einsum("ij,njc->nic", Ms[l], b).astype(np.float32) for l, b in enumerate(sh)]
    return pos.astype(np.float32), rot, sh


def ply_to_glb_uncompressed(ply: Path, glb: Path, max_sh: int = 3, min_opacity: float = 0.0):
    """(참고용) 압축 없는 KHR_gaussian_splatting — Cesium 1.147 은 SPZ 압축이 있어야 3DGS 로 인식함."""
    props, D, _ = read_ply(ply)
    ix = {p: i for i, p in enumerate(props)}
    col = lambda *k: D[:, [ix[x] for x in k]].astype(np.float64)
    opa = 1 / (1 + np.exp(-col("opacity")[:, 0]))
    keep = opa >= min_opacity
    D, opa = D[keep], opa[keep]
    n = len(D)

    pos = (FLIP_X @ col("x", "y", "z").T).T
    q = col("rot_0", "rot_1", "rot_2", "rot_3").T              # w x y z
    q = q / np.linalg.norm(q, axis=0, keepdims=True)
    q = _quat_mul(np.array([0.0, 1.0, 0.0, 0.0]), q)            # X축 180° = (w=0, x=1)
    rot = np.stack([q[1], q[2], q[3], q[0]], 1)                 # glTF 순서 x y z w
    scale = np.exp(col("scale_0", "scale_1", "scale_2"))
    dc = col("f_dc_0", "f_dc_1", "f_dc_2")

    rest = sorted([p for p in props if p.startswith("f_rest_")], key=lambda p: int(p[7:]))
    K = len(rest) // 3
    deg = min(SH_COUNTS.get(K, 0), max_sh)
    sh = []                                                     # 차수별 (n, 2l+3, 3)
    if deg:
        R = np.stack([D[:, [ix[rest[ch * K + k]] for k in range(K)]] for ch in range(3)], 2).astype(np.float64)  # (n,K,3)
        Ms = sh_rotation(FLIP_X)
        o = 0
        for l in range(deg):
            w = 2 * l + 3
            sh.append(np.einsum("ij,njc->nic", Ms[l], R[:, o:o + w, :]))
            o += w

    # ---- glTF 조립 ----
    attrs = [("POSITION", pos, "VEC3"), ("KHR_gaussian_splatting:ROTATION", rot, "VEC4"),
             ("KHR_gaussian_splatting:SCALE", scale, "VEC3"), ("KHR_gaussian_splatting:OPACITY", opa[:, None], "SCALAR"),
             ("KHR_gaussian_splatting:SH_DEGREE_0_COEF_0", dc, "VEC3")]
    for l, block in enumerate(sh):
        for k in range(block.shape[1]):
            attrs.append((f"KHR_gaussian_splatting:SH_DEGREE_{l + 1}_COEF_{k}", block[:, k, :], "VEC3"))

    bin_parts, views, accs, prim_attrs, off = [], [], [], {}, 0
    for i, (name, arr, typ) in enumerate(attrs):
        a = np.ascontiguousarray(arr, dtype="<f4")
        b = a.tobytes()
        views.append(dict(buffer=0, byteOffset=off, byteLength=len(b)))
        acc = dict(bufferView=i, componentType=5126, count=n, type=typ)
        if name == "POSITION":
            acc["min"] = a.min(0).tolist(); acc["max"] = a.max(0).tolist()
        accs.append(acc)
        prim_attrs[name] = i
        bin_parts.append(b); off += len(b)
    gltf = dict(
        asset=dict(version="2.0", generator="H-Spatial hd-recon"),
        extensionsUsed=["KHR_gaussian_splatting"], extensionsRequired=["KHR_gaussian_splatting"],
        scene=0, scenes=[dict(nodes=[0])], nodes=[dict(mesh=0)],
        meshes=[dict(primitives=[dict(mode=0, attributes=prim_attrs,
                                       extensions=dict(KHR_gaussian_splatting=dict(kernel="ellipse", colorSpace="srgb_rec709_display")))])],
        buffers=[dict(byteLength=off)], bufferViews=views, accessors=accs)
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    total = 12 + 8 + len(js) + 8 + off
    with open(glb, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total))
        f.write(struct.pack("<II", len(js), 0x4E4F534A)); f.write(js)
        f.write(struct.pack("<II", off, 0x004E4942))
        for b in bin_parts:
            f.write(b)
    # 3D Tiles 좌표(동북위) 범위: glTF (x, y, z) → (x, -z, y)
    p = pos.astype(np.float32)
    enu = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)
    lo, hi = np.percentile(enu, 0.5, axis=0), np.percentile(enu, 99.5, axis=0)
    return dict(count=n, shDegree=deg, bytes=total, enuMin=lo.tolist(), enuMax=hi.tolist())


def _read_spz_glb(glb: Path):
    """write_glb 가 쓴 타일 → (위치(glTF), 최대 축 log σ, 불투명도). 범위 다시 계산용 — 색·회전·SH 는 안 읽음."""
    import gzip
    raw = glb.read_bytes()
    jl = struct.unpack_from("<I", raw, 12)[0]
    g = json.loads(raw[20:20 + jl])
    bv = g["bufferViews"][g["meshes"][0]["primitives"][0]["extensions"]["KHR_gaussian_splatting"]["extensions"][
        "KHR_gaussian_splatting_compression_spz_2"]["bufferView"]]
    b0 = 20 + jl + 8 + bv.get("byteOffset", 0)
    d = gzip.decompress(raw[b0:b0 + bv["byteLength"]])
    _, _, n, _, fb, _, _ = struct.unpack_from("<IIIBBBB", d, 0)
    o = 16
    pb = np.frombuffer(d, np.uint8, n * 9, o).reshape(n, 3, 3).astype(np.int32); o += n * 9
    p = pb[..., 0] | (pb[..., 1] << 8) | (pb[..., 2] << 16)
    p = np.where(p & 0x800000, p - (1 << 24), p).astype(np.float64) / (1 << fb)
    a = np.frombuffer(d, np.uint8, n, o).astype(np.float64) / 255; o += n + n * 3
    s = np.frombuffer(d, np.uint8, n * 3, o).reshape(n, 3).astype(np.float64) / 16 - 10
    return p, s, a


def rebox(tiles: Path, out: Path | None = None, log=None) -> dict:
    """이미 만든 tiles/ 의 범위를 가우시안의 보이는 크기까지 다시 계산(_reach)해 tileset.json 을 새로 씀 — 사진·학습 없이
    예전 결과를 고칠 때. out 이 없으면 tiles/tileset.json 을 바꾸고 원래 파일은 tileset.orig.json 으로 남김(이미 있으면 그대로)."""
    ts = json.loads((tiles / "tileset.json").read_text(encoding="utf-8"))

    def walk(t):
        kids = [walk(c) for c in t.get("children", [])]
        p, s, a = _read_spz_glb(tiles / t["content"]["uri"])
        e = _enu(p)
        lo, hi = _reach(dict(lsc=s, opa=a), slice(None), e)
        for c in kids:
            lo, hi = np.minimum(lo, c[0]), np.maximum(hi, c[1])
        c0, h = (lo + hi) / 2, np.maximum((hi - lo) / 2, 0.01)
        t["boundingVolume"] = dict(box=[float(v) for v in (*c0, h[0], 0, 0, 0, h[1], 0, 0, 0, h[2])])
        if log:
            log(f"   {t['content']['uri']}: {len(p):,}")
        return lo, hi

    walk(ts["root"])
    ts["geometricError"] = float(max(ts["root"]["geometricError"] * 2, np.linalg.norm(ts["root"]["boundingVolume"]["box"][3:12])))
    if out is None:
        orig = tiles / "tileset.orig.json"
        if not orig.exists():
            orig.write_bytes((tiles / "tileset.json").read_bytes())
        dst = tiles / "tileset.json"
    else:
        Path(out).mkdir(parents=True, exist_ok=True)
        dst = Path(out) / "tileset.json"
    dst.write_text(json.dumps(ts, ensure_ascii=False, indent=1), encoding="utf-8")
    return ts


def enu_to_ecef_matrix(lat, lon, h):
    M = ecef2enu_mat(lat, lon).T                       # 열 = 동·북·위 축(ECEF)
    o = geo2ecef(lat, lon, h)
    T = np.eye(4); T[:3, :3] = M; T[:3, 3] = o
    return T


def write_tileset(out: Path, root: dict, info: dict, align: dict, name: str):
    geo = align.get("georef")
    exts = ["KHR_gaussian_splatting", "KHR_gaussian_splatting_compression_spz_2"]
    ts = dict(extensionsUsed=["3DTILES_content_gltf"],
              extensions={"3DTILES_content_gltf": dict(extensionsUsed=exts, extensionsRequired=exts)},
              asset=dict(version="1.1", generator="H-Spatial hd-recon",
                         extras=dict(hdGeoref=dict(
                             mode=align["mode"], name=name,
                             lat=geo["lat"] if geo else None, lon=geo["lon"] if geo else None,
                             groundUp=-align["groundY"],            # 동북위 좌표에서 지면의 '위' 값
                             splats=info["count"], shDegree=info["shDegree"],
                             **{k: align[k] for k in ("capturedAt", "capturedEnd") if align.get(k)}))),
              geometricError=float(max(root["geometricError"] * 2, np.linalg.norm(root["boundingVolume"]["box"][3:12]))),
              root=root)
    if geo:
        ts["root"]["transform"] = enu_to_ecef_matrix(geo["lat"], geo["lon"], 0.0).T.flatten().tolist()  # 열 우선
    (out / "tileset.json").write_text(json.dumps(ts, ensure_ascii=False, indent=1), encoding="utf-8")
    return ts


def export(ply: Path, align_json: Path, out: Path, name: str = "3DGS", max_sh: int = 3, leaf_max: int = 300_000, log=None,
           rad: Path | None = None):
    """정렬된 PLY → tiles/ (tileset.json + t*.glb) + RAD(단계 트리를 담은 한 파일, 기본 tiles 옆 model.rad).
    예전 단일 파일(splats.glb)과 지난 타일은 지움. rad=False 면 RAD 를 안 만듦."""
    out.mkdir(parents=True, exist_ok=True)
    for f in list(out.glob("t*.glb")) + [out / "splats.glb"]:
        f.unlink(missing_ok=True)
    align = json.loads(align_json.read_text(encoding="utf-8"))
    S = load_splats(ply, max_sh=max_sh, crop=align.get("crop"))
    root, st, lod = build_tiles(S, out, leaf_max=leaf_max, log=log)
    info = dict(count=len(S["pos"]), shDegree=S["deg"], bytes=st["bytes"], tiles=st["tiles"],
                maxPerTile=st["maxPerTile"], levels=st["levels"])
    if rad is not False:
        rad = Path(rad) if rad else out.parent / "model.rad"
        r = lod_to_rad(lod, rad, to_ply_frame, comment=f"H-Spatial Studio · {name} · PLY axes (x=east, y=down, z=north)")
        info["rad"] = dict(path=str(rad), count=r["count"], bytes=r["bytes"])
        if log:
            log(f"   RAD {rad.name}: {r['count']:,} ({r['bytes'] / 1e6:.0f} MB)")
    write_tileset(out, root, info, align, name)
    save_lod_order(out.parent, lod, st.get("content"))   # 분류를 tiles · model.rad 순서로 붙이기 위한 잎 순서 · 단계 트리
    return info


def export_rad(ply: Path, rad: Path, max_sh: int = 3, leaf_max: int = 300_000, name: str = "3DGS", log=None) -> dict:
    """지도용 타일 없이 RAD 만(GPS 없는 촬영 — H-Space 용). 좌표·트리는 export 와 같음."""
    S = load_splats(ply, max_sh=max_sh)
    lod = build_lod(S, leaf_max=leaf_max)
    r = lod_to_rad(lod, rad, to_ply_frame, comment=f"H-Spatial Studio · {name} · PLY axes (x=east, y=down, z=north)")
    save_lod_order(Path(rad).parent, lod)
    return dict(path=str(rad), count=r["count"], bytes=r["bytes"])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="정렬된 3DGS PLY → 지도용 3D Tiles 폴더")
    ap.add_argument("ply", type=Path)
    ap.add_argument("align", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", default="3DGS")
    ap.add_argument("--max-sh", type=int, default=3, help="색 정보(SH) 차수 0–3, 기본 3")
    ap.add_argument("--tile-max", type=int, default=300_000, help="타일 하나의 최대 가우시안 수")
    ap.add_argument("--rad", type=Path, default=None, help="RAD 파일 경로(기본 tiles 옆 model.rad)")
    ap.add_argument("--no-rad", action="store_true", help="RAD 를 만들지 않음")
    a = ap.parse_args()
    print(export(a.ply, a.align, a.out, a.name, a.max_sh, a.tile_max, log=print, rad=False if a.no_rad else a.rad))
