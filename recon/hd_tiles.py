"""
정렬된 3DGS PLY(+ align.json) → H-Spatial(Cesium) 지도용 3D Tiles 폴더

  tiles/tileset.json   지도 좌표(위도·경도) 기준 동·북·위 좌표계, 지면 높이 정보(asset.extras.hdGeoref)
  tiles/splats.glb     glTF 표준 가우시안 확장 KHR_gaussian_splatting (Khronos 비준)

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


def ply_to_glb(ply: Path, glb: Path, max_sh: int = 3, min_opacity: float = 0.0, max_dist: float = 2000.0, crop: dict | None = None):
    """PLY → KHR_gaussian_splatting + KHR_gaussian_splatting_compression_spz_2 glb (Cesium 1.135+)."""
    props, D, _ = read_ply(ply)
    ix = {p: i for i, p in enumerate(props)}
    col = lambda *k: D[:, [ix[x] for x in k]].astype(np.float64)
    opa = 1 / (1 + np.exp(-col("opacity")[:, 0]))
    xyz0 = col("x", "y", "z")
    keep = (opa >= min_opacity) & (np.abs(xyz0).max(1) < max_dist)   # SPZ 위치 범위(±2048 m) 밖 잡티 제거
    keep &= crop_mask(xyz0, crop)
    keep &= big_mask(col("scale_0", "scale_1", "scale_2"), crop)
    D, opa = D[keep], opa[keep]
    n = len(D)
    pos = (FLIP_X @ col("x", "y", "z").T).T
    q = col("rot_0", "rot_1", "rot_2", "rot_3").T
    q = q / np.linalg.norm(q, axis=0, keepdims=True)
    q = _quat_mul(np.array([0.0, 1.0, 0.0, 0.0]), q)
    rot = np.stack([q[1], q[2], q[3], q[0]], 1)
    lsc = col("scale_0", "scale_1", "scale_2")
    dc = col("f_dc_0", "f_dc_1", "f_dc_2")
    rest = sorted([p for p in props if p.startswith("f_rest_")], key=lambda p: int(p[7:]))
    K = len(rest) // 3
    deg = min(SH_COUNTS.get(K, 0), max_sh)
    sh = []
    if deg:
        R = np.stack([D[:, [ix[rest[ch * K + k]] for k in range(K)]] for ch in range(3)], 2).astype(np.float64)
        Ms = sh_rotation(FLIP_X)
        o = 0
        for l in range(deg):
            w = 2 * l + 3
            sh.append(np.einsum("ij,njc->nic", Ms[l], R[:, o:o + w, :]))
            o += w
    spz = encode_spz(pos, rot, lsc, opa, dc, sh)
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
    p = pos.astype(np.float32)
    enu = np.stack([p[:, 0], -p[:, 2], p[:, 1]], 1)
    lo, hi = np.percentile(enu, 0.5, axis=0), np.percentile(enu, 99.5, axis=0)
    return dict(count=n, shDegree=deg, bytes=total, enuMin=lo.tolist(), enuMax=hi.tolist())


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


def enu_to_ecef_matrix(lat, lon, h):
    M = ecef2enu_mat(lat, lon).T                       # 열 = 동·북·위 축(ECEF)
    o = geo2ecef(lat, lon, h)
    T = np.eye(4); T[:3, :3] = M; T[:3, 3] = o
    return T


def write_tileset(out: Path, glb_name: str, info: dict, align: dict, name: str):
    geo = align.get("georef")
    lo, hi = np.array(info["enuMin"]), np.array(info["enuMax"])
    c, h = (lo + hi) / 2, (hi - lo) / 2
    box = [*c, h[0], 0, 0, 0, h[1], 0, 0, 0, h[2]]
    exts = ["KHR_gaussian_splatting", "KHR_gaussian_splatting_compression_spz_2"]
    ts = dict(extensionsUsed=["3DTILES_content_gltf"],
              extensions={"3DTILES_content_gltf": dict(extensionsUsed=exts, extensionsRequired=exts)},
              asset=dict(version="1.1", generator="H-Spatial hd-recon",
                         extras=dict(hdGeoref=dict(
                             mode=align["mode"], name=name,
                             lat=geo["lat"] if geo else None, lon=geo["lon"] if geo else None,
                             groundUp=-align["groundY"],            # 동북위 좌표에서 지면의 '위' 값
                             splats=info["count"], shDegree=info["shDegree"]))),
              geometricError=float(np.linalg.norm(h) * 2),
              root=dict(boundingVolume=dict(box=[float(v) for v in box]), geometricError=0.0, refine="ADD",
                        content=dict(uri=glb_name)))
    if geo:
        ts["root"]["transform"] = enu_to_ecef_matrix(geo["lat"], geo["lon"], 0.0).T.flatten().tolist()  # 열 우선
    (out / "tileset.json").write_text(json.dumps(ts, ensure_ascii=False, indent=1))
    return ts


def export(ply: Path, align_json: Path, out: Path, name: str = "3DGS", max_sh: int = 3):
    out.mkdir(parents=True, exist_ok=True)
    align = json.loads(align_json.read_text())
    info = ply_to_glb(ply, out / "splats.glb", max_sh=max_sh, crop=align.get("crop"))
    write_tileset(out, "splats.glb", info, align, name)
    return info


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="정렬된 3DGS PLY → 지도용 3D Tiles 폴더")
    ap.add_argument("ply", type=Path)
    ap.add_argument("align", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", default="3DGS")
    ap.add_argument("--max-sh", type=int, default=3)
    a = ap.parse_args()
    print(export(a.ply, a.align, a.out, a.name, a.max_sh))
