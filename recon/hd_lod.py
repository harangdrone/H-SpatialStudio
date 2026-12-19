"""
가우시안 단계(LOD) 만들기 — 아래 단계 가우시안 둘을 하나로 '합쳐' 위 단계를 만듦(단계마다 개수 1/2).

  합치기: 이웃한 두 가우시안을 같은 무게중심·같은 공분산(2차 모멘트)을 갖는 하나로 바꿈
          무게 w = 불투명도 × 표면 넓이(세 축 곱의 합), 위치 μ = Σwμ/Σw,
          공분산 Σ = Σw(Σᵢ + (μᵢ−μ)(μᵢ−μ)ᵀ)/Σw → 고윳값 분해로 크기·회전,
          색·SH = 무게 평균, 불투명도 α = 1 − Π(1−αᵢ)^(Aᵢ/A) (A = 합친 넓이 — 화면을 덮는 정도를 유지)
  짝짓기: 같은 타일 안에서 Morton(Z 순서) 차례로 두 개씩.
  타일:   위치를 가운데(개수)로 둘씩 나눈 균형 이진 트리 — 잎 타일은 원본, 위 타일은 바로 아래 두 타일을 합친 것.
          그래서 단계마다 타일 크기가 같고(전체 / 2^깊이), 각 단계가 장면 전체를 담음.

결과 levels[k] = k 번째 단계 가우시안 묶음(0 = 원본). k ≥ 1 묶음의 'child' = 아래 단계에서 합쳐진 첫 번째 번호,
'nchild' = 합친 개수(1 또는 2). 3D Tiles(hd_tiles)와 RAD(write_rad)가 같은 결과를 씀.
"""
from __future__ import annotations

import json
import os
import shutil
import math
import struct
import zlib
from pathlib import Path

import numpy as np

KEYS = ("pos", "rot", "lsc", "opa", "dc")      # rot = x y z w


def _take(S: dict, idx) -> dict:
    out = {k: S[k][idx] for k in KEYS}
    out["sh"] = [b[idx] for b in S["sh"]]
    for k in ("child", "nchild", "src"):
        if k in S:
            out[k] = S[k][idx]
    return out


def _concat(parts: list[dict]) -> dict:
    out = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
    out["sh"] = [np.concatenate([p["sh"][l] for p in parts]) for l in range(len(parts[0]["sh"]))]
    for k in ("child", "nchild", "src"):
        if all(k in p for p in parts):
            out[k] = np.concatenate([p[k] for p in parts])
    return out


def _part1by2(v):
    v = v.astype(np.uint64) & np.uint64(0x1FFFFF)
    for s, m in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F),
                 (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
        v = (v | (v << np.uint64(s))) & np.uint64(m)
    return v


def morton_order(pos: np.ndarray) -> np.ndarray:
    lo, hi = pos.min(0), pos.max(0)
    q = ((pos - lo) / np.maximum(hi - lo, 1e-9) * 2097151).astype(np.uint64)
    code = _part1by2(q[:, 0]) | (_part1by2(q[:, 1]) << np.uint64(1)) | (_part1by2(q[:, 2]) << np.uint64(2))
    return np.argsort(code, kind="stable")


def quat_to_mat(q):
    x, y, z, w = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    n = np.sqrt(x * x + y * y + z * z + w * w) + 1e-30
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], 1)


def mat_to_quat(R):
    """회전 행렬(det +1) → x y z w (w ≥ 0)."""
    m00, m11, m22 = R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]
    t = m00 + m11 + m22
    q = np.empty((len(R), 4))
    c0 = t > 0
    c1 = ~c0 & (m00 >= m11) & (m00 >= m22)
    c2 = ~c0 & ~c1 & (m11 >= m22)
    c3 = ~c0 & ~c1 & ~c2
    s = np.sqrt(np.maximum(t[c0] + 1, 1e-30)) * 2
    q[c0] = np.stack([(R[c0, 2, 1] - R[c0, 1, 2]) / s, (R[c0, 0, 2] - R[c0, 2, 0]) / s, (R[c0, 1, 0] - R[c0, 0, 1]) / s, s / 4], 1)
    s = np.sqrt(np.maximum(1 + m00[c1] - m11[c1] - m22[c1], 1e-30)) * 2
    q[c1] = np.stack([s / 4, (R[c1, 0, 1] + R[c1, 1, 0]) / s, (R[c1, 0, 2] + R[c1, 2, 0]) / s, (R[c1, 2, 1] - R[c1, 1, 2]) / s], 1)
    s = np.sqrt(np.maximum(1 + m11[c2] - m00[c2] - m22[c2], 1e-30)) * 2
    q[c2] = np.stack([(R[c2, 0, 1] + R[c2, 1, 0]) / s, s / 4, (R[c2, 1, 2] + R[c2, 2, 1]) / s, (R[c2, 0, 2] - R[c2, 2, 0]) / s], 1)
    s = np.sqrt(np.maximum(1 + m22[c3] - m00[c3] - m11[c3], 1e-30)) * 2
    q[c3] = np.stack([(R[c3, 0, 2] + R[c3, 2, 0]) / s, (R[c3, 1, 2] + R[c3, 2, 1]) / s, s / 4, (R[c3, 1, 0] - R[c3, 0, 1]) / s], 1)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q * np.where(q[:, 3:4] < 0, -1.0, 1.0)


def _area(lsc):
    s = np.exp(lsc)
    return s[:, 0] * s[:, 1] + s[:, 1] * s[:, 2] + s[:, 0] * s[:, 2]


def merge_pairs(L: dict, a: np.ndarray, b: np.ndarray) -> dict:
    """L 의 a[i]·b[i] 두 가우시안을 하나로 합친 묶음(모멘트 맞춤)."""
    pa, pb = L["pos"][a].astype(np.float64), L["pos"][b].astype(np.float64)
    oa, ob = np.clip(L["opa"][a], 1e-6, 0.9999), np.clip(L["opa"][b], 1e-6, 0.9999)
    Aa, Ab = _area(L["lsc"][a]), _area(L["lsc"][b])
    wa, wb = oa * Aa + 1e-30, ob * Ab + 1e-30
    W = wa + wb
    fa, fb = (wa / W)[:, None], (wb / W)[:, None]
    mu = fa * pa + fb * pb

    def cov(idx):
        R = quat_to_mat(L["rot"][idx].astype(np.float64))
        s2 = np.exp(2 * L["lsc"][idx].astype(np.float64))
        return np.einsum("nij,nj,nkj->nik", R, s2, R)
    da, db = pa - mu, pb - mu
    C = fa[:, :, None] * (cov(a) + np.einsum("ni,nj->nij", da, da)) + fb[:, :, None] * (cov(b) + np.einsum("ni,nj->nij", db, db))
    ev, V = np.linalg.eigh(C)
    V[np.linalg.det(V) < 0, :, 2] *= -1                       # 오른손 좌표계
    lsc = 0.5 * np.log(np.maximum(ev, 1e-14))
    Am = _area(lsc)
    opa = 1 - np.exp(np.log1p(-oa) * np.minimum(Aa / Am, 1) + np.log1p(-ob) * np.minimum(Ab / Am, 1))
    out = dict(pos=mu.astype(np.float32), rot=mat_to_quat(V).astype(np.float32), lsc=lsc.astype(np.float32),
               opa=opa.astype(np.float32), dc=(fa * L["dc"][a] + fb * L["dc"][b]).astype(np.float32))
    out["sh"] = [(fa[:, :, None] * sh[a] + fb[:, :, None] * sh[b]).astype(np.float32) for sh in L["sh"]]
    return out


def merge_half(L: dict) -> tuple[dict, dict]:
    """묶음 L 을 Morton 차례로 짝지어 반으로 합침 → (Morton 차례로 다시 놓은 L, 합친 묶음(child·nchild 포함))."""
    L = _take(L, morton_order(L["pos"]))
    n = len(L["pos"])
    h = n // 2
    a, b = np.arange(0, 2 * h, 2), np.arange(1, 2 * h, 2)
    M = merge_pairs(L, a, b)
    M["child"] = a.astype(np.int64)
    M["nchild"] = np.full(h, 2, np.int64)
    if n % 2:                                                    # 남은 하나는 그대로 올림
        last = _take(L, np.array([n - 1]))
        last = {k: last[k] for k in KEYS} | {"sh": last["sh"], "child": np.array([n - 1]), "nchild": np.array([1])}
        M = _concat([M, last])
    return L, M


def build_lod(S: dict, leaf_max: int = 300_000, log=None) -> dict:
    """원본 S → 단계별 묶음.
    반환 dict(levels=[L0, L1, …], tiles=[단계별 타일 범위 목록], depth=D)
      tiles[k] = k 단계에서 타일마다의 [시작, 끝) — 타일 깊이 D−k, 왼쪽→오른쪽 순서(0 = 잎 타일들, D = 뿌리 하나).
      D 보다 위 단계(RAD 용)는 뿌리 하나까지 계속 반으로 합침."""
    S = {k: S[k] for k in KEYS} | {"sh": S["sh"]} | ({"src": S["src"]} if "src" in S else {})
    n = len(S["pos"])
    D = max(0, math.ceil(math.log2(max(n, 1) / leaf_max))) if n > leaf_max else 0
    # 균형 이진 나누기: 범위의 1–99% 폭이 가장 넓은 축을 개수 가운데에서
    order = [np.arange(n)]
    for _ in range(D):
        nxt = []
        for idx in order:
            p = S["pos"][idx]
            ext = np.percentile(p, 99, axis=0) - np.percentile(p, 1, axis=0)
            ax = int(np.argmax(ext))
            h = len(idx) // 2
            o = np.argpartition(p[:, ax], h)
            nxt += [idx[o[:h]], idx[o[h:]]]
        order = nxt
    leaves = [_take(S, idx) for idx in order]
    levels, tiles = [], []
    cur = leaves                                            # 이번 단계의 타일 묶음 목록
    k = 0
    while True:
        # 타일마다 Morton 차례로 놓고(짝짓기 순서) 반으로 합침
        sorted_tiles, merged = [], []
        for T in cur:
            if len(T["pos"]) <= 1:
                sorted_tiles.append(T); merged.append(None)
                continue
            Ts, M = merge_half(T)
            sorted_tiles.append(Ts); merged.append(M)
        L = _concat(sorted_tiles)
        starts = np.cumsum([0] + [len(T["pos"]) for T in sorted_tiles])
        levels.append(L)
        tiles.append([(int(starts[i]), int(starts[i + 1])) for i in range(len(sorted_tiles))])
        if log:
            log(f"   LOD {k}: {len(L['pos']):,} ({len(cur)} tiles)")
        if len(L["pos"]) <= 1:
            break
        # child 번호를 이 단계 전체 번호로
        for i, M in enumerate(merged):
            if M is not None:
                M["child"] = M["child"] + starts[i]
        merged = [M for M in merged if M is not None]
        # 위 단계 타일 = 이웃한 두 타일을 하나로(뿌리가 되면 하나)
        if len(merged) > 1:
            cur = [_concat(merged[i:i + 2]) for i in range(0, len(merged), 2)]
        else:
            cur = merged
        k += 1
    return dict(levels=levels, tiles=tiles, depth=D)


# ---------------------------------------------------------------- 분류(segments)를 잎 순서로
# 잎 순서 = levels[0] = 지도용 tiles 의 잎 타일을 경로 순(t…0, t…1)으로 이어 붙인 것 = model.rad 의 마지막 단계.
# export 가 '잎 자리 → model.ply 번호'(int32)를 결과 폴더 lod_order.bin 에 남기고, 분류가 있으면 그 순서로 옮겨 씀
# (segments.json 'lod' 필드 — harangdrone.segments/1 의 선택 필드, 웹과 합의 2026-12-17). 위 단계(합친 가우시안)는 분류 없음.
LOD_ORDER = "lod_order.bin"
LOD_TREE = "lod_tree.npz"
SEG_DIR = "segments"            # 분류 파일은 결과 폴더의 segments/ 안에 모음(2026-12-19 대표 요청). 옛 결과(맨 위)도 읽음


def seg_meta_path(result: Path) -> Path:
    """분류 segments.json 자리: segments/segments.json(새) › 결과 폴더 맨 위(옛 결과). 둘 다 없으면 새 자리."""
    new = Path(result) / SEG_DIR / "segments.json"
    old = Path(result) / "segments.json"
    return old if (not new.is_file() and old.is_file()) else new       # 지도용 tiles 의 위 단계까지: 단계별 child·nchild, 잎 무게, 타일 내용 목록(uri, 단계, 시작, 끝)


def save_lod_order(result: Path, lod: dict, content: list | None = None):
    """build_lod 결과의 잎 순서(+ tiles 가 있으면 단계 트리)를 남김(load_splats 가 src 를 줬을 때만) → 분류가 있으면 바로 옮김."""
    result = Path(result)
    src = lod["levels"][0].get("src")
    (result / LOD_TREE).unlink(missing_ok=True)
    if src is None:
        return
    np.asarray(src, np.int32).tofile(result / LOD_ORDER)
    if content:
        L0 = lod["levels"][0]
        arr = dict(w0=(np.clip(L0["opa"], 1e-6, 0.9999) * _area(L0["lsc"])).astype(np.float32),
                   levels=np.array([len(L["pos"]) for L in lod["levels"]], np.int64),
                   uri=np.array([c[0] for c in content]), span=np.array([c[1:] for c in content], np.int64))
        for k, L in enumerate(lod["levels"][1:], 1):
            arr[f"child{k}"] = L["child"].astype(np.int32)
            arr[f"nchild{k}"] = L["nchild"].astype(np.int8)
        np.savez(result / LOD_TREE, **arr)
    segments_to_lod(result)


def _tile_classes(tree, seg0: np.ndarray, conf0: np.ndarray | None):
    """잎(levels[0]) 분류 → 단계마다 분류·확신. 위 단계 가우시안 = 합쳐진 잎들의 (무게 × 확신) 합이 가장 큰 분류
    (미분류 0 은 분류된 잎이 하나도 없을 때만), 확신 = 그 분류 몫. 잎은 원래 값 그대로."""
    nc = int(max(int(seg0.max(initial=0)), 6)) + 1
    w = tree["w0"].astype(np.float64) * ((conf0.astype(np.float64) / 255) if conf0 is not None else 1.0)
    H = np.zeros((len(seg0), nc), np.float32)
    H[np.arange(len(seg0)), seg0] = w
    H[:, 0] = 0                                                  # 미분류 잎은 표를 내지 않음
    segs, confs = [seg0], [conf0 if conf0 is not None else None]
    for k in range(1, len(tree["levels"])):
        c, m = tree[f"child{k}"].astype(np.int64), tree[f"nchild{k}"]
        Hk = H[c].copy()
        two = m == 2
        Hk[two] += H[c[two] + 1]
        tot = Hk.sum(1)
        s = np.where(tot > 0, Hk.argmax(1), 0).astype(np.uint8)
        cf = np.where(tot > 0, np.round(Hk.max(1) / np.maximum(tot, 1e-30) * 255), 0).astype(np.uint8)
        segs.append(s); confs.append(cf)
        H = Hk
    return segs, confs


def segments_to_lod(result: Path) -> bool:
    """segments.bin(model.ply 순서) → segments_lod.bin · segments_lod_conf.bin(잎 순서) + segments.json 'lod'.
    분류나 잎 순서가 없거나 맞지 않으면 lod 필드를 지움. 분류 끝·export 다시 돌 때 같이 부름."""
    result = Path(result)
    meta_p, order_p = seg_meta_path(result), result / LOD_ORDER
    if not meta_p.is_file():
        return False
    sd = meta_p.parent                                           # 분류 파일 폴더(segments/ 또는 옛 결과의 맨 위)
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    ok = False
    if order_p.is_file():
        order = np.fromfile(order_p, np.int32)
        seg = np.fromfile(sd / meta.get("data", "segments.bin"), np.uint8)
        conf_p = sd / meta.get("confidence", "segments_conf.bin")
        conf = np.fromfile(conf_p, np.uint8) if conf_p.is_file() else None
        if len(seg) == meta.get("count") and len(order) and int(order.min()) >= 0 and int(order.max()) < len(seg) \
                and (conf is None or len(conf) == len(seg)):
            seg[order].tofile(sd / "segments_lod.bin")
            lod = dict(data="segments_lod.bin", count=int(len(order)), order="leaves")
            if conf is not None:
                conf[order].tofile(sd / "segments_lod_conf.bin")
                lod = dict(data="segments_lod.bin", confidence="segments_lod_conf.bin", count=int(len(order)), order="leaves")
            meta["lod"] = lod
            ok = True
    if not ok:
        meta.pop("lod", None)
        for f in ("segments_lod.bin", "segments_lod_conf.bin"):
            (sd / f).unlink(missing_ok=True)
    # 지도용 tiles: 모든 타일 내용(위 단계 포함) 순서 — segments.json 'tiles' (웹과 합의 2026-12-17)
    tok = False
    tree_p = result / LOD_TREE
    if ok and tree_p.is_file():
        with np.load(tree_p) as tree:
            if int(tree["levels"][0]) == len(order):
                segs, confs = _tile_classes(tree, seg[order], conf[order] if conf is not None else None)
                index, parts, cparts, start = [], [], [], 0
                for uri, (k, lo, hi) in zip(tree["uri"].tolist(), tree["span"].tolist()):
                    index.append([uri, start, hi - lo]); start += hi - lo
                    parts.append(segs[k][lo:hi])
                    if confs[k] is not None:
                        cparts.append(confs[k][lo:hi])
                np.concatenate(parts).tofile(sd / "segments_tiles.bin")
                tiles = dict(data="segments_tiles.bin", order="tile-content", count=start, index=index)
                if conf is not None:
                    np.concatenate(cparts).tofile(sd / "segments_tiles_conf.bin")
                    tiles = dict(data="segments_tiles.bin", confidence="segments_tiles_conf.bin", order="tile-content",
                                 count=start, index=index)
                meta["tiles"] = tiles
                tok = True
    if not tok:
        meta.pop("tiles", None)
        for f in ("segments_tiles.bin", "segments_tiles_conf.bin"):
            (sd / f).unlink(missing_ok=True)
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    _tiles_copy(result, meta, sd)
    return ok


TILES_SEG = ("segments_lod.bin", "segments_lod_conf.bin", "segments_tiles.bin", "segments_tiles_conf.bin")


def _tiles_copy(result: Path, meta: dict, sd: Path | None = None):
    """tiles/ 안에도 분류 묶음(segments.json + lod·tiles 파일) — tiles 폴더만 옮겨도 분류가 따라가게(2026-12-18).
    파일 경로는 그 segments.json 이 있는 폴더 기준: lod·tiles 는 같은 폴더, model.ply 순서판(data)은 '../segments/…'(옛 결과 '../…').
    lod·tiles 가 없으면 tiles/ 안 사본을 지움."""
    tdir = Path(result) / "tiles"
    if not tdir.is_dir():
        return
    if "lod" not in meta and "tiles" not in meta:
        for f in TILES_SEG + ("segments.json",):
            (tdir / f).unlink(missing_ok=True)
        return
    sd = Path(sd or Path(result))
    m = dict(meta)
    for k in ("source", "data", "confidence"):
        if isinstance(m.get(k), str):
            m[k] = os.path.relpath(sd / m[k], tdir).replace(os.sep, "/")
    for f in TILES_SEG:
        if (sd / f).is_file():
            shutil.copyfile(sd / f, tdir / f)
        else:
            (tdir / f).unlink(missing_ok=True)
    (tdir / "segments.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- RAD 쓰기
# RAD = Spark(MIT, © 2025 World Labs) 의 가우시안 파일 형식. 형식 호환을 위해 그 배치를 따름:
#   'RAD0' + 메타 JSON 길이(u32) + 메타 JSON + 8바이트 맞춤, 그 뒤 덩어리(65,536개씩)를 차례로.
#   덩어리 = 'RADC' + 메타 길이 + 메타 JSON + 맞춤 + 본문 길이(u64) + 속성마다 raw deflate 데이터(8바이트 맞춤).
#   속성 값은 차원별로 모아 저장(x 전부 → y 전부 → …).
RAD_MAGIC, RADC_MAGIC, CHUNK = 0x30444152, 0x43444152, 65536
SH_C0 = 0.28209479177387814


def _pad8(n):
    return (8 - (n & 7)) & 7


def _deflate(b: bytes) -> bytes:
    c = zlib.compressobj(6, zlib.DEFLATED, -15)
    return c.compress(b) + c.flush()


def _planar(a: np.ndarray, dtype) -> bytes:
    a = a.reshape(len(a), -1)
    return np.ascontiguousarray(a.T).astype(dtype).tobytes()


def _chunk(get, base: int, count: int, deg: int, sh_max: list[float], lod: bool) -> bytes:
    G = get(base, count)
    props = [("center", "f32", _planar(G["center"], "<f4"), None),
             ("alpha", "f16", _planar(G["alpha"], "<f2"), None),
             ("rgb", "f16", _planar(G["rgb"], "<f2"), None),
             ("scales", "ln_f16", _planar(G["lsc"], "<f2"), None),
             ("orientation", "f16", _planar(G["quat"][:, :3], "<f2"), None)]
    for l in range(deg):
        m = sh_max[l]
        v = np.clip(np.round(G["sh"][l].reshape(count, -1) / m * 127), -127, 127).astype(np.int8)
        props.append((f"sh{l + 1}", "s8", _planar(v, "i1"), (-m, m)))
    if lod:
        props.append(("child_count", "u16", _planar(G["child_count"], "<u2"), None))
        props.append(("child_start", "u32", _planar(G["child_start"], "<u4"), None))
    metas, datas, off = [], [], 0
    for name, enc, raw, mm in props:
        d = _deflate(raw)
        m = dict(offset=off, bytes=len(d), property=name, encoding=enc, compression="gz")
        if mm:
            m["min"], m["max"] = float(mm[0]), float(mm[1])
        metas.append(m); datas.append(d)
        off += len(d) + _pad8(len(d))
    meta = dict(version=1, base=base, count=count, payloadBytes=off, maxSh=deg,
                **({"lodTree": True} if lod else {}), properties=metas)
    mj = json.dumps(meta, separators=(",", ":")).encode()
    parts = [struct.pack("<II", RADC_MAGIC, len(mj)), mj, b"\0" * _pad8(len(mj)), struct.pack("<Q", off)]
    for d in datas:
        parts += [d, b"\0" * _pad8(len(d))]
    return b"".join(parts)


def write_rad(path: Path, n: int, get, deg: int, sh_max: list[float], lod: bool, comment: str | None = None) -> dict:
    """get(시작, 개수) → center(·,3)·alpha·rgb(·,3)·lsc(로그 크기)·quat(x y z w, w ≥ 0)·sh[l](·,2l+3,3)·(lod 면) child_count·child_start."""
    tmp = path.with_suffix(path.suffix + ".part")
    ranges, off = [], 0
    with open(tmp, "wb") as f:                                   # 덩어리를 먼저 쓰고 머리말을 앞에 붙임
        for b in range(0, n, CHUNK):
            c = _chunk(get, b, min(CHUNK, n - b), deg, sh_max, lod)
            f.write(c); ranges.append(dict(offset=off, bytes=len(c))); off += len(c)
    meta = dict(version=1, type="gsplat", count=n, maxSh=deg, **({"lodTree": True} if lod else {}),
                chunkSize=CHUNK, allChunkBytes=off, chunks=ranges, **({"comment": comment} if comment else {}))
    mj = json.dumps(meta, indent=2).encode() + b"\n"
    with open(path, "wb") as f, open(tmp, "rb") as g:
        f.write(struct.pack("<II", RAD_MAGIC, len(mj))); f.write(mj); f.write(b"\0" * _pad8(len(mj)))
        while True:
            buf = g.read(1 << 24)
            if not buf:
                break
            f.write(buf)
    tmp.unlink()
    return dict(count=n, bytes=path.stat().st_size, chunks=len(ranges))


def lod_to_rad(lod: dict, path: Path, to_file_frame=None, comment: str | None = None) -> dict:
    """build_lod 결과 → RAD(단계 트리 포함). 순서: 뿌리(0번) → 위 단계부터 아래 단계(원본) 차례 — 같은 단계는 붙어 있음
    (자식은 늘 바로 아래 단계에 이어 붙은 번호). to_file_frame(pos, rot, sh) → 같은 셋을 파일 좌표로(없으면 그대로)."""
    levels = lod["levels"]
    top = len(levels) - 1
    order = list(range(top, -1, -1))
    sizes = {k: len(levels[k]["pos"]) for k in order}
    start, acc = {}, 0
    for k in order:
        start[k] = acc; acc += sizes[k]
    n = acc
    deg = len(levels[0]["sh"])
    sh_max = [float(max(np.percentile(np.abs(levels[0]["sh"][l][:2_000_000]).reshape(-1), 99.9), 1e-3)) for l in range(deg)]

    def get(base, count):
        pieces = []
        for k in order:
            lo, hi = max(base, start[k]), min(base + count, start[k] + sizes[k])
            if lo >= hi:
                continue
            L, s = levels[k], slice(lo - start[k], hi - start[k])
            m = hi - lo
            cc = L["nchild"][s] if k > 0 else np.zeros(m, np.int64)
            cs = L["child"][s] + start[k - 1] if k > 0 else np.zeros(m, np.int64)
            pieces.append(dict(pos=L["pos"][s], rot=L["rot"][s], lsc=L["lsc"][s], opa=L["opa"][s], dc=L["dc"][s],
                               sh=[b[s] for b in L["sh"]], cc=cc, cs=cs))
        cat = lambda key: np.concatenate([p[key] for p in pieces])
        pos, rot = cat("pos"), cat("rot").astype(np.float64)
        sh = [np.concatenate([p["sh"][l] for p in pieces]) for l in range(deg)]
        if to_file_frame is not None:
            pos, rot, sh = to_file_frame(pos, rot, sh)
        rot = rot / np.linalg.norm(rot, axis=1, keepdims=True)
        rot = rot * np.where(rot[:, 3:4] < 0, -1, 1)
        return dict(center=pos, alpha=cat("opa"), rgb=0.5 + cat("dc") * SH_C0, lsc=cat("lsc"), quat=rot, sh=sh,
                    child_count=cat("cc"), child_start=cat("cs"))
    return write_rad(path, n, get, deg, sh_max, True, comment)
