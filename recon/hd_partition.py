"""
큰 장면 나눠 학습 — 한 번의 학습에 들어가는 가우시안 수는 그래픽 메모리로 묶이므로, 장면을 바닥 평면에서 칸으로 나눠
칸마다 따로 학습하고 각자 맡은 칸 안쪽만 남겨 합침(칸 수만큼 상한이 늘어남).

  나누기:  COLMAP 점(3장 이상에서 본 것)을 위 방향(카메라로 구한 중력 방향)에 수직인 평면에 놓고,
           점 개수 가운데에서 긴 축을 번갈아 둘씩 나눔(칸마다 점 수가 비슷).
  칸 범위: 맡은 칸(core) + 둘레 여유(margin, 칸 크기 비율) = 학습 범위. 바깥쪽 끝 칸은 바깥으로 끝없음.
  사진:    학습 범위 안 점을 일정 비율 이상 본 사진, 또는 카메라 중심이 학습 범위 안인 사진.
  합치기:  칸마다 결과 PLY 에서 가우시안 중심이 맡은 칸 안인 것만 남겨 이어 붙임(같은 COLMAP 좌표라 그대로).
"""
from __future__ import annotations

import json
import os
import shutil
import struct
from pathlib import Path

import numpy as np

from hd_align import gravity_up
from hd_colmap import qvec2rotmat, read_images, read_points, write_images, write_points
from hd_ply import read_ply, write_ply


def _frame(sparse: Path):
    imgs = read_images(sparse / "images.bin")
    Rcw = np.array([qvec2rotmat(im["q"]) for im in imgs])
    C = np.array([-R.T @ im["t"] for R, im in zip(Rcw, imgs)])
    up = gravity_up(Rcw)
    a = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0]); a /= np.linalg.norm(a)
    b = np.cross(up, a)
    return imgs, C, np.stack([a, b]), up        # 평면 좌표 = P @ basis.T


def _obs_ids(im) -> np.ndarray:
    """사진의 2D 관측이 가리키는 3D 점 번호(없으면 -1) — 24바이트(x, y, id)."""
    if not im["np2"]:
        return np.zeros(0, np.int64)
    return np.frombuffer(im["raw"], dtype=[("x", "<f8"), ("y", "<f8"), ("id", "<i8")])["id"]


def plan(sparse: Path, cells: int, margin: float = 0.15, min_share: float = 0.25, log=print) -> dict:
    """칸 나누기 계획 → dict(basis, cells=[dict(lo, hi, tlo, thi, images=[이름…], points=n)])."""
    imgs, C, basis, up = _frame(sparse)
    ids, xyz, _, _, tracks = read_points(sparse / "points3D.bin")
    ids = np.array(ids, np.int64)
    tl = np.array([t[0] for t in tracks])
    keep = tl >= 3
    P2 = xyz @ basis.T
    p = P2[keep]
    # 균형 이진 나누기(칸 수가 2의 거듭제곱이 아니면 개수 비율로)
    boxes = [(np.full(2, -np.inf), np.full(2, np.inf), np.arange(len(p)), cells)]
    out = []
    while boxes:
        lo, hi, idx, k = boxes.pop()
        if k == 1:
            out.append((lo, hi, idx)); continue
        q = p[idx]
        ext = np.percentile(q, 98, axis=0) - np.percentile(q, 2, axis=0)
        ax = int(np.argmax(ext))
        k1 = k // 2
        cut = float(np.quantile(q[:, ax], k1 / k))
        m = q[:, ax] < cut
        hi1, lo2 = hi.copy(), lo.copy()
        hi1[ax] = cut; lo2[ax] = cut
        boxes += [(lo2, hi, idx[~m], k - k1), (lo, hi1, idx[m], k1)]
    # 학습 범위·사진 고르기
    pid2row = {int(i): r for r, i in enumerate(ids)}
    obs = [_obs_ids(im) for im in imgs]
    cam2 = C @ basis.T
    res = []
    for lo, hi, idx in out:
        q = p[idx]
        qlo, qhi = np.percentile(q, 1, axis=0), np.percentile(q, 99, axis=0)
        size = np.maximum(qhi - qlo, 1e-6)
        tlo = np.where(np.isinf(lo), -np.inf, lo - margin * size)
        thi = np.where(np.isinf(hi), np.inf, hi + margin * size)
        inside = np.all((P2 >= tlo) & (P2 < thi), axis=1)
        names = []
        for im, o, c in zip(imgs, obs, cam2):
            o = o[o >= 0]
            rows = np.array([pid2row[int(i)] for i in o if int(i) in pid2row], np.int64)
            share = inside[rows].mean() if len(rows) else 0.0
            if share >= min_share or np.all((c >= tlo) & (c < thi)):
                names.append(im["name"])
        res.append(dict(lo=lo.tolist(), hi=hi.tolist(), tlo=tlo.tolist(), thi=thi.tolist(),
                        images=names, points=int(inside.sum())))
        log(f"   칸 {len(res)}: 사진 {len(names)}장, 점 {int(inside.sum()):,}개")
    return dict(basis=basis.tolist(), up=up.tolist(), cells=res)


def make_subset(ds: Path, cell: dict, basis, dst: Path):
    """학습용 폴더(ds: images/ + sparse/0) → 칸 하나의 폴더(사진은 링크, sparse 는 고른 사진·범위 안 점만)."""
    if dst.exists():
        shutil.rmtree(dst)
    s_in, s_out = ds / "sparse" / "0", dst / "sparse" / "0"
    s_out.mkdir(parents=True)
    shutil.copy2(s_in / "cameras.bin", s_out / "cameras.bin")
    keep = set(cell["images"])
    imgs = [im for im in read_images(s_in / "images.bin") if im["name"] in keep]
    write_images(s_out / "images.bin", imgs)
    ids, xyz, rgb, err, tracks = read_points(s_in / "points3D.bin")
    P2 = xyz @ np.array(basis).T
    m = np.all((P2 >= np.array(cell["tlo"])) & (P2 < np.array(cell["thi"])), axis=1)
    sel = np.nonzero(m)[0]
    write_points(s_out / "points3D.bin", [ids[i] for i in sel], xyz[sel], [rgb[i] for i in sel], [err[i] for i in sel],
                 [tracks[i] for i in sel])
    for im in imgs:                                       # 사진은 복사하지 않고 링크(윈도는 링크 권한이 없으면 복사)
        src, d = ds / "images" / im["name"], dst / "images" / im["name"]
        d.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.symlink(src.resolve(), d)
        except OSError:
            shutil.copy2(src, d)
    return len(imgs), len(sel)


def merge(plys: list[Path], plan_: dict, dst: Path, log=print) -> int:
    """칸마다 결과 PLY → 맡은 칸 안 가우시안만 남겨 하나로."""
    basis = np.array(plan_["basis"])
    props0, parts, total = None, [], 0
    for ply, cell in zip(plys, plan_["cells"]):
        props, D, _ = read_ply(ply)
        if props0 is None:
            props0 = props
        elif props != props0:
            raise RuntimeError(f"칸마다 PLY 속성이 다릅니다: {ply}")
        ix = {p: i for i, p in enumerate(props)}
        P2 = D[:, [ix["x"], ix["y"], ix["z"]]].astype(np.float64) @ basis.T
        m = np.all((P2 >= np.array(cell["lo"])) & (P2 < np.array(cell["hi"])), axis=1)
        parts.append(D[m]); total += int(m.sum())
        log(f"   칸 {len(parts)} 결과: {len(D):,} → 맡은 칸 {int(m.sum()):,}")
    write_ply(dst, props0, np.concatenate(parts), comments=[f"comment merged from {len(plys)} partitions by H-Spatial Studio"])
    return total
