"""COLMAP 바이너리 모델(images.bin / points3D.bin) 읽고 쓰기 — 외부 패키지 없이 numpy 만 사용."""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np


def qvec2rotmat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
        [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
        [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def rotmat2qvec(R):
    m = R
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def read_images(path: Path):
    """→ list of dict(id, q, t, cam, name, raw_points) ; raw_points = 2D 관측 바이트(그대로 다시 씀)."""
    out = []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            iid, = struct.unpack("<I", f.read(4))
            q = np.array(struct.unpack("<4d", f.read(32)))
            t = np.array(struct.unpack("<3d", f.read(24)))
            cam, = struct.unpack("<I", f.read(4))
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            np2, = struct.unpack("<Q", f.read(8))
            raw = f.read(np2 * 24)
            out.append(dict(id=iid, q=q, t=t, cam=cam, name=name.decode(), np2=np2, raw=raw))
    return out


def write_images(path: Path, imgs):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(imgs)))
        for im in imgs:
            f.write(struct.pack("<I", im["id"]))
            f.write(struct.pack("<4d", *im["q"]))
            f.write(struct.pack("<3d", *im["t"]))
            f.write(struct.pack("<I", im["cam"]))
            f.write(im["name"].encode() + b"\0")
            f.write(struct.pack("<Q", im["np2"]))
            f.write(im["raw"])


def read_points(path: Path):
    """→ (ids, xyz, rgb, err, raw_tracks) — raw_tracks 는 다시 쓸 때 그대로."""
    ids, xyz, rgb, err, tracks = [], [], [], [], []
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            pid, = struct.unpack("<Q", f.read(8))
            p = struct.unpack("<3d", f.read(24))
            c = struct.unpack("<3B", f.read(3))
            e, = struct.unpack("<d", f.read(8))
            tl, = struct.unpack("<Q", f.read(8))
            tr = f.read(tl * 8)
            ids.append(pid); xyz.append(p); rgb.append(c); err.append(e); tracks.append((tl, tr))
    return ids, np.array(xyz), rgb, err, tracks


def write_points(path: Path, ids, xyz, rgb, err, tracks):
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(ids)))
        for pid, p, c, e, (tl, tr) in zip(ids, xyz, rgb, err, tracks):
            f.write(struct.pack("<Q", pid))
            f.write(struct.pack("<3d", *p))
            f.write(struct.pack("<3B", *c))
            f.write(struct.pack("<d", e))
            f.write(struct.pack("<Q", tl))
            f.write(tr)


def camera_centers(imgs):
    """월드 좌표의 카메라 중심과 회전(world→cam)."""
    C, R = [], []
    for im in imgs:
        r = qvec2rotmat(im["q"])
        C.append(-r.T @ im["t"]); R.append(r)
    return np.array(C), np.array(R)


def transform_model(src: Path, dst: Path, s: float, Rw: np.ndarray, tw: np.ndarray):
    """월드 좌표를 x' = s·Rw·x + tw 로 바꾼 모델을 dst 에 씀 (cameras/rigs/frames 는 복사)."""
    import shutil
    dst.mkdir(parents=True, exist_ok=True)
    for fn in src.iterdir():
        if fn.name not in ("images.bin", "points3D.bin"):
            shutil.copy(fn, dst / fn.name)
    imgs = read_images(src / "images.bin")
    for im in imgs:
        r = qvec2rotmat(im["q"])
        c = -r.T @ im["t"]
        r2 = r @ Rw.T
        c2 = s * Rw @ c + tw
        im["q"] = rotmat2qvec(r2)
        im["t"] = -r2 @ c2
    write_images(dst / "images.bin", imgs)
    ids, xyz, rgb, err, tracks = read_points(src / "points3D.bin")
    write_points(dst / "points3D.bin", ids, (s * (Rw @ xyz.T)).T + tw, rgb, err, tracks)
