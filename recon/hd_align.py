"""
COLMAP 결과의 방향 · 크기 · 위치 맞춤

COLMAP 은 '하늘이 어느 쪽인지' 모르고 첫 카메라 방향을 기준으로 좌표를 잡기 때문에
카메라를 기울여 찍으면 모델 전체가 그만큼 기울어진다. 여기서 그 기울기를 바로잡는다.

  1) 사진에 GPS 가 있으면 (3장 이상, 서로 몇 m 이상 떨어짐)
       카메라 중심 ↔ GPS(위도·경도 + 이륙 기준 높이) 를 닮음 변환으로 맞춤
       → 동·북·위(ENU) 방향, 실제 크기(m), 지도 위치(기준점 위도·경도)
  2) GPS 가 없으면
       카메라 좌우 축(이미지 x)은 거의 늘 수평이라는 점으로 '위' 방향을 구함 (크기·북쪽은 모름)

출력 좌표계 (H-Space 기본 PLY 규칙 = COLMAP/Inria 관례, '위' = -Y)
       x = 동,  y = 아래(-위),  z = 북         (GPS 없으면 동·북 대신 임의 수평 방향)
georef.json 에 기준점 위도·경도와 지면 높이(이 좌표계 y)를 남겨 H-Spatial 이 지도에 붙인다.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from hd_colmap import camera_centers, read_images, read_points
from hd_i18n import tr

A_WGS = 6378137.0
E2 = 6.69437999014e-3

# ENU(x=동, y=북, z=위) → 출력(x=동, y=-위, z=북)
ENU2OUT = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)


def read_gps(photo: Path):
    """DJI XMP(드론) 또는 EXIF GPS → (위도, 경도, 높이, 높이 종류) / 없으면 None."""
    b = photo.read_bytes()[:256 * 1024]
    if b[4:8] == b"ftyp":                       # HEIC 는 XMP 가 파일 뒤쪽에 있을 수 있음
        try:
            from PIL import Image
            with Image.open(photo) as im:
                b = im.info.get("xmp") or b""
        except Exception:
            b = b""
    def x(tag):
        m = re.search(rb'drone-dji:' + tag + rb'="([-+0-9.]+)"', b)
        return float(m.group(1)) if m else None
    lat, lon = x(b"GpsLatitude"), x(b"GpsLongitude") or x(b"GpsLongtitude")
    if lat is not None and lon is not None and (lat or lon):
        rel = x(b"RelativeAltitude")
        if rel is not None:
            return lat, lon, rel, "relative"
        return lat, lon, x(b"AbsoluteAltitude") or 0.0, "absolute"
    try:  # 일반 카메라 EXIF
        from PIL import Image
        ex = Image.open(photo).getexif().get_ifd(0x8825)
        if not ex:
            return None
        dms = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        la = dms(ex[2]) * (-1 if ex.get(1) == "S" else 1)
        lo = dms(ex[4]) * (-1 if ex.get(3) == "W" else 1)
        ref = ex.get(5, 0)                       # 높이 기준: 0 해발 위 · 1 해발 아래 (Pillow 는 b'\x01' 처럼 바이트로 돌려줌)
        ref = ref[0] if isinstance(ref, (bytes, bytearray)) and ref else ref
        al = float(ex.get(6, 0)) * (-1 if ref == 1 else 1)
        return la, lo, al, "absolute"
    except Exception:
        return None


def geo2ecef(lat, lon, h):
    la, lo = np.radians(lat), np.radians(lon)
    n = A_WGS / np.sqrt(1 - E2 * np.sin(la) ** 2)
    return np.array([(n + h) * np.cos(la) * np.cos(lo), (n + h) * np.cos(la) * np.sin(lo), (n * (1 - E2) + h) * np.sin(la)])


def ecef2enu_mat(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.array([[-np.sin(lo), np.cos(lo), 0],
                     [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
                     [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]])


def umeyama(src, dst):
    """dst ≈ s·R·src + t (닮음 변환)."""
    ms, md = src.mean(0), dst.mean(0)
    a, b = src - ms, dst - md
    U, D, Vt = np.linalg.svd(b.T @ a / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / (a ** 2).sum(1).mean()
    return s, R, md - s * R @ ms


def robust_umeyama(src, dst, iters=5):
    keep = np.ones(len(src), bool)
    for _ in range(iters):
        s, R, t = umeyama(src[keep], dst[keep])
        r = np.linalg.norm((s * (R @ src.T)).T + t - dst, axis=1)
        thr = max(3 * np.median(r[keep]), 0.5)
        nk = r < thr
        if nk.sum() < 3 or (nk == keep).all():
            break
        keep = nk
    return s, R, t, r, keep


def robust_level_fit(src, dst, up, iters=5):
    """'위'(up, src 좌표)를 아는 경우: 먼저 수평을 맞추고 수평 회전·크기·위치만 맞춤 (dst = ENU).
    GPS 높이 오차나 한 줄로 이어진 경로 때문에 모델이 옆으로 기우는 것을 막음."""
    L = rot_a_to_b(np.asarray(up, float), np.array([0, 0, 1.0]))
    a = (L @ src.T).T
    keep = np.ones(len(src), bool)
    for _ in range(iters):
        za = a[keep, 0] + 1j * a[keep, 1]; zb = dst[keep, 0] + 1j * dst[keep, 1]
        za0, zb0 = za - za.mean(), zb - zb.mean()
        k = np.sum(np.conj(za0) * zb0) / max(np.sum(np.abs(za0) ** 2), 1e-12)
        sc, th = abs(k), np.angle(k)
        Rz = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1.0]])
        R = Rz @ L
        p = sc * (R @ src.T).T
        t = np.zeros(3)
        t[:2] = np.mean(dst[keep, :2] - p[keep, :2], axis=0)
        t[2] = np.median(dst[keep, 2] - p[keep, 2])
        r = np.linalg.norm(p + t - dst, axis=1)
        thr = max(3 * np.median(r[keep]), 0.5)
        nk = r < thr
        if nk.sum() < 3 or (nk == keep).all():
            break
        keep = nk
    return sc, R, t, r, keep


def gravity_up(Rcw):
    """카메라 x축(월드)들에 가장 수직인 방향 = 위. 부호는 카메라 -y(이미지 위쪽) 평균과 맞춤."""
    xs = Rcw[:, 0, :]          # world→cam 의 첫 행 = 카메라 x축의 월드 방향
    ys = Rcw[:, 1, :]          # 카메라 y축(이미지 아래쪽)
    _, _, Vt = np.linalg.svd(xs)
    up = Vt[-1]
    if np.dot(up, -ys.mean(0)) < 0:
        up = -up
    return up / np.linalg.norm(up)


def rot_a_to_b(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), np.dot(a, b)
    if c < -0.999999:
        p = np.array([1, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1, 0])
        v = np.cross(a, p); v /= np.linalg.norm(v)
        return 2 * np.outer(v, v) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def solve(sparse: Path, photos: Path | None, log=print, up=None):
    """→ dict(s, R, t, mode, georef) : x_out = s·R·x_colmap + t
    up: 다른 방법(360 원본의 기울기 센서 등)으로 이미 아는 COLMAP 좌표의 '위' 방향 — 있으면 수평은 이것으로 맞춤."""
    imgs = read_images(sparse / "images.bin")
    C, Rcw = camera_centers(imgs)
    names = [im["name"] for im in imgs]
    _, P, _, _, _ = read_points(sparse / "points3D.bin")

    gps = []
    if photos:
        for i, n in enumerate(names):
            f = photos / n
            if not f.exists():                      # 360 원본 어안을 펼친 사진: fish/f0/l0/v3/x.jpg → fish/f0/l0/x.jpg
                f = photos / re.sub(r"/v\d+/([^/]+)$", r"/\1", n)
            if not f.exists():
                hits = list(photos.glob(Path(n).stem + ".*"))
                f = hits[0] if hits else f
            g = read_gps(f) if f.exists() else None
            if g:
                gps.append((i, *g))
    res = None
    if len(gps) >= 3:
        lat0 = float(np.mean([g[1] for g in gps])); lon0 = float(np.mean([g[2] for g in gps]))
        M = ecef2enu_mat(lat0, lon0); o = geo2ecef(lat0, lon0, 0)
        idx = np.array([g[0] for g in gps])
        enu = np.array([M @ (geo2ecef(g[1], g[2], 0) - o) for g in gps])
        enu[:, 2] = [g[3] for g in gps]  # 높이는 기록값 그대로 (이륙 기준이면 이륙 지면 = 0)
        spread = np.ptp(enu[:, :2], axis=0).max()
        if spread > 5:
            if up is not None:
                s, R, t, r, keep = robust_level_fit(C[idx], enu, up)
                log(tr(f"[맞춤] 수평은 기울기 센서로, 방향·크기·위치는 GPS {len(gps)}장 중 {keep.sum()}장으로 — "
                       f"남은 오차 중앙값 {np.median(r[keep]):.2f} m, 축척 {s:.4f}",
                       f"[align] level from the motion sensor, heading/scale/position from {keep.sum()} of {len(gps)} GPS images — "
                       f"median error {np.median(r[keep]):.2f} m, scale {s:.4f}"))
            else:
                s, R, t, r, keep = robust_umeyama(C[idx], enu)
                log(tr(f"[맞춤] GPS {len(gps)}장 중 {keep.sum()}장 사용, 남은 오차 중앙값 {np.median(r[keep]):.2f} m, 축척 {s:.4f}", f"[align] {keep.sum()} of {len(gps)} GPS images used, median error {np.median(r[keep]):.2f} m, scale {s:.4f}"))
            Rout = ENU2OUT @ R
            res = dict(s=s, R=Rout, t=ENU2OUT @ t, mode="gps",
                       georef=dict(lat=lat0, lon=lon0, heightRef=gps[0][4],
                                   gpsCount=int(keep.sum()), residualMedianM=float(np.median(r[keep]))))
        else:
            log(tr(f"[맞춤] GPS 가 있지만 촬영 범위가 {spread:.1f} m 로 좁아 방향만 맞춥니다", f"[align] GPS present but the capture area is only {spread:.1f} m wide — levelling only"))
    if res is None:
        known = up is not None
        up = np.asarray(up, float) / np.linalg.norm(up) if known else gravity_up(Rcw)
        Rup = rot_a_to_b(up, np.array([0, -1.0, 0]))  # 위 → -Y
        c0 = C.mean(0)
        res = dict(s=1.0, R=Rup, t=-Rup @ c0, mode="gravity", georef=None)
        tilt = np.degrees(np.arccos(np.clip(-up[1], -1, 1)))
        log(tr(f"[맞춤] GPS 없음 — {'기울기 센서로' if known else '카메라 수평 축으로'} 위 방향 계산 (원래 모델이 {tilt:.1f}° 기울어져 있었음)",
               f"[align] no GPS — 'up' from {'the motion sensor' if known else 'the cameras’ horizontal axes'} (the model was tilted {tilt:.1f}°)"))

    # 지면 높이: 출력 좌표계에서 점들의 아래쪽(+y) 5% 지점 (가운데 반경 안)
    Po = (res["s"] * (res["R"] @ P.T)).T + res["t"]
    Co = (res["s"] * (res["R"] @ C.T)).T + res["t"]
    cen = np.median(Co, axis=0)
    rad = np.linalg.norm(Po[:, [0, 2]] - cen[[0, 2]], axis=1)
    near = Po[rad < np.percentile(rad, 50)]
    ground_y = float(np.percentile(near[:, 1], 95))   # y 는 아래가 + → 큰 값이 지면 쪽
    res["groundY"] = ground_y
    res["camHeightAboveGround"] = float(ground_y - np.median(Co[:, 1]))
    # 잡티 정리 범위: 카메라가 다닌 수평 범위 + 여유, 높이는 가장 높은 카메라 + 여유까지
    #   (하늘·먼 배경을 학습하며 생긴 큰 가우시안이 화면을 뿌옇게 만들기 때문)
    hc = np.median(Co[:, [0, 2]], axis=0)
    hr = float(np.percentile(np.linalg.norm(Co[:, [0, 2]] - hc, axis=1), 98))
    span = max(hr, res["camHeightAboveGround"], 1e-6)
    res["crop"] = dict(centerXZ=hc.tolist(), radius=hr + 0.6 * span, radiusCam=hr, topY=float(Co[:, 1].min() - 0.15 * span))
    return res


def save_transform(res, path: Path):
    j = dict(format="harangdrone.align/1", convention="x=east,y=down,z=north (H-Space PLY default: rotate X 180)",
             mode=res["mode"], scale=res["s"], rotation=res["R"].tolist(), translation=list(map(float, res["t"])),
             groundY=res["groundY"], camHeightAboveGround=res["camHeightAboveGround"], crop=res.get("crop"),
             georef=res["georef"])
    path.write_text(json.dumps(j, ensure_ascii=False, indent=1), encoding="utf-8")
    return j


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="COLMAP 모델 방향·크기·위치 맞춤 값 계산")
    ap.add_argument("sparse", type=Path, help="COLMAP sparse/0 폴더")
    ap.add_argument("--photos", type=Path, help="GPS 가 든 원본 사진 폴더")
    ap.add_argument("--out", type=Path, default=Path("align.json"))
    a = ap.parse_args()
    r = solve(a.sparse, a.photos)
    print(json.dumps(save_transform(r, a.out), ensure_ascii=False, indent=1))
