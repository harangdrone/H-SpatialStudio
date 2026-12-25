"""
360 원본 영상의 기울기 센서로 '위' 방향 찾기 — 카메라 종류(렌즈가 앞뒤·위아래 어느 쪽을 보든)와 상관없이 수평을 맞추기 위함.

  Insta360 .insv : 파일 끝 기록 묶음의 자이로·가속도(원시 정수, 약 1 kHz). 정지·저속에서 가속도 방향 = 위.
  DJI .OSV       : 영상 기록 트랙(djmd)마다 카메라가 계산한 자세(쿼터니언, 북·동·아래 기준) → 기체 좌표의 위.

센서 축과 렌즈 축 사이 회전은 카메라마다 다르고 공개돼 있지 않으므로, 위치 계산(COLMAP) 결과의 '사진 사이 회전'과
센서의 같은 구간 회전을 비교해 직접 구함(손-눈 보정, 회전축 맞춤). 그래서 새 기종도 별도 표 없이 동작.
기록 형식은 telemetry-parser(Apache-2.0, AdrianEddy)의 설명을 참고해 새로 작성.
"""
from __future__ import annotations

import math
import re
import struct
from pathlib import Path

import numpy as np


def tr(ko: str, en: str) -> str:
    """화면에 보일 문장 — 한글판·영문판 (recon/hd_i18n)."""
    from hd_i18n import tr as _tr
    return _tr(ko, en)

INSV_MAGIC = b"8db42d694ccc418790edff439fe026bf"


# ---------------------------------------------------------------- 회전 도구
def quat2mat(w, x, y, z):
    n = math.sqrt(w * w + x * x + y * y + z * z) or 1.0
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def expmap(v):
    th = float(np.linalg.norm(v))
    if th < 1e-12:
        return np.eye(3)
    k = v / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def rot_axis(R):
    """회전 행렬 → (단위 회전축, 각도 rad)."""
    a = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = np.linalg.norm(a)
    ang = math.atan2(s / 2, (np.trace(R) - 1) / 2)
    return (a / s if s > 1e-9 else np.zeros(3)), ang


def rot_a_to_b(a, b):
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if c < -0.999999:
        p = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        v = np.cross(a, p); v /= np.linalg.norm(v)
        return 2 * np.outer(v, v) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


# ---------------------------------------------------------------- Insta360
def _insv_records(f):
    f.seek(0, 2); n = f.tell()
    if n < 120:
        return None
    f.seek(n - 32)
    if f.read(32) != INSV_MAGIC:
        return None
    f.seek(n - 40); tot = struct.unpack("<I", f.read(4))[0]
    if not 78 < tot <= n:
        return None
    start = n - tot
    f.seek(n - 78); fmt, rid = f.read(1)[0], f.read(1)[0]; size = struct.unpack("<I", f.read(4))[0]
    recs = {}
    if rid == 0 and 78 + size <= tot:            # 목차가 있는 형식(X4·X5·Antigravity A1 등)
        f.seek(n - 78 - size); t = f.read(size)
        for i in range(0, len(t) - 9, 10):
            r, fm, sz, off = struct.unpack_from("<BBII", t, i)
            if r and off + sz <= tot:
                recs[r] = (start + off, sz, fm)
    else:                                        # 예전 형식: 끝에서부터 '형식·번호·크기' 꼬리표를 따라감
        off = 78
        while off < tot:
            f.seek(n - off); fm, r = f.read(1)[0], f.read(1)[0]; sz = struct.unpack("<I", f.read(4))[0]
            if off + sz > tot:
                break
            recs[r] = (n - off - sz, sz, fm)
            off += sz + 6
    return recs


def read_insv_imu(path: Path):
    """→ dict(t 초(영상 첫 화면 기준), gyro rad/s(크기는 기종별 범위 가정 — 나중에 맞춤), acc 방향) 또는 None."""
    import media
    with open(path, "rb") as f:
        recs = _insv_records(f)
        if not recs or 3 not in recs:
            return None
        meta = {}
        if 1 in recs:
            off, sz, _ = recs[1]; f.seek(off); b = f.read(sz)
            try:
                meta = media._pb(b, 0, len(b), "", {}, 0)
            except Exception:  # noqa: BLE001
                meta = {}
        off, sz, _ = recs[3]; f.seek(off); b = f.read(sz)
    raw = bool(meta.get(".62")) or (sz % 20 == 0 and sz % 56 != 0)
    if raw:
        a = np.frombuffer(b[: sz // 20 * 20], dtype=np.dtype([("t", "<u8"), ("v", "<u2", 6)]))
        v = a["v"].astype(np.float64) - 32768.0
        acc, gyro = v[:, :3], np.radians(v[:, 3:] / 16.384)          # 기본 범위 ±2000°/s 가정(크기는 아래에서 다시 맞춤)
        ts = a["t"].astype(np.float64)
        fft = float(meta.get(".24") or 0)
        t = (ts - fft) / 1e6 - float(meta.get(".28") or 0) / 1000
    else:
        a = np.frombuffer(b[: sz // 56 * 56], dtype=np.dtype([("t", "<u8"), ("acc", "<f8", 3), ("gyr", "<f8", 3)]))
        acc, gyro = a["acc"].astype(np.float64), a["gyr"].astype(np.float64)
        ts = a["t"].astype(np.float64)
        t = (ts - ts[0]) / 1000.0                                      # ms
        fft = meta.get(".24")
        if fft:
            t = (ts - float(fft) / 1000) / 1000.0
    ok = np.isfinite(t) & np.all(np.isfinite(acc), 1) & np.all(np.isfinite(gyro), 1)
    if ok.sum() < 100:
        return None
    t, acc, gyro = t[ok], acc[ok], gyro[ok]
    o = np.argsort(t, kind="stable")
    return dict(kind="gyro", t=t[o], acc=acc[o], gyro=gyro[o])


# ---------------------------------------------------------------- DJI
def read_osv_attitude(path: Path):
    """DJI 360 영상 기록 트랙의 프레임별 자세(.3.3.2.1.3 = 쿼터니언 w,x,y,z) → dict(t, R(기체→북동아래 또는 반대, 아래에서 판별))."""
    import media
    with open(path, "rb") as f:
        moov = media._find_moov(f)
        if not moov:
            return None
        traks = [t for t in (media._trak(moov, x) for x in media._boxes(moov, 8, len(moov)) if x[0] == "trak") if t]
        meta = next((t for t in traks if t["format"] == "djmd"), None)
        if not meta or meta["n"] < 10:
            return None
        ts, Rs = [], []
        P = ".3.3.2.1.3"
        for si in range(meta["n"]):
            f.seek(meta["offsets"][si]); b = f.read(meta["sizes"][si])
            try:
                o = media._pb(b, 0, len(b), "", {}, 0)
            except Exception:  # noqa: BLE001
                continue
            q = [o.get(P + s) for s in (".1", ".2", ".3", ".4")]
            if all(isinstance(x, float) and math.isfinite(x) for x in q) and sum(x * x for x in q) > 0.5:
                ts.append(meta["times"][si]); Rs.append(quat2mat(*q))
    if len(ts) < 10:
        return None
    return dict(kind="atti", t=np.array(ts), R=np.array(Rs))


def read_imu(path: Path):
    try:
        s = path.suffix.lower()
        if s == ".insv":
            return read_insv_imu(path)
        if s == ".osv":
            return read_osv_attitude(path)
    except Exception:  # noqa: BLE001
        return None
    return None


# ---------------------------------------------------------------- 센서 → 기체 자세 B(t)(세상→기체)와 기체 좌표의 위 a(t)
class Body:
    def __init__(self, imu, scale=1.0, inv=False):
        self.imu, self.scale, self.inv = imu, scale, inv
        if imu["kind"] == "gyro":
            t, g = imu["t"], imu["gyro"] * scale
            dt = np.diff(t, prepend=t[0])
            dt = np.clip(dt, 0, 0.05)
            W = np.empty((len(t), 3, 3)); W[0] = np.eye(3)
            for i in range(1, len(t)):
                W[i] = W[i - 1] @ expmap(0.5 * (g[i] + g[i - 1]) * dt[i])
            self.W = W                                   # 기체→(처음 기체 기준) 세상
            # 가속도는 움직임이 섞이므로 앞뒤 0.5초 평균 방향
            acc = imu["acc"]; c = np.vstack([np.zeros(3), np.cumsum(acc, 0)])
            lo = np.searchsorted(t, t - 0.5); hi = np.searchsorted(t, t + 0.5)
            m = (c[hi] - c[lo]) / np.maximum(hi - lo, 1)[:, None]
            self.up = m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
        else:
            self.W = np.transpose(imu["R"], (0, 2, 1)) if inv else imu["R"]     # 기체→세상(북동아래)
            self.up = np.einsum("nji,j->ni", self.W, np.array([0, 0, -1.0]))    # 기체 좌표의 위 = Wᵀ·(위)

    def at(self, t):
        """→ (B = 세상→기체, a = 기체 좌표의 위) 가장 가까운 기록."""
        tt = self.imu["t"]
        i = int(np.clip(np.searchsorted(tt, t), 1, len(tt) - 1))
        if t - tt[i - 1] < tt[i] - t:
            i -= 1
        return self.W[i].T, self.up[i]

    def span(self):
        return self.imu["t"][0], self.imu["t"][-1]


def _handeye(P, Q):
    """회전축 쌍 P(센서) → Q(렌즈): Q ≈ X P 인 회전 X. 거의 한 축으로만 돌면 그 축만 맞춘 최소 회전."""
    sv = np.linalg.svd(P, compute_uv=False) / math.sqrt(len(P))
    if sv[1] < 0.08:
        X = rot_a_to_b(P.mean(0), Q.mean(0))
        res = np.degrees(np.arccos(np.clip(np.sum((P @ X.T) * Q, 1), -1, 1)))
        return X, float(np.median(res)), True
    idx = np.arange(len(P))
    for _ in range(3):
        U, _, Vt = np.linalg.svd(P[idx].T @ Q[idx])
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        X = Vt.T @ D @ U.T
        res = np.degrees(np.arccos(np.clip(np.sum((P @ X.T) * Q, 1), -1, 1)))
        idx = np.where(res <= max(3.0, 2.5 * np.median(res)))[0]
        if len(idx) < 6:
            break
    return X, float(np.median(res)), False


def _fit(frames, body, max_pairs=600):
    """frames: [(t, Rcw 렌즈0)] → dict(X, he 잔차°, n) 또는 None."""
    pairs = []
    n = len(frames)
    for i in range(n):
        for j in range(i + 1, min(n, i + 8)):
            Ra = frames[j][1] @ frames[i][1].T
            pa, aa = rot_axis(Ra)
            if aa < math.radians(6):
                continue
            Bi, _ = body.at(frames[i][0]); Bj, _ = body.at(frames[j][0])
            pb, ab = rot_axis(Bj @ Bi.T)
            if ab < math.radians(2):
                continue
            pairs.append((pb, pa, aa, ab))
    if len(pairs) < 6:
        return None
    pairs = pairs[:: max(1, len(pairs) // max_pairs)]
    P = np.array([p[0] for p in pairs]); Q = np.array([p[1] for p in pairs])
    X, he, single = _handeye(P, Q)
    ratio = float(np.median([p[3] / p[2] for p in pairs]))       # 센서 각도 / 사진 각도
    return dict(X=X, he=he, n=len(pairs), single=single, ratio=ratio)


def _angle_cost(frames, body, dt):
    """사진 사이 회전 각도와 센서 회전 각도의 차이(축 맞춤 전, 시각 어긋남 찾기용)."""
    errs, ra = [], []
    for i in range(len(frames) - 1):
        for j in (i + 1, i + 2):
            if j >= len(frames):
                continue
            _, aa = rot_axis(frames[j][1] @ frames[i][1].T)
            if aa < math.radians(3):
                continue
            Bi, _ = body.at(frames[i][0] + dt); Bj, _ = body.at(frames[j][0] + dt)
            _, ab = rot_axis(Bj @ Bi.T)
            errs.append((aa, ab))
    if len(errs) < 5:
        return None, None
    e = np.array(errs)
    s = float(np.median(e[:, 0] / np.maximum(e[:, 1], 1e-6)))       # 센서 각도 크기 보정 배율
    return float(np.median(np.abs(e[:, 1] * s - e[:, 0]))), s


def up_from_imu(model_dir: Path, raw_paths: list, log=print):
    """리그로 계산된 COLMAP 모델(렌즈0 사진 이름: fish/f<k>/l0/<이름>_<ms>.jpg)과 360 원본의 센서로
    COLMAP 세상 좌표의 '위' 단위 벡터. 정할 수 없으면 None."""
    from hd_colmap import qvec2rotmat, read_images
    imgs = read_images(Path(model_dir) / "images.bin")
    per = {}
    for im in imgs:
        m = re.match(r"fish/(?:f(\d+)/)?l0/(?:v0/)?[^/]*_(\d+)\.jpg$", im["name"])
        if m:
            per.setdefault(int(m.group(1) or 0), []).append((int(m.group(2)) / 1000.0, qvec2rotmat(im["q"])))
    ups, weights = [], []
    for k, frames in sorted(per.items()):
        if k >= len(raw_paths) or len(frames) < 8:
            continue
        frames.sort(key=lambda x: x[0])
        p = Path(raw_paths[k])
        imu = read_imu(p)
        if not imu:
            log(tr(f"   {p.name}: 기울기 센서 기록을 찾지 못함", f"   {p.name}: no motion sensor data found"))
            continue
        cands = [Body(imu)] if imu["kind"] == "gyro" else [Body(imu, inv=False), Body(imu, inv=True)]
        best = None
        for body in cands:
            # 1) 시각 어긋남(±1.5초)과 센서 각도 배율 — 축 방향과 상관없는 회전 '크기'로 찾음
            lo, hi = body.span()
            grid = np.arange(-1.5, 1.501, 0.02) if imu["kind"] == "gyro" else np.arange(-0.3, 0.301, 0.02)
            costs = []
            for dt in grid:
                if frames[0][0] + dt < lo - 0.5 or frames[-1][0] + dt > hi + 0.5:
                    continue
                c, s = _angle_cost(frames, body, dt)
                if c is not None:
                    costs.append((c, dt, s))
            if not costs:
                continue
            c, dt, s = min(costs)
            if imu["kind"] == "gyro" and abs(s - 1) > 0.15:          # 자이로 범위 가정이 다르면 다시 적분
                body = Body(imu, scale=s)
            fr = [(t + dt, R) for t, R in frames]
            fit = _fit(fr, body)
            if not fit:
                continue
            X = fit["X"]
            us = np.array([R.T @ (X @ body.at(t)[1]) for t, R in fr])
            u = us.mean(0); u /= np.linalg.norm(u)
            spread = float(np.median(np.degrees(np.arccos(np.clip(us @ u, -1, 1)))))
            cand = dict(u=u, he=fit["he"], spread=spread, n=fit["n"], dt=dt, single=fit["single"], cnt=len(fr))
            if best is None or cand["he"] + cand["spread"] < best["he"] + best["spread"]:
                best = cand
        if not best:
            log(tr(f"   {p.name}: 센서와 사진의 회전을 맞추지 못함 (움직임이 너무 적음)", f"   {p.name}: could not match sensor and image rotations (too little motion)"))
            continue
        log(tr(f"   {p.name}: 기울기 센서로 위 방향 계산 (센서 시각 차 {best['dt']:+.2f}초, 축 맞춤 어긋남 {best['he']:.1f}°, "
               f"순간별 위 방향 흩어짐 {best['spread']:.1f}°{', 한 축으로만 돎' if best['single'] else ''})",
               f"   {p.name}: 'up' found from the motion sensor (sensor time offset {best['dt']:+.2f} s, axis fit error {best['he']:.1f}°, "
               f"spread {best['spread']:.1f}°{', rotation about one axis only' if best['single'] else ''})"))
        if best["he"] > 12 or best["spread"] > 15:
            log(tr("     어긋남이 커서 이 영상의 센서 값은 쓰지 않습니다", "     error too large — sensor data of this video not used"))
            continue
        ups.append(best["u"]); weights.append(best["cnt"])
    if not ups:
        return None
    u = np.average(np.array(ups), axis=0, weights=weights)
    return u / np.linalg.norm(u)
