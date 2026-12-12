"""
3DGS PLY(Inria 형식: x y z, f_dc, f_rest, opacity, scale_0..2(log), rot_0..3(wxyz)) 변환

transform_ply(src, dst, s, R, t):  x' = s·R·x + t
  - 위치: 그대로 변환
  - 회전(쿼터니언): R 을 앞에 곱함
  - 크기(log): + log(s)
  - 색(구면 조화 SH 1~3차): 보는 방향이 같이 돌아가야 하므로 차수별 회전 행렬로 다시 계산
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from hd_colmap import qvec2rotmat, rotmat2qvec  # noqa: F401  (다른 모듈에서 함께 씀)

C1 = 0.4886025119029199
C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396]
C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154,
      -0.4570457994644658, 1.445305721320277, -0.5900435899266435]


def sh_basis(d):
    """3DGS(Inria sh_utils) 와 같은 순서·부호의 1~3차 실수 SH 기저. d: (N,3) 단위 벡터 → [(N,3),(N,5),(N,7)]"""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    b1 = np.stack([-C1 * y, C1 * z, -C1 * x], 1)
    xx, yy, zz, xy, yz, xz = x * x, y * y, z * z, x * y, y * z, x * z
    b2 = np.stack([C2[0] * xy, C2[1] * yz, C2[2] * (2 * zz - xx - yy), C2[3] * xz, C2[4] * (xx - yy)], 1)
    b3 = np.stack([C3[0] * y * (3 * xx - yy), C3[1] * xy * z, C3[2] * y * (4 * zz - xx - yy),
                   C3[3] * z * (2 * zz - 3 * xx - 3 * yy), C3[4] * x * (4 * zz - xx - yy),
                   C3[5] * z * (xx - yy), C3[6] * x * (xx - 3 * yy)], 1)
    return [b1, b2, b3]


def sh_rotation(R):
    """새 계수 c' = M c  (돌린 뒤 방향 d 에서의 색 = 돌리기 전 R^T d 에서의 색)."""
    rng = np.random.default_rng(0)
    d = rng.normal(size=(512, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
    B = sh_basis(d); Br = sh_basis(d @ R)          # (R^T d) 행벡터 = d @ R
    return [np.linalg.lstsq(B[l], Br[l], rcond=None)[0] for l in range(3)]   # B·M = Br  →  c' = M·c


def read_ply(path: Path):
    with open(path, "rb") as f:
        head = b""
        while not head.endswith(b"end_header\n"):
            head += f.readline()
        props, n = [], 0
        for line in head.decode("utf-8", "replace").splitlines():
            p = line.split()
            if p[:2] == ["element", "vertex"]:
                n = int(p[2])
            elif p and p[0] == "property":
                if p[1] != "float":
                    raise ValueError("float 속성만 지원: " + line)
                props.append(p[2])
            elif p and p[0] == "format" and p[1] != "binary_little_endian":
                raise ValueError("binary_little_endian PLY 만 지원")
        data = np.fromfile(f, dtype="<f4", count=n * len(props)).reshape(n, len(props))
    comments = [l for l in head.decode("utf-8", "replace").splitlines() if l.startswith("comment")]
    return props, data, comments


def vertex_count(path: Path) -> int:
    """PLY 머리의 가우시안 수."""
    with open(path, "rb") as f:
        for line in f:
            if line.startswith(b"element vertex"):
                return int(line.split()[2])
            if line.startswith(b"end_header"):
                break
    return 0


def write_ply(path: Path, props, data, comments=()):
    head = ["ply", "format binary_little_endian 1.0", *comments, f"element vertex {len(data)}",
            *[f"property float {p}" for p in props], "end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(head) + "\n").encode("utf-8"))
        data.astype("<f4").tofile(f)


def crop_mask(xyz: np.ndarray, crop: dict | None):
    """정렬된 좌표(x=동, y=아래, z=북)에서 카메라가 다닌 범위 밖(먼 배경·하늘) 가우시안을 뺄 표시."""
    if not crop:
        return np.ones(len(xyz), bool)
    cx, cz = crop["centerXZ"]
    r = np.hypot(xyz[:, 0] - cx, xyz[:, 2] - cz)
    return (r <= crop["radius"]) & (xyz[:, 1] >= crop["topY"])


def big_mask(log_scale: np.ndarray, crop: dict | None, ratio: float = 0.02, xyz: np.ndarray | None = None,
             opacity: np.ndarray | None = None):
    """화면을 안개처럼 덮는 아주 큰 가우시안 빼기 — 최대 축이 촬영 반경의 ratio 를 넘고, 카메라가 다닌 범위 밖에 있거나
    거의 투명(불투명도 0.1 미만)한 것만. 범위 안의 크고 불투명한 가우시안은 강물·넓은 지붕 같은 표면이라 남김
    (2026-12-07 교량: 크기만 보고 지우면 강물 표면이 통째로 사라져 물속 반사 얼룩이 드러남)."""
    if not crop:
        return np.ones(len(log_scale), bool)
    rc = crop.get("radiusCam", crop["radius"])
    lim = max(rc * ratio, 1e-3)
    big = np.exp(log_scale).max(1) > lim
    if xyz is None:
        return ~big
    cx, cz = crop["centerXZ"]
    outside = np.hypot(xyz[:, 0] - cx, xyz[:, 2] - cz) > rc
    faint = (1 / (1 + np.exp(-opacity)) < 0.1) if opacity is not None else np.zeros(len(big), bool)
    return ~(big & (outside | faint))


def transform_ply(src: Path, dst: Path, s: float, R: np.ndarray, t: np.ndarray, comment="", crop: dict | None = None):
    props, D, comments = read_ply(src)
    ix = {p: i for i, p in enumerate(props)}
    if crop:
        xyz = (s * (R @ D[:, [ix["x"], ix["y"], ix["z"]]].astype(np.float64).T)).T + t
        ls = D[:, [ix["scale_0"], ix["scale_1"], ix["scale_2"]]].astype(np.float64) + np.log(s)
        op = D[:, ix["opacity"]].astype(np.float64) if "opacity" in ix else None
        D = D[crop_mask(xyz, crop) & big_mask(ls, crop, xyz=xyz, opacity=op)]
    xyz = D[:, [ix["x"], ix["y"], ix["z"]]].astype(np.float64)
    D[:, [ix["x"], ix["y"], ix["z"]]] = (s * (R @ xyz.T)).T + t
    for k in ("scale_0", "scale_1", "scale_2"):
        D[:, ix[k]] += np.log(s)
    q = D[:, [ix["rot_0"], ix["rot_1"], ix["rot_2"], ix["rot_3"]]].astype(np.float64)
    qr = rotmat2qvec(R)
    w1, x1, y1, z1 = qr
    w2, x2, y2, z2 = q.T
    D[:, ix["rot_0"]] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    D[:, ix["rot_1"]] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    D[:, ix["rot_2"]] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    D[:, ix["rot_3"]] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
    rest = sorted([p for p in props if p.startswith("f_rest_")], key=lambda p: int(p[7:]))
    if rest:
        K = len(rest) // 3                       # 채널당 계수 수 (3: 1차, 8: 2차, 15: 3차)
        Ms = sh_rotation(R)
        for ch in range(3):
            cols = [ix[rest[ch * K + k]] for k in range(K)]
            c = D[:, cols].astype(np.float64)
            o = 0
            for l, M in enumerate(Ms):
                w = 2 * l + 3
                if o + w > K:
                    break
                c[:, o:o + w] = c[:, o:o + w] @ M.T
                o += w
            D[:, cols] = c
    comments = [c for c in comments if "Vertical axis" not in c and not c.startswith(("comment capturedAt", "comment capturedEnd"))]
    for c in ([comment] if isinstance(comment, str) else comment):   # 여러 줄(촬영 시각 'capturedAt …' 등)도 받음
        if c:
            comments.append("comment " + c)
    write_ply(dst, props, D, comments)
    return len(D)
