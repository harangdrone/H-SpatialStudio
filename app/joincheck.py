"""위치 계산이 끝난 모델이 실제로 한 덩어리인지 점검.

한꺼번에 푸는 계산은 두 부분이 사진 몇 장으로만 이어지면 그 사이의 크기를 못 정한 채 '모든 사진 위치 계산됨' 으로
끝날 수 있음(예: 360 과 드론이 시작 부분에서만 겹침 → 360 쪽이 8배 크게 · 20배 작게 붙음). 그때는 맞았던 사진 짝의
같은 특징이 같은 3D 점으로 묶이지 못함. 그래서: 검증된 사진 짝마다 '맞은 특징이 같은 점을 보는가' 를 세어, 그런 짝으로
이어진 묶음을 만들고, 가장 큰 묶음 밖에 남은 순간이 얼마나 되는지 봄.
"""
import re
import sqlite3
from pathlib import Path

import numpy as np

MAX_ID = 2147483647
MIN_ROWS = 15        # 이보다 적게 맞은 짝은 안 봄
STRONG = 100         # 두 순간이 같은 점을 이만큼 함께 보면 '단단히 이어짐'
TOTAL = 200          # 두 묶음 사이: 함께 본 점이 모두 이만큼이고
SPREAD = 3           # 양쪽에서 각각 이만큼의 순간이 걸쳐 있으면 이어진 것으로 (한두 장에만 매달린 이음은 크기를 못 정함)
LOOSE_MIN = 3        # 가장 큰 묶음 밖에 이만큼의 순간이 한 묶음으로 따로 있으면 '이어지지 않음' (그보다 작으면 홀로 떨어진 사진)
LOOSE_FRAC = 0.05   # 홀로 떨어진 순간이 이만큼 아래면 정상(잘못 이어진 결과는 절반 가까이가 밖에 남음)


def unit(name: str) -> str:
    """한 몸으로 묶인 사진들(360 한 순간의 여러 방향)은 한 단위로."""
    return re.sub(r"/(?:l\d+/)?v\d+/", "/", name)


def point_ids(images_bin: Path) -> dict:
    """images.bin → {사진 이름: 특징마다의 3D 점 번호(-1 = 없음)}"""
    import struct
    out = {}
    rec = np.dtype([("x", "<f8"), ("y", "<f8"), ("p", "<i8")])
    with open(images_bin, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(4 + 32 + 24 + 4)
            name = b""
            while (c := f.read(1)) != b"\0":
                name += c
            np2, = struct.unpack("<Q", f.read(8))
            out[name.decode()] = np.frombuffer(f.read(np2 * 24), rec)["p"]
    return out


def check(model: Path, db: Path, source_of=None) -> dict:
    """→ dict(ok, units, loose=가장 큰 묶음 밖 순간 수, groups=[묶음마다 {입력: 순간 수}](큰 것부터),
              joins=[(묶음 a, 묶음 b, 함께 본 점, a 쪽 순간 수, b 쪽 순간 수)] 큰 묶음들 사이의 약한 이음,
              shared={(단위 a, 단위 b): 함께 본 점})
    source_of(단위 이름) = 그 사진의 입력 이름(없으면 맨 위 폴더)."""
    pts = point_ids(Path(model) / "images.bin")
    source_of = source_of or (lambda n: n.split("/")[0])
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    w = {}                                             # (단위 a, 단위 b) → 함께 본 점 수
    try:
        names = dict(con.execute("SELECT image_id, name FROM images"))
        units = sorted({unit(n) for n in pts})
        idx = {u: i for i, u in enumerate(units)}
        for pid, rows, blob in con.execute("SELECT pair_id, rows, data FROM two_view_geometries WHERE rows >= ?", (MIN_ROWS,)):
            a, b = divmod(pid, MAX_ID)
            na, nb = names.get(a), names.get(b)
            if na not in pts or nb not in pts:
                continue
            ua, ub = idx[unit(na)], idx[unit(nb)]
            if ua == ub:
                continue
            m = np.frombuffer(blob, np.uint32).reshape(rows, 2)
            pa, pb = pts[na], pts[nb]
            if m[:, 0].max() >= len(pa) or m[:, 1].max() >= len(pb):
                continue
            qa, qb = pa[m[:, 0]], pb[m[:, 1]]
            same = int(((qa == qb) & (qa >= 0)).sum())
            if same:
                k = (ua, ub) if ua < ub else (ub, ua)
                w[k] = w.get(k, 0) + same
    finally:
        con.close()
    parent = list(range(len(units)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for (a, b), n in w.items():
        if n >= STRONG:
            parent[find(a)] = find(b)

    def between():
        tot, sa, sb = {}, {}, {}
        for (a, b), n in w.items():
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            if ra > rb:
                ra, rb, a, b = rb, ra, b, a
            k = (ra, rb)
            tot[k] = tot.get(k, 0) + n
            sa.setdefault(k, set()).add(a)
            sb.setdefault(k, set()).add(b)
        return tot, sa, sb

    while True:                                        # 여러 순간에 걸친 이음은 하나하나가 약해도 이어진 것
        tot, sa, sb = between()
        hit = [k for k, n in tot.items() if n >= TOTAL and len(sa[k]) >= SPREAD and len(sb[k]) >= SPREAD]
        if not hit:
            break
        for a, b in hit:
            parent[find(a)] = find(b)
    comp = {}
    for u, i in idx.items():
        comp.setdefault(find(i), []).append(u)
    order = sorted(comp, key=lambda r: len(comp[r]), reverse=True)
    loose = len(units) - (len(comp[order[0]]) if order else 0)
    floor = max(LOOSE_MIN, LOOSE_FRAC * len(units))
    big = {r: i for i, r in enumerate(order) if len(comp[r]) >= LOOSE_MIN}
    joins = sorted((big[a], big[b], n, len(sa[(a, b)]), len(sb[(a, b)])) for (a, b), n in tot.items() if a in big and b in big)

    def by_source(us):
        d = {}
        for u in us:
            d[source_of(u)] = d.get(source_of(u), 0) + 1
        return d

    shared = {(units[a], units[b]): n for (a, b), n in w.items()}
    second = len(comp[order[1]]) if len(order) > 1 else 0   # 따로 떨어진 두 번째 묶음(한두 장씩 홀로 떨어진 것과 구분)
    return dict(shared=shared, ok=loose < floor and second < LOOSE_MIN, units=len(units), loose=loose, n_groups=len(order), main=set(comp[order[0]]) if order else set(),
                groups=[by_source(comp[r]) for r in order[:6]], joins=joins)
