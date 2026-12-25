"""
입력(사진 폴더 · 영상)이 여럿일 때 입력 사이를 잇는 짝 찾기.

찍은 순서대로 이웃끼리만 맞추면 다른 입력의 사진과는 한 번도 맞춰 보지 않아, 같은 곳을 찍었어도 따로 떨어진 조각이 됨.
모든 쌍을 맞추면 너무 오래 걸리므로: 입력 쌍마다 ① 고르게 뽑은 순간끼리 먼저 맞춰 보고 ② 맞은 순간의 앞뒤 이웃으로
넓혀 가며 더 맞춤. 맞추기 자체는 COLMAP(matches_importer)이 함 — 여기서는 어떤 쌍을 맞출지만 정함.

  순간 = 같은 때 찍힌 사진 묶음(일반 사진 · 영상 프레임은 1장, 펼친 360 은 방향 여러 장).
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

MAX_ID = 2147483647
ENDS = 8             # 입력마다 앞 · 뒤 끝에서 촘촘히 보는 순간 수
ENOUGH = 8           # 끝끼리에서 이만큼(순간 쌍) 이어지면 고르게 뽑는 단계는 건너뜀
ANCHORS = 16          # 입력마다 처음에 뽑는 순간 수
HIT = 15              # 이 수 이상 맞으면 '맞은 순간 쌍'
REACH = 2             # 맞은 순간에서 앞뒤로 넓히는 폭
MAX_ROUNDS = 40
MAX_PAIRS = 120_000   # 사진 쌍 상한(넘으면 멈춤)


def moments(sources: dict) -> list:
    """sources {입력 이름: [사진 경로…]} → [(입력 이름, [[순간의 사진…], …])] — 순간은 파일 이름(방향 폴더만 다름)으로 묶음."""
    out = []
    for label, rels in sources.items():
        order, by = [], {}
        for r in rels:
            k = Path(r).name
            if k not in by:
                by[k] = []
                order.append(k)
            by[k].append(r)
        if order:
            out.append((label, [by[k] for k in order]))
    return out


def spread(n: int, k: int) -> list:
    """0…n-1 에서 고르게 k 개(처음 · 끝 포함)."""
    if n <= k:
        return list(range(n))
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def picks(n: int, k: int) -> list:
    """처음 맞춰 볼 순간: 고르게 k 개 + 앞 · 뒤 끝은 더 촘촘히(0, 1, 2, 4, 8 … 번째) — 같은 곳에서 시작하거나 끝난 촬영은
    겹치는 구간이 처음 · 끝의 몇 초뿐이라, 긴 영상에서 고르게만 뽑으면 그 사이로 빠짐."""
    ends, step = {0, n - 1}, 1
    while step < n / k:
        ends |= {step, n - 1 - step}
        step *= 2
    return sorted(set(spread(n, k)) | {i for i in ends if 0 <= i < n})


def ends(n: int, k: int = ENDS) -> list:
    """앞 k 개 + 뒤 k 개 순간(촘촘히)."""
    return sorted(set(range(min(k, n))) | set(range(max(0, n - k), n)))


def first_round(groups: list, pick, only=None, skip=()) -> list:
    """[(입력 a, 순간 i, 입력 b, 순간 j)] — 입력 쌍마다 pick(순간 수) 로 뽑은 순간끼리. only = 볼 입력 쌍, skip = 이미 맞춰 본 것."""
    out = []
    for a in range(len(groups)):
        for b in range(a + 1, len(groups)):
            if only is not None and (a, b) not in only:
                continue
            ia, ib = pick(len(groups[a][1])), pick(len(groups[b][1]))
            out += [(a, i, b, j) for i in ia for j in ib if (a, i, b, j) not in skip]
    return out


def around(groups: list, hits: list, tried: set, reach: int = REACH) -> list:
    out, seen = [], set()
    for a, i, b, j in hits:
        for di in range(-reach, reach + 1):
            for dj in range(-reach, reach + 1):
                c = (a, i + di, b, j + dj)
                if 0 <= c[1] < len(groups[a][1]) and 0 <= c[3] < len(groups[b][1]) and c not in tried and c not in seen:
                    seen.add(c)
                    out.append(c)
    return out


def image_pairs(groups: list, cells: list) -> list:
    """짝 목록 파일은 이름을 빈칸으로 나누므로, 이름에 빈칸이 든 사진은 뺌(그 사진은 순서대로 맞춘 것만 남음)."""
    ok = lambda n: not any(ch.isspace() for ch in n)   # noqa: E731
    return [(x, y) for a, i, b, j in cells for x in groups[a][1][i] if ok(x) for y in groups[b][1][j] if ok(y)]


def inliers(db: Path) -> tuple:
    """(사진 이름 → 번호, {(작은 번호, 큰 번호): 검증된 대응점 수})"""
    con = sqlite3.connect(f"file:{Path(db).as_posix()}?mode=ro", uri=True)
    try:
        ids = {n.replace("\\", "/"): i for i, n in con.execute("SELECT image_id, name FROM images")}
        rows = {divmod(p, MAX_ID): r for p, r in con.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0")}
    finally:
        con.close()
    return ids, rows


def best(groups: list, cell: tuple, ids: dict, rows: dict) -> int:
    a, i, b, j = cell
    m = 0
    for x in groups[a][1][i]:
        for y in groups[b][1][j]:
            p, q = ids.get(x), ids.get(y)
            if p is None or q is None:
                continue
            m = max(m, rows.get((min(p, q), max(p, q)), 0))
    return m


def already(db: Path, groups: list) -> set:
    """순서대로 맞춘 것만으로 이미 충분히 이어진 입력 쌍 {(a, b)} — 다시 찾지 않음(같은 곳을 이어서 찍은 영상 둘 등)."""
    ids, rows = inliers(db)
    at = {}
    for g, (_, ms) in enumerate(groups):
        for i, m in enumerate(ms):
            for name in m:
                if name in ids:
                    at[ids[name]] = (g, i)
    seen = {}
    for (p, q), r in rows.items():
        if r >= HIT and p in at and q in at and at[p][0] != at[q][0]:
            x, y = sorted((at[p], at[q]))
            seen.setdefault((x[0], y[0]), set()).add((x[1], y[1]))
    return {k for k, v in seen.items() if len(v) >= ENOUGH}


def link(db: Path, sources: dict, work: Path, match, cancelled=lambda: False, anchors: int = ANCHORS) -> dict | None:
    """입력 사이 짝을 찾아 DB 에 넣음. match(짝 목록 파일) 이 COLMAP 을 돌림.
    → {"pairs": 맞춰 본 사진 쌍 수, "links": {(입력 a, 입력 b): (맞은 순간 쌍 수, a 쪽 순간 수, b 쪽 순간 수)}} · 입력이 하나면 None."""
    groups = moments(sources)
    if len(groups) < 2:
        return None
    tried, hits_all, n_pairs = set(), [], 0
    # 같은 곳에서 시작해(또는 끝내) 따로 찍은 촬영이 흔함 → ① 앞 · 뒤 끝끼리 촘촘히 ② 거기서 충분히 못 이은 입력 쌍만 고르게 뽑아
    # ③ 그래도 하나도 못 찾은 쌍은 한 번 더 촘촘히. 단계마다 맞은 곳의 이웃으로 더 안 나올 때까지 넓힘.
    steps = [lambda n: ends(n), lambda n: picks(n, anchors), lambda n: picks(n, 2 * anchors)]
    every = {(a, b) for a in range(len(groups)) for b in range(a + 1, len(groups))} - already(db, groups)
    cells, rnd = [], 0
    while rnd < MAX_ROUNDS and not cancelled():
        if not cells:
            if not steps:
                break
            count = {}
            for c in hits_all:
                count[(c[0], c[2])] = count.get((c[0], c[2]), 0) + 1
            need = {k for k in every if count.get(k, 0) < (ENOUGH if len(steps) > 1 else 1)}
            cells = first_round(groups, steps.pop(0), only=need, skip=tried)
            continue
        pairs = image_pairs(groups, cells)
        if n_pairs + len(pairs) > MAX_PAIRS:
            break
        f = Path(work) / f"cross_pairs_{rnd}.txt"
        f.write_text("".join(f"{x} {y}\n" for x, y in pairs), encoding="utf-8")
        match(f)
        rnd += 1
        n_pairs += len(pairs)
        tried.update(cells)
        ids, rows = inliers(db)
        hits = [c for c in cells if best(groups, c, ids, rows) >= HIT]
        hits_all += hits
        cells = around(groups, hits, tried)
    links = {}
    for a, b in sorted(every):
        h = [c for c in hits_all if c[0] == a and c[2] == b]
        links[(groups[a][0], groups[b][0])] = (len(h), len({c[1] for c in h}), len({c[3] for c in h}))
    return dict(pairs=n_pairs, links=links)
