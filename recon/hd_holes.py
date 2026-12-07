"""메시 구멍 메우기 — 경계의 닫힌 구멍을 찾아 매끈한 면으로 막음(외부 라이브러리 없이 numpy·scipy 만).

3DGS 에서 무늬 없는 도로·지붕은 가우시안이 반투명해 깊이가 안 잡혀 메시에 구멍이 생김.
구멍 하나(경계 고리)마다 고리 → 가운데로 줄어드는 동심 고리들 → 가운데 점으로 면을 만들고,
안쪽 점의 위치와 색을 조화 보간(라플라스 방정식, 경계 고정)으로 풀어 평평한 구멍은 평평하게,
기울어진 곳은 경계를 따라 자연스럽게 이음. 메시 바깥 테두리(가장 긴 고리)와 너무 큰 고리는 건드리지 않음.
"""
from __future__ import annotations

import numpy as np


def boundary_loops(F):
    """면 하나에만 쓰인 모서리를 이어 닫힌 고리 목록(꼭짓점 번호 배열)으로. 고리 방향은 면 방향 그대로."""
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    key = np.sort(e, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = e[cnt[inv.ravel()] == 1]
    nxt = {}
    for a, c in b:
        nxt.setdefault(int(a), []).append(int(c))
    loops = []
    while nxt:
        start = next(iter(nxt))
        lp, v = [start], start
        while True:
            outs = nxt.get(v)
            if not outs:
                break
            w = outs.pop()
            if not outs:
                del nxt[v]
            if w == start:
                loops.append(np.array(lp, np.int64))
                break
            if w in lp[-64:] and w != start:      # 한 점에서 두 고리가 만나는 경우 — 작은 고리를 잘라 냄
                k = len(lp) - 1 - lp[::-1].index(w)
                loops.append(np.array(lp[k:], np.int64))
                lp = lp[:k + 1]
                v = w
                continue
            lp.append(w); v = w
    return [lp for lp in loops if len(lp) >= 3]


def _patch(P, edge):
    """고리 점 P(n,3) → 동심 고리 패치. 반환: 새 점(고리 제외), 면(0..n-1 = 고리, n.. = 새 점)."""
    n = len(P)
    c = P.mean(0)
    rad = np.linalg.norm(P - c, axis=1).max()
    R = int(np.clip(np.ceil(rad / edge) - 1, 0, 60))
    pts, faces = [], []
    prev = np.arange(n)
    for r in range(1, R + 1):
        t = r / (R + 1)
        ring = P + (c - P) * t
        # 안쪽 고리는 점 수를 줄여 가운데로 갈수록 삼각형 크기를 비슷하게
        m = max(3, int(round(n * (1 - t))))
        sel = np.round(np.linspace(0, n, m, endpoint=False)).astype(int)
        cur = n + len(pts) + np.arange(m)
        pts.extend(ring[sel])
        faces += _stitch(prev, cur, len(prev), m)
        prev = cur
    ci = n + len(pts)
    pts.append(c)
    k = len(prev)
    faces += [[prev[(i + 1) % k], prev[i], ci] for i in range(k)]
    return np.array(pts), np.array(faces, np.int64)


def _stitch(a, b, na, nb):
    """두 고리(a: 바깥, b: 안쪽, 같은 방향)를 삼각형 띠로 이음. 면 방향은 경계 모서리 a[i]→a[i+1] 의 반대."""
    out, i, j = [], 0, 0
    while i < na or j < nb:
        if j >= nb or (i < na and (i + 1) / na <= (j + 1) / nb):
            out.append([a[(i + 1) % na], a[i % na], b[j % nb]]); i += 1
        else:
            out.append([b[(j + 1) % nb], a[i % na], b[j % nb]]); j += 1
    return out


def _harmonic(X, F, fixed, iters: int = 0):
    """경계(fixed) 고정, 안쪽 점은 이웃 평균이 되도록(라플라스 = 0) 풀기."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    n = len(X)
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    L = (diags(deg) - A).tocsr()
    free = np.flatnonzero(~fixed)
    if not len(free):
        return X
    fx = np.flatnonzero(fixed)
    Lff = L[free][:, free].tocsc()
    rhs = -(L[free][:, fx] @ X[fx])
    X = X.copy()
    X[free] = spsolve(Lff, rhs).reshape(len(free), -1)
    return X


def fill_holes(V, F, C, edge: float, max_extent: float = 30.0, log=print, seen_through=None, max_through: float = 0.1):
    """V(n,3) F(m,3) C(n,3) → 구멍을 막은 V, F, C. edge = 패치 삼각형 크기(m), max_extent = 막을 구멍의 최대 크기(m).
    seen_through(P) → (너머가 보인 표, 본 사진 수): 패치 점의 일부(max_through 넘게)가 사진에서 '너머가 보이면'
    실제로 뚫린 곳(전선·지붕 틀 사이 등)으로 보고 막지 않음."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    loops = boundary_loops(F)
    if not loops:
        return V, F, C, 0
    # 덩어리마다 가장 긴 고리 = 바깥 테두리 → 막지 않음
    n = len(V)
    ed = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    _, lab = connected_components(coo_matrix((np.ones(len(ed)), (ed[:, 0], ed[:, 1])), shape=(n, n)), directed=False)
    per = np.array([np.linalg.norm(V[lp] - np.roll(V[lp], -1, 0), axis=1).sum() for lp in loops])
    comp = np.array([lab[lp[0]] for lp in loops])
    outer = set()
    for cpt in np.unique(comp):
        idx = np.flatnonzero(comp == cpt)
        outer.add(int(idx[np.argmax(per[idx])]))
    Vs, Fs, Cs = [V], [F], [C]
    nv, filled, area, opened = n, 0, 0.0, 0
    patches = []
    for k, lp in enumerate(loops):
        P = V[lp]
        if k in outer or np.ptp(P, 0).max() > max_extent:
            continue
        pts, pf = _patch(P, edge)
        X = np.concatenate([P, pts])
        Y = np.concatenate([C[lp], np.zeros((len(pts), 3))])
        fixed = np.zeros(len(X), bool); fixed[:len(lp)] = True
        X = _harmonic(X, pf, fixed)
        Y = _harmonic(Y, pf, fixed)
        patches.append((lp, pts, pf, X, Y))
    # 사진 검사: 패치 안쪽 점 + 삼각형 가운데 점을 한꺼번에 투표
    keep = [True] * len(patches)
    if seen_through is not None and patches:
        samp, owner = [], []
        for j, (lp, pts, pf, X, Y) in enumerate(patches):
            s_ = np.concatenate([X[len(lp):], X[pf].mean(1)])
            samp.append(s_); owner.append(np.full(len(s_), j))
        samp = np.concatenate(samp); owner = np.concatenate(owner)
        th, sn = seen_through(samp)
        bad = (th >= 2) & (th >= 0.3 * np.maximum(sn, 1))
        frac = np.bincount(owner, bad, len(patches)) / np.maximum(np.bincount(owner, minlength=len(patches)), 1)
        keep = list(frac <= max_through)
        opened = len(patches) - int(np.sum(keep))
    for (lp, pts, pf, X, Y), ok in zip(patches, keep):
        if not ok:
            continue
        gid = np.concatenate([lp, nv + np.arange(len(pts))])
        Vs.append(X[len(lp):]); Cs.append(np.clip(Y[len(lp):], 0, 1)); Fs.append(gid[pf])
        nv += len(pts); filled += 1
        t = X[pf]
        area += 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
    log(f"   holes: {len(loops)} loops, filled {filled} ({area:.0f} m2), open in photos {opened}, left {len(loops) - filled}")
    return np.concatenate(Vs), np.concatenate(Fs), np.concatenate(Cs), filled
