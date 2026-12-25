"""결과를 웹(H-Space · H-Spatial · 플랫폼 라이브러리)으로 넘기기 — 한 번짜리 표와 결과 정보.

  1. 단추를 누르면 표(t)를 만들고 브라우저로 <페이지>?studio=http://127.0.0.1:<포트>&t=<표> 를 엶.
  2. 그 페이지가 GET /share/open?t=<표> 를 한 번 부르면 결과 목록(harangdrone.studio-result/1)과 열쇠가 든 base 를 받음.
  3. 파일은 GET · HEAD /share/<열쇠>/<경로> (Range 가능). tileset.json · segments.json 의 상대 경로가 그대로 풀림.
표 = 10분 · 한 번, 열쇠 = 마지막으로 읽은 뒤 30분. 둘 다 결과 하나 · 목록에 있는 파일 · 연 페이지의 주소(Origin)에만 묶임.
표가 없으면 어떤 웹 페이지도 결과를 못 읽음. 프로그램을 끄면 모두 사라짐(파일에 저장하지 않음).
"""
from __future__ import annotations

import json
import re
import secrets
import threading
import time
from pathlib import Path

FORMAT = "harangdrone.studio-result/1"
TICKET_TTL = 600
KEY_TTL = 1800
MAX_OPEN = 32
SPLAT_EXT = (".ply", ".spz", ".splat", ".ksplat", ".sog")
SEGMENT = re.compile(r"segments(_[a-z0-9]+)*\.(json|bin)")
MESH_EXT = (".glb", ".obj", ".mtl", ".jpg", ".jpeg", ".png")


def _json(p: Path) -> dict:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def ply_count(p: Path) -> int | None:
    """PLY 머리의 점 개수."""
    try:
        with open(p, "rb") as f:
            head = f.read(4096)
        m = re.search(rb"element vertex (\d+)", head)
        return int(m.group(1)) if head.startswith(b"ply") and m else None
    except OSError:
        return None


def mesh_dir(d: Path) -> Path | None:
    """가장 최근에 만든 메시 폴더. 같은 결과 폴더에 다시 만들면 앞 메시를 남기고 mesh_2 · mesh_3 … 에 저장되므로 시각으로 고름(같으면 번호가 큰 것)."""
    found = []
    for p in d.glob("mesh*"):
        m = re.fullmatch(r"mesh(?:_(\d+))?", p.name)
        try:
            if m and (p / "model.glb").is_file() and p.resolve().is_relative_to(d.resolve()):
                found.append(((p / "model.glb").stat().st_mtime, int(m[1] or 1), p))
        except OSError:
            pass
    return max(found)[2] if found else None


def describe(folder, file: str = "model.ply") -> dict:
    """결과 폴더에 무엇이 있는지 — 방금 만든 것이든 예전 것이든 폴더만 보고 읽음."""
    d = Path(folder)
    studio = file == "model.ply" and (d / file).is_file()          # Studio 결과 폴더(그 밖은 3DGS 파일 하나만 봄)
    out = dict(dir=str(d), file=file, name=d.name if file.startswith("model.") else Path(file).stem, studio=studio, ply=studio,
               tiles=False, mesh=False, segments=False, splats=ply_count(d / file) if file.lower().endswith(".ply") else None,
               mode=None, georef=None, mtime=None, seconds=None, trainNote=None, joinNote=None)
    try:
        out["mtime"] = (d / file).stat().st_mtime
    except OSError:
        pass
    if not studio:
        return out
    al = _json(d / "align.json")
    out["mode"] = al.get("mode")
    g = al.get("georef")
    if isinstance(g, dict) and isinstance(g.get("lat"), (int, float)) and isinstance(g.get("lon"), (int, float)):
        out["georef"] = dict(lat=g["lat"], lon=g["lon"])
    tj = _json(d / "timing.json")
    total = tj.get("total")
    out["trainNote"] = tj.get("train_note") if tj.get("train_note") in ("resumed", "reduced") else None   # 학습이 중간에 멈춰 이어서 했는지
    out["joinNote"] = tj.get("join_note") if tj.get("join_note") in ("high", "unknown") else None       # 360 과 드론이 높은 곳 장면으로만 이어졌는지
    out["seconds"] = total if isinstance(total, (int, float)) and total > 0 else None
    ts = d / "tiles" / "tileset.json"
    if ts.is_file():
        out["tiles"] = True
        h = ((_json(ts).get("asset") or {}).get("extras") or {}).get("hdGeoref") or {}
        if isinstance(h.get("name"), str) and h["name"].strip():
            out["name"] = h["name"].strip()
    out["mesh"] = mesh_dir(d) is not None
    out["segments"] = (d / "segments" / "segments.json").is_file() or (d / "segments.json").is_file()
    return out


def files(folder, file: str = "model.ply") -> dict[str, Path]:
    """웹에 넘길 파일(넘길 경로 → 실제 파일). 사진 · 작업 폴더 · 기록은 넣지 않음. 메시는 어느 폴더에 있든 mesh/ 로 넘김."""
    d = Path(folder).resolve()
    if file != "model.ply":
        p = d / file
        return {file: p.resolve()} if p.is_file() and p.suffix.lower() in SPLAT_EXT and p.resolve().parent == d else {}
    picks = [d / "model.ply", d / "model.rad"]
    picks += [p for p in d.glob("segments*") if SEGMENT.fullmatch(p.name)]
    for sub, ok in (("segments", lambda p: SEGMENT.fullmatch(p.name)),
                    ("tiles", lambda p: p.name == "tileset.json" or p.suffix.lower() == ".glb" or SEGMENT.fullmatch(p.name))):
        if (d / sub).is_dir():
            picks += [p for p in (d / sub).iterdir() if ok(p) and not p.name.startswith(".")]
    named = [(p.relative_to(d).as_posix(), p) for p in picks]
    m = mesh_dir(d)
    if m:
        named += [("mesh/" + p.name, p) for p in m.iterdir()
                  if (p.name == "model.json" or p.suffix.lower() in MESH_EXT) and not p.name.startswith(".")]
    out = {}
    for rel, p in named:
        if p.is_file() and p.resolve().is_relative_to(d):           # 폴더 밖을 가리키는 링크는 뺌
            out[rel] = p.resolve()
    return dict(sorted(out.items()))


class Share:
    def __init__(self, clock=time.monotonic):
        self._clock, self._lock = clock, threading.Lock()
        self._tickets, self._keys = {}, {}

    def _purge(self):
        now = self._clock()
        self._tickets = {t: v for t, v in self._tickets.items() if v["until"] > now}
        self._keys = {k: v for k, v in self._keys.items() if v["until"] > now}
        for box in (self._tickets, self._keys):
            while len(box) >= MAX_OPEN:
                box.pop(next(iter(box)))

    def ticket(self, folder, file: str, origin: str) -> str:
        """단추를 누를 때마다 새로. origin = 여는 페이지의 주소(그 페이지에서만 받음)."""
        info, fs = describe(folder, file), files(folder, file)
        t = secrets.token_urlsafe(24)
        with self._lock:
            self._purge()
            self._tickets[t] = dict(root=Path(folder).resolve(), files=fs, info=info, origin=origin, until=self._clock() + TICKET_TTL)
        return t

    def open(self, t: str, origin: str | None, version: str) -> dict | None:
        """표 → 결과 목록(한 번만). 주소가 다르면 표를 쓰지 않고 거절."""
        with self._lock:
            self._purge()
            v = self._tickets.get(t or "")
            if not v or not origin or v["origin"] != origin:
                return None
            del self._tickets[t]
            k = secrets.token_urlsafe(24)
            self._keys[k] = dict(v, until=self._clock() + KEY_TTL)
        fs, info = v["files"], v["info"]
        items = {}
        if info["ply"]:
            items["ply"] = "model.ply"
        elif fs:
            items["splat"] = next(iter(fs))                         # Studio 결과 폴더가 아닌 3DGS 파일 하나
        for key, cands in (("tiles", ("tiles/tileset.json",)), ("segments", ("segments/segments.json", "segments.json")), ("mesh", ("mesh/model.glb",))):
            hit = next((c for c in cands if c in fs), None)
            if hit:
                items[key] = hit
        return dict(format=FORMAT, app=dict(name="H-Spatial Studio", version=version), name=info["name"], base=f"/share/{k}/",
                    splats=info["splats"], georef=info["georef"], items=items, files=[dict(path=p, size=f.stat().st_size) for p, f in fs.items() if f.is_file()])

    def file(self, k: str, rel: str, origin: str | None):
        """열쇠 + 경로 → (파일, 상태). 상태: ok · expired · missing"""
        with self._lock:
            self._purge()
            v = self._keys.get(k or "")
            if not v or not origin or v["origin"] != origin:
                return None, "expired"
            v["until"] = self._clock() + KEY_TTL
        if rel not in v["files"]:
            return None, "missing"
        f = v["files"][rel].resolve()
        return (f, "ok") if f.is_relative_to(v["root"]) and f.is_file() else (None, "missing")

    def origins(self) -> set[str]:
        with self._lock:
            self._purge()
            return {v["origin"] for box in (self._tickets, self._keys) for v in box.values()}


def parse_range(header: str | None, size: int):
    """Range 하나만. None = 전체, (처음, 끝) = 일부, False = 만족할 수 없음(416)."""
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if not m or not (m[1] or m[2]):
        return None
    if not m[1]:
        n = int(m[2])
        return (max(0, size - n), size - 1) if n and size else False
    a, b = int(m[1]), min(int(m[2]) if m[2] else size - 1, size - 1)
    return (a, b) if a <= b else False
