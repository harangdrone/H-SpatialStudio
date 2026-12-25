"""
입력 폴더 읽기 — 사진 · 영상 · 360도(등장방형) 사진/영상을 COLMAP 이 읽을 사진으로 준비

  사진            photo/<이름>.jpg            (EXIF·XMP 유지 → GPS 그대로. HEIC 는 heic.py)
  영상            video<k>/<이름>_<초>.jpg    구간마다 가장 선명한 프레임 1장, DJI 기록 트랙(djmd)·SRT 위치를 EXIF GPS 로
  360도 사진/영상 pano/v<j>/<이름>.jpg        한 장을 90° 화각 12방향(위아래 ±35° 포함) 일반 사진으로 펼침
                                            + 방향별 마스크(같은 곳의 특징점이 한 방향에서만 나오게) + COLMAP 리그 설정
  360 원본 영상   fish/f<k>/l<렌즈>/<이름>.jpg  .OSV · .insv 의 렌즈 2개 어안 화면 그대로(+ 렌즈 테두리 마스크) — fisheye.py 참고

360도 처리는 COLMAP 공식 예제(pycolmap/panorama.py, BSD)와 같은 방식 — 펼친 12장을 '한 몸으로 붙은 카메라(리그)'로
묶어 위치를 계산하므로 방향끼리 어긋나지 않음.
DJI 기록 트랙 해석은 H-Flightlog(assets/js/hd-flightlog.js)와 같음 (비공개 형식 · 2026-11 확인 기종 기준).
"""
from __future__ import annotations

import json
import math
import re
import struct
from pathlib import Path

import numpy as np


def tr(ko: str, en: str) -> str:
    """화면에 보일 문장 — 한글판·영문판 (recon/hd_i18n)."""
    from hd_i18n import tr as _tr
    return _tr(ko, en)

import heic
import osmedia

heic.register()                    # 아이폰 HEIC 도 Image.open 으로

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".dng", ".heic", ".heif"}
LIVE_MAX = 4.0                     # 초 — HEIC 와 이름이 같은 이보다 짧은 .MOV 는 라이브 포토
VID_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".avi"}

# 360도 → 일반 사진: 90° 화각, 방향 4개 × 높이 3단(−35°·0°·+35°) (COLMAP PERSPECTIVE_OVERLAPPING 과 같음)
PANO_YAWS, PANO_PITCHES, PANO_FOV = 4, (-35.0, 0.0, 35.0), 90.0


def is_pano_size(w: int, h: int) -> bool:
    return h > 0 and abs(w / h - 2.0) < 0.02 and w >= 2000


# ───────────────────────── 폴더 훑기 ─────────────────────────
MEDIA_EXT = IMG_EXT | VID_EXT | {".insv", ".osv", ".insp", ".360"}


def _is_result_dir(d: Path) -> bool:
    """Studio 결과 폴더(이전 작업) — 그 안의 work/images 사진을 다시 읽지 않게."""
    return (d / "timing.json").is_file() or ((d / "work").is_dir() and (d / "log.txt").is_file())


def _walk(d: Path) -> list:
    """폴더 안 파일(하위 폴더까지, 이름순). 숨김 폴더·Studio 결과 폴더는 건너뜀."""
    out = []
    try:
        entries = sorted(d.iterdir())
    except OSError:
        return out
    for e in entries:
        if e.name.startswith((".", "__MACOSX")):
            continue
        if e.is_dir():
            if not _is_result_dir(e):
                out += _walk(e)
        elif e.is_file():
            out.append(e)
    return out


def input_files(src) -> list:
    """입력(폴더 하나 · 파일 · 폴더와 파일 목록) → 파일 목록. 폴더는 하위 폴더까지 모두 읽음."""
    items = [src] if isinstance(src, (str, Path)) else list(src or [])
    out, seen = [], set()
    for it in map(Path, items):
        fs = _walk(it) if it.is_dir() else ([it] if it.is_file() else [])
        for f in fs:
            k = str(f.resolve())
            if f.name.startswith(".") or k in seen:
                continue
            seen.add(k); out.append(f)
    return out


def unique_stems(files) -> dict:
    """파일 → 작업 폴더에서 쓸 이름. 하위 폴더마다 같은 이름(DJI_0001 등)이 있으면 폴더 이름을 앞에 붙여 겹치지 않게."""
    files = list(files)
    count = {}
    for f in files:
        count[f.stem.lower()] = count.get(f.stem.lower(), 0) + 1
    out, used = {}, set()
    for f in files:
        st = f.stem
        if count[st.lower()] > 1:
            st = re.sub(r"[^A-Za-z0-9_-]+", "_", f.parent.name)[:24].strip("_") + "_" + st
        base, n = st, 2
        while st.lower() in used:
            st = f"{base}_{n}"; n += 1
        used.add(st.lower()); out[f] = st
    return out


class PhotoError(RuntimeError):
    """사진 한 장을 읽지 못함 — 그 사진만 건너뜀. 글 = 까닭."""


def why_unreadable(e: Exception) -> str:
    if isinstance(e, heic.HeicError):
        return str(e)
    return tr("사진이 아니거나 깨진 파일입니다", "not a photo, or the file is damaged")


def _heic_twins(files) -> set:
    """같은 폴더에 같은 이름의 JPG(변환본)가 있는 HEIC — 같은 사진을 두 번 쓰지 않게. 촬영 시각이 서로 다르면 다른 사진으로 봄."""
    other = {(f.parent, f.stem.lower()): f for f in files if f.suffix.lower() in (".jpg", ".jpeg")}
    out = set()
    for f in files:
        j = other.get((f.parent, f.stem.lower())) if f.suffix.lower() in (".heic", ".heif") else None
        if j:
            a, b = photo_time(f), photo_time(j)
            if a is None or b is None or a.replace(tzinfo=None) == b.replace(tzinfo=None):
                out.add(f)
    return out


def scan(src, deep: bool = True):
    """사진·영상 분류(src = 폴더 · 파일 · 그 목록). deep=False 면 파일 머리만 보고 빠르게(화면 표시용)."""
    from PIL import Image
    out = dict(photos=[], panos=[], videos=[], skipped=[])
    files = input_files(src)
    twins = _heic_twins(files)
    if twins:
        out["skipped"].append(tr(f"HEIC {len(twins)}장 (같은 이름의 JPG 가 있어 JPG 를 씀)", f"{len(twins)} HEIC (the JPG of the same name is used)"))
    heics, live = {(f.parent, f.stem.lower()) for f in files if f.suffix.lower() in (".heic", ".heif")}, 0
    for f in files:
        if f in twins:
            continue
        ext = f.suffix.lower()
        if ext in IMG_EXT:
            try:
                with Image.open(f) as im:
                    w, h = im.size
                    xmp = (im.info.get("xmp") or b"")
                pano = is_pano_size(w, h) or b"equirectangular" in (xmp if isinstance(xmp, bytes) else str(xmp).encode())
            except Exception as e:  # noqa: BLE001
                out["skipped"].append(f"{f.name} ({why_unreadable(e)})"); continue
            (out["panos"] if pano else out["photos"]).append(f)
        elif ext in VID_EXT:
            why = []
            v = video_info(f, gps=deep, why=why)
            if v and v["duration"] <= LIVE_MAX and f.suffix.lower() == ".mov" and (f.parent, f.stem.lower()) in heics:
                live += 1                              # 아이폰 라이브 포토의 짧은 영상 — 사진과 같은 장면
            elif v:
                out["videos"].append(v)
            else:
                out["skipped"].append(f"{f.name} ({why[0]})" if why else f.name)
        elif ext in RAW360_EXT:                        # 360 원본 영상(렌즈 2개 어안) — 영상 목록에 '360도'로 함께 셈
            why = []
            v = raw360_info(f, gps=deep, why=why)
            if v:
                v.update(pano=True, w=v["side"], h=v["side"])
                out["videos"].append(v)
            elif why:
                out["skipped"].append(f"{f.name} ({why[0]})")
            else:
                out["skipped"].append(f.name + tr(" (360 원본을 읽지 못함 — 카메라 앱에서 '360 영상(등장방형)'으로 내보낸 파일을 넣어 주세요)", " (could not read this raw 360 file — export a 360 (equirectangular) video from the camera app instead)"))
        elif ext in (".insp", ".360"):
            out["skipped"].append(f.name + tr(" (360 원본 사진 — 카메라 앱에서 '360 사진(등장방형)'으로 내보낸 파일을 넣어 주세요)", " (raw 360 photo — export a 360 (equirectangular) photo from the camera app instead)"))
    if live:
        out["skipped"].append(tr(f"라이브 포토 영상 {live}개 (사진을 씀)", f"{live} Live Photo clips (the photos are used)"))
    return out


def summary(s):
    vids, skipped = s["videos"], list(s["skipped"])
    raws = [v for v in vids if v.get("raw360")]
    others = len(s["photos"]) + len(s["panos"]) + len(vids) - len(raws)
    if raws and others:                                 # 지금은 360 원본과 다른 입력을 함께 쓰지 못함 — 시작하기 전에 알림
        skipped.insert(0, tr(f"다른 사진·영상 {others}개 (360 원본 영상이 있으면 그것만 씁니다 — 함께 쓰려면 카메라 앱에서 360 영상으로 내보내 주세요)",
                             f"{others} other photos/videos (when raw 360 videos are present only they are used — to combine them, export 360 video from the camera app)"))
    if len(skipped) > 8:
        skipped = skipped[:8] + [tr(f"그 밖 {len(skipped) - 8}개", f"{len(skipped) - 8} more")]
    return dict(photos=len(s["photos"]), panos=len(s["panos"]), videos=len(vids),
                panoVideos=sum(1 for v in vids if v["pano"]),
                videoSeconds=round(sum(v["duration"] for v in vids), 1),
                videoGps=sum(1 for v in vids if v.get("gps")), skipped=skipped)


# ───────────────────────── 촬영일 ─────────────────────────
# H-Spatial 이 읽는 형식(웹 assets/js/hd-captured.js): 'YYYY-MM-DDTHH:MM:SS+09:00' — 시간대를 모르면 오프셋 없이.
_NAME_TIME = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})_?(\d{2})(\d{2})(\d{2})(?!\d)")


def _ok_time(dt) -> bool:
    import datetime as D
    a = dt if dt.tzinfo else dt.astimezone()
    return D.datetime(1990, 1, 1, tzinfo=D.timezone.utc) <= a <= D.datetime.now(D.timezone.utc) + D.timedelta(hours=36)


def photo_time(path: Path):
    """사진 EXIF DateTimeOriginal(+OffsetTimeOriginal) → datetime(시간대를 모르면 naive). 없으면 None."""
    import datetime as D
    from PIL import Image
    try:
        with Image.open(path) as im:
            ex = im.getexif()
            sub = ex.get_ifd(0x8769)
    except Exception:  # noqa: BLE001
        return None
    v = sub.get(0x9003) or sub.get(0x9004) or ex.get(0x0132)
    m = re.match(r"(\d{4}):(\d{2}):(\d{2}) (\d{2}):(\d{2}):(\d{2})", str(v or ""))
    if not m:
        return None
    dt = D.datetime(*map(int, m.groups()))
    off = re.fullmatch(r"([+-])(\d{2}):(\d{2})", str(sub.get(0x9011) or sub.get(0x9010) or "").strip())
    if off:
        sign = -1 if off.group(1) == "-" else 1
        dt = dt.replace(tzinfo=D.timezone(sign * D.timedelta(hours=int(off.group(2)), minutes=int(off.group(3)))))
    return dt if _ok_time(dt) else None


def video_time(path: Path):
    """영상(MP4·MOV·OSV·insv) 머리의 생성 시각(mvhd, UTC) → 이 컴퓨터 시간대 datetime. 없거나 0 이면 파일 이름
    (DJI_20251219094537 · VID_20261201_090537 — 카메라 시각, 시간대 모름)."""
    import datetime as D
    try:
        with open(path, "rb") as f:
            moov = _find_moov(f)
        i = moov.find(b"mvhd") if moov else -1
        if i > 0:
            ver = moov[i + 4]
            sec = struct.unpack(">Q", moov[i + 8:i + 16])[0] if ver == 1 else struct.unpack(">I", moov[i + 8:i + 12])[0]
            if sec:
                dt = (D.datetime(1904, 1, 1, tzinfo=D.timezone.utc) + D.timedelta(seconds=sec)).astimezone()
                if _ok_time(dt):
                    return dt
    except Exception:  # noqa: BLE001
        pass
    m = _NAME_TIME.search(path.stem)
    if m:
        try:
            dt = D.datetime(*map(int, m.groups()))
            return dt if _ok_time(dt) else None
        except ValueError:
            return None
    return None


def iso_time(dt) -> str:
    return dt.isoformat(timespec="seconds").replace("+00:00", "Z")


def captured_range(sc: dict):
    """scan() 결과 → (가장 이른 촬영 시각, 가장 늦은 촬영 시각) ISO 문자열. 못 찾으면 (None, None)."""
    times = [photo_time(f) for f in sc.get("photos", []) + sc.get("panos", [])]
    times += [video_time(v["path"]) for v in sc.get("videos", [])]
    times = [t for t in times if t]
    if not times:
        return None, None
    key = lambda t: t if t.tzinfo else t.astimezone()   # noqa: E731  비교만 이 컴퓨터 시간대로
    lo, hi = min(times, key=key), max(times, key=key)
    return iso_time(lo), iso_time(hi)


def _av_video_streams(path: Path) -> tuple:
    """(영상 트랙 목록 — 파일에 든 순서, 운영체제 해독기에 물어야 하는가)"""
    import av
    out, need = [], False
    with av.open(str(path)) as c:
        cdur = c.duration / 1e6 if c.duration else 0
        for st in c.streams:
            if st.type != "video":
                continue
            t = dict(index=st.index, id=st.id, rot=0, duration=float(st.duration * st.time_base) if st.duration else cdur,
                     fps=float(st.average_rate) if st.average_rate else 30.0)
            cc = st.codec_context
            if cc is None:                                  # PyAV 에 해독기가 없는 형식(H.265 등)
                t.update(src=None, key=None, codec="?", w=0, h=0)
                need = True
            else:
                t.update(src="av", key=st.index, codec=cc.name, w=cc.width, h=cc.height)
            out.append(t)
    return out, need


def pair_os_tracks(out: list, ost: list) -> list:
    """파일의 영상 트랙마다 운영체제 probe 의 (트랙 번호, 정보) 또는 (None, None) — PyAV 가 못 푸는 트랙만 짝지음.
    두 목록 모두 파일에 든 순서라 순서대로 짝지음 — 운영체제가 주는 트랙 id 는 파일의 번호와 다를 수 있음
    (윈도는 소리 트랙이 든 파일에서 어긋남). 파일에는 PyAV 가 푸는 작은 미리보기 그림 트랙이 더 있을 수 있어,
    못 푸는 트랙 수를 운영체제의 H.265 트랙 수(다르면 모든 트랙 수)와 견줌. 수가 안 맞을 때만 id 로 찾음."""
    need = [i for i, t in enumerate(out) if t["src"] is None]
    pairs = [(None, None)] * len(out)
    hevc = [(k, o) for k, o in enumerate(ost) if o.get("codec") in osmedia.HEVC_FOURCC]
    for cand in (hevc, list(enumerate(ost))):
        if len(cand) == len(need):
            for i, ko in zip(need, cand):
                pairs[i] = ko
            return pairs
    by_id = {o.get("id"): (k, o) for k, o in enumerate(ost)}
    for i in need:
        pairs[i] = by_id.get(out[i]["id"], (None, None))
    return pairs


def video_tracks(path: Path) -> list:
    """영상 트랙 [{src, key, index, codec, w, h, duration, fps, rot}] — src 'av' = PyAV 가 풂(key = 스트림 번호),
    'os' = 운영체제 해독기가 풂(H.265 — key = osmedia 트랙 번호), None = 이 컴퓨터에서 못 풂(note = 알아낸 까닭)."""
    out, need = _av_video_streams(path)
    if need:
        note = None
        try:
            ost = osmedia.probe(path)
        except osmedia.OSMediaError as e:
            ost, note = [], f"hs-media: {e}"
        pairs = pair_os_tracks(out, ost)
        if not note and any(t["src"] is None and not o for t, (_, o) in zip(out, pairs)):
            note = "video tracks: file " + ",".join(str(t["id"]) for t in out) + " · system " + ",".join(f"{o.get('id')}:{o.get('codec')}" for o in ost)
        for t, (k, o) in zip(out, pairs):
            if t["src"] is not None:
                continue
            if o:
                t.update(codec="hevc" if o["codec"] in osmedia.HEVC_FOURCC else o["codec"], w=o["width"], h=o["height"], rot=o.get("rotation") or 0)
                if o.get("decodable"):
                    t.update(src="os", key=k)
            elif note:
                t["note"] = note
    return out


def _with_note(text: str, t: dict) -> str:
    return f"{text} [{t['note']}]" if t.get("note") else text


def video_info(path: Path, gps: bool = True, why: list | None = None):
    """why(목록)를 주면 읽지 못한 까닭을 거기에 넣음."""
    try:
        st = next(iter(video_tracks(path)), None)
    except Exception:  # noqa: BLE001
        return None
    if not st:
        return None
    if st["src"] is None:
        if why is not None:
            why.append(_with_note(osmedia.no_h265_for(st["w"], st["h"]) if st["codec"] in ("hevc", "?") else tr("이 PC에서 풀 수 없는 영상 형식입니다", "this video format cannot be decoded on this PC"), st))
        return None
    w, h, dur, fps = st["w"], st["h"], st["duration"], st["fps"]
    info = dict(path=path, name=path.name, w=w, h=h, duration=dur, fps=fps, pano=is_pano_size(w, h), gps=None, vsrc=st["src"], vkey=st["key"], vrot=st["rot"])
    if gps:
        track = video_track(path)
        if track:
            info["gps"] = track["source"]
            info["track"] = track
    return info


# ───────────────────────── DJI 기록 트랙 (MP4 djmd) ─────────────────────────
def _boxes(b: bytes, start: int, end: int):
    o, out = start, []
    while o + 8 <= end:
        size, typ, hdr = struct.unpack(">I", b[o:o + 4])[0], b[o + 4:o + 8].decode("latin1"), 8
        if size == 1:
            size, hdr = struct.unpack(">Q", b[o + 8:o + 16])[0], 16
        elif size == 0:
            size = end - o
        if size < 8 or o + size > end:
            break
        out.append((typ, o + hdr, o + size))
        o += size
    return out


def _child(b, box, typ):
    return next((x for x in _boxes(b, box[1], box[2]) if x[0] == typ), None)


def _find_moov(f) -> bytes | None:
    f.seek(0, 2); size_all = f.tell(); off = 0
    while off + 8 <= size_all:
        f.seek(off); h = f.read(16)
        size, typ = struct.unpack(">I", h[:4])[0], h[4:8]
        if size == 1:
            size = struct.unpack(">Q", h[8:16])[0]
        elif size == 0:
            size = size_all - off
        if size < 8:
            return None
        if typ == b"moov":
            f.seek(off); return f.read(size)
        off += size
    return None


def _trak(b, trak):
    mdia = _child(b, trak, "mdia")
    if not mdia:
        return None
    mdhd, minf = _child(b, mdia, "mdhd"), _child(b, mdia, "minf")
    stbl = minf and _child(b, minf, "stbl")
    if not stbl or not mdhd:
        return None
    u32 = lambda o: struct.unpack(">I", b[o:o + 4])[0]
    ts = u32(mdhd[1] + 20) if b[mdhd[1]] == 1 else u32(mdhd[1] + 12)
    stsd = _child(b, stbl, "stsd")
    fmt = b[stsd[1] + 12:stsd[1] + 16].decode("latin1") if stsd else ""
    stsz = _child(b, stbl, "stsz")
    fixed, n = u32(stsz[1] + 4), u32(stsz[1] + 8)
    sizes = [fixed or u32(stsz[1] + 12 + i * 4) for i in range(n)]
    stco, co64 = _child(b, stbl, "stco"), _child(b, stbl, "co64")
    cb = stco or co64
    nc = u32(cb[1] + 4)
    chunks = [u32(cb[1] + 8 + i * 4) if stco else struct.unpack(">Q", b[cb[1] + 8 + i * 8:cb[1] + 16 + i * 8])[0] for i in range(nc)]
    stsc = _child(b, stbl, "stsc")
    sc = [(u32(stsc[1] + 8 + i * 12), u32(stsc[1] + 12 + i * 12)) for i in range(u32(stsc[1] + 4))]
    offs, s = [0] * n, 0
    for c in range(nc):
        if s >= n:
            break
        per = sc[0][1]
        for first, cnt in sc:
            if c + 1 >= first:
                per = cnt
            else:
                break
        o = chunks[c]
        for _ in range(per):
            if s >= n:
                break
            offs[s] = o; o += sizes[s]; s += 1
    stts = _child(b, stbl, "stts")
    times, t, s = [0.0] * n, 0, 0
    for i in range(u32(stts[1] + 4)):
        cnt, d = u32(stts[1] + 8 + i * 8), u32(stts[1] + 12 + i * 8)
        for _ in range(cnt):
            if s >= n:
                break
            times[s] = t / ts; t += d; s += 1
    return dict(format=fmt, sizes=sizes, offsets=offs, times=times, n=n)


def _pb(b: bytes, start: int, end: int, path: str, out: dict, depth: int):
    """프로토콜 버퍼를 구조 없이 번호 경로('.3.3.4.1.2')로 모두 펼침."""
    i = start
    while i < end:
        key = shift = 0
        while True:
            c = b[i]; i += 1
            key |= (c & 0x7F) << shift; shift += 7
            if not c & 0x80 or i >= end:
                break
        f, wt = key >> 3, key & 7
        if f == 0:
            raise ValueError
        p = f"{path}.{f}"
        if wt == 0:
            v = shift = 0
            while True:
                c = b[i]; i += 1
                v |= (c & 0x7F) << shift; shift += 7
                if not c & 0x80 or i > end:
                    break
            if v >= 1 << 63:
                v -= 1 << 64
            out[p] = v
        elif wt == 1:
            out[p] = struct.unpack("<d", b[i:i + 8])[0]; i += 8
        elif wt == 5:
            out[p] = struct.unpack("<f", b[i:i + 4])[0]; i += 4
        elif wt == 2:
            ln = shift = 0
            while True:
                c = b[i]; i += 1
                ln |= (c & 0x7F) << shift; shift += 7
                if not c & 0x80:
                    break
            if i + ln > end:
                raise ValueError
            if depth < 8:
                try:
                    _pb(b, i, i + ln, p, out, depth + 1)
                except (ValueError, IndexError, struct.error):
                    pass
            i += ln
        else:
            raise ValueError
    if i > end:
        raise ValueError
    return out


def read_djmd(path: Path):
    """DJI 영상 안 기록 트랙 → [{t, lat, lon, abs, rel, yaw}] (초당 약 10개). 없으면 None."""
    with open(path, "rb") as f:
        moov = _find_moov(f)
        if not moov:
            return None
        traks = [t for t in (_trak(moov, x) for x in _boxes(moov, 8, len(moov)) if x[0] == "trak") if t]
        meta = next((t for t in traks if t["format"] == "djmd"), None)
        if not meta or meta["n"] < 2:
            return None
        f.seek(meta["offsets"][0]); head = f.read(min(4096, meta["sizes"][0]))
        m = re.search(rb"dvtm_([A-Za-z0-9_]+)\.proto", head)
        proto = m.group(1).decode() if m else ""
        dur = meta["times"][-1] or meta["n"] / 30
        step = max(1, round(meta["n"] / max(0.1, dur) / 10))
        idx = list(range(1, meta["n"], step))
        if idx[-1] != meta["n"] - 1:
            idx.append(meta["n"] - 1)
        frames = []
        for si in idx:
            f.seek(meta["offsets"][si]); b = f.read(meta["sizes"][si])
            try:
                o = _pb(b, 0, len(b), "", {}, 0)
            except (ValueError, IndexError, struct.error):
                o = {}
            frames.append((meta["times"][si], o))
    num = lambda v: isinstance(v, (int, float)) and math.isfinite(v)
    mid = [o for _, o in frames[len(frames) // 3: len(frames) // 3 + 20]]
    P = None
    for c in (".3.3", ".3.4", ".3.2", ".3.5", ".4.3", ".4.4"):
        ok = sum(1 for o in mid if num(o.get(c + ".4.1.2")) and num(o.get(c + ".4.1.3")) and (o[c + ".4.1.2"] or o[c + ".4.1.3"]))
        if mid and ok >= len(mid) * 0.6:
            P = c; break
    if not P:
        return None
    s = next(o for o in mid if num(o.get(P + ".4.1.2")))
    la0, lo0 = s[P + ".4.1.2"], s[P + ".4.1.3"]
    rad = "AVATA2" in proto.upper() or (abs(la0) <= math.pi / 2 and abs(lo0) <= math.pi and abs(lo0) > 0.02)
    k = 180 / math.pi if rad else 1
    pts = []
    for t, o in frames:
        la, lo = o.get(P + ".4.1.2"), o.get(P + ".4.1.3")
        if not num(la) or not num(lo) or (la == 0 and lo == 0):
            continue
        pts.append(dict(t=t, lat=la * k, lon=lo * k,
                        abs=o[P + ".4.2"] / 1000 if num(o.get(P + ".4.2")) else None,
                        rel=o[P + ".5.1"] / 1000 if num(o.get(P + ".5.1")) else 0.0))
    return dict(source="djmd", model=proto, pts=pts) if len(pts) >= 2 else None


def read_srt(path: Path):
    """DJI 영상 자막(SRT) → 위치. 없거나 위치가 없으면 None."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace").replace("\r", "")
    except OSError:
        return None
    pts = []
    for block in re.split(r"\n\s*\n", text):
        tm = re.search(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->", block)
        if not tm:
            continue
        t = int(tm[1]) * 3600 + int(tm[2]) * 60 + int(tm[3]) + int(tm[4]) / 1000
        g = lambda p: (m := re.search(p, block, re.I)) and float(m.group(1))
        lat, lon = g(r"\[latitude\s*:\s*([-\d.]+)\]"), g(r"\[long[a-z]*\s*:\s*([-\d.]+)\]")
        rel, ab = g(r"rel_alt\s*:\s*([-\d.]+)"), g(r"abs_alt\s*:\s*([-\d.]+)")
        if lat is None or lon is None:
            m = re.search(r"GPS\s*\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*(?:,\s*([-\d.]+))?", block, re.I)
            if m:
                lon, lat = float(m[1]), float(m[2]); ab = float(m[3]) if m[3] else ab
        if lat is None or lon is None or (lat == 0 and lon == 0):
            continue
        pts.append(dict(t=t, lat=lat, lon=lon, abs=ab, rel=rel or 0.0))
    return dict(source="srt", model="", pts=pts) if len(pts) >= 2 else None


def video_track(path: Path):
    try:
        trk = read_djmd(path)
    except Exception:  # noqa: BLE001
        trk = None
    if trk:
        return trk
    for cand in (path.with_suffix(".SRT"), path.with_suffix(".srt")):
        if cand.exists():
            return read_srt(cand)
    return None


def track_at(track, t: float):
    """시각 t 의 위치(앞뒤 기록 사이 직선 보간)."""
    p = track["pts"]
    if not p or t < p[0]["t"] - 1 or t > p[-1]["t"] + 1:
        return None
    lo, hi = 0, len(p) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if p[mid]["t"] <= t:
            lo = mid
        else:
            hi = mid
    a, b = p[lo], p[hi]
    u = 0.0 if b["t"] == a["t"] else min(1.0, max(0.0, (t - a["t"]) / (b["t"] - a["t"])))
    L = lambda k: (a[k] + (b[k] - a[k]) * u) if a.get(k) is not None and b.get(k) is not None else (a.get(k) if a.get(k) is not None else b.get(k))
    return dict(lat=L("lat"), lon=L("lon"), alt=L("abs") if a.get("abs") is not None else L("rel"), rel=L("rel"))


# ───────────────────────── 사진 저장 (EXIF GPS) ─────────────────────────
def gps_exif(gps):
    from PIL import Image
    ex = Image.Exif()
    if not gps:
        return ex
    def dms(v):
        v = abs(v); d = int(v); m = int((v - d) * 60); s = (v - d - m / 60) * 3600
        return (d, m, round(s, 6))
    ex[0x8825] = {1: "N" if gps["lat"] >= 0 else "S", 2: dms(gps["lat"]), 3: "E" if gps["lon"] >= 0 else "W", 4: dms(gps["lon"]),
                  5: 0 if (gps.get("alt") or 0) >= 0 else 1, 6: abs(float(gps.get("alt") or 0.0))}
    return ex


def save_jpeg(arr_or_img, dst: Path, exif=None, xmp=None, quality=93):
    from PIL import Image
    im = arr_or_img if isinstance(arr_or_img, Image.Image) else Image.fromarray(arr_or_img)
    dst.parent.mkdir(parents=True, exist_ok=True)
    kw = dict(quality=quality)
    if exif is not None:
        kw["exif"] = exif
    if xmp:
        kw["xmp"] = xmp
    im.save(dst, "JPEG", **kw)


def photo_ev(src: Path):
    """사진 EXIF 의 노출값(EV100 = log2(F²/t) − log2(ISO/100)). 없으면 None."""
    import math
    from PIL import Image
    try:
        with Image.open(src) as im:
            ex = im.getexif().get_ifd(0x8769)
        t, n, iso = float(ex.get(0x829a) or 0), float(ex.get(0x829d) or 0), float(ex.get(0x8827) or 100)
        if t > 0 and n > 0 and iso > 0:
            return math.log2(n * n / t) - math.log2(iso / 100)
    except Exception:  # noqa: BLE001
        pass
    return None


def same_spot(gps: list, limit: float = 5.0) -> bool:
    """사진 위치 [(위도, 경도, 높이)]가 모두 limit m 안(가로 · 세로 · 높이)인지 — hd_align 이 GPS 자리를 쓰지 않는 기준과 같음."""
    if len(gps) < 3:
        return False
    a = np.array(gps, float)
    d = np.ptp(a, axis=0) * [111_320.0, 111_320.0 * math.cos(math.radians(a[:, 0].mean())), 1.0]
    return bool(d.max() <= limit)


def exposure_spread(evs: list) -> float | None:
    """사진들 노출값의 퍼짐(10~90% 구간, 스톱). 사진이 적으면 None."""
    v = sorted(x for x in evs if x is not None)
    if len(v) < 10:
        return None
    return v[len(v) * 9 // 10] - v[len(v) // 10]


def to_srgb(im, icc=None):
    """RGB 로. 색 프로파일(아이폰 JPG 의 Display P3 등)이 있으면 sRGB 로 바꿈 — HEIC 와 같은 색이 되게."""
    if icc and im.mode == "RGB":
        return heic.icc_to_srgb(im, icc)
    return im.convert("RGB")


def prep_photo(src: Path, dst: Path, max_size: int):
    from PIL import Image, ImageOps
    try:
        with Image.open(src) as im0:
            exif, xmp = im0.info.get("exif"), im0.info.get("xmp")
            im = to_srgb(im0 if exif else ImageOps.exif_transpose(im0), im0.info.get("icc_profile"))
    except MemoryError:
        raise
    except Exception as e:  # noqa: BLE001
        raise PhotoError(why_unreadable(e)) from e
    if max_size and max(im.size) > max_size:    # 0 = 원본 그대로
        im.thumbnail((max_size, max_size), Image.LANCZOS)
    save_jpeg(im, dst, exif=exif, xmp=xmp)


# ───────────────────────── 360도 → 12방향 일반 사진 ─────────────────────────
def pano_rotations():
    """각 방향 카메라의 cam_from_pano 회전 (COLMAP 예제와 같음)."""
    out = []
    yaws = np.linspace(0, 360, PANO_YAWS, endpoint=False)
    for pitch_deg in PANO_PITCHES:
        off = (360 / PANO_YAWS / 2) if pitch_deg > 0 else 0
        for yaw_deg in yaws + off:
            p, y = np.deg2rad([-pitch_deg, -yaw_deg])
            rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
            ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
            out.append(rx @ ry)
    return out


def _rotmat2qvec(R):
    """회전 행렬 → 사원수 [w, x, y, z] (COLMAP 순서)."""
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        S = math.sqrt(t + 1.0) * 2
        q = [0.25 * S, (R[2, 1] - R[1, 2]) / S, (R[0, 2] - R[2, 0]) / S, (R[1, 0] - R[0, 1]) / S]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / S, 0.25 * S, (R[0, 1] + R[1, 0]) / S, (R[0, 2] + R[2, 0]) / S]
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / S, (R[0, 1] + R[1, 0]) / S, 0.25 * S, (R[1, 2] + R[2, 1]) / S]
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / S, (R[0, 2] + R[2, 0]) / S, (R[1, 2] + R[2, 1]) / S, 0.25 * S]
    q = np.array(q) / np.linalg.norm(q)
    return q if q[0] >= 0 else -q


class PanoSplitter:
    """등장방형 360도 이미지를 12방향 90° 일반 사진(+마스크)으로. side = 한 장의 가로·세로 픽셀."""

    def __init__(self, side: int):
        self.side = side
        self.R = pano_rotations()
        self.f = side / (2 * math.tan(math.radians(PANO_FOV) / 2))
        x, y = np.meshgrid(np.arange(side, dtype=np.float64) + 0.5, np.arange(side, dtype=np.float64) + 0.5)
        rays = np.stack([(x - side / 2) / self.f, (y - side / 2) / self.f, np.ones_like(x)], -1).reshape(-1, 3)
        self.rays = rays / np.linalg.norm(rays, axis=1, keepdims=True)
        self.centers = np.einsum("nij,i->nj", np.array(self.R), [0, 0, 1])
        self._maps = {}

    def _map(self, W, H):
        """방향마다 360 이미지에서 읽을 위치(왼쪽 위 화소 번호 + 소수 부분)와 마스크 — 한 번만 계산해 둠."""
        if (W, H) in self._maps:
            return self._maps[(W, H)]
        maps = []
        for i, R in enumerate(self.R):
            rp = self.rays @ R                                     # 카메라 광선 → 360 좌표
            yaw = np.arctan2(rp[:, 0], rp[:, 2])
            pitch = -np.arctan2(rp[:, 1], np.linalg.norm(rp[:, [0, 2]], axis=1))
            u = (1 + yaw / np.pi) / 2 * W - 0.5
            v = np.clip((1 - pitch * 2 / np.pi) / 2 * H - 0.5, 0, H - 1.001)
            x0, y0 = np.floor(u), np.floor(v)
            fx, fy = (u - x0).astype(np.float32), (v - y0).astype(np.float32)
            x0 = (x0.astype(np.int64) % W); y0 = y0.astype(np.int64)
            x1 = (x0 + 1) % W
            mask = (np.argmax(rp @ self.centers.T, -1) == i).reshape(self.side, self.side)
            maps.append(((y0 * W + x0).astype(np.int32), (y0 * W + x1).astype(np.int32), fx, fy, (mask * 255).astype(np.uint8)))
        self._maps[(W, H)] = maps
        return maps

    def split(self, pano: np.ndarray):
        H, W = pano.shape[:2]
        flat = pano.reshape(-1, pano.shape[2]).astype(np.float32)
        for i, (i00, i01, fx, fy, m) in enumerate(self._map(W, H)):
            fxe, fye = fx[:, None], fy[:, None]
            top = flat[i00] * (1 - fxe) + flat[i01] * fxe
            bot = flat[i00 + W] * (1 - fxe) + flat[i01 + W] * fxe
            out = top * (1 - fye) + bot * fye
            yield i, np.clip(out + 0.5, 0, 255).astype(np.uint8).reshape(self.side, self.side, -1), m

    def camera_params(self):
        return f"{self.f:.6f},{self.side / 2:.6f},{self.side / 2:.6f}"   # SIMPLE_PINHOLE f,cx,cy

    def rig_config(self, prefix: str = "pano/"):
        cams = []
        R0 = self.R[0]
        for i, R in enumerate(self.R):
            c = {"image_prefix": f"{prefix}v{i}/"}
            if i == 0:
                c["ref_sensor"] = True
            else:
                q = _rotmat2qvec(R @ R0.T)
                c["cam_from_rig_rotation"] = [float(x) for x in q]
                c["cam_from_rig_translation"] = [0.0, 0.0, 0.0]
            cams.append(c)
        return [{"cameras": cams}]


def save_pano_views(splitter: PanoSplitter, pano: np.ndarray, img_root: Path, mask_root: Path, name: str, gps=None):
    from PIL import Image
    ex = gps_exif(gps)
    for i, view, m in splitter.split(pano):
        rel = f"pano/v{i}/{name}.jpg"
        save_jpeg(view, img_root / rel, exif=ex)
        mp = mask_root / (rel + ".png")
        mp.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(m).save(mp)
    return len(splitter.R)


def pano_photo_gps(src: Path):
    """360 사진 EXIF GPS (없으면 None)."""
    import sys
    here = Path(__file__).resolve().parent
    for cand in (here / "recon", here.parent / "recon"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
    from hd_align import read_gps
    g = read_gps(src)
    return dict(lat=g[0], lon=g[1], alt=g[2]) if g else None


# ───────────────────────── 영상 → 프레임 ─────────────────────────
def _sharpness(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    lap = g[1:-1, 1:-1] * 4 - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def video_frames(info, interval: float, cancel=lambda: False, progress=lambda f: None, min_move_m: float = 0.0):
    """구간(interval 초)마다 가장 선명한 프레임 → (t, RGB 배열, gps) 를 차례로 돌려줌."""
    track = info.get("track")
    last_gps = None
    if info.get("vsrc") == "os":
        yield from _os_video_frames(info, interval, cancel, progress, min_move_m)
        return
    with _open_video(info["path"]) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        dur = info["duration"] or 1
        stride = max(1, round((info.get("fps") or 30) / 10))     # 선명도는 초당 약 10프레임만 비교
        win, best, k = 0, None, 0
        for fr in c.decode(st):
            if cancel():
                return
            t = float(fr.time or 0.0)
            w = int(t // interval)
            if w != win and best is not None:
                out = _emit(best, track, last_gps, min_move_m)
                if out:
                    last_gps = out[2] or last_gps
                    yield out
                best = None
            win = w
            k += 1
            if k % stride and best is not None:
                continue
            small = fr.reformat(width=320, height=max(2, int(320 * fr.height / max(1, fr.width))), format="gray").to_ndarray()
            s = _sharpness(small)
            if best is None or s > best[0]:
                best = (s, t, fr)
            progress(min(1.0, t / dur))
        if best is not None:
            out = _emit(best, track, last_gps, min_move_m)
            if out:
                yield out


def _sharp_times(path, key, size, interval, stride, dur, cancel, progress, share):
    """운영체제 해독기 1차: 작은 흑백 화면으로 구간마다 가장 선명한 시각 [(선명도, 시각)]. 취소되면 None."""
    picks, win, best = [], 0, None
    for t, _, g in osmedia.frames(path, [key], size=size, gray=True, every=stride):
        if cancel():
            return None
        w = int(t // interval)
        if w != win and best is not None:
            picks.append(best); best = None
        win = w
        s = _sharpness(g)
        if best is None or s > best[0]:
            best = (s, t)
        progress(share * min(1.0, t / dur))
    if best is not None:
        picks.append(best)
    return picks


def _moved_m(gps, last) -> float:
    """두 기록 사이에 움직인 거리(m). 높이도 셈 — 곧게 올라가는 이륙 · 내려오는 착륙은 수평으로는 제자리지만 장면이 바뀜
    (수평만 보면 이륙 4초~13초 사이 프레임이 모두 빠져, 땅에서 찍은 다른 촬영과 이어 줄 사진이 없어짐)."""
    dy = (gps["lat"] - last["lat"]) * 111320
    dx = (gps["lon"] - last["lon"]) * 111320 * math.cos(math.radians(gps["lat"]))
    dz = (gps["alt"] - last["alt"]) if gps.get("alt") is not None and last.get("alt") is not None else 0.0
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def _moved(picks, track, min_move_m):
    """고른 시각 중 제자리 비행(호버링) 구간을 뺀 [(시각, gps)]."""
    out, last_gps = [], None
    for _, t in picks:
        gps = track_at(track, t) if track else None
        if gps and last_gps and min_move_m > 0 and _moved_m(gps, last_gps) < min_move_m:
            continue
        last_gps = gps or last_gps
        out.append((t, gps))
    return out


def _os_video_frames(info, interval, cancel, progress, min_move_m):
    """H.265 영상(운영체제 해독기) — 1차: 작은 화면으로 구간별 선명한 시각, 2차: 그 시각의 화면만."""
    dur = info["duration"] or 1
    stride = max(1, round((info.get("fps") or 30) / 10))
    w, h = info["w"], info["h"]                                   # 저장된(돌리기 전) 크기
    picks = _sharp_times(info["path"], info["vkey"], (320, max(2, int(320 * h / max(1, w)))), interval, stride, dur, cancel, progress, 0.6)
    if not picks:
        return
    want = _moved(picks, info.get("track"), min_move_m)
    k = int(round((info.get("vrot") or 0) / 90)) % 4
    for (t, gps), (_, _, arr) in zip(want, osmedia.frames(info["path"], [info["vkey"]], times=[t for t, _ in want])):
        if cancel():
            return
        if k:
            arr = np.ascontiguousarray(np.rot90(arr, k=-k))        # vrot = 시계 방향 도
        progress(0.6 + 0.4 * min(1.0, t / dur))
        yield t, arr, gps


def _open_video(path):
    """그래픽카드 영상 디코더(맥 VideoToolbox · 윈도 D3D11 · NVIDIA CUDA)를 먼저 쓰고, 안 되면 CPU. H.265 는 여기로 오지 않음(osmedia)."""
    import av
    try:
        from av.codec.hwaccel import HWAccel, hwdevices_available
        avail = hwdevices_available()
        for dev in ("videotoolbox", "cuda", "d3d11va", "dxva2"):
            if dev in avail:
                return av.open(str(path), hwaccel=HWAccel(device_type=dev, allow_software_fallback=True))
    except Exception:  # noqa: BLE001
        pass
    return av.open(str(path))


def _emit(best, track, last_gps, min_move_m):
    _, t, fr = best
    gps = track_at(track, t) if track else None
    if gps and last_gps and min_move_m > 0 and _moved_m(gps, last_gps) < min_move_m:
        return None                                 # 제자리 비행(호버링) 구간은 같은 장면이 겹치므로 건너뜀
    arr = fr.to_ndarray(format="rgb24")
    rot = getattr(fr, "rotation", 0) or 0           # 휴대폰 세로 영상
    if rot:
        arr = np.ascontiguousarray(np.rot90(arr, k=int(round(rot / 90)) % 4))
    return t, arr, gps


def resize_arr(arr: np.ndarray, max_size: int):
    from PIL import Image
    h, w = arr.shape[:2]
    if not max_size or max(w, h) <= max_size:   # 0 = 원본 그대로
        return Image.fromarray(arr)
    s = max_size / max(w, h)
    return Image.fromarray(arr).resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)


def write_lists(img_root: Path, groups: dict, work: Path):
    """그룹별(일반·360) 이미지 목록 파일 — 특징점 찾기를 그룹마다 다른 카메라 설정으로 돌리기 위함."""
    paths = {}
    for g, names in groups.items():
        if names:
            p = work / f"list_{g}.txt"
            p.write_text("\n".join(names) + "\n", encoding="utf-8")
            paths[g] = p
    return paths


def save_rig(splitter: PanoSplitter, path: Path):
    path.write_text(json.dumps(splitter.rig_config(), indent=1), encoding="utf-8")


# ───────────────────────── 360 원본 (렌즈 2개 어안, 스티칭 전) ─────────────────────────
# DJI .OSV (Osmo 360 · Avata 360) · Insta360 .insv — 렌즈마다 정사각 어안 영상이 따로 들어 있음(영상 2개, 또는 한 화면 좌우).
# 카메라 앱의 스티칭(이어 붙이기)을 거치지 않고 렌즈 영상을 그대로 써서 이음매 흐림·해상도 손실을 피함.
# 렌즈는 COLMAP OPENCV_FISHEYE 로 스스로 보정(초점·왜곡)하고, 렌즈 중심에서 FISH_MAX_DEG 안쪽만 씀(바깥 테두리·렌즈 경통 제외).
RAW360_EXT = {".insv", ".osv"}
FISH_MAX_DEG = 88.0        # 이보다 바깥은 마스크(90° 넘는 광선은 삼각측량이 안 되고 다른 렌즈가 찍음)
FISH_F0 = 0.29             # 처음 초점 거리 추정(이미지 폭 비율) — 화각 약 200° 어안(등거리 투영) 가정, COLMAP 이 보정
INSV_MAGIC = b"8db42d694ccc418790edff439fe026bf"


def raw360_info(path: Path, gps: bool = True, why: list | None = None):
    """360 원본 영상 정보. layout = 'dual'(렌즈마다 영상 하나) · 'sbs'(한 화면에 좌우). 아니면 None."""
    try:
        ts = [t for t in video_tracks(path) if t["codec"] in ("hevc", "h264", "?") and (t["w"] >= 1000 or t["src"] is None)]
    except Exception:  # noqa: BLE001
        return None
    if not ts:
        return None
    if ts[0]["src"] is None:
        if why is not None:
            why.append(_with_note(osmedia.no_h265_for(ts[0]["w"], ts[0]["h"]), ts[0]))
        return None
    w, h, dur, fps, src = ts[0]["w"], ts[0]["h"], ts[0]["duration"], ts[0]["fps"], ts[0]["src"]
    dual = [t["key"] for t in ts if t["w"] == w and t["h"] == h and t["src"] == src]
    if len(dual) >= 2 and abs(w - h) < 8:
        layout, side, streams = "dual", w, dual[:2]
    elif abs(w - 2 * h) < 8:
        layout, side, streams = "sbs", h, [dual[0]]
    else:
        return None
    info = dict(path=path, name=path.name, layout=layout, side=side, streams=streams, duration=dur, fps=fps, gps=None, raw360=True, vsrc=src)
    if gps:
        trk = None
        try:
            trk = read_djmd(path) if path.suffix.lower() == ".osv" else read_insv_gps(path, dur)
        except Exception:  # noqa: BLE001
            trk = None
        if trk:
            info["gps"], info["track"] = trk["source"], trk
    return info


def read_insv_gps(path: Path, duration: float):
    """Insta360 .insv 끝에 붙은 기록 묶음에서 GPS(53바이트 단위: 시각 u64·ms u16·A/V·위도 f64·N/S·경도 f64·E/W·속도·방향·고도 f64).
    GPS 시각(유닉스 초)과 영상 시각의 연결: 첫·마지막 기록이 영상 처음·끝 근처라고 보고 맞춤(오차 1초 안팎)."""
    with open(path, "rb") as f:
        f.seek(0, 2); n = f.tell()
        if n < 80:
            return None
        f.seek(n - 32)
        if f.read(32) != INSV_MAGIC:
            return None
        f.seek(n - 40); tot = struct.unpack("<I", f.read(4))[0]
        if not 0 < tot < n:
            return None
        f.seek(n - tot); b = f.read(tot)
    best = []
    for m in re.finditer(rb"[AV](?=.{8}[NS].{8}[EW])", b, re.S):
        i = m.start() - 10
        if i < 0 or (best and i < best[-1][0] + 53):
            continue
        run, j = [], i
        while j + 53 <= len(b):
            ts, ms, fix, lat, ns, lon, ew, spd, trk, alt = struct.unpack_from("<QHcdcdcddd", b, j)
            if not (1.3e9 < ts < 2.5e9 and fix in b"AV" and ns in b"NS" and ew in b"EW"):
                break
            run.append((j, ts + ms / 1000, fix, lat * (1 if ns == b"N" else -1), lon * (1 if ew == b"E" else -1), alt))
            j += 53
        if len(run) > len(best):
            best = run
    pts = [r for r in best if r[2] == b"A" and (r[3] or r[4]) and abs(r[3]) <= 90 and abs(r[4]) <= 180]
    if len(pts) < 2:
        return None
    e0, e1 = pts[0][1], pts[-1][1]
    period = (e1 - e0) / (len(pts) - 1)
    start = e0 - period / 2
    if duration and abs((e1 - e0) - duration) < 4:            # 기록이 영상 전체에 걸쳐 있으면 양 끝 평균
        start = (start + (e1 + period / 2 - duration)) / 2
    return dict(source="insv", model="Insta360", pts=[dict(t=e - start, lat=la, lon=lo, abs=al, rel=None) for _, e, _, la, lo, al in pts])


def raw360_frames(info, interval: float, side: int, cancel=lambda: False, progress=lambda f: None, min_move_m: float = 0.0):
    """구간마다 가장 선명한 순간의 렌즈 2개 화면 → (t, [렌즈0, 렌즈1] RGB 배열(side×side), gps).
    1차: 렌즈0 만 풀어 구간별 선명한 시각을 고름 · 2차: 두 렌즈를 풀어 그 시각의 화면만 꺼냄."""
    track = info.get("track")
    dur = info["duration"] or 1
    stride = max(1, round((info.get("fps") or 30) / 10))
    picks, last_gps = [], None
    if info.get("vsrc") == "os":
        yield from _os_raw360_frames(info, interval, side, cancel, progress, min_move_m)
        return
    with _open_video(info["path"]) as c:
        st = next(s for s in c.streams.video if s.index == info["streams"][0])
        st.thread_type = "AUTO"
        win, best, k = 0, None, 0
        for fr in c.decode(st):
            if cancel():
                return
            t = float(fr.time or 0.0)
            w = int(t // interval)
            if w != win and best is not None:
                picks.append(best); best = None
            win = w; k += 1
            if k % stride and best is not None:
                continue
            g = fr.reformat(width=320, height=320 if info["layout"] == "dual" else 160, format="gray").to_ndarray()
            s = _sharpness(g)
            if best is None or s > best[0]:
                best = (s, t)
            progress(0.5 * min(1.0, t / dur))
        if best is not None:
            picks.append(best)
    want = {}
    for _, t in picks:
        gps = track_at(track, t) if track else None
        if gps and last_gps and min_move_m > 0 and _moved_m(gps, last_gps) < min_move_m:
            continue
        last_gps = gps or last_gps
        want[round(t * 1000)] = (t, gps)
    if not want:
        return
    pend = {}
    with _open_video(info["path"]) as c:
        sts = [next(s for s in c.streams.video if s.index == ix) for ix in info["streams"]]
        for s in sts:
            s.thread_type = "AUTO"
        for pk in c.demux(*sts):
            if cancel():
                return
            for fr in pk.decode():
                key = round(float(fr.time or 0.0) * 1000)
                if key not in want:
                    continue
                lens = info["streams"].index(pk.stream.index)
                if info["layout"] == "dual":
                    pend.setdefault(key, {})[lens] = fr.reformat(width=side, height=side, format="rgb24").to_ndarray()
                else:
                    a = fr.reformat(width=2 * side, height=side, format="rgb24").to_ndarray()
                    pend[key] = {0: a[:, :side].copy(), 1: a[:, side:].copy()}
                if len(pend.get(key, {})) == 2:
                    t, gps = want[key]
                    p = pend.pop(key)
                    progress(0.5 + 0.5 * min(1.0, t / dur))
                    yield t, [p[0], p[1]], gps


def _os_raw360_frames(info, interval, side, cancel, progress, min_move_m):
    """H.265 360 원본(운영체제 해독기) — raw360_frames 와 같은 두 단계."""
    dur = info["duration"] or 1
    stride = max(1, round((info.get("fps") or 30) / 10))
    dual = info["layout"] == "dual"
    picks = _sharp_times(info["path"], info["streams"][0], (320, 320 if dual else 160), interval, stride, dur, cancel, progress, 0.5)
    if not picks:
        return
    want = _moved(picks, info.get("track"), min_move_m)
    n = len(info["streams"])
    it = osmedia.frames(info["path"], info["streams"], size=(side, side) if dual else (2 * side, side), times=[t for t, _ in want])
    for t, gps in want:
        got = {}
        for _ in range(n):
            r = next(it, None)
            if r is None:
                return
            got[r[1]] = r[2]
        if cancel():
            return
        if dual:
            if len(got) < 2:
                continue
            p = [got[k] for k in info["streams"]]
        else:
            a = got[info["streams"][0]]
            p = [a[:, :side].copy(), a[:, side:].copy()]
        progress(0.5 + 0.5 * min(1.0, t / dur))
        yield t, p, gps


def fish_mask(side: int, f: float, max_deg: float = FISH_MAX_DEG):
    """렌즈 중심에서 max_deg 안쪽(등거리 투영 가정)만 255."""
    r = f * math.radians(max_deg)
    y, x = np.ogrid[:side, :side]
    return (((x + 0.5 - side / 2) ** 2 + (y + 0.5 - side / 2) ** 2 <= r * r) * 255).astype(np.uint8)
