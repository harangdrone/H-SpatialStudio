"""
H.265(HEVC) 영상과 HEIC 사진 읽기 — 운영체제 해독기만 씀. H.265 를 푸는 곳은 이 파일 하나

  · 맥: AVFoundation · ImageIO, 윈도: Media Foundation · WIC — 옆에 둔 작은 프로그램 hs-media 가 풀어서 넘겨 줌
  · Studio 에 든 FFmpeg(PyAV)에는 H.265 해독기가 없음. 이 컴퓨터가 못 풀면 까닭을 알림 — 다른 길로 풀지 않음
  · hs-media 출력: 기록마다 [시각 f64 · 트랙 u32 · 너비 u32 · 높이 u32 · 채널 u32] + 화소
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HEVC_FOURCC = {"hvc1", "hev1", "dvh1", "dvhe"}
_HEAD = struct.Struct("<dIIII")


class OSMediaError(RuntimeError):
    """이 컴퓨터에서 읽지 못함. 글 = 화면에 보일 까닭."""


def tr(ko: str, en: str) -> str:
    try:
        from hd_i18n import tr as t
    except ImportError:
        return en
    return t(ko, en)


def no_h265() -> str:
    return tr("이 PC에서는 H.265 영상을 열 수 없습니다. H.264로 바꿔서 다시 넣어 주세요.",
              "This PC cannot open H.265 video. Convert it to H.264 and add it again.")


def no_h265_for(w: int, h: int) -> str:
    """H.265 영상을 못 연 까닭 — 윈도의 해독기는 4096×2304 보다 큰 영상을 그래픽카드 해독기로만 읽음."""
    if sys.platform.startswith("win") and (w > 4096 or h > 2304):
        return tr(f"이 영상({w}×{h})은 이 PC의 H.265 해독기가 읽을 수 있는 크기를 넘습니다. 그래픽카드 드라이버를 최신으로 올리거나, "
                  "카메라 앱에서 3840×2160 이하 또는 H.264로 내보내 다시 넣어 주세요.",
                  f"This video ({w}×{h}) is larger than the H.265 decoder of this PC can read. Update the graphics driver, "
                  "or export it from the camera app at 3840×2160 or smaller, or as H.264, and add it again.")
    return no_h265()


def no_heic() -> str:
    if sys.platform.startswith("win"):
        return tr("이 PC에서는 HEIC 사진을 열 수 없습니다 — Microsoft Store 의 'HEVC 비디오 확장'과 'HEIF 이미지 확장'을 설치하거나 JPG 로 바꿔서 넣어 주세요",
                  "This PC cannot open HEIC photos — install 'HEVC Video Extensions' and 'HEIF Image Extensions' from the Microsoft Store, or convert the photos to JPG")
    return tr("이 PC에서는 HEIC 사진을 열 수 없습니다 — JPG 로 바꿔서 넣어 주세요", "This PC cannot open HEIC photos — convert them to JPG")


def turns_photos() -> bool:
    """운영체제 해독기가 HEIC 의 회전 · 뒤집기 표시를 적용한 화소를 주는가(윈도). 맥은 저장된 방향 그대로 줌."""
    return sys.platform.startswith("win")


def find() -> str | None:
    import engines
    return engines.find_media()


NOTE = None        # 부르는 쪽이 함수를 넣어 두면, 프로그램이 일을 마치며 적은 글(어느 해독기 · 그래픽카드로 풀었는지)을 넘겨줌


def _start(args, env=None):
    exe = find()
    if not exe:
        raise OSMediaError(tr("운영체제 해독기를 부르는 프로그램(hs-media)이 없습니다", "the helper program (hs-media) is missing"))
    flags = subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0
    return subprocess.Popen([exe, *map(str, args)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, creationflags=flags, env=env)


def _read(f, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        b = f.read(n - len(out))
        if not b:
            break
        out += b
    return bytes(out)


def _records(p):
    """(시각, 트랙, 배열)을 차례로. 끝까지 못 읽으면 OSMediaError(프로그램이 적은 까닭)."""
    try:
        while True:
            h = _read(p.stdout, _HEAD.size)
            if len(h) < _HEAD.size:
                break
            t, track, w, hh, c = _HEAD.unpack(h)
            n = w * hh * c
            b = _read(p.stdout, n)
            if len(b) < n:
                break
            a = np.frombuffer(b, np.uint8)
            yield t, track, a.reshape(hh, w) if c == 1 else a.reshape(hh, w, c)
        said = (p.stderr.read() or b"").decode("utf-8", "replace").strip()[:300]
        if p.wait() != 0:
            raise OSMediaError(said or "hs-media failed")
        if said and NOTE:
            try:
                NOTE(said)
            except Exception:  # noqa: BLE001
                pass
    finally:
        if p.poll() is None:
            p.kill()
        for s in (p.stdout, p.stderr):
            try:
                s.close()
            except OSError:
                pass


def probe(path) -> list:
    """영상 트랙 목록 [{id, codec(fourcc), width, height, duration, fps, rotation(시계 방향 도), decodable}] — 순서 = frames 의 트랙 번호."""
    p = _start(["probe", path])
    out, err = p.communicate()
    if p.returncode != 0:
        raise OSMediaError(err.decode("utf-8", "replace").strip()[:300] or "hs-media failed")
    return json.loads(out.decode("utf-8"))["tracks"]


def frames(path, tracks, size=None, gray: bool = False, every: int = 1, times=None):
    """프레임 (시각, 트랙 번호, 배열). times 가 있으면 그 시각의 프레임만(시각마다 · 트랙마다 한 장), 없으면 every 장마다 한 장."""
    w, h = size or (0, 0)
    args = ["frames", path, ",".join(str(t) for t in tracks), int(w), int(h), int(bool(gray)), max(1, int(every))]
    tmp = None
    try:
        if times is not None:
            fd, tmp = tempfile.mkstemp(suffix=".txt", prefix="hs-times-")
            with os.fdopen(fd, "w") as f:
                f.write("\n".join(f"{t:.6f}" for t in times))
            args.append("@" + tmp)
        n = 0
        try:
            for rec in _records(_start(args)):
                n += 1
                yield rec
        except OSMediaError:
            # 윈도: 큰 영상은 그래픽카드 길을 먼저 씀. 그 길로 열렸지만 한 장도 못 읽고 멈추면 예전 방식으로 한 번 더
            if n or not sys.platform.startswith("win") or os.environ.get("HS_MEDIA_DECODE"):
                raise
            yield from _records(_start(args, env={**os.environ, "HS_MEDIA_DECODE": "plain"}))
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def image(path) -> np.ndarray:
    """사진 한 장 → RGB 배열(파일의 색 그대로 · 돌리지 않음)."""
    for _, _, a in _records(_start(["image", path])):
        return a.copy() if a.ndim == 3 else np.repeat(a[..., None], 3, axis=2)
    raise OSMediaError("hs-media failed")
