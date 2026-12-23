"""
HEIC · HEIF 사진(아이폰 등) 읽기 — Pillow 에 형식을 등록해 Image.open 이 JPG 처럼 열게 함

  · 파일의 항목 정보(meta 상자)로 '본 사진'을 고름 — 섬네일 · 깊이 · 게인맵 · 다른 장은 건드리지 않음
  · 타일(grid)은 파일에 적힌 순서대로 이어 붙이고, 타일이 없는 한 장짜리도 읽음. 8 · 10 · 12비트
  · HEVC 풀기는 이미 들어 있는 PyAV(FFmpeg 소프트웨어 디코더) — 운영체제 코덱 · 유료 확장이 필요 없음
  · 색은 sRGB 로(Display P3 등 ICC 또는 nclx)
  · 회전: 픽셀은 저장된 방향 그대로 두고 EXIF 방향 값에 irot · imir 를 적음 — 카메라 JPG 와 같은 상태(가로 · 세로 사진의
    픽셀 크기가 같아 한 카메라로 묶임). HEIF 는 irot · imir 만 따르므로 원래 EXIF 방향 값은 덮어씀(두 번 돌지 않게)
"""
from __future__ import annotations

import io
import os
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageFile

BRANDS = {b"heic", b"heix", b"heim", b"heis", b"hevc", b"hevx", b"mif1", b"msf1"}
MAX_PIXELS = 250_000_000
MAX_META = 64 << 20
SEG_MAX = 65000                    # JPEG 한 조각(APP1)에 들어가는 크기


class HeicError(ValueError):
    """읽지 못한 까닭(화면에 보일 문장)."""


def _tr(ko, en):
    try:
        from hd_i18n import tr
    except ImportError:
        return en
    return tr(ko, en)


def _broken():
    return HeicError(_tr("HEIC 파일이 깨졌거나 끝까지 받지 못했습니다", "the HEIC file is damaged or incomplete"))


# ───────────────────────── 파일 구조 ─────────────────────────
class _Reader:
    def __init__(self, b):
        self.b, self.o = b, 0

    def u(self, n):
        if self.o + n > len(self.b):
            raise _broken()
        v = int.from_bytes(self.b[self.o:self.o + n], "big"); self.o += n
        return v

    def take(self, n):
        if self.o + n > len(self.b):
            raise _broken()
        v = self.b[self.o:self.o + n]; self.o += n
        return v

    def cstr(self):
        e = self.b.find(b"\0", self.o)
        e = len(self.b) if e < 0 else e
        v = self.b[self.o:e]; self.o = e + 1
        return v


def _boxes(b):
    out, o = [], 0
    while o + 8 <= len(b):
        size, typ, hdr = int.from_bytes(b[o:o + 4], "big"), b[o + 4:o + 8], 8
        if size == 1:
            size, hdr = int.from_bytes(b[o + 8:o + 16], "big"), 16
        elif size == 0:
            size = len(b) - o
        if size < hdr or o + size > len(b):
            break
        out.append((typ, b[o + hdr:o + size]))
        o += size
    return out


def _full(b):
    """버전 · 플래그 있는 상자 → (버전, 플래그, 나머지 읽개)."""
    r = _Reader(b)
    return r.u(1), r.u(3), r


class Heif:
    """머리(ftyp · meta)만 읽음. 사진 데이터는 item() 으로 그때그때."""

    def __init__(self, fp):
        self.fp = fp
        fp.seek(0, 2); self.size = fp.tell()
        self.brands, meta, off = set(), None, 0
        while off + 8 <= self.size and meta is None:
            fp.seek(off); h = fp.read(16)
            n, typ, hdr = int.from_bytes(h[:4], "big"), h[4:8], 8
            if n == 1:
                n, hdr = int.from_bytes(h[8:16], "big"), 16
            elif n == 0:
                n = self.size - off
            if n < hdr:
                raise _broken()
            if typ in (b"ftyp", b"meta"):
                if n > MAX_META or off + n > self.size:
                    raise _broken()
                fp.seek(off + hdr); body = fp.read(n - hdr)
                if typ == b"ftyp":
                    self.brands = {body[:4]} | {body[i:i + 4] for i in range(8, len(body) - 3, 4)}
                else:
                    meta = body
            off += n
        if meta is None:
            raise _broken()
        self.items, self.loc, self.refs, self.props, self.assoc, self.idat, self.primary = {}, {}, [], [], {}, b"", None
        for typ, b in _boxes(meta[4:]):
            f = {b"pitm": self._pitm, b"iinf": self._iinf, b"iloc": self._iloc, b"iref": self._iref, b"iprp": self._iprp}.get(typ)
            if f:
                f(b)
            elif typ == b"idat":
                self.idat = b
        if self.primary not in self.items:
            raise _broken()

    def _pitm(self, b):
        v, _, r = _full(b)
        self.primary = r.u(2 if v == 0 else 4)

    def _iinf(self, b):
        v, _, r = _full(b)
        r.u(2 if v == 0 else 4)
        for typ, e in _boxes(b[r.o:]):
            if typ != b"infe":
                continue
            ev, _, q = _full(e)
            if ev < 2:
                continue
            i = q.u(2 if ev == 2 else 4); q.u(2)
            t = q.take(4); q.cstr()
            self.items[i] = (t, q.cstr() if t == b"mime" else b"")

    def _iloc(self, b):
        v, _, r = _full(b)
        a, c = r.u(1), r.u(1)
        so, sl, sb, si = a >> 4, a & 15, c >> 4, (c & 15) if v in (1, 2) else 0
        for _ in range(r.u(2 if v < 2 else 4)):
            i = r.u(2 if v < 2 else 4)
            method = r.u(2) & 15 if v in (1, 2) else 0
            r.u(2); base = r.u(sb)
            ext = []
            for _ in range(r.u(2)):
                r.u(si)
                o = r.u(so); ext.append((base + o, r.u(sl)))
            self.loc[i] = (method, ext)

    def _iref(self, b):
        v, _, r = _full(b)
        n = 2 if v == 0 else 4
        for typ, e in _boxes(b[r.o:]):
            q = _Reader(e)
            src = q.u(n)
            self.refs.append((typ, src, [q.u(n) for _ in range(q.u(2))]))

    def _iprp(self, b):
        for typ, e in _boxes(b):
            if typ == b"ipco":
                self.props = _boxes(e)
            elif typ == b"ipma":
                v, fl, r = _full(e)
                for _ in range(r.u(4)):
                    i = r.u(2 if v < 1 else 4)
                    a = self.assoc.setdefault(i, [])
                    for _ in range(r.u(1)):
                        a.append(r.u(2) & 0x7FFF if fl & 1 else r.u(1) & 0x7F)

    def props_of(self, i):
        return [self.props[k - 1] for k in self.assoc.get(i, []) if 0 < k <= len(self.props)]

    def prop(self, i, typ):
        return next((b for t, b in self.props_of(i) if t == typ), None)

    def ref(self, typ, src):
        return next((to for t, s, to in self.refs if t == typ and s == src), [])

    def item(self, i):
        method, ext = self.loc.get(i, (None, None))
        if method not in (0, 1):
            raise _broken()
        out = []
        for o, n in ext:
            end = self.size if method == 0 else len(self.idat)
            n = n or end - o
            if o < 0 or n < 0 or o + n > end:
                raise _broken()
            if method == 1:
                out.append(self.idat[o:o + n])
            else:
                self.fp.seek(o); out.append(self.fp.read(n))
        return b"".join(out)

    def ispe(self, i):
        b = self.prop(i, b"ispe")
        if not b or len(b) < 12:
            raise _broken()
        return struct.unpack(">II", b[4:12])


# ───────────────────────── 방향 ─────────────────────────
_T = np.arange(4).reshape(2, 2)
_EXIF_OPS = {1: _T, 2: np.fliplr(_T), 3: np.rot90(_T, 2), 4: np.flipud(_T), 5: _T.T, 6: np.rot90(_T, -1),
             7: np.rot90(_T, 2).T, 8: np.rot90(_T, 1)}


def _orientation(props):
    """irot(반시계 90° 배수) · imir(0 = 위아래, 1 = 좌우)를 적힌 순서대로 → 같은 뜻의 EXIF 방향 값."""
    a = _T
    for typ, b in props:
        if typ == b"irot" and b:
            a = np.rot90(a, b[0] & 3)
        elif typ == b"imir" and b:
            a = np.fliplr(a) if b[0] & 1 else np.flipud(a)
    return next(k for k, m in _EXIF_OPS.items() if np.array_equal(a, m))


def _exif_with_orientation(tiff, orientation):
    """EXIF(TIFF 부분)의 방향 값만 그 자리에서 바꿈 — GPS · 노출 · 제조사 기록은 바이트 그대로."""
    if tiff and tiff[:2] in (b"II", b"MM"):
        en = "<" if tiff[:2] == b"II" else ">"
        try:
            o = struct.unpack_from(en + "I", tiff, 4)[0]
            for k in range(struct.unpack_from(en + "H", tiff, o)[0]):
                p = o + 2 + k * 12
                tag, typ = struct.unpack_from(en + "HH", tiff, p)
                if tag == 0x0112 and typ == 3:
                    b = bytearray(tiff)
                    struct.pack_into(en + "H", b, p + 8, orientation)
                    tiff = bytes(b)
                    break
            else:
                if orientation != 1:
                    raise LookupError
            if len(tiff) <= SEG_MAX:
                return b"Exif\0\0" + tiff
        except (struct.error, LookupError):
            pass
    ex = Image.Exif()
    if tiff:
        try:
            ex.load(b"Exif\0\0" + tiff)
            sub = ex.get_ifd(0x8769)
            ex.get_ifd(0x8825)
            if len(tiff) > SEG_MAX:
                sub.pop(0x927C, None)      # 제조사 기록이 커서 JPG 에 못 들어가면 그것만 뺌
        except Exception:  # noqa: BLE001
            ex = Image.Exif()
    elif orientation == 1:
        return None
    ex[0x0112] = orientation
    b = ex.tobytes()
    return b if len(b) <= SEG_MAX + 8 else None


# ───────────────────────── 화소 ─────────────────────────
def _decode(hvcc, data):
    """HEVC 한 장 → (평면 [Y, Cb, Cr], 비트 수, 색 정보)."""
    import av
    try:
        c = av.CodecContext.create("hevc", "r")
        c.extradata = hvcc
        c.thread_count = 1
        frames = c.decode(av.Packet(data)) + c.decode(None)
    except (av.FFmpegError, ValueError) as e:
        raise _broken() from e
    if not frames:
        raise _broken()
    f = frames[0]
    if f.is_corrupt:
        raise _broken()
    comps = f.format.components
    bits = comps[0].bits
    if not f.format.is_planar and len(comps) > 1 or f.format.is_rgb:
        raise HeicError(_tr(f"지원하지 않는 HEIC 화소 형식입니다({f.format.name})", f"unsupported HEIC pixel format ({f.format.name})"))
    dt = np.dtype("u1" if bits == 8 else "<u2")
    planes = [np.frombuffer(p, dt).reshape(-1, p.line_size // dt.itemsize)[:p.height, :p.width].copy() for p in f.planes[:3]]
    full = f.format.name.startswith("yuvj") or int(f.color_range) != 1     # 적혀 있지 않으면 전체 범위(HEIF 기본)
    return planes, bits, (int(f.colorspace), full)


_KR_KB = {1: (0.2126, 0.0722), 9: (0.2627, 0.0593), 10: (0.2627, 0.0593), 4: (0.30, 0.11), 7: (0.212, 0.087)}   # 그 밖 = BT.601


def _to_rgb(planes, bits, matrix, full, w, h):
    """YCbCr → RGB 8비트. 색 평면은 타일을 다 이어 붙인 뒤 늘려 이음매가 없음."""
    top = (1 << bits) - 1
    s = 1 << (bits - 8)
    y0, yr, cr = (0, top, top) if full else (16 * s, 219 * s, 224 * s)
    lut = ((np.arange(top + 1, dtype=np.float32) - y0) * (255.0 / yr))
    Y = planes[0]
    out = np.empty((h, w, 3), np.uint8)
    if len(planes) < 3:
        out[:] = np.clip(lut[Y[:h, :w]] + 0.5, 0, 255).astype(np.uint8)[..., None]
        return out
    kr, kb = _KR_KB.get(matrix, (0.299, 0.114))
    kg = 1 - kr - kb
    clut = (np.arange(256, dtype=np.float32) * (top / 255.0) - (1 << (bits - 1))) * (255.0 / cr)
    C = []
    for p in planes[1:3]:
        if bits > 8:
            p = np.clip(p.astype(np.float32) * (255.0 / top) + 0.5, 0, 255).astype(np.uint8)
        im = Image.fromarray(p)
        if im.size != (Y.shape[1], Y.shape[0]):
            im = im.resize((Y.shape[1], Y.shape[0]), Image.BILINEAR)
        C.append(np.asarray(im))

    def rows(a):
        b = min(h, a + 256)
        y, u, v = lut[Y[a:b, :w]], clut[C[0][a:b, :w]], clut[C[1][a:b, :w]]
        for k, x in enumerate((y + 2 * (1 - kr) * v, y - (2 * kb * (1 - kb) / kg) * u - (2 * kr * (1 - kr) / kg) * v, y + 2 * (1 - kb) * u)):
            out[a:b, :, k] = np.clip(x + 0.5, 0, 255).astype(np.uint8)
    with ThreadPoolExecutor(_threads()) as ex:
        list(ex.map(rows, range(0, h, 256)))
    return out


def _threads():
    return max(1, min(8, (os.cpu_count() or 2) - 1))


# nclx 원색 → 선형 sRGB
_TO_SRGB = {12: ((1.2249401, -0.2249404, 0.0), (-0.0420569, 1.0420571, 0.0), (-0.0196376, -0.0786361, 1.0982735)),
            9: ((1.6604910, -0.5876411, -0.0728499), (-0.1245505, 1.1328999, -0.0083494), (-0.0181508, -0.1005789, 1.1187297))}


def icc_to_srgb(im, icc):
    """RGB 사진을 색 프로파일대로 sRGB 로. 프로파일을 못 쓰면 그대로."""
    from PIL import ImageCms
    try:
        src = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        if "srgb" in (ImageCms.getProfileDescription(src) or "").lower():
            return im
        return ImageCms.profileToProfile(im, src, ImageCms.createProfile("sRGB"),
                                         renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC, outputMode="RGB")
    except (ImageCms.PyCMSError, OSError):
        return im


def _color_to_srgb(rgb, icc, primaries):
    if icc:
        return icc_to_srgb(Image.fromarray(rgb), icc)
    if primaries in _TO_SRGB:
        m = np.array(_TO_SRGB[primaries], np.float32)
        x = np.arange(256) / 255.0
        lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)
        x = np.arange(4096) / 4095.0
        enc = np.clip(np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055) * 255 + 0.5, 0, 255).astype(np.uint8)
        for a in range(0, rgb.shape[0], 256):
            v = lin[rgb[a:a + 256]] @ m.T
            rgb[a:a + 256] = enc[(np.clip(v, 0, 1) * 4095 + 0.5).astype(np.int32)]
    return Image.fromarray(rgb)


# ───────────────────────── 본 사진 ─────────────────────────
class _Photo:
    def __init__(self, fp):
        self.h = h = Heif(fp)
        i, seen = h.primary, []
        extra = []                                          # 겉 항목에 붙은 회전 등
        while h.items[i][0] in (b"iden", b"tmap"):          # 겉만 있는 항목 → 바탕 사진
            to = h.ref(b"dimg", i)
            if not to or to[0] in seen or to[0] not in h.items:
                raise _broken()
            if h.items[i][0] == b"iden":
                extra = [p for p in h.props_of(i) if p[0] in (b"irot", b"imir")] + extra
            seen.append(i); i = to[0]
        self.id, typ = i, h.items[i][0]
        if typ == b"grid":
            d = _Reader(h.item(i))
            d.u(1); n = 4 if d.u(1) & 1 else 2
            self.rows, self.cols = d.u(1) + 1, d.u(1) + 1
            self.w, self.hh = d.u(n), d.u(n)
            self.tiles = h.ref(b"dimg", i)
            if len(self.tiles) != self.rows * self.cols:
                raise _broken()
        else:
            self.rows = self.cols = 1
            self.w, self.hh = h.ispe(i)
            self.tiles = [i]
        bad = {h.items.get(t, (b"????",))[0] for t in self.tiles} - {b"hvc1", b"hev1"}
        if bad:
            k = b"".join(sorted(bad)[:1]).decode("latin1")
            if k == "av01" and b"avif" in h.brands:
                raise SyntaxError("AVIF")                   # Pillow 의 AVIF 읽기에 맡김
            raise HeicError(_tr(f"지원하지 않는 HEIC 종류입니다({k})", f"unsupported kind of HEIC ({k})"))
        if not (0 < self.w * self.hh <= MAX_PIXELS):
            raise _broken()
        props = h.props_of(i)
        self.orientation = _orientation(props + extra)
        self.icc, self.nclx = None, None
        for t, b in props + h.props_of(self.tiles[0]):
            if t == b"colr" and b[:4] in (b"prof", b"rICC") and not self.icc:
                self.icc = b[4:]
            elif t == b"colr" and b[:4] == b"nclx" and len(b) >= 11 and not self.nclx:
                self.nclx = struct.unpack(">HHH", b[4:10]) + (bool(b[10] & 0x80),)
        if self.nclx and self.nclx[1] in (16, 18) and not self.icc:
            raise HeicError(_tr("HDR(PQ · HLG) 사진은 읽지 못합니다 — 카메라에서 일반(SDR)으로 찍거나 JPG 로 바꿔 넣어 주세요",
                                "HDR (PQ/HLG) photos cannot be read — shoot in SDR or convert to JPG"))
        self.box = (0, 0, self.w, self.hh)
        clap = h.prop(i, b"clap")
        if clap and len(clap) >= 32:
            v = struct.unpack(">IIIIiIiI", clap[:32])
            if all(v[1::2]):
                cw, ch, ox, oy = (v[k] / v[k + 1] for k in (0, 2, 4, 6))
                x, y = round((self.w - cw) / 2 + ox), round((self.hh - ch) / 2 + oy)
                cw, ch = round(cw), round(ch)
                if x >= 0 and y >= 0 and cw > 0 and ch > 0 and x + cw <= self.w and y + ch <= self.hh:
                    self.box = (x, y, x + cw, y + ch)

    def _linked(self, want):
        """본 사진을 설명하는(cdsc) 항목의 내용. 어느 사진 것인지 적혀 있지 않으면 하나뿐일 때만."""
        ids = [k for k, v in self.h.items.items() if want(v)]
        mine = [k for k in ids if any(t == b"cdsc" and s == k and (self.id in to or self.h.primary in to) for t, s, to in self.h.refs)]
        k = mine[0] if mine else ids[0] if len(ids) == 1 and not self.h.ref(b"cdsc", ids[0]) else None
        try:
            return self.h.item(k) if k is not None else b""
        except HeicError:
            return b""

    def exif(self):
        b = self._linked(lambda v: v[0] == b"Exif")
        if len(b) > 4:
            b = b[4 + int.from_bytes(b[:4], "big"):]
        return _exif_with_orientation(b if b[:2] in (b"II", b"MM") else b"", self.orientation)

    def xmp(self):
        b = self._linked(lambda v: v[0] == b"mime" and v[1].lower() == b"application/rdf+xml")
        return b if len(b) <= SEG_MAX else b""

    def decode(self):
        h = self.h
        jobs = [(h.prop(t, b"hvcC"), h.item(t)) for t in self.tiles]
        if any(not c for c, _ in jobs):
            raise _broken()
        planes, bits, color = _decode(*jobs[0])
        if len(jobs) > 1:
            th, tw = planes[0].shape
            if tw * self.cols < self.w or th * self.rows < self.hh or tw * self.cols * th * self.rows > 2 * MAX_PIXELS:
                raise _broken()
            whole = [np.zeros((p.shape[0] * self.rows, p.shape[1] * self.cols), p.dtype) for p in planes]

            def put(k, ps):
                r, c = divmod(k, self.cols)
                for W, p, p0 in zip(whole, ps, planes):
                    if p.shape != p0.shape or p.dtype != p0.dtype:
                        raise _broken()
                    W[r * p.shape[0]:(r + 1) * p.shape[0], c * p.shape[1]:(c + 1) * p.shape[1]] = p
            put(0, planes)
            with ThreadPoolExecutor(_threads()) as ex:
                list(ex.map(lambda k: put(k, _decode(*jobs[k])[0]), range(1, len(jobs))))
            planes = whole
        elif planes[0].shape[0] < self.hh or planes[0].shape[1] < self.w:
            raise _broken()
        matrix, full = color
        if self.nclx:
            if self.nclx[2] != 2:
                matrix = self.nclx[2]
            full = self.nclx[3]
        rgb = _to_rgb(planes, bits, matrix, full, self.w, self.hh)
        x0, y0, x1, y1 = self.box
        rgb = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        return _color_to_srgb(rgb, self.icc, self.nclx[0] if self.nclx else 0)


class HeicImageFile(ImageFile.ImageFile):
    format = "HEIC"
    format_description = "HEIC / HEIF"

    def _open(self):
        self._photo = p = _Photo(self.fp)
        self._size = (p.box[2] - p.box[0], p.box[3] - p.box[1])
        self._mode = "RGB"
        exif, xmp = p.exif(), p.xmp()
        if exif:
            self.info["exif"] = exif
        if xmp:
            self.info["xmp"] = xmp
        self.tile = []

    def load(self):
        if self._photo is not None:
            im = self._photo.decode()
            self._photo = None
            if self.fp and getattr(self, "_exclusive_fp", False):
                self.fp.close()
            self.fp = io.BytesIO(im.tobytes())
            self.tile = [ImageFile._Tile("raw", (0, 0) + self.size, 0, "RGB")]
        return super().load()


def _accept(head):
    return head[4:8] == b"ftyp" and head[8:12] in BRANDS


def register():
    if HeicImageFile.format not in Image.OPEN:
        Image.register_open(HeicImageFile.format, HeicImageFile, _accept)
        Image.register_extensions(HeicImageFile.format, [".heic", ".heif"])
