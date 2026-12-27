"""
사진 폴더 → 3DGS(H-Space 용 PLY + H-Spatial 지도용 tiles/) 처리 단계

  1 사진 준비     긴 변을 프리셋 크기로 줄여 작업 폴더에 복사 (EXIF·GPS 유지)
  2 특징점 찾기   COLMAP feature_extractor (NVIDIA 면 GPU)
  3 사진 맞추기   GPS 사진이 대부분이면 가까운 사진끼리만(spatial), 아니면 모두 서로(exhaustive)·순서대로(sequential)
  4 위치 계산     COLMAP global_mapper (실패하면 mapper)
  5 왜곡 보정     image_undistorter → PINHOLE (360 원본 어안은 fisheye.make_dataset 으로 렌즈마다 7방향 일반 사진)
  6 3DGS 학습     Brush (진행률은 중간 저장 파일로 계산)
  7 마무리        hd-recon: 바닥 수평·GPS 위치·잡티 정리·지도용 폴더
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from engines import IS_WIN, app_dir, brush_flags, colmap_env, find_brush, find_colmap, gpu_memory_gb, gpu_total_gb, has_nvidia, colmap_that_starts, feature_threads, MEMORY_CODES

HERE = Path(__file__).resolve().parent
for cand in (HERE / "recon", HERE.parent / "recon"):
    if cand.is_dir():
        sys.path.insert(0, str(cand))
        break
from hd_align import read_gps  # noqa: E402
from hd_i18n import tr  # noqa: E402
from hd_finish import finish  # noqa: E402

import extensions  # noqa: E402
import fisheye  # noqa: E402
import media  # noqa: E402
from media import IMG_EXT, VID_EXT  # noqa: E402,F401  (studio.py 에서 씀)

EXPOSURE_SPREAD_ON = 1.0      # 스톱 — 이보다 노출이 퍼진 사진 묶음이면 사진별 밝기 보정 (HGC 드론 0.6스톱: 효과 없음)
def engine_splat_cap(long_px: float, penalty: bool = False, log=None, pano: bool = False, limit: int | None = None) -> int | None:
    """상한 식(엔진 문서 4-3): (0.8 × 그래픽 메모리 GB − 1.0)e9 ÷ 가우시안 하나당 바이트, 최소 30만.
    - 윈도·리눅스(NVIDIA, 카드 메모리): 1,900 B, 계수 없음(벌점·360 상관없이) — 대표 승인 2026-12-16(엔진 세션 제안: 12-16 윈도
      E392 470만 체크포인트만 23.68 dB·멈춤 없음). 12 GB → 452만, 8 GB → 284만, 16 GB → 621만.
    - 맥(Metal, 그래픽 메모리 = RAM × 0.67): 맥 시험 전까지 예전 그대로 2,700 B, 360 입력 + 벌점일 때만 계수 0.7(벌점이 360 에서는
      200만~250만에서 스스로 멈춤) — 일반 사진은 벌점이 있어도 늘어나는 속도가 거의 같아 상한을 올리면 안 됨.
    사진 수·학습 사진 크기는 넣지 않음 — 멈추는 개수는 장면·학습 단계가 정함(사진이 가장 큰 교량이 가장 많이 감). long_px 는 기록에만.
    식은 '대부분 장면' 어림이고 나머지는 실행 중 장치(새 엔진 --gpu-mem-budget·체크포인트·이어서 학습)로 지킴. 메모리를 모르면 None."""
    gb = gpu_total_gb()
    if not gb:
        return None
    if sys.platform == "darwin":
        k = 0.7 if (penalty and pano) else 1.0
        per = 2700.0 * k
    else:
        k, per = 1.0, 1900.0
    cap = int(max((0.8 * gb - 1.0) * 1e9 / per, 300_000))
    if log:
        shown = min(cap, limit) if limit else cap          # 화면 글은 실제로 쓰는 상한(품질 상한이 더 작으면 그 값)
        by_ko = " (이 품질의 상한)" if limit and limit < cap else ""
        by_en = " (the limit of this quality)" if limit and limit < cap else ""
        log(tr(f"   그래픽 메모리 {gb:.1f} GB · 학습 사진 긴 변 {long_px:.0f} px" + (" · 360 + 벌점" if k < 1 else " · 벌점" if penalty else "") + f" → 가우시안 최대 {shown / 1e6:.2f}백만 개{by_ko}",
               f"   GPU memory {gb:.1f} GB · training long side {long_px:.0f} px" + (" · 360 + penalty" if k < 1 else " · penalty" if penalty else "") + f" → at most {shown / 1e6:.2f} million splats{by_en}"))
    return cap


def penalty_on(args) -> bool:
    """--opacity-reg/--scale-reg 를 0 보다 크게 주면 벌점 학습(맥에서 360 입력이면 상한 식 계수 0.7)."""
    args = list(args)
    for i, a in enumerate(args):
        k, _, v = a.partition("=")
        if k in ("--opacity-reg", "--scale-reg"):
            v = v or (args[i + 1] if i + 1 < len(args) else "0")
            try:
                if float(v) > 0:
                    return True
            except ValueError:
                pass
    return False


PENALTY_ARGS = ("--opacity-reg", "0.01", "--scale-reg", "0.01")


def default_penalty_args(pano: bool, flags, extra=()) -> list[str]:
    """벌점 기본값(대표 결정 2026-12-14): 360 입력(펼친 360 사진·영상, 원본 어안)일 때만 켬, 일반 사진은 끔 — 일반 사진은 다음 윈도
    짝 시험 결과를 보고 정함. 엔진 기본값은 0 그대로이고 Studio 가 넘김. HD_STUDIO_PENALTY=1|0(시험용)이면 입력과 상관없이 켬·끔,
    HD_STUDIO_BRUSH_ARGS 에 --opacity-reg/--scale-reg 가 이미 있으면 그것을 씀. 이 옵션이 없는 옛 엔진이면 안 넣음."""
    import os
    if any(a.partition("=")[0] in ("--opacity-reg", "--scale-reg") for a in extra):
        return []
    want = {"1": True, "0": False}.get(os.environ.get("HD_STUDIO_PENALTY", "").strip(), pano)
    if not want or not {"opacity-reg", "scale-reg"} <= set(flags):
        return []
    return list(PENALTY_ARGS)


NEW_ENGINE_FLAGS = ("checkpoint-every", "resume", "gpu-mem-budget")   # 하랑드론 엔진 hs-main 7c04804f 부터. 옛 엔진(dev.3·공식 Brush)엔 없음
CHECKPOINT_EVERY = 2000
HIGH_JOIN_M = 3.0              # 360 과 이어 준 드론 장면이 모두 이륙 지점 위 이 높이를 넘으면 주의(막지 않음) — 0 m: 3번 모두 맞음, 5.1 m: 3번 중 1번 틀림
# 코드 1 로 끝났어도 이 줄이 있으면 그래픽 장치가 멈춘 것(메모리 부족이 이 자리에서 드러나거나 GPU 시간 초과 — macOS 감시·윈도 TDR)
# → 가우시안을 줄여 이어서 하면 풀림(엔진 문서 4-3)
# macOS 가 '화면 반응을 방해한다'며 그래픽 작업을 끊은 것 — 메모리 부족이 아니라 다른 프로그램과 그래픽을 함께 쓸 때 남
POSITION_LINE = re.compile(r"\bGPS:|\bLAT=|\bLON=|\bALT=", re.I)   # COLMAP 이 사진마다 적는 좌표 줄 — 기록 · 오류 글에 남기지 않음
ILLEGAL_INSTRUCTION = {0xC000001D, 0xC000001D - (1 << 32)}   # 윈도: 이 CPU 에 없는 명령을 만나 프로그램이 죽은 종료 코드
GPU_BUSY = re.compile(r"Impacting Interactivity", re.I)
GPU_LOST = re.compile(r"Failed to read counts|device lost|DeviceLost|Impacting Interactivity", re.I)


# 촬영 자리가 SPLIT_ABOVE 를 넘을 때만 칸으로 나눠 학습(칸마다 약 IMAGES_PER_CELL 자리). 예전 기준(450 자리 넘으면 300 자리마다 한 칸)은
# 교량 621장을 3칸으로 나눴는데, 한 번에 학습(2시간 8분)이 나눠 학습 1차(6시간)·2차(2시간 55분)보다 빠르고 깨끗했고 12 GB 에서도 끝까지 감
# (윈도 2026-12-12, 2차는 화면 전체에 안개). 1,500 자리까지는 한 번에 — 가우시안 상한은 그래픽 메모리 식(engine_splat_cap)으로.
SPLIT_ABOVE = 1500
IMAGES_PER_CELL = 600


def n_cells(sparse: Path, P: dict, log=None) -> int:
    """나눠 학습할 칸 수. HD_STUDIO_CELLS 로 직접 정할 수 있음(시험용). 그 밖에는 사진 수로(300장마다 한 칸, 최대 8)."""
    import os
    env = os.environ.get("HD_STUDIO_CELLS")
    if env:
        return max(1, int(env))
    try:
        import numpy as np
        from hd_colmap import qvec2rotmat, read_images
        imgs = read_images(sparse / "images.bin")
        # 촬영 자리 수로 셈 — 360 은 어안 한 장을 7장으로 펼치므로 같은 자리 사진은 하나로(2,030장 → 290자리)
        C = np.array([-qvec2rotmat(im["q"]).T @ im["t"] for im in imgs])
        n = len(np.unique(np.round(C / max(float(np.ptp(C, axis=0).max()), 1e-9) * 1e5), axis=0))
    except Exception:  # noqa: BLE001
        return 1
    return 1 if n <= SPLIT_ABOVE else min(8, -(-n // IMAGES_PER_CELL))


def fish_feat_size(side: int) -> str:
    """360 어안 특징점을 찾을 크기. HD_STUDIO_FISH_FEAT(시험용, 0 = 어안 그대로)가 있으면 그 값."""
    import os
    v = os.environ.get("HD_STUDIO_FISH_FEAT")
    if v is not None and v != "":
        return str(int(v) or side)
    return "2048" if has_nvidia() else "1600"


def extra_brush_args() -> list[str]:
    """HD_STUDIO_BRUSH_ARGS(시험용) — Brush 에 더 넘길 옵션(공백으로 나눔)."""
    import os
    import shlex
    args = shlex.split(os.environ.get("HD_STUDIO_BRUSH_ARGS", ""), posix=not IS_WIN)
    out, skip = [], False
    for a in args:                  # --max-splats 는 Studio 가 직접 넣으므로 빼고 splats_override() 로 (두 번 주면 Brush 가 거부)
        if skip:
            skip = False
            continue
        if a == "--max-splats":
            skip = True
            continue
        if a.startswith("--max-splats="):
            continue
        out.append(a)
    return out


def splats_override() -> int | None:
    """시험용 가우시안 상한(식보다 커도): HD_STUDIO_SPLATS › HD_STUDIO_BRUSH_ARGS 의 --max-splats. 멈추면 아래 규칙(이어서·70%) 그대로."""
    import os
    import shlex
    if os.environ.get("HD_STUDIO_SPLATS"):
        return int(os.environ["HD_STUDIO_SPLATS"])
    args = shlex.split(os.environ.get("HD_STUDIO_BRUSH_ARGS", ""), posix=not IS_WIN)
    for i, a in enumerate(args):
        if a == "--max-splats" and i + 1 < len(args):
            return int(args[i + 1])
        if a.startswith("--max-splats="):
            return int(a.split("=", 1)[1])
    return None


def eval_args(steps: int) -> list[str]:
    """HD_STUDIO_EVAL=N(시험용): 사진 N장마다 1장을 학습에서 빼 두고 끝에 그 시점을 그려 export 폴더 eval_<회>/ 에 저장(화질 비교용)."""
    import os
    n = os.environ.get("HD_STUDIO_EVAL")
    if n and int(n) > 1:
        return ["--eval-split-every", str(int(n)), "--eval-every", str(steps), "--eval-save-to-disk"]
    return ["--eval-every", str(steps * 10)]


def ply_count(path: Path) -> int | None:
    """PLY 머리말의 점(가우시안) 수."""
    try:
        with open(path, "rb") as f:
            for _ in range(60):
                line = f.readline()
                if line.startswith(b"element vertex"):
                    return int(line.split()[-1])
                if line.startswith(b"end_header") or not line:
                    break
    except (OSError, ValueError):
        pass
    return None

PRESETS = {   # frames: 영상 1개에서 뽑을 프레임 수 목표(일반 · 360) · pano: 360 한 방향 사진 크기
    # splats: 가우시안 수 상한(None = Brush 기본, 사실상 제한 없음). 최신 Brush 는 제한이 없으면 v0.3 의 약 3배를 만들어
    # 느려지고 파일이 커짐 — 84만 개 제한 시 v0.3 대비 약 1.5배 빠르면서 PSNR 은 더 높음(HGC 181장 시험)
    # max_size: 학습 사진 긴 변(px), 0 = 줄이지 않고 원본 해상도(보통·고품질 — 새 시점이 더 선명, 대신 학습이 느려짐)
    "fast":   dict(label="빠르게",  max_size=1280, steps=7000,  sh=1, frames=150, frames360=100, pano=960,  fish=1920, splats=800_000),
    "normal": dict(label="보통",    max_size=0,    steps=15000, sh=3, frames=250, frames360=170, pano=1280, fish=2560, splats=1_500_000),
    "high":   dict(label="고품질",  max_size=0,    steps=30000, sh=3, frames=400, frames360=250, pano=1600, fish=3200, splats=None),
}

STEPS = [("prep", "사진·영상 준비"), ("features", "특징점 찾기"), ("match", "사진끼리 맞추기"), ("mapper", "촬영 위치 계산"),
         ("undistort", "렌즈 왜곡 보정"), ("train", "3DGS 학습"), ("finish", "방향·지도 위치 맞춤"), ("mesh", "메시·사진 텍스처"),
         ("segment", "자동 분류")]
STEP_EN = {"prep": "Prepare photos & videos", "features": "Find features", "match": "Match photos", "mapper": "Camera poses",
           "undistort": "Undistort", "train": "3DGS training", "finish": "Orientation & map position", "mesh": "Mesh & photo texture",
           "segment": "Auto classification"}
WEIGHT = {"prep": 4, "features": 7, "match": 15, "mapper": 10, "undistort": 2, "train": 60, "finish": 3, "mesh": 15, "segment": 15}


def largest_photo(folder: Path, sample: int = 40) -> tuple[float, int]:
    """폴더(하위 포함)에서 파일 크기가 큰 사진 몇 장을 열어 본 가장 큰 (화소 수(백만), 그 사진의 긴 변 px). 못 읽으면 (12, 0)."""
    from PIL import Image
    files = sorted((f for f in Path(folder).rglob("*") if f.is_file() and f.suffix.lower() in (".jpg", ".jpeg", ".png")),
                   key=lambda f: f.stat().st_size, reverse=True)[:sample]
    best = (0.0, 0)
    for f in files:
        try:
            with Image.open(f) as im:
                best = max(best, (im.size[0] * im.size[1] / 1e6, max(im.size)))
        except Exception:  # noqa: BLE001
            pass
    return best if best[0] else (12.0, 0)


class Cancelled(Exception):
    pass


def n_posed(images_bin: Path) -> int:
    """COLMAP images.bin 에 든 사진 수(파일 맨 앞 8바이트)."""
    import struct
    try:
        with open(images_bin, "rb") as f:
            return struct.unpack("<Q", f.read(8))[0]
    except (OSError, struct.error):
        return 0


def gps_check(model_dir: Path, photos: Path):
    """위치 계산 결과를 사진 GPS 와 닮음 변환으로 맞춰 어긋난 정도(중앙값, m)를 봄. 찌그러진 결과를 걸러내는 용도."""
    import numpy as np
    from hd_align import ecef2enu_mat, geo2ecef, robust_umeyama
    from hd_colmap import camera_centers, read_images
    imgs = read_images(model_dir / "images.bin")
    C, _ = camera_centers(imgs)
    rows, cs = [], []
    for c, im in zip(C, imgs):
        f = photos / im["name"]
        hits = [f] if f.is_file() else list(photos.glob(Path(im["name"]).stem + ".*"))
        g = read_gps(hits[0]) if hits else None
        if g:
            rows.append(g); cs.append(c)
    if len(rows) < 3:
        return None
    lat0 = float(np.mean([r[0] for r in rows])); lon0 = float(np.mean([r[1] for r in rows]))
    M, o = ecef2enu_mat(lat0, lon0), geo2ecef(lat0, lon0, 0)
    E = np.array([M @ (geo2ecef(r[0], r[1], 0) - o) for r in rows]); E[:, 2] = [r[2] for r in rows]
    spread = float(np.ptp(E[:, :2], axis=0).max())
    sv = np.linalg.svd(E - E.mean(0), compute_uv=False) / np.sqrt(len(E))
    width = float(2 * sv[1])                            # 한 줄로만 찍혔으면 작음(그 줄 둘레로 기울기를 정할 수 없음)
    _, Rg, _, res, keep = robust_umeyama(np.array(cs), E)
    med = float(np.median(res[keep]))
    # 통과 기준: 중앙값 ≤ max(2 m, 촬영 범위의 1%). 예전 기준 max(5 m, 3%)는 같은 360 자료에서 0.6 m 와 5.1 m 를 둘 다 통과시킴
    # (윈도 시험 2026-12-12). 사진 자료는 113장 0.8 m · 132장 0.2 m · 392장 2.3 m(범위 354 m → 기준 3.5 m) · 교량 0.1 m 로 그대로 통과.
    return dict(median=med, kept=int(keep.sum()), n=len(rows), spread=spread, width=width, up=Rg.T @ np.array([0.0, 0.0, 1.0]),
                ok=med <= max(2.0, 0.01 * spread) and keep.sum() >= 0.6 * len(rows))


class Job:
    def __init__(self, photos, out: Path, preset: str = "normal", name: str = "", frame_every: float | None = None, mesh: bool = False,
                 segment: bool = False):
        # photos: 폴더 하나, 파일 하나, 또는 폴더·파일 목록
        self.inputs = [Path(photos)] if isinstance(photos, (str, Path)) else [Path(x) for x in photos]
        self.photos, self.out = self.inputs[0], Path(out)
        self.frame_every = frame_every          # 영상 프레임 간격(초). None 이면 영상 길이로 자동
        self.mesh = mesh                        # 3DGS 다음에 메시 + 사진 텍스처도 만들기
        self.segment = segment                  # 가우시안마다 분류(건물·도로·차량·나무 …) — segments.json · segments.bin
        self.preset = dict(PRESETS.get(preset, PRESETS["normal"]))
        import os
        for env, key in (("HD_STUDIO_FISH", "fish"), ("HD_STUDIO_PANO", "pano"), ("HD_STUDIO_FRAMES360", "frames360")):
            if os.environ.get(env):                      # 시험용: 360 어안 크기·펼친 사진 크기·순간 수
                self.preset[key] = int(os.environ[env])
        self.preset_key = preset if preset in PRESETS else "normal"
        self.name = name or (self.photos.name if self.photos.is_dir() else self.photos.stem)
        self.work = self.out / "work"
        self.lines: list[str] = []
        self.step = None
        self.step_frac = 0.0
        self.done_steps: list[str] = []
        self.timing: dict[str, float] = {}
        self.hs_lines: list[str] = []   # 엔진 HS_FAIL·HS_MEM·HS_CKPT·HS_RESUME 줄 (timing.json engine)
        self.last_code, self.last_hs, self.last_gpu_lost = None, [], False
        self.state = "ready"        # ready · running · done · failed · cancelled
        self.error = None
        self.result = None
        self.t0 = self.t1 = None    # 시작 · 끝난 시각
        self._proc = None
        self._cancel = False
        self._lock = threading.Lock()
        self.question = None        # 사용자에게 물어볼 것 { id, title, lines, choices } — 답할 때까지 멈춤
        self._answer, self._asked = None, threading.Event()

    # ---------- 기록 ----------
    def log(self, msg: str):
        line = time.strftime("%H:%M:%S ") + msg
        with self._lock:
            self.lines.append(line)
        try:
            with open(self.out / "log.txt", "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def progress(self) -> float:
        tot = sum(w for k, w in WEIGHT.items() if (k != "mesh" or self.mesh) and (k != "segment" or self.segment))
        p = sum(WEIGHT[s] for s in self.done_steps)
        if self.step and self.step not in self.done_steps:
            p += WEIGHT[self.step] * min(max(self.step_frac, 0), 1)
        return p / tot

    def snapshot(self, since: int = 0):
        with self._lock:
            lines = self.lines[since:]
        return dict(state=self.state, step=self.step, stepFrac=self.step_frac, done=self.done_steps, progress=self.progress(),
                    lines=lines, next=since + len(lines), error=self.error, result=self.result, timing=self.timing,
                    elapsed=((self.t1 or time.time()) - self.t0) if self.t0 else 0, preset=self.preset_key, name=self.name, mesh=self.mesh, segment=self.segment,
                    photos=str(self.photos), inputs=[str(x) for x in self.inputs], out=str(self.out), question=self.question, joinNote=getattr(self, "join_note", None))

    def ask(self, qid: str, title: str, lines: list, choices: list) -> str:
        """화면에 묻고 답을 기다림(취소하면 Cancelled). choices = [(값, 단추 글)], 첫 번째가 '계속'.
        HD_STUDIO_ANSWER=<값>(시험용 · 화면 없이 돌릴 때)이면 묻지 않고 그 값으로."""
        import os
        self.log("   " + title)
        for ln in lines:
            self.log("     " + ln)
        auto = os.environ.get("HD_STUDIO_ANSWER", "").strip()
        if auto in [c[0] for c in choices]:
            self.log(tr(f"   → {auto} (HD_STUDIO_ANSWER)", f"   → {auto} (HD_STUDIO_ANSWER)"))
            return auto
        self._answer = None
        self._asked.clear()
        self.question = dict(id=qid, title=title, lines=lines, choices=[dict(value=v, label=t) for v, t in choices])
        self.log(tr("   답을 기다립니다 (화면에서 골라 주세요)", "   Waiting for your answer (choose on the screen)"))
        t_wait = time.time()
        try:
            while not self._asked.wait(0.3):
                if self._cancel:
                    raise Cancelled()
        finally:
            self.question = None
            self.timing["waited"] = round(self.timing.get("waited", 0) + time.time() - t_wait, 1)
        self.log("   → " + dict(choices).get(self._answer, str(self._answer)))
        return self._answer

    def answer(self, value: str) -> bool:
        q = self.question
        if not q or value not in [c["value"] for c in q["choices"]]:
            return False
        self._answer = value
        self._asked.set()
        return True

    def cancel(self):
        self._cancel = True
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except OSError:
                pass

    # ---------- 실행 ----------
    def run(self, cmd, env=None, cwd=None, watch=None):
        """외부 프로그램 실행. watch(line) 으로 줄마다 진행률 갱신."""
        if self._cancel:
            raise Cancelled()
        self.log("$ " + " ".join(Path(cmd[0]).name if i == 0 else str(c) for i, c in enumerate(cmd)))
        flags = subprocess.CREATE_NO_WINDOW if IS_WIN else 0
        self._proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, cwd=cwd,
                                      text=True, encoding="utf-8", errors="replace", creationflags=flags)
        tail = []
        self.last_code, self.last_hs, self.last_gpu_lost, self.last_gpu_busy = None, [], False, False
        for line in self._proc.stdout:
            line = line.rstrip()
            if not line or POSITION_LINE.search(line):
                continue
            if GPU_LOST.search(line):        # 그래픽 장치 멈춤(GPU 시간 초과·장치 잃음) — 코드 1 이어서 학습 판단(train_once)
                self.last_gpu_lost = True
                self.last_gpu_busy = self.last_gpu_busy or bool(GPU_BUSY.search(line))
            m = re.search(r"\bHS_(FAIL|MEM|CKPT|RESUME)\b.*", line)   # 하랑드론 엔진 알림 줄(로그 머리말 뒤에도) → 기록·요약(timing.json engine)
            if m:
                hs = m.group(0)[:300]
                self.last_hs.append(hs)
                self.hs_lines.append(hs)
                self.log("   " + hs)
                continue
            tail = (tail + [line])[-40:]     # 실패 때 보여 줄 끝 줄(HS_ 줄은 위에서 이미 남김)
            if watch:
                watch(line)
            if (re.search(r"(error|failed|warning: .*fail)", line, re.I) and not re.search(r"\b0 failed|failed to reconstruct 0", line)) \
                    or line.startswith(("E2", "F2")):
                self.log("  " + line[-300:])
        code = self._proc.wait()
        self.last_code = code
        if self._cancel:
            raise Cancelled()
        plain = Path(str(cmd[0])).with_name(Path(str(cmd[0])).name.replace("-avx2", ""))
        if code in ILLEGAL_INSTRUCTION and "-avx2" in Path(str(cmd[0])).name and plain.is_file():
            # AVX2 프로그램이 도중에 죽음 — 같은 단계를 첫 프로그램으로 한 번 다시(이미 맞춘 쌍은 건너뜀)
            self.log(f"   {Path(str(cmd[0])).name} stopped on an instruction this CPU does not have - running {plain.name}")
            return self.run([plain, *cmd[1:]], env=env, cwd=cwd, watch=watch)
        if code != 0:
            for t in tail[-12:]:
                self.log("  " + t[-300:])
            raise RuntimeError(tr(f"{Path(cmd[0]).name} 이(가) 실패했습니다 (코드 {code})", f"{Path(cmd[0]).name} failed (code {code})"))

    def begin(self, key):
        self.step, self.step_frac = key, 0.0
        self._t_step = time.time()
        self.log("── " + tr(dict(STEPS)[key], STEP_EN[key]))

    def end(self, key):
        self.timing[key] = round(time.time() - self._t_step, 1)
        self.done_steps.append(key)
        self.step_frac = 1.0
        self.log(tr(f"   완료 ({self.timing[key]:.0f}초)", f"   done ({self.timing[key]:.0f} s)"))
        extensions.step_done(self, key)

    def start(self):
        threading.Thread(target=self._main, daemon=True).start()

    def _main(self):
        self.state, self.t0, self.t1 = "running", time.time(), None
        try:
            self.out.mkdir(parents=True, exist_ok=True)
            self._pipeline()
            self.t1 = time.time()
            self.state = "done"
            self.log(tr(f"끝 — 전체 {time.time() - self.t0:.0f}초", f"Finished — {time.time() - self.t0:.0f} s in total"))
        except Cancelled:
            self.state = "cancelled"; self.log(tr("취소했습니다", "Cancelled"))
        except Exception as e:  # noqa: BLE001
            self.state, self.error = "failed", str(e)
            self.log(tr("오류: ", "Error: ") + str(e))
        finally:
            self.t1 = self.t1 or time.time()
            (self.out / "timing.json").write_text(json.dumps(dict(preset=self.preset_key, timing=self.timing, total=self.t1 - self.t0,
                                                                  state=self.state, engine=self.hs_lines, train_note=getattr(self, "train_note", None),
                                                                  join_note=getattr(self, "join_note", None)),
                                                             ensure_ascii=False, indent=1), encoding="utf-8")

    def _prepare(self, img: Path, P: dict):
        """입력 폴더의 사진·영상·360 을 work/images 아래 COLMAP 용 사진으로."""
        import osmedia
        told = set()

        def note(text):                                 # 윈도: 영상을 어느 해독기 · 그래픽카드로 풀었는지 한 번씩 기록
            if text not in told:
                told.add(text)
                self.log(tr("   영상 해독: ", "   Video decoding: ") + text.replace("\n", " / "))
        osmedia.NOTE = note
        if img.exists():
            shutil.rmtree(img)
        masks = self.work / "masks"
        if masks.exists():
            shutil.rmtree(masks)
        img.mkdir(parents=True)
        sc = media.scan(self.inputs)
        photos, panos, videos = sc["photos"], sc["panos"], sc["videos"]
        stems = media.unique_stems(photos + panos + [v["path"] for v in videos])   # 하위 폴더의 같은 파일 이름이 겹치지 않게
        for k in sc["skipped"]:
            self.log(tr("   건너뜀: ", "   skipped: ") + k)
        self.captured = media.captured_range(sc)                # 촬영일 — 결과(tileset·PLY·메시)에 적어 H-Spatial 이 읽음
        if self.captured[0]:
            a, b = self.captured
            self.log(tr("   촬영 시각 ", "   Captured ") + a + ("" if a[:10] == b[:10] else " ~ " + b))
        if not (photos or panos or videos):
            raise RuntimeError(tr("사진이나 영상이 없습니다", "No photos or videos found"))
        raws = [v for v in videos if v.get("raw360")]
        unfold = None
        if raws:
            others = len(photos) + len(panos) + len(videos) - len(raws)
            if not others:
                return self._prepare_raw(img, masks, raws, P)
            # 다른 사진 · 영상과 함께: 원본만으로 먼저 렌즈를 보정하고, 그 값으로 일반 사진 여러 방향으로 펼쳐 함께 씀
            unfold = self._raw_unfold(raws, P, img, masks)
            if unfold is None:
                self.log(tr(f"   360 원본의 렌즈를 보정하지 못해 이것만 씁니다 — 다른 사진·영상 {others}개는 건너뜀",
                             f"   Could not calibrate the raw 360 lenses — using only these, {others} other photos/videos skipped"))
                if img.exists():
                    shutil.rmtree(img)
                if masks.exists():
                    shutil.rmtree(masks)
                img.mkdir(parents=True)
                return self._prepare_raw(img, masks, raws, P)
            videos = [v for v in videos if not v.get("raw360")]
        pano_vids = [v for v in videos if v["pano"]]
        any_pano = bool(panos or pano_vids)
        splitter = None
        from PIL import Image
        if any_pano:   # 한 방향 사진 크기: 프리셋 크기와 360 원본 해상도(가로/4) 중 작은 것 — 모두 같아야 한 카메라로 묶임
            widths = []
            for f in panos:
                with Image.open(f) as im:
                    widths.append(im.size[0])
            widths += [v["w"] for v in pano_vids]
            side = int(min([P["pano"]] + [w // 4 for w in widths]))
            splitter = media.PanoSplitter(side)
            self.log(tr(f"   360도: 한 장을 {len(splitter.R)}방향 {side}px 사진으로 펼칩니다", f"   360°: each image is split into {len(splitter.R)} views of {side}px"))
        # 작업량(진행률용): 사진 1, 영상은 길이(초) 기준
        work_total = len(photos) + len(panos) * 3 + sum(v["duration"] for v in videos) + 1e-6
        done = {"w": 0.0}
        def tick(w):
            done["w"] += w
            self.step_frac = min(0.99, done["w"] / work_total)
        lists = {"persp": [], "pano": [], "unfold": []}
        rel_h = {}                                      # 영상 프레임 경로 → 이륙 지점 기준 높이(m, 기록에 있을 때)
        sources = {}                                    # 입력(사진 폴더 · 영상 파일) 이름 → 준비된 사진 경로 — 위치 계산 뒤 입력별로 셈
        gps_n = total = frames = 0
        if unfold:
            lists["unfold"] = unfold["list"]
            sources.update(unfold["sources"])
            gps_n, total, frames = unfold["gps_n"], len(unfold["list"]), unfold["moments"]
        evs, spots = [], []
        # 일반 사진
        for p in photos:
            if self._cancel:
                raise Cancelled()
            rel = f"photo/{stems[p]}.jpg"
            try:
                media.prep_photo(p, img / rel, P["max_size"])
            except media.PhotoError as e:                       # 한 장이 깨져도 나머지로 계속
                self.log(tr("   건너뜀: ", "   skipped: ") + f"{p.name} ({e})")
                tick(1); continue
            lists["persp"].append(rel)
            sources.setdefault(tr("사진 폴더 ", "Photo folder ") + p.parent.name, []).append(rel)
            g = read_gps(p)
            if g:
                gps_n += 1; spots.append(g[:3])
            evs.append(media.photo_ev(p))
            total += 1; frames += 1
            tick(1)
        # 360 사진
        for p in panos:
            if self._cancel:
                raise Cancelled()
            import numpy as np
            try:
                with Image.open(p) as im:
                    arr = np.asarray(media.to_srgb(im, im.info.get("icc_profile")))
            except MemoryError:
                raise
            except Exception as e:  # noqa: BLE001
                self.log(tr("   건너뜀: ", "   skipped: ") + f"{p.name} ({media.why_unreadable(e)})")
                tick(3); continue
            g = media.pano_photo_gps(p)
            n = media.save_pano_views(splitter, arr, img, masks, stems[p], g)
            lists["pano"] += [f"pano/v{i}/{stems[p]}.jpg" for i in range(n)]
            sources.setdefault(tr("360 사진 폴더 ", "360 photo folder ") + p.parent.name, []).extend(f"pano/v{i}/{stems[p]}.jpg" for i in range(n))
            gps_n += n if g else 0
            total += n; frames += 1
            tick(3)
        # 영상
        for k, v in enumerate(videos):
            want = P["frames360"] if v["pano"] else P["frames"]
            every = self.frame_every or max(0.3, v["duration"] / max(want, 1))
            src_v = ('DJI 기록 트랙' if v['gps'] == 'djmd' else 'SRT') if v.get('gps') else ''
            self.log(tr(f"   영상 {v['name']} ({v['duration']:.0f}초{', 360도' if v['pano'] else ''}"
                        f"{', 위치 기록 ' + src_v if v.get('gps') else ', 위치 기록 없음'})"
                        f" — {every:.2f}초마다 가장 선명한 프레임",
                        f"   Video {v['name']} ({v['duration']:.0f} s{', 360°' if v['pano'] else ''}"
                        f"{', positions from ' + ('DJI telemetry track' if v.get('gps') == 'djmd' else 'SRT') if v.get('gps') else ', no position data'})"
                        f" — sharpest frame every {every:.2f} s"))
            base = done["w"]
            def prog(f, base=base, d=v["duration"]):
                done["w"] = base + f * d
                self.step_frac = min(0.99, done["w"] / work_total)
            n_v = 0
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", stems[v["path"]])[:40]
            for t, arr, g in media.video_frames(v, every, cancel=lambda: self._cancel, progress=prog,
                                                min_move_m=0.3 if v.get("gps") else 0.0):
                name = f"{stem}_{int(round(t * 1000)):07d}"
                if v["pano"]:
                    n = media.save_pano_views(splitter, arr, img, masks, name, g)
                    lists["pano"] += [f"pano/v{i}/{name}.jpg" for i in range(n)]
                    sources.setdefault(v["name"], []).extend(f"pano/v{i}/{name}.jpg" for i in range(n))
                    gps_n += n if g else 0
                    total += n
                else:
                    rel = f"video{k}/{name}.jpg"
                    media.save_jpeg(media.resize_arr(arr, P["max_size"]), img / rel, exif=media.gps_exif(g))
                    lists["persp"].append(rel)
                    sources.setdefault(v["name"], []).append(rel)
                    if g and g.get("rel") is not None:
                        rel_h[rel] = float(g["rel"])
                    gps_n += 1 if g else 0
                    total += 1
                frames += 1; n_v += 1
            if self._cancel:
                raise Cancelled()
            self.log(tr(f"     프레임 {n_v}장", f"     {n_v} frames"))
            done["w"] = base + v["duration"]
        if frames < 10:
            raise RuntimeError(tr(f"사진·프레임이 {frames}장뿐입니다 (10장 이상 필요)", f"Only {frames} photos/frames (at least 10 needed)"))
        if splitter or unfold:
            rigs = (splitter.rig_config() if splitter else []) + (unfold["rigs"] if unfold else [])
            (self.work / "rig_config.json").write_text(json.dumps(rigs, indent=1), encoding="utf-8")
        paths = media.write_lists(img, lists, self.work)
        use_gps = gps_n >= 0.8 * total
        # 한자리에서 물건 하나를 돌며 찍은 사진(아이폰 등): GPS 가 모두 같은 점이라 이웃 고르기 · 위치 계산에 쓰면 사진이 빠짐
        one_spot = use_gps and not (any_pano or videos) and media.same_spot(spots)
        if one_spot:
            self.log(tr("   GPS 가 모두 한자리라 위치 계산에는 쓰지 않습니다", "   All GPS positions are at one spot — not used for camera poses"))
        spread = media.exposure_spread(evs)
        # 사진마다 노출이 크게 다르면(시간대·해·그늘이 섞인 촬영) 학습 때 사진별 밝기·색 보정. 고른 사진에는 효과가 없어 끔.
        exposure = spread is not None and spread >= EXPOSURE_SPREAD_ON
        if spread is not None:
            self.log(tr(f"   사진 노출 차이 {spread:.1f}스톱", f"   Exposure spread {spread:.1f} stops") + (tr(" — 사진별 밝기·색 보정을 켭니다", " — per-photo brightness/colour compensation on") if exposure else ""))
        self.log(tr(f"   준비된 사진 {total}장 (원본 사진 {len(photos)} · 360 사진 {len(panos)} · 영상 {len(videos)}), GPS 있는 사진 {gps_n}장",
                     f"   {total} images ready ({len(photos)} photos · {len(panos)} 360 photos · {len(videos)} videos), {gps_n} with GPS"))
        return dict(n=total, frames=frames, gps_n=gps_n, use_gps=use_gps, pose_gps=use_gps and not one_spot, pano=any_pano or bool(unfold),
                    video=bool(videos) or bool(unfold), lists=paths, exposure=exposure or bool(unfold),
                    pano_params=splitter.camera_params() if splitter else None, fish=None, sources=sources, rel_h=rel_h,
                    unfold=dict(params=unfold["params"], paths=unfold["paths"]) if unfold else None)

    def _raw_unfold(self, raws: list, P: dict, img: Path, masks: Path):
        """360 원본을 다른 입력과 함께 쓸 때: 원본만으로 렌즈 보정값과 두 렌즈 사이 회전을 구한 뒤(지금의 원본 전용 계산 그대로),
        그 값으로 어안 사진을 일반 사진 여러 방향으로 펼쳐 img/fish/f<k>/l<렌즈>/v<방향>/ 에 둠 — 방향을 아는 한 몸(리그).
        → dict(list, sources, rigs, params, gps_n, moments, paths) 또는 None(보정 실패)."""
        import numpy as np
        from PIL import Image
        from hd_colmap import qvec2rotmat, read_images, rotmat2qvec
        colmap = find_colmap()
        env = colmap_env(colmap)
        sub = self.work / "raw360"
        if sub.exists():
            shutil.rmtree(sub)
        simg, smasks, sdb = sub / "images", sub / "masks", sub / "database.db"
        simg.mkdir(parents=True)
        self.log(tr("   360 원본을 다른 입력과 함께 씁니다 — 먼저 원본만으로 렌즈를 보정합니다", "   Raw 360 with other inputs — calibrating the lenses from the raw video first"))
        rp = self._prepare_raw(simg, smasks, raws, P)
        fp = rp["fish"]
        try:
            self.run([colmap, "feature_extractor", "--database_path", sdb, "--image_path", simg, "--image_list_path", rp["lists"]["fish"],
                      "--ImageReader.single_camera_per_folder", "1", "--ImageReader.camera_model", "OPENCV_FISHEYE",
                      "--ImageReader.camera_params", f"{fp['f0']:.3f},{fp['f0']:.3f},{fp['side'] / 2},{fp['side'] / 2},0,0,0,0",
                      "--ImageReader.mask_path", smasks, "--FeatureExtraction.max_image_size", fish_feat_size(fp["side"]),
                      "--FeatureExtraction.use_gpu", "0",
                      "--FeatureExtraction.num_threads", feature_threads(fp["side"] ** 2 / 1e6, fp["side"])], env=env)
            self.run([colmap, "sequential_matcher", "--database_path", sdb, "--SequentialMatching.overlap", "20", "--FeatureMatching.use_gpu", "0"], env=env)
            self._fish_cal = None
            single = self._fish_rig(colmap, env, sdb, simg, rp, out=sub)
        except RuntimeError as e:
            self.log(tr(f"   렌즈 보정 실패 ({e})", f"   Lens calibration failed ({e})"))
            return None
        if single is not None or not self._fish_cal:
            return None
        models, rigs0 = self._fish_cal
        side = int(P["pano"])
        sp = fisheye.FishSplitter(side)
        out_list, sources, rigs, gps_n, moments = [], {}, [], 0, 0
        cam_of = {}
        for j, m in models.items():
            cams = fisheye.read_cameras(m / "cameras.bin")
            for im in read_images(m / "images.bin"):
                cam_of.setdefault("/".join(im["name"].split("/")[:3]), (im["cam"], cams[im["cam"]]))
        for k, v in enumerate(raws):
            X = qvec2rotmat(np.array(rigs0[k]["cameras"][1]["cam_from_rig_rotation"]))       # 렌즈1 ← 렌즈0
            sens = []
            for j in (0, 1):
                for i, Rv in enumerate(sp.R):
                    c = {"image_prefix": f"fish/f{k}/l{j}/v{i}/"}
                    if j == 0 and i == 0:
                        c["ref_sensor"] = True
                    else:
                        c["cam_from_rig_rotation"] = [float(x) for x in rotmat2qvec(Rv @ X if j else Rv)]
                        c["cam_from_rig_translation"] = [0.0, 0.0, 0.0]
                    sens.append(c)
            rigs.append({"cameras": sens})
            names = sorted(p.name for p in (simg / f"fish/f{k}/l0").glob("*.jpg") if not p.name.startswith("._") and (simg / f"fish/f{k}/l1" / p.name).exists())
            for n_i, name in enumerate(names):
                if self._cancel:
                    raise Cancelled()
                g = None
                for j in (0, 1):
                    src = simg / f"fish/f{k}/l{j}" / name
                    key = f"fish/f{k}/l{j}"
                    if key not in cam_of:
                        return None
                    with Image.open(src) as im:
                        arr = np.asarray(im.convert("RGB"))
                        ex = im.info.get("exif")
                    for i, view, m, frac in sp.split(arr, cam_of[key][0], cam_of[key][1]):
                        rel = f"fish/f{k}/l{j}/v{i}/{name}"
                        (img / rel).parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(view).save(img / rel, quality=93, **({"exif": ex} if ex else {}))
                        mp = masks / (rel + ".png")
                        mp.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(m).save(mp)
                        out_list.append(rel)
                        sources.setdefault(v["name"], []).append(rel)
                        gps_n += 1 if ex and read_gps(img / rel) else 0
                moments += 1
                self.step_frac = min(0.99, (n_i + 1) / max(len(names), 1))
        self.log(tr(f"   360 원본을 {2 * len(sp.R)}방향 {side}px 사진으로 펼쳤습니다 (순간 {moments}개 · 사진 {len(out_list)}장)",
                    f"   Raw 360 split into {2 * len(sp.R)} views of {side}px ({moments} moments · {len(out_list)} images)"))
        return dict(list=out_list, sources=sources, rigs=rigs, params=f"{sp.f:.6f},{side / 2:.6f},{side / 2:.6f}", gps_n=gps_n, moments=moments,
                    paths=[str(v["path"]) for v in raws])

    def _prepare_raw(self, img: Path, masks: Path, raws: list, P: dict):
        """360 원본(.OSV · .insv): 구간마다 가장 선명한 순간의 렌즈 2개 어안 화면 → fish/f<k>/l<렌즈>/ + 렌즈 테두리 마스크."""
        from PIL import Image
        side = int(min([P["fish"]] + [v["side"] for v in raws]))
        f0 = media.FISH_F0 * side
        mask = Image.fromarray(media.fish_mask(side, f0))
        lists = {"fish": [], "fish_l0": [], "fish_l1": []}
        gps_n = total = pairs = 0
        work_total = sum(v["duration"] for v in raws) + 1e-6
        done = 0.0
        sources = {}
        for k, v in enumerate(raws):
            every = self.frame_every or max(0.3, v["duration"] / max(P["frames360"], 1))
            src = {"djmd": tr("DJI 기록 트랙", "DJI telemetry track"), "insv": tr("Insta360 기록", "Insta360 metadata")}.get(v.get("gps"), "")
            self.log(tr(f"   360 원본 {v['name']} ({v['duration']:.0f}초, 렌즈 2개 {v['side']}px"
                        f"{', 위치 기록 ' + src if v.get('gps') else ', 위치 기록 없음'}) — {every:.2f}초마다 가장 선명한 순간, 어안 {side}px",
                        f"   Raw 360 {v['name']} ({v['duration']:.0f} s, 2 lenses {v['side']}px"
                        f"{', positions from ' + src if v.get('gps') else ', no position data'}) — sharpest moment every {every:.2f} s, fisheye {side}px"))
            stem = re.sub(r"[^A-Za-z0-9_-]+", "_", v["path"].stem)[:40]
            n_v = 0
            def prog(f, base=done, d=v["duration"]):
                self.step_frac = min(0.99, (base + f * d) / work_total)
            for t, arrs, g in media.raw360_frames(v, every, side, cancel=lambda: self._cancel, progress=prog,
                                                  min_move_m=0.3 if v.get("gps") else 0.0):
                name = f"{stem}_{int(round(t * 1000)):07d}"
                for j, a in enumerate(arrs):
                    rel = f"fish/f{k}/l{j}/{name}.jpg"
                    media.save_jpeg(a, img / rel, exif=media.gps_exif(g))
                    mp = masks / (rel + ".png")
                    mp.parent.mkdir(parents=True, exist_ok=True)
                    mask.save(mp)
                    lists["fish"].append(rel); lists[f"fish_l{j}"].append(rel)
                    sources.setdefault(v["name"], []).append(rel)
                    gps_n += 1 if g else 0
                    total += 1
                n_v += 1; pairs += 1
            if self._cancel:
                raise Cancelled()
            self.log(tr(f"     순간 {n_v}개 (사진 {2 * n_v}장)", f"     {n_v} moments ({2 * n_v} images)"))
            done += v["duration"]
        if pairs < 10:
            raise RuntimeError(tr(f"360 원본에서 뽑은 순간이 {pairs}개뿐입니다 (10개 이상 필요)", f"Only {pairs} moments taken from the raw 360 video (at least 10 needed)"))
        paths = media.write_lists(img, lists, self.work)
        use_gps = gps_n >= 0.8 * total
        # 렌즈마다(하늘 쪽·땅 쪽) 자동 노출이 달라 경계가 얼룩지기 쉬움 → 사진별 밝기·색 보정을 켬
        self.log(tr(f"   준비된 어안 사진 {total}장 (360 원본 {len(raws)}개), GPS 있는 사진 {gps_n}장 — 렌즈별 밝기 차이 보정을 켭니다",
                     f"   {total} fisheye images ready ({len(raws)} raw 360 videos), {gps_n} with GPS — brightness compensation between lenses on"))
        return dict(n=total, frames=pairs, use_gps=use_gps, pose_gps=use_gps, pano=False, video=True, lists=paths, exposure=True, pano_params=None,
                    fish=dict(side=side, f0=f0, files=len(raws), paths=[str(v["path"]) for v in raws]), sources=sources)

    def _check_inputs(self, best: Path, prep: dict, pick: dict, n_img: int):
        """위치 계산 뒤: 입력(사진 폴더 · 영상)마다 붙은 사진 수를 세고, 통째로 · 대부분 빠진 입력이 있거나 전체가 기준(70%)에
        못 미치면 학습 전에 멈춰서 물음 — 빠진 줄 모르고 몇 시간 학습한 뒤에야 알게 되는 일을 막음."""
        from hd_colmap import read_images
        names = {im["name"].replace("\\", "/") for im in read_images(best / "images.bin")}
        rows = [(label, sum(1 for r in rels if r in names), len(rels)) for label, rels in (prep.get("sources") or {}).items()]
        lost = [r for r in rows if r[2] >= 5 and r[1] < 0.5 * r[2]] if len(rows) > 1 else []
        if len(rows) > 1:
            for label, got, n in rows:
                self.log(tr(f"     {label}: {got}/{n}장", f"     {label}: {got}/{n} images"))
        low = pick["reg"] < 0.7 * n_img and not pick.get("forced")
        if not lost and not low:
            return
        lines = [tr(f"{label}: {got}/{n}장", f"{label}: {got}/{n} images") + (tr(" — 빠짐", " — left out") if (label, got, n) in lost else "")
                 for label, got, n in (rows if len(rows) > 1 else [])][:12]
        if len(rows) > 13:
            lines.append(tr(f"그 밖 {len(rows) - 12}개 입력", f"{len(rows) - 12} more inputs"))
        lines.append(tr(f"전체 {pick['reg']}/{n_img}장의 촬영 위치를 계산했습니다", f"Camera poses were found for {pick['reg']} of {n_img} images"))
        lines.append(tr("계속하면 위치를 계산한 사진만으로 만듭니다. 빠진 사진은 결과에 들어가지 않습니다.",
                        "If you continue, only the images with poses are used. The others will not be in the result."))
        if lost:
            lines.append(tr("입력들이 서로 겹쳐 찍힌 장면이 적으면 하나로 이어지지 않습니다.",
                            "Inputs are not joined when too few scenes are shared between them."))
            if (prep.get("links") or {}).get("cut"):
                lines.append(tr("조금 겹친 곳은 있었지만 잇기에는 모자랐습니다. 각 촬영의 시작 부분을 같은 곳에서 더 길게 겹쳐 찍어 주세요.",
                                "A little was shared, but not enough to join them. Start each capture at the same spot and overlap it for longer."))
        title = (tr("위치를 계산하지 못한 입력이 있습니다", "Some inputs could not be placed") if lost
                 else tr("위치를 계산하지 못한 사진이 많습니다", "Many images could not be placed"))
        if self.ask("inputs", title, lines, [("continue", tr("빠진 채로 계속", "Continue without them")),
                                             ("stop", tr("그만두기", "Stop"))]) != "continue":
            raise Cancelled()

    def _check_join(self, colmap, env, db: Path, best: Path, prep: dict, geo_gps: bool):
        """위치 계산 뒤: 결과가 정말 한 덩어리인지(joincheck). 한꺼번에 푸는 계산은 사진 몇 장으로만 이어진 두 부분의 크기를
        못 정한 채 '모두 계산됨' 으로 끝날 수 있음(360 이 8배 크게 · 20배 작게 붙은 채 통과하던 것). 입력이 여럿이면 물어보고,
        계속하면 가장 큰 묶음만 남김. 입력이 하나면 기록만 남김. → (쓸 모델 폴더, GPS 로 지도 위치를 정할지)"""
        import joincheck
        from hd_align import read_gps
        srcs = prep.get("sources") or {}
        label_of = {joincheck.unit(r): label for label, rels in srcs.items() for r in rels}
        try:
            res = joincheck.check(best, db, source_of=lambda u: label_of.get(u, u.split("/")[0]))
        except Exception as e:  # noqa: BLE001 — 점검이 안 되면 예전처럼 계속
            self.log(tr(f"   이음 점검을 하지 못했습니다 ({e})", f"   Could not check the joins ({e})"))
            return best, geo_gps
        for a, b, n, na, nb in res["joins"][:4]:
            self.log(tr(f"   약한 이음: 묶음 {a + 1} ↔ 묶음 {b + 1} — 함께 본 점 {n}개 (순간 {na} · {nb}곳)",
                        f"   Weak join: part {a + 1} ↔ part {b + 1} — {n} shared points ({na} and {nb} moments)"))
        if res["ok"]:
            self._high_join(res, prep)
            return best, geo_gps
        parts = [", ".join(tr(f"{label} {n}곳", f"{label}: {n}") for label, n in g.items()) for g in res["groups"][:4]]
        self.log(tr(f"   결과가 한 덩어리로 단단히 이어지지 않았습니다 — 가장 큰 묶음 밖 {res['loose']}/{res['units']}곳",
                    f"   The result is not firmly joined — {res['loose']} of {res['units']} moments are outside the largest part"))
        for i, t in enumerate(parts):
            self.log(tr(f"     묶음 {i + 1}: {t}", f"     Part {i + 1}: {t}"))
        if len(srcs) < 2:
            return best, geo_gps
        lines = [tr(f"묶음 {i + 1}: {t}", f"Part {i + 1}: {t}") for i, t in enumerate(parts)]
        lines += [tr("각 촬영의 시작과 끝을 같은 곳에서 겹쳐 찍으면 단단히 이어집니다.",
                     "Overlap the start and the end of each capture at the same spot to join them firmly."),
                  tr("계속하면 가장 큰 묶음(묶음 1)만으로 만듭니다.", "If you continue, only the largest part (part 1) is used.")]
        if self.ask("join", tr("촬영들이 서로 충분히 이어지지 않아 크기와 자리를 믿을 수 없습니다",
                       "The captures are not joined well enough to trust their size and position"), lines,
                    [("continue", tr("가장 큰 묶음만으로 계속", "Continue with the largest part")), ("stop", tr("그만두기", "Stop"))]) != "continue":
            raise Cancelled()
        from hd_colmap import read_images
        names = [im["name"] for im in read_images(best / "images.bin")]
        drop = [n for n in names if joincheck.unit(n) not in res["main"]]
        lst = self.work / "join_drop.txt"
        lst.write_text("\n".join(drop) + "\n", encoding="utf-8")
        out = self.work / "sparse_joined"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir()
        self.run([colmap, "image_deleter", "--input_path", best, "--output_path", out, "--image_names_path", lst], env=env)
        kept = [n for n in names if joincheck.unit(n) in res["main"]]
        self.log(tr(f"   가장 큰 묶음만 남김: 사진 {len(kept)}/{len(names)}장", f"   Kept the largest part: {len(kept)} of {len(names)} images"))
        if geo_gps and sum(1 for n in kept if read_gps(self.work / "images" / n)) < 10:
            geo_gps = False
            self.log(tr("   남은 사진에 GPS 가 거의 없어 지도 위치는 정하지 않습니다", "   Too few of the remaining images have GPS — no map position"))
        return out, geo_gps

    def _high_join(self, res: dict, prep: dict):
        """360 과 이어 준 드론 사진이 모두 높은 곳뿐인지. 높이 올라간 뒤의 장면만 이어지면 함께 본 점은 많아도 360 쪽 크기 · 자리가
        틀릴 수 있음(시험: 4 m 부터는 맞고 9 m 부터는 20 m 어긋남 — 자료 하나로 정한 값이라 막지 않고 주의만).
        self.join_note = "high" | "unknown" | None, 기록에 가장 낮은 높이 한 줄."""
        from hd_align import read_gps
        is360 = lambda u: u.startswith(("pano/", "fish/"))
        near = {}                                          # 360 과 이어 준 그 밖의 사진 → 함께 본 점
        for (a, b), n in res["shared"].items():
            if is360(a) != is360(b):
                o = b if is360(a) else a
                near[o] = near.get(o, 0) + n
        near = [u for u, n in near.items() if n >= 15]
        if not near:
            return
        rel_h, hs, unknown = prep.get("rel_h") or {}, [], 0
        for label, rels in (prep.get("sources") or {}).items():
            own = [r for r in rels if r in near]
            if not own:
                continue
            known = {r: rel_h[r] for r in rels if r in rel_h}
            if any(known.values()):                        # 이륙 기준 높이가 기록된 영상(모두 0 이면 기록 없음)
                hs += [known[r] for r in own if r in known]
                continue
            g = {}
            for r in rels:                                 # 사진: DJI 는 이륙 기준 높이가 사진 안에 있음
                try:
                    v = read_gps(self.work / "images" / r)
                except Exception:  # noqa: BLE001
                    v = None
                if v:
                    g[r] = v
            if not g:
                continue                                   # 위치 기록이 없는 입력(땅에서 찍은 카메라) — 해당 없음
            if all(v[3] == "relative" for v in g.values()):
                hs += [g[r][2] for r in own if r in g]
            elif max(v[2] for v in g.values()) - min(v[2] for v in g.values()) >= HIGH_JOIN_M:
                unknown += 1                               # 높이를 오르내린 촬영인데 이륙 기준 높이를 모름
        if hs:
            low = min(hs)
            more = tr(f" (이어 준 드론 장면 {len(hs)}장)", f" ({len(hs)} drone views joined)")
            self.log(tr(f"   360 과 이어 준 드론 장면의 가장 낮은 높이: 이륙 지점 위 {low:.1f} m", f"   Lowest drone view joined to the 360 capture: {low:.1f} m above takeoff") + more)
            if low > HIGH_JOIN_M:
                self.join_note = "high"
                self.log(tr("   주의: 드론이 높이 올라간 뒤의 장면만 360 과 이어졌습니다. 360 쪽 크기와 자리가 틀릴 수 있으니 결과를 확인하세요. 드론이 땅에서 이륙하는 장면부터 넣으면 정확해집니다.",
                            "   Note: only drone views from high up joined the 360 capture. The size and position of the 360 part may be wrong — check the result. Include the drone's takeoff from the ground for an accurate join."))
        elif unknown:
            self.join_note = "unknown"
            self.log(tr("   주의: 360 과 이어 준 드론 장면의 높이를 알 수 없습니다. 드론이 땅에서 이륙하는 장면이 들어 있지 않으면 360 쪽 크기와 자리가 틀릴 수 있으니 결과를 확인하세요.",
                        "   Note: the height of the drone views joined to the 360 capture is unknown. If the drone's takeoff from the ground is not included, the size and position of the 360 part may be wrong — check the result."))

    def _fish_rig(self, colmap, env, db: Path, img: Path, prep: dict, out: Path | None = None):
        """360 원본: 렌즈마다 따로 위치 계산 → 렌즈 보정값(초점·왜곡)과 두 렌즈 사이 회전을 구해 DB 에 넣고 리그(한 몸)로 묶음.
        두 렌즈는 서로 반대쪽을 봐 겹치는 곳이 거의 없으므로, 리그로 묶어야 한 모델로 이어짐.
        → None(묶음 성공, 이어서 두 렌즈를 함께 계산) 또는 한 렌즈 결과 폴더(묶지 못했을 때)."""
        import sqlite3
        import numpy as np
        from hd_colmap import read_images, rotmat2qvec
        models = {}
        for j in (0, 1):
            lst = prep["lists"].get(f"fish_l{j}")
            if not lst:
                continue
            sp = (out or self.work) / f"sparse_lens{j}"
            if sp.exists():
                shutil.rmtree(sp)
            sp.mkdir(parents=True)
            try:
                self.run([colmap, "mapper", "--database_path", db, "--image_path", img, "--output_path", sp,
                          "--Mapper.image_list_path", lst], env=env)
            except RuntimeError as e:
                self.log(tr(f"   렌즈 {j + 1} 위치 계산 실패 ({e})", f"   Lens {j + 1}: pose estimation failed ({e})"))
                continue
            ms = sorted([d for d in sp.iterdir() if (d / "images.bin").exists()], key=lambda d: (d / "images.bin").stat().st_size, reverse=True)
            if ms:
                models[j] = ms[0]
                n_j = len(Path(lst).read_text(encoding="utf-8").split())
                n_r = len(read_images(ms[0] / 'images.bin'))
                self.log(tr(f"   렌즈 {j + 1}: {n_r}/{n_j}장 위치 계산 (렌즈 보정 포함)", f"   Lens {j + 1}: {n_r}/{n_j} images posed (lens calibrated)"))
            self.step_frac = 0.2 * (j + 1)
        if not models:
            raise RuntimeError(tr("어안 사진의 촬영 위치를 계산하지 못했습니다", "Could not estimate camera poses for the fisheye images"))
        big = max(models.values(), key=lambda m: (m / "images.bin").stat().st_size)
        if len(models) < 2:
            self.log(tr("   주의: 한 렌즈만 계산되어 그 렌즈 사진만으로 계속합니다", "   Note: only one lens could be posed — continuing with that lens only"))
            return big
        rigs = []
        for k in range(prep["fish"]["files"]):
            r = fisheye.rig_rotation(models[0], models[1], f"fish/f{k}/l0/", f"fish/f{k}/l1/")
            if not r:
                self.log(tr(f"   360 원본 {k + 1}: 두 렌즈 사이 각도를 정하지 못함 (같은 순간 사진이 적거나 기체가 한 방향으로만 돎)", f"   Raw 360 #{k + 1}: could not find the angle between the lenses (too few shared moments, or the camera only turned about one axis)"))
                continue
            X, err, n = r
            ang = float(np.degrees(np.arccos(np.clip((np.trace(X) - 1) / 2, -1, 1))))
            self.log(tr(f"   360 원본 {k + 1}: 두 렌즈 사이 회전 {ang:.1f}° (움직임 {n}쌍으로 계산, 어긋남 중앙값 {err:.1f}°)", f"   Raw 360 #{k + 1}: rotation between lenses {ang:.1f}° (from {n} motion pairs, median error {err:.1f}°)"))
            rigs.append({"cameras": [{"image_prefix": f"fish/f{k}/l0/", "ref_sensor": True},
                                     {"image_prefix": f"fish/f{k}/l1/", "cam_from_rig_rotation": [float(x) for x in rotmat2qvec(X)],
                                      "cam_from_rig_translation": [0.0, 0.0, 0.0]}]})
        if len(rigs) < prep["fish"]["files"]:
            self.log(tr("   주의: 두 렌즈를 묶지 못해 한 렌즈 사진만으로 계속합니다", "   Note: could not join the two lenses — continuing with one lens only"))
            return big
        cams = {}
        for m in models.values():
            cams.update(fisheye.read_cameras(m / "cameras.bin"))
        con = sqlite3.connect(str(db))
        try:
            for cid, c in cams.items():
                con.execute("UPDATE cameras SET params=?, prior_focal_length=1 WHERE camera_id=?",
                            (np.asarray(c["params"], dtype=np.float64).tobytes(), int(cid)))
            con.commit()
        finally:
            con.close()
        self._fish_cal = (models, rigs)
        if out is not None:                  # 보정값만 필요(다른 입력과 함께 — 펼친 사진으로 다시 계산)
            return None
        (self.work / "rig_config.json").write_text(json.dumps(rigs, indent=1), encoding="utf-8")
        self.run([colmap, "rig_configurator", "--database_path", db, "--rig_config_path", self.work / "rig_config.json"], env=env)
        self.log(tr("   두 렌즈를 한 몸(리그)으로 묶어 다시 계산합니다", "   Joining the two lenses as one rig and solving again"))
        return None

    def _pipeline(self):
        colmap, brush = find_colmap(), find_brush()
        if not colmap:
            raise RuntimeError(tr("COLMAP 을 찾지 못했습니다 (engines/colmap)", "COLMAP not found (engines/colmap)"))
        if not brush:
            raise RuntimeError(tr("Brush 를 찾지 못했습니다 (engines/brush)", "Brush not found (engines/brush)"))
        env = colmap_env(colmap)
        self._gpu = False                               # COLMAP 은 CPU 로(우리 빌드에는 그래픽카드용 특징점 코드가 없음)
        colmap, note = colmap_that_starts(colmap, env)
        if note:
            self.log("   " + note)
        self.log(f"   COLMAP: {Path(colmap).name}")
        P = self.preset
        img = self.work / "images"
        db = self.work / "database.db"

        # 1 사진·영상 준비
        self.begin("prep")
        prep = self._prepare(img, P)
        n_img, use_gps, has_pano = prep["n"], prep["use_gps"], prep["pano"]
        pose_gps = prep["pose_gps"]                     # 사진 맞추기 · 위치 계산에 GPS 를 쓸지
        self.end("prep")

        # 2 특징점 — 일반 사진·영상 프레임(렌즈 모르는 카메라)과 360 펼친 사진(화각을 아는 카메라)을 따로
        self.begin("features")
        if db.exists():
            db.unlink()
        seen = {"n": 0}

        def feat_watch(line):
            if "Processed file" in line or re.search(r"\[\d+/\d+\]", line):
                seen["n"] += 1
                self.step_frac = seen["n"] / max(n_img, 1)
        gpu = [] if self._gpu else ["--FeatureExtraction.use_gpu", "0"]
        mp, side = largest_photo(img)
        threads = {"n": feature_threads(mp, side)}
        self.log(tr(f"   특징점: 스레드 {threads['n']}개 (가장 큰 사진 {mp:.1f}백만 화소 · 메모리에 맞춤)",
                    f"   Features: {threads['n']} threads (largest photo {mp:.1f} megapixels, fitted to the memory)"))

        def features(cmd, **kw):
            """특징점 뽑기. 메모리가 모자라 죽은 것으로 보이면 스레드를 반으로 줄여 한 번만 다시(뽑아 둔 사진은 건너뜀)."""
            try:
                self.run([*cmd, "--FeatureExtraction.num_threads", threads["n"]], **kw)
            except RuntimeError:
                if self.last_code not in MEMORY_CODES or threads["n"] <= 1:
                    if self.last_code in MEMORY_CODES:
                        raise RuntimeError(tr("사진에서 특징점을 뽑다가 메모리가 모자랐습니다. 다른 프로그램을 닫고 다시 하거나, 품질을 '빠르게'로 낮춰 주세요.",
                                              "Ran out of memory while extracting features. Close other programs and try again, or choose the Fast quality.")) from None
                    raise
                threads["n"] = max(1, threads["n"] // 2)
                self.log(tr(f"   메모리가 모자란 것으로 보여 스레드 {threads['n']}개로 다시 합니다", f"   Looks like it ran out of memory - trying again with {threads['n']} threads"))
                try:
                    self.run([*cmd, "--FeatureExtraction.num_threads", threads["n"]], **kw)
                except RuntimeError:
                    if self.last_code in MEMORY_CODES:
                        raise RuntimeError(tr("사진에서 특징점을 뽑다가 메모리가 모자랐습니다. 다른 프로그램을 닫고 다시 하거나, 품질을 '빠르게'로 낮춰 주세요.",
                                              "Ran out of memory while extracting features. Close other programs and try again, or choose the Fast quality.")) from None
                    raise

        if prep["lists"].get("persp"):
            features([colmap, "feature_extractor", "--database_path", db, "--image_path", img, "--image_list_path", prep["lists"]["persp"],
                      "--ImageReader.single_camera_per_folder", "1", "--ImageReader.camera_model", "OPENCV", *gpu], env=env, watch=feat_watch)
        if prep["lists"].get("pano"):
            features([colmap, "feature_extractor", "--database_path", db, "--image_path", img, "--image_list_path", prep["lists"]["pano"],
                      "--ImageReader.single_camera_per_folder", "1", "--ImageReader.camera_model", "SIMPLE_PINHOLE",
                      "--ImageReader.camera_params", prep["pano_params"], "--ImageReader.mask_path", self.work / "masks", *gpu],
                     env=env, watch=feat_watch)
        if prep["lists"].get("unfold"):   # 360 원본을 보정해 펼친 사진(다른 입력과 함께 쓸 때) — 화각을 아는 일반 사진
            features([colmap, "feature_extractor", "--database_path", db, "--image_path", img, "--image_list_path", prep["lists"]["unfold"],
                      "--ImageReader.single_camera_per_folder", "1", "--ImageReader.camera_model", "SIMPLE_PINHOLE",
                      "--ImageReader.camera_params", prep["unfold"]["params"], "--ImageReader.mask_path", self.work / "masks",
                      # 펼친 사진은 한 순간에 14장 — 장마다 특징이 많으면(평균 4,800) 순서대로 맞추기가 길어짐(특징 수의 제곱). 이어 붙인 360 은 평균 1,700. 상한 1,500 이면 방향이 여럿인 점까지 평균 약 1,800
                      "--SiftExtraction.max_num_features", "1500", *gpu],
                     env=env, watch=feat_watch)
        if prep["lists"].get("pano") or prep["lists"].get("unfold"):
            # 여러 방향을 한 몸(리그)으로 — 방향끼리의 각도는 정확히 알고 있음
            self.run([colmap, "rig_configurator", "--database_path", db, "--rig_config_path", self.work / "rig_config.json"], env=env)
        if prep["lists"].get("fish"):   # 360 원본 어안 — 렌즈마다 한 카메라(초점·왜곡은 위치 계산 때 보정), 특징점은 2048px(NVIDIA)·1600px(CPU, 맥 사진당 약 0.5초)로 줄여 찾음
            fp = prep["fish"]
            features([colmap, "feature_extractor", "--database_path", db, "--image_path", img, "--image_list_path", prep["lists"]["fish"],
                      "--ImageReader.single_camera_per_folder", "1", "--ImageReader.camera_model", "OPENCV_FISHEYE",
                      "--ImageReader.camera_params", f"{fp['f0']:.3f},{fp['f0']:.3f},{fp['side'] / 2},{fp['side'] / 2},0,0,0,0",
                      "--ImageReader.mask_path", self.work / "masks",
                      "--FeatureExtraction.max_image_size", fish_feat_size(fp["side"]), *gpu],
                     env=env, watch=feat_watch)
        self.end("features")

        # 3 맞추기
        self.begin("match")
        mgpu = [] if self._gpu else ["--FeatureMatching.use_gpu", "0"]
        rig = ["--FeatureMatching.rig_verification", "1", "--FeatureMatching.skip_image_pairs_in_same_frame", "1"] if has_pano else []
        if pose_gps:
            # 일반 사진은 가까운 25장 — 40장일 때 교량 621장 맞추기 132초, 25장으로 92초에 같은 등록 수
            self.log(tr("   GPS 로 가까운 사진끼리만 맞춥니다", "   Matching only nearby photos using GPS"))
            cmd = [colmap, "spatial_matcher", "--database_path", db,
                   "--SpatialMatching.max_num_neighbors", "120" if has_pano else "80" if prep["fish"] else "25",
                   "--SpatialMatching.max_distance", "1000"]
        elif n_img <= 400 and not prep["video"] and not has_pano:
            cmd = [colmap, "exhaustive_matcher", "--database_path", db]
        else:
            self.log(tr("   찍은 순서대로 이웃끼리 맞춥니다", "   Matching neighbours in capture order") + (tr(" (360도는 같은 순간의 12방향을 함께)", " (360°: the 12 views of each moment together)") if has_pano else ""))
            cmd = [colmap, "sequential_matcher", "--database_path", db, "--SequentialMatching.overlap", "20" if not has_pano else "10"]

        def match_watch(line):
            m = re.search(r"\[(\d+)/(\d+)", line)
            if m:
                self.step_frac = int(m.group(1)) / max(int(m.group(2)), 1)
        self.run(cmd + mgpu + rig, env=env, watch=match_watch)
        if cmd[1] == "sequential_matcher" and not prep["fish"] and len(prep.get("sources") or {}) > 1:
            # 순서대로만 맞추면 다른 입력(영상 · 폴더)의 사진과는 한 번도 맞춰 보지 않음 → 입력 사이를 잇는 짝을 따로 찾음
            import crossmatch
            self.log(tr("   입력 사이를 잇는 사진을 찾습니다", "   Looking for images that join the inputs"))
            t0 = time.time()
            res = crossmatch.link(db, prep["sources"], self.work,
                                  lambda f: self.run([colmap, "matches_importer", "--database_path", db, "--match_list_path", f,
                                                      "--match_type", "pairs"] + mgpu + rig, env=env),
                                  cancelled=lambda: self._cancel)
            for (la, lb), (n, na, nb) in (res or {}).get("links", {}).items():
                self.log(tr(f"     {la} ↔ {lb}: 이어지는 순간 {n}쌍", f"     {la} ↔ {lb}: {n} joining moment pairs") if n
                         else tr(f"     {la} ↔ {lb}: 맞은 곳이 너무 적어 잇지 않음 (순간 {res['cut'][(la, lb)]}쌍 · {crossmatch.MIN_LINK}쌍 이상 필요)",
                                 f"     {la} ↔ {lb}: too little in common — not joined ({res['cut'][(la, lb)]} moment pairs, {crossmatch.MIN_LINK} needed)") if (la, lb) in res.get("cut", {})
                         else tr(f"     {la} ↔ {lb}: 이어지는 곳을 찾지 못함", f"     {la} ↔ {lb}: nothing found that joins them"))
            if res:
                self.log(tr(f"     사진 {res['pairs']}쌍을 맞춰 봄 ({time.time() - t0:.0f}초)", f"     {res['pairs']} image pairs tried ({time.time() - t0:.0f} s)"))
            prep["links"] = res
        self.end("match")

        # 4 위치 계산
        self.begin("mapper")
        # GPS 사진: GPS 를 함께 쓰는 pose_prior_mapper 가 가장 안정적 (global_mapper 는 실행마다 결과가 달라 가끔 찌그러짐 —
        # 2026-12-06 교량 621장: global_mapper 는 621장을 붙였지만 GPS 와 46 m 어긋나 점검 탈락)
        # 결과를 '위치 계산된 사진 수 + GPS 와 어긋난 정도'로 점검하고, 기준에 못 미치면 다음 방식으로 다시 계산해 가장 좋은 것을 씀
        from hd_colmap import read_images, read_points
        # pose_prior_mapper 는 실행마다 결과가 달라(같은 자료 0.6 m · 5.1 m) 기준 미달이면 한 번 더 해 본 뒤 다음 방식으로
        order = ["pose_prior_mapper", "pose_prior_mapper", "global_mapper", "mapper"] if pose_gps else ["global_mapper", "mapper"]
        tried = []
        if prep["fish"]:
            single = self._fish_rig(colmap, env, db, img, prep)
            if single:                       # 두 렌즈를 묶지 못함 → 한 렌즈 결과만으로 계속
                order = []
                reg = len(read_images(single / "images.bin"))
                tried.append(dict(dir=single, reg=reg, res=gps_check(single, img) if pose_gps else None, ok=True, n_models=1, forced=True))
        for i, mapper in enumerate(order):
            sp = self.work / (f"sparse_{mapper}" + (f"_{order[:i].count(mapper) + 1}" if mapper in order[:i] else ""))
            if sp.exists():
                shutil.rmtree(sp)
            sp.mkdir(parents=True)
            extra = []
            if has_pano:      # 360 펼친 사진은 화각·방향을 정확히 알고 있으므로 고정
                g = mapper == "global_mapper"
                extra = ["--GlobalMapper.refine_sensor_from_rig" if g else "--Mapper.ba_refine_sensor_from_rig", "0"]
                # 일반 사진 · 영상이 함께 있으면 그쪽 렌즈 값(초점 · 왜곡)은 계산해야 함 — 같이 고정하면 처음 어림값에 묶여 모양이 틀어짐
                # (360 + 드론 영상: 드론 초점 1536 → 실제 911, GPS 와 어긋남 10.8 m → 2.8 m. 풀어 둬도 360 쪽 초점은 480 ± 0.5 로 그대로)
                if not prep["lists"].get("persp"):
                    extra += (["--GlobalMapper.ba_refine_focal_length", "0", "--GlobalMapper.ba_refine_extra_params", "0"] if g else
                              ["--Mapper.ba_refine_focal_length", "0", "--Mapper.ba_refine_extra_params", "0"])
            if mapper != "global_mapper":
                # 전체 다시 맞추기(전역 번들 조정)를 사진이 40% 늘 때마다·최대 2번 다듬기로 (기본 10%·5번)
                # 교량 621장(맥): 28.4분 → 14.1분, 614장·GPS 어긋남 0.069 → 0.071 m 로 같음
                extra += ["--Mapper.ba_global_frames_ratio", "1.4", "--Mapper.ba_global_points_ratio", "1.4",
                          "--Mapper.ba_global_max_refinements", "2"]
            # 진행률: COLMAP 이 사진을 붙일 때마다 내는 'Registering image #12 (num_reg_frames=340)'(옛 형식 '(340)')를 셈
            reg_seen = {"n": 0, "logged": 0}
            share = 1 / max(len(order), 1)

            def map_watch(line, i=i):
                m = re.search(r"Registering image #\d+ \((?:num_reg_\w+=)?(\d+)\)", line)
                if not m:
                    return
                n = int(m.group(1))
                reg_seen["n"] = max(reg_seen["n"], n)
                self.step_frac = min(i * share + share * reg_seen["n"] / max(n_img, 1), 0.99)
                step = max(10, n_img // 20)                    # 약 5% 마다 한 줄
                if reg_seen["n"] - reg_seen["logged"] >= step:
                    reg_seen["logged"] = reg_seen["n"]
                    self.log(tr(f"   위치 계산 {reg_seen['n']}/{n_img}장", f"   posed {reg_seen['n']}/{n_img} images"))
            try:
                self.run([colmap, mapper, "--database_path", db, "--image_path", img, "--output_path", sp, *extra], env=env,
                         watch=map_watch)
            except RuntimeError as e:
                self.log(tr(f"   {mapper} 실패 ({e})", f"   {mapper} failed ({e})"))
                continue
            models = sorted([d for d in sp.iterdir() if (d / "images.bin").exists()],
                            key=lambda d: (n_posed(d / "images.bin"), d.name), reverse=True)
            if not models:
                self.log(tr(f"   {mapper}: 결과 없음", f"   {mapper}: no result"))
                continue
            reg = len(read_images(models[0] / "images.bin"))
            res = gps_check(models[0], img) if pose_gps else None
            ok = reg >= 0.7 * n_img and (res is None or res["ok"])
            self.log(tr(f"   {mapper}: {reg}/{n_img}장", f"   {mapper}: {reg}/{n_img} images") + ((tr(", GPS 와 어긋남 ", ", GPS error ") + f"{res['median']:.1f} m" + tr(f" (기준 {max(2.0, 0.01 * res['spread']):.1f} m)", f" (limit {max(2.0, 0.01 * res['spread']):.1f} m)")) if res else "") + (tr(" — 통과", " — passed") if ok else tr(" — 기준 미달", " — below threshold")))
            tried.append(dict(dir=models[0], reg=reg, res=res, ok=ok, n_models=len(models)))
            self.step_frac = (i + 1) / len(order)
            if ok:
                break
        if not tried:
            raise RuntimeError(tr("촬영 위치를 계산하지 못했습니다 (사진끼리 겹치는 부분이 부족할 수 있음)", "Could not estimate camera poses (the photos may not overlap enough)"))
        # 통과한 것 → 사진을 거의 다 붙인 것(가장 많이 붙인 수의 95% 이상) 중 GPS 와 덜 어긋난 것 → 붙인 수
        top = max(t["reg"] for t in tried)
        pick = max(tried, key=lambda t: (t["ok"], t["reg"] >= 0.95 * top, -(t["res"]["median"] if t["res"] else 0), t["reg"]))
        best = pick["dir"]
        if not pick["ok"]:
            self.log(tr("   주의: 점검 기준을 통과한 결과가 없어 가장 나은 결과로 계속합니다 (결과가 기울거나 어긋날 수 있음)", "   Note: no result passed the checks — continuing with the best one (the result may be tilted or misplaced)"))
        self.log(tr(f"   {pick['reg']}/{n_img}장 위치 계산", f"   {pick['reg']}/{n_img} images posed") + (tr(f" (조각 {pick['n_models']}개 중 가장 큰 것 사용)", f" (largest of {pick['n_models']} pieces used)") if pick["n_models"] > 1 else ""))
        self._check_inputs(best, prep, pick, n_img)
        up = None
        raw_paths = (prep["fish"] or prep.get("unfold") or {}).get("paths")
        if raw_paths:      # 360 원본: 렌즈 방향이 기종마다 달라(앞뒤·위아래) 사진만으로는 위를 모름 → 기울기 센서
            try:
                import imu360
                up = imu360.up_from_imu(best, raw_paths, log=self.log)
            except Exception as e:  # noqa: BLE001
                self.log(tr(f"   기울기 센서를 읽지 못했습니다: {e}", f"   Could not read the motion sensor: {e}"))
            if up is None:
                self.log(tr("   주의: 기울기 센서로 위 방향을 정하지 못해 결과가 기울어 보일 수 있습니다", "   Note: could not find 'up' from the motion sensor — the result may look tilted"))
        geo_gps = use_gps
        if not use_gps and prep.get("gps_n", 0) >= 10:
            # 입력 일부에만 GPS(예: 드론 + GPS 없는 360) — 맞추기에는 못 쓰지만, 한 덩어리로 이어졌으면 그 GPS 로 전체의 지도 위치 · 크기를 정함
            res = gps_check(best, img)
            # 여기서는 GPS 사진의 90% 가 맞아야 함(맞추기 점검은 60%) — 입력 하나가 통째로 어긋난 채 지도에 올라가지 않게
            geo_gps = bool(res and res["ok"] and res["width"] >= 5 and res["kept"] >= 0.9 * res["n"])
            if res and geo_gps and up is not None:
                # 수평은 기울기 센서로 두고(GPS 높이는 수 m 씩 흔들려 넓은 현장에서도 1~2° 기울 수 있음), 방향 · 크기 · 위치만 GPS 로. 둘의 차이는 기록
                import numpy as np
                ang = float(np.degrees(np.arccos(np.clip(float(np.dot(up / np.linalg.norm(up), res["up"])), -1, 1))))
                self.log(tr(f"   기울기 센서와 GPS 의 위 방향 차이 {ang:.1f}°", f"   'up' from the motion sensor and from GPS differ by {ang:.1f}°")
                         + (tr(" (차이가 큽니다. 결과의 기울기를 확인해 주세요)", " (large difference — please check the tilt of the result)") if ang > 8 else ""))
            if res:
                self.log(tr(f"   GPS 있는 사진 {res['n']}장과 어긋남 {res['median']:.1f} m", f"   {res['n']} images with GPS: error {res['median']:.1f} m")
                         + (tr(" — 지도 위치에 씁니다", " — used for the map position") if geo_gps
                            else tr(" — 지도 위치에는 쓰지 않습니다(어긋남이 크거나 한 줄로만 찍힘)", " — not used for the map position (error too large, or taken along one line only)")))
        import os
        # 점 다시 만들기: 정해진 위치로 점을 더 만듦(삼각측량 각도 문턱을 낮추고 두 장만 본 점도). 360 은 기본으로 켬 —
        # 윈도 시험(2026-12-12, 360 순간 250): 점 15만 → 32만, PSNR +0.13 dB · 하위 10% +0.53 dB, 가우시안 17% 적음.
        # HD_STUDIO_RETRI=0 이면 끔, =1 이면 일반 사진에도 켬(시험용)
        retri = os.environ.get("HD_STUDIO_RETRI")
        if (retri != "0") if retri else bool(prep["fish"] or has_pano):
            rt = self.work / "sparse_retri"
            if rt.exists():
                shutil.rmtree(rt)
            rt.mkdir()
            n0 = len(read_points(best / "points3D.bin")[0])
            try:
                self.run([colmap, "point_triangulator", "--database_path", db, "--image_path", img, "--input_path", best,
                          "--output_path", rt, "--Mapper.tri_min_angle", "1.0", "--Mapper.filter_min_tri_angle", "1.0",
                          "--Mapper.tri_ignore_two_view_tracks", "0"], env=env)
                n1 = len(read_points(rt / "points3D.bin")[0])
                self.log(tr(f"   점 다시 만들기: {n0:,} → {n1:,}개", f"   Re-triangulated points: {n0:,} → {n1:,}"))
                if n1 > n0:
                    best = rt
            except RuntimeError as e:
                self.log(tr(f"   점 다시 만들기 실패 ({e}) — 원래 점으로 계속", f"   Re-triangulation failed ({e}) — keeping the original points"))
        best, geo_gps = self._check_join(colmap, env, db, best, prep, geo_gps)
        self.end("mapper")

        # 5 왜곡 보정
        self.begin("undistort")
        ds = self.work / "dataset"
        if ds.exists():
            shutil.rmtree(ds)
        s0 = ds / "sparse" / "0"
        if prep["fish"]:   # 어안 한 장 → 렌즈 축 1 + 둘레 6방향 90° 일반 사진(렌즈 밖은 마스크)
            nv = fisheye.make_dataset(best, img, ds, P["pano"], log=self.log, cancel=lambda: self._cancel)
            if nv is None:
                raise Cancelled()
            self.log(tr(f"   학습용 사진 {nv}장 ({P['pano']}px)", f"   {nv} training images ({P['pano']}px)"))
        else:
            self.run([colmap, "image_undistorter", "--image_path", img, "--input_path", best, "--output_path", ds,
                      "--output_type", "COLMAP"], env=env)
            s0.mkdir(parents=True, exist_ok=True)
            for f in (ds / "sparse").glob("*.bin"):
                if f.name.startswith("._"):                # 외장 드라이브(exFAT)에서 macOS 가 만드는 짝 파일
                    continue
                shutil.move(str(f), s0 / f.name)
            if prep.get("unfold"):                         # 펼친 360 원본의 렌즈 밖 마스크를 학습에도
                for mp in (self.work / "masks" / "fish").rglob("*.png"):
                    rel = mp.relative_to(self.work / "masks")
                    if not mp.name.startswith("._") and (ds / "images" / str(rel)[:-4]).exists():
                        (ds / "masks" / rel).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(mp, ds / "masks" / rel)
        self.end("undistort")

        # 6 학습
        self.begin("train")
        train_dir = self.work / "train"
        if train_dir.exists():
            shutil.rmtree(train_dir)
        train_dir.mkdir()
        import os
        steps = int(os.environ.get("HD_STUDIO_STEPS") or P["steps"])   # 시험용으로 학습 횟수만 줄일 때
        srcs = prep.get("sources") or {}
        longer = {"extra": 0}                              # 늘린 학습 횟수 — 첫 중간 저장 때 '약 n분 더' 를 알림
        if (not os.environ.get("HD_STUDIO_STEPS") and len(srcs) > 1 and prep["lists"].get("persp")
                and (prep["lists"].get("pano") or prep["lists"].get("unfold"))):
            # 360 과 일반 사진 · 영상을 함께: 학습은 사진을 고르게 뽑으므로 장수가 적은 쪽(보통 드론)이 덜 학습됨 → 횟수를 늘림
            # (360 1,200장 + 드론 254장, 7,000회: 드론 시점이 뿌옇게 남음 → 15,000회에서 걷힘). 기본값의 2배까지.
            more = min(2 * steps, max(steps, 10 * prep["n"]))
            if more > steps:
                self.log(tr(f"   여러 촬영을 함께 넣어 학습을 더 합니다 ({steps:,} → {more:,}회)",
                            f"   Several captures together — training for longer ({steps:,} → {more:,} steps)"))
                longer["extra"] = more - steps
                steps = more
        t0w = {"t": time.time()}
        span = {"a": 0.0, "b": 1.0}                         # 나눠 학습할 때 이 칸이 차지하는 진행률 구간

        def watch_exports(stop_watch, train_dir, steps):
            # Brush 는 진행률을 출력하지 않음 → 중간 저장 파일(10% 마다)이 생긴 시각으로 남은 시간을 추정
            seen_at, files = {}, {}
            t_train = t0w["t"]
            while True:
                stopped = stop_watch.wait(2)                       # 멈춘 뒤에도 한 번 더 봄 — 마지막 저장 줄이 빠지지 않게
                for f in train_dir.glob("export_*.ply"):          # Brush 는 export_0500.ply 처럼 0 을 붙임
                    m = re.match(r"export_(\d+)\.ply", f.name)
                    if m and int(m.group(1)) not in seen_at:
                        seen_at[int(m.group(1))] = time.time() - t_train
                        files[int(m.group(1))] = f
                        self.log(tr(f"   학습 {int(m.group(1)):,}/{steps:,}회", f"   training {int(m.group(1)):,}/{steps:,} steps"))
                        if longer["extra"] and int(m.group(1)) > 0:    # 지금까지의 빠르기로 어림
                            mins = max(1, round(seen_at[int(m.group(1))] / int(m.group(1)) * longer["extra"] / 60))
                            longer["extra"] = 0
                            self.log(tr(f"   여러 촬영을 함께 넣어 늘린 학습은 약 {mins}분 더 걸립니다",
                                        f"   The longer training for several captures adds about {mins} min"))
                if seen_at:
                    last = max(seen_at)
                    for d, f in list(files.items()):       # 중간 저장은 진행률 확인용 → 마지막 것만 남김
                        if d != last:
                            try:
                                f.unlink()
                            except OSError:
                                pass
                            files.pop(d, None)
                    per_step = seen_at[last] / last
                    self.step_frac = span["a"] + (span["b"] - span["a"]) * min(0.99, (time.time() - t_train) / (per_step * steps))
                else:
                    self.step_frac = span["a"] + (span["b"] - span["a"]) * min(0.05, (time.time() - t_train) / 1200)
                if stopped:
                    return
        benv = dict(os.environ, RUST_LOG="warn")
        flags = brush_flags(brush)
        # 가우시안 수 상한: 프리셋 값과 그래픽 메모리 식(engine_splat_cap)으로 정한 값 중 작은 것 (고품질은 프리셋 상한이 없어 식만)
        long_side = P["max_size"] or 16384
        try:
            cams = fisheye.read_cameras(s0 / "cameras.bin")
            train_long = max(min(long_side, max(c["w"], c["h"])) for c in cams.values())
        except Exception:  # noqa: BLE001
            train_long = 5472.0
        newer = all(f in flags for f in NEW_ENGINE_FLAGS)   # 새 엔진만: 메모리 지키기·체크포인트·이어서 학습
        vram = gpu_total_gb()
        is360 = bool(prep.get("pano") or prep.get("fish"))
        pen_args = default_penalty_args(is360, flags, extra_brush_args())   # 벌점 기본값: 360 만 켬
        penalty = penalty_on([*pen_args, *extra_brush_args()])
        if pen_args:
            self.log(tr("   360 입력: 가우시안 벌점(불투명도·크기 0.01)을 켭니다", "   360 input: splat penalty (opacity and scale 0.01) on"))

        def splat_cap(log=None):
            c = [x for x in (P.get("splats"), engine_splat_cap(train_long, penalty, log=log, pano=is360, limit=P.get("splats"))) if x]
            return min(c) if c else None
        cap = splat_cap(self.log)
        if splats_override():                           # 시험용: 가우시안 상한을 직접(식보다 커도) — 멈추면 아래 다시 학습 규칙 그대로
            cap = splats_override()
        if newer:
            self.log(tr(f"   엔진: 메모리 지키기 {vram or 0:.1f} GB · 체크포인트 {CHECKPOINT_EVERY:,}회마다 (멈추면 이어서 학습)",
                        f"   Engine: memory guard {vram or 0:.1f} GB · checkpoint every {CHECKPOINT_EVERY:,} steps (resume if stopped)"))

        def it_of(f):
            return int(re.findall(r"\d+", f.name)[-1])

        def train_once(ds, train_dir, cap, steps=steps, extra=()):
            """학습 한 번 → 마지막 저장 PLY. extra = Brush 에 더 넘길 옵션.
            멈추면: 새 엔진이고 메모리 부족(코드 3) 또는 그래픽 장치 멈춤(코드 1 + GPU_LOST 줄)·체크포인트가 있으면 한 번만 멈춘 개수의
            85% 로 이어서 학습, 그래도 안 되면(또는 옛 엔진)
            멈춘 개수의 70% 로 처음부터 한 번 더."""
            every = max(steps // 10, 500)
            ckpt = Path(train_dir) / "checkpoint" / "train.hsck"

            def exports():
                return sorted(train_dir.glob("export_*.ply"), key=it_of)

            def hs_val(kind, key):   # 이번 실행의 마지막 HS_<kind> 줄의 key= 값 (예: HS_FAIL iter=5600 splats=5620741)
                for ln in reversed(self.last_hs):
                    if ln.startswith("HS_" + kind):
                        m = re.search(r"\b" + key + r"=(\d+)", ln)
                        if m:
                            return int(m.group(1))
                return None

            def fail_splats():
                return hs_val("FAIL", "splats")

            resumed = restarted = kept = False
            busy_n = 0
            resume = None
            while True:
                cmd = [brush, ds, "--total-train-iters" if "total-train-iters" in flags else "--total-steps", str(steps),
                       "--sh-degree", str(P["sh"]), "--max-resolution", str(long_side),
                       "--export-every", str(every), *eval_args(steps), "--export-path", train_dir,
                       "--export-name", "export_{iter}.ply", *extra, *pen_args, *extra_brush_args()]
                if cap and "max-splats" in flags:                  # 가우시안 수 상한(그래픽 메모리·속도·파일 크기)
                    cmd += ["--max-splats", str(cap)]
                if prep.get("exposure") and "exposure-compensation" in flags:   # 하랑드론 빌드: 사진마다 다른 밝기·색 보정
                    cmd.append("--exposure-compensation")
                if newer:
                    if vram and os.environ.get("HD_STUDIO_MEMGUARD", "1") != "0":   # 시험용 HD_STUDIO_MEMGUARD=0 이면 뺌
                        cmd += ["--gpu-mem-budget", f"{vram:.1f}"]      # 실행 중 안전장치: 75% 넘으면 늘리기만 멈춤
                    cmd += ["--checkpoint-every", str(CHECKPOINT_EVERY)]
                    if resume:
                        cmd += ["--resume", resume]
                t0w["t"] = time.time()
                stop_watch = threading.Event()
                watcher = threading.Thread(target=watch_exports, args=(stop_watch, train_dir, steps), daemon=True)
                watcher.start()
                err = None
                try:
                    self.run(cmd, env=benv, cwd=train_dir)           # Brush 가 만드는 target/autotune 캐시를 작업 폴더에
                except RuntimeError as e:                            # 취소(Cancelled)는 그대로 올려 보냄
                    err = e
                finally:
                    stop_watch.set()
                    watcher.join(timeout=10)
                cands = exports()
                last_it = it_of(cands[-1]) if cands else 0
                # 옛 Brush 는 그래픽 장치 오류가 나도 코드 0 으로 끝날 때가 있음 → 마지막 저장 반복 수로 끝까지 했는지 확인
                if err is None and last_it >= steps:
                    break
                n_last = fail_splats() or (ply_count(cands[-1]) if cands else None)
                # 멈춘 회차: 엔진 HS_FAIL iter= (새 엔진) › 마지막 저장 PLY 회차 — 저장 PLY 는 3,000회마다라 실제보다 이를 수 있음
                stop_it = hs_val("FAIL", "iter") or last_it
                self.log(tr(f"   학습이 {stop_it:,}/{steps:,}회에서 멈췄습니다", f"   Training stopped at {stop_it:,}/{steps:,} steps")
                         + (f" ({err})" if err else "")
                         + (tr(f" — 그때 가우시안 {n_last:,}개", f" — {n_last:,} splats at that point") if n_last else ""))
                gpu_stop = self.last_code == 3 or (self.last_code == 1 and self.last_gpu_lost)
                busy = self.last_code == 1 and getattr(self, "last_gpu_busy", False)
                if newer and busy and not resumed and not restarted:
                    # 맥: 화면을 쓰는 다른 프로그램에 밀려 그래픽 명령이 버려진 것(Impacting Interactivity) — 메모리 부족이 아니므로
                    # 가우시안 수를 줄이지 않음. 한 번은 저절로(체크포인트가 있으면 거기서, 없으면 처음부터), 또 멈추면 물어봄(두 번까지)
                    busy_n += 1
                    if busy_n > 1:
                        msg = (tr(f"화면을 쓰는 다른 프로그램 때문에 3DGS 학습이 {stop_it:,}/{steps:,}회에서 멈췄습니다 (그래픽 메모리 부족이 아닙니다).",
                                  f"3DGS training stopped at {stop_it:,}/{steps:,} steps because another program was using the graphics (not out of GPU memory)."),
                               tr("3D 화면 · 영상 · 게임처럼 그래픽을 많이 쓰는 프로그램을 닫은 뒤 다시 시도해 주세요.",
                                  "Close programs that use the graphics heavily (3D views, video, games), then try again."))
                        if busy_n > 3 or self.ask("gpu_busy", msg[0], [msg[1]],
                                                  [("continue", tr("다시 시도", "Try again")), ("stop", tr("그만두기", "Stop"))]) != "continue":
                            raise RuntimeError(msg[0] + " " + msg[1] + tr(" (중간 결과는 work/train 에 있음)", " (partial result in work/train)"))
                    else:
                        time.sleep(15)                     # 바로 다시 하면 같은 까닭으로 또 끊김
                    kept, resume = True, (str(ckpt) if ckpt.exists() else None)
                    self.train_note = "resumed"
                    if resume:
                        ck_it = hs_val("CKPT", "iter")
                        at_ko, at_en = (f"({ck_it:,}회)", f"(step {ck_it:,}) ") if ck_it else ("", "")
                        self.log(tr(f"   화면을 쓰는 다른 프로그램 때문에 학습이 끊겼습니다 — 마지막 체크포인트{at_ko}부터 같은 설정으로 이어서 학습합니다",
                                    f"   Training was interrupted by another program using the graphics — resuming from the last checkpoint {at_en}with the same settings"))
                    else:
                        self.log(tr("   화면을 쓰는 다른 프로그램 때문에 학습이 끊겼습니다 — 같은 설정으로 처음부터 다시 학습합니다",
                                    "   Training was interrupted by another program using the graphics — training again from the start with the same settings"))
                        for f in cands:
                            f.unlink(missing_ok=True)
                        self.step_frac = span["a"]
                    continue
                if newer and not resumed and not restarted and gpu_stop and ckpt.exists() and n_last:
                    # 메모리 부족(코드 3) 또는 그래픽 장치 멈춤(코드 1 + Failed to read counts·device lost·Impacting Interactivity)
                    # → 한 번만, 마지막 체크포인트부터 상한을 멈춘 개수의 85% 로 이어서 (앞 학습을 버리지 않음). 또 멈추면 70% 로 처음부터
                    resumed, resume = True, str(ckpt)
                    self.train_note = "reduced"
                    cap = max(300_000, int(n_last * 0.85))
                    ck_it = hs_val("CKPT", "iter")
                    at_ko, at_en = (f"({ck_it:,}회)", f"(step {ck_it:,}) ") if ck_it else ("", "")
                    self.log(tr(f"   마지막 체크포인트{at_ko}부터 가우시안 최대 {cap / 1e6:.2f}백만 개로 이어서 학습합니다",
                                f"   Resuming from the last checkpoint {at_en}with at most {cap / 1e6:.2f} million splats"))
                    continue
                if restarted or not n_last or "max-splats" not in flags:
                    raise RuntimeError(tr(f"3DGS 학습이 {stop_it:,}/{steps:,}회에서 멈췄습니다. 그래픽 메모리가 부족했을 수 있습니다 — "
                                          "'빠르게'·'보통'으로 다시 하거나 사진 수를 줄여 주세요 (중간 결과는 work/train 에 있음)",
                                          f"3DGS training stopped at {stop_it:,}/{steps:,} steps, probably out of GPU memory — "
                                          "try again with Fast or Normal, or with fewer photos (partial result in work/train)"))
                # 한 번 더: 멈춘 때 가우시안 수의 70% 를 상한으로 처음부터 다시 학습
                restarted, resume = True, None
                self.train_note = "reduced"
                cap = max(300_000, int(min(n_last, cap or n_last) * 0.7) // 100_000 * 100_000)   # 식 최소와 같게(멈춘 개수보다 크지 않게)
                self.log(tr(f"   가우시안 최대 {cap / 1e6:.1f}백만 개로 줄여 처음부터 다시 학습합니다",
                             f"   Training again from the start with at most {cap / 1e6:.1f} million splats"))
                for f in cands:
                    f.unlink(missing_ok=True)
                shutil.rmtree(ckpt.parent, ignore_errors=True)
                self.step_frac = span["a"]
            shutil.rmtree(ckpt.parent, ignore_errors=True)     # 끝까지 갔으면 체크포인트(가우시안 450만 개 약 1.7 GB)는 지움
            cands = exports()
            final = cands[-1]                                  # 가장 마지막 반복의 저장 파일
            for f in cands[:-1]:                               # 학습이 끝나는 순간 남은 중간 저장 정리
                try:
                    f.unlink()
                except OSError:
                    pass
            return final

        cells = n_cells(s0, P, self.log)
        if cells <= 1:
            final = train_once(ds, train_dir, cap)
        else:
            from hd_partition import make_subset, merge, plan, to_json
            self.log(tr(f"   큰 장면이라 {cells}칸으로 나눠 학습합니다 (칸마다 가우시안 최대 {(cap or 0) / 1e6:.1f}백만 개)",
                        f"   Large scene: training in {cells} parts (up to {(cap or 0) / 1e6:.1f} million splats each)"))
            pl = plan(s0, cells, log=self.log)
            # 칸마다 반복 수 = 한 번에 학습과 같게. 사진 수 비례로 줄인 2차(칸마다 약 14,000회)는 화면 전체에 회색 안개가 남음
            # (윈도 교량 2026-12-12 — 1차 30,000회는 없음). 줄여도 되는지는 다시 시험한 뒤에.
            for c in pl["cells"]:
                c["steps"] = steps
            (train_dir / "partition.json").write_text(to_json(pl), encoding="utf-8")
            done, total_steps = 0, sum(c["steps"] for c in pl["cells"])
            self.log(tr(f"   반복 수 합계 {total_steps:,}회 (한 번에 학습하면 {steps:,}회)", f"   {total_steps:,} steps in all ({steps:,} in one run)"))
            parts = []
            for k, cell in enumerate(pl["cells"]):
                cdir = self.work / "parts" / f"c{k + 1}"
                ni, npts, how = make_subset(ds, cell, pl["basis"], cdir / "dataset")
                if "copy" in how:
                    self.log(tr("   주의: 사진 링크를 만들 수 없어 칸마다 사진을 복사했습니다 (작업 폴더가 커짐)",
                                "   Note: could not link the photos, so each part has a copy (larger work folder)"))
                ck = cell["steps"]
                self.log(tr(f"   칸 {k + 1}/{cells} 학습 (사진 {ni}장 — 맡은 사진 {cell['owned']}장, 점 {npts:,}개, {ck:,}회)",
                            f"   Part {k + 1}/{cells} (photos {ni} — {cell['owned']} owned, points {npts:,}, {ck:,} steps)"))
                (cdir / "train").mkdir(parents=True, exist_ok=True)
                span["a"], span["b"] = done / total_steps, (done + ck) / total_steps
                extra = ()
                if ck < steps and "growth-stop-iter" in flags:
                    extra = ("--growth-stop-iter", str(int(min(15000, steps) * ck / steps)))
                parts.append(train_once(cdir / "dataset", cdir / "train", cap, ck, extra))   # 상한은 사진 수와 무관(식) → 한 번에와 같음
                done += ck
            final = train_dir / f"export_{steps}.ply"
            n = merge(parts, pl, final, log=self.log)
            self.log(tr(f"   {cells}칸을 합쳤습니다 (가우시안 {n:,}개)", f"   Merged {cells} parts ({n:,} splats)"))
        self.end("train")

        # 7 마무리
        self.begin("finish")
        j, info = finish(s0, final, self.out, img if geo_gps else None, self.name, log=lambda m: self.log("   " + m), up=up,
                         captured=getattr(self, "captured", None))
        self.result = dict(model=str(self.out / "model.ply"), tiles=str(self.out / "tiles") if info else None,
                           rad=str(self.out / "model.rad") if (self.out / "model.rad").exists() else None,
                           mode=j["mode"], splats=info["count"] if info else None, georef=j.get("georef"))
        self.end("finish")

        # 8 메시 + 사진 텍스처(고르면) — 왜곡 보정 사진이 필요해 정리 전에
        if self.mesh:
            self.begin("mesh")
            try:
                self.result["mesh"] = self._mesh(s0, ds / "images")
                self.log(tr("   메시는 분석·충돌용 형상입니다(일조·침수 분석, 시뮬레이터 충돌, 부피·단면). 보여 주는 3D 모델로는 3DGS 를 쓰세요.",
                            "   The mesh is geometry for analysis and collisions (sunlight, flood, simulator, volume, cross-sections). Use the 3DGS to show the model."))
            except Cancelled:
                raise
            except Exception as e:  # noqa: BLE001  메시가 안 돼도 3DGS 결과는 그대로 씀
                self.log(tr(f"   메시를 만들지 못했습니다: {e}", f"   Could not make the mesh: {e}"))
            self.end("mesh")

        # 9 자동 분류(고르면) — 왜곡 보정 사진이 필요해 정리 전에
        if self.segment:
            self.begin("segment")
            try:
                self.result["segments"] = self._segment(s0, ds / "images")
            except Cancelled:
                raise
            except Exception as e:  # noqa: BLE001  분류가 안 돼도 3DGS 결과는 그대로 씀
                self.log(tr(f"   자동 분류를 하지 못했습니다: {e}", f"   Could not classify: {e}"))
            self.end("segment")
        self._cleanup()

    def _mesh(self, sparse: Path, images: Path) -> str:
        """3DGS → 메시(work/mesh, 꼭짓점 색) → 사진 텍스처를 입혀 결과 폴더 mesh/ 에. 결과 폴더에 이미 mesh 가 있으면 mesh_2 …"""
        from hd_mesh import make_mesh
        from hd_texture import texture_mesh
        tmp = self.work / "mesh"
        if tmp.exists():
            shutil.rmtree(tmp)
        dst, k = self.out / "mesh", 2
        while dst.exists():
            dst, k = self.out / f"mesh_{k}", k + 1

        def mlog(m):
            if self._cancel:
                raise Cancelled()
            g = re.search(r"fused (\d+)/(\d+)", m)
            if g:                                              # 깊이 합치기가 대부분의 시간
                self.step_frac = min(0.85, 0.85 * int(g.group(1)) / int(g.group(2)))
            self.log("   " + m.strip())

        make_mesh(self.out / "model.ply", self.out / "align.json", sparse, images, tmp, self.name, keep_cache=True, log=mlog)
        self.step_frac = 0.88
        texture_mesh(tmp / "model.glb", self.out / "align.json", sparse, images, tmp / "_tsdf.npz", dst, self.name, log=mlog)
        return str(dst / "model.glb")

    def _segment(self, sparse: Path, images: Path) -> str:
        """사진마다 2D 분류(검출기 + SAM 2.1, ONNX Runtime) → 가우시안마다 표 → 결과 폴더 segments/ 안 segments.json · segments.bin · segments_conf.bin.
        모델은 처음 한 번 채움(engines/seg) — packages 폴더(netcfg)에 있으면 복사, 없으면 내려받음(오프라인이면 안 받음).
        HD_SEG_MODELS 폴더가 있으면 그것을 씀."""
        import os
        import netcfg
        from hd_segment import CUDA_HINT, download_models, models_ready, segment
        mdir = Path(os.environ.get("HD_SEG_MODELS") or (app_dir() / "engines" / "seg"))
        def frac(f):
            self.step_frac = f

        def check():
            if self._cancel:
                raise Cancelled()

        if not models_ready(mdir):
            off = netcfg.offline()
            self.log(tr("   분류 모델을 준비합니다 (처음 한 번, 약 880 MB — 폴더에 있으면 복사, 없으면 내려받고 끊기면 다음에 이어 받음)",
                        "   Preparing the classification models (first time only, about 880 MB — copied from the packages folder if there, "
                        "otherwise downloaded and resumed if interrupted)"))
            download_models(mdir, log=lambda m: self.log("   " + m), check=check, find_local=netcfg.find_package, offline=off)

        # 시험용: HD_SEG_PROVIDER=cpu|dml|cuda(실행기 고르기), HD_SEG_HOLDOUT=8(정답 사진 규칙대로 투표에서 빼 둠 — 채점용)
        def slog(m):   # CPU 로 돌 때 안내는 화면 언어로
            if m == CUDA_HINT:
                m = tr("NVIDIA 그래픽카드면 CUDA 12(12.8 이상 12.x)·cuDNN 9 를 설치하면 자동 분류가 약 2.5배 빨라집니다 — 지금은 CPU 로 분류합니다",
                       "With an NVIDIA graphics card, installing CUDA 12 (12.8 or later 12.x) and cuDNN 9 makes auto classification about 2.5x faster — classifying on the CPU now")
            self.log("   " + m)

        segment(self.out, sparse, images, mdir, log=slog, frac=frac, check=check,
                holdout=int(os.environ.get("HD_SEG_HOLDOUT") or 0), provider=os.environ.get("HD_SEG_PROVIDER") or "auto")
        return str(self.out / "segments" / "segments.json")

    def _cleanup(self):
        """끝까지 성공했을 때만 중간 파일(사진 사본·왜곡 보정 사진·특징점 DB·학습 저장)을 지움 — 결과 폴더가 원본 사진의 몇 배로
        커지던 문제(교량 621장: 작업 폴더 14 GB). 촬영 위치는 dataset/sparse 한 벌만 남김. HD_STUDIO_KEEP_WORK=1 이면 모두 남김."""
        import os
        if os.environ.get("HD_STUDIO_KEEP_WORK"):
            return
        freed, seen = 0, set()
        targets = [*self.work.glob("sparse_*"), self.work / "images", self.work / "masks", self.work / "dataset" / "images", self.work / "dataset" / "masks",
                   self.work / "dataset" / "stereo", self.work / "train", self.work / "parts", self.work / "mesh",
                   self.work / "database.db", self.work / "database.db-shm", self.work / "database.db-wal"]
        for t in targets:
            if not t.exists():
                continue
            try:
                if t.is_dir():
                    for f in t.rglob("*"):                         # 나눠 학습 칸의 사진은 링크(하드링크는 한 번만 셈)
                        if f.is_file() and not f.is_symlink():
                            st = f.stat()
                            if (st.st_dev, st.st_ino) not in seen:
                                seen.add((st.st_dev, st.st_ino)); freed += st.st_size
                    shutil.rmtree(t, ignore_errors=True)
                else:
                    freed += t.stat().st_size
                    t.unlink()
            except OSError:
                pass
        if freed:
            self.log(tr(f"   중간 파일 정리 {freed / 1024 ** 3:.1f} GB", f"   Removed {freed / 1024 ** 3:.1f} GB of intermediate files"))
