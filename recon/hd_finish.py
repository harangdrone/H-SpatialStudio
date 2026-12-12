"""
학습이 끝난 3DGS(PLY) 마무리 — 방향·크기·위치 맞춤, 잡티 정리, 지도용 폴더 만들기

  python hd_finish.py <COLMAP sparse/0> <학습 결과.ply> <출력 폴더> [--photos 원본사진폴더] [--name 이름]

출력
  align.json      맞춤 값(방향·축척·기준 위도경도·지면 높이·정리 범위)
  model.ply       H-Space 용 (바닥 수평, 위 = -Y. H-Space 기본 X 180° 그대로 열면 됨)
                  GPS 사진이면 실제 크기(m)·동서남북 방향 + 촬영 범위 밖 잡티 정리
  tiles/          H-Spatial 지도용 (GPS 사진일 때만) — 폴더째 H-Spatial 에 끌어다 놓으면 제자리에 붙음
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hd_align import save_transform, solve
from hd_i18n import tr
from hd_ply import transform_ply, vertex_count
from hd_tiles import export, export_rad


def finish(sparse: Path, ply: Path, out: Path, photos: Path | None = None, name: str = "3DGS", log=print, up=None, captured=None):
    """captured = (가장 이른, 가장 늦은) 촬영 시각 ISO — align.json · PLY comment · tiles · 메시에 capturedAt(·capturedEnd)."""
    out.mkdir(parents=True, exist_ok=True)
    res = solve(sparse, photos, log=log, up=up)
    j = save_transform(res, out / "align.json")
    if captured and captured[0]:
        j["capturedAt"] = captured[0]
        if captured[1] and captured[1][:10] != captured[0][:10]:   # 여러 날에 걸친 촬영
            j["capturedEnd"] = captured[1]
        (out / "align.json").write_text(json.dumps(j, ensure_ascii=False, indent=1), encoding="utf-8")
    crop = j["crop"] if j["mode"] == "gps" else None      # GPS 없는(물체 중심) 촬영은 배경을 지우지 않음
    n = transform_ply(ply, out / "model.ply", j["scale"], np.array(j["rotation"]), np.array(j["translation"]),
                      ["aligned by H-Spatial hd-recon (" + j["mode"] + ")"]
                      + [k + " " + j[k] for k in ("capturedAt", "capturedEnd") if j.get(k)], crop=crop)
    n0 = vertex_count(ply)
    if n0 > n:
        log(tr(f"[정리] 촬영 범위 밖 배경·안개 같은 큰 가우시안 {n0 - n:,}개 뺌 ({n0:,} → {n:,})",
               f"[cleanup] removed {n0 - n:,} background / haze-like splats outside the flight area ({n0:,} → {n:,})"))
    log(tr(f"[완료] H-Space 용 {out / 'model.ply'} (가우시안 {n:,}개)", f"[done] for H-Space: {out / 'model.ply'} ({n:,} Gaussians)"))
    info = None
    if j["mode"] == "gps":
        info = export(out / "model.ply", out / "align.json", out / "tiles", name=name)
        log(tr(f"[완료] H-Spatial 지도용 {out / 'tiles'} (가우시안 {info['count']:,}개, 타일 {info['tiles']}개, {info['bytes'] / 1e6:.0f} MB)", f"[done] for the H-Spatial map: {out / 'tiles'} ({info['count']:,} Gaussians, {info['tiles']} tiles, {info['bytes'] / 1e6:.0f} MB)"))
        rad = info.get("rad")
    else:
        log(tr("[안내] 사진에 GPS 가 없어 지도용 폴더는 만들지 않았습니다 (H-Space 에서 보기)", "[note] no GPS in the photos, so no map folder was made (view it in H-Space)"))
        rad = export_rad(out / "model.ply", out / "model.rad", name=name)
    if rad:
        log(tr(f"[완료] 단계형(LOD) 3DGS {out / 'model.rad'} (노드 {rad['count']:,}개, {rad['bytes'] / 1e6:.0f} MB)", f"[done] LOD 3DGS: {out / 'model.rad'} ({rad['count']:,} nodes, {rad['bytes'] / 1e6:.0f} MB)"))
    return j, info


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="학습이 끝난 3DGS 마무리(방향·지도 위치 맞춤)")
    ap.add_argument("sparse", type=Path)
    ap.add_argument("ply", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--photos", type=Path)
    ap.add_argument("--name", default="3DGS")
    a = ap.parse_args()
    finish(a.sparse, a.ply, a.out, a.photos, a.name)
