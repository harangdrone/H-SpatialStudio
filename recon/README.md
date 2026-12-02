# H-Spatial 3DGS 만들기 도구 (hd-recon, 개발 중)

사진·영상 → COLMAP(사진 위치) → Brush(3DGS 학습) → **마무리(이 폴더)** → H-Space · H-Spatial

이 폴더는 학습이 끝난 결과를 **바닥 수평 · 실제 크기 · 지도 위치**로 맞추고, H-Spatial 지도에 붙는 폴더를 만듭니다.
외부 패키지는 numpy 만 씁니다(Pillow 는 일반 카메라 EXIF 를 읽을 때만).

## 왜 모델이 기울어져 있었나

COLMAP 은 '하늘이 어느 쪽인지' 모르고 **첫 카메라 방향을 기준**으로 좌표를 잡습니다.
드론 카메라를 아래로 30° 숙여 찍으면 모델 전체가 30° 기울어진 채로 만들어지고,
H-Space 는 PLY 를 X 180° 만 뒤집어 띄우므로 그 기울기가 그대로 남습니다.

## 맞추는 방법 (`hd_align.py`)

| 사진 | 방법 | 결과 |
|---|---|---|
| GPS 있음 (드론 XMP `GpsLatitude/Longitude` + `RelativeAltitude`, 또는 EXIF GPS) | 카메라 중심 ↔ GPS 를 닮음 변환으로 맞춤 (어긋난 사진은 빼고 다시 맞춤) | 동·북·위 방향, 실제 크기(m), 기준 위도·경도 |
| GPS 없음 | 카메라 좌우 축은 거의 늘 수평 → 그 축들에 가장 수직인 방향 = 위 | 바닥 수평 (크기·북쪽은 모름) |

출력 좌표: x = 동, y = 아래, z = 북 (COLMAP/Inria 관례 — H-Space 기본 X 180° 로 바로 섬)

높이: 드론 기록 높이는 기체마다 기준이 달라(예: Mini 5 Pro EXIF 해발 −33 m) 쓰지 않고,
모델의 지면 높이(`groundY`)를 남겨 H-Spatial 이 그 자리 **지형 높이에 맞춰** 올려놓습니다.

## 실행

```bash
python hd_finish.py <COLMAP sparse/0> <Brush 결과.ply> <출력 폴더> --photos <원본 사진 폴더> --name "현장 이름"
```

출력
- `align.json` — 맞춤 값
- `model.ply` — H-Space 용 (GPS 사진이면 촬영 범위 밖 잡티·큰 안개 가우시안 정리)
- `tiles/` — H-Spatial 지도용 (GPS 사진일 때만). **폴더째 H-Spatial 지도 위로 끌어다 놓으면 제자리에 붙음**

## 지도용 폴더 형식 (`hd_tiles.py`)

- 3D Tiles 1.1 `tileset.json` + glTF `KHR_gaussian_splatting`(Khronos 비준) + `KHR_gaussian_splatting_compression_spz_2`
- SPZ v2(Niantic 공개 형식, MIT) 로 압축 — PLY 대비 약 1/9 (204만 개 · SH 3차 → 47 MB)
- Cesium 1.147 은 SPZ 압축이 있어야 3DGS 로 인식함(압축 없는 확장은 일반 점으로 처리해 오류)
- 위치로 나눈 단계형 타일(`refine: REPLACE`): `t.glb` 전체 미리보기 → `t0.glb`·`t01.glb` … 아래로 갈수록 자세히, 맨 아래 타일들의 합 = 원본 전체.
  타일당 최대 30만 개(`--tile-max`). Cesium 은 SPZ 한 파일을 약 1.6 GB 안에서 풀기 때문에 300만 개 넘는 장면을 한 파일로 두면 안 보임
- 위 단계 타일은 크고 불투명한 가우시안 위주로 1/4 만 뽑은 묶음, `geometricError` = 그 묶음의 평균 간격 × 4
- 모든 타일의 SH 차수가 같아야 함(Cesium 이 화면의 타일을 한 묶음으로 합쳐 그림). `--max-sh 0~3` 으로 낮출 수 있음(기본 3)
- `asset.extras.hdGeoref` = { lat, lon, groundUp, splats, shDegree, name }
- H-Spatial(Cesium 1.147) 알려진 문제: 고르기(pick) 계산이 3DGS 타일에 닿으면 셰이더 오류로 렌더링이 멈춤 →
  `hd-gis-local.js` 의 `guardSplatPick` 이 그 순간만 3DGS 를 감춤 (빈 Cesium 페이지에서도 재현되는 Cesium 쪽 문제)

## 파일

| 파일 | 내용 |
|---|---|
| `hd_colmap.py` | COLMAP 바이너리(images.bin · points3D.bin) 읽기/쓰기 |
| `hd_align.py` | 방향·크기·위치 맞춤 값 계산, 잡티 정리 범위 |
| `hd_ply.py` | 3DGS PLY 읽기/쓰기, 회전(위치·쿼터니언·크기·SH 3차까지) |
| `hd_tiles.py` | PLY → 지도용 3D Tiles(SPZ) |
| `hd_finish.py` | 위 단계를 한 번에 |

## 라이선스

모두 자체 코드. 사용하는 형식·도구: COLMAP(BSD), Brush(Apache-2.0), SPZ 형식(MIT), glTF·3D Tiles(공개 표준).
