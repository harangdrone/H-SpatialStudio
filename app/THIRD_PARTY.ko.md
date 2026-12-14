# 사용하는 외부 프로그램 · 라이브러리

H-Spatial Studio 본체는 H-Spatial(하랑드론) 자체 코드입니다.

## 함께 설치되는 엔진 (engines 폴더 · 별도 프로그램으로 실행)

| 이름 | 용도 | 라이선스 | 배포처 |
|---|---|---|---|
| COLMAP 4.2.1 | 사진 위치 계산 (SfM) | BSD-3-Clause. 배포판에 든 의존 라이브러리(Qt · Ceres · CUDA 런타임 등)는 각자의 라이선스 — engines/colmap 폴더의 라이선스 파일 참고 | https://github.com/colmap/colmap |
| Brush — 하랑드론 포크 [H-Spatial-Brush](https://github.com/harangdrone/H-Spatial-Brush) (공식 저장소 2026-11-22 커밋 d43bd1e 기반) | 3DGS 학습 | Apache-2.0. **하랑드론이 수정함**: 사진별 밝기·색 보정(`--exposure-compensation`) 추가 — 소스·변경 목록(CHANGES.md)·실행 파일은 포크 저장소에, 설치 폴더 engines/brush 에도 LICENSE · CHANGES.md · SOURCE.txt | https://github.com/ArthurBrussee/brush (원본) |

## 처음 쓸 때 내려받는 모델 (자동 분류에서만)

| 이름 | 용도 | 라이선스 | 출처 |
|---|---|---|---|
| Grounding DINO tiny | 사진마다 글로 지정한 물체 찾기 (고정 글로 ONNX 변환) | Apache-2.0 | https://huggingface.co/IDEA-Research/grounding-dino-tiny |
| SAM 2.1 Hiera small (ONNX) | 찾은 물체 윤곽 따기 | Apache-2.0 | https://huggingface.co/facebook/sam2.1-hiera-small · ONNX: https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX |

## 프로그램에 포함되는 라이브러리

| 이름 | 용도 | 라이선스 |
|---|---|---|
| Python | 실행 환경 | PSF License |
| NumPy | 계산 | BSD-3-Clause |
| Pillow | 사진 읽기·쓰기 | MIT-CMU (HPND) |
| SciPy | 메시: 연결 조각·구멍 메우기 | BSD-3-Clause |
| scikit-image | 메시: 마칭 큐브 | BSD-3-Clause |
| fast-simplification | 메시: 면 수 줄이기 | MIT |
| ONNX Runtime (윈도: onnxruntime-gpu 1.26, CUDA 12 판) | 자동 분류: 모델 실행 | MIT — 고지는 onnxruntime/ThirdPartyNotices.txt. NVIDIA CUDA · cuDNN 은 넣지 않음, 사용자가 깔면 NVIDIA 약관에 따라 씀 |
| PyAV | 영상 프레임 읽기 | BSD-3-Clause — 포함된 FFmpeg 라이브러리는 LGPL-3.0(동적 연결, 수정 없음, 소스: https://ffmpeg.org) |
| pywebview | 프로그램 창 | BSD-3-Clause (윈도: Microsoft Edge WebView2 · pythonnet MIT / 맥: pyobjc MIT) |
| three.js 0.180 | 내장 뷰어 | MIT (ui/vendor/LICENSE-three.txt) |
| Spark | 내장 뷰어 3DGS 그리기 | MIT (ui/vendor/LICENSE-spark.txt) |
| PyInstaller 부트로더 | 실행 파일 | GPL-2.0 + 예외 조항 (만든 실행 파일은 자유롭게 배포 가능) |

360도 처리 방식은 COLMAP 의 공개 예제(pycolmap/panorama.py, BSD-3-Clause)를 참고했습니다.
360 원본 영상(Insta360 .insv · DJI .OSV)의 기울기 센서 기록 형식은 telemetry-parser(Apache-2.0, https://github.com/AdrianEddy/telemetry-parser)의 설명을 참고해 새로 작성했습니다(코드 복사 없음).

결과 형식: 3DGS PLY, 3D Tiles 1.1 + glTF KHR_gaussian_splatting (Khronos), SPZ (Niantic, MIT), 메시 glTF 2.0 (GLB) · OBJ
