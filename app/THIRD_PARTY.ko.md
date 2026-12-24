# 사용하는 외부 프로그램 · 라이브러리

H-Spatial Studio 본체는 H-Spatial(하랑드론) 자체 코드이며 Apache License 2.0 으로 배포합니다(이 파일 옆 LICENSE · NOTICE). H-Spatial 이름과 로고는 상표이며 이 사용권에 포함되지 않습니다.

## 함께 설치되는 엔진 (engines 폴더 · 별도 프로그램으로 실행)

| 이름 | 용도 | 라이선스 | 배포처 |
|---|---|---|---|
| COLMAP 4.2.1 — 하랑드론이 공개 소스에서 직접 빌드([H-Spatial-Builds](https://github.com/harangdrone/H-Spatial-Builds)) | 사진 위치 계산 (SfM) | BSD-3-Clause. 화면(GUI) · OpenGL · CUDA · CGAL · LSD 없이 빌드, 빌드 파일을 조금 고쳤고, 윈도에서는 맞추기 속도를 위해 COLMAP 소스도 조금 고침(패치 목록은 BUILD-INFO.txt, 패치는 같은 H-Spatial-Builds 릴리스의 소스 묶음에). 함께 연결된 라이브러리는 각자의 라이선스 — 원문은 engines/colmap/licenses, 빌드 내용은 engines/colmap/BUILD-INFO.txt | https://github.com/colmap/colmap |
| hs-media (하랑드론, [H-Spatial-Builds](https://github.com/harangdrone/H-Spatial-Builds)) | H.265 영상 · HEIC 사진을 운영체제와 그래픽카드의 해독기로 읽기 | Apache-2.0 | https://github.com/harangdrone/H-Spatial-Builds |
| Brush — 하랑드론 포크 [H-Spatial-Brush](https://github.com/harangdrone/H-Spatial-Brush) (공식 저장소 2026-11-22 커밋 d43bd1e 기반) | 3DGS 학습 | Apache-2.0. **하랑드론이 수정함**(릴리스 hs-v1.0.0-dev.5): 사진별 밝기·색 보정, 학습 고침·속도 개선, 최적화 메모리 줄이기, 그래픽 메모리 지키기, 이어서 학습할 수 있는 체크포인트, 학습이 멈추면 0 이 아닌 종료 코드 — 소스·변경 목록(CHANGES.md)·실행 파일은 포크 저장소에, 설치 폴더 engines/brush 에도 LICENSE · CHANGES.md · SOURCE.txt · THIRD-PARTY-LICENSES.txt(안에 든 Rust crate 의 라이선스 글) | https://github.com/ArthurBrussee/brush (원본) |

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
| PyAV 19.0.2 + FFmpeg 9.0.2 — 하랑드론이 직접 빌드([H-Spatial-Builds](https://github.com/harangdrone/H-Spatial-Builds)) | 영상 프레임 읽기(H.265 제외) | PyAV: BSD-3-Clause. FFmpeg: LGPL-2.1 이상 — 공식 소스 그대로(https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz), 동적 연결(av 폴더의 라이브러리를 같은 버전의 다른 빌드로 바꿀 수 있음), 인코더와 H.265 · H.266 해독기 없이 빌드. 라이선스 원문과 빌드 옵션: licenses/ffmpeg |
| proxy_tools 0.1.0 | pywebview 가 씀 | BSD-3-Clause |
| certifi | 내려받기용 루트 인증서 | MPL-2.0 — 고치지 않고 씀. 버전과 소스 주소는 licenses/python/MPL-2.0-SOURCES.txt |
| pywebview | 프로그램 창 | BSD-3-Clause (윈도: Microsoft Edge WebView2 · pythonnet MIT / 맥: pyobjc MIT) |
| three.js 0.180 | 내장 뷰어 | MIT (ui/vendor/LICENSE-three.txt) |
| Spark | 내장 뷰어 3DGS 그리기 | MIT (ui/vendor/LICENSE-spark.txt) |
| PyInstaller 부트로더 | 실행 파일 | GPL-2.0 + 예외 조항 (만든 실행 파일은 자유롭게 배포 가능) |

360도 처리 방식은 COLMAP 의 공개 예제(pycolmap/panorama.py, BSD-3-Clause)를 참고했습니다.
360 원본 영상(Insta360 .insv · DJI .OSV)의 기울기 센서 기록 형식은 telemetry-parser(Apache-2.0, https://github.com/AdrianEddy/telemetry-parser)의 설명을 참고해 새로 작성했습니다(코드 복사 없음).

결과 형식: 3DGS PLY, 3D Tiles 1.1 + glTF KHR_gaussian_splatting (Khronos), SPZ (Niantic, MIT), 메시 glTF 2.0 (GLB) · OBJ

이 프로그램은 FFmpeg 프로젝트의 라이브러리를 LGPLv2.1 조건으로 사용합니다(This software uses libraries from the FFmpeg project under the LGPLv2.1). 이 라이브러리와 함께 들어가는 다른 엔진의 소스는 릴리스마다 `H-SpatialStudio-<버전>-third-party-source.tar.xz` 로 함께 올립니다. FFmpeg 라이브러리는 프로그램 폴더 안의 따로 떨어진 공유 라이브러리라서 같은 판의 다른 빌드로 바꿔 넣을 수 있습니다.
