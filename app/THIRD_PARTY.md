# Third-party programs and libraries

The H-Spatial Studio program itself is H-Spatial (Harang Drone) code, licensed under the Apache License 2.0 (LICENSE and NOTICE next to this file). The H-Spatial names and logos are trademarks and are not covered by that license.

## Engines installed alongside (engines folder, run as separate programs)

| Name | Purpose | License | Source |
|---|---|---|---|
| COLMAP 4.2.1 | Camera pose estimation (SfM) | BSD-3-Clause. Libraries inside the release (Qt, Ceres, CUDA runtime, etc.) keep their own licenses — see the license files in engines/colmap | https://github.com/colmap/colmap |
| Brush — H-Spatial fork [H-Spatial-Brush](https://github.com/harangdrone/H-Spatial-Brush) (based on upstream commit d43bd1e of 2026-11-22) | 3DGS training | Apache-2.0. **Modified by Harang Drone** (release hs-v1.0.0-dev.4): per-photo brightness/colour compensation, training fixes and speed-ups, lower optimizer memory, GPU memory guard, resumable checkpoints and a non-zero exit code when training stops. The fork's source, its full list of changes (CHANGES.md) and the binaries are in the fork repository; LICENSE, CHANGES.md and SOURCE.txt are also in engines/brush of the installation | https://github.com/ArthurBrussee/brush (original) |

## Models downloaded on first use (auto classification only)

| Name | Purpose | License | Source |
|---|---|---|---|
| Grounding DINO tiny | Finding objects named in text, per photo (exported to ONNX with a fixed prompt) | Apache-2.0 | https://huggingface.co/IDEA-Research/grounding-dino-tiny |
| SAM 2.1 Hiera small (ONNX) | Outlining each found object | Apache-2.0 | https://huggingface.co/facebook/sam2.1-hiera-small · ONNX: https://huggingface.co/onnx-community/sam2.1-hiera-small-ONNX |

## Libraries included in the program

| Name | Purpose | License |
|---|---|---|
| Python | Runtime | PSF License |
| NumPy | Computation | BSD-3-Clause |
| Pillow | Reading/writing images | MIT-CMU (HPND) |
| SciPy | Mesh: connected pieces, hole filling | BSD-3-Clause |
| scikit-image | Mesh: marching cubes | BSD-3-Clause |
| fast-simplification | Mesh: reducing the face count | MIT |
| ONNX Runtime (Windows: onnxruntime-gpu 1.26, CUDA 12 build) | Auto classification: running the models | MIT — notices in onnxruntime/ThirdPartyNotices.txt. NVIDIA CUDA and cuDNN are not included; if the user installs them, they are used under NVIDIA's own terms |
| PyAV | Reading video frames and HEIC photos | BSD-3-Clause — the bundled FFmpeg libraries are LGPL-3.0 (dynamically linked, unmodified, source: https://ffmpeg.org) |
| pywebview | Program window | BSD-3-Clause (Windows: Microsoft Edge WebView2 · pythonnet MIT / macOS: pyobjc MIT) |
| three.js 0.180 | Built-in viewer | MIT (ui/vendor/LICENSE-three.txt) |
| Spark | 3DGS rendering in the built-in viewer | MIT (ui/vendor/LICENSE-spark.txt) |
| PyInstaller bootloader | Executable | GPL-2.0 with exception (the produced executables may be distributed freely) |

The 360° processing follows COLMAP's public example (pycolmap/panorama.py, BSD-3-Clause).
The motion-sensor record formats of raw 360 videos (Insta360 .insv · DJI .OSV) were written from scratch based on the descriptions in telemetry-parser (Apache-2.0, https://github.com/AdrianEddy/telemetry-parser); no code was copied.

Output formats: 3DGS PLY, 3D Tiles 1.1 + glTF KHR_gaussian_splatting (Khronos), SPZ (Niantic, MIT), mesh glTF 2.0 (GLB) · OBJ
