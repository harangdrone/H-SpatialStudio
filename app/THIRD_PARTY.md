# Third-party programs and libraries

The H-Spatial Studio program itself is H-Spatial (Harang Drone) code, licensed under the Apache License 2.0 (LICENSE and NOTICE next to this file). The H-Spatial names and logos are trademarks and are not covered by that license.

## Engines installed alongside (engines folder, run as separate programs)

| Name | Purpose | License | Source |
|---|---|---|---|
| COLMAP 4.2.1 — built by Harang Drone from the public source ([H-Spatial-Builds](https://github.com/harangdrone/H-Spatial-Builds)) | Camera pose estimation (SfM) | BSD-3-Clause. Built without the graphical interface, OpenGL, CUDA, CGAL and LSD, with small changes to the build files and, for matching speed on Windows, to the COLMAP source (the patches are listed in BUILD-INFO.txt and included in the source archive of the same H-Spatial-Builds release). The libraries linked into it keep their own licenses — all texts are in engines/colmap/licenses, the build details in engines/colmap/BUILD-INFO.txt | https://github.com/colmap/colmap |
| hs-media (Harang Drone, [H-Spatial-Builds](https://github.com/harangdrone/H-Spatial-Builds)) | Reads H.265 video and HEIC photos through the decoders of the operating system and of the graphics card | Apache-2.0 | https://github.com/harangdrone/H-Spatial-Builds |
| Brush — H-Spatial fork [H-Spatial-Brush](https://github.com/harangdrone/H-Spatial-Brush) (based on upstream commit d43bd1e of 2026-11-22) | 3DGS training | Apache-2.0. **Modified by Harang Drone** (release hs-v1.0.0-dev.5): per-photo brightness/colour compensation, training fixes and speed-ups, lower optimizer memory, GPU memory guard, resumable checkpoints and a non-zero exit code when training stops. The fork's source, its full list of changes (CHANGES.md) and the binaries are in the fork repository; LICENSE, CHANGES.md, SOURCE.txt and THIRD-PARTY-LICENSES.txt (the license texts of the Rust crates inside it) are also in engines/brush of the installation | https://github.com/ArthurBrussee/brush (original) |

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
| PyAV 19.0.2 with FFmpeg 9.0.2 — built by Harang Drone ([H-Spatial-Builds](https://github.com/harangdrone/H-Spatial-Builds)) | Reading video frames (not H.265) | PyAV: BSD-3-Clause. FFmpeg: LGPL-2.1-or-later — unchanged official source (https://ffmpeg.org/releases/ffmpeg-9.0.2.tar.xz), linked dynamically (the libraries in the av folder can be replaced by another build of the same version), built without encoders and without H.265/H.266 decoders. License texts and the exact build options: licenses/ffmpeg |
| proxy_tools 0.1.0 | Used by pywebview | BSD-3-Clause |
| certifi | Root certificates for downloads | MPL-2.0 — unmodified; version and source address in licenses/python/MPL-2.0-SOURCES.txt |
| pywebview | Program window | BSD-3-Clause (Windows: Microsoft Edge WebView2 · pythonnet MIT / macOS: pyobjc MIT) |
| three.js 0.180 | Built-in viewer | MIT (ui/vendor/LICENSE-three.txt) |
| Spark | 3DGS rendering in the built-in viewer | MIT (ui/vendor/LICENSE-spark.txt) |
| PyInstaller bootloader | Executable | GPL-2.0 with exception (the produced executables may be distributed freely) |

The 360° processing follows COLMAP's public example (pycolmap/panorama.py, BSD-3-Clause).
The motion-sensor record formats of raw 360 videos (Insta360 .insv · DJI .OSV) were written from scratch based on the descriptions in telemetry-parser (Apache-2.0, https://github.com/AdrianEddy/telemetry-parser); no code was copied.

Output formats: 3DGS PLY, 3D Tiles 1.1 + glTF KHR_gaussian_splatting (Khronos), SPZ (Niantic, MIT), mesh glTF 2.0 (GLB) · OBJ

This software uses libraries from the FFmpeg project under the LGPLv2.1. The source of these libraries, and of the other bundled engines, is published with each release as `H-SpatialStudio-<version>-third-party-source.tar.xz`. The FFmpeg libraries are separate shared libraries inside the program folder and can be replaced by another build of the same version.
