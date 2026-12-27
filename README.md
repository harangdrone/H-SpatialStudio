# H-Spatial Studio

Create **3D Gaussian Splatting (3DGS)** scenes from **photos, videos, 360° photos/videos and raw 360 camera footage** on your own computer.
H-Spatial Studio connects to the H-Spatial spatial-intelligence platform. Processing stays on your computer. Results leave it only when you press **Upload to platform**.

- Output: `model.ply` for H-Space (3D viewer), plus a `tiles/` folder for the H-Spatial map when the input has GPS
- Optional mesh (GLB · OBJ): geometry for analysis and collisions — sunlight and flood analysis, drone simulator collisions, volume and cross-sections. It is not good enough to show as a 3D model; use the 3DGS for that
- Built-in 3D viewer (keyboard and mouse); more tools on the web via "Open in Space"
- The installers include COLMAP and Brush — install and start right away
- **English and Korean** interface — switch with the EN / 한국어 buttons at the top (the choice is remembered; the first start follows the system language)

## Download

- **Installers**: [Releases](https://github.com/harangdrone/H-SpatialStudio/releases)
  - Windows 10 / 11 (64-bit): `HSpatialStudio-Setup-<version>.exe` — installs into your user folder, no administrator rights needed
  - macOS (Apple Silicon): `HSpatialStudio-<version>-macos-arm64.dmg`
- The programs are not code-signed yet, so a warning appears on first launch.
  - Windows: "More info → Run anyway" (it cannot run while Windows 11 Smart App Control is on).
  - macOS 15 or later: open the app once, then **System Settings › Privacy & Security › "Open Anyway"**.
  - If antivirus ransomware protection pauses or blocks processing, add the output folder to its exclusions.
  - See the [release notes](https://github.com/harangdrone/H-SpatialStudio/releases) for details.

- **Faster auto classification on Windows (optional)**: with an NVIDIA graphics card, install CUDA Toolkit 12 (12.8 or later 12.x, e.g. [12.9.2](https://developer.nvidia.com/cuda-12-9-2-download-archive)) and [cuDNN 9](https://developer.nvidia.com/cudnn-downloads) (choose Windows · CUDA 12). Auto classification then runs on the GPU, about 3x faster. Without them it runs on the CPU. CUDA 13 is not used. On a computer without internet, download both installers elsewhere and bring them along.

## How to use

1. Drop folders or files of photos/videos on the left, or use "Select folder" / "Select files". Mixed inputs are fine, including raw 360 videos (.insv · .OSV) together with drone photos or videos. Start or end each capture at the same place so that they join; when they do not, the program asks before it continues. Directions the drone did not film can come out blurry; where flying is allowed and safe, film the sides of the building as well. The map position, height and size (scale) of the result are estimates and can differ from reality, especially with a single drone video or when its GPS is off. Compare them with distances you measured on site before you use dimensions.
2. Enter a site name, pick a quality (Fast · Normal · High quality), then click **Create 3DGS**.
3. When it finishes, the result appears in the 3D viewer on the right. From there:
   - **Open in Space** (3D) or **Open in Spatial** (map) shows it on the web. The page reads the result from your computer; nothing is uploaded.
   - **Upload to platform** sends it to your H-Spatial platform library after you sign in there.
   - Use Chrome or Edge and allow access to this computer (local network) when asked. Safari blocks it; there, drop the result folder onto the page instead.
4. Earlier results are listed under **Recent results**. You can also drop a result folder or `model.ply` onto the viewer.

| Input | Processing |
|---|---|
| Photos (JPG · PNG · HEIC · TIFF · DNG) | Resized per quality level, EXIF/XMP (GPS) kept. HEIC (iPhone) is read with the decoder of the operating system and converted to sRGB (on Windows this needs the HEVC and HEIF extensions from the Microsoft Store). If the same photo is there as both HEIC and JPG, the JPG is used |
| Videos (MP4 · MOV · MKV) | The sharpest frame of each interval. For DJI videos, positions from the embedded telemetry track (or SRT) are written into each frame, so the result is placed on the map automatically. Hovering segments are skipped H.265 (HEVC) video is read with the decoder of the operating system (macOS: built in; Windows: the HEVC Video Extensions from the Microsoft Store). If the computer cannot decode it, the file is skipped with that reason |
| 360° photos/videos (equirectangular 2:1) | Each image is split into 12 regular 90° views that are solved as one rigid camera rig |
| Raw 360 videos (DJI .OSV · Insta360 .insv, two fisheye lenses) | No stitching — the lens images are used directly:<br>1. Each lens is calibrated (focal length, distortion).<br>2. The rotation between the lenses is estimated.<br>3. Both lenses are solved as one rig.<br>4. Each lens is split into 7 regular views for training, with a mask at the lens edge.<br>GPS comes from the recording. "Up" comes from the camera's motion sensor (Insta360 gyro/accelerometer, DJI attitude). Tested with Osmo 360, Insta360 X5, Avata 360 and Antigravity A1 |

## Repository layout

| Path | Contents |
|---|---|
| `app/studio.py` | Program start-up — window (pywebview: WebView2 on Windows, WebKit on macOS) plus a small server on 127.0.0.1 only |
| `app/pipeline.py` | Processing steps: prepare → features → matching → camera poses → undistort → training → finish |
| `app/media.py` | Reading photos, videos and 360 media; DJI telemetry and SRT; 360 → 12 views; raw 360 (.OSV · .insv) lens images and GPS |
| `app/osmedia.py` | H.265 video and HEIC photos through the decoders of the operating system (helper program hs-media) |
| `app/fisheye.py` | Raw 360 fisheye: rotation between the lenses (hand-eye calibration), fisheye → 7 regular views and masks for training |
| `app/imu360.py` | Raw 360 motion sensor → "up" direction. The sensor-to-lens rotation is solved automatically by comparing with the image rotations |
| `app/engines.py` | Finds COLMAP and Brush (`engines/` → environment variables → PATH), or downloads them (COLMAP from our build repository [H-Spatial-Builds](https://github.com/harangdrone/H-Spatial-Builds), Brush from our fork [H-Spatial-Brush](https://github.com/harangdrone/H-Spatial-Brush), version in `BRUSH_TAG`) |
| `app/gpu.py` | Graphics card detection; per-browser "High performance GPU" setting on Windows |
| `app/ui/` | Main screen `index.html`, built-in viewer `viewer.html`, `vendor/` (three.js · Spark, MIT) |
| `app/build.py`, `app/installer/` | Builds the program and installers (PyInstaller · Inno Setup · DMG) |
| `recon/` | Finishing step — levelling, GPS position, real-world scale, cleanup, 3D Tiles for the map (numpy only). `hd_i18n.py` picks English or Korean messages |
| `app/README.ko.md`, `app/THIRD_PARTY.ko.md` | Korean copies, installed next to the English ones |
| `.github/workflows/build.yml` | Builds the Windows and macOS installers when started by hand in the Actions tab |
| `scripts/build_mac.sh` | Builds the macOS DMG on a local Mac in a clean environment (fallback when the Actions macOS job fails) |

## Development

```bash
python3 -m venv .venv && .venv/bin/pip install -r app/requirements.txt
.venv/bin/python app/studio.py                 # program window (language: saved choice or system language)
.venv/bin/python app/studio.py --lang ko       # force a language for this run (en / ko)
.venv/bin/python app/studio.py --browser       # browser instead of a window
HD_STUDIO_STEPS=1500 .venv/bin/python app/studio.py   # testing: fewer training steps
# Engines: put them in app/engines/, or set HD_COLMAP · HD_BRUSH, or have them on PATH
.venv/bin/pip install pyinstaller && .venv/bin/python app/build.py --engines --installer
```

## Release builds

- The build workflow runs only when started by hand in the Actions tab. It does not run on a push or a tag and does not publish; installers are attached to a release by hand.
- Windows and macOS build as separate jobs. A failed macOS job does not block the Windows installer.
- If the Actions macOS job fails once (including "job was not acquired by Runner"), do not re-run it. Build the DMG on a Mac instead:

```bash
scripts/build_mac.sh                  # build and test only → dist/local-mac/HSpatialStudio-<version>-macos-arm64.dmg
scripts/build_mac.sh --upload v0.5.1  # build, test, then attach the DMG to that existing release
```

- The script builds `git archive HEAD` (committed files only) in a new temporary folder, with a fresh virtual environment from python.org Python 3.14.11 and the package versions in `app/requirements-macos.lock` (`--update-lock` to refresh). It runs the same smoke test as Actions and stops if the app contains the local home folder path.

## License

H-Spatial Studio is licensed under the [Apache License 2.0](LICENSE). You may use it, including commercially, change it and redistribute it under that license. See [NOTICE](NOTICE).

- The names "H-Spatial" and "H-Spatial Studio" and the H-Spatial logos are trademarks of Harang Drone and are not covered by the Apache License.
- Third-party programs, libraries and models keep their own licenses. They are listed in [app/THIRD_PARTY.md](app/THIRD_PARTY.md).

## Contributing

We are not accepting pull requests yet. Bug reports and suggestions are welcome as GitHub issues.
