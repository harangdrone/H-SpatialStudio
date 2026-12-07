A local program that creates 3D Gaussian Splatting (3DGS) from photos, videos, 360° photos/videos and raw 360 camera footage. Your files never leave your computer.

## Download

| OS | File |
|---|---|
| Windows 10 · 11 (64-bit) | `HSpatialStudio-Setup-0.5.0.exe` — installs into your user folder, no administrator rights needed |
| macOS (Apple Silicon) | `HSpatialStudio-0.5.0-macos-arm64.dmg` — drag the app into the Applications folder |

COLMAP and Brush are included, so it works right after installation. With an NVIDIA graphics card, processing runs on the GPU.
The interface is in **English and Korean** — switch with the EN / 한국어 buttons at the top of the program.

The programs are not code-signed yet, so a warning appears the first time. Once allowed, the program opens normally from then on.

**Windows**
- "Windows protected your PC" → **More info** → **Run anyway**
- If Windows 11 Smart App Control is on, unsigned programs cannot run. You can turn it off under Windows Security › App & browser control › Smart App Control. Company PCs may block it by policy.

**macOS** (from macOS 15, "right-click → Open" no longer works)
1. Open the DMG and drag H-Spatial Studio into Applications.
2. Open the app once. When the "cannot be opened" notice appears, click **Done**.
3. Go to **System Settings › Privacy & Security**, click **"Open Anyway"** near the bottom, then open the app again and enter your password.

## What's new in 0.5.0

- **Mesh with photo texture (optional, off by default).** Tick "Also make a mesh with photo texture" before starting. It adds processing time. After the 3DGS, Studio builds a mesh, fills small holes only where the photos show a closed surface, and textures it from the original photos. The result is in the `mesh` folder (GLB · OBJ + JPG textures · tileset.json): drop the folder onto the H-Spatial map to place it at its real position.
- **Subfolders are read.** Adding a folder now includes photos and videos in its subfolders (for example one folder per flight). Files with the same name in different folders no longer overwrite each other. Hidden folders and earlier Studio result folders are skipped.

### Also in 0.5.0 (first tested in the 0.4.3-beta.1 pre-release)

- **High quality no longer stops part-way on large sets.** The number of splats is now capped from your graphics memory and photo size (about 4.4 million on a 12 GB GPU with 23 MP photos). Before, a 621-photo bridge set at High stopped at 9,000 of 30,000 steps on an RTX 4080 Laptop GPU (12 GB); now it finishes all 30,000 steps using at most 8.9 GB.
- **Water and other large flat surfaces are no longer cut out.** The final clean-up removed every very large splat to clear haze, which also deleted river surfaces and wide roofs and left dark blotches. It now removes only large splats outside the flight area or almost transparent ones.
- **A stopped training is reported, not hidden.** If the engine stops early, Studio trains once more from the start with a lower cap. If that also stops, the job ends with an error instead of saving the unfinished model as the result.
- **Much smaller result folders.** After a successful run, the photo copies, undistorted photos, feature database and training checkpoints are removed. The bridge set's work folder drops from about 14 GB to about 0.2 GB. Failed runs keep everything for checking.
- **Faster camera poses.** The full re-adjustment runs less often while photos are added. On the bridge set this halves the "Camera poses" step (22 → 12 min on the RTX 4080 laptop) with the same result (614 of 621 photos, 0.08 m from GPS).
- **Faster photo matching.** GPS photos are matched with their 25 nearest neighbours instead of 40 (132 → 92 s on the bridge set).

## What's new in 0.4.2

- **Large photos (20 MP and up) no longer stop training on Windows.** With per-photo brightness/colour compensation on, training could stop right at the start with "device lost" on high-resolution photos (e.g. 20 MP and larger drone cameras). The Brush engine is updated to hs-v1.0.0-dev.3, which fixes this and is about 23% faster when the compensation is on. Results are unchanged.

## What's new in 0.4.1

- **Progress while calculating camera positions.** The "Camera poses" step now shows how many photos have been placed (e.g. 420/1200) and moves the progress bar. Large sets used to sit at the same percentage for a long time with no sign of activity.
- **Projects on external drives (macOS).** Fixed a failure at the Undistort step when the project folder is on an exFAT drive, caused by hidden "._" files that macOS creates there.

## What's new in 0.4.0

- **Sharper results from new viewpoints.** The Brush engine is updated to hs-v1.0.0-dev.2: a fix stops splats from growing and fading during training, and oversized splats are split earlier. Haze and blurry patches seen when the camera moves away from the photo positions are much reduced.
- **Normal and High now train at the original photo resolution** (Fast still uses 1280 px). Results are more detailed, but training takes longer: High on 113 photos (12 MP) takes about an hour on a PC with an NVIDIA graphics card, and much longer without one.

## Features

- Photo folder → 3DGS. With GPS, the result is levelled, scaled to real size and placed on the map automatically.
- The sharpest frames are extracted from videos (MP4 · MOV). DJI videos are placed on the map from their embedded flight record.
- 360° photos/videos (equirectangular 2:1) and raw 360 camera videos (.insv · .OSV).
- Built-in 3D viewer (keyboard and mouse), and "View in H-Space" for more tools on the web.
- Map folder (`tiles`) for H-Spatial — drop it onto the map and it lands in place.
- Optional mesh with photo texture (GLB · OBJ) next to the 3DGS.
- Folders are read with their subfolders.
- Windows: per-browser setting to use the discrete graphics card for the web (H-Spatial · H-Space).

## Included third-party software

COLMAP 4.2.1 (BSD-3-Clause) · Brush (Apache-2.0, official source + Harang Drone changes) · PyAV/FFmpeg (BSD / LGPL) · three.js · Spark (MIT). See THIRD_PARTY.md in the installation folder for details.

Contact: https://harangdrone.com
