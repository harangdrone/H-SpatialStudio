A local program that creates 3D Gaussian Splatting (3DGS) from photos, videos, 360° photos/videos and raw 360 camera footage. Processing stays on your computer. Results leave it only when you press **Upload to platform**.

## Download

| OS | File |
|---|---|
| Windows 10 · 11 (64-bit) | `HSpatialStudio-Setup-0.7.2.exe` — installs into your user folder, no administrator rights needed |
| macOS (Apple Silicon) | `HSpatialStudio-0.7.2-macos-arm64.dmg` — drag the app into the Applications folder |

COLMAP and Brush are included, so it works right after installation. Training runs on the graphics card. Auto classification can use an NVIDIA card on Windows when CUDA is installed (see the README). The other steps run on the CPU.
The interface is in **English and Korean** — switch with the EN / 한국어 buttons at the top of the program.

Source of the bundled engines and FFmpeg: `H-SpatialStudio-0.7.2-third-party-source.tar.xz` (attached to this release).

The programs are not code-signed yet, so a warning appears the first time. Once allowed, the program opens normally from then on.

**Windows**
- "Windows protected your PC" → **More info** → **Run anyway**
- If Windows 11 Smart App Control is on, unsigned programs cannot run. You can turn it off under Windows Security › App & browser control › Smart App Control. Company PCs may block it by policy.

**macOS** (from macOS 15, "right-click → Open" no longer works)
1. Open the DMG and drag H-Spatial Studio into Applications.
2. Open the app once. When the "cannot be opened" notice appears, click **Done**.
3. Go to **System Settings › Privacy & Security**, click **"Open Anyway"** near the bottom, then open the app again and enter your password.

## What's new in 0.7.2

- **360 and drone captures in one result.** Put a 360 video and drone photos or videos in together and they become one 3DGS: the ground-level detail of the 360 camera and the roofs and surroundings from the drone. Raw 360 recordings can now be mixed with other inputs too; this was tested with .OSV, not yet with .insv. When some inputs have GPS, the whole result is placed on the map.
- **How to capture for it.** Start or end each capture at the same place, so that the same things are seen from close by in both. A drone that takes off next to the spot where the 360 walk begins is enough.
- **The program checks that the inputs really join.** If they share too little, it asks before training and shows which inputs fell apart, instead of producing a result with the wrong size. A caution is shown when only drone views from high up join the 360 capture.
- **Limits to know.** Directions the drone did not film can come out blurry. Where flying is allowed and safe, film the sides of the building as well, not only from above. The position on the map, the height and the size (scale) of the result are estimates and can differ from reality, especially with a single drone video or when the drone's GPS is off. Before you use dimensions, compare the result with distances you measured on site. It does not replace a survey.
- **Mixed captures train for longer**, and the log says about how much time that adds.
- **iPhone HEIC photos and H.265 video** are read with the decoders of the operating system. On Windows this needs the HEVC and HEIF extensions from the Microsoft Store; the program says so when they are missing. Photos that cannot be read are skipped with a reason.
- **Asks before replacing a result.** If the result folder already holds a 3DGS, the program asks first.
- **Fits itself to the memory of the PC.** Feature extraction uses as many threads as the free memory allows and tries once more with fewer when memory runs out.
- **The program window opens only the program's own pages.**
- **Help links.** The "?" texts link to the online user manual.

## What's new in 0.7.0

- **Simpler screen.** Choose photos, choose what to make, start. Less-used settings are folded away, processing shows six clear steps, and recent results can be reopened from the first screen.
- **Open results on the web with one button.** **Open in Space** shows the 3DGS in H-Space, **Open in Spatial** puts results with GPS on the H-Spatial map, and **Upload to platform** opens your H-Spatial library (sign-in required). The browser asks before it reads the result. Each link works once, only for that result and that page. Opening in Space or Spatial does not upload anything.
- **Browser for these buttons.** Use Chrome, Edge or another Chromium browser. Safari does not let web pages read files from this computer; there you can drag the result folder onto the page instead.
- **Light and dark screen**, and the new H-Spatial logo and icons.
- **Newest mesh is used.** When the analysis mesh is made again in the same result folder, the buttons now open and upload the new one. The earlier mesh stays in the folder.

## What's new in 0.6.5

- **Security: only the program's own window can control Studio and read its settings.** Checks on which web addresses may read a result, and which files they may read, are stricter. We recommend that everyone using an earlier version updates.
- **"View in H-Space" shows the classes.** Results made with auto classification now open in H-Space with their classes.

## What's new in 0.6.4

- **Classification files in one folder.** With classification on, the files now go into a `segments/` folder inside the result instead of the top of the result folder. The copy inside `tiles/` stays, so the map folder still carries the classes. Results made by earlier versions still open as before.

## What's new in 0.6.3

- **The tiles folder carries its classes.** The classification files are now also placed inside `tiles/`, so dropping only the `tiles` folder onto the H-Spatial map keeps the classes.
- **What the mesh is for.** The mesh option, result screen and log now explain that the mesh is geometry for analysis and collisions (sunlight and flood analysis, drone simulator collisions, volume and cross-sections). It is not good enough to show as a 3D model; use the 3DGS for that.

## What's new in 0.6.2

- **Classification on the map at every distance.** Results with auto classification now include the classes for every map tile, including the coarser tiles shown from far away (`segments_tiles.bin`). Hiding or colouring a class on the H-Spatial map stays correct when you zoom out.

## What's new in 0.6.1

- **Auto classification works on macOS.** In 0.6.0 the macOS app could not download the classification models (certificate error) and was missing the ONNX Runtime component, so classification stopped. Both are fixed; certificate checks stay on. Windows was not affected.
- **Classification for map tiles and the LOD file.** Results with auto classification now also include the classes in the order of the map tiles and the `.rad` file (`segments_lod.bin`), so viewers can show them on those formats too.
- The macOS app now shows its version in Finder (it showed 0.0.0).

## What's new in 0.6.0

- **Auto classification (optional).** Studio can label the splats of a finished 3DGS as building, road, vehicle, person, vegetation or sky. It runs on your computer with ONNX Runtime; nothing is uploaded. The models (about 880 MB) are downloaded once on first use, or copied from a packages folder on computers without internet. A coloured preview PLY shows the classes.
  - **Windows with an NVIDIA graphics card:** install CUDA Toolkit 12 (12.8 or later 12.x) and cuDNN 9 for CUDA 12, and classification runs on the GPU. In our test (113 photos, RTX 4080 Laptop GPU) it took 216 s instead of 714 s on the CPU. Without them it runs on the CPU to the end and tells you how to speed it up. The installer does not include NVIDIA files. CUDA 13 is not used, and a cuDNN installed only for CUDA 13 is reported in the log.
- **Works without internet.** Engines and models can be installed from a folder, there is an offline switch, and the H-Space and H-Spatial addresses can be changed for an internal network. An engine archive in that folder that belongs to an older version is not installed.
- **Large scenes in parts.** Up to 1,500 camera positions train in one run; larger scenes are trained in parts with full steps and more neighbouring photos, then merged.
- **Level of detail.** Map tile levels are built by merging splats, and an LOD `.rad` file is exported for H-Space. Tile bounding boxes now fit the visible splats.
- **New Brush engine (hs-v1.0.0-dev.4).** Training now saves a checkpoint every 2,000 steps and watches graphics memory while it runs: when memory gets tight it stops adding splats instead of crashing.
- **Training continues after a stop.** If the engine still stops part-way, Studio resumes once from the last checkpoint with a lower splat limit instead of starting again from zero, and the log shows the step where it stopped and the checkpoint it resumed from.
- **More splats from your graphics memory.** The maximum number of splats is set from GPU memory only (Windows: about 4.5 million on a 12 GB GPU, before about 3.2 million for 4,000 px photos), so high-resolution photos are no longer capped too low.
- **360 input.** More moments are taken from 360 videos with re-triangulation, and the splat penalty is on by default for 360 input (regular photos keep it off).
- **Mesh memory.** The optional mesh estimates its memory first and uses coarser voxels or fewer cameras to fit.
- Capture date is written to the results. JSON, OBJ and PLY headers are written as UTF-8 on every OS.
- The install guide notes adding the output folder to antivirus exclusions if ransomware protection pauses processing.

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

- Photo folder → 3DGS. With GPS, the result is levelled, scaled to approximate real size and placed on the map automatically.
- The sharpest frames are extracted from videos (MP4 · MOV). DJI videos are placed on the map from their embedded flight record.
- 360° photos/videos (equirectangular 2:1) and raw 360 camera videos (.insv · .OSV).
- Built-in 3D viewer (keyboard and mouse), and "View in H-Space" for more tools on the web.
- Map folder (`tiles`) for H-Spatial — drop it onto the map and it lands in place.
- Optional mesh with photo texture (GLB · OBJ) next to the 3DGS.
- Optional auto classification of the splats (building, road, vehicle, person, vegetation, sky), on your computer.
- Folders are read with their subfolders.
- Windows: per-browser setting to use the discrete graphics card for the web (H-Spatial · H-Space).

## Included third-party software

COLMAP 4.2.1 (BSD-3-Clause) · Brush (Apache-2.0, official source + Harang Drone changes) · PyAV/FFmpeg (BSD / LGPL) · three.js · Spark (MIT) · ONNX Runtime (MIT) · auto classification models Grounding DINO tiny and SAM 2.1 (Apache-2.0, downloaded on first use). See THIRD_PARTY.md in the installation folder for details.

Contact: https://harangdrone.com
