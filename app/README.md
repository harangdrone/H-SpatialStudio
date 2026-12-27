# H-Spatial Studio

Create **3DGS from photos, videos and 360° photos/videos** on your own computer. Processing stays on your computer. Results leave it only when you press **Upload to platform**.

## How to use

1. Start **H-Spatial Studio**. The program window opens: processing settings on the left, 3D viewer on the right.
   Switch the interface between English and Korean with the **EN / 한국어** buttons at the top (remembered for next time).
2. Add photos/videos: **drop folders or files** onto the box at the top left, or use **Select folder** / **Select files** (several allowed).
   Photos (10 or more), videos (MP4 · MOV) and 360° photos/videos (equirectangular 2:1) can be mixed.
   - New inputs also reset the site name and output folder. If the output folder is left empty, the path shown as `Auto:` is used (`<name>_3dgs` next to the input).
   - Videos: the sharpest frame of each interval is taken. The interval is automatic, or you can set it.
   - DJI drone videos are placed on the map using the flight record inside the video (or the SRT subtitle file).
   - Raw 360 camera videos (DJI .OSV · Insta360 .insv) can be used as they are — the lens images are used directly, without stitching.
     - They can be used together with drone photos or videos. Start or end each capture at the same place so that they join; when they do not, the program asks before it continues.
     - The camera's motion sensor levels the result, whichever way the lenses face (front/back or up/down).
     - Raw 360 photos (.insp) must first be exported as "360 photo" from the camera app.
3. Enter a site name, choose a quality (Fast · Normal · High quality) and click **Create 3DGS**.
4. When it finishes, the result appears in the viewer on the right.
   - Viewer controls: W A S D move · Q E down/up · arrows look around · Shift faster · [ ] speed · R home view · mouse orbit/pan/zoom
   - **Open in Space**: more tools such as measuring and the drone simulator, in 3D
   - **Open in Spatial**: on the map at its GPS position (needs GPS)
   - **Upload to platform**: into your H-Spatial platform library
   - The page reads the result from this computer, so keep the program running. Allow access to this computer (local network) when the browser asks. Safari blocks this: use Chrome or Edge, or drop the result folder onto the page.
   - Result folder: `model.ply`, `tiles/`, `align.json`, `log.txt`, `timing.json` (time per step), `work/` (intermediate files)
5. To open earlier results, **drop a result folder or a model.ply / .spz file** onto the viewer, or use "Open result folder" / "Open result file".

## Processing steps

| Step | What happens |
|---|---|
| Prepare photos & videos | Photos resized (EXIF/GPS kept), video frames extracted (with positions), 360° images split into 12 views |
| Find features | COLMAP (on the GPU with an NVIDIA graphics card) |
| Match photos | With GPS: nearby photos only. Otherwise all pairs (up to 400 photos) or in capture order |
| Camera poses | GPS-assisted solving first; results are checked and another method is tried if they fall short |
| Undistort | COLMAP |
| 3DGS training | Brush |
| Orientation & map position | Levelling, GPS position and real-world scale, cleanup, map tiles |
| Mesh & photo texture (optional) | Geometry for analysis and collisions (sunlight, flood, drone simulator, volume, cross-sections) — not good enough to show as a 3D model; use the 3DGS for that |

## Faster auto classification on Windows (optional)

Auto classification runs on the CPU unless NVIDIA CUDA and cuDNN are installed. With an NVIDIA graphics card, install both and it runs on the GPU, about 2.5 times faster. The program does not include them.

- CUDA Toolkit 12, version 12.8 or a later 12.x (for example 12.9.2): https://developer.nvidia.com/cuda-12-9-2-download-archive (other versions: https://developer.nvidia.com/cuda-toolkit-archive). CUDA 13 is not used.
- cuDNN 9 for CUDA 12, Windows: https://developer.nvidia.com/cudnn-downloads
- Without internet: download both installers on another computer and bring them on a USB drive.
- The processing log shows what was used ("running on CUDAExecutionProvider" or "CPUExecutionProvider"). If it runs on the CPU, a line explains how to make it faster.

## If processing stops partway

If antivirus ransomware protection pauses or blocks processing, add the output folder (where the result and its `work` folder are written) to its exclusions, then start again.

## Using the discrete GPU for the web

On Windows PCs with both integrated and discrete graphics, browsers may draw 3D on the integrated GPU, which makes H-Spatial and H-Space slow.
Under "Use the discrete GPU for the web" at the bottom of the program, set your browser to **High performance**, then restart the browser.
This is the same setting as Windows "Settings › System › Display › Graphics".

## Offline use and local addresses

The program connects out in two cases only: the first-run download of the engines (COLMAP, Brush) and the auto-classification models, and the "Open in Space", "Open in Spatial" and "Upload to platform" buttons, which open a web page in your browser. Each click gives that one page a one-time ticket for that one result (valid for 10 minutes, then while it is being read); without a ticket no web page can read anything from the program. This program does not send usage data and does not check for updates. On Windows, the program window uses Microsoft Edge WebView2, which may send diagnostic data to Microsoft according to the Windows diagnostic data setting. The program window can open only the program's own pages; outside links open in your default browser.

- **Without internet**: copy the engine archives and model files into a folder and choose **Install from folder** (or pick the folder in **Settings**). Files are verified with their SHA-256 when a hash is available. To prepare that folder on a computer with internet: `python app/build.py --packages <folder> --target win-cuda` (or `win-cpu`, `mac-arm64`).
- **Offline switch**: in **Settings**, turn on **Do not download anything** so the program never downloads; it reads only from the folder.
- **Installer with everything inside**: `python app/build.py --engines --models --installer`.
- **Local platform**: in **Settings**, enter the platform address (for example `http://192.168.0.10:8787` on your own network). The three buttons then open there. The Space and Spatial pages can also be set separately.
- Environment variables override the screen settings: `HD_OFFLINE=1`, `HD_PACKAGES=<folder>`, `HD_PLATFORM_URL=<url>`, `HD_H_SPACE_URL=<url>`, `HD_H_SPATIAL_URL=<url>`.
