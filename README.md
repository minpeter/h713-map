# h713-map

Projection mapping for the MagCubic HY320 (Allwinner H713, 1920x1080 panel) running the
H713 Linux project's Debian 13 image. A USB webcam next to the lens scans the room with
Gray-code patterns; you mark surfaces (a wall section, the faces of a box) and give each one
an image, a video, a colour or a test grid. `h713-map run` then draws them full screen,
warped so that each picture sits on its surface.

Everything here was built and tested **in a simulator** (`h713map/sim.py`). No device and no
camera were available. The numbers below come from the simulator, not from a real room.

## How it works

1. **Scan** (`h713-map calibrate`): the projector shows white, black, then 11 column bits and
   11 row bits of a Gray code, each followed by its inverse. With phase shifting on (the
   default), it then shows 8 shifted cosines along x and 8 along y with a 16 px period, for
   62 frames in total. A camera pixel counts as lit if `white - black` is at least 10 levels.
   Each bit is decided by comparing the pattern with its inverse, so albedo and ambient light
   cancel. Phase shifting refines the integer Gray-code column or row to sub-pixel precision,
   and the refined value is used only where it agrees with the Gray code to within 1 px. A
   neighbour-support filter removes isolated wrong decodes. The result, `calib.npz`, stores a
   projector (x, y) for every camera pixel plus a validity mask, and the white and black
   frames.
2. **Surfaces** (`scene add-surface` / `detect-surfaces`): a surface is a quad, or a rows x cols
   mesh for curved or bent surfaces, in projector pixels. You can enter the corners directly,
   or click them in the camera picture and transfer them through the scan. Each corner gets
   its own robust local affine fit. The fit uses only valid pixels inside the camera polygon
   that are at least 3 px from its edges, so the neighbouring surface cannot leak in.
   `detect-surfaces` finds planar quads by itself. It looks for shading steps in the white
   frame and for parallax jumps in the decoded map.
3. **Compose** (`render` / `run`): each mesh cell maps its share of the content rectangle to
   its projector quad with a homography (`cv2.getPerspectiveTransform`). A quad is therefore
   an exact perspective warp, and a mesh is piecewise perspective. The inverse maps are
   computed once per geometry and stored as fixed-point `cv2.remap` maps. The alpha mask
   comes from the exact signed distance to the outline: 1 px antialiasing plus an optional
   inward feather. One frame costs one `remap` and one blend per surface. A scene without
   video is composed once and then just held on screen.

Coordinates: projector pixels (0..1919, 0..1079) and camera pixels, both with pixel
centres at integers (OpenCV convention). Frames are numpy `uint8` BGR.

## Files

| file | what |
|---|---|
| `h713map/graycode.py` | patterns, incremental `Decoder` (only accumulators, not the whole stack, so it fits in 1 GiB), phase refinement, `support_filter`, `scan()` |
| `h713map/correspond.py` | `Correspondence` (+ npz I/O), `inverse_map` (projector->camera, splat + normalised-convolution hole filling), `map_points` / `map_polygon` / `median_point` |
| `h713map/surfaces.py` | `Scene`, `Surface` (quad or mesh), `Content`; JSON I/O; `surface_from_camera` |
| `h713map/render.py` | `compose(scene, t)`, `Renderer` (caches warps and content), test-grid content, looping video |
| `h713map/detect.py` | automatic planar-quad detection from a scan |
| `h713map/display.py` | `FileDisplay`, `PygameDisplay` (pygame imported only there), `SimDisplay` |
| `h713map/camera.py` | `V4L2Camera` (manual exposure/WB/focus through OpenCV and `v4l2-ctl`, frame averaging, queue flush), `auto_lock`, `SimCamera` |
| `h713map/sim.py` | simulator: pinhole projector 1920x1080, pinhole camera 1280x720 with lens distortion, a wall plus a rotated box (3 faces visible), ambient light, projector gamma, black level and defocus, camera blur and noise, 2x2 supersampling; rigs `coaxial` (camera 6 cm above the lens) and `offset` (30 cm to the side, 5 deg toe-in) |
| `h713map/cli.py` | the `h713-map` command |
| `tests/` | pytest suite (see "Accuracy") |

## On the device

Debian 13 packages needed: `python3`, `python3-numpy`, `python3-opencv`, `python3-pygame`
(SDL2 with its Wayland backend, which comes in through `libsdl2-2.0-0`), and `v4l-utils`
(`v4l2-ctl`, recommended for the camera lock). `cage` and `seatd` are already part of the
image's `desktop` profile. Install without pulling anything from PyPI:

```sh
apt install python3-numpy python3-opencv python3-pygame v4l-utils
python3 -m venv --system-site-packages /opt/h713-map
/opt/h713-map/bin/pip install --no-deps /path/to/h713-map
ln -s /opt/h713-map/bin/h713-map /usr/local/bin/h713-map
# or, without installing: cd h713-map && python3 -m h713map ...
```

Full-screen output works the same way as the image's Kodi unit (`h713-kodi.service`). cage is
a Wayland client of h713-warp's server, and h713-warp draws cage's picture through the
keystone. Stop Kodi, the desktop and the browser first, because h713-warp keeps a single
fullscreen client. Put h713-tv's source on `client` (or `auto`), as `h713-kodi-switch source`
does for the Kodi unit. Then run as root, or as a user in the `video`, `render` and `input`
groups:

```sh
export LIBSEAT_BACKEND=seatd WAYLAND_DISPLAY=/run/h713-warp/wayland
export WLR_BACKENDS=wayland,libinput WLR_RENDERER=gles2
export WLR_RENDER_DRM_DEVICE=/dev/dri/by-path/platform-1800000.gpu-render
cage -- h713-map run --scene /var/lib/h713-map/scene.json
```

The shortest form is `WAYLAND_DISPLAY=/run/h713-warp/wayland cage -- h713-map run --scene scene.json`.
That works when the remaining variables already come from the environment. Inside cage,
`PygameDisplay` picks SDL's Wayland driver because `WAYLAND_DISPLAY` is set, and it takes the
output's size. Press Esc or q to quit, which ends cage too. `run` reloads the scene file
whenever it changes, so you can edit corners over ssh while the picture is up. Turn the
keystone off (neutral corners) before you scan. The scan measures whatever the panel shows,
and the scan and the mapping only agree if the keystone stays the same. The same
`cage -- h713-map calibrate ...` command line gives the scan its fullscreen window.

## Calibration procedure

1. **Camera placement**
   * For flat (2D) mapping, mount the camera right next to the lens, above or beside it, with
     its view covering the whole projected image plus a margin. A small baseline means almost
     no projector shadow is visible to the camera.
   * For 3D objects, put the camera about 30 cm beside the lens and toe it in about 5 degrees
     so that both views overlap on the objects. The camera then sees some projector shadow
     behind the objects. The scan marks it invalid, so those wall areas need a surface
     defined by hand corners, or they stay unmapped.
   * Fix the camera rigidly, and fix the projector too. Any movement after the scan
     invalidates it.
   * Disable the camera's autofocus and focus at the scene distance. `calibrate` locks focus
     at its current value.
2. **Darkness**: make the room as dark as you can. Ambient light reduces the white - black
   contrast. Pixels below `--min-contrast` (default 10 levels) are dropped.
3. **Exposure lock**: by default `calibrate` turns on auto exposure, shows full white for
   3 s, locks exposure, gain, white balance and focus at the values reached, then lowers the
   exposure until the brightest 0.5 % of pixels stay below 235. Control names are taken from
   `v4l2-ctl --list-ctrls` (new and old kernel names both work), and OpenCV's properties are
   set as well. Alternatively, set `--exposure N [--gain G]` yourself. `--no-lock` leaves the
   camera alone, which is not recommended.
4. **Scan**:
   ```sh
   cage -- h713-map calibrate --camera 0 --out calib.npz --settle 0.3 --average 2
   ```
   `--settle` is the time between showing a pattern and capturing. It must cover the panel
   path latency (h713-tv/warp) and the camera's exposure. The camera's queued frames are
   discarded after the wait. The command writes `calib.npz`, `calib.png` (colour = decoded
   projector x/y, black = invalid) and `calib-camera.png` (the camera picture under full
   white). If `calib.png` has noise speckles on lit surfaces, raise `--settle` or
   `--average`. If it has holes on dark surfaces, increase the exposure or lower
   `--min-contrast`.
5. **Surfaces**: open `calib-camera.png` and note each surface's corners in camera pixels (any
   order; they are sorted top-left, top-right, bottom-right, bottom-left):
   ```sh
   h713-map scene new scene.json
   h713-map scene add-surface scene.json --name box-front --calib calib.npz \
       --cam-corners "445,385 736,390 796,679 516,633" --content video:/srv/media/loop.mp4
   h713-map scene add-surface scene.json --name wall --corners "0,0 1919,0 1919,1079 0,1079" \
       --content color:#102040        # projector pixels directly
   h713-map scene add-surface scene.json --name vase --calib calib.npz --mesh 6x4 \
       --cam-corners "..." --content image:pattern.png   # curved: a mesh
   h713-map detect-surfaces --calib calib.npz --scene scene.json --append   # or automatically
   h713-map scene list scene.json
   h713-map render --scene scene.json --out preview.png   # check without the projector
   ```
   Surfaces are drawn in list order, so later ones lie on top. Use `--feather` (px) to set
   the soft edge and `--opacity` for transparency. Relative content paths are relative to the
   scene file.
6. **Run**: use `cage -- h713-map run --scene scene.json` (`--fps`, default 30).

## Development (this VM)

```sh
uv venv -p 3.13 .venv            # Debian 13 ships Python 3.13
uv pip install -p .venv/bin/python -e '.[pip,display,test]' PyOpenGL
.venv/bin/pytest -s              # -s prints the measured accuracy
.venv/bin/h713-map sim-demo      # out/before.png, out/after.png, ...
```

`sim-demo` scans the simulated room with the 30 cm rig (`--rig coaxial` for the other one).
It then derives the three box-face surfaces from their camera-space corners, which stands in
for the user clicking them, and gives each face a coloured test grid. It writes
`out/before.png` (the camera's view of a plain, unmapped grid projection) and
`out/after.png` (the camera's view of the mapped projection), plus `calib.npz/png`,
`scene.json`, `mapped-frame.png` and `camera-in-projector.png` (the camera picture redrawn in
projector space through the inverse map).

## Accuracy (simulator, measured by the test suite)

Ground truth for these numbers is the simulator's own ray casting: the true projector
coordinate seen through each camera pixel centre. The rigs include lens distortion (k1 = -0.06),
projector defocus, camera blur, noise (sigma 1.5 levels), ambient light and a projector black
level.

| | coaxial rig | 30 cm rig |
|---|---|---|
| lit camera pixels decoded (Gray code) | 99.99 % | 99.98 % |
| Gray code error, median / p95 | 0.40 / 0.60 px | 0.40 / 0.60 px |
| Gray + phase error, median / p95 | 0.025 / 0.063 px | 0.026 / 0.064 px |
| box-face corners camera->projector, worst (Gray / Gray + phase) | 0.28 / 0.04 px | 0.58 / 0.08 px |
| mapped 4x4 grid vs face edges and lines in the camera (120 probes), median / worst | 0.16 / 0.96 cam px | 0.15 / 1.18 cam px |
| inverse map (projector->camera), median / p95 | 0.20 / 0.40 cam px | 0.18 / 0.39 cam px |
| auto-detected face corners, worst | 1.45 cam px | 3.03 cam px |

The required limits were: at least 95 % coverage, median at most 0.5 px, p95 at most 1.5 px,
corners within 2 px, and grid lines within 3 px. On the 30 cm rig, the camera sees 20180 px
of projector shadow behind the box, away from its 2 px boundary. None of those pixels decodes
as valid, and 0 % of the projector pixels hidden from the camera are reported as known in the
inverse map. The largest single Gray-code error, 35 px on the coaxial rig and 170 px on the
30 cm rig, comes from mixed pixels on depth edges. Errors above 2 px affect 0.02 % of the decoded pixels.
Projector error is in projector pixels; grid-line error is in camera pixels.

## Limits

* CPU compositor only. On 4x Cortex-A53, expect a few tens of ms per video surface per frame
  (one remap plus one blend over its bounding box), measured on x86 only. A GLES path, with
  the same meshes and maps as textures, is the obvious next step if video stutters.
* `PygameDisplay` was tested here with SDL's dummy driver only, not under cage or Wayland.
* `V4L2Camera` was not run against a real camera: none was available. Its control handling
  follows UVC/V4L2 conventions, and the `--list-ctrls` parser is tested on sample output.
