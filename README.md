# h713-map

Projection mapping for the MagCubic HY320 (Allwinner H713, 1920x1080 panel) running the
[H713 Linux](https://github.com/well0nez/allwinner-h713-linux) project's Debian 13 image. A USB webcam next to the lens scans the room with
Gray-code patterns. You mark surfaces (a wall section, the faces of a box) and give each one
an image, a video, a colour or a test grid. `h713-map run` then draws them full screen on the
projector's framebuffer, warped so that each picture sits on its surface. A web editor on the
projector's own Wi-Fi lets you drag corners from a phone while the wall updates live.

The scan, the accuracy numbers and the camera code were developed **in a simulator**
(`h713map/sim.py`), because no camera was available. The framebuffer output path was
confirmed on a real HY320. The numbers below come from the simulator, not from a real room.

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
| `h713map/display.py` | `FramebufferDisplay` (`/dev/fb0`, BGRX, no per-frame allocation), `FileDisplay`, `PygameDisplay` (pygame imported only there), `SimDisplay`; fbcon bind/unbind |
| `h713map/web.py`, `h713map/webui/` | web editor and JSON API (stdlib `http.server`; plain HTML/JS/CSS, no external resources) |
| `h713map/camera.py` | `V4L2Camera` (manual exposure/WB/focus through OpenCV and `v4l2-ctl`, frame averaging, queue flush), `auto_lock`, `SimCamera` |
| `h713map/sim.py` | simulator: pinhole projector 1920x1080, pinhole camera 1280x720 with lens distortion, a wall plus a rotated box (3 faces visible), ambient light, projector gamma, black level and defocus, camera blur and noise, 2x2 supersampling; rigs `coaxial` (camera 6 cm above the lens) and `offset` (30 cm to the side, 5 deg toe-in) |
| `h713map/cli.py` | the `h713-map` command (`calibrate`, `detect-surfaces`, `scene ...`, `render`, `run`, `serve`, `fbcon`, `bench`, `sim-demo`) |
| `systemd/h713-map.service` | the mapping mode on the device |
| `deploy/install-on-device.sh` | installer, run on the device from a copied tree |
| `tests/` | pytest suite (see "Accuracy") |

## On the device

### Output: the framebuffer, not Wayland

On the HY320's display firmware, the video plane is dark. That is the plane h713-warp draws
Wayland clients (cage, Kodi) onto, so cage cannot be used for output there. The RGB (primary)
plane works: `/dev/fb0`, 1920x1080, 32 bpp, B,G,R,X byte order. h713-tv, h713-warp, h713-osd
and h713-keys must be stopped, and the framebuffer console must be unbound.
`FramebufferDisplay` writes there directly. `--display` defaults to `auto`, which picks `fb`
when `/dev/fb0` exists and `WAYLAND_DISPLAY` is unset, and `pygame` otherwise, for example on
a desktop.

### Install

Needs Debian's `python3` (3.11 or newer; 3.13 on the image), `python3-numpy` and
`python3-opencv`. They are checked, not installed, because the projector's AP has no
internet. `python3-pygame` is only needed for a window on a desktop. `v4l-utils` (`v4l2-ctl`)
is recommended once a camera is attached.

```sh
scp -r h713-map root@192.168.4.1:/tmp/          # from the PC (exclude .venv/ and out/)
ssh root@192.168.4.1 sh /tmp/h713-map/deploy/install-on-device.sh
```

The installer puts the package in `/opt/h713-map/h713map/`. It installs the wrapper
`/usr/local/bin/h713-map` (`PYTHONPATH=/opt/h713-map exec python3 -m h713map "$@"`) and the
unit `/etc/systemd/system/h713-map.service`, which is not enabled. It also creates
`/var/lib/h713-map/scene.json`, a single full-frame test grid that an existing scene is kept
over, `/var/lib/h713-map/media/` and `/etc/h713/h713-map.env`. Running it again updates the
program and keeps the scene. To test it on a PC:
`ROOT=/tmp/x PYTHON=.venv/bin/python sh deploy/install-on-device.sh`.

### Mapping mode (systemd)

```sh
systemctl start h713-map     # the projector switches to mapping mode
systemctl stop h713-map      # back to the normal picture (HDMI, Kodi, ...)
journalctl -fu h713-map      # log, including a timing line every 10 s
```

The unit conflicts with `h713-osd`, `h713-warp` and `h713-keys`, so systemd stops them. Kodi,
the desktop and the browser end along with h713-warp. Before the start, the unit stops every
`h713-tv@` instance and unbinds fbcon. Then it runs
`h713-map run --display fb --scene /var/lib/h713-map/scene.json --serve 8090`.
However the service ends (stop, crash or kill), `ExecStopPost` binds fbcon again and starts
`h713-tv@video1`, `h713-warp`, `h713-osd` and `h713-keys` with `--no-block`. A blocking start of a
unit it conflicts with, issued while the unit is stopping, would deadlock. The service runs as
root because it writes `/dev/fb0` and needs systemctl. The file system is read-only for it,
except `/var/lib/h713-map`. On SIGTERM, `run` blanks the framebuffer before it exits.

### Web editor

Join the projector's Wi-Fi (`h713`) with a phone and open `http://192.168.4.1:8090/`.

* A 16:9 canvas shows the 1920x1080 frame with every surface. Drag a corner (or a mesh point)
  with a finger or the mouse, or drag inside a surface to move it. The arrow buttons and the
  keyboard arrows nudge the selected point, or the whole surface, by 0.5, 1, 5 or 20 px.
* Every change is written atomically to the scene file: a temporary file in the same
  directory, then fsync and rename. `run` in the same process redraws at once, and other
  `run`s pick it up by watching the file.
* You can add, delete, rename and reorder surfaces, and switch them on and off. Content can be
  a test grid (colour, cells), a solid colour, or an image or video from the media directory.
  You can upload from the phone; files are streamed to `media/` next to the scene, with the
  name cleaned up and never overwriting an existing file. Opacity, soft edge, and mesh size
  (2x2 = quad) are adjustable.
* The **test pattern** toggle per surface shows an 8x8 white grid in place of the content,
  which helps alignment. **Blackout** shows black and keeps the scene.
* Edits are guarded by a scene revision. A phone that edits an older version gets the current
  scene back instead of overwriting someone else's change. Idle pages pick up changes made
  elsewhere.
* Auth: the AP password is public, so set `H713_MAP_PASSWORD=...` in `/etc/h713/h713-map.env`.
  The browser then asks for it, and any user name works. Plain `h713-map run/serve` uses
  `--password-file FILE`, or the same variable. `--bind ADDRESS` restricts where the editor
  listens.
* API: `GET/PUT /api/scene`, `POST /api/mesh`, `POST /api/upload` (multipart, or the raw body
  with `?name=`), `DELETE /api/media?path=media/NAME`. For example:
  `curl --data-binary @clip.mp4 'http://192.168.4.1:8090/api/upload?name=clip.mp4'`.

`h713-map serve --scene PATH --port 8090` runs the editor alone. `run --serve PORT` runs both
in one process, and the unit uses that.

### Speed

`run` composes nothing while the scene is static: no video, or blackout. It redraws only
after an edit, and once every `--refresh` seconds (5) in case something else drew over the
framebuffer. With video, the layers below the first video surface are cached as one base
picture, and static layers above it keep their warped picture. Each frame then costs a copy
of the base, plus a decode, a `remap` and a blend for each video surface. The blend copies the
opaque interior with `cv2.copyTo` and blends only the antialiased rim. A video that falls
behind drops frames by grabbing without decoding instead of seeking. `--stats N` (default 10 s)
logs fps and compose/show times. `h713-map bench [--video FILE] [--display fb]` measures the
same paths on the device.

Measured on this x86 VM (OpenCV 5.0, while the VM was heavily loaded with a load average of
about 65 on 24 CPUs, so these numbers are pessimistic for x86). The 1080p MJPEG test clip was
warped onto a 900x750 px quad:

| | median | p90 |
|---|---|---|
| static 2-surface scene, unchanged (cached) | 0.2 ms | 0.3 ms |
| static 2-surface scene, after an edit (warp maps rebuilt) | 100-150 ms | 120-220 ms |
| one 1080p video surface per frame (decode + warp + blend) | 23-42 ms | 46-86 ms |
| decode alone (1080p MJPEG) | 8-10 ms | 18-24 ms |
| `FramebufferDisplay.show` (1080p into a file-backed fake fb0) | 0.2-2.6 ms | |

On the A53 [INFERENCE, not measured]: a Cortex-A53 at about 1.4 GHz is several times slower
per core than this x86. Expect the static path to stay free, an edit to take about 0.5-1 s to
show, and a 1080p video surface to land around 5-15 fps. Software decode of 1080p H.264
dominates; OpenCV does not use the cedrus hardware decoder. For smooth video, encode clips at
the size the surface has on the wall (for example 960x540) and at 25-30 fps. Run
`h713-map bench` on the device for the real numbers.

### Desktop / Wayland (not the HY320)

On a machine whose Wayland output works, `cage -- h713-map run --display pygame --scene ...`
(with `WAYLAND_DISPLAY` set) shows a fullscreen SDL window. On the HY320 that plane is dark,
as described above.

Turn the keystone off (neutral corners) before you scan. The scan measures whatever the panel
shows, and the scan and the mapping only agree if the keystone stays the same.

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
4. **Scan** (the projector in mapping mode, or at least with the services stopped and fbcon unbound
   as in the unit; `systemctl stop h713-map` first if it runs, then e.g. `h713-map fbcon unbind`):
   ```sh
   h713-map calibrate --camera 0 --display fb --out calib.npz --settle 0.3 --average 2
   ```
   `--settle` is the time between showing a pattern and capturing. It must cover the panel
   latency and the camera's exposure. The camera's queued frames are discarded after the
   wait. The command writes `calib.npz`, `calib.png` (colour = decoded projector x/y,
   black = invalid) and `calib-camera.png` (the camera picture under full white). If
   `calib.png` has noise speckles on lit surfaces, raise `--settle` or `--average`. If it has
   holes on dark surfaces, increase the exposure or lower `--min-contrast`.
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
6. **Run**: `systemctl start h713-map` (scene `/var/lib/h713-map/scene.json`; give it the
   scene you built, or build it in the web editor), or `h713-map run --scene scene.json --serve 8090`
   by hand (`--fps`, default 30). The editor can then fine-tune corners by eye.

## Development (this VM)

```sh
uv venv -p 3.13 .venv            # Debian 13 ships Python 3.13
uv pip install -p .venv/bin/python -e '.[pip,display,test]'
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

* CPU compositor only. A GLES path, with the same meshes and maps as textures, is the
  obvious next step if video stutters on the A53.
* The framebuffer has no double buffering, so a frame can tear while it is written (about
  0.2-3 ms on x86 for 1080p; slower into real fb memory on the A53).
* `PygameDisplay` was tested here with SDL's dummy driver only.
* `V4L2Camera` was not run against a real camera: none was available. Its control handling
  follows UVC/V4L2 conventions, and the `--list-ctrls` parser is tested on sample output.

## Why the framebuffer, not Wayland

On the HY320's display firmware ("ADT-3 2024") the H713 Linux image's video plane stays dark, so a
Wayland client drawn through `h713-warp` never reaches the wall; the RGB (primary) plane works. The
`h713-map` unit therefore stops the image's own display services, unbinds fbcon and writes frames to
`/dev/fb0`, and puts everything back when it stops. On a board whose video plane works, the
`pygame` display under `cage` is the other way out.

## License

MIT - see [LICENSE](LICENSE).
