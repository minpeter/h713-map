"""``h713-map`` command line."""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from . import __version__
from .correspond import Correspondence
from .graycode import GrayCode, scan
from .display import DISPLAYS
from .surfaces import Content, Scene, Surface, order_quad, surface_from_camera


def _points(s: str) -> np.ndarray:
    """'x,y x,y x,y x,y' (spaces or semicolons between points) -> (N, 2)."""
    try:
        pts = [[float(v) for v in p.split(",")] for p in s.replace(";", " ").split()]
        a = np.array(pts, float)
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"bad point list {s!r}: {e}") from None
    if a.ndim != 2 or a.shape[1] != 2:
        raise argparse.ArgumentTypeError(f"bad point list {s!r}: want 'x,y x,y ...'")
    return a


def _mesh(s: str) -> tuple[int, int]:
    try:
        r, c = (int(v) for v in s.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"bad mesh {s!r}: want ROWSxCOLS, e.g. 5x5") from None
    if r < 2 or c < 2:
        raise argparse.ArgumentTypeError("a mesh needs at least 2x2 points")
    return r, c


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def correspondence_preview(corr: Correspondence) -> np.ndarray:
    """Colour picture of a scan: hue from projector x, brightness from projector y, black = invalid."""
    W, H = corr.proj_size
    hsv = np.zeros(corr.mask.shape + (3,), np.uint8)
    hsv[..., 0] = np.clip(corr.proj_x / W * 179, 0, 179).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.clip(64 + corr.proj_y / H * 191, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    out[~corr.mask] = 0
    return out


def _report_scan(corr: Correspondence) -> None:
    W, H = corr.cam_size
    m = corr.mask
    msg = f"valid camera pixels: {m.sum()} of {W * H} ({100 * m.mean():.1f} %)"
    if corr.refined is not None and m.any():
        msg += f", phase-refined: {100 * corr.refined[m].mean():.1f} %"
    _log(msg)


# -- sim helpers -------------------------------------------------------------
def _sim_scan(rig_name: str, phase_period: int, seed: int = 0):
    from . import sim
    from .camera import SimCamera
    from .display import SimDisplay

    rig = sim.default_rig(rig_name)
    disp = SimDisplay(rig)
    cam = SimCamera(rig, disp, seed=seed)
    gc = GrayCode(*rig.projector.size, phase_period=phase_period)
    _log(f"sim: tracing the {rig_name} rig and scanning {len(gc)} patterns ...")
    corr = scan(gc, disp.show, cam.capture)
    return rig, disp, cam, corr


# -- commands ------------------------------------------------------------------
def cmd_calibrate(a) -> int:
    if a.camera == "sim":
        _, _, _, corr = _sim_scan(a.rig, a.phase_period, a.seed)
    else:
        from .camera import V4L2Camera, auto_lock
        from .display import open_display

        disp = open_display(a.display, (a.width, a.height))
        gc = GrayCode(*disp.size, phase_period=a.phase_period)
        cam = V4L2Camera(a.camera, a.cam_width, a.cam_height)
        try:
            if a.exposure is not None:
                vals = cam.lock(exposure=a.exposure, gain=a.gain)
            elif not a.no_lock:
                vals = auto_lock(cam, disp.show, gc.pattern(0))
            else:
                vals = {}
            _log(f"camera {cam.device} {cam.size[0]}x{cam.size[1]}, locked: {vals}")
            for line in cam.log:
                _log(f"  {line}")

            def capture():
                time.sleep(a.settle)
                cam.flush()
                return cam.capture(a.average)

            def progress(i, n, f):
                if not disp.poll():
                    raise KeyboardInterrupt
                _log(f"  {i:3d}/{n} {f.name}")

            corr = scan(gc, disp.show, capture, progress, min_contrast=a.min_contrast)
        finally:
            cam.close()
            disp.close()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    corr.save(out)
    prev = out.with_suffix(".png")
    cv2.imwrite(str(prev), correspondence_preview(corr))
    # the camera's picture under full white: read surface corners (camera px) off this one
    white = out.with_name(out.stem + "-camera.png")
    cv2.imwrite(str(white), corr.white)
    _report_scan(corr)
    _log(f"wrote {out}, {prev} (scan preview) and {white} (camera picture)")
    return 0


def cmd_detect(a) -> int:
    from .detect import detect_surfaces

    corr = Correspondence.load(a.calib)
    scene = Scene.load(a.scene) if (a.append and Path(a.scene).exists()) else Scene(*corr.proj_size)
    found = detect_surfaces(corr, Content.parse(a.content), prefix=a.prefix, min_area=a.min_area)
    for s in found:
        scene.add(s)
        _log(f"{s.name}: {np.round(s.corners, 1).tolist()}")
    scene.save(a.scene)
    _log(f"{len(found)} surface(s) -> {a.scene}")
    return 0 if found else 1


def cmd_scene_new(a) -> int:
    if Path(a.scene).exists() and not a.force:
        _log(f"{a.scene} exists (--force to overwrite)")
        return 1
    Scene(a.width, a.height, a.background).save(a.scene)
    return 0


def cmd_scene_add(a) -> int:
    scene = Scene.load(a.scene)
    content = Content.parse(a.content)
    kw = {"feather": a.feather, "opacity": a.opacity}
    if a.cam_corners is not None:
        if not a.calib:
            _log("--cam-corners needs --calib")
            return 2
        corr = Correspondence.load(a.calib)
        cc = a.cam_corners if a.keep_order else order_quad(a.cam_corners)
        s = surface_from_camera(corr, cc, a.name, content, mesh=a.mesh, **kw)
    elif a.corners is not None:
        if len(a.corners) != 4:
            _log("--corners needs exactly 4 points")
            return 2
        c = a.corners if a.keep_order else order_quad(a.corners)
        s = Surface(a.name, c.tolist(), content, **kw)
        if a.mesh:
            s = s.to_mesh(*a.mesh)
    else:
        _log("give --corners (projector pixels) or --cam-corners with --calib")
        return 2
    scene.add(s)
    scene.save(a.scene)
    _log(f"{s.name}: corners {np.round(s.corners, 1).tolist()}")
    return 0


def cmd_scene_list(a) -> int:
    scene = Scene.load(a.scene)
    print(f"{a.scene}: {scene.width}x{scene.height}, background {scene.background}")
    for s in scene.surfaces:
        kind = f"mesh {len(s.mesh)}x{len(s.mesh[0])}" if s.mesh else "quad"
        c = s.content
        what = c.path if c.kind in ("image", "video") else (c.color if c.kind == "color" else f"grid {c.cells}")
        print(f"  {s.name:16s} {kind:10s} {c.kind}:{what} {'' if s.enabled else '(disabled) '}"
              f"corners {np.round(s.corners, 1).tolist()}")
    return 0


def cmd_scene_remove(a) -> int:
    scene = Scene.load(a.scene)
    scene.remove(a.name)
    scene.save(a.scene)
    return 0


def cmd_render(a) -> int:
    from .render import Renderer

    scene = Scene.load(a.scene)
    r = Renderer(Path(a.scene).resolve().parent)
    try:
        frame = r.compose(scene, a.t)
    finally:
        r.close()
    if not cv2.imwrite(a.out, frame):
        _log(f"cannot write {a.out}")
        return 1
    return 0


def _file_key(path: Path):
    try:
        st = path.stat()
        return (st.st_ino, st.st_mtime_ns, st.st_size)
    except OSError:
        return None


class _Stats:
    """Frame timing, logged every ``every`` seconds."""

    def __init__(self, every: float):
        self.every = every
        self.reset(time.monotonic())

    def reset(self, now: float):
        self.t0, self.n, self.compose, self.show, self.worst = now, 0, 0.0, 0.0, 0.0

    def add(self, compose: float, show: float):
        self.n += 1
        self.compose += compose
        self.show += show
        self.worst = max(self.worst, compose + show)

    def maybe_log(self, now: float, dynamic: bool) -> str | None:
        if not self.every or now - self.t0 < self.every:
            return None
        dt = now - self.t0
        if self.n == 0:
            line = f"stats: static scene, no frames drawn in {dt:.0f} s"
        else:
            line = (f"stats: {self.n} frames in {dt:.1f} s = {self.n / dt:.1f} fps"
                    f"{'' if dynamic else ' (static scene)'}; compose {1000 * self.compose / self.n:.1f} ms, "
                    f"show {1000 * self.show / self.n:.1f} ms avg, worst frame {1000 * self.worst:.1f} ms")
        self.reset(now)
        return line


def _start_web(a, scene_path: Path, on_change=None):
    from .web import load_password, make_server, start_in_thread, urls

    pw = load_password(a.password_file)
    srv = make_server(scene_path, a.bind, a.serve, pw, a.media_dir, a.max_upload << 20, on_change,
                      quiet=not a.verbose)
    start_in_thread(srv)
    _log(f"web UI on {', '.join(urls(srv))}{' (password required)' if pw else ''}")
    return srv


def _sigterm_to_interrupt():
    """systemd stops with SIGTERM: end like Ctrl-C, so the display is closed (blanked)."""
    import signal
    import threading

    def handler(signum, frame):
        raise KeyboardInterrupt

    if threading.current_thread() is threading.main_thread():  # tests run `run` in a thread
        signal.signal(signal.SIGTERM, handler)


def cmd_run(a) -> int:
    import threading

    from .display import open_display
    from .render import Renderer

    path = Path(a.scene)
    scene = Scene.load(path)
    key = _file_key(path)
    disp = open_display(a.display, (scene.width, scene.height))
    renderer = Renderer(path.resolve().parent)
    changed = threading.Event()
    srv = None
    period = 1.0 / a.fps
    stats = _Stats(a.stats)
    t0 = time.monotonic()
    ticks = 0
    dirty = True
    last_show = 0.0
    last_error = None
    _sigterm_to_interrupt()
    try:
        if a.serve:
            srv = _start_web(a, path, changed.set)
        while disp.poll():
            now = time.monotonic()
            k = _file_key(path)  # live edits: the web UI (event) or anyone else (file changed)
            if changed.is_set() or k != key:
                changed.clear()
                key = k
                try:
                    scene = Scene.load(path)
                    dirty = True
                    if a.verbose:
                        _log(f"reloaded {path}")
                except (OSError, ValueError) as e:
                    _log(f"scene not reloaded: {e}")
            dynamic = not renderer.is_static(scene)
            if dirty or dynamic or (a.refresh and now - last_show >= a.refresh):
                c0 = time.perf_counter()
                try:
                    frame = renderer.compose(scene, now - t0)
                    last_error = None
                except (OSError, ValueError, cv2.error) as e:  # e.g. a missing media file
                    if str(e) != last_error:
                        _log(f"cannot render: {e}")
                        last_error = str(e)
                    frame = None
                c1 = time.perf_counter()
                if frame is not None:
                    disp.show(frame)
                    stats.add(c1 - c0, time.perf_counter() - c1)
                last_show = now
                dirty = False
            line = stats.maybe_log(now, dynamic)
            if line:
                _log(line)
            ticks += 1
            if a.frames and ticks >= a.frames:
                break
            if a.duration and now - t0 >= a.duration:
                break
            time.sleep(max(0.0, period - (time.monotonic() - now)))
    except KeyboardInterrupt:
        pass
    finally:
        if srv is not None:
            srv.shutdown()
            srv.server_close()
        renderer.close()
        disp.close()
    return 0


def cmd_serve(a) -> int:
    from .web import load_password, make_server, urls

    pw = load_password(a.password_file)
    srv = make_server(a.scene, a.bind, a.serve, pw, a.media_dir, a.max_upload << 20, quiet=not a.verbose)
    _log(f"web UI on {', '.join(urls(srv))}{' (password required)' if pw else ''}")
    _sigterm_to_interrupt()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def cmd_bench(a) -> int:
    """Timings of the paths `run` takes: a static two-surface scene, a 1080p video surface."""
    import tempfile

    from .render import Renderer

    def timed(fn, n):
        fn(0)  # warm-up: builds warps, opens sources
        ts = []
        for i in range(1, n + 1):
            t = time.perf_counter()
            fn(i)
            ts.append(time.perf_counter() - t)
        ts = np.array(ts) * 1000
        return f"median {np.median(ts):.1f} ms, p90 {np.percentile(ts, 90):.1f} ms"

    W, H = 1920, 1080
    quad1 = [[200, 150], [1100, 220], [1050, 900], [260, 840]]
    quad2 = [[1150, 200], [1750, 120], [1800, 760], [1180, 700]]
    with tempfile.TemporaryDirectory() as tmp:
        print(f"h713-map bench: python {sys.version.split()[0]}, OpenCV {cv2.__version__}, numpy {np.__version__}, "
              f"{os.cpu_count()} CPUs, OpenCV threads {cv2.getNumThreads()}")
        static = Scene(W, H)
        static.add(Surface("grid", quad1, Content("grid", cells=8)))
        static.add(Surface("orange", quad2, Content("color", color="#ff8800"), opacity=0.8, feather=12))
        # first composition: everything is built (warp maps, alpha, content)
        t = time.perf_counter()
        r = Renderer(tmp)
        r.compose(static)
        print(f"static 2-surface scene, first frame (geometry set-up): {1000 * (time.perf_counter() - t):.0f} ms")
        print(f"static 2-surface scene, after an edit of one surface: "
              + timed(lambda i: (static.surfaces[0].corners.__setitem__(0, [200 + i % 2, 150]),
                                 r.compose(static)), 10))
        print(f"static 2-surface scene, unchanged (cached): " + timed(lambda i: r.compose(static), a.frames))
        r.close()
        video = a.video
        if not video:
            video = os.path.join(tmp, "clip.avi")
            vw = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 30, (W, H))
            g = np.zeros((H, W, 3), np.uint8)
            for i in range(2 * a.frames + 4):  # long enough not to loop in the runs below (a loop seeks)
                g[:] = (i * 6) % 255
                cv2.putText(g, str(i), (800, 600), cv2.FONT_HERSHEY_SIMPLEX, 10, (255, 255, 255), 20)
                vw.write(g)
            vw.release()
        cap = cv2.VideoCapture(video)
        print(f"video: {video} {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))} "
              f"@ {cap.get(cv2.CAP_PROP_FPS):.1f} fps")

        def read(i):
            if not cap.read()[0]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                cap.read()

        print("  decode only: " + timed(read, a.frames))
        cap.release()
        vs = Scene(W, H)
        vs.add(Surface("video", quad1, Content("video", path=os.path.abspath(video))))
        r = Renderer(tmp)
        fps = 30.0
        print("  one video surface, per frame (decode + warp + blend): "
              + timed(lambda i: r.compose(vs, i / fps), a.frames))
        vs.add(Surface("orange", quad2, Content("color", color="#ff8800"), opacity=0.8, feather=12))
        print("  + one static surface: " + timed(lambda i: r.compose(vs, (a.frames + i) / fps), a.frames))
        frame = r.compose(vs, 0).copy()
        r.close()
        if a.display:
            from .display import open_display

            d = open_display(a.display, (W, H))
            try:
                print(f"show on {a.display}: " + timed(lambda i: d.show(frame), a.frames))
            finally:
                d.close()
    return 0


def cmd_fbcon(a) -> int:
    from .display import set_fbcon

    changed = set_fbcon(a.action == "bind", a.sysfs)
    _log(f"fbcon {a.action}: {', '.join(changed) if changed else 'no framebuffer console found'}")
    return 0


def cmd_sim_demo(a) -> int:
    from .correspond import inverse_map
    from .render import Renderer, grid_image

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rig, disp, cam, corr = _sim_scan(a.rig, a.phase_period, a.seed)
    corr.save(out / "calib.npz")
    cv2.imwrite(str(out / "calib.png"), correspondence_preview(corr))
    _report_scan(corr)
    gt = rig.ground_truth
    lit = rig.gt_lit()
    sel = corr.mask & lit
    err = np.hypot(corr.proj_x - gt.map_u, corr.proj_y - gt.map_v)[sel]
    _log(f"decode vs truth: coverage {100 * sel.sum() / lit.sum():.2f} % of lit pixels, "
         f"median {np.median(err):.3f} px, p95 {np.percentile(err, 95):.3f} px")

    # the user's part, simulated: click the corners of each box face in the camera picture
    colours = ["#ff5050", "#50ff70", "#ffd040"]
    scene = Scene(*rig.projector.size, background="#202020")  # the wall: everything but the faces
    worst = 0.0
    for k, (name, c3) in enumerate(rig.visible_faces()):
        cam_corners = rig.camera.project(c3)
        s = surface_from_camera(corr, cam_corners, name, Content("grid", color=colours[k % 3], cells=4))
        e = np.abs(np.asarray(s.corners) - rig.projector.project(c3)).max()
        worst = max(worst, e)
        scene.add(s)
    _log(f"face corners camera->projector: worst error {worst:.2f} px")
    scene.save(out / "scene.json")
    r = Renderer()
    frame = r.compose(scene)
    r.close()
    cv2.imwrite(str(out / "mapped-frame.png"), frame)
    W, H = rig.projector.size
    plain = grid_image(W, H, cells=16, color="#ffffff")
    rng = np.random.default_rng(a.seed + 1)
    before = rig.render(plain, rng)
    after = rig.render(frame, rng)
    cv2.imwrite(str(out / "before.png"), before)
    cv2.imwrite(str(out / "after.png"), after)
    # what the camera saw, redrawn in projector space through the inverse map
    inv = inverse_map(corr)
    cv2.imwrite(str(out / "camera-in-projector.png"), inv.warp_camera_image(rig.render(np.full((H, W), 255, np.uint8), rng)))
    _log(f"wrote {out}/before.png (plain projection) and {out}/after.png (mapped), "
         f"scene.json, calib.npz, calib.png, mapped-frame.png, camera-in-projector.png")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="h713-map", description="Projection mapping for the H713 projector.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="project Gray codes, decode the camera->projector map")
    c.add_argument("--camera", default="0", help="V4L2 index or /dev/videoN, or 'sim'")
    c.add_argument("--out", default="calib.npz")
    c.add_argument("--display", default="auto", help=f"{DISPLAYS} (auto: fb when /dev/fb0 exists and "
                                                     "WAYLAND_DISPLAY is unset, else pygame)")
    c.add_argument("--width", type=int, default=1920)
    c.add_argument("--height", type=int, default=1080)
    c.add_argument("--cam-width", type=int, default=1280)
    c.add_argument("--cam-height", type=int, default=720)
    c.add_argument("--settle", type=float, default=0.25, help="seconds between showing a pattern and capturing")
    c.add_argument("--average", type=int, default=2, help="camera frames averaged per pattern")
    c.add_argument("--phase-period", type=int, default=16, help="phase-shift period in projector px (0 = off)")
    c.add_argument("--exposure", type=float, help="manual exposure (driver units); default: auto, then lock")
    c.add_argument("--gain", type=float)
    c.add_argument("--no-lock", action="store_true", help="leave the camera's automatic controls alone")
    c.add_argument("--min-contrast", type=float, default=10.0, help="white-black below this = not lit (8-bit)")
    c.add_argument("--rig", default="offset", choices=("coaxial", "offset"), help="simulated rig (--camera sim)")
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(func=cmd_calibrate)

    d = sub.add_parser("detect-surfaces", help="find planar quads in a scan and add them to a scene")
    d.add_argument("--calib", required=True)
    d.add_argument("--scene", required=True)
    d.add_argument("--append", action="store_true", help="add to an existing scene")
    d.add_argument("--content", default="grid")
    d.add_argument("--prefix", default="surface")
    d.add_argument("--min-area", type=int, default=1500, help="camera pixels")
    d.set_defaults(func=cmd_detect)

    s = sub.add_parser("scene", help="edit scene files")
    ss = s.add_subparsers(dest="scene_cmd", required=True)
    n = ss.add_parser("new")
    n.add_argument("scene")
    n.add_argument("--width", type=int, default=1920)
    n.add_argument("--height", type=int, default=1080)
    n.add_argument("--background", default="#000000")
    n.add_argument("--force", action="store_true")
    n.set_defaults(func=cmd_scene_new)
    ad = ss.add_parser("add-surface")
    ad.add_argument("scene")
    ad.add_argument("--name", required=True)
    ad.add_argument("--corners", type=_points, help="projector px: 'x,y x,y x,y x,y'")
    ad.add_argument("--cam-corners", type=_points, help="camera px, mapped through --calib")
    ad.add_argument("--calib")
    ad.add_argument("--keep-order", action="store_true",
                    help="corners are already top-left, top-right, bottom-right, bottom-left")
    ad.add_argument("--mesh", type=_mesh, help="ROWSxCOLS control points (bent/curved surfaces)")
    ad.add_argument("--content", default="grid", help="grid[:N] | color:#rrggbb | image:PATH | video:PATH")
    ad.add_argument("--feather", type=float, default=2.0)
    ad.add_argument("--opacity", type=float, default=1.0)
    ad.set_defaults(func=cmd_scene_add)
    ls = ss.add_parser("list")
    ls.add_argument("scene")
    ls.set_defaults(func=cmd_scene_list)
    rm = ss.add_parser("remove")
    rm.add_argument("scene")
    rm.add_argument("--name", required=True)
    rm.set_defaults(func=cmd_scene_remove)

    r = sub.add_parser("render", help="compose one frame to a PNG")
    r.add_argument("--scene", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--t", type=float, default=0.0, help="time in seconds (video content)")
    r.set_defaults(func=cmd_render)

    def web_args(sp):
        sp.add_argument("--bind", default="0.0.0.0", help="address the web UI listens on")
        sp.add_argument("--password-file", help="web UI password (first line); default $H713_MAP_PASSWORD, "
                                                "none if unset")
        sp.add_argument("--media-dir", help="where uploads go (default: media/ next to the scene)")
        sp.add_argument("--max-upload", type=int, default=1024, help="largest upload in MiB")
        sp.add_argument("--verbose", action="store_true", help="log every request and reload")

    u = sub.add_parser("run", help="show the scene full screen (reloads the scene file on change)")
    u.add_argument("--scene", required=True)
    u.add_argument("--display", default="auto", help=f"{DISPLAYS} (auto: fb when /dev/fb0 exists and "
                                                     "WAYLAND_DISPLAY is unset, else pygame)")
    u.add_argument("--fps", type=float, default=30.0)
    u.add_argument("--frames", type=int, default=0, help="stop after N frame periods (0 = run)")
    u.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (0 = run)")
    u.add_argument("--serve", type=int, metavar="PORT", help="also serve the web UI on PORT (e.g. 8090)")
    u.add_argument("--stats", type=float, default=10.0, help="log frame timing every N seconds (0 = off)")
    u.add_argument("--refresh", type=float, default=5.0,
                   help="draw a static scene again every N seconds (0 = only on change)")
    web_args(u)
    u.set_defaults(func=cmd_run)

    w = sub.add_parser("serve", help="web UI only (the scene file is what `run` shows)")
    w.add_argument("--scene", required=True)
    w.add_argument("--port", dest="serve", type=int, default=8090)
    web_args(w)
    w.set_defaults(func=cmd_serve)

    f = sub.add_parser("fbcon", help="bind/unbind the framebuffer console (it draws over /dev/fb0)")
    f.add_argument("action", choices=("bind", "unbind"))
    f.add_argument("--sysfs", default="/sys")
    f.set_defaults(func=cmd_fbcon)

    b = sub.add_parser("bench", help="time composition and display (run it on the device)")
    b.add_argument("--video", help="a video file to time (default: a generated 1080p MJPEG clip)")
    b.add_argument("--frames", type=int, default=60)
    b.add_argument("--display", help="also time showing frames on this display (e.g. fb)")
    b.set_defaults(func=cmd_bench)

    m = sub.add_parser("sim-demo", help="whole pipeline on the simulator; writes before/after PNGs")
    m.add_argument("--rig", default="offset", choices=("coaxial", "offset"))
    m.add_argument("--out", default="out")
    m.add_argument("--phase-period", type=int, default=16)
    m.add_argument("--seed", type=int, default=0)
    m.set_defaults(func=cmd_sim_demo)
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.func(a)
    except (FileNotFoundError, ValueError, OSError) as e:
        _log(f"h713-map: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
