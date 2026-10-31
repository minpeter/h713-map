"""Web UI and JSON API for editing a scene from a phone (``h713-map serve`` / ``run --serve``).

Standard library only (``http.server``); the page (``webui/``) has no external
resources, so it works on the projector's own Wi-Fi without internet.

API (JSON unless noted; ``rev`` is a hash of the scene file, used to refuse edits
made against an older version - the answer to a refused edit is 409 with the
current state):

  GET    /api/scene                      -> {rev, scene, media}
  PUT    /api/scene   {rev, scene}       -> {rev, scene, media}  (written atomically)
  POST   /api/mesh    {rev, name, rows, cols}  surface -> rows x cols mesh (2 x 2 = quad)
  POST   /api/upload  multipart/form-data (field "file"), or the raw file with ?name=
                                         -> 201 {path, kind, media}
  DELETE /api/media?path=media/NAME      (refused while a surface uses it)

Content paths written through the API must be relative and stay inside the scene's
directory (paths already in the scene file are kept as they are). Optional HTTP
basic auth: any user name, the password from ``--password-file`` or
``H713_MAP_PASSWORD``.
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import json
import os
import re
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PurePosixPath
from typing import Callable
from urllib.parse import parse_qs, urlsplit

from .surfaces import Scene

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXT = {".mp4", ".m4v", ".mkv", ".mov", ".avi", ".webm", ".mpg", ".mpeg", ".ts"}
STATIC = {"/": ("index.html", "text/html; charset=utf-8"),
          "/index.html": ("index.html", "text/html; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}
WEBUI = Path(__file__).with_name("webui")
MAX_JSON = 4 << 20
CHUNK = 1 << 16
DRAIN_MAX = 16 << 20  # a refused body up to this size is read to the end (clean answer)


class Conflict(Exception):
    pass


class HttpError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def media_kind(name: str) -> str | None:
    ext = Path(name).suffix.lower()
    return "image" if ext in IMAGE_EXT else "video" if ext in VIDEO_EXT else None


def safe_filename(name: str) -> str:
    """Basename with only [A-Za-z0-9._-], no leading dots, at most 96 characters."""
    base = PurePosixPath(str(name).replace("\\", "/")).name
    stem, ext = os.path.splitext(base)
    ext = re.sub(r"[^A-Za-z0-9]+", "", ext)[:10].lower()
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "upload"
    return stem[: 95 - len(ext)] + ("." + ext if ext else "")


class SceneStore:
    """The scene file plus its media directory, with serialized read-modify-write."""

    def __init__(self, scene_path, media_dir=None, on_change: Callable[[], None] | None = None):
        self.path = Path(scene_path).resolve()
        self.base = self.path.parent
        self.media_dir = Path(media_dir).resolve() if media_dir else self.base / "media"
        self.on_change = on_change
        self.lock = threading.RLock()

    # -- scene -------------------------------------------------------------
    def _read(self) -> tuple[str, Scene]:
        data = self.path.read_bytes()
        return hashlib.sha1(data).hexdigest()[:16], Scene.from_dict(json.loads(data))

    def state(self) -> dict:
        with self.lock:
            rev, scene = self._read()
            return {"rev": rev, "scene": scene.to_dict(), "media": self.media()}

    def _check_paths(self, new: Scene, old: Scene) -> None:
        known = {s.content.path for s in old.surfaces if s.content.path}
        for s in new.surfaces:
            p = s.content.path
            if not p or s.content.kind not in ("image", "video") or p in known:
                continue
            pp = PurePosixPath(p)
            if pp.is_absolute() or ".." in pp.parts or "\\" in p:
                raise HttpError(400, f"surface {s.name!r}: content path must be relative to the scene "
                                     f"directory (e.g. media/clip.mp4), got {p!r}")
            if media_kind(p) != s.content.kind:
                raise HttpError(400, f"surface {s.name!r}: {p!r} is not a {s.content.kind} file")

    def _write(self, scene: Scene) -> dict:
        scene.save(self.path)
        if self.on_change:
            self.on_change()
        return self.state()

    def put(self, scene_dict: dict, rev: str | None) -> dict:
        new = Scene.from_dict(scene_dict)
        with self.lock:
            cur_rev, old = self._read()
            if rev is not None and rev != cur_rev:
                raise Conflict()
            self._check_paths(new, old)
            return self._write(new)

    def mesh(self, name: str, rows: int, cols: int, rev: str | None) -> dict:
        with self.lock:
            cur_rev, scene = self._read()
            if rev is not None and rev != cur_rev:
                raise Conflict()
            try:
                s = scene.surface(name)
            except KeyError:
                raise HttpError(404, f"no surface {name!r}") from None
            if not (2 <= rows <= 64 and 2 <= cols <= 64):
                raise HttpError(400, "rows and cols must be 2..64")
            scene.add(s.to_mesh(rows, cols))
            return self._write(scene)

    # -- media -------------------------------------------------------------
    def rel(self, p: Path) -> str:
        try:
            return p.relative_to(self.base).as_posix()
        except ValueError:
            return str(p)

    def media(self) -> list[dict]:
        if not self.media_dir.is_dir():
            return []
        out = []
        for p in sorted(self.media_dir.iterdir()):
            k = media_kind(p.name)
            if k and p.is_file() and not p.name.startswith("."):
                out.append({"path": self.rel(p), "kind": k, "size": p.stat().st_size})
        return out

    def _unique(self, name: str) -> Path:
        stem, ext = os.path.splitext(name)
        p = self.media_dir / name
        n = 1
        while p.exists():
            p = self.media_dir / f"{stem}-{n}{ext}"
            n += 1
        return p

    def new_media_file(self, filename: str) -> tuple[Path, Callable]:
        """A temporary file in the media dir and a function that commits it under a free name."""
        name = safe_filename(filename)
        if media_kind(name) is None:
            raise HttpError(415, f"{filename!r}: not an image or video file "
                                 f"({', '.join(sorted(IMAGE_EXT | VIDEO_EXT))})")
        self.media_dir.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=".upload-", dir=self.media_dir)
        os.close(fd)

        def commit() -> Path:
            with self.lock:
                dest = self._unique(name)
                os.chmod(tmp, 0o644)
                os.replace(tmp, dest)
                return dest

        return Path(tmp), commit

    def delete_media(self, rel: str) -> None:
        p = (self.base / rel).resolve()
        if p.parent != self.media_dir or not p.is_file():
            raise HttpError(404, f"no media file {rel!r}")
        with self.lock:
            _, scene = self._read()
            users = [s.name for s in scene.surfaces if s.content.path and (self.base / s.content.path).resolve() == p]
            if users:
                raise HttpError(409, f"{rel} is used by {', '.join(users)}")
            p.unlink()


class _Counting:
    """Wraps a request's rfile and counts what is left of a body of known length."""

    def __init__(self, raw, length: int):
        self.raw, self.left = raw, length

    def read(self, n: int = -1) -> bytes:
        n = self.left if n < 0 else min(n, self.left)
        b = self.raw.read(n) if n > 0 else b""
        self.left -= len(b)
        return b


def _copy_body(rfile, length: int, out, max_bytes: int) -> int:
    if length > max_bytes:
        raise HttpError(413, f"upload larger than {max_bytes >> 20} MiB")
    left = length
    while left > 0:
        chunk = rfile.read(min(CHUNK, left))
        if not chunk:
            raise HttpError(400, "upload ended early")
        out.write(chunk)
        left -= len(chunk)
    return length


class _Reader:
    """Buffered reader over a request body of known length."""

    def __init__(self, rfile, length: int):
        self.rfile, self.left, self.buf = rfile, length, b""

    def fill(self, n: int = CHUNK) -> bool:
        if self.left <= 0:
            return False
        chunk = self.rfile.read(min(n, self.left))
        if not chunk:
            raise HttpError(400, "request body ended early")
        self.left -= len(chunk)
        self.buf += chunk
        return True

    def until(self, marker: bytes, limit: int) -> bytes:
        while True:
            i = self.buf.find(marker)
            if i >= 0:
                out, self.buf = self.buf[:i], self.buf[i + len(marker):]
                return out
            if len(self.buf) > limit or not self.fill():
                raise HttpError(400, "malformed multipart body")

    def stream_until(self, marker: bytes, out) -> None:
        """Copy bytes to ``out`` up to ``marker`` (consumed), holding back a possible prefix."""
        keep = len(marker) - 1
        while True:
            i = self.buf.find(marker)
            if i >= 0:
                out.write(self.buf[:i])
                self.buf = self.buf[i + len(marker):]
                return
            if len(self.buf) > keep:
                out.write(self.buf[:-keep])
                self.buf = self.buf[-keep:]
            if not self.fill():
                raise HttpError(400, "malformed multipart body (no closing boundary)")


def parse_multipart(rfile, length: int, boundary: bytes, open_file: Callable[[str], object]) -> dict:
    """Stream a multipart/form-data body. File parts go to ``open_file(filename)`` (which
    returns a writable binary file), small fields are returned as strings."""
    r = _Reader(rfile, length)
    delim = b"--" + boundary
    r.until(delim, 1024)
    fields: dict = {}
    while True:
        while len(r.buf) < 2 and r.fill():
            pass
        if r.buf.startswith(b"--"):
            break  # closing delimiter
        if not r.buf.startswith(b"\r\n"):
            raise HttpError(400, "malformed multipart body")
        r.buf = r.buf[2:]
        head = r.until(b"\r\n\r\n", 16384).decode("utf-8", "replace")
        disp = next((ln for ln in head.split("\r\n") if ln.lower().startswith("content-disposition:")), "")
        name = re.search(r'\bname="([^"]*)"', disp)
        fname = re.search(r'\bfilename="([^"]*)"', disp)
        end = b"\r\n" + delim
        if fname is not None:
            f = open_file(fname.group(1))
            r.stream_until(end, f)
            fields.setdefault("files", []).append(fname.group(1))
        else:
            class _Mem(list):
                size = 0

                def write(self, b):
                    self.size += len(b)
                    if self.size > 65536:
                        raise HttpError(400, "form field too large")
                    self.append(b)

            m = _Mem()
            r.stream_until(end, m)
            if name:
                fields[name.group(1)] = b"".join(m).decode("utf-8", "replace")
    return fields


def make_handler(store: SceneStore, password: str | None, max_upload: int, quiet: bool = True):
    class Handler(BaseHTTPRequestHandler):
        server_version = "h713-map"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            if not quiet:
                sys.stderr.write("web: %s - %s\n" % (self.address_string(), fmt % args))

        # -- plumbing --------------------------------------------------------
        def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, obj):
            self._send(status, json.dumps(obj).encode(), "application/json")

        def _error(self, status: int, msg: str):
            self._json(status, {"error": msg})

        def _authorized(self) -> bool:
            if not password:
                return True
            h = self.headers.get("Authorization", "")
            if h.startswith("Basic "):
                try:
                    _, _, pw = base64.b64decode(h[6:]).decode("utf-8").partition(":")
                except (ValueError, UnicodeDecodeError):
                    pw = ""
                if hmac.compare_digest(pw.encode(), password.encode()):
                    return True
            self.close_connection = True
            self._send(401, b'{"error": "password required"}', "application/json",
                       {"WWW-Authenticate": 'Basic realm="h713-map", charset="UTF-8"'})
            return False

        def _length(self) -> int:
            try:
                n = int(self.headers.get("Content-Length", ""))
            except ValueError:
                raise HttpError(411, "Content-Length required") from None
            if n < 0:
                raise HttpError(400, "bad Content-Length")
            return n

        def _finish_body(self):
            """After a refusal: read what is left of a modest request body, so the client sees
            the answer instead of a reset connection; close the connection otherwise."""
            b = self._body
            if b is not None and b.left <= DRAIN_MAX:
                while b.left > 0 and b.read(min(CHUNK, b.left)):
                    pass
                if b.left == 0:
                    return
            self.close_connection = True

        def _body_json(self) -> dict:
            n = self._length()
            if n > MAX_JSON:
                raise HttpError(413, "request too large")
            try:
                d = json.loads(self.rfile.read(n) or b"null")
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                raise HttpError(400, f"bad JSON: {e}") from None
            if not isinstance(d, dict):
                raise HttpError(400, "expected a JSON object")
            return d

        def _dispatch(self, fn):
            self._body = None
            if not self._authorized():
                return
            try:
                fn()
            except HttpError as e:
                self._finish_body()
                self._error(e.status, str(e))
            except Conflict:
                self._json(409, {"error": "the scene changed meanwhile", **store.state()})
            except ValueError as e:
                self._error(400, str(e))
            except OSError as e:
                self._error(500, f"{type(e).__name__}: {e}")

        # -- routes --------------------------------------------------------------
        def do_GET(self):
            self._dispatch(self._get)

        def do_HEAD(self):
            self._dispatch(self._get)

        def do_PUT(self):
            self._dispatch(self._put)

        def do_POST(self):
            self._dispatch(self._post)

        def do_DELETE(self):
            self._dispatch(self._delete)

        def _get(self):
            path = urlsplit(self.path).path
            if path in STATIC:
                fname, ctype = STATIC[path]
                self._send(200, (WEBUI / fname).read_bytes(), ctype)
            elif path == "/api/scene":
                self._json(200, store.state())
            elif path == "/api/health":
                self._json(200, {"ok": True})
            else:
                self._error(404, "not found")

        def _put(self):
            u = urlsplit(self.path)
            if u.path == "/api/scene":
                d = self._body_json()
                self._json(200, store.put(d.get("scene"), d.get("rev")))
            elif u.path == "/api/upload":
                self._upload(u)
            else:
                self._error(404, "not found")

        def _post(self):
            u = urlsplit(self.path)
            if u.path == "/api/mesh":
                d = self._body_json()
                try:
                    rows, cols, name = int(d["rows"]), int(d["cols"]), str(d["name"])
                except (KeyError, TypeError, ValueError):
                    raise HttpError(400, "need name, rows, cols") from None
                self._json(200, store.mesh(name, rows, cols, d.get("rev")))
            elif u.path == "/api/upload":
                self._upload(u)
            else:
                self._error(404, "not found")

        def _delete(self):
            u = urlsplit(self.path)
            if u.path != "/api/media":
                return self._error(404, "not found")
            rel = parse_qs(u.query).get("path", [""])[0]
            store.delete_media(rel)
            self._json(200, store.state())

        def _upload(self, u):
            n = self._length()
            body = self._body = _Counting(self.rfile, n)  # so a refusal can read the rest
            if n > max_upload:
                raise HttpError(413, f"upload larger than {max_upload >> 20} MiB")
            ctype = self.headers.get("Content-Type", "")
            saved: list = []  # (tmp path, commit)
            try:
                if ctype.lower().startswith("multipart/form-data"):
                    m = re.search(r'boundary="?([^";]+)"?', ctype)
                    if not m:
                        raise HttpError(400, "multipart without boundary")
                    handles = []

                    def open_file(filename):
                        if saved:
                            raise HttpError(400, "one file per upload")
                        tmp, commit = store.new_media_file(filename)
                        saved.append((tmp, commit))
                        f = open(tmp, "wb")
                        handles.append(f)
                        return f

                    try:
                        parse_multipart(body, n, m.group(1).encode(), open_file)
                    finally:
                        for f in handles:
                            f.close()
                    if not saved:
                        raise HttpError(400, "no file in the form")
                else:
                    name = parse_qs(u.query).get("name", [""])[0]
                    if not name:
                        raise HttpError(400, "raw upload needs ?name=FILE")
                    tmp, commit = store.new_media_file(name)
                    saved.append((tmp, commit))
                    with open(tmp, "wb") as f:
                        _copy_body(body, n, f, max_upload)
                dest = saved[0][1]()
                saved.clear()
            finally:
                for tmp, _ in saved:  # failed: drop the partial file
                    with contextlib.suppress(OSError):
                        os.unlink(tmp)
            self._json(201, {"path": store.rel(dest), "kind": media_kind(dest.name), "media": store.media()})

    return Handler


def load_password(path: str | None = None, env=os.environ) -> str | None:
    """Password from a file (first line) or ``H713_MAP_PASSWORD``; None = no auth."""
    if path:
        pw = Path(path).read_text().splitlines()
        pw = pw[0].strip() if pw else ""
    else:
        pw = env.get("H713_MAP_PASSWORD", "").strip()
    return pw or None


def make_server(scene_path, bind: str = "0.0.0.0", port: int = 8090, password: str | None = None,
                media_dir=None, max_upload: int = 1 << 30, on_change=None, quiet: bool = True):
    if not Path(scene_path).exists():
        raise FileNotFoundError(f"{scene_path}: no scene (h713-map scene new {scene_path})")
    store = SceneStore(scene_path, media_dir, on_change)
    srv = ThreadingHTTPServer((bind, port), make_handler(store, password, max_upload, quiet))
    srv.daemon_threads = True
    srv.store = store
    return srv


def start_in_thread(srv) -> threading.Thread:
    t = threading.Thread(target=srv.serve_forever, name="h713-map-web", daemon=True)
    t.start()
    return t


def urls(srv) -> list[str]:
    host, port = srv.server_address[:2]
    if host in ("0.0.0.0", "::"):
        return [f"http://<this device>:{port}/ (e.g. http://192.168.4.1:{port}/ on the projector's Wi-Fi)"]
    return [f"http://{host}:{port}/"]
