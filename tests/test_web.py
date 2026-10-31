import base64
import http.client
import json
import threading
import uuid

import cv2
import numpy as np
import pytest

from h713map.render import Renderer
from h713map.surfaces import Content, Scene, Surface
from h713map.web import load_password, make_server, safe_filename


@pytest.fixture
def server(tmp_path):
    scene = Scene()
    scene.add(Surface("a", [[100, 100], [500, 100], [500, 400], [100, 400]], Content("grid")))
    path = tmp_path / "scene.json"
    scene.save(path)
    changes = []
    srv = make_server(path, "127.0.0.1", 0, None, max_upload=1 << 20, on_change=lambda: changes.append(1))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    srv.changes = changes
    srv.path = path
    yield srv
    srv.shutdown()
    srv.server_close()


def request(srv, method, url, body=None, headers=None, raw=False):
    c = http.client.HTTPConnection(*srv.server_address[:2], timeout=10)
    h = dict(headers or {})
    if body is not None and not isinstance(body, (bytes, bytearray)):
        body = json.dumps(body).encode()
        h.setdefault("Content-Type", "application/json")
    c.request(method, url, body=body, headers=h)
    r = c.getresponse()
    data = r.read()
    c.close()
    if raw:
        return r.status, data, r
    return r.status, (json.loads(data) if data else None)


def multipart(field, filename, payload, boundary=None, extra=None):
    b = boundary or uuid.uuid4().hex
    parts = []
    for k, v in (extra or {}).items():
        parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
                 f'Content-Type: application/octet-stream\r\n\r\n'.encode() + payload + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return b"".join(parts), {"Content-Type": f"multipart/form-data; boundary={b}"}


def test_static_files_are_served(server):
    for url, ctype in (("/", "text/html"), ("/app.js", "text/javascript"), ("/style.css", "text/css")):
        status, data, r = request(server, "GET", url, raw=True)
        assert status == 200 and r.getheader("Content-Type").startswith(ctype) and len(data) > 500
    status, data, _ = request(server, "GET", "/", raw=True)
    assert b"http://" not in data and b"https://" not in data  # no external resources
    assert request(server, "GET", "/nope")[0] == 404


def test_scene_round_trip_and_conflict(server):
    status, st = request(server, "GET", "/api/scene")
    assert status == 200 and st["scene"]["surfaces"][0]["name"] == "a" and st["media"] == []
    sc = st["scene"]
    sc["surfaces"][0]["corners"][0] = [120.5, 90.25]
    sc["surfaces"][0]["test_pattern"] = True
    sc["blackout"] = True
    sc["surfaces"].append({"name": "b", "corners": [[0, 0], [10, 0], [10, 10], [0, 10]],
                           "content": {"kind": "color", "color": "#ff8800"}, "opacity": 0.5})
    status, new = request(server, "PUT", "/api/scene", {"rev": st["rev"], "scene": sc})
    assert status == 200 and new["rev"] != st["rev"]
    disk = Scene.load(server.path)
    assert disk.blackout and disk.surface("a").test_pattern
    assert disk.surface("a").corners[0] == [120.5, 90.25]
    assert disk.surface("b").content.color == "#ff8800" and disk.surface("b").opacity == 0.5
    assert server.changes, "run is notified"
    # an edit against the old revision is refused with the current state
    status, conflict = request(server, "PUT", "/api/scene", {"rev": st["rev"], "scene": sc})
    assert status == 409 and conflict["rev"] == new["rev"] and len(conflict["scene"]["surfaces"]) == 2
    # invalid scenes are refused, the file stays as it was
    bad = json.loads(json.dumps(new["scene"]))
    bad["surfaces"][1]["name"] = "a"
    assert request(server, "PUT", "/api/scene", {"rev": new["rev"], "scene": bad})[0] == 400
    bad = json.loads(json.dumps(new["scene"]))
    bad["surfaces"][0]["corners"] = [[0, 0]]
    assert request(server, "PUT", "/api/scene", {"rev": new["rev"], "scene": bad})[0] == 400
    assert request(server, "PUT", "/api/scene", b"{not json", {"Content-Type": "application/json"})[0] == 400
    assert Scene.load(server.path) == disk


def test_content_paths_must_stay_in_the_scene_dir(server):
    _, st = request(server, "GET", "/api/scene")
    for p in ("/etc/passwd.png", "../x.png", "media/../../x.png", "media/clip.mp4"):
        sc = json.loads(json.dumps(st["scene"]))
        sc["surfaces"][0]["content"] = {"kind": "image", "path": p}
        status, data = request(server, "PUT", "/api/scene", {"rev": st["rev"], "scene": sc})
        assert status == 400, p  # absolute / escaping / video file as image
    sc["surfaces"][0]["content"] = {"kind": "image", "path": "media/pic.png"}
    assert request(server, "PUT", "/api/scene", {"rev": st["rev"], "scene": sc})[0] == 200


def test_mesh_op(server):
    _, st = request(server, "GET", "/api/scene")
    status, new = request(server, "POST", "/api/mesh", {"rev": st["rev"], "name": "a", "rows": 3, "cols": 4})
    assert status == 200
    m = np.asarray(new["scene"]["surfaces"][0]["mesh"])
    assert m.shape == (3, 4, 2) and np.allclose(m[0, 0], [100, 100]) and np.allclose(m[-1, -1], [500, 400])
    status, new = request(server, "POST", "/api/mesh", {"rev": new["rev"], "name": "a", "rows": 2, "cols": 2})
    assert status == 200 and "mesh" not in new["scene"]["surfaces"][0]
    assert request(server, "POST", "/api/mesh", {"rev": new["rev"], "name": "zz", "rows": 3, "cols": 3})[0] == 404
    assert request(server, "POST", "/api/mesh", {"rev": new["rev"], "name": "a", "rows": 1, "cols": 3})[0] == 400


def test_upload_multipart_and_raw(server, tmp_path):
    img = np.zeros((40, 60, 3), np.uint8)
    img[:] = (10, 200, 30)
    png = cv2.imencode(".png", img)[1].tobytes()
    # a form with an extra text field, a file name that needs cleaning up
    body, h = multipart("file", "My Pic (1).PNG", png, extra={"note": "hello"})
    status, up = request(server, "POST", "/api/upload", body, h)
    assert status == 201 and up["kind"] == "image" and up["path"] == "media/My_Pic_1.png"
    saved = server.path.parent / up["path"]
    assert saved.read_bytes() == png
    # same name again: a new file, nothing overwritten
    status, up2 = request(server, "POST", "/api/upload", body, h)
    assert status == 201 and up2["path"] == "media/My_Pic_1-1.png"
    # raw body (curl --data-binary @clip.mp4 'http://.../api/upload?name=clip.mp4')
    payload = bytes(range(256)) * 300 + b"\r\n--x\r\n"
    status, up3 = request(server, "PUT", "/api/upload?name=clip.mp4", payload,
                          {"Content-Type": "application/octet-stream"})
    assert status == 201 and up3["kind"] == "video" and (server.path.parent / up3["path"]).read_bytes() == payload
    assert {m["path"] for m in up3["media"]} == {up["path"], up2["path"], up3["path"]}
    # use it: the scene references the upload, the renderer draws it
    _, st = request(server, "GET", "/api/scene")
    sc = st["scene"]
    sc["surfaces"][0]["content"] = {"kind": "image", "path": up["path"]}
    sc["surfaces"][0]["feather"] = 0
    assert request(server, "PUT", "/api/scene", {"rev": st["rev"], "scene": sc})[0] == 200
    frame = Renderer(server.path.parent).compose(Scene.load(server.path))
    assert tuple(frame[250, 300]) == (10, 200, 30)
    # refused: wrong type, too large, no leftovers of failed uploads
    body, h = multipart("file", "evil.sh", b"#!/bin/sh\n")
    assert request(server, "POST", "/api/upload", body, h)[0] == 415
    body, h = multipart("file", "big.mp4", b"x" * (2 << 20))
    assert request(server, "POST", "/api/upload", body, h)[0] == 413
    assert not [p for p in (server.path.parent / "media").iterdir() if p.name.startswith(".")]
    # delete: refused while used, allowed after
    assert request(server, "DELETE", "/api/media?path=" + up["path"])[0] == 409
    status, st = request(server, "DELETE", "/api/media?path=" + up2["path"])
    assert status == 200 and up2["path"] not in {m["path"] for m in st["media"]}
    assert request(server, "DELETE", "/api/media?path=../scene.json")[0] == 404


def test_multipart_split_across_reads(tmp_path):
    """The streaming parser must find boundaries that straddle its read chunks."""
    from io import BytesIO

    from h713map import web

    payload = (b"A" * (web.CHUNK - 3)) + b"\r\n--notit" + b"B" * (3 * web.CHUNK + 17)
    body, h = multipart("file", "x.mp4", payload, boundary="BOUNDARY123")
    out = BytesIO()
    fields = web.parse_multipart(BytesIO(body), len(body), b"BOUNDARY123", lambda name: out)
    assert out.getvalue() == payload and fields["files"] == ["x.mp4"]


def test_password(tmp_path):
    pwf = tmp_path / "pw"
    pwf.write_text("s3cret\n")
    assert load_password(str(pwf)) == "s3cret"
    assert load_password(None, {"H713_MAP_PASSWORD": "env"}) == "env"
    assert load_password(None, {}) is None
    Scene().save(tmp_path / "s.json")
    srv = make_server(tmp_path / "s.json", "127.0.0.1", 0, "s3cret")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        status, _, r = request(srv, "GET", "/api/scene", raw=True)
        assert status == 401 and "Basic" in r.getheader("WWW-Authenticate")
        bad = {"Authorization": "Basic " + base64.b64encode(b"x:wrong").decode()}
        assert request(srv, "GET", "/api/scene", headers=bad)[0] == 401
        good = {"Authorization": "Basic " + base64.b64encode(b"anyone:s3cret").decode()}
        assert request(srv, "GET", "/api/scene", headers=good)[0] == 200
    finally:
        srv.shutdown()
        srv.server_close()


def test_safe_filename():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("..\\x\\.hidden.PNG") == "hidden.png"
    assert safe_filename("ä ö.mp4") == "upload.mp4"
    assert safe_filename(".png") == "png"  # a dot file: no extension, no leading dot
    assert len(safe_filename("a" * 300 + ".mp4")) <= 96
