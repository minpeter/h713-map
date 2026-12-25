// h713-map scene editor: drag quad corners / mesh points of the surfaces on a picture of the
// 1920x1080 projector frame; every change is saved to the scene file, which `h713-map run`
// reloads, so the wall follows live. No external resources: works offline on the device's AP.
"use strict";

const $ = (id) => document.getElementById(id);
const canvas = $("canvas");
const ctx = canvas.getContext("2d");

let scene = null;   // the scene object as in scene.json
let rev = null;     // revision the server last confirmed
let media = [];     // [{path, kind, size}]
let sel = -1;       // selected surface index
let selPoint = null; // {r, c} selected control point of the selected surface
let drag = null;
let saving = false, pending = false, saveTimer = null, lastActivity = 0;
let demoMode = false;
let offline = false;

function createDemoScene() {
  return {
    width: 1920,
    height: 1080,
    background: "#0b0d12",
    blackout: false,
    surfaces: [
      {
        name: "wall-left",
        corners: [[180, 170], [880, 140], [910, 860], [160, 890]],
        content: { kind: "grid", color: "#ffffff", cells: 4, line: 0 },
        opacity: 1,
        feather: 2,
        enabled: true,
        test_pattern: true,
      },
      {
        name: "panel-right",
        corners: [[1040, 220], [1740, 260], [1700, 840], [1020, 820]],
        content: { kind: "color", color: "#2f6fed", cells: 4, line: 0 },
        opacity: 0.85,
        feather: 4,
        enabled: true,
        test_pattern: false,
      },
    ],
  };
}

function setEditorEnabled(enabled) {
  $("add").disabled = !enabled;
  $("blackout").disabled = !enabled;
  $("background").disabled = !enabled;
  $("step").disabled = !enabled;
  $("surface-select").disabled = !enabled || !scene || scene.surfaces.length === 0;
  document.querySelectorAll("#nudge button").forEach((b) => { b.disabled = !enabled; });
}

function showOffline(detail) {
  offline = true;
  demoMode = false;
  scene = null;
  rev = null;
  sel = -1;
  selPoint = null;
  $("stage").classList.add("is-offline");
  $("offline-card").hidden = false;
  $("demo-banner").hidden = true;
  $("props").hidden = true;
  $("offline-detail").textContent = detail;
  const ss = $("surface-select");
  ss.innerHTML = "";
  const opt = new Option("No surfaces (offline)", "", true, true);
  opt.disabled = true;
  ss.add(opt);
  $("point-info").textContent = "";
  setEditorEnabled(false);
  setStatus("offline", "warn");
}

function hideOffline() {
  offline = false;
  $("stage").classList.remove("is-offline");
  $("offline-card").hidden = true;
  $("demo-banner").hidden = !demoMode;
  setEditorEnabled(true);
}

function enterDemoMode() {
  demoMode = true;
  offline = false;
  hideOffline();
  apply({ scene: createDemoScene(), rev: "demo-local", media: [] });
  setStatus("demo mode (local)", "warn");
}

function buildLocalMesh(corners, rows, cols) {
  const [tl, tr, br, bl] = corners;
  const grid = [];
  for (let r = 0; r < rows; r++) {
    const v = rows === 1 ? 0 : r / (rows - 1);
    const row = [];
    for (let c = 0; c < cols; c++) {
      const u = cols === 1 ? 0 : c / (cols - 1);
      const topX = tl[0] + (tr[0] - tl[0]) * u;
      const topY = tl[1] + (tr[1] - tl[1]) * u;
      const botX = bl[0] + (br[0] - bl[0]) * u;
      const botY = bl[1] + (br[1] - bl[1]) * u;
      row.push([
        Math.round((topX + (botX - topX) * v) * 10) / 10,
        Math.round((topY + (botY - topY) * v) * 10) / 10,
      ]);
    }
    grid.push(row);
  }
  return grid;
}

// ---- server ---------------------------------------------------------------------------------
async function api(method, url, body) {
  const opt = { method, headers: {} };
  if (body !== undefined) {
    opt.headers["Content-Type"] = "application/json";
    opt.body = JSON.stringify(body);
  }
  const r = await fetch(url, opt);
  let data = null;
  try { data = await r.json(); } catch (e) { /* no JSON body */ }
  return { status: r.status, data };
}

function setStatus(text, cls) {
  const s = $("status");
  s.textContent = text;
  s.className = cls || "muted";
}

function errorText(data, status) {
  return (data && data.error) ? data.error : "error " + status;
}

function apply(state) {
  scene = state.scene;
  rev = state.rev;
  media = state.media || [];
  if (sel >= scene.surfaces.length) sel = scene.surfaces.length - 1;
  if (sel < 0 && scene.surfaces.length) sel = 0;
  selPoint = null;
  refreshAll();
}

async function load() {
  const retryBtn = $("offline-retry");
  if (retryBtn) retryBtn.disabled = true;
  setStatus("connecting…");
  try {
    const { status, data } = await api("GET", "api/scene");
    if (status !== 200 || !data || !data.scene) {
      const reason = status === 404
        ? "Endpoint api/scene returned 404 — static preview or projector backend is not running."
        : `Projector API returned ${errorText(data, status)}.`;
      showOffline(reason);
      return;
    }
    demoMode = false;
    hideOffline();
    apply(data);
    setStatus("ready", "ok");
  } catch (e) {
    showOffline("Cannot reach the projector API from this browser.");
  } finally {
    if (retryBtn) retryBtn.disabled = false;
  }
}

async function save() {
  if (!scene) return;
  if (demoMode) {
    setStatus("demo mode (local)", "warn");
    return;
  }
  if (saving) { pending = true; return; }
  saving = true;
  pending = false;
  setStatus("saving…");
  try {
    const { status, data } = await api("PUT", "api/scene", { rev, scene });
    if (status === 200) {
      rev = data.rev;
      media = data.media || media;
      setStatus("saved", "ok");
    } else if (status === 409) {
      pending = false;
      apply(data);
      setStatus("the scene was changed elsewhere - reloaded", "warn");
    } else {
      setStatus(errorText(data, status), "err");
    }
  } catch (e) {
    setStatus("not saved (connection?): " + e, "err");
  }
  saving = false;
  if (pending) save();
}

function saveSoon() {  // throttled while dragging: at most ~8 writes a second
  lastActivity = Date.now();
  if (!saveTimer) saveTimer = setTimeout(() => { saveTimer = null; save(); }, 120);
}

function saveNow() {
  lastActivity = Date.now();
  clearTimeout(saveTimer);
  saveTimer = null;
  save();
}

async function flush() {
  if (saveTimer) saveNow();
  while (saving || saveTimer) await new Promise((r) => setTimeout(r, 40));
}

// ---- geometry -------------------------------------------------------------------------------
function points(s) {  // rows x cols grid of [x, y]; a quad's corners by reference
  if (s.mesh) return s.mesh;
  const c = s.corners;
  return [[c[0], c[1]], [c[3], c[2]]];
}

function syncCorners(s) {
  if (!s.mesh) return;
  const m = s.mesh, R = m.length - 1, C = m[0].length - 1;
  s.corners = [m[0][0], m[0][C], m[R][C], m[R][0]].map((p) => [p[0], p[1]]);
}

function outline(s) {
  const m = points(s), R = m.length - 1, C = m[0].length - 1, out = [];
  for (let c = 0; c <= C; c++) out.push(m[0][c]);
  for (let r = 1; r <= R; r++) out.push(m[r][C]);
  for (let c = C - 1; c >= 0; c--) out.push(m[R][c]);
  for (let r = R - 1; r >= 1; r--) out.push(m[r][0]);
  return out;
}

function inside(p, poly) {
  let ins = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const a = poly[i], b = poly[j];
    if ((a[1] > p[1]) !== (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0]) ins = !ins;
  }
  return ins;
}

function cssScale() { return canvas.clientWidth / scene.width; }  // CSS px per projector px

function toScene(e) {
  const r = canvas.getBoundingClientRect(), k = cssScale();
  return [(e.clientX - r.left) / k, (e.clientY - r.top) / k];
}

function clampPoint(p) {
  p[0] = Math.min(Math.max(p[0], -scene.width / 2), scene.width * 1.5);
  p[1] = Math.min(Math.max(p[1], -scene.height / 2), scene.height * 1.5);
}

function moveSurface(s, dx, dy) {
  for (const row of points(s)) for (const p of row) { p[0] += dx; p[1] += dy; clampPoint(p); }
  syncCorners(s);
}

// ---- drawing --------------------------------------------------------------------------------
const KIND_FILL = { grid: "rgba(255,255,255,0.10)", image: "rgba(80,160,255,0.30)", video: "rgba(255,140,60,0.30)" };

function draw() {
  if (!scene) return;
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = w * scene.height / scene.width;
  if (!w) return;
  canvas.style.height = h + "px";
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const k = dpr * w / scene.width, px = scene.width / w;  // px: one CSS pixel in scene units
  ctx.setTransform(k, 0, 0, k, 0, 0);
  ctx.fillStyle = scene.blackout ? "#000" : scene.background;
  ctx.fillRect(0, 0, scene.width, scene.height);
  scene.surfaces.forEach((s, i) => {
    const o = outline(s), isSel = i === sel;
    ctx.beginPath();
    o.forEach((p, j) => (j ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
    ctx.closePath();
    ctx.globalAlpha = s.enabled ? Math.max(0.25, s.opacity) : 0.2;
    ctx.fillStyle = s.content.kind === "color" ? s.content.color : KIND_FILL[s.content.kind];
    ctx.fill();
    ctx.globalAlpha = 1;
    ctx.setLineDash(s.enabled ? [] : [8 * px, 6 * px]);
    ctx.lineWidth = (isSel ? 2.5 : 1.5) * px;
    ctx.strokeStyle = isSel ? "#ffcc00" : "#9aa0a6";
    ctx.stroke();
    ctx.setLineDash([]);
    const m = points(s);
    if (s.mesh || s.test_pattern) {  // inner mesh lines (test pattern: mark it with them too)
      ctx.lineWidth = 0.8 * px;
      ctx.strokeStyle = s.test_pattern ? "#7bd88f" : "rgba(255,255,255,0.45)";
      for (let r = 1; r < m.length - 1; r++) { ctx.beginPath(); m[r].forEach((p, j) => (j ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]))); ctx.stroke(); }
      for (let c = 1; c < m[0].length - 1; c++) { ctx.beginPath(); m.forEach((row, j) => (j ? ctx.lineTo(row[c][0], row[c][1]) : ctx.moveTo(row[c][0], row[c][1]))); ctx.stroke(); }
      if (s.test_pattern) {
        const c = s.corners;
        ctx.beginPath(); ctx.moveTo(c[0][0], c[0][1]); ctx.lineTo(c[2][0], c[2][1]);
        ctx.moveTo(c[1][0], c[1][1]); ctx.lineTo(c[3][0], c[3][1]); ctx.stroke();
      }
    }
    const cx = o.reduce((a, p) => a + p[0], 0) / o.length, cy = o.reduce((a, p) => a + p[1], 0) / o.length;
    ctx.font = `${13 * px}px system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.fillStyle = isSel ? "#ffcc00" : "#ddd";
    ctx.fillText(s.name, cx, cy);
    m.forEach((row, r) => row.forEach((p, c) => {
      const hot = isSel && selPoint && selPoint.r === r && selPoint.c === c;
      ctx.beginPath();
      ctx.arc(p[0], p[1], (hot ? 9 : isSel ? 7 : 4) * px, 0, 2 * Math.PI);
      ctx.fillStyle = hot ? "#ff5050" : isSel ? "#ffcc00" : "#9aa0a6";
      ctx.fill();
    }));
  });
  ctx.lineWidth = px;
  ctx.strokeStyle = "#555";
  ctx.strokeRect(0, 0, scene.width, scene.height);
  const s = scene.surfaces[sel];
  if (s && selPoint) {
    const p = points(s)[selPoint.r][selPoint.c];
    $("point-info").textContent = `point ${selPoint.r},${selPoint.c}: x ${p[0].toFixed(1)}  y ${p[1].toFixed(1)}`;
  } else {
    $("point-info").textContent = s ? "drag a point, or drag inside to move" : "";
  }
}

// ---- pointer (mouse and touch) ---------------------------------------------------------------
function findHandle(p) {
  const tol = 26 / cssScale();
  let best = null;
  const order = scene.surfaces.map((_, i) => i).filter((i) => i !== sel);
  if (sel >= 0) order.unshift(sel);  // the selected surface wins ties
  for (const i of order) {
    points(scene.surfaces[i]).forEach((row, r) => row.forEach((q, c) => {
      const d = Math.hypot(q[0] - p[0], q[1] - p[1]);
      if (d <= tol && (!best || d < best.d - 1e-9)) best = { i, r, c, d };
    }));
    if (best && i === sel) break;
  }
  return best;
}

canvas.addEventListener("pointerdown", (e) => {
  if (!scene) return;
  const p = toScene(e), hit = findHandle(p);
  if (hit) {
    sel = hit.i; selPoint = { r: hit.r, c: hit.c };
    const q = points(scene.surfaces[sel])[hit.r][hit.c];
    drag = { type: "point", off: [q[0] - p[0], q[1] - p[1]] };
  } else {
    let found = -1;
    for (let i = scene.surfaces.length - 1; i >= 0; i--) if (inside(p, outline(scene.surfaces[i]))) { found = i; break; }
    selPoint = null;
    if (found >= 0) { sel = found; drag = { type: "move", last: p }; } else drag = null;
  }
  if (drag) canvas.setPointerCapture(e.pointerId);
  refreshAll();
  e.preventDefault();
});

canvas.addEventListener("pointermove", (e) => {
  if (!drag) return;
  const s = scene.surfaces[sel], p = toScene(e);
  if (drag.type === "point") {
    const q = points(s)[selPoint.r][selPoint.c];
    q[0] = p[0] + drag.off[0]; q[1] = p[1] + drag.off[1];
    clampPoint(q);
    syncCorners(s);
  } else {
    moveSurface(s, p[0] - drag.last[0], p[1] - drag.last[1]);
    drag.last = p;
  }
  draw();
  saveSoon();
  e.preventDefault();
});

function endDrag() { if (drag) { drag = null; saveNow(); } }
canvas.addEventListener("pointerup", endDrag);
canvas.addEventListener("pointercancel", endDrag);

function nudge(dx, dy) {
  const s = scene && scene.surfaces[sel];
  if (!s) return;
  const step = parseFloat($("step").value);
  if (selPoint) {
    const q = points(s)[selPoint.r][selPoint.c];
    q[0] += dx * step; q[1] += dy * step;
    clampPoint(q);
    syncCorners(s);
  } else {
    moveSurface(s, dx * step, dy * step);
  }
  draw();
  saveSoon();
}

document.querySelectorAll("#nudge button").forEach((b) =>
  b.addEventListener("click", () => nudge(+b.dataset.dx, +b.dataset.dy)));

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
  const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if (d) { nudge(d[0], d[1]); e.preventDefault(); }
  if (e.key === "Escape") { selPoint = null; draw(); }
});

// ---- panels ---------------------------------------------------------------------------------
function uniqueName(base) {
  const names = new Set(scene.surfaces.map((s) => s.name));
  if (!names.has(base)) return base;
  for (let n = 2; ; n++) if (!names.has(`${base}-${n}`)) return `${base}-${n}`;
}

function refreshAll() {
  if (!scene) return;
  $("blackout").classList.toggle("on", !!scene.blackout);
  $("blackout").textContent = scene.blackout ? "Blackout ON" : "Blackout";
  $("background").value = scene.background;
  const ss = $("surface-select");
  ss.innerHTML = "";
  if (scene.surfaces.length === 0) {
    const opt = new Option("No surfaces", "", true, true);
    opt.disabled = true;
    ss.add(opt);
    ss.disabled = true;
  } else {
    ss.disabled = false;
    scene.surfaces.forEach((s, i) => ss.add(new Option(`${i + 1}. ${s.name}`, String(i), false, i === sel)));
  }
  refreshProps();
  draw();
}

function refreshProps() {
  const s = scene.surfaces[sel];
  $("props").hidden = !s;
  if (!s) return;
  const c = s.content;
  $("p-name").value = s.name;
  $("p-enabled").checked = s.enabled;
  $("p-test").checked = s.test_pattern;
  $("p-kind").value = c.kind;
  $("p-color").value = c.color;
  $("p-cells").value = c.cells;
  $("p-opacity").value = s.opacity;
  $("p-feather").value = s.feather;
  const m = points(s);
  $("p-rows").value = m.length;
  $("p-cols").value = m[0].length;
  $("w-color").hidden = !(c.kind === "color" || c.kind === "grid");
  $("w-cells").hidden = c.kind !== "grid";
  const isMedia = c.kind === "image" || c.kind === "video";
  $("w-media").hidden = !isMedia;
  const ms = $("p-media");
  ms.innerHTML = "";
  if (isMedia) {
    const list = media.filter((f) => f.kind === c.kind).map((f) => f.path);
    if (c.path && !list.includes(c.path)) list.unshift(c.path);
    list.forEach((p) => ms.add(new Option(p, p, false, p === c.path)));
  }
}

function current() { return scene && scene.surfaces[sel]; }

$("offline-retry").addEventListener("click", () => load());
$("offline-demo").addEventListener("click", () => enterDemoMode());
$("demo-reconnect").addEventListener("click", () => load());

$("surface-select").addEventListener("change", (e) => { sel = +e.target.value; selPoint = null; refreshAll(); });

$("add").addEventListener("click", () => {
  if (!scene) return;
  const W = scene.width, H = scene.height;
  scene.surfaces.push({
    name: uniqueName("surface"),
    corners: [[W / 3, H / 3], [2 * W / 3, H / 3], [2 * W / 3, 2 * H / 3], [W / 3, 2 * H / 3]],
    content: { kind: "grid", color: "#ffffff", cells: 4, line: 0 },
    opacity: 1, feather: 2, enabled: true, test_pattern: false,
  });
  sel = scene.surfaces.length - 1;
  selPoint = null;
  refreshAll();
  saveNow();
});

$("blackout").addEventListener("click", () => { if (!scene) return; scene.blackout = !scene.blackout; refreshAll(); saveNow(); });
$("background").addEventListener("change", (e) => { if (!scene) return; scene.background = e.target.value; refreshAll(); saveNow(); });

$("p-name").addEventListener("change", (e) => {
  const s = current();
  if (!s) return;
  const v = e.target.value.trim();
  if (!v || scene.surfaces.some((o) => o !== s && o.name === v)) {
    setStatus("names must be unique and not empty", "warn");
    e.target.value = s.name;
    return;
  }
  s.name = v;
  refreshAll();
  saveNow();
});
$("p-enabled").addEventListener("change", (e) => { if (!current()) return; current().enabled = e.target.checked; refreshAll(); saveNow(); });
$("p-test").addEventListener("change", (e) => { if (!current()) return; current().test_pattern = e.target.checked; refreshAll(); saveNow(); });

$("p-kind").addEventListener("change", (e) => {
  const s = current();
  if (!s) return;
  const kind = e.target.value;
  if (kind === "image" || kind === "video") {
    const f = media.find((m) => m.kind === kind);
    if (!f) {
      setStatus(`upload a${kind === "image" ? "n image" : " video"} first (the upload field below)`, "warn");
      $("w-upload").hidden = false;
      e.target.value = s.content.kind;
      return;
    }
    s.content = { ...s.content, kind, path: f.path };
  } else {
    s.content = { ...s.content, kind };
    delete s.content.path;
  }
  refreshAll();
  saveNow();
});
$("p-color").addEventListener("change", (e) => { if (!current()) return; current().content.color = e.target.value; refreshAll(); saveNow(); });
$("p-cells").addEventListener("change", (e) => {
  if (!current()) return;
  const v = Math.max(1, Math.min(64, parseInt(e.target.value, 10) || 4));
  current().content.cells = v;
  refreshAll();
  saveNow();
});
$("p-media").addEventListener("change", (e) => { if (!current()) return; current().content.path = e.target.value; saveNow(); });
$("p-opacity").addEventListener("input", (e) => { if (!current()) return; current().opacity = +e.target.value; draw(); saveSoon(); });
$("p-feather").addEventListener("change", (e) => {
  if (!current()) return;
  current().feather = Math.max(0, Math.min(200, +e.target.value || 0));
  refreshAll();
  saveNow();
});

$("p-file").addEventListener("change", (e) => {
  if (demoMode) {
    e.target.value = "";
    setStatus("media uploads require a live projector connection", "warn");
    return;
  }
  const file = e.target.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file, file.name);
  const xhr = new XMLHttpRequest();
  const prog = $("p-progress");
  prog.hidden = false;
  prog.value = 0;
  xhr.upload.onprogress = (ev) => { if (ev.lengthComputable) prog.value = ev.loaded / ev.total; };
  xhr.onload = async () => {
    prog.hidden = true;
    e.target.value = "";
    let data = null;
    try { data = JSON.parse(xhr.responseText); } catch (err) { /* not JSON */ }
    if (xhr.status !== 201) return setStatus(errorText(data, xhr.status), "err");
    media = data.media;
    const s = current();
    if (s) {
      await flush();
      s.content = { ...s.content, kind: data.kind, path: data.path };
      refreshAll();
      saveNow();
    }
    setStatus(`uploaded ${data.path}`, "ok");
  };
  xhr.onerror = () => { prog.hidden = true; setStatus("upload failed", "err"); };
  xhr.open("POST", "api/upload");
  xhr.send(fd);
  setStatus(`uploading ${file.name}…`);
});

$("p-mesh").addEventListener("click", async () => {
  const s = current();
  if (!s) return;
  const rows = Math.max(2, Math.min(32, parseInt($("p-rows").value, 10) || 2));
  const cols = Math.max(2, Math.min(32, parseInt($("p-cols").value, 10) || 2));
  if (demoMode) {
    if (rows === 2 && cols === 2) {
      delete s.mesh;
    } else {
      s.mesh = buildLocalMesh(s.corners, rows, cols);
    }
    selPoint = null;
    refreshAll();
    setStatus(`${s.name}: ${rows} × ${cols} (demo)`, "warn");
    return;
  }
  await flush();
  const { status, data } = await api("POST", "api/mesh", { rev, name: s.name, rows, cols });
  if (status === 200 || status === 409) {
    apply(data);
    setStatus(status === 200 ? `${s.name}: ${rows} × ${cols}` : "the scene was changed elsewhere - reloaded", status === 200 ? "ok" : "warn");
  } else {
    setStatus(errorText(data, status), "err");
  }
});

function reorder(delta) {
  const j = sel + delta;
  if (sel < 0 || j < 0 || j >= scene.surfaces.length) return;
  const a = scene.surfaces;
  [a[sel], a[j]] = [a[j], a[sel]];
  sel = j;
  refreshAll();
  saveNow();
}
$("p-up").addEventListener("click", () => reorder(1));
$("p-down").addEventListener("click", () => reorder(-1));

$("p-delete").addEventListener("click", () => {
  const s = current();
  if (!s || !confirm(`Delete surface "${s.name}"?`)) return;
  scene.surfaces.splice(sel, 1);
  sel = Math.min(sel, scene.surfaces.length - 1);
  selPoint = null;
  refreshAll();
  saveNow();
});

window.addEventListener("resize", draw);

// pick up edits made elsewhere (another phone, the command line) while idle
setInterval(async () => {
  if (demoMode || offline || drag || saving || saveTimer || Date.now() - lastActivity < 3000) return;
  try {
    const { status, data } = await api("GET", "api/scene");
    if (status === 200 && data && data.rev !== rev && !drag && !saving && !saveTimer) {
      const keepSel = sel;
      apply(data);
      sel = Math.min(keepSel, scene.surfaces.length - 1);
      refreshAll();
    }
  } catch (e) { /* offline for a moment */ }
}, 4000);

if (new URLSearchParams(window.location.search).get("demo") === "1") {
  enterDemoMode();
} else {
  load();
}
