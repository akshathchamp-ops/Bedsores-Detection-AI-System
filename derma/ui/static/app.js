"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/(\d) deg\b/g, "$1°").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

const POSTURE_NAMES = {
  "supine": "On the back", "prone": "On the front", "left lateral": "Left side",
  "right lateral": "Right side", "sitting": "Sitting up", "unknown": "No patient detected",
};
const pname = (p) => POSTURE_NAMES[p] || p;
const nextName = (p) => (p === "left lateral" || p === "right lateral") ? `${pname(p)}, 30° tilt` : pname(p);
const KIND = { posture: "Position", scan: "Wound", alert: "Alert", wound_site: "Site", touch: "Touch", session: "Session", settings: "Settings", animal: "Animal", mat: "Mat" };
const TISSUE = [["granulation", "#C2413B"], ["slough", "#E3B341"], ["necrotic", "#2B2B2B"], ["epithelial", "#E9A6B5"], ["other", "#CFCFC9"]];
// animal joints (AP-10K): see derma/patient/animal_pose.py. ANIMAL_BONY: joints where pressure sores form
const ANIMAL_BONES = [[0, 1], [0, 2], [1, 2], [2, 3], [3, 4], [3, 5], [5, 6], [6, 7], [3, 8], [8, 9], [9, 10], [4, 11], [11, 12], [12, 13], [4, 14], [14, 15], [15, 16]];
const ANIMAL_BONY = new Set([5, 6, 8, 9, 11, 12, 14, 15]), JOINT_MIN = 0.4;
const SKELETON = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [27, 29], [28, 30], [29, 31], [30, 32]];
// thin lines between the other tracked points: face, hands, feet
const FINE = [[0, 1], [1, 2], [2, 3], [3, 7], [0, 4], [4, 5], [5, 6], [6, 8], [9, 10],
  [15, 17], [15, 19], [15, 21], [17, 19], [16, 18], [16, 20], [16, 22], [18, 20], [27, 31], [28, 32]];
// smoothed landmarks: the AI sends a pose 15-30 times a second, the screen draws at 60
let SL = null, SLseen = 0;
function smoothPose(dt, now) {
  const lm = S && S.landmarks;
  if (!lm || lm.length < 33) { if (SL && now - SLseen > 400) SL = null; return; }
  SLseen = now;
  if (!SL || SL.length !== lm.length) { SL = lm.map((p) => [p[0], p[1], p[2]]); return; }
  const a = 1 - Math.exp(-dt / 0.045);
  for (let i = 0; i < lm.length; i++) {
    const s = SL[i], p = lm[i];
    if (Math.abs(p[0] - s[0]) > 0.15 || Math.abs(p[1] - s[1]) > 0.15) { s[0] = p[0]; s[1] = p[1]; }   // a jump: no sliding
    else { s[0] += (p[0] - s[0]) * a; s[1] += (p[1] - s[1]) * a; }
    s[2] += (p[2] - s[2]) * a;
  }
}
// all the points drawn on the person: the 33 the pose model tracks, plus points worked out between them
function bodyPoints(lm) {
  const out = [], ok = (i) => lm[i][2] >= 0.5;
  const mid = (a, b, t = 0.5) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, Math.min(a[2], b[2])];
  for (let i = 0; i < 33; i++) if (ok(i)) out.push([lm[i][0], lm[i][1], i <= 10 || i >= 17 && i <= 22 || i >= 29 ? 1 : 0]);
  for (const [a, b] of SKELETON) if (ok(a) && ok(b)) { const m = mid(lm[a], lm[b]); out.push([m[0], m[1], 2]); }
  if (ok(11) && ok(12) && ok(23) && ok(24)) {
    const neck = mid(lm[11], lm[12]), pelvis = mid(lm[23], lm[24]);
    for (const t of [0.25, 0.5, 0.75]) { const m = mid(neck, pelvis, t); out.push([m[0], m[1], 3]); }
    if (ok(0)) { const m = mid(neck, lm[0]); out.push([m[0], m[1], 3]); }
  }
  if (ok(7) && ok(8)) {
    const head = mid(lm[7], lm[8]); out.push([head[0], head[1], 2]);
    out.push([head[0], head[1] - Math.hypot(lm[7][0] - lm[8][0], lm[7][1] - lm[8][1]) * 0.75, 2]);   // top of the head
  }
  return out;
}
// the 21 points of a hand: thumb, fingers, palm
const HAND = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [9, 10], [10, 11], [11, 12],
  [13, 14], [14, 15], [15, 16], [0, 17], [17, 18], [18, 19], [19, 20], [5, 9], [9, 13], [13, 17]];
const RISK = (r) => r >= 1 ? "#DC2626" : r >= 0.6 ? "#D97706" : "#16A34A";
const riskClass = (r) => r >= 1 ? "bad" : r >= 0.6 ? "warn" : "ok";

let S = null;            // latest state
let sseOk = false;
let synced = false;      // toggles sent to the server since this connection opened

/* ---------- edition (bedside, or camera-only Open Wound Detection) and easy / detailed view ---------- */
const EDITION = document.documentElement.dataset.edition || "bedside";
const WOUND = EDITION === "wound";
const START_TEXT = WOUND ? "Starting Open Wound Detection" : "Starting Derma";
if (WOUND) {
  document.title = "Open Wound Detection";
  setText($("brand-name"), "Open Wound Detection");
  setText($("brand-sub"), "Camera only");
  setText($("nurse-sub"), 'Need help? Press here, say "help", or wave at the camera');
}
setText($("vp-start"), START_TEXT);
let viewMode = localStorage.getItem("view") || "simple";
function setView(v) {
  viewMode = v === "detailed" ? "detailed" : "simple";
  localStorage.setItem("view", viewMode);
  document.body.classList.toggle("simple", viewMode === "simple");
  for (const b of $("view-mode").children) b.classList.toggle("on", b.dataset.v === viewMode);
}
$("view-mode").onclick = (e) => { const b = e.target.closest("button[data-v]"); if (b) setView(b.dataset.v); };
setView(viewMode);

// dark mode: colours are in app.css (html.dark); INK is the ink of the drawings on the panels
let dark = document.documentElement.classList.contains("dark");
const INK = (a) => dark ? `rgba(240,241,243,${a})` : `rgba(17,17,17,${a})`;
function setTheme(on) {
  dark = on; localStorage.setItem("theme", on ? "dark" : "light");
  document.documentElement.classList.toggle("dark", on);
  $("btn-theme").title = on ? "Light mode (D)" : "Dark mode (D)"; $("btn-theme").setAttribute("aria-label", on ? "Light mode" : "Dark mode");
  if (S && S.mat) drawSpark();
}
$("btn-theme").onclick = () => setTheme(!dark);
if (dark) setTheme(true);                         // the button says "Light mode"

const GUIDE = WOUND ? {
  title: "How Open Wound Detection works",
  steps: [["Point the camera at the wound", "Good light, about 30 cm away. Only a camera is needed."],
    ["Press Check wound", "It outlines the wound and tells you what kind it is, how big, and the stage of a bedsore."],
    ["Check again every day", "It keeps each check and shows whether the wound is getting smaller."]],
  extra: "No mouse? Point one finger at the camera and hold it on a button. Derma helps you look; it is not a doctor.",
} : {
  title: "How Derma works",
  steps: [["Point the camera at the bed", "Derma finds the patient and shows how they are lying and when to turn them."],
    ["Turn the patient when it says", "Then press Patient turned. The pressure mat shows where the body presses."],
    ['Need the nurse? Press the red button, say "help", or wave', 'Say "stop" or wave both hands to stop the alarm.']],
  extra: "No mouse? Point one finger at the camera and hold it on a button. Everything else is under Settings.",
};
setText($("guide-title"), GUIDE.title);
setHTML($("guide-steps"), GUIDE.steps.map(([b, t], i) => `<li class="${!WOUND && i === 2 ? "red" : ""}"><span class="n">${i + 1}</span><div><b>${esc(b)}</b><span>${esc(t)}</span></div></li>`).join(""));
setText($("guide-extra"), GUIDE.extra);
function setGuide(on) {
  $("guide").hidden = !on;
  if (!on) localStorage.setItem("guide-seen-" + EDITION, "1");
}
$("btn-help").onclick = () => setGuide(true);
$("btn-guide-ok").onclick = () => setGuide(false);
$("guide").onclick = (e) => { if (e.target === $("guide")) setGuide(false); };
if (!localStorage.getItem("guide-seen-" + EDITION)) setGuide(true);

/* ---------- formatting ---------- */
function hms(min) {
  if (min == null) return "--";
  const s = Math.max(0, Math.round(min * 60));
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), x = s % 60;
  return `${h}:${String(m).padStart(2, "0")}:${String(x).padStart(2, "0")}`;
}
function mins(min) {
  if (min == null) return "--";
  const m = Math.round(Math.abs(min));
  return m >= 60 ? `${Math.floor(m / 60)} h ${m % 60} min` : `${m} min`;
}
function clock(t) {
  const d = new Date(t * 1000);
  return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", hour12: false });
}
const num = (v, d = 1) => v == null ? "--" : Number(v).toFixed(d);
function setHTML(el, html) { if (el._h !== html) { el.innerHTML = html; el._h = html; } }
function setText(el, t) { if (el.textContent !== t) el.textContent = t; }
function chip(el, cls, text, title) {
  const c = "chip " + cls;
  if (el.className !== c) el.className = c;
  setText(el.querySelector("span"), text);
  el.title = title || text;
}
function bbox(pts) {
  let x1 = Infinity, y1 = Infinity, x2 = -Infinity, y2 = -Infinity;
  for (const p of pts) { x1 = Math.min(x1, p[0]); y1 = Math.min(y1, p[1]); x2 = Math.max(x2, p[0]); y2 = Math.max(y2, p[1]); }
  return [x1, y1, x2, y2];
}
function iou(a, b) {
  const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy;
  return u > 0 ? (ix * iy) / u : 0;
}

/* ---------- actions ---------- */
async function act(action, extra = {}) {
  try {
    await fetch("/api/action", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action, ...extra }) });
  } catch (e) { /* the state stream will show the connection error */ }
}
$("btn-scan").onclick = () => act("scan");
$("btn-scan-big").onclick = () => act("scan");
$("btn-turn").onclick = () => act("turn");
$("btn-pause").onclick = () => act("pause", { value: !(S && S.camera && S.camera.paused) });
$("btn-present").onclick = () => togglePresent();
$("btn-settings").onclick = () => setDrawer($("drawer").hidden);
$("btn-close-settings").onclick = () => setDrawer(false);
$("scrim").onclick = () => setDrawer(false);
let zeroAsk = 0;                                 // zeroing with someone on the mat spoils the readings: ask once
$("btn-mat-zero").onclick = () => {
  const m = (S && S.mat) || {}, b = $("btn-mat-zero");
  const busy = m.mode === "load" ? m.sensor && m.sensor.in_bed : (m.peak || 0) >= 0.35;
  clearTimeout(zeroAsk);
  if (busy && !b.classList.contains("ask")) {
    b.classList.add("ask"); setText(b, "Is the bed empty? Press again");
    zeroAsk = setTimeout(() => { b.classList.remove("ask"); setText(b, "Zero"); }, 5000);
    return;
  }
  b.classList.remove("ask"); setText(b, "Zero"); act("mat_zero");
};
$("btn-nurse").onclick = () => callNurse("button");
let padSet = 0;
$("l-pad").onchange = (e) => { padSet = performance.now(); act("pad_call", { value: e.target.checked }); };
$("btn-nurse-stop").onclick = () => stopNurse("button");
function setDrawer(on) { $("drawer").hidden = !on; $("scrim").hidden = !on; }
$("btn-site").onclick = () => { const v = $("in-site").value; if (v) act("add_site", { site: v }); };
$("in-turn").onchange = (e) => act("settings", { turn_minutes: Number(e.target.value) });
$("in-scale").onchange = (e) => act("settings", { px_per_cm: e.target.value === "" ? null : Number(e.target.value) });
$("sites").onclick = (e) => { const b = e.target.closest("button[data-site]"); if (b) act("remove_site", { site: b.dataset.site }); };
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-act]");
  if (b) act(b.dataset.act);
  if (!e.target.closest(".cam-pick")) closeMenu();
});

/* ---------- toggles and keys ---------- */
const TOGGLES = { f: "l-follow", k: "l-skeleton", j: "l-handpts", z: "l-zones", w: "l-wound", l: "l-labels", m: "l-mirror", a: "l-animals", g: "l-guard-on", h: "l-hands" };
const ON_CHANGE = {
  "l-guard-on": (on) => { act("guard", { value: on }); adapt.reset(); layoutMarkers(); },
  "l-hands": (on) => act("hands", { value: on }),
};
for (const id of [...Object.values(TOGGLES), "l-wave"]) {
  const el = $(id);
  const saved = localStorage.getItem(id);
  if (saved !== null) el.checked = saved === "1";
  el.onchange = () => { localStorage.setItem(id, el.checked ? "1" : "0"); if (ON_CHANGE[id]) ON_CHANGE[id](el.checked); };
}
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input[type=number], input[type=text], select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "escape") { closeMenu(); setDrawer(false); setGuide(false); return; }
  if (k === "?") { setGuide($("guide").hidden); return; }
  if (k === "s") act("scan");
  else if (k === "n") callNurse("key");
  else if (k === "d") setTheme(!dark);
  else if (k === "o") setDrawer($("drawer").hidden);
  else if (k === "t" && !WOUND) act("turn");
  else if (k === "p") togglePresent();
  else if (k === "c") nextCamera();
  else if (k === " ") { e.preventDefault(); $("btn-pause").click(); }
  else if (TOGGLES[k]) {
    const el = $(TOGGLES[k]), hid = el.closest("[hidden]");
    if ((hid && hid !== $("drawer")) || (WOUND && el.closest(".bedside-only"))) return;   // not available here
    el.checked = !el.checked; el.onchange();
  }
});

/* ---------- full screen: the whole app fills the screen ---------- */
const isFs = () => !!(document.fullscreenElement || document.webkitFullscreenElement);
function togglePresent() {
  const d = document;
  if (!isFs()) {
    const el = d.documentElement, req = el.requestFullscreen || el.webkitRequestFullscreen;
    if (req) { const r = req.call(el); if (r && r.catch) r.catch(() => {}); }
  } else (d.exitFullscreen || d.webkitExitFullscreen).call(d);
}
function onFullscreen() {
  document.body.classList.toggle("present", isFs());
  setText($("btn-present").firstChild, isFs() ? "Exit full screen " : "Full screen ");
  requestAnimationFrame(layoutMarkers);
}
document.addEventListener("fullscreenchange", onFullscreen);
document.addEventListener("webkitfullscreenchange", onFullscreen);
let idleTimer = 0;
document.addEventListener("mousemove", () => {
  document.body.classList.remove("idle");
  clearTimeout(idleTimer);
  idleTimer = setTimeout(() => document.body.classList.add("idle"), 2500);
});

/* ---------- camera picker ---------- */
const camMenu = $("cam-menu");
function closeMenu() { camMenu.hidden = true; }
$("btn-cam").onclick = (e) => {
  e.stopPropagation();
  camMenu.hidden = !camMenu.hidden;
  if (!camMenu.hidden) { act("refresh_cameras"); camMenu._h = null; renderCams(); }
};
camMenu.onclick = (e) => {
  e.stopPropagation();
  const b = e.target.closest("[data-cam]");
  if (b) { act("camera", { id: b.dataset.cam }); adapt.reset(); closeMenu(); }
  else if (e.target.closest("[data-refresh]")) act("refresh_cameras");
};
const camItems = () => (S && S.cameras && S.cameras.items) || [];
function nextCamera() {
  const items = camItems();
  if (items.length < 2) { act("refresh_cameras"); return; }
  const i = items.findIndex((c) => c.id === S.cameras.current);
  act("camera", { id: items[(i + 1) % items.length].id });
  adapt.reset();
}
function renderCams() {
  const c = (S && S.cameras) || {}, items = c.items || [];
  setText($("cam-name"), (S && S.camera && S.camera.source) || "Camera");
  if (camMenu.hidden) return;
  let html = items.map((x) => `<button class="cam-item ${x.id === c.current ? "on" : ""}" data-cam="${esc(x.id)}">
      <span>${esc(x.label)}</span><span class="faint">${x.id === c.current ? "in use" : esc(x.size || "")}</span></button>`).join("");
  if (!items.length) html = `<div class="hint">No cameras found yet.</div>`;
  const names = (c.names || []).length ? `<div><b>This Mac has:</b> ${esc(c.names.join(", "))}</div>` : "";
  html += `<div class="hint">${names}${c.busy ? "Looking for cameras..." : `<button class="btn small ghost" data-refresh>Look for cameras again</button>`}</div>`;
  setHTML(camMenu, html);
}

/* ---------- view: follow zoom, drawn every animation frame ---------- */
const video = $("video"), canvas = $("overlay"), vp = $("viewport");
const view = { z: 1, fx: 0.5, fy: 0.5, tz: 1, tfx: 0.5, tfy: 0.5, seen: 0, box: null, sbox: null };

function imageRect() {
  const W = vp.clientWidth, H = vp.clientHeight;
  const iw = (S && S.frame && S.frame.w) || video.naturalWidth || 16, ih = (S && S.frame && S.frame.h) || video.naturalHeight || 9;
  const s = Math.min(W / iw, H / ih);
  return { x: (W - iw * s) / 2, y: (H - ih * s) / 2, w: iw * s, h: ih * s };
}

function mainPerson() {
  // the person to follow: the pose model's outline first, the YOLO person outline as a backup
  if (!S) return null;
  if (S.outline && S.outline.length > 2) return bbox(S.outline);
  const real = (S.people || []).filter((p) => !p.reflection);
  if (real.length) return real[0].box;
  const pts = (S.landmarks || []).filter((p) => p[2] >= 0.5);
  return pts.length >= 4 ? bbox(pts) : null;
}

function updateFollow() {
  const now = performance.now(), follow = $("l-follow").checked;
  const box = follow ? mainPerson() : null;
  view.box = box;
  if (box) {
    view.seen = now;
    const r = imageRect(), W = vp.clientWidth, H = vp.clientHeight;
    const bw = Math.max(0.04, box[2] - box[0]), bh = Math.max(0.04, box[3] - box[1]);
    const maxZ = S.frame && S.frame.w >= 1800 ? 3 : 2.4;
    const z = clamp(Math.min((0.6 * W) / (bw * r.w), (0.8 * H) / (bh * r.h)), 1, maxZ);
    if (Math.abs(z - view.tz) > 0.06) view.tz = z;
    view.tfx = (box[0] + box[2]) / 2;
    view.tfy = (box[1] + box[3]) / 2 - 0.03 * bh;
  } else if (!follow || now - view.seen > 2500) {
    view.tz = 1; view.tfx = 0.5; view.tfy = 0.5;
  }
}

function viewXform() {
  const W = vp.clientWidth, H = vp.clientHeight, r = imageRect(), z = view.z, mirror = $("l-mirror").checked;
  const fx = mirror ? 1 - view.fx : view.fx;
  let tx = W / 2 - z * (r.x + fx * r.w), ty = H / 2 - z * (r.y + view.fy * r.h);
  const zw = z * r.w, zh = z * r.h;
  if (zw >= W) tx = clamp(tx, W - z * (r.x + r.w), -z * r.x); else tx = (W - zw) / 2 - z * r.x;
  if (zh >= H) ty = clamp(ty, H - z * (r.y + r.h), -z * r.y); else ty = (H - zh) / 2 - z * r.y;
  return { W, H, r, z, mirror, tx, ty };
}

let lastT = performance.now(), lastImg = "";
function tick(now) {
  const dt = Math.min(0.1, Math.max(0, (now - lastT) / 1000));
  lastT = now;
  const a = 1 - Math.exp(-dt / 0.45), az = 1 - Math.exp(-dt / 0.6), ab = 1 - Math.exp(-dt / 0.12);
  view.fx += (view.tfx - view.fx) * a;
  view.fy += (view.tfy - view.fy) * a;
  view.z += (view.tz - view.z) * az;
  if (view.box) {
    if (!view.sbox) view.sbox = view.box.slice();
    for (let i = 0; i < 4; i++) view.sbox[i] += (view.box[i] - view.sbox[i]) * ab;
  } else view.sbox = null;
  smoothPose(dt, now);
  const X = viewXform();
  const css = `${(X.tx + X.z * X.r.x).toFixed(2)},${(X.ty + X.z * X.r.y).toFixed(2)},${(X.z * X.r.w).toFixed(2)},${(X.z * X.r.h).toFixed(2)},${X.mirror}`;
  if (css !== lastImg) {
    const [l, t, w, h] = css.split(",");
    Object.assign(video.style, { left: l + "px", top: t + "px", width: w + "px", height: h + "px", right: "auto", bottom: "auto",
      transform: X.mirror ? "scaleX(-1)" : "" });
    lastImg = css;
  }
  const zoomed = X.z > 1.04;
  $("vp-zoom").hidden = !zoomed;
  if (zoomed) setText($("vp-zoom"), `Following · ${X.z.toFixed(1)}×`);
  draw(X);
  drawMat(dt);
  drawWave(now);
  stepHand(now, dt);
  requestAnimationFrame(tick);
}

function draw(X) {
  const dpr = window.devicePixelRatio || 1, { W, H } = X;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) { canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr); }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  if (!S || !S.frame) return;
  const { r, z, tx, ty, mirror } = X;
  const P = (x, y) => [tx + z * (r.x + (mirror ? 1 - x : x) * r.w), ty + z * (r.y + y * r.h)];
  const path = (pts) => { g.beginPath(); pts.forEach(([x, y], i) => { const [a, b] = P(x, y); i ? g.lineTo(a, b) : g.moveTo(a, b); }); g.closePath(); };
  const labels = $("l-labels").checked;
  g.lineJoin = "round";

  // the screen showing this page: blacked out in the video so the picture doesn't repeat forever
  const sc = S.screen || {};
  if (sc.active && sc.quad) {
    path(sc.quad);
    g.fillStyle = "rgba(37,99,235,.07)"; g.fill();
    g.setLineDash([7, 6]); g.strokeStyle = "rgba(147,180,255,.85)"; g.lineWidth = 1.5; g.stroke(); g.setLineDash([]);
    const pts = sc.quad.map(([x, y]) => P(x, y)), tl = pts.reduce((m, p) => p[0] + p[1] < m[0] + m[1] ? p : m);
    tagAt(g, clamp(tl[0] + 8, 4, W - 240), clamp(tl[1] + 8, 4, H - 24), "This screen · hidden from the video", "rgba(17,17,17,.78)");
  }

  // people: pose outline first; YOLO outlines for anyone the pose model missed
  const outline = S.outline && S.outline.length > 2 ? S.outline : null;
  const ob = outline ? bbox(outline) : null;
  let mainDone = false;
  const stroke = (main) => {
    if (main) {
      g.save(); g.shadowColor = "rgba(37,99,235,.6)"; g.shadowBlur = 16;
      g.strokeStyle = "rgba(255,255,255,.92)"; g.lineWidth = 4; g.stroke(); g.restore();
      g.strokeStyle = "#2563EB"; g.lineWidth = 2; g.stroke();
    } else {
      g.strokeStyle = "rgba(255,255,255,.7)"; g.lineWidth = 3; g.stroke();
      g.strokeStyle = "rgba(96,165,250,.95)"; g.lineWidth = 1.5; g.stroke();
    }
  };
  if (outline) { path(outline); stroke(true); mainDone = true; }
  for (const p of (S.people || [])) {
    if (p.reflection || (ob && iou(ob, p.box) > 0.3)) continue;
    const main = !mainDone;
    if (p.poly && p.poly.length > 2) path(p.poly);
    else { path([[p.box[0], p.box[1]], [p.box[2], p.box[1]], [p.box[2], p.box[3]], [p.box[0], p.box[3]]]); }
    stroke(main);
    mainDone = true;
  }

  const lm = SL;
  if ($("l-skeleton").checked && lm) {
    const line = (pairs) => { g.beginPath(); for (const [a, b] of pairs) { if (lm[a][2] < 0.5 || lm[b][2] < 0.5) continue; g.moveTo(...P(lm[a][0], lm[a][1])); g.lineTo(...P(lm[b][0], lm[b][1])); } g.stroke(); };
    g.strokeStyle = "rgba(255,255,255,.45)"; g.lineWidth = 1; line(FINE);
    g.strokeStyle = "rgba(255,255,255,.8)"; g.lineWidth = 1.75; line(SKELETON);
    if (lm[11][2] >= 0.5 && lm[12][2] >= 0.5 && lm[23][2] >= 0.5 && lm[24][2] >= 0.5) {   // spine
      const n = P((lm[11][0] + lm[12][0]) / 2, (lm[11][1] + lm[12][1]) / 2), q = P((lm[23][0] + lm[24][0]) / 2, (lm[23][1] + lm[24][1]) / 2);
      g.beginPath(); g.moveTo(...n); g.lineTo(...q); if (lm[0][2] >= 0.5) { g.moveTo(...n); g.lineTo(...P(lm[0][0], lm[0][1])); } g.stroke();
    }
    const pts = bodyPoints(lm), R = [3.2, 2.2, 1.8, 2.2], C = ["#fff", "#E0E7FF", "#93C5FD", "#BFDBFE"];
    for (let k = 0; k < 4; k++) {
      g.fillStyle = C[k]; g.beginPath();
      for (const p of pts) if (p[2] === k) { const [x, y] = P(p[0], p[1]); g.moveTo(x + R[k], y); g.arc(x, y, R[k], 0, 7); }
      g.fill();
    }
    g.strokeStyle = "#2563EB"; g.lineWidth = 1; g.beginPath();
    for (const p of pts) if (p[2] === 0) { const [x, y] = P(p[0], p[1]); g.moveTo(x + R[0], y); g.arc(x, y, R[0], 0, 7); }
    g.stroke();
    view.points = pts.length;
  } else view.points = 0;
  const hp = S.hand_pts;
  if ($("l-handpts").checked && hp && hp.length && $("l-hands").checked) {
    const pick = S.pointer && S.pointer.hand;
    hp.forEach((h, i) => {
      if (!h || h.length < 21) return;
      const main = i === pick, pts = h.map(([x, y]) => P(x, y));
      g.strokeStyle = main ? "rgba(22,163,74,.95)" : "rgba(255,255,255,.85)"; g.lineWidth = main ? 2.2 : 1.6;
      g.beginPath();
      for (const [a, b] of HAND) { g.moveTo(...pts[a]); g.lineTo(...pts[b]); }
      g.stroke();
      g.fillStyle = main ? "#16A34A" : "#fff";
      g.beginPath();
      for (const [x, y] of pts) { g.moveTo(x + 2.4, y); g.arc(x, y, 2.4, 0, 7); }
      g.fill();
      if (main) { const [x, y] = pts[8]; g.strokeStyle = "#fff"; g.lineWidth = 2; g.beginPath(); g.arc(x, y, 6, 0, 7); g.stroke(); }
    });
  }
  if (!WOUND && $("l-zones").checked && S.zones) {
    for (const zn of S.zones) {
      const [x, y] = P(zn.x, zn.y), c = RISK(zn.risk), R = 9;
      g.fillStyle = "rgba(17,17,17,.45)"; g.beginPath(); g.arc(x, y, R, 0, 7); g.fill();
      g.fillStyle = c; g.beginPath(); g.moveTo(x, y); g.arc(x, y, R, -Math.PI / 2, -Math.PI / 2 + Math.min(1, zn.risk) * 2 * Math.PI); g.closePath(); g.fill();
      g.strokeStyle = c; g.lineWidth = 2; g.beginPath(); g.arc(x, y, R, 0, 7); g.stroke();
      if (zn.wound) { g.strokeStyle = "#fff"; g.lineWidth = 1.5; g.setLineDash([3, 3]); g.beginPath(); g.arc(x, y, R + 5, 0, 7); g.stroke(); g.setLineDash([]); }
      if (labels) tagAt(g, x + 14, y - 9, `${zn.name}  ${Math.round(zn.load_min)}m`);
    }
  }
  const an = S.animals || {};
  if ($("l-animals").checked && an.items) {
    for (const a of an.items) {
      if (a.poly && a.poly.length > 2) {
        path(a.poly);
        g.fillStyle = "rgba(37,99,235,.10)"; g.fill();
        g.strokeStyle = "rgba(255,255,255,.9)"; g.lineWidth = 4; g.stroke();
        g.strokeStyle = "#2563EB"; g.lineWidth = 2; g.stroke();
      } else {
        const [x1, y1] = P(a.box[0], a.box[1]), [x2, y2] = P(a.box[2], a.box[3]);
        g.strokeStyle = "#2563EB"; g.lineWidth = 2; g.strokeRect(Math.min(x1, x2), y1, Math.abs(x2 - x1), y2 - y1);
      }
      if (a.joints) {
        const js = a.joints.map((j) => j[2] >= JOINT_MIN ? P(j[0], j[1]) : null);
        g.lineCap = "round";
        for (const [w, c] of [[5, "rgba(17,17,17,.55)"], [2.5, "#fff"]]) {
          g.strokeStyle = c; g.lineWidth = w; g.beginPath();
          for (const [i, k] of ANIMAL_BONES) if (js[i] && js[k]) { g.moveTo(...js[i]); g.lineTo(...js[k]); }
          g.stroke();
        }
        js.forEach((p, i) => {
          if (!p) return;
          g.fillStyle = ANIMAL_BONY.has(i) ? "#F59E0B" : "#60A5FA"; g.strokeStyle = "#fff"; g.lineWidth = 1.5;
          g.beginPath(); g.arc(p[0], p[1], ANIMAL_BONY.has(i) ? 5.5 : 4, 0, 7); g.fill(); g.stroke();
        });
      }
      const [x1] = P(a.box[0], a.box[1]), [x2] = P(a.box[2], a.box[1]), [, y] = P(0, a.box[1]);
      tagAt(g, Math.min(x1, x2), Math.max(2, y - 22), `${a.label} · ${num(a.confidence, 2)}`, "#2563EB");
    }
  }
  if ($("l-wound").checked && S.wound && S.wound.poly) {
    path(S.wound.poly);
    g.fillStyle = "rgba(220,38,38,.18)"; g.fill();
    g.strokeStyle = "#fff"; g.lineWidth = 4; g.stroke();
    g.strokeStyle = "#DC2626"; g.lineWidth = 2; g.stroke();
    const top = S.wound.poly.reduce((m, p) => p[1] < m[1] ? p : m);
    const [x, y] = P(top[0], top[1]);
    tagAt(g, x - 20, y - 26, `${S.wound.label} · ${num(S.wound.confidence, 2)}`, "#DC2626");
  }

  // follow brackets around the person the camera is tracking
  if ($("l-follow").checked && view.sbox) {
    const [bx1, by1, bx2, by2] = view.sbox, padX = (bx2 - bx1) * 0.06, padY = (by2 - by1) * 0.05;
    const p1 = P(bx1 - padX, by1 - padY), p2 = P(bx2 + padX, by2 + padY);
    const x1 = Math.min(p1[0], p2[0]), x2 = Math.max(p1[0], p2[0]), y1 = p1[1], y2 = p2[1];
    const L = clamp(Math.min(x2 - x1, y2 - y1) * 0.14, 10, 30);
    g.strokeStyle = "rgba(255,255,255,.9)"; g.lineWidth = 2; g.lineCap = "round";
    g.beginPath();
    for (const [cx, cy, sx, sy] of [[x1, y1, 1, 1], [x2, y1, -1, 1], [x2, y2, -1, -1], [x1, y2, 1, -1]]) {
      g.moveTo(cx, cy + sy * L); g.lineTo(cx, cy); g.lineTo(cx + sx * L, cy);
    }
    g.stroke(); g.lineCap = "butt";
  }
}
function tagAt(g, x, y, text, color) {
  g.font = "500 11px Geist, sans-serif";
  const w = g.measureText(text).width + 12;
  g.fillStyle = color || "#fff"; g.strokeStyle = color ? color : "#D6D6D0"; g.lineWidth = 1;
  g.beginPath(); g.roundRect ? g.roundRect(x, y, w, 18, 3) : g.rect(x, y, w, 18); g.fill(); g.stroke();
  g.fillStyle = color ? "#fff" : "#111"; g.fillText(text, x + 6, y + 12.5);
}
requestAnimationFrame(tick);

/* ---------- hand cursor: point at the screen, or touch it ---------- */
// Point one finger: the cursor follows it. Buttons pull the cursor in (no need to be exact).
// Hold the pointing finger on a button for a moment, or pinch, to press it. An open hand moves
// the cursor but never presses. Waving an open hand calls the nurse.
const DWELL_MS = 650;
function oneEuro(minCut = 1.0, beta = 0.01, dCut = 1.0) {
  // steady when the hand is still, quick when it moves
  let x = null, dx = 0;
  const alpha = (cut, dt) => 1 / (1 + 1 / (2 * Math.PI * cut * dt));
  const f = (v, dt) => {
    if (x === null || dt <= 0) { x = v; return v; }
    const d = (v - x) / dt;
    dx += (d - dx) * alpha(dCut, dt);
    x += (v - x) * alpha(minCut + beta * Math.abs(dx), dt);
    return x;
  };
  f.reset = () => { x = null; dx = 0; };
  return f;
}
const hand = { done: null, on: false, x: 0, y: 0, fx: oneEuro(), fy: oneEuro(), el: null, t0: 0, pinch: false, cool: 0,
  hover: null, pressedT: 0, list: [], listT: 0 };
function handTargets(now) {
  if (now - hand.listT < 250) return hand.list;
  hand.listT = now;
  const out = [];
  for (const el of document.querySelectorAll("button:not(:disabled), label.tog, summary, .site button")) {
    if (el.closest("[hidden]")) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2 || r.bottom < 0 || r.top > innerHeight) continue;
    const top = document.elementFromPoint(clamp(r.left + r.width / 2, 0, innerWidth - 1), clamp(r.top + r.height / 2, 0, innerHeight - 1));
    if (!top || (top !== el && !el.contains(top))) continue;      // covered by the drawer or the alarm
    out.push({ el, r });
  }
  hand.list = out;
  return out;
}
function nearestTarget(x, y, now) {
  let best = null, bd = Infinity;
  for (const t of handTargets(now)) {
    const dx = Math.max(t.r.left - x, 0, x - t.r.right), dy = Math.max(t.r.top - y, 0, y - t.r.bottom);
    const d = Math.hypot(dx, dy) - (t.el === hand.el ? 26 : 0);        // the current button holds on a bit longer
    if (d < bd) { bd = d; best = t; }
  }
  return best && bd <= 40 ? best : null;
}
function setHover(t) {
  if (hand.hover === t) return;
  if (hand.hover) hand.hover.classList.remove("hand-hover");
  hand.hover = t;
  if (t) t.classList.add("hand-hover");
}
function press(t, now) {
  hand.cool = now + 700; hand.pressedT = now; hand.el = null; hand.listT = 0;
  hand.done = t;                               // pressed once: move off it to press it again
  t.classList.remove("hand-pressed"); void t.offsetWidth; t.classList.add("hand-pressed");
  setTimeout(() => t.classList.remove("hand-pressed"), 450);
  t.click();
}
const label = (el) => (el.querySelector("b") || el).innerText.split("\n")[0].replace(/\s+\S{1,5}$/, "").trim().slice(0, 28);
function stepHand(now, dt) {
  const box = $("hand"), p = S && S.pointer;
  stepWave(p, now);
  stepWave2(now);
  if (!p || !sseOk || !$("l-hands").checked) {
    if (hand.on) { box.hidden = true; hand.on = false; setHover(null); hand.fx.reset(); hand.fy.reset(); }
    hand.el = null; hand.pinch = false;
    return;
  }
  let x, y;
  if (p.mode === "touch") { x = p.x * innerWidth; y = p.y * innerHeight; }
  else if (p.sx != null) { x = p.sx * innerWidth; y = p.sy * innerHeight; }   // a box in front of the body is the screen
  else {                                     // older server: the middle of the camera picture is a touchpad
    const mx = $("l-mirror").checked ? 1 - p.x : p.x;
    x = clamp((mx - 0.2) / 0.6, 0, 1) * innerWidth;
    y = clamp((p.y - 0.15) / 0.55, 0, 1) * innerHeight;
  }
  if (!hand.on) { box.hidden = false; hand.on = true; }
  const rx = hand.fx(x, dt), ry = hand.fy(y, dt);
  const tg = nearestTarget(rx, ry, now), t = tg && tg.el;
  // show the cursor pulled onto the button it is going to press
  let sx = rx, sy = ry;
  if (tg) { sx = clamp(rx, tg.r.left + 6, tg.r.right - 6); sy = clamp(ry, tg.r.top + 6, tg.r.bottom - 6); }
  const k = 1 - Math.exp(-dt / 0.05);
  hand.x += (sx - hand.x) * k; hand.y += (sy - hand.y) * k;
  box.style.transform = `translate(${hand.x.toFixed(1)}px, ${hand.y.toFixed(1)}px)`;
  setHover(t);
  if (t !== hand.done) hand.done = null;
  const ready = now > hand.cool && !hand.done;
  let prog = 0;
  if (t && p.pointing && ready) {
    if (t !== hand.el) { hand.el = t; hand.t0 = now; }
    prog = (now - hand.t0) / DWELL_MS;
    if (prog >= 1) { press(t, now); prog = 0; }
  } else hand.el = null;
  if (t && p.pinch && !hand.pinch && now > hand.cool) press(t, now);
  hand.pinch = p.pinch;
  box.style.setProperty("--p", clamp(prog, 0, 1).toFixed(3));
  box.classList.toggle("dwell", prog > 0.02);
  box.classList.toggle("snap", !!t);
  box.classList.toggle("open", !p.pointing && !p.pinch);
  box.classList.toggle("pressed", now - hand.pressedT < 220);
  const waving = wave.rev > 0 && wave.rev < WAVES;
  setText($("hand-hint"), waving ? "Keep waving to call the nurse" : t ? (hand.done ? `Pressed · ${label(t)}` : p.pointing || p.pinch ? `Hold · ${label(t)}` : "Point one finger to press") : "");
}

/* ---------- wave at the camera to call the nurse ---------- */
const WAVES = 3;                              // direction changes needed within 2 seconds
const wave = { hist: [], lastT: 0, rev: 0, cool: 0, seen: 0 };
function reversals(hist, amp = 0.04) {
  if (!hist.length) return 0;
  let dir = 0, ext = hist[0][1], rev = 0;
  for (const [, x] of hist) {
    if (!dir) { if (Math.abs(x - ext) > amp) { dir = Math.sign(x - ext); ext = x; } continue; }
    if ((x - ext) * dir > 0) ext = x;
    else if (Math.abs(x - ext) > amp) { rev++; dir = -dir; ext = x; }
  }
  return rev;
}
// both hands open and waving while the alarm sounds: stop it
const WAVES2 = 2;
const wave2 = { L: [], R: [], lastT: 0, seen: 0, prog: 0 };
function stepWave2(now) {
  const pl = S && S.palms, alarm = S && S.nurse && S.nurse.active;
  const two = pl && pl.hands.length >= 2 ? [pl.hands[0], pl.hands[pl.hands.length - 1]] : null;
  if (!alarm || !two || !two[0].open || !two[1].open || Math.abs(two[1].px - two[0].px) < 0.08) {
    if (now - wave2.seen > 500) { wave2.L = []; wave2.R = []; wave2.prog = 0; }
  } else if (pl.t !== wave2.lastT) {
    wave2.lastT = pl.t; wave2.seen = now;
    wave2.L.push([now, two[0].px]); wave2.R.push([now, two[1].px]);
    for (const h of [wave2.L, wave2.R]) while (h.length && now - h[0][0] > 2500) h.shift();
    const r = Math.min(reversals(wave2.L, 0.035), reversals(wave2.R, 0.035));
    wave2.prog = Math.min(1, r / WAVES2);
    if (r >= WAVES2) {
      wave2.L = []; wave2.R = []; wave2.prog = 0;
      stopNurse("both hands waved");
    }
  }
  $("wave2").style.setProperty("--w", wave2.prog.toFixed(2));
}
function stopNurse(source) {
  nurseStopped = performance.now(); nurseAsked = 0;
  wave.cool = performance.now() + 8000;        // the same waving must not call the nurse again
  act("nurse", { value: false, source });
  renderAlarm();
}
function stepWave(p, now) {
  const twoHands = S && S.palms && S.palms.hands.length >= 2;
  const on = p && p.open && !twoHands && $("l-wave").checked && !(S.nurse && S.nurse.active) && now > wave.cool;
  if (!on) {
    if (now - wave.seen > 500) { wave.hist = []; wave.rev = 0; }
  } else if (p.t !== wave.lastT) {
    wave.lastT = p.t; wave.seen = now;
    wave.hist.push([now, p.px ?? p.cx]);
    while (wave.hist.length && now - wave.hist[0][0] > 2000) wave.hist.shift();
    const rev = reversals(wave.hist);
    wave.rev = rev;
    if (rev >= WAVES) { wave.cool = now + 8000; wave.hist = []; wave.rev = 0; callNurse("wave"); }
  }
  $("btn-nurse").style.setProperty("--w", (wave.rev / WAVES).toFixed(2));
}

/* ---------- nurse alarm: loud siren, "Bedsore pain alert", until someone stops it ---------- */
const audio = { ctx: null, nodes: null, spokeT: 0 };
function unlockAudio() {
  try {
    if (!audio.ctx) audio.ctx = new (window.AudioContext || window.webkitAudioContext)();
    if (audio.ctx.state === "suspended") audio.ctx.resume();
  } catch (e) { /* no Web Audio */ }
}
addEventListener("pointerdown", unlockAudio, true);
addEventListener("keydown", unlockAudio, true);
function sirenOn(quieter) {
  unlockAudio();
  const c = audio.ctx;
  if (!c || audio.nodes) return;
  const out = c.createGain(), comp = c.createDynamicsCompressor();
  out.gain.value = 0; out.connect(comp); comp.connect(c.destination);
  const o1 = c.createOscillator(), o2 = c.createOscillator(), lfo = c.createOscillator(), depth = c.createGain();
  o1.type = "sawtooth"; o2.type = "square"; o2.detune.value = 12;
  o1.frequency.value = o2.frequency.value = 780;
  lfo.type = "sine"; lfo.frequency.value = 0.8; depth.gain.value = 360;    // a rising and falling wail
  lfo.connect(depth); depth.connect(o1.frequency); depth.connect(o2.frequency);
  o1.connect(out); o2.connect(out);
  out.gain.setTargetAtTime(quieter ? 0.35 : 0.8, c.currentTime, 0.05);
  [o1, o2, lfo].forEach((o) => o.start());
  audio.nodes = { out, osc: [o1, o2, lfo] };
}
function sirenOff() {
  if (audio.nodes) {
    const { out, osc } = audio.nodes;
    out.gain.setTargetAtTime(0, audio.ctx.currentTime, 0.03);
    setTimeout(() => osc.forEach((o) => { try { o.stop(); } catch (e) { /* already stopped */ } }), 250);
    audio.nodes = null;
  }
  if (audio.spokeT && window.speechSynthesis) { speechSynthesis.cancel(); audio.spokeT = 0; }
}
let nurseAsked = 0, nurseStopped = 0;
function callNurse(source) {
  unlockAudio();
  nurseAsked = performance.now(); nurseStopped = 0;
  act("nurse", { value: true, source });
  renderAlarm();
}
function renderAlarm() {
  const n = (S && S.nurse) || {}, now = performance.now();
  const on = (!!n.active && now - nurseStopped > 2000) || (nurseAsked && now - nurseAsked < 2000);
  document.body.classList.toggle("alarming", !!on);
  $("alarm").hidden = !on;
  if (!on) { sirenOff(); return; }
  const sec = Math.round(n.seconds || 0);
  const pad = !!n.active && n.source === "pressure pad";
  $("alarm-by").hidden = !pad; setText($("alarm-area"), pad ? n.detail || "" : "");
  setText($("alarm-time"), n.active ? `Nurse called · ${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, "0")}` : "Calling the nurse...");
  sirenOn(n.server_sound);
  if (!n.server_sound && window.speechSynthesis && Date.now() - audio.spokeT > 5000) {
    audio.spokeT = Date.now();
    const u = new SpeechSynthesisUtterance("Bedsore pain alert. Nurse needed."); u.volume = 1; u.rate = 0.95;
    speechSynthesis.speak(u);
  }
  if (n.active) wave.cool = Math.max(wave.cool, now + 4000);
  const muted = !audio.ctx || audio.ctx.state !== "running";
  setText($("alarm-note"), muted ? (n.server_sound ? "The alarm is sounding on the Derma computer. Touch this screen to sound it here too."
    : "Touch this screen to turn the sound on.") : "");
}
setInterval(() => { if (S) renderAlarm(); }, 500);

/* ---------- screen guard: corner markers the camera looks for ---------- */
let MARKERS = null;
fetch("/api/markers").then((r) => r.json()).then((m) => { MARKERS = m; layoutMarkers(); }).catch(() => {});
let mkSize = Number(localStorage.getItem("mk-size")) || 0;
const mkDefault = () => Math.round(Math.min(innerWidth, innerHeight) * 0.085);
const mkBounds = () => { const v = Math.min(innerWidth, innerHeight); return [Math.round(v * 0.06), Math.round(v * 0.15)]; };
const guardOn = () => !!(S && S.screen && S.screen.available) && $("l-guard-on").checked;

function layoutMarkers() {
  const on = guardOn() && !!MARKERS;
  document.body.classList.toggle("guarded", on);
  if (on) {
    const dpr = window.devicePixelRatio || 1, q = MARKERS.quiet, n = 6 + 2 * q, [lo, hi] = mkBounds();
    mkSize = clamp(mkSize || mkDefault(), lo, hi);
    const m = Math.max(2, Math.floor((mkSize * dpr) / n));      // whole device pixels per module: crisp edges
    const css = (n * m) / dpr;
    document.body.style.setProperty("--mk-size", css + "px");
    for (let i = 0; i < 4; i++) {
      const cv = $("mk" + i);
      if (cv.width !== n * m) {
        cv.width = cv.height = n * m;
        const g = cv.getContext("2d");
        g.fillStyle = "#fff"; g.fillRect(0, 0, n * m, n * m);
        g.fillStyle = "#000";
        MARKERS.bits[i].forEach((row, y) => row.forEach((b, x) => { if (b) g.fillRect((x + q) * m, (y + q) * m, m, m); }));
      }
      cv.style.width = cv.style.height = css + "px";
    }
  }
  postLayout();
}
let lastLayout = "";
function postLayout(force) {
  if (!S || !S.screen || !S.screen.available) return;
  const markers = guardOn() && MARKERS ? [0, 1, 2, 3].map((i) => {
    const b = $("mk" + i).getBoundingClientRect();
    return [i, +b.left.toFixed(1), +b.top.toFixed(1), +b.width.toFixed(1)];
  }) : [];
  const body = { w: innerWidth, h: innerHeight, markers }, key = JSON.stringify(body);
  if (key === lastLayout && !force) return;
  lastLayout = key;
  act("screen_layout", body);
}
window.addEventListener("resize", layoutMarkers);
setInterval(() => postLayout(true), 5000);   // keeps a restarted server in step

// marker size adapts to how big the markers look to the camera
const adapt = {
  t: 0, start: 0, gaveUp: false,
  reset() { this.start = 0; this.gaveUp = false; },
};
function setMk(px) {
  const [lo, hi] = mkBounds();
  mkSize = clamp(Math.round(px), lo, hi);
  localStorage.setItem("mk-size", mkSize);
  layoutMarkers();
}
function adaptMarkers() {
  const now = performance.now(), sc = S.screen || {};
  if (!guardOn() || !sc.enabled || now - adapt.t < 1500) return;
  adapt.t = now;
  const [lo, hi] = mkBounds();
  if (sc.active) {                          // found: settle at a size the camera reads easily
    adapt.reset();
    const v = Math.min(innerWidth, innerHeight);
    if (sc.module_px > 9 && mkSize > lo) setMk(mkSize * 0.93);
    else if (sc.module_px && sc.module_px < 3.2 && mkSize < Math.min(hi, v * 0.13)) setMk(mkSize * 1.08);
    return;
  }
  if (adapt.gaveUp) return;
  if (!adapt.start) adapt.start = now;
  const looking = now - adapt.start;
  if (looking > 3000 && mkSize < hi) setMk(mkSize * 1.12);                     // grow while looking
  else if (mkSize >= hi && looking > 30000) { adapt.gaveUp = true; setMk(mkDefault()); }   // not in view
}

/* ---------- panels ---------- */
function woundPill() {
  const sc = S.scan || {}, w = S.wound, c = S.classifier || {};
  if (sc.state === "scanning") return ["warn", "Checking the wound..."];
  if (w) return [w.open ? "bad" : "warn", `${w.open ? "Open wound" : "Wound"}: ${w.label}`];
  if (sc.state === "none") return ["ok", "No wound found"];
  if (sc.state === "error") return ["bad", "Check failed"];
  if (likelyWound(c)) return ["warn", "Possible wound in view"];
  return ["", "Point the camera at the wound"];
}
function likelyWound(c) {            // the live bedsore classifier says yes (same rule as is_negative_label)
  if (!c || c.state !== "ready" || !c.label || c.conf < 0.6) return false;
  const n = c.label.toLowerCase().replace(/[- ]/g, "_");
  return !["not", "no_", "normal", "healthy", "negative", "intact"].some((k) => n.includes(k));
}
function renderPill() {
  if (S.nurse && performance.now() - padSet > 1500) $("l-pad").checked = S.nurse.pad_call !== false;
  const n = S.nurse || {}, w = S.warnings || [], p = S.posture || {};
  const fix = (S.checks || []).filter((x) => !x.ok).length;
  const c = n.active ? ["bad", "Nurse called"] : WOUND ? woundPill()
    : w.length ? ["bad", `${w.length} alert${w.length > 1 ? "s" : ""}`]
    : p.turn_due ? ["warn", "Turn the patient now"]
    : !p.label || p.label === "unknown" ? ["", "No patient in view"]
    : fix ? ["warn", `${fix} position check${fix > 1 ? "s" : ""} to fix`]
    : ["ok", "All good"];
  const el = $("pill");
  if (el.className !== "pill " + c[0]) el.className = "pill " + c[0];
  setText(el.querySelector("span"), c[1]);
}

function renderVoice() {
  const v = S.voice || {}, web = webVoice.on;
  const shown = v.state && v.state !== "off" || web;
  $("chip-voice").hidden = !shown;
  if (!shown) return;
  const c = web ? ["live", "Listening in this browser: say help"]
    : v.state === "listening" ? [v.detail ? "warn" : "live", v.heard && v.heard_ago < 5 ? `Heard "${v.heard}"` : "Listening: say help"]
    : v.state === "loading" ? ["busy", "Microphone starting"] : ["bad", "Voice off"];
  chip($("chip-voice"), c[0], c[1], v.detail || (v.device ? `Microphone: ${v.device}. Say "help" to call the nurse, "stop" to stop the alarm.` : c[1]));
  $("voice-lvl").style.setProperty("--v", Math.min(1, (v.level || 0) * 3).toFixed(2));
  $("voice-lvl").hidden = web || v.state !== "listening";
  webVoice.want(v.state === "unavailable" && $("l-voice-web").checked);
}

// fallback when the computer's own microphone listener can't run: the browser's speech recognition
const webVoice = {
  rec: null, on: false, wanted: false,
  want(on) {
    if (on === this.wanted) return;
    this.wanted = on;
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!on || !SR) { if (this.rec) { this.rec.onend = null; this.rec.stop(); this.rec = null; } this.on = false; return; }
    const rec = this.rec = new SR();
    rec.continuous = true; rec.interimResults = false; rec.lang = "en-US";
    rec.onresult = (e) => {
      for (let i = e.resultIndex; i < e.results.length; i++) {
        const t = e.results[i][0].transcript.toLowerCase();
        if (/\bhelp\b/.test(t)) callNurse('said "help"');
        else if (/\bstop\b/.test(t) && S.nurse && S.nurse.active) stopNurse('said "stop"');
      }
    };
    rec.onstart = () => { this.on = true; };
    rec.onend = () => { this.on = false; if (this.wanted && this.rec === rec) setTimeout(() => { try { rec.start(); } catch (e) { /* busy */ } }, 300); };
    try { rec.start(); } catch (e) { /* needs a click first */ }
  },
};

function renderTop() {
  const cam = S.camera || {};
  renderPill();
  renderVoice();
  const live = cam.state === "live", paused = cam.state === "paused";
  chip($("chip-cam"), live ? "live" : cam.state === "error" ? "bad" : "warn",
    live ? cam.source : paused ? `${cam.source} paused` : cam.state === "error" ? "Camera error" : "Starting camera", cam.detail);
  for (const id of ["chip-fps", "chip-fps2"]) {
    setText($(id), cam.fps ? `${Math.round(cam.fps)} fps` + (cam.ai_fps ? ` · AI ${Math.round(cam.ai_fps)}` : "") : "-- fps");
    $(id).title = `Video ${num(cam.fps || 0, 1)} frames a second, AI ${num(cam.ai_fps || 0, 1)} a second, ${view.points || 0} points on the person`;
  }
  setText($("btn-pause").firstChild, paused ? "Resume " : "Pause ");

  const sc = S.screen || {};
  $("chip-screen").hidden = !sc.available || !sc.enabled;
  $("tog-guard").hidden = !sc.available;
  if (sc.available) {
    const c = !sc.enabled ? ["", "Screen guard off"] : sc.active ? ["live", "Screen found · hidden"] : ["busy", "Looking for the screen"];
    chip($("chip-screen"), c[0], c[1], sc.active
      ? `The camera sees this screen (markers ${sc.markers.join(", ")}). That area is blacked out in the video so the picture does not repeat forever; people in front of it stay visible.`
      : "The corner markers let the camera find this screen. Once it does, the screen is blacked out in the video.");
  }
  document.body.classList.toggle("screen-found", !!sc.active);
  setText($("rail-r"), sc.active ? "Screen found · hidden from the video" : "Looking for this screen");

  const hs = S.hands || {};
  const handsShown = hs.state !== "off" || hs.enabled;
  $("chip-touch").hidden = !handsShown;
  $("tog-hands").hidden = !handsShown;
  if (handsShown) {
    const t = !hs.enabled ? ["", "Touch off"] : hs.state === "loading" ? ["busy", "Hand model loading"]
      : hs.state === "unavailable" ? ["bad", "Touch unavailable"] : sc.active ? ["live", "Touch screen on"] : ["", "Point to control"];
    chip($("chip-touch"), t[0], hs.far ? `${t[1]} · far hand` : t[1], hs.detail || (sc.active ? "Touch the screen and hold a pointing finger on a button, or pinch, to press it."
      : "Point one finger at the camera; hold it on a button, or pinch, to press it. Small arm movements in front of you cover the whole screen."));
  }

  const c = S.classifier || {};
  const cls = { ready: ["live", `Classifier: ${c.label} ${num(c.conf, 2)}`], loading: ["busy", "Classifier loading"],
    unavailable: ["bad", "Classifier unavailable"], off: ["", "Wound models off"] }[c.state] || ["", "Classifier"];
  chip($("chip-cls"), cls[0], cls[1], c.detail || cls[1]);
  const an = S.animals || {};
  const anc = { ready: an.items && an.items.length ? ["live", `${an.items.length === 1 ? an.items[0].label : an.items.length + " animals"} in view`] : ["", "No animal"],
    loading: ["busy", "Animal model loading"], unavailable: ["bad", "Animal model unavailable"], off: ["", "Animal model off"] }[an.state] || ["", "Animal model"];
  chip($("chip-animal"), anc[0], anc[1], an.detail || anc[1]);
  const mt = S.mat || {}, demo = mt.status === "simulated" && mt.fallback;
  const mtc = { live: ["live", mt.mode === "load" ? "Bed sensor live" : "Mat live"], simulated: demo ? ["warn", "Mat demo values"] : ["warn", "Mat simulated"], stale: ["warn", "Mat no data"],
    connecting: ["busy", "Mat connecting"], disconnected: ["bad", "Mat not connected"], off: ["", "Mat off"] }[mt.status] || ["", "Mat"];
  chip($("chip-mat"), mtc[0], mtc[1], mt.detail || mt.port || mtc[1]);
  const scan = S.scan || {};
  const scn = { scanning: ["busy", `Scanning ${num(scan.elapsed, 0)} s`], error: ["bad", "Scan failed"], found: ["live", `Found ${scan.detail}`],
    none: ["warn", "Nothing found"], idle: ["", "Gemma idle"] }[scan.state] || ["", "Gemma idle"];
  chip($("chip-scan"), scn[0], scn[1], scan.detail || scn[1]);
  const scanning = scan.state === "scanning";
  $("btn-scan").disabled = $("btn-scan-big").disabled = scanning || c.state === "off";
  $("btn-scan-big").classList.toggle("busy", scanning);
  setText($("btn-scan-big").querySelector("b"), scanning ? `Checking ${num(scan.elapsed, 0)} s` : S.wound ? "Check again" : "Check wound");
  setText($("scan-sub"), scanning ? "Hold the camera still" : c.state === "off" ? "Wound models are off (started with --no-wound)"
    : "Point the camera at the wound, hold still, press here");
  vp.classList.toggle("scanning", scanning);
  if (S.frame) setText($("frame-meta"), `${S.frame.w}×${S.frame.h} · frame ${S.frame.n}`);
}

function renderViewport() {
  const cam = S.camera || {};
  const msg = $("vp-msg");
  const someone = S.landmarks || (S.outline && S.outline.length > 2) || (S.people || []).some((p) => !p.reflection)
    || ((S.animals || {}).items || []).length;
  let html = "";
  if (cam.state === "error") html = `<b>Camera unavailable</b><span>${esc(cam.detail)}</span>`;
  else if (cam.state === "starting") html = `<b>${START_TEXT}</b><span>Loading the AI models. The first run downloads them (about 20 MB).</span>`;
  else if (S.posture && !someone && !WOUND) html = `<b>No one in view</b><span>Step into the camera's view. For a patient, the shoulders and hips need to be visible.</span>`;
  msg.hidden = !html;
  msg.style.background = cam.state === "live" || cam.state === "paused" ? "rgba(27,27,26,.55)" : "transparent";
  if (html) setHTML(msg, html);
  const p = S.posture;
  $("vp-tag").hidden = WOUND || !p || p.label === "unknown";
  if (p) setText($("vp-posture"), pname(p.label));
  // camera-only edition: what the live classifier sees, before anyone presses Check wound
  const hint = $("vp-hint"), c = S.classifier || {}, sc = S.scan || {};
  let h = null;
  if (WOUND && cam.state === "live") {
    if (sc.state === "scanning") h = ["", `Checking the wound... ${num(sc.elapsed, 0)} s. Hold still.`];
    else if (!S.wound && likelyWound(c)) h = ["warn", `Looks like a wound (${Math.round(c.conf * 100)}% sure). Press Check wound to outline it.`];
    else if (!S.wound && c.state === "loading") h = ["", "Wound model loading..."];
  }
  hint.hidden = !h;
  if (h) { hint.className = "vp-hint " + h[0]; setText(hint, h[1]); }
}

function renderMetrics() {
  const p = S.posture || {}, g = S.geometry || {}, f = p.features || {};
  const tilt = g.tilt_deg, hob = g.head_of_bed_deg;
  const side = p.label === "left lateral" || p.label === "right lateral";
  const cells = [
    ["Confidence", num(p.confidence, 2), ""],
    ["Side tilt", tilt == null ? "--" : `${Math.round(tilt)}°`, side && tilt != null ? (tilt > 40 || tilt < 20 ? "bad" : "ok") : ""],
    ["Head of bed", hob == null ? "--" : `${Math.round(hob)}°`, hob != null ? (hob > 30 ? "bad" : "ok") : ""],
    ["Shoulder / torso", num(f.shoulder_torso_ratio, 2), ""],
    ["Still for", mins(p.still_min), p.still_min >= 30 ? "bad" : ""],
    ["Raw label", p.raw || "--", ""],
  ];
  setHTML($("metrics"), cells.map(([k, v, c]) => `<div class="metric"><div class="k">${k}</div><div class="v ${c}">${esc(v)}</div></div>`).join(""));
}

function renderPosition() {
  const p = S.posture;
  if (!p) return;
  setText($("pos-meta"), p.label === "unknown" ? "" : `${Math.round(p.confidence * 100)}% sure`);
  if (p.label === "unknown" && !p.minutes) {
    setHTML($("pos"), `<div class="empty"><b>No patient in view yet</b>The position shows once the shoulders and hips have been visible for about a second.</div>`);
    return;
  }
  const frac = Math.min(1, p.minutes / p.interval);
  const cls = p.turn_due ? "bad" : frac > 0.8 ? "warn" : "ok";
  const avoid = (S.wound_sites || []).length ? `<div class="faint" style="font-size:13px;margin-top:2px">Keeps weight off ${esc(S.wound_sites.join(", "))}</div>` : "";
  setHTML($("pos"), `
    <div class="pos-name">${esc(pname(p.label))}</div>
    <div class="faint">${p.label === "unknown" ? "Patient out of view; the timer keeps running" : `In this position for ${mins(p.minutes)}`}</div>
    <div class="turn ${cls}"><span class="l">${p.turn_due ? "Turn" : "Next turn in"}</span><span class="t">${p.turn_due ? `now · ${mins(-p.until_turn)} late` : mins(p.until_turn)}</span></div>
    <div class="bar ${cls}"><i style="width:${(frac * 100).toFixed(1)}%"></i></div>
    <div class="next">Turn to: <b>${esc(nextName(p.next))}</b>${avoid}</div>`);
}

function renderAnimal() {
  const an = S.animals || {}, items = an.items || [];
  $("animal-panel").hidden = !an.species;
  setText($("animal-meta"), items.length > 1 ? `${items.length} in view` : "");
  if (an.state === "off") { setHTML($("animal"), `<div class="empty">Animal detection is off. Restart without --no-animals to use it.</div>`); return; }
  if (an.state === "loading") {
    setHTML($("animal"), `<div class="stack"><b style="font-weight:500">Loading animal model</b><div class="loading-bar"><i></i></div><div class="faint">The first run downloads about 6 MB.</div></div>`);
    return;
  }
  if (an.state === "unavailable") { setHTML($("animal"), `<div class="error-box"><b style="font-weight:500">Animal model unavailable.</b> ${esc(an.detail)}</div>`); return; }
  if (!an.species) {
    setHTML($("animal"), `<div class="empty"><b>No animal in view</b>Detects dogs, cats, horses, cows, sheep, birds, elephants, bears, zebras and giraffes.</div>`);
    return;
  }
  const main = items.find((a) => a.species === an.species) || items[0];
  const limit = an.turn_minutes;
  const frac = limit ? Math.min(1, an.still_min / limit) : 0;
  const cls = frac >= 1 ? "bad" : frac > 0.8 ? "warn" : "ok";
  const others = items.filter((a) => a !== main);
  const jt = an.joints || {}, seen = main && main.joints ? main.joints.filter((j) => j[2] >= JOINT_MIN).length : 0;
  const joints = main && main.joints ? `${seen} of 17 in view` : jt.state === "loading" ? "Loading the joints model"
    : jt.state === "unavailable" ? `<span title="${esc(jt.detail)}">Not available</span>` : an.species === "bird" ? "Not for birds" : "";
  setHTML($("animal"), `
    <div class="big">${esc(an.species.charAt(0).toUpperCase() + an.species.slice(1))}</div>
    <div class="sub">${main ? `Detected ${num(main.confidence, 2)} confidence` : "Out of view; last seen recently"}</div>
    <div class="divider"></div>
    <div class="kv">
      ${joints ? `<span class="k">Joints</span><span class="v">${joints}</span>` : ""}
      <span class="k">Still for</span><span class="v mono">${hms(an.still_min)}</span>
      ${limit ? `<span class="k">Turn due</span><span class="v">${frac >= 1 ? `<span style="color:var(--bad)">Now</span>` : `after ${limit} min still`}</span>
      <span class="k"></span><span class="v"><div class="bar ${cls}"><i style="width:${(frac * 100).toFixed(1)}%"></i></div></span>` : ""}
    </div>
    <div class="divider"></div>
    <div class="muted" style="margin-bottom:6px">Pressure points to check and pad</div>
    <div class="sites">${(an.points || []).map((p) => `<span class="site">${esc(p)}</span>`).join("")}</div>
    ${others.length ? `<div class="divider"></div><div class="faint">Also in view: ${others.map((a) => `${esc(a.label)} ${num(a.confidence, 2)}`).join(", ")}</div>` : ""}`);
}

function renderAlerts() {
  const w = S.warnings || [];
  setText($("alerts-meta"), w.length ? `${w.length} active` : "");
  setHTML($("alerts"), w.length ? w.map((x) => `<div class="alert-row">${esc(x)}</div>`).join("") : `<div class="okbox">No alerts</div>`);
}

function renderChecks() {
  const c = S.checks || [], gd = S.guide || {};
  const bad = c.filter((x) => !x.ok);
  const rows = !c.length ? "" : bad.length
    ? `<ul class="list">${bad.map((x) => `<li><span class="tag warn">Fix</span><span>${esc(x.text)}</span></li>`).join("")}</ul>`
    : `<div class="allok">Position checks OK (${c.length})</div>`;
  const steps = (gd.steps || []).length
    ? `<details ${gd.turning ? "open" : ""}><summary>${gd.turning ? "How to turn to " + esc(nextName(gd.posture).toLowerCase()) : "How to position " + esc(pname(gd.posture).toLowerCase())}</summary>
       <ol class="steps">${gd.steps.map((s) => `<li>${esc(s)}</li>`).join("")}</ol></details>`
    : "";
  setHTML($("checks"), rows + steps);
}

function spark(hist) {
  if (!hist || hist.length < 2) return "";
  const W = 120, H = 28, t0 = hist[0].time, t1 = hist[hist.length - 1].time;
  const vals = hist.map((h) => h.area), lo = Math.min(...vals), hi = Math.max(...vals);
  const pts = hist.map((h) => [((h.time - t0) / Math.max(1, t1 - t0)) * (W - 4) + 2, H - 3 - ((h.area - lo) / Math.max(1e-6, hi - lo)) * (H - 6)]);
  return `<svg class="spark" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><polyline fill="none" stroke="#2563EB" stroke-width="1.5" points="${pts.map((p) => p.join(",")).join(" ")}"/>${pts.map((p) => `<circle cx="${p[0]}" cy="${p[1]}" r="2" fill="#2563EB"/>`).join("")}</svg>`;
}

function renderWound() {
  const sc = S.scan || {}, w = S.wound, c = S.classifier || {};
  $("wound-panel").hidden = !w && !["scanning", "error", "none"].includes(sc.state);
  let top = "";
  if (sc.state === "scanning") {
    top = `<div class="stack"><div class="row between"><b style="font-weight:500">Checking the wound</b><span class="mono muted">${num(sc.elapsed, 1)} s</span></div>
      <div class="loading-bar"><i></i></div><div class="faint">Usually 5-20 s on a Mac. Keep the camera still.</div></div>`;
  } else if (sc.state === "error") {
    top = `<div class="error-box"><b style="font-weight:500">Check failed.</b> ${esc(sc.detail)}</div>
      <div class="row" style="margin-top:8px"><button class="btn small" data-act="scan">Try again</button></div>`;
  } else if (sc.state === "none" && !w) {
    top = `<div class="empty"><b>No wound found in the last check</b>Move the camera closer and make sure the wound is in focus and well lit.</div>`;
  }
  let body = "";
  if (w) {
    const a = w.assessment || {}, t = w.tissue || a.tissue || {}, tr = w.trend || {};
    const typ = [w.type, w.open ? "open" : "intact skin", w.site ? `at ${w.site}` : "site not identified"].filter(Boolean).join(" · ");
    const kv = [];
    if (a.length_cm != null) kv.push(["Size", `${num(a.length_cm)} × ${num(a.width_cm)} cm`], ["Area", `${num(a.area_cm2)} cm²`]);
    else kv.push(["Size", `${Math.round(a.length_px || 0)} × ${Math.round(a.width_px || 0)} px`], ["Area", "set a scale for cm"]);
    if (a.push) kv.push(["PUSH", `${a.push.total} / 17  (area ${a.push.area}, exudate ${a.push.exudate}, tissue ${a.push.tissue})`]);
    kv.push(["Exudate", w.exudate], ["Redness index", `${num(a.erythema_index)}${a.periwound_erythema ? "  raised" : ""}`], ["Confidence", num(w.confidence, 2)]);
    const tissue = TISSUE.map(([k, col]) => `<i style="width:${((t[k] || 0) * 100).toFixed(1)}%;background:${col}" title="${k} ${Math.round((t[k] || 0) * 100)}%"></i>`).join("");
    const legend = TISSUE.filter(([k]) => (t[k] || 0) >= 0.01).map(([k, col]) => `<span style="--c:${col}">${k} ${Math.round(t[k] * 100)}%</span>`).join("");
    let trend = `<span class="faint">One scan so far. A trend needs two scans a day or more apart.</span>`;
    if (tr.status && tr.status !== "insufficient data") {
      const tc = tr.status === "improving" ? "ok" : tr.status === "deteriorating" ? "bad" : "warn";
      trend = `<div class="row between"><span><span class="tag ${tc}">${esc(tr.status)}</span> <span class="mono">${tr.area_change_pct_per_week > 0 ? "+" : ""}${num(tr.area_change_pct_per_week)} %/wk</span>
        <span class="faint">· ${tr.n} scans</span></span>${spark(w.history)}</div>`;
    }
    body = `
      <div class="big">${esc(w.label)}</div>
      <div class="sub">${esc(typ)}</div>
      <div class="divider"></div>
      <div class="kv">${kv.map(([k, v]) => `<span class="k">${k}</span><span class="v mono">${esc(v)}</span>`).join("")}</div>
      <div class="divider"></div>
      <div class="muted" style="margin-bottom:6px">Wound bed</div>
      <div class="tissue">${tissue}</div><div class="legend">${legend}</div>
      <div class="divider"></div>
      <div class="muted" style="margin-bottom:6px">Healing trend</div>${trend}
      <div class="divider"></div>
      <div class="row"><button class="btn small" data-act="scan">Check again</button><button class="btn small ghost" data-act="clear_wound">Clear outline</button></div>`;
  } else if (!top) {
    body = WOUND ? `<div class="empty"><b>No wound checked yet</b>Point the camera at the wound, hold still, then press Check wound. It finds bedsores, cuts, burns, ulcers, scrapes and surgical wounds.</div>`
      : `<div class="empty"><b>No wound outlined</b>Aim the camera at the wound, hold still, then press Check wound.</div>`;
  }
  const clsLine = c.state === "unavailable"
    ? `<div class="divider"></div><div class="faint" style="word-break:break-word">Bedsore classifier unavailable: ${esc(c.detail)}</div>`
    : c.state === "off" ? `<div class="divider"></div><div class="faint">Wound models are off. Restart without --no-wound to scan.</div>` : "";
  const meta = w ? `followed live · ${w.site || "site not known"}` : "";
  const html = top + (top && body ? `<div class="divider"></div>` : "") + body + clsLine;
  if (WOUND) { setText($("wound-first-meta"), meta); setHTML($("wound-first-b"), html); }
  else { setText($("wound-meta"), meta); setHTML($("wound"), html); }
}

function renderZones() {
  const z = S.zone_loads || [];
  if (!z.length) { setHTML($("zones"), `<div class="empty">No load recorded yet. Points start counting once a position is detected.</div>`); return; }
  setHTML($("zones"), `<table class="zones">${z.slice(0, 10).map((r) => `<tr>
    <td class="n">${esc(r.name)}${r.wound ? ` <span class="tag bad">wound</span>` : ""}</td>
    <td class="m">${Math.round(r.load_min)}</td>
    <td class="b"><div class="bar ${riskClass(r.risk)}"><i style="width:${Math.min(100, r.risk * 100).toFixed(0)}%"></i></div></td></tr>`).join("")}</table>
    ${z.length > 10 ? `<div class="faint" style="margin-top:6px">${z.length - 10} more with lower load</div>` : ""}`);
}

function renderSession() {
  const st = S.settings || {};
  if (document.activeElement !== $("in-turn") && st.turn_minutes != null) $("in-turn").value = Math.round(st.turn_minutes);
  if (document.activeElement !== $("in-scale")) $("in-scale").value = st.px_per_cm ?? "";
  const sites = S.wound_sites || [];
  setHTML($("sites"), sites.length ? sites.map((s) => `<span class="site">${esc(s)}<button data-site="${esc(s)}" title="Remove">×</button></span>`).join("") : `<span class="faint">None marked</span>`);
  const opts = (S.known_sites || []).filter((s) => !sites.includes(s));
  const html = `<option value="">Mark a wound site</option>` + opts.map((s) => `<option>${esc(s)}</option>`).join("");
  if ($("in-site")._h !== html && document.activeElement !== $("in-site")) { $("in-site").innerHTML = html; $("in-site")._h = html; }
}

let matMode = localStorage.getItem("mat-mode") || "pressure";
$("mat-mode").onclick = (e) => {
  const b = e.target.closest("button[data-m]"); if (!b) return;
  matMode = b.dataset.m; localStorage.setItem("mat-mode", matMode); matView.grid = null; renderMat();
};
const HEAT_LIGHT = [[0, [244, 243, 238]], [0.25, [252, 211, 77]], [0.5, [249, 115, 22]], [0.75, [220, 38, 38]], [1, [127, 29, 29]]];
const HEAT_DARK = [[0, [32, 34, 37]], [0.25, [161, 98, 7]], [0.5, [234, 88, 12]], [0.75, [239, 68, 68]], [1, [255, 156, 146]]];
function heatColor(v) {
  const HEAT = dark ? HEAT_DARK : HEAT_LIGHT;
  v = Math.max(0, Math.min(1, v));
  for (let i = 1; i < HEAT.length; i++) {
    if (v <= HEAT[i][0]) {
      const [a, ca] = HEAT[i - 1], [b, cb] = HEAT[i], t = (v - a) / (b - a);
      return ca.map((c, k) => Math.round(c + (cb[k] - c) * t));
    }
  }
  return HEAT[HEAT.length - 1][1];
}
const LEVEL = (v) => v >= 0.66 ? ["bad", "High"] : v >= 0.35 ? ["warn", "Medium"] : v >= 0.06 ? ["ok", "Low"] : ["none", "None"];
const ZONE_ORDER = ["left hip", "sacrum", "right hip", "left thigh", "left calf", "right thigh", "left heel", "right calf", "right heel"];
const NICE = { "sacrum": "Sacrum (tailbone)" };
const matView = { grid: null, load: null, hist: [], histT: 0 };

function renderMat() {
  for (const b of $("mat-mode").children) b.classList.toggle("on", b.dataset.m === matMode);
  const m = S.mat || {}, demo = m.status === "simulated" && m.fallback, ld = m.mode === "load" ? m.sensor : null;
  $("mat-panel").classList.toggle("load", !!ld);
  const where = ld ? "1 load sensor · spots estimated from the position" : m.lower_only === false ? "whole body" : "hips to heels";
  setText($("mat-meta"), where + (m.status === "live" ? " · live" : demo ? " · demo values" : m.status === "simulated" ? " · simulator" : ""));
  $("btn-mat-zero").hidden = m.status !== "live";
  const cal = m.calibration || {};
  $("btn-mat-zero").title = ld ? "Sets the bed sensor to 0 right now. Press it with nobody in the bed."
    : `Sets every sensor to 0 right now. Use it with nobody on the mat.${cal.gain > 1.05 ? ` Weak mat: values x${cal.gain}.` : ""}`;
  setText($("mat-raw"), ld ? `Bed sensor: raw ${ld.raw ?? "--"}${ld.unit ? " " + ld.unit : ""}, noise ${ld.noise}, ${m.format || ""}` : m.format ? `Mat: ${m.format}` : "");
  const empty = $("mat-empty");
  if (!m.grid) {
    const msg = {
      off: "<b>Pressure mat off</b>Restart without --mat off to read the mat.",
      connecting: `<b>Connecting to the mat</b>${esc(m.detail || "Looking for the USB port.")}`,
      disconnected: `<b>Mat not connected</b>${esc(m.detail || "")} Plug the mat into a USB port; it connects by itself.`,
    }[m.status] || "<b>Waiting for the mat</b>";
    empty.hidden = false; setHTML(empty, msg);
    setHTML($("mat-zones"), ""); setText($("ms-peak"), "--"); setText($("ms-where"), ""); setText($("ms-long"), "--"); setText($("ms-long-where"), "");
    matView.grid = null;
    return;
  }
  empty.hidden = true;
  setText($("mat-note"), demo ? `Demo values until the mat sends data. ${m.detail || ""}`
    : ld && ld.wiring ? "The load sensor reads its limit: check the 4 wires from the sensor to the amplifier (E+, E−, A+, A−)."
    : ld && !ld.learnt && ld.ready ? "Press on the mat once: the first press shows which way the sensor goes. Start with nobody in the bed, or press Zero when it is empty."
    : "");
  if (ld) renderLoad(m, ld);
  const limit = m.load_limit || (S.posture && S.posture.interval) || 120;
  const regions = new Map((m.regions || []).map((r) => [r.name, r]));
  const names = ZONE_ORDER.filter((n) => regions.has(n)).concat([...regions.keys()].filter((n) => !ZONE_ORDER.includes(n)));
  const longest = [...regions.values()].reduce((a, r) => (!a || r.load_min > a.load_min ? r : a), null);
  setHTML($("mat-zones"), names.slice(0, 12).map((n) => {
    const r = regions.get(n), [c, t] = r.risk >= 1 ? ["bad", "Too long"] : LEVEL(r.peak);
    const tc = r.risk >= 1 ? "bad" : r.risk >= 0.75 ? "warn" : "ok";
    return `<div class="mz ${c} ${r.risk >= 0.75 && r === longest ? "long" : ""}">
      <span class="n">${esc(NICE[n] || n.charAt(0).toUpperCase() + n.slice(1))}</span>
      <span class="l">${t}</span>
      <div class="bar ${tc}"><i style="width:${Math.min(100, r.risk * 100).toFixed(0)}%"></i></div>
      <span class="t">${ld ? "est. " : ""}${Math.round(r.load_min)}/${Math.round(limit)} min</span></div>`;
  }).join(""));
  const hottest = [...regions.values()].reduce((a, r) => (!a || r.peak > a.peak ? r : a), null);
  const pk = m.peak ?? (hottest ? hottest.peak : 0);
  setText($("ms-peak"), `${Math.round(pk * 20) * 5}%`);
  setText($("ms-where"), hottest && pk >= 0.06 ? `${LEVEL(pk)[1]} · ${hottest.name}` : "Nothing pressing");
  setText($("ms-long"), longest && longest.load_min >= 1 ? mins(longest.load_min) : "0 min");
  setText($("ms-long-where"), longest && longest.load_min >= 1 ? `${longest.name} · turn at ${Math.round(limit)} min` : "");
  const now = performance.now();
  if (now - matView.histT > 1000) {                 // one point a second, 2 minutes
    matView.histT = now; matView.hist.push(pk);
    if (matView.hist.length > 120) matView.hist.shift();
    drawSpark();
  }
}

// one load sensor: how much is on the bed, in bed or not, how long since the patient moved
const lwave = { pts: [], t: 0, moves: [], lastMove: null };
function renderLoad(m, ld) {
  const v = ld.unit ? `${Number(ld.value).toFixed(Math.abs(ld.value) >= 100 ? 0 : 1)} ${ld.unit}` : `${Math.round(ld.level * 100)}%`;
  setText($("ls-value"), ld.ready ? v : "--");
  $("ls-meter").style.setProperty("--v", (ld.level || 0).toFixed(3));
  const bed = $("ls-bed");
  setHTML(bed, ld.in_bed ? `<span class="dotl on">In bed${ld.since ? ` since ${clock(ld.since)}` : ""}</span>`
    : `<span class="dotl">Bed empty${ld.left_at ? ` since ${clock(ld.left_at)}` : ""}</span>`);
  const limit = m.load_limit || 120, still = ld.still_min || 0;
  const el = $("ls-still");
  const out = !ld.in_bed && ld.left_at ? Math.max(0, Date.now() / 1000 - ld.left_at) / 60 : null;
  setText($("ls-still-k"), out === null ? "Lying still for" : "Out of bed for");
  setText(el, ld.in_bed ? mins(still) : out === null ? "--" : mins(out));
  el.className = "v " + (ld.in_bed && still >= limit ? "bad" : ld.in_bed && still >= 0.75 * limit ? "warn" : "");
  setText($("ls-move"), ld.in_bed ? (ld.last_move ? `Last moved ${clock(ld.last_move)} · ${ld.moves} move${ld.moves === 1 ? "" : "s"}` : "")
    : out === null ? "Shows once someone is in the bed" : "");
  if (ld.last_move && ld.last_move !== lwave.lastMove) { if (lwave.lastMove) lwave.moves.push(performance.now()); lwave.lastMove = ld.last_move; }
}
function drawWave(now) {
  const m = S && S.mat, ld = m && m.mode === "load" ? m.sensor : null;
  if (!ld) return;
  if (now - lwave.t >= 50) {                      // 20 points a second, one minute
    lwave.t = now; lwave.pts.push([now, ld.level || 0]);
    while (lwave.pts.length && now - lwave.pts[0][0] > 60000) lwave.pts.shift();
    while (lwave.moves.length && now - lwave.moves[0] > 60000) lwave.moves.shift();
  }
  const cv = $("ls-wave"), dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (!W || !H) return;
  if (cv.width !== Math.round(W * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  const g = cv.getContext("2d"), X = (t) => W - ((now - t) / 60000) * W, Y = (v) => H - 3 - v * (H - 8);
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  g.strokeStyle = dark ? "#3A3C41" : "#ECEBE6"; g.lineWidth = 1; g.setLineDash([3, 3]);
  g.beginPath(); g.moveTo(0, Y(0.3)); g.lineTo(W, Y(0.3)); g.stroke(); g.setLineDash([]);
  g.fillStyle = dark ? "#FBB04E" : "#B45309";
  for (const t of lwave.moves) { g.beginPath(); g.moveTo(X(t) - 4, 0); g.lineTo(X(t) + 4, 0); g.lineTo(X(t), 6); g.fill(); }
  const p = lwave.pts;
  if (p.length < 2) return;
  g.beginPath(); g.moveTo(X(p[0][0]), H);
  for (const [t, v] of p) g.lineTo(X(t), Y(v));
  g.lineTo(X(p[p.length - 1][0]), H); g.closePath();
  g.fillStyle = dark ? "rgba(122,167,255,.18)" : "rgba(37,99,235,.12)"; g.fill();
  g.beginPath(); p.forEach(([t, v], i) => (i ? g.lineTo(X(t), Y(v)) : g.moveTo(X(t), Y(v))));
  g.strokeStyle = dark ? "#7AA7FF" : "#2563EB"; g.lineWidth = 1.8; g.lineJoin = "round"; g.stroke();
}

function drawSpark() {
  const cv = $("ms-spark"), dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (!W) return;
  if (cv.width !== W * dpr) { cv.width = W * dpr; cv.height = H * dpr; }
  const g = cv.getContext("2d"), h = matView.hist;
  g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H);
  g.strokeStyle = dark ? "#3A3C41" : "#ECEBE6"; g.lineWidth = 1;
  for (const v of [0.35, 0.66]) { g.beginPath(); g.moveTo(0, H - v * (H - 4) - 2); g.lineTo(W, H - v * (H - 4) - 2); g.stroke(); }
  if (h.length < 2) return;
  const X = (i) => W - (h.length - 1 - i) * (W / 119), Y = (v) => H - v * (H - 4) - 2;
  const grad = g.createLinearGradient(0, H, 0, 0);
  grad.addColorStop(0, "#16A34A"); grad.addColorStop(0.45, "#D97706"); grad.addColorStop(0.8, "#DC2626");
  g.beginPath(); h.forEach((v, i) => (i ? g.lineTo(X(i), Y(v)) : g.moveTo(X(i), Y(v))));
  g.strokeStyle = grad; g.lineWidth = 2; g.lineJoin = "round"; g.stroke();
}

// the bed seen from above, head on the left: drawn every animation frame, easing toward the newest values
// the person lying on the mat: head at x 0, feet at x 1000, the middle of the body at y 0
const BODY = new Path2D("M0 -7L4 -19L11 -31L22 -42L34 -46L61 -45L64 -49L66 -50L73 -51L84 -48L91 -45L96 -40L112 -36L122 -31L140 -32L149 -35L155 -43L169 -78L176 -94L180 -107L182 -112L190 -121L205 -130L212 -133L226 -135L239 -135L247 -134L257 -135L277 -141L307 -146L353 -147L378 -153L396 -156L416 -156L482 -152L510 -152L552 -155L567 -150L572 -147L599 -120L600 -117L596 -115L586 -117L571 -127L566 -128L554 -127L550 -126L550 -124L555 -121L564 -121L570 -119L574 -115L575 -110L571 -108L559 -109L554 -111L534 -110L521 -114L502 -124L496 -125L483 -125L436 -114L409 -106L394 -104L356 -102L337 -98L314 -92L295 -89L292 -86L335 -77L361 -76L381 -78L418 -89L444 -93L506 -94L555 -100L621 -100L656 -96L683 -91L709 -90L731 -91L764 -98L788 -99L840 -94L878 -89L910 -82L922 -82L942 -85L951 -88L958 -93L966 -97L978 -107L984 -117L987 -119L991 -119L995 -116L999 -108L999 -79L996 -72L983 -60L979 -51L974 -47L966 -47L947 -52L932 -52L909 -54L824 -43L794 -36L773 -36L763 -38L749 -38L738 -35L723 -29L707 -26L693 -24L661 -24L636 -22L608 -18L574 -10L552 -6L536 -6L534 -3L534 2L536 5L546 5L574 9L610 17L635 21L658 23L690 23L706 25L723 29L740 35L751 37L764 37L775 35L792 35L826 42L907 53L948 51L964 47L973 46L979 50L984 61L993 69L998 74L1000 83L999 90L999 103L998 109L996 114L991 118L987 118L983 115L979 107L972 101L951 87L943 84L920 82L908 82L887 86L841 94L792 98L775 98L763 97L744 92L729 90L688 90L658 95L624 99L598 100L553 99L504 94L455 93L439 91L419 88L388 79L367 76L336 76L294 85L292 86L295 88L312 90L352 101L361 102L391 103L409 105L437 114L482 124L492 125L503 123L523 112L536 109L550 110L565 108L572 108L574 109L575 113L571 117L565 120L556 120L551 122L550 125L553 127L567 127L574 125L586 117L593 115L597 115L600 117L599 119L573 146L566 150L553 154L546 154L517 152L476 152L399 156L383 154L352 146L305 145L277 140L259 135L252 134L225 135L213 132L203 129L190 121L185 115L181 109L176 92L167 74L156 44L153 38L150 35L141 32L123 30L110 36L95 39L88 46L75 50L65 50L61 44L48 46L31 45L24 42L19 38L11 30L5 22L0 6Z");
function drawBody(g, ox, oy, bw, bh) {
  const kx = bw * 0.965 / 1000, ky = bh * 0.76 / 312;     // always as wide on the mat, so the spots stay on it
  g.save(); g.translate(ox + bw * 0.017, oy + bh / 2); g.scale(kx, ky);
  g.fillStyle = INK(.2); g.fill(BODY);
  g.strokeStyle = INK(.5); g.lineWidth = 1.3 / kx; g.lineJoin = "round"; g.stroke(BODY);
  g.restore();
}
const matOff = document.createElement("canvas");
function drawMat(dt) {
  const m = S && S.mat;
  if (!m || !m.grid) return;
  const src = matMode === "load" ? m.load.map((r) => r.map((v) => v / (m.load_limit || 120))) : m.grid;
  if (!matView.grid || matView.grid.length !== src.length || matView.grid[0].length !== src[0].length) matView.grid = src.map((r) => r.slice());
  const a = 1 - Math.exp(-dt / 0.12);
  for (let y = 0; y < src.length; y++) for (let x = 0; x < src[y].length; x++) matView.grid[y][x] += (src[y][x] - matView.grid[y][x]) * a;
  const cv = $("heat"), dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  if (!W || !H) return;
  if (cv.width !== Math.round(W * dpr) || cv.height !== Math.round(H * dpr)) { cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); }
  const rows = m.h, cols = m.w, from = m.counted_from || 0;
  // mat rows (head -> feet) run left -> right; mat columns run top -> bottom
  if (matOff.width !== rows || matOff.height !== cols) { matOff.width = rows; matOff.height = cols; }
  const og = matOff.getContext("2d"), img = og.createImageData(rows, cols);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    const v = matView.grid[r][c], col = heatColor(v), i = (c * rows + r) * 4;
    img.data[i] = col[0]; img.data[i + 1] = col[1]; img.data[i + 2] = col[2]; img.data[i + 3] = 255;
  }
  og.putImageData(img, 0, 0);
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  // a bed is long: stretch the mat to fill the box (up to 2.6x longer than wide)
  const pad = 10;
  let sy = (H - 2 * pad) / cols, sx = Math.min((W - 2 * pad) / rows, sy * 2.6 * cols / rows);
  const s = Math.min(sx, sy), bw = sx * rows, bh = sy * cols;
  const ox = (W - bw) / 2, oy = (H - bh) / 2;
  const P = (r, c) => [ox + r * sx, oy + c * sy];
  g.save();
  g.beginPath(); g.roundRect ? g.roundRect(ox, oy, bw, bh, 10) : g.rect(ox, oy, bw, bh); g.clip();
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
  g.filter = `blur(${Math.max(2, s * 0.35).toFixed(1)}px)`;
  g.drawImage(matOff, ox - sx * 0.5, oy - sy * 0.5, bw + sx, bh + sy);
  g.filter = "none";
  // upper body: shown, not counted
  if (from > 0) {
    const [x1] = P(from, 0);
    g.fillStyle = dark ? "rgba(24,25,27,.75)" : "rgba(250,249,246,.8)"; g.fillRect(ox, oy, x1 - ox, bh);
    g.strokeStyle = INK(.08); g.lineWidth = 1;
    for (let k = -bh; k < x1 - ox; k += 9) { g.beginPath(); g.moveTo(ox + k, oy + bh); g.lineTo(ox + k + bh, oy); g.stroke(); }
    g.strokeStyle = INK(.35); g.setLineDash([5, 4]); g.beginPath(); g.moveTo(x1, oy); g.lineTo(x1, oy + bh); g.stroke(); g.setLineDash([]);
    drawBody(g, ox, oy, bw, bh);
    g.save(); g.translate(ox + (x1 - ox) * 0.74, oy + bh / 2); g.rotate(-Math.PI / 2);
    g.font = "600 11px Geist, sans-serif"; g.fillStyle = INK(.45); g.textAlign = "center";
    g.fillText("HEAD · UPPER BODY", 0, -4); g.font = "400 10px Geist, sans-serif"; g.fillText("not counted", 0, 9); g.restore();
  }
  if (!(from > 0)) drawBody(g, ox, oy, bw, bh);
  // lower zones
  const longest = (m.regions || []).reduce((a, r) => (!a || r.load_min > a.load_min ? r : a), null);
  g.font = "600 10.5px Geist, sans-serif"; g.textAlign = "left";
  for (const r of m.regions || []) {
    const [c0, r0, c1, r1] = r.box, [x0, y0] = P(r0, c0), [x1, y1] = P(r1, c1);
    const [lc] = r.risk >= 1 ? ["bad"] : LEVEL(r.peak);
    const col = (dark ? { bad: "#FF7B7B", warn: "#FBB04E", ok: "rgba(74,222,128,.75)", none: INK(.22) } : { bad: "#B91C1C", warn: "#B45309", ok: "rgba(21,128,61,.75)", none: INK(.18) })[lc];
    const pulse = r === longest && r.risk >= 0.75 ? 0.5 + 0.5 * Math.sin(performance.now() / 220) : 0;
    g.strokeStyle = col; g.lineWidth = lc === "none" ? 1 : 1.6 + pulse * 2;
    g.beginPath(); g.roundRect ? g.roundRect(x0 + 2, y0 + 2, x1 - x0 - 4, y1 - y0 - 4, 5) : g.rect(x0 + 2, y0 + 2, x1 - x0 - 4, y1 - y0 - 4); g.stroke();
    if (x1 - x0 > 46 && y1 - y0 > 20) {
      g.fillStyle = INK(.62);
      g.fillText(r.name.replace("left ", "L ").replace("right ", "R "), x0 + 6, y0 + 14);
    }
  }
  // the hottest counted spot
  let best = 0, br = -1, bc = -1;
  for (let r = from; r < rows; r++) for (let c = 0; c < cols; c++) if (matView.grid[r][c] > best) { best = matView.grid[r][c]; br = r; bc = c; }
  if (best >= 0.06 && matMode === "pressure") {
    const [x, y] = P(br + 0.5, bc + 0.5), R = Math.max(7, s * 0.9);
    g.strokeStyle = "#fff"; g.lineWidth = 2.5; g.beginPath(); g.arc(x, y, R, 0, 7); g.stroke();
    g.strokeStyle = "#111"; g.lineWidth = 1.2; g.beginPath(); g.arc(x, y, R, 0, 7); g.stroke();
    const txt = `${Math.round(best * 20) * 5}%`;
    g.font = "700 12px Geist, sans-serif";
    const tw = g.measureText(txt).width + 10, tx = clamp(x + s, ox + 2, ox + bw - tw - 2), ty = clamp(y - s - 18, oy + 2, oy + bh - 20);
    g.fillStyle = "rgba(17,17,17,.82)"; g.beginPath(); g.roundRect ? g.roundRect(tx, ty, tw, 18, 4) : g.rect(tx, ty, tw, 18); g.fill();
    g.fillStyle = "#fff"; g.fillText(txt, tx + 5, ty + 13);
  }
  g.restore();
  g.font = "600 10px Geist, sans-serif"; g.fillStyle = INK(.45); g.textAlign = "right";
  g.fillText("FEET →", ox + bw - 6, oy + bh - 6); g.textAlign = "left";
  if (m.estimated) {                             // one load sensor: say plainly that the spots are worked out
    const txt = m.sensor && !m.sensor.in_bed ? "Bed empty" : `Estimated · ${pname(m.estimated_from || "supine").toLowerCase()}`;
    g.font = "600 10.5px Geist, sans-serif";
    const tw = g.measureText(txt).width + 12, tx = ox + bw - tw - 6, ty = oy + 6;
    g.fillStyle = dark ? "rgba(27,28,30,.88)" : "rgba(255,255,255,.85)"; g.beginPath(); g.roundRect ? g.roundRect(tx, ty, tw, 18, 9) : g.rect(tx, ty, tw, 18); g.fill();
    g.fillStyle = INK(.6); g.fillText(txt, tx + 6, ty + 12.5);
  }
}

function renderEvents() {
  const ev = S.events || [];
  setText($("events-meta"), ev.length ? `${ev.length} most recent` : "");
  setHTML($("events"), ev.length ? ev.map((e) => `<tr><td class="t">${clock(e.time)}</td>
    <td class="k"><span class="tag ${e.kind}">${esc(KIND[e.kind] || e.kind)}</span></td>
    <td class="x" title="${esc(e.text)}">${esc(e.text)}</td></tr>`).join("") : `<tr><td class="x faint">No events yet.</td></tr>`);
}

function syncToggles() {
  // the server starts with everything on; send the choices saved in this browser once per connection
  if (synced || !S) return;
  synced = true;
  if (S.screen && S.screen.available && S.screen.enabled !== $("l-guard-on").checked) act("guard", { value: $("l-guard-on").checked });
  if (S.hands && S.hands.state !== "off" && S.hands.enabled !== $("l-hands").checked) act("hands", { value: $("l-hands").checked });
  layoutMarkers();
  postLayout(true);
}

let lastPanels = 0, lastDrawer = 0;
function render() {
  syncToggles();
  renderTop();
  renderAlarm();
  updateFollow();
  const now = performance.now();
  if (now - lastPanels < 100) return;       // the panels 10 times a second is plenty; the drawing runs every frame
  lastPanels = now;
  renderViewport(); renderCams();
  if (S.posture) {
    renderPosition(); renderAlerts(); renderChecks(); renderMat(); renderAnimal(); renderWound();
    if (!$("drawer").hidden || now - lastDrawer > 1000) { lastDrawer = now; renderMetrics(); renderZones(); renderSession(); renderEvents(); }
  }
  if (S.screen && S.screen.available) adaptMarkers();
}

/* ---------- connection ---------- */
function connect() {
  video.src = "/stream.mjpg?" + Date.now();
  const es = new EventSource("/events");
  es.onmessage = (m) => { sseOk = true; S = JSON.parse(m.data); render(); };
  es.onerror = () => {
    sseOk = false; synced = false; lastLayout = "";
    S = Object.assign(S || {}, { camera: { state: "error", detail: "Lost connection to derma-ui. Is it still running in Terminal?", source: "" }, pointer: null });
    renderTop(); renderViewport();
    es.close();
    setTimeout(connect, 2000);
  };
}
connect();
