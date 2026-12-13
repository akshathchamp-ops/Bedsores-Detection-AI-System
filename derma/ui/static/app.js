"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/(\d) deg\b/g, "$1°").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const POSTURE_NAMES = {
  "supine": "On the back", "prone": "On the front", "left lateral": "Left side",
  "right lateral": "Right side", "sitting": "Sitting up", "unknown": "No patient detected",
};
const pname = (p) => POSTURE_NAMES[p] || p;
const nextName = (p) => (p === "left lateral" || p === "right lateral") ? `${pname(p)}, 30° tilt` : pname(p);
const KIND = { posture: "Position", scan: "Scan", alert: "Alert", wound_site: "Site", touch: "Touch", session: "Session", settings: "Settings", animal: "Animal", mat: "Mat" };
const TISSUE = [["granulation", "#C2413B"], ["slough", "#E3B341"], ["necrotic", "#2B2B2B"], ["epithelial", "#E9A6B5"], ["other", "#CFCFC9"]];
const SKELETON = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [27, 29], [28, 30], [29, 31], [30, 32]];
const RISK = (r) => r >= 1 ? "#DC2626" : r >= 0.6 ? "#D97706" : "#16A34A";
const riskClass = (r) => r >= 1 ? "bad" : r >= 0.6 ? "warn" : "ok";

let S = null;            // latest state
let sseOk = false;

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
function ago(t) {
  const d = (Date.now() / 1000 - t) / 86400;
  return d >= 1 ? `${Math.round(d)} d ago` : "today";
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

/* ---------- actions ---------- */
async function act(action, extra = {}) {
  try {
    await fetch("/api/action", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ action, ...extra }) });
  } catch (e) { /* the state stream will show the connection error */ }
}
$("btn-scan").onclick = () => act("scan");
$("btn-turn").onclick = () => act("turn");
$("btn-pause").onclick = () => act("pause", { value: !(S && S.camera && S.camera.paused) });
$("btn-site").onclick = () => { const v = $("in-site").value; if (v) act("add_site", { site: v }); };
$("in-turn").onchange = (e) => act("settings", { turn_minutes: Number(e.target.value) });
$("in-scale").onchange = (e) => act("settings", { px_per_cm: e.target.value === "" ? null : Number(e.target.value) });
$("sites").onclick = (e) => { const b = e.target.closest("button[data-site]"); if (b) act("remove_site", { site: b.dataset.site }); };
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-act]");
  if (b) act(b.dataset.act);
});

const TOGGLES = { o: "l-outline", k: "l-skeleton", z: "l-zones", w: "l-wound", l: "l-labels", m: "l-mirror", a: "l-animals" };
for (const id of Object.values(TOGGLES)) {
  const el = $(id);
  const saved = localStorage.getItem(id);
  if (saved !== null) el.checked = saved === "1";
  el.onchange = () => { localStorage.setItem(id, el.checked ? "1" : "0"); draw(); };
}
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === "s") act("scan");
  else if (k === "t") act("turn");
  else if (k === " ") { e.preventDefault(); $("btn-pause").click(); }
  else if (TOGGLES[k]) { const el = $(TOGGLES[k]); el.checked = !el.checked; el.onchange(); }
});

/* ---------- overlay ---------- */
const video = $("video"), canvas = $("overlay"), vp = $("viewport");
function imageRect() {
  const W = vp.clientWidth, H = vp.clientHeight;
  const iw = (S && S.frame && S.frame.w) || video.naturalWidth || 16, ih = (S && S.frame && S.frame.h) || video.naturalHeight || 9;
  const s = Math.min(W / iw, H / ih);
  return { x: (W - iw * s) / 2, y: (H - ih * s) / 2, w: iw * s, h: ih * s };
}
function draw() {
  const dpr = window.devicePixelRatio || 1;
  const W = vp.clientWidth, H = vp.clientHeight;
  if (canvas.width !== W * dpr || canvas.height !== H * dpr) { canvas.width = W * dpr; canvas.height = H * dpr; }
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  vp.classList.toggle("mirror", $("l-mirror").checked);
  if (!S || !S.frame) return;
  const r = imageRect(), mirror = $("l-mirror").checked;
  const P = (x, y) => [r.x + (mirror ? 1 - x : x) * r.w, r.y + y * r.h];
  const path = (pts) => { g.beginPath(); pts.forEach(([x, y], i) => { const [a, b] = P(x, y); i ? g.lineTo(a, b) : g.moveTo(a, b); }); g.closePath(); };
  const labels = $("l-labels").checked;

  if ($("l-outline").checked && S.outline && S.outline.length > 2) {
    path(S.outline);
    g.lineJoin = "round";
    g.strokeStyle = "rgba(255,255,255,.9)"; g.lineWidth = 4; g.stroke();
    g.strokeStyle = "#2563EB"; g.lineWidth = 2; g.stroke();
  }
  const lm = S.landmarks;
  if ($("l-skeleton").checked && lm) {
    g.strokeStyle = "rgba(255,255,255,.75)"; g.lineWidth = 1.5;
    for (const [a, b] of SKELETON) {
      if (lm[a][2] < 0.5 || lm[b][2] < 0.5) continue;
      g.beginPath(); g.moveTo(...P(lm[a][0], lm[a][1])); g.lineTo(...P(lm[b][0], lm[b][1])); g.stroke();
    }
    g.fillStyle = "#fff";
    for (const i of [0, 11, 12, 13, 14, 23, 24, 25, 26, 27, 28]) {
      if (lm[i][2] < 0.5) continue;
      const [x, y] = P(lm[i][0], lm[i][1]); g.beginPath(); g.arc(x, y, 2.5, 0, 7); g.fill();
    }
  }
  if ($("l-zones").checked && S.zones) {
    for (const z of S.zones) {
      const [x, y] = P(z.x, z.y), c = RISK(z.risk), R = 9;
      g.fillStyle = "rgba(17,17,17,.45)"; g.beginPath(); g.arc(x, y, R, 0, 7); g.fill();
      g.fillStyle = c; g.beginPath(); g.moveTo(x, y); g.arc(x, y, R, -Math.PI / 2, -Math.PI / 2 + Math.min(1, z.risk) * 2 * Math.PI); g.closePath(); g.fill();
      g.strokeStyle = c; g.lineWidth = 2; g.beginPath(); g.arc(x, y, R, 0, 7); g.stroke();
      if (z.wound) { g.strokeStyle = "#fff"; g.lineWidth = 1.5; g.setLineDash([3, 3]); g.beginPath(); g.arc(x, y, R + 5, 0, 7); g.stroke(); g.setLineDash([]); }
      if (labels) tagAt(g, x + 14, y - 9, `${z.name}  ${Math.round(z.load_min)}m`);
    }
  }
  const an = S.animals || {};
  if ($("l-animals").checked && an.items) {
    for (const a of an.items) {
      if (a.poly && a.poly.length > 2) {
        path(a.poly);
        g.lineJoin = "round";
        g.fillStyle = "rgba(37,99,235,.10)"; g.fill();
        g.strokeStyle = "rgba(255,255,255,.9)"; g.lineWidth = 4; g.stroke();
        g.strokeStyle = "#2563EB"; g.lineWidth = 2; g.stroke();
      } else {
        const [x1, y1] = P(a.box[0], a.box[1]), [x2, y2] = P(a.box[2], a.box[3]);
        g.strokeStyle = "#2563EB"; g.lineWidth = 2; g.strokeRect(Math.min(x1, x2), y1, Math.abs(x2 - x1), y2 - y1);
      }
      const [x1] = P(a.box[0], a.box[1]), [x2] = P(a.box[2], a.box[1]);
      const [, y] = P(0, a.box[1]);
      tagAt(g, Math.min(x1, x2), Math.max(r.y + 2, y - 22), `${a.label} · ${num(a.confidence, 2)}`, "#2563EB");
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
}
function tagAt(g, x, y, text, color) {
  g.font = "500 11px Geist, sans-serif";
  const w = g.measureText(text).width + 12;
  g.fillStyle = color || "#fff"; g.strokeStyle = color ? color : "#D6D6D0"; g.lineWidth = 1;
  g.beginPath(); g.roundRect ? g.roundRect(x, y, w, 18, 3) : g.rect(x, y, w, 18); g.fill(); g.stroke();
  g.fillStyle = color ? "#fff" : "#111"; g.fillText(text, x + 6, y + 12.5);
}
new ResizeObserver(draw).observe(vp);

/* ---------- panels ---------- */
function renderTop() {
  const cam = S.camera || {};
  const live = cam.state === "live", paused = cam.state === "paused";
  chip($("chip-cam"), live ? "live" : cam.state === "error" ? "bad" : "warn",
    live ? cam.source : paused ? `${cam.source} paused` : cam.state === "error" ? "Camera error" : "Starting camera", cam.detail);
  setText($("chip-fps"), cam.fps ? `${num(cam.fps, 1)} fps` : "-- fps");
  setText($("btn-pause").firstChild, paused ? "Resume " : "Pause ");
  const c = S.classifier || {};
  const cls = { ready: ["live", `Classifier: ${c.label} ${num(c.conf, 2)}`], loading: ["busy", "Classifier loading"],
    unavailable: ["bad", "Classifier unavailable"], off: ["", "Wound models off"] }[c.state] || ["", "Classifier"];
  chip($("chip-cls"), cls[0], cls[1], c.detail || cls[1]);
  const an = S.animals || {};
  const anc = { ready: an.items && an.items.length ? ["live", `${an.items.length === 1 ? an.items[0].label : an.items.length + " animals"} in view`] : ["", "No animal"],
    loading: ["busy", "Animal model loading"], unavailable: ["bad", "Animal model unavailable"], off: ["", "Animal model off"] }[an.state] || ["", "Animal model"];
  chip($("chip-animal"), anc[0], anc[1], an.detail || anc[1]);
  const mt = S.mat || {};
  const mtc = { live: ["live", "Mat live"], simulated: ["warn", "Mat simulated"], stale: ["warn", "Mat no data"],
    connecting: ["busy", "Mat connecting"], disconnected: ["bad", "Mat not connected"], off: ["", "Mat off"] }[mt.status] || ["", "Mat"];
  chip($("chip-mat"), mtc[0], mtc[1], mt.detail || mt.port || mtc[1]);
  const sc = S.scan || {};
  const scn = { scanning: ["busy", `Scanning ${num(sc.elapsed, 0)} s`], error: ["bad", "Scan failed"], found: ["live", `Found ${sc.detail}`],
    none: ["warn", "Nothing found"], idle: ["", "Gemma idle"] }[sc.state] || ["", "Gemma idle"];
  chip($("chip-scan"), scn[0], scn[1], sc.detail || scn[1]);
  $("btn-scan").disabled = sc.state === "scanning" || c.state === "off";
  vp.classList.toggle("scanning", sc.state === "scanning");
  if (S.frame) setText($("frame-meta"), `${S.frame.w}×${S.frame.h} · frame ${S.frame.n}`);
}

function renderViewport() {
  const cam = S.camera || {};
  const msg = $("vp-msg");
  let html = "";
  if (cam.state === "error") html = `<b>Camera unavailable</b><span>${esc(cam.detail)}</span>`;
  else if (cam.state === "starting") html = `<b>Starting camera</b><span>Loading the pose model. The first run downloads about 17 MB.</span>`;
  else if (S.posture && S.posture.raw === "unknown" && !S.landmarks && !((S.animals || {}).items || []).length) html = `<b>No patient in view</b><span>The shoulders and hips need to be visible. Check the camera angle, or fold the blanket back.</span>`;
  msg.hidden = !html;
  msg.style.background = cam.state === "live" || cam.state === "paused" ? "rgba(27,27,26,.55)" : "transparent";
  if (html) setHTML(msg, html);
  const p = S.posture;
  $("vp-tag").hidden = !p || p.label === "unknown";
  if (p) { setText($("vp-posture"), pname(p.label)); setText($("vp-conf"), num(p.confidence, 2)); }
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
  setText($("pos-meta"), p.label === "unknown" ? "" : `smoothed over 30 frames`);
  if (p.label === "unknown" && !p.minutes) {
    setHTML($("pos"), `<div class="empty"><b>No position yet</b>The position is shown once the patient has been visible for about a second.</div>`);
    return;
  }
  const frac = Math.min(1, p.minutes / p.interval);
  const cls = p.turn_due ? "bad" : frac > 0.8 ? "warn" : "ok";
  const due = p.turn_due ? `<span style="color:var(--bad)">Overdue ${mins(-p.until_turn)}</span>` : `in ${mins(p.until_turn)}`;
  const avoid = (S.wound_sites || []).length ? `<div class="faint" style="font-size:12px">Avoids ${esc(S.wound_sites.join(", "))}</div>` : "";
  setHTML($("pos"), `
    <div class="big">${esc(pname(p.label))}</div>
    <div class="sub">${p.label === "unknown" ? "Patient left the frame; timer keeps running" : `Detected ${num(p.confidence, 2)} confidence`}</div>
    <div class="divider"></div>
    <div class="kv">
      <span class="k">In position</span><span class="v mono">${hms(p.minutes)}</span>
      <span class="k">Turn due</span><span class="v">${due}</span>
      <span class="k"></span><span class="v"><div class="bar ${cls}"><i style="width:${(frac * 100).toFixed(1)}%"></i></div></span>
      <span class="k">Next position</span><span class="v">${esc(nextName(p.next))}${avoid}</span>
      <span class="k">Interval</span><span class="v mono">${Math.round(p.interval)} min</span>
    </div>`);
}

function renderAnimal() {
  const an = S.animals || {}, items = an.items || [];
  const panel = $("animal-panel");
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
  setHTML($("animal"), `
    <div class="big">${esc(an.species.charAt(0).toUpperCase() + an.species.slice(1))}</div>
    <div class="sub">${main ? `Detected ${num(main.confidence, 2)} confidence` : "Out of view; last seen recently"}</div>
    <div class="divider"></div>
    <div class="kv">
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
  setHTML($("alerts"), w.length ? w.map((x) => `<div class="alert-row">${esc(x)}</div>`).join("") : `<div class="empty">No alerts.</div>`);
}

function renderChecks() {
  const c = S.checks || [], gd = S.guide || {};
  const bad = c.filter((x) => !x.ok).length;
  setText($("checks-meta"), c.length ? (bad ? `${bad} to fix` : "all good") : "");
  const rows = c.length
    ? `<ul class="list">${c.map((x) => `<li><span class="tag ${x.ok ? "ok" : "warn"}">${x.ok ? "OK" : "Fix"}</span><span>${esc(x.text)}</span></li>`).join("")}</ul>`
    : `<div class="empty">Nothing to measure in this position yet.</div>`;
  const steps = (gd.steps || []).length
    ? `<details ${gd.turning ? "open" : ""}><summary>${gd.turning ? "Turn to " + esc(nextName(gd.posture)) : "Steps for " + esc(pname(gd.posture).toLowerCase())} (${gd.steps.length})</summary>
       <ol class="steps">${gd.steps.map((s) => `<li>${esc(s)}</li>`).join("")}</ol></details>`
    : "";
  setHTML($("checks"), rows + (steps ? `<div class="divider"></div>${steps}` : ""));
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
  let top = "";
  if (sc.state === "scanning") {
    top = `<div class="stack"><div class="row between"><b style="font-weight:500">Scanning with Gemma</b><span class="mono muted">${num(sc.elapsed, 1)} s</span></div>
      <div class="loading-bar"><i></i></div><div class="faint">Usually 5-20 s on a Mac. Keep the camera still.</div></div>`;
  } else if (sc.state === "error") {
    top = `<div class="error-box"><b style="font-weight:500">Scan failed.</b> ${esc(sc.detail)}</div>
      <div class="row" style="margin-top:8px"><button class="btn small" data-act="scan">Try again</button></div>`;
  } else if (sc.state === "none" && !w) {
    top = `<div class="empty"><b>No wound found in the last scan</b>Move the camera closer and make sure the wound is in focus.</div>`;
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
      <div class="row"><button class="btn small" data-act="scan">Rescan</button><button class="btn small ghost" data-act="clear_wound">Clear outline</button></div>`;
  } else if (!top) {
    body = `<div class="empty"><b>No wound outlined</b>Aim the camera at the wound, hold still, then press Scan wound (S).</div>`;
  }
  const clsLine = c.state === "unavailable"
    ? `<div class="divider"></div><div class="faint" style="word-break:break-word">Bedsore classifier unavailable: ${esc(c.detail)}</div>`
    : c.state === "off" ? `<div class="divider"></div><div class="faint">Wound models are off. Restart without --no-wound to scan.</div>` : "";
  setText($("wound-meta"), w ? `tracked · ${w.site || "unknown site"}` : "");
  setHTML($("wound"), top + (top && body ? `<div class="divider"></div>` : "") + body + clsLine);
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
  matMode = b.dataset.m; localStorage.setItem("mat-mode", matMode); $("mat")._h = null; renderMat();
};
const HEAT = [[0, [244, 243, 238]], [0.25, [252, 211, 77]], [0.5, [249, 115, 22]], [0.75, [220, 38, 38]], [1, [127, 29, 29]]];
function heatColor(v) {
  v = Math.max(0, Math.min(1, v));
  for (let i = 1; i < HEAT.length; i++) {
    if (v <= HEAT[i][0]) {
      const [a, ca] = HEAT[i - 1], [b, cb] = HEAT[i], t = (v - a) / (b - a);
      return ca.map((c, k) => Math.round(c + (cb[k] - c) * t));
    }
  }
  return HEAT[HEAT.length - 1][1];
}
function renderMat() {
  for (const b of $("mat-mode").children) b.classList.toggle("on", b.dataset.m === matMode);
  const m = S.mat || {};
  const el = $("mat");
  if (!m.grid) {
    const msg = {
      off: "<b>Pressure mat off</b>Restart without --mat off to read the mat.",
      connecting: `<b>Connecting to the mat</b>${esc(m.detail || "Looking for the USB serial port.")}`,
      disconnected: `<b>Mat not connected</b>${esc(m.detail || "")} Plug the mat into a USB port; it connects by itself. To try without it, run derma-ui --mat sim.`,
    }[m.status] || "<b>Waiting for the first frame</b>";
    setHTML(el, `<div class="empty">${msg}</div>`);
    return;
  }
  if (!el.querySelector("canvas")) {
    el.innerHTML = `<div class="heat"><canvas id="heat"></canvas><div class="scale"><span id="heat-lo">0</span><i></i><span id="heat-hi">255</span></div></div><div class="mat-regions"><table id="mat-table"></table></div>`;
    el._h = null;
  }
  const limit = (S.posture && S.posture.interval) || 120;
  const cells = matMode === "load" ? m.load.map((r) => r.map((v) => v / limit)) : m.grid;
  const box = el.clientHeight - 20 - 18, size = Math.max(120, Math.min(200, box));
  const cv = $("heat"), dpr = window.devicePixelRatio || 1;
  const cw = Math.round(size * m.w / Math.max(m.w, m.h)), ch = Math.round(size * m.h / Math.max(m.w, m.h));
  if (cv.width !== cw * dpr) { cv.width = cw * dpr; cv.height = ch * dpr; cv.style.width = cw + "px"; cv.style.height = ch + "px"; }
  const off = document.createElement("canvas"); off.width = m.w; off.height = m.h;
  const og = off.getContext("2d"), img = og.createImageData(m.w, m.h);
  cells.forEach((row, y) => row.forEach((v, x) => { const c = heatColor(v), i = (y * m.w + x) * 4; img.data.set([c[0], c[1], c[2], 255], i); }));
  og.putImageData(img, 0, 0);
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
  g.drawImage(off, 0, 0, cw, ch);
  const sx = cw / m.w, sy = ch / m.h;
  g.strokeStyle = "rgba(17,17,17,.18)"; g.lineWidth = 1;
  for (const r of m.regions) { const [x0, y0, x1, y1] = r.box; g.strokeRect(x0 * sx + .5, y0 * sy + .5, (x1 - x0) * sx - 1, (y1 - y0) * sy - 1); }
  const worst = m.regions[0];
  if (worst && worst.risk >= 0.75) {
    const [x0, y0, x1, y1] = worst.box;
    g.strokeStyle = "#111"; g.lineWidth = 2; g.setLineDash([4, 3]); g.strokeRect(x0 * sx + 1, y0 * sy + 1, (x1 - x0) * sx - 2, (y1 - y0) * sy - 2); g.setLineDash([]);
  }
  g.font = "500 9px Geist, sans-serif"; g.fillStyle = "rgba(17,17,17,.55)"; g.fillText("HEAD", 4, 10);
  setText($("heat-lo"), matMode === "load" ? "0 min" : "0");
  setText($("heat-hi"), matMode === "load" ? `${Math.round(limit)} min` : "255");
  setHTML($("mat-table"), `<tr class="faint"><td class="n">Region</td><td class="m">Peak</td><td class="m">Loaded</td><td>Risk</td></tr>` + m.regions.map((r) => `<tr>
    <td class="n">${esc(r.name)}</td>
    <td class="m">${Math.round(r.peak * 255)}</td>
    <td class="m">${Math.round(r.load_min)}m</td>
    <td class="b"><div class="bar ${riskClass(r.risk)}"><i style="width:${Math.min(100, r.risk * 100).toFixed(0)}%"></i></div></td></tr>`).join(""));
}

function renderEvents() {
  const ev = S.events || [];
  setText($("events-meta"), ev.length ? `${ev.length} most recent` : "");
  setHTML($("events"), ev.length ? ev.map((e) => `<tr><td class="t">${clock(e.time)}</td>
    <td class="k"><span class="tag ${e.kind}">${esc(KIND[e.kind] || e.kind)}</span></td>
    <td class="x" title="${esc(e.text)}">${esc(e.text)}</td></tr>`).join("") : `<tr><td class="x faint">No events yet.</td></tr>`);
}

function render() {
  renderTop(); renderViewport();
  if (S.posture) { renderMetrics(); renderPosition(); renderAnimal(); renderAlerts(); renderChecks(); renderWound(); renderZones(); renderSession(); renderMat(); renderEvents(); }
  draw();
}

/* ---------- connection ---------- */
function connect() {
  video.src = "/stream.mjpg?" + Date.now();
  const es = new EventSource("/events");
  es.onmessage = (m) => { sseOk = true; S = JSON.parse(m.data); render(); };
  es.onerror = () => {
    sseOk = false;
    S = Object.assign(S || {}, { camera: { state: "error", detail: "Lost connection to derma-ui. Is it still running in Terminal?", source: "" } });
    renderTop(); renderViewport();
    es.close();
    setTimeout(connect, 2000);
  };
}
connect();
