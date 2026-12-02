// Gaze Clicker overlay — camera, eye tracking, calibration, blink detection, zoom-to-click.
// Tracking, calibration and double-blink code is the same as the browser version you tuned.
import { FaceLandmarker, FilesetResolver } from "/node_modules/@mediapipe/tasks-vision/vision_bundle.mjs";
import { predictAny, poseOf } from "./gazemodel.js";

const G = window.gaze;
const $ = id => document.getElementById(id);
const video = $("cam"), dot = $("dot");
const wait = ms => new Promise(r => setTimeout(r, ms));
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const median = a => { const s = [...a].sort((x, y) => x - y); return s[s.length >> 1]; };

let settings = await G.getSettings();
let toastTimer = 0;
function toast(text, ms = 3500) {
  const t = $("toast"); t.textContent = text; t.classList.add("show");
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), ms);
}
function setStatus(text) { toast(text, 6000); G.status(text); console.log("status:", text); }
function showCam() { $("camWrap").style.display = (settings.showCam || calibrating || !model) && !paused ? "block" : "none"; }

// ---------- face model ----------
let landmarker = null, running = false, lastVideoTime = -1, stream = null, paused = false;
async function initModel() {
  if (landmarker) return;
  const fileset = await FilesetResolver.forVisionTasks("/node_modules/@mediapipe/tasks-vision/wasm");
  const opts = (d, p) => ({
    baseOptions: { modelAssetPath: p, delegate: d },
    runningMode: "VIDEO", numFaces: 1, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true
  });
  const local = "/models/face_landmarker.task";
  const remote = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";
  const path = (await fetch(local).then(r => r.ok).catch(() => false)) ? local : remote;
  try { landmarker = await FaceLandmarker.createFromOptions(fileset, opts("GPU", path)); }
  catch { landmarker = await FaceLandmarker.createFromOptions(fileset, opts("CPU", path)); }
}

// ---------- pre-trained gaze AI (runs in a background worker on a crop of your face) ----------
const ai = { worker: null, ready: false, busy: 0, backend: "", last: null, id: 0, ms: 0 };
try {
  ai.worker = new Worker("./gazeai.worker.js", { type: "module" });
  ai.worker.onmessage = e => {
    const d = e.data;
    if (d.type === "ready") { ai.ready = d.ok; ai.backend = d.backend; console.log("gaze AI:", d.ok ? "running on " + d.backend : "unavailable"); return; }
    ai.busy = 0;
    if (!d.ok) return;
    const t = performance.now(), prev = ai.last, k = prev && t - prev.t < 300 ? 0.6 : 1;   // light smoothing
    ai.last = { yaw: prev ? prev.yaw + (d.yaw - prev.yaw) * k : d.yaw, pitch: prev ? prev.pitch + (d.pitch - prev.pitch) * k : d.pitch,
                sy: d.sy ?? 0, sp: d.sp ?? 0, t };
    ai.ms = ai.ms ? ai.ms * 0.9 + d.ms * 0.1 : d.ms;
  };
  ai.worker.onerror = () => { ai.ready = false; };
} catch { ai.worker = null; }
function feedAI(L, now) {
  if (!ai.ready || !video.videoWidth) return;
  if (ai.busy && now - ai.busy < 2000) return;
  let x0 = 1, y0 = 1, x1 = 0, y1 = 0;
  for (const p of L) { if (p.x < x0) x0 = p.x; if (p.x > x1) x1 = p.x; if (p.y < y0) y0 = p.y; if (p.y > y1) y1 = p.y; }
  const W = video.videoWidth, H = video.videoHeight, mx = (x1 - x0) * 0.08, my = (y1 - y0) * 0.08;
  const sx = Math.max(0, (x0 - mx) * W), sy = Math.max(0, (y0 - my) * H);
  const sw = Math.min(W - sx, (x1 - x0 + 2 * mx) * W), sh = Math.min(H - sy, (y1 - y0 + 2 * my) * H);
  if (sw < 24 || sh < 24) return;
  ai.busy = now; const id = ++ai.id;
  createImageBitmap(video, sx, sy, sw, sh, { resizeWidth: 448, resizeHeight: 448, resizeQuality: "medium" })
    .then(bitmap => ai.worker.postMessage({ id, bitmap }, [bitmap])).catch(() => { ai.busy = 0; });
}
const aiNow = now => ai.last && now - ai.last.t < 350 ? [ai.last.yaw, ai.last.pitch, ai.last.sy, ai.last.sp] : null;

// ---------- measurements ----------
function eyeFeat(L, a, b, iris) {
  const A = L[a], B = L[b], I = L[iris];
  const ux = B.x - A.x, uy = B.y - A.y, w = Math.hypot(ux, uy) || 1e-6;
  const nx = ux / w, ny = uy / w, mx = (A.x + B.x) / 2, my = (A.y + B.y) / 2;
  const dx = I.x - mx, dy = I.y - my;
  return [(dx * nx + dy * ny) / w, (-dx * ny + dy * nx) / w];
}
// Detailed eye shape: iris centre + 4 iris edge points + 3 upper-lid + 3 lower-lid points per eye,
// in each eye's own frame (corner to corner = 1). Lets the personal neural network learn subtle cues.
const EYES = [
  { a: 33, b: 133, pts: [468, 469, 470, 471, 472, 160, 159, 158, 144, 145, 153] },
  { a: 362, b: 263, pts: [473, 474, 475, 476, 477, 385, 386, 387, 380, 374, 373] }
];
function eyeShape(L) {
  const out = [];
  for (const E of EYES) {
    const A = L[E.a], B = L[E.b], ux = B.x - A.x, uy = B.y - A.y, w = Math.hypot(ux, uy) || 1e-6;
    const nx = ux / w, ny = uy / w, mx = (A.x + B.x) / 2, my = (A.y + B.y) / 2;
    for (const i of E.pts) {
      const dx = L[i].x - mx, dy = L[i].y - my;
      out.push(+((dx * nx + dy * ny) / w).toFixed(5), +((-dx * ny + dy * nx) / w).toFixed(5));
    }
  }
  return out;
}
function measure(res) {
  const L = res.faceLandmarks[0];
  const [rx, ry] = eyeFeat(L, 33, 133, 468);
  const [lx, ly] = eyeFeat(L, 362, 263, 473);
  const bs = {};
  for (const c of res.faceBlendshapes?.[0]?.categories || []) bs[c.categoryName] = c.score;
  const g = k => bs[k] || 0;
  const m = Array.from(res.facialTransformationMatrixes?.[0]?.data || [1,0,0,0,0,1,0,0,0,0,1,0,0,0,-50,1]);
  return {
    rx, ry, lx, ly, ex: (rx + lx) / 2, ey: (ry + ly) / 2,
    hL: g("eyeLookInLeft") - g("eyeLookOutLeft"), vL: g("eyeLookUpLeft") - g("eyeLookDownLeft"),
    hR: g("eyeLookOutRight") - g("eyeLookInRight"), vR: g("eyeLookUpRight") - g("eyeLookDownRight"),
    blink: Math.min(g("eyeBlinkLeft"), g("eyeBlinkRight")),
    open: 1 - (g("eyeBlinkLeft") + g("eyeBlinkRight")) / 2,
    lm: eyeShape(L),
    nx: +L[1].x.toFixed(4), ny: +L[1].y.toFixed(4), fw: +Math.hypot(L[454].x - L[234].x, L[454].y - L[234].y).toFixed(4),
    yaw: +Math.atan2(m[8], m[10]).toFixed(4),
    m
  };
}

// ---------- gaze model (physics + learned correction, fitted in a background worker) ----------
let off = { ex: 0, ey: 0 };     // kept for old calibration files
let samples = [];               // {r, x, y, w, ep, kind}  kind: grid | head | check | recentre | click
let model = null, epoch = 0;
const fitter = new Worker("./fitworker.js", { type: "module" });
let fitSeq = 0, fitApplied = 0;
const fitWaiters = new Map();
fitter.onmessage = e => {
  const { id, M } = e.data;
  if (M && id > fitApplied) { model = M; fitApplied = id; }
  const done = fitWaiters.get(id); fitWaiters.delete(id); done?.(M);
};
function fitAsync(select = true) {
  const id = ++fitSeq;
  return new Promise(res => { fitWaiters.set(id, res); fitter.postMessage({ id, samples, prev: model, select }); });
}
let fitTimer = 0, quickFits = 0;
// while learning from clicks: quick refit of the chosen model; re-pick the best model every 10th time
function fitSoon(ms = 2500) { clearTimeout(fitTimer); fitTimer = setTimeout(() => fitAsync(++quickFits % 10 === 0), ms); }
function predict(r) { return predictAny(model, r, epoch) || [gaze.x, gaze.y]; }
function trimSamples() {
  const MAX = 48000;
  if (samples.length <= MAX) return;
  const extra = s => s.kind === "click" || s.kind === "train";
  const fixed = samples.filter(s => !extra(s));
  // keep the data balanced: drop the oldest frames from whichever (position, screen block) has the most
  const buckets = new Map();
  for (const s of samples) if (extra(s)) {
    const k = (s.pose ?? "x") + ":" + Math.floor(s.y / innerHeight * 10) * 10 + Math.floor(s.x / innerWidth * 10);
    if (!buckets.has(k)) buckets.set(k, []); buckets.get(k).push(s);
  }
  let total = samples.length - fixed.length, allowed = Math.max(0, MAX - fixed.length);
  const lists = [...buckets.values()].sort((a, b) => b.length - a.length);
  while (total > allowed) {
    lists.sort((a, b) => b.length - a.length);
    const drop = Math.min(total - allowed, Math.max(1, lists[0].length - (lists[1]?.length || 0)));
    lists[0].splice(0, drop); total -= drop;
  }
  const keep = new Set(lists.flat());
  samples = samples.filter(s => !extra(s) || keep.has(s));
}

// ---------- One Euro smoothing (steady on fixations, fast on jumps) ----------
class OneEuro {
  constructor(minCut = 1.1, beta = 0.01, dCut = 1) { Object.assign(this, { minCut, beta, dCut, x: null, dx: 0, t: 0 }); }
  a(c, dt) { const r = 2 * Math.PI * c * dt; return r / (r + 1); }
  f(v, t) {
    if (this.x === null) { this.x = v; this.t = t; return v; }
    const dt = Math.max((t - this.t) / 1000, 1e-3); this.t = t;
    const dx = (v - this.x) / dt; this.dx += this.a(this.dCut, dt) * (dx - this.dx);
    this.x += this.a(this.minCut + this.beta * Math.abs(this.dx), dt) * (v - this.x); return this.x;
  }
}
const fx = new OneEuro(), fy = new OneEuro();


// ---------- head pointer ----------
// The red dot follows where your nose points (head turn left/right = x, up/down = y), like a laser pointer.
// Setup records your straight-ahead pose and how far you turn to reach the right and bottom edges.
const headMode = () => settings.input !== "gaze";
const hx = new OneEuro(0.8, 6), hy = new OneEuro(0.8, 6);
let headPt = null, headLostAt = 0;
function headAngles(r) { const m = r.m; return { yaw: Math.atan2(m[8], m[10]), pitch: Math.atan2(m[9], m[10]) }; }
function headFrame(r, now) {
  const H = settings.head; if (!H) return null;
  const a = headAngles(r), steady = clamp(settings.headSteady || 3, 1, 5), k = settings.headRange || 1;
  hx.minCut = hy.minCut = 2.0 / steady;
  const ya = hx.f(a.yaw, now), pa = hy.f(a.pitch, now);
  const x = innerWidth / 2 + (ya - H.yaw0) * H.gx * k, y = innerHeight / 2 + (pa - H.pitch0) * H.gy * k;
  headPt = { x: clamp(x, 2, innerWidth - 2), y: clamp(y, 2, innerHeight - 2) };
  return headPt;
}
// capture a steady head pose (median of ~0.6 s once it stops moving)
async function steadyPose(minMove = 0, ref = null, timeout = 15000) {
  // steady = head angle stayed within ~1° for about half a second (time-based, so slow cameras work too)
  const t0 = performance.now(); let buf = [], lastT = 0;
  while (performance.now() - t0 < timeout) {
    await wait(40);
    if (!latest || lastFaceAt === lastT) continue;
    lastT = lastFaceAt;
    const a = headAngles(latest), t = lastFaceAt;
    if (ref && Math.hypot(a.yaw - ref.yaw, a.pitch - ref.pitch) < minMove) { buf = []; continue; }
    buf.push({ ...a, t }); buf = buf.filter(b => t - b.t <= 800);
    if (buf.length >= 3 && t - buf[0].t >= 450) {
      const sy = Math.max(...buf.map(b => b.yaw)) - Math.min(...buf.map(b => b.yaw));
      const sp = Math.max(...buf.map(b => b.pitch)) - Math.min(...buf.map(b => b.pitch));
      if (sy < 0.02 && sp < 0.02) return { yaw: median(buf.map(b => b.yaw)), pitch: median(buf.map(b => b.pitch)) };
    }
  }
  return null;
}
// full = centre + right edge + bottom edge; otherwise just re-centre
async function headSetup(full) {
  if (calibrating) return;
  calibrating = true; G.state({ calibrating: true, paused, ready: !!settings.head });
  closeZoom(); dot.style.display = "none";
  cal.style.display = "block"; hint.textContent = ""; cDot.className = "c"; cDot.style.display = "";
  try {
    if (!(await ensureFace())) { setStatus("Couldn’t see your face through the camera. Check the camera, then try again."); return; }
    place(.5, .5);
    msg.textContent = "Point your nose at the red dot (turn your head, not just your eyes) and hold still.";
    msg.classList.add("top"); msg.style.display = "block";
    const c = await steadyPose(); if (!c) { setStatus("Couldn’t get a steady view of your head — sit in good light facing the camera, then press Set up again."); return; }
    const H = { ...(settings.head || { gx: 0, gy: 0 }), yaw0: c.yaw, pitch0: c.pitch };
    if (full || !H.gx) {
      place(.95, .5);
      msg.textContent = "Now turn your head to point your nose at this dot on the right edge, and hold still.";
      const r = await steadyPose(0.05, c);
      place(.5, .95);
      msg.textContent = "Now point your nose at this dot on the bottom edge, and hold still.";
      const b = await steadyPose(0.04, c);
      // a comfortable turn reaches 90% of the way to each edge; sign comes from the direction you moved
      H.gx = r ? (0.45 * innerWidth) / (r.yaw - c.yaw) : -(0.45 * innerWidth) / 0.2;
      H.gy = b ? (0.45 * innerHeight) / (b.pitch - c.pitch) : (0.45 * innerHeight) / 0.15;
    }
    settings = await G.setSettings({ head: H });
    hx.reset?.(); hx.x = null; hy.x = null;
    setStatus("Head pointer ready: turn your head to move the dot; hold still on something to click it.");
  } finally {
    msg.style.display = "none"; msg.classList.remove("top");
    cal.style.display = "none"; calibrating = false;
    G.state({ calibrating: false, paused, ready: !!settings.head || !!model });
    showCam(); dot.style.display = "block";
  }
}

// ---------- hold-still clicking ----------
// Hold the dot still for a moment → a 3×3 grid of big squares appears over that area → hold on a square →
// it's magnified → hold on the exact spot → click. Moving away from the picture cancels.
let dwell = { t0: 0, x: 0, y: 0, armed: true, armAt: null };
function dwellRing(p, frac) {
  const r = $("dwellRing");
  if (frac <= 0) { r.style.display = "none"; return; }
  r.style.display = "block"; r.style.left = p.x + "px"; r.style.top = p.y + "px";
  r.style.setProperty("--p", Math.round(frac * 100));
}
function dwellFrame(p, now) {
  const clicking = settings.fingerClick !== false;
  if (!clicking || paused || calibrating || TR.on) { dwellRing(p, 0); dwell.t0 = 0; return; }
  const R = zoom ? 28 : 34, need = settings.dwellMs || 900;
  // after a click/cancel, wait until the dot has moved away before the next hold can start
  if (!dwell.armed) {
    if (!dwell.armAt || Math.hypot(p.x - dwell.armAt.x, p.y - dwell.armAt.y) > 60) dwell.armed = true;
    else { dwellRing(p, 0); return; }
  }
  if (!dwell.t0 || Math.hypot(p.x - dwell.x, p.y - dwell.y) > R) { dwell = { ...dwell, t0: now, x: p.x, y: p.y }; dwellRing(p, 0); return; }
  const f = (now - dwell.t0) / need;
  dwellRing({ x: dwell.x, y: dwell.y }, Math.min(1, f));
  if (f >= 1) { const at = { x: dwell.x, y: dwell.y }; dwell.t0 = 0; dwellRing(p, 0); onHold(at); }
}
function disarm(at) { dwell.armed = false; dwell.armAt = at; dwell.t0 = 0; }

// ---------- state ----------
let latest = null;
let gaze = { x: innerWidth / 2, y: innerHeight / 2 };
const history = [];   // [t, x, y]
let calibrating = false, collecting = null, blinkRec = null;
function posAt(t) {
  for (let i = history.length - 1; i >= 0; i--) if (history[i][0] <= t) return { x: history[i][1], y: history[i][2] };
  return { ...gaze };
}
// where you were looking just before the eyelids started to move (median of a short window = steadier)
function holdPoint(t) {
  const w = history.filter(h => h[0] >= t - 420 && h[0] <= t - 110);
  if (w.length >= 3) return { x: median(w.map(h => h[1])), y: median(w.map(h => h[2])) };
  return posAt(t - 160);
}


// ---------- blink handling: thresholds are personalised by the double-blink calibration ----------
const B = { onset: 0.12, close: 0.32, reopen: 0.15, minDur: 30, maxDur: 450 };
let base = 0.15, prevB = 0, phase = "open", onsetAt = 0, closedAt = 0, settleUntil = 0, hold = null;
let blinks = [], cooldownUntil = 0;
const frozen = t => phase !== "open" || t < settleUntil;
function onBlinkFrame(b, t) {
  const rel = b - base, rising = b - prevB; prevB = b;
  if (phase === "open") {
    if (rel > B.onset && (rising > 0.05 || rel > B.close * 0.85)) {
      phase = "closing"; onsetAt = t;
      if (!hold) hold = holdPoint(t);
    } else if (t >= settleUntil) {
      base += 0.04 * (b - base); base = Math.min(base, 0.55);
      hold = null;
    }
  } else if (phase === "closing") {
    if (rel > B.close) { phase = "closed"; closedAt = t; }
    else if (rel < B.onset * 0.6 || t - onsetAt > 300) { phase = "open"; settleUntil = t + 120; }
  } else if (phase === "closed") {
    if (rel < B.reopen) {
      phase = "open"; settleUntil = t + 260;
      const dur = t - closedAt;
      const win = settings.win;
      if (dur > B.minDur && dur < B.maxDur) {
        blinks = blinks.filter(x => t - x < win); blinks.push(t);
        if (blinks.length >= 2) blinks = [];   // blinks no longer click — a raised finger does else settleUntil = Math.max(settleUntil, t + win * 0.6); // keep the dot parked for the 2nd blink
      } else blinks = [];
    } else if (t - closedAt > 1500) { phase = "open"; settleUntil = t + 300; blinks = []; }
  }
}


// ---------- clicking (real Windows clicks) + zoom-grid picking ----------
function ripple(x, y) {
  const r = document.createElement("div"); r.className = "ripple";
  r.style.left = x + "px"; r.style.top = y + "px"; document.body.appendChild(r);
  setTimeout(() => r.remove(), 650);
}
async function realClick(x, y, snap) {
  ripple(x, y);
  await G.click(x, y, snap);
}
let zoom = null, zoomTimer = 0, zoomImg = null;
const zc = $("zoomCanvas");
function closeZoom() {
  zoom = null; clearTimeout(zoomTimer);
  $("zoom").style.display = "none"; $("zoomCap").style.display = "none";
  G.zoomOpen(false);
}
function panelRect() {
  const pw = Math.round(Math.min(innerWidth * 0.7, 1150)), ph = Math.round(pw * 0.625);
  return { px: Math.round((innerWidth - pw) / 2), py: Math.round((innerHeight - ph) / 2), pw, ph };
}
function drawZoom() {
  const z = zoom; if (!z || !zoomImg) return;
  const g = zc.getContext("2d");
  zc.width = z.pw; zc.height = z.ph;
  // source rectangle in the captured image (captured image covers z.src at k image-px per screen-px)
  const k = zoomImg.width / z.src.w, s = z.level === 1 ? z.src : z.sub;
  g.imageSmoothingEnabled = z.level === 1;
  g.drawImage(zoomImg, (s.x - z.src.x) * k, (s.y - z.src.y) * k, s.w * k, s.h * k, 0, 0, z.pw, z.ph);
  if (z.level === 1) {                                   // 3×3 big squares
    g.strokeStyle = "#ffffffd9"; g.lineWidth = 4;
    for (let i = 1; i < 3; i++) {
      g.beginPath(); g.moveTo(z.pw * i / 3, 0); g.lineTo(z.pw * i / 3, z.ph); g.stroke();
      g.beginPath(); g.moveTo(0, z.ph * i / 3); g.lineTo(z.pw, z.ph * i / 3); g.stroke();
    }
    g.strokeStyle = "#e5192b"; g.lineWidth = 2;
    for (let i = 1; i < 3; i++) {
      g.beginPath(); g.moveTo(z.pw * i / 3, 0); g.lineTo(z.pw * i / 3, z.ph); g.stroke();
      g.beginPath(); g.moveTo(0, z.ph * i / 3); g.lineTo(z.pw, z.ph * i / 3); g.stroke();
    }
  }
}
async function openZoom(p) {
  // area around the dot (kept on screen), captured once at full resolution
  const sw = Math.round(Math.min(innerWidth * 0.42, 720)), sh = Math.round(sw * 0.625);
  const src = { x: clamp(p.x - sw / 2, 0, innerWidth - sw), y: clamp(p.y - sh / 2, 0, innerHeight - sh), w: sw, h: sh };
  document.body.classList.add("capturing");
  await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  const url = await G.capture({ x: src.x, y: src.y, width: src.w, height: src.h });
  document.body.classList.remove("capturing");
  if (!url) { toast("Couldn’t capture the screen"); return; }
  zoomImg = await new Promise(res => { const im = new Image(); im.onload = () => res(im); im.onerror = () => res(null); im.src = url; });
  if (!zoomImg) return;
  zoom = { level: 1, src, sub: null, ...panelRect() };
  const el = $("zoom"); el.style.left = zoom.px + "px"; el.style.top = zoom.py + "px"; el.style.width = zoom.pw + "px"; el.style.height = zoom.ph + "px";
  el.style.display = "block"; drawZoom();
  const cap = $("zoomCap"); cap.textContent = "Hold still on the square with what you want · move off the picture to cancel";
  cap.style.left = zoom.px + zoom.pw / 2 + "px"; cap.style.top = zoom.py + zoom.ph + 10 + "px"; cap.style.display = "block";
  G.zoomOpen(true);
  clearTimeout(zoomTimer); zoomTimer = setTimeout(() => { if (zoom) { closeZoom(); toast("Cancelled"); } }, 15000);
}
const inPanel = (p, z, m = 0) => p.x >= z.px - m && p.x <= z.px + z.pw + m && p.y >= z.py - m && p.y <= z.py + z.ph + m;
// a hold happened at p
async function onHold(p) {
  if (paused) return;
  if (!zoom) { disarm(p); await openZoom(p); return; }
  const z = zoom;
  if (!inPanel(p, z)) { closeZoom(); disarm(p); toast("Cancelled"); return; }
  if (z.level === 1) {
    const col = clamp(Math.floor((p.x - z.px) / z.pw * 3), 0, 2), row = clamp(Math.floor((p.y - z.py) / z.ph * 3), 0, 2);
    z.sub = { x: z.src.x + col * z.src.w / 3, y: z.src.y + row * z.src.h / 3, w: z.src.w / 3, h: z.src.h / 3 };
    z.level = 2; drawZoom();
    $("zoomCap").textContent = "Now hold still exactly on what you want to click";
    clearTimeout(zoomTimer); zoomTimer = setTimeout(() => { if (zoom) { closeZoom(); toast("Cancelled"); } }, 15000);
    return;
  }
  // level 2: exact spot
  const ox = z.sub.x + (p.x - z.px) / z.pw * z.sub.w, oy = z.sub.y + (p.y - z.py) / z.ph * z.sub.h;
  closeZoom(); disarm(p);
  await realClick(ox, oy, 6);
}
if (location.hash === "#selftest") window.__gz = { onHold, zoomLevel: () => zoom && zoom.level, panel: () => zoom && { px: zoom.px, py: zoom.py, pw: zoom.pw, ph: zoom.ph, sub: zoom.sub, src: zoom.src } };
// leaving the picture for a moment cancels
let offPanelSince = 0;
function zoomWatch(p, now) {
  if (!zoom) { offPanelSince = 0; return; }
  if (inPanel(p, zoom, 40)) { offPanelSince = 0; return; }
  if (!offPanelSince) offPanelSince = now;
  if (now - offPanelSince > 1200) { closeZoom(); disarm(p); toast("Cancelled"); offPanelSince = 0; }
}

setInterval(() => clickingIndicator(), 1000);
function clickingIndicator() {
  const off = settings.fingerClick === false && !calibrating && !TR.on && !paused;
  $("clickOff").style.display = off ? "block" : "none";
}

// ---------- fine-tune nudges (Ctrl+Alt+arrows) ----------
let corrections = [];          // {x, y, dx, dy} at raw (uncorrected) positions
let nudge = { x: 0, y: 0 };    // live adjustment while keys are held
let rawPos = { x: innerWidth / 2, y: innerHeight / 2 };
const held = new Set();
function corrAt(x, y) {
  if (!corrections.length) return [0, 0];
  const s = 0.28 * Math.hypot(innerWidth, innerHeight);
  let sw = 0, sx = 0, sy = 0;
  for (const c of corrections) {
    const w = Math.exp(-((x - c.x) ** 2 + (y - c.y) ** 2) / (2 * s * s));
    sw += w; sx += w * c.dx; sy += w * c.dy;
  }
  const k = 1 / (sw + 0.15);   // far from every nudge, the effect fades out gently
  return [sx * k, sy * k];
}
function commitNudge() {
  if (!nudge.x && !nudge.y) return;
  const [cx, cy] = corrAt(rawPos.x, rawPos.y);
  const want = { dx: cx + nudge.x, dy: cy + nudge.y };
  corrections = corrections.filter(c => Math.hypot(c.x - rawPos.x, c.y - rawPos.y) > 90);
  corrections.push({ x: rawPos.x, y: rawPos.y, ...want });
  // solve so the blended correction at this spot lands exactly where you put it
  for (let i = 0; i < 4; i++) {
    const [ax, ay] = corrAt(rawPos.x, rawPos.y), c = corrections[corrections.length - 1];
    c.dx += want.dx - ax; c.dy += want.dy - ay;
  }
  nudge = { x: 0, y: 0 };
}


// ---------- calibration screens ----------
const cal = $("cal"), cDot = $("calDot"), msg = $("calMsg"), hint = $("calHint");
async function say(text, ms) { msg.textContent = text; msg.style.display = "block"; await wait(ms); msg.style.display = "none"; }
function place(px, py) { cDot.style.left = px * innerWidth + "px"; cDot.style.top = py * innerHeight + "px"; }
const add = (got, px, py, kind) => samples.push(...got.map(r => ({ r, x: px * innerWidth, y: py * innerHeight, w: 1, ep: epoch, kind })));
const faceVisible = () => performance.now() - lastFaceAt < 500;
async function waitForFace() {
  if (faceVisible()) return;
  const old = hint.textContent; hint.textContent = "Can’t see your face — look at the screen and stay in view";
  while (!faceVisible()) await wait(150);
  hint.textContent = old; await wait(300);
}
// show a dot, let the eyes settle, collect frames; redo the dot if the face was lost
async function collectDot(px, py, settle, dur, kind, cls = "c") {
  for (let attempt = 0; attempt < 3; attempt++) {
    cDot.className = cls; place(px, py);
    await waitForFace(); await wait(settle);
    if (cls === "c") cDot.classList.add("go");
    collecting = []; await wait(dur);
    const got = collecting; collecting = null;
    if (got.length >= 3) { add(got, px, py, kind); return got; }   // only redo if your face was really lost
  }
  return [];
}

// Before any calibration: big camera preview, wait until it clearly sees your face
async function ensureFace() {
  const wrap = $("camWrap");
  wrap.classList.add("big"); wrap.style.display = "block";
  msg.textContent = "Checking your camera… Make sure your whole face is in the picture and lit from the front.";
  msg.classList.add("top"); msg.style.display = "block";
  const t0 = performance.now(); let good = 0, lastT = performance.now(), restarted = false;
  while (good < 1500) {
    await wait(100);
    const now = performance.now();
    good = faceVisible() ? good + (now - lastT) : 0; lastT = now;
    if (!restarted && now - t0 > 6000 && (!video.videoWidth || video.readyState < 2)) {
      restarted = true; msg.textContent = "The camera isn’t sending a picture — restarting it…";
      try { stopCamera(); await startCamera(); } catch {}
    }
    if (now - t0 > 6000 && !faceVisible()) msg.textContent = "Can’t see your face yet. Sit in front of the screen, face the camera, and turn on a light in front of you.";
    if (now - t0 > 90000) { wrap.classList.remove("big"); msg.classList.remove("top"); msg.style.display = "none"; return false; }
  }
  msg.textContent = "Camera sees you — starting…"; await wait(900);
  msg.style.display = "none"; msg.classList.remove("top"); wrap.classList.remove("big");
  return true;
}

// Eyes: 25 dots reaching the edges, head still
async function stepEyes(label) {
  cDot.className = "c"; place(.5, .5);
  await say(`${label} — keep your head still and follow the red dot with only your eyes. Look right at its centre, even in the corners.`, 3500);
  samples = samples.filter(s => s.kind !== "grid");
  const g = [0.03, 0.27, 0.5, 0.73, 0.97], pts = [[.5, .5]];
  g.forEach((y, j) => (j % 2 ? [...g].reverse() : g).forEach(x => pts.push([x, y])));
  for (const [px, py] of pts) await collectDot(px, py, 600, 800, "grid");
}

// Head: eyes stay on the dot while a clear instruction tells you how to move
const HEAD_MOVES = ["Lean closer to the screen", "Lean back", "Move your head to the left", "Move your head to the right",
                    "Turn your head a little", "Tilt your chin up and down"];
async function stepHead(label) {
  cDot.className = "c"; place(.5, .5);
  await say(`${label} — keep your eyes on the dot. Follow the instruction at the bottom of the screen to move your head while you keep looking at the dot.`, 4500);
  samples = samples.filter(s => s.kind !== "head");
  hint.classList.add("big");
  const spots = [[.5, .5], [.15, .18], [.85, .18], [.85, .82], [.15, .82], [.5, .5]];
  for (let i = 0; i < spots.length; i++) {
    const [px, py] = spots[i];
    hint.textContent = HEAD_MOVES[i];
    await collectDot(px, py, 700, 3300, "head", "c head");
  }
  hint.classList.remove("big"); hint.textContent = "";
}

// Accuracy check: measures error, then also learns from these dots
async function stepCheck(label) {
  cDot.className = "c"; place(.5, .5);
  await say(`${label} — quick accuracy check. Sit normally and look at each dot.`, 2500);
  samples = samples.filter(s => s.kind !== "check");
  const errs = [];
  for (const [px, py] of [[.1, .9], [.9, .1], [.5, .5], [.9, .9], [.1, .1], [.5, .9]]) {
    const got = await collectDot(px, py, 700, 800, "check");
    if (got.length && model) {
      const pred = got.map(predict);
      errs.push(Math.hypot(median(pred.map(p => p[0])) - px * innerWidth, median(pred.map(p => p[1])) - py * innerHeight));
    }
  }
  return errs.length ? Math.round(median(errs)) : null;
}

// Quick re-centre: after moving the camera or your seat. New "epoch" = new camera-to-screen mapping.
async function stepRecentre() {
  epoch += 1;
  corrections = [];
  cDot.className = "c"; place(.5, .5);
  await say("Quick re-centre — sit how you want to work and look at each dot.", 2200);
  for (const [px, py] of [[.5, .5], [.08, .1], [.92, .1], [.92, .9], [.08, .9], [.5, .1], [.92, .5], [.5, .9], [.08, .5]]) {
    await collectDot(px, py, 550, 650, "recentre");
  }
}

// What each recalibration option runs
const CAL_KINDS = {
  full: "Full calibration", eyes: "Eyes", head: "Head movement", check: "Accuracy check", recentre: "Quick re‑centre"
};
async function calibrate(kind = "full") {
  if (calibrating) return;
  if (kind !== "full" && kind !== "blink" && !model) kind = "full";
  calibrating = true; G.state({ calibrating: true, paused, ready: !!model });
  closeZoom(); dot.style.display = "none";
  cal.style.display = "block"; hint.textContent = ""; cDot.className = "c"; place(.5, .5);
  let err = null, nBlinks = null, ok = true;
  faceInd.style.display = "block";
  try {
    cDot.style.display = "none";
    if (!(await ensureFace())) {
      cal.style.display = "none"; faceInd.style.display = "none"; calibrating = false; cDot.style.display = "";
      setStatus("Couldn’t see your face through the camera. Check the camera works (and nothing else is using it), then try again.");
      G.state({ calibrating: false, paused, ready: !!model }); showCam();
      return;
    }
    cDot.style.display = "";
    if (kind === "full") {
      // keep everything you've trained by clicking; the fresh calibration gets its own camera mapping
      samples = samples.filter(s => s.kind === "train" || s.kind === "click");
      epoch = samples.length ? Math.max(...samples.map(s => s.ep || 0)) + 1 : 0;
      corrections = []; model = null;
      await stepEyes("Step 1 of 3");
      await stepHead("Step 2 of 3");
      msg.textContent = "Training on your eyes…"; msg.style.display = "block";
      ok = !!(await fitAsync());
      msg.style.display = "none";
      if (ok) err = await stepCheck("Step 3 of 3");
    } else if (kind === "eyes") { await stepEyes("Eyes"); ok = !!(await fitAsync()); if (ok) err = await stepCheck("Then"); }
    else if (kind === "head") { await stepHead("Head movement"); ok = !!(await fitAsync()); if (ok) err = await stepCheck("Then"); }
    else if (kind === "recentre") { await stepRecentre(); ok = !!(await fitAsync()); }
    else if (kind === "check") { err = await stepCheck("Accuracy check"); }
    if (ok && kind !== "blink") await fitAsync();
  } finally {
    cal.style.display = "none"; hint.textContent = ""; calibrating = false; faceInd.style.display = "none";
    calPose = null;
  }
  if (!ok || (!model && kind !== "blink")) {
    setStatus("Couldn’t see your eyes clearly. Improve the lighting and try Full calibration again.");
  } else {
    if (model) revealDot();
    const parts = [`${CAL_KINDS[kind]} done`];
    if (err !== null) parts.push(`typical error ${err}px (${Math.round(100 * err / Math.hypot(innerWidth, innerHeight))}% of screen)`);
    if (model?.kind) parts.push(`using ${model.kind}` + (model.scores ? ` [test errors: ${Object.entries(model.scores).map(([k, v]) => `${k} ${v}px`).join(", ")}]` : "") +
      (ai.ready ? ` · gaze AI on ${ai.backend}, ${Math.round(ai.ms)}ms` : " · gaze AI not running"));
    setStatus(parts.join(" · ") + ".");
    saveCal();
  }
  G.state({ calibrating: false, paused, ready: !!model });
}

// After calibrating: always show the dot (even in cursor mode, briefly) and pulse it so you can find it
function revealDot() {
  if (headMode()) { dot.style.display = "block"; return; }
  fx.x = null; fy.x = null;                  // restart smoothing so it jumps straight to where you look
  dot.style.display = "block";
  dot.classList.remove("found"); void dot.offsetWidth; dot.classList.add("found");
  setTimeout(() => { dot.classList.remove("found"); if (settings.mode === "cursor") dot.style.display = "none"; }, 3500);
}

// ---------- noticing that you (or the camera) moved a lot ----------
let calPose = null, pose = null, movedSince = 0, lastMoveHint = 0;
function refPose() {
  const ref = samples.filter(s => s.ep === epoch && (s.kind === "grid" || s.kind === "recentre" || s.kind === "check"));
  if (ref.length < 20) return null;
  const P = ref.map(s => poseOf(s.r));
  return { x: median(P.map(p => p.x)), y: median(P.map(p => p.y)), z: median(P.map(p => p.z)) };
}
function watchMovement(r, now) {
  if (!model || calibrating || paused || headMode()) return;
  calPose = calPose || refPose(); if (!calPose) return;
  const p = poseOf(r);
  pose = pose ? { x: pose.x * 0.95 + p.x * 0.05, y: pose.y * 0.95 + p.y * 0.05, z: pose.z * 0.95 + p.z * 0.05 } : p;
  const far = Math.abs(pose.z - calPose.z) / Math.abs(calPose.z || 50) > 0.3 || Math.abs(pose.x - calPose.x) > 10 || Math.abs(pose.y - calPose.y) > 8;
  if (!far) { movedSince = 0; return; }
  if (!movedSince) movedSince = now;
  if (now - movedSince > 8000 && now - lastMoveHint > 180000) {
    lastMoveHint = now;
    toast("You’ve moved a lot since calibrating. If the dot is off, press Ctrl+Alt+R for a 5‑second re‑centre.", 7000);
  }
}

// ---------- endless click-training ----------
// Targets appear all over the screen. You look at one and click it; the frames from just before the
// click are labelled with the target's exact position. Each target is scored BEFORE it's learned from,
// so the accuracy shown is honest. Runs until you press Esc or Stop.
const TR = { on: false, started: false, n: 0, total: 0, target: null, shownAt: 0, frames: [], errs: [], spark: [],
             cells: null, sinceFit: 0, fitBusy: false, firstErr: null, promptTimer: 0, sel: new Set(), down: null };
const T_COLS = 10, T_ROWS = 10;   // 100 blocks
const POSTURES = ["Sit back a little further from the screen", "Lean in a little closer", "Sit normally again",
                  "Move your head a little to the left", "Move your head a little to the right", "Sit normally again",
                  "Tilt your head slightly while you keep going", "Sit normally again"];
function trainCells() {
  if (!TR.cells || TR.cells.length !== T_COLS * T_ROWS) TR.cells = Array.from({ length: T_COLS * T_ROWS }, () => ({ n: 0, err: 120 }));
  return TR.cells;
}
function cellOf(x, y) {
  const W = innerWidth, H = innerHeight;
  return clamp(Math.floor(y / H * T_ROWS), 0, T_ROWS - 1) * T_COLS + clamp(Math.floor(x / W * T_COLS), 0, T_COLS - 1);
}
function pickTarget() {
  const W = innerWidth, H = innerHeight, E = 18;   // keep the whole target on screen
  const clear = (x, y) => !(y < 75 && Math.abs(x - W / 2) < 340);
  // blocks you picked: targets only inside them (weakest blocks more often)
  if (TR.sel.size) {
    const cells = trainCells(), list = [...TR.sel];
    for (let k = 0; k < 40; k++) {
      let best = list[0], bs = -1;
      for (const i of list) { const c = cells[i], sc = (1 + c.err / 80) / (1 + c.n / 6) + Math.random() * 0.6; if (sc > bs) { bs = sc; best = i; } }
      const bx = best % T_COLS, by = Math.floor(best / T_COLS);
      const x = clamp((bx + Math.random()) * W / T_COLS, E, W - E), y = clamp((by + Math.random()) * H / T_ROWS, E, H - E);
      if (clear(x, y)) return { x, y, cell: best };
    }
  }
  // 18% of targets hug the very edges and corners (taskbar, window edges)
  if (Math.random() < 0.18) {
    for (let k = 0; k < 20; k++) {
      const side = Math.floor(Math.random() * 4), band = E + Math.random() * 0.025 * Math.min(W, H);
      const x = side === 0 ? band : side === 1 ? W - band : E + Math.random() * (W - 2 * E);
      const y = side === 2 ? band : side === 3 ? H - band : E + Math.random() * (H - 2 * E);
      if (clear(x, y)) return { x, y, cell: cellOf(x, y) };
    }
  }
  const cells = trainCells();
  let best = 0, bs = -1;
  cells.forEach((c, i) => { const sc = (1 + c.err / 80) / (1 + c.n / 4) + Math.random() * 0.35; if (sc > bs) { bs = sc; best = i; } });
  const cx = best % T_COLS, cy = Math.floor(best / T_COLS);
  let x = (cx + Math.random()) * W / T_COLS, y = (cy + Math.random()) * H / T_ROWS;
  if (!clear(x, y)) y = 80 + Math.random() * 40;
  return { x: clamp(x, E, W - E), y: clamp(y, E, H - E), cell: best };
}
function showTarget() {
  TR.target = pickTarget();
  const t = $("tTarget");
  t.style.left = TR.target.x + "px"; t.style.top = TR.target.y + "px";
  t.classList.remove("pop", "miss"); void t.offsetWidth; t.classList.add("pop");
  TR.shownAt = performance.now();
}
function trainPrompt(text, ms = 4500) {
  const p = $("tPrompt"); p.textContent = text; p.style.display = "block";
  clearTimeout(TR.promptTimer); TR.promptTimer = setTimeout(() => p.style.display = "none", ms);
}
function trainStats() {
  const last = TR.errs.slice(-30), cur = last.length ? Math.round(median(last)) : null;
  const pct = v => Math.round(100 * v / Math.hypot(innerWidth, innerHeight) * 10) / 10;
  $("tStats").innerHTML = "";
  const parts = [PG.on && POSES[PG.idx] ? `Position ${PG.idx + 1}/${POSES.length}: ${PG.counts[POSES[PG.idx].id] || 0}/${settings.posePer || 300}` : `${TR.n} this session · ${TR.total} total`, cur === null ? "accuracy: measuring…" : `accuracy now ${cur}px (${pct(cur)}% of screen)`];
  if (TR.firstErr !== null && cur !== null) parts.push(`first ever ${TR.firstErr}px`);
  $("tRegion").style.display = TR.sel.size ? "inline-block" : "none";
  drawGrid();
  $("tStats").textContent = parts.join(" · ");
  // sparkline of accuracy (lower is better)
  const c = $("tSpark"), g = c.getContext("2d"); g.clearRect(0, 0, c.width, c.height);
  const s = TR.spark; if (s.length < 2) return;
  const hi = Math.max(...s) * 1.1, lo = Math.min(...s) * 0.9;
  g.strokeStyle = "#e5192b"; g.lineWidth = 3; g.beginPath();
  s.forEach((v, i) => { const x = 4 + i * (c.width - 8) / (s.length - 1), y = 6 + (c.height - 12) * (v - lo) / ((hi - lo) || 1); i ? g.lineTo(x, y) : g.moveTo(x, y); });
  g.stroke();
}
async function trainRefit(select) {
  if (TR.fitBusy) return;
  TR.fitBusy = true;
  try { trimSamples(); await fitAsync(select); } finally { TR.fitBusy = false; }
}
function startTraining() {
  if (TR.on) return;
  if (calibrating || paused) { toast(paused ? "Resume first (Ctrl+Alt+P)." : "Finish calibrating first."); return; }
  if (!model) { toast("Do a Full calibration first, then train."); return; }
  closeZoom();
  Object.assign(TR, { on: true, started: false, n: 0, frames: [], errs: [], sinceFit: 0, down: null });   // total, map, history and focus area carry on
  $("train").style.display = "block"; $("tHelp").style.display = "block"; $("tTarget").style.display = "none";
  drawGrid();
  dot.style.display = "none";
  G.training(true); G.state({ calibrating, paused, ready: !!model, training: true });
  trainStats();
}
async function stopTraining() {
  if (!TR.on) return;
  TR.on = false;
  if (PG.on) { PG.on = false; PG.phase = ""; hidePoseScreen(); }
  $("train").style.display = "none"; $("tPrompt").style.display = "none";
  G.training(false);
  G.state({ calibrating, paused, ready: !!model, training: false });
  setStatus(`Training stopped after ${TR.n} targets — updating the model…`);
  trimSamples(); await fitAsync(true); saveCal();
  revealDot();
  const last = TR.errs.slice(-30);
  const sc = model?.scores ? ` [test errors: ${Object.entries(model.scores).map(([k, v]) => `${k} ${v}px`).join(", ")}]` : "";
  setStatus(`Training saved: ${TR.n} targets this session, ${TR.total} in total` + (last.length ? ` · accuracy ${TR.firstErr}px (first ever) → ${Math.round(median(last))}px now` : "") + ` · using ${model?.kind}${sc}`);
}
$("tStop").addEventListener("mousedown", e => { e.stopPropagation(); stopTraining(); });
$("tRegion").addEventListener("mousedown", e => { e.stopPropagation(); TR.sel.clear(); trainStats(); trainPrompt("Targets anywhere on the screen again", 2500); if (TR.started) showTarget(); });
// 10×10 blocks: colour = how accurate each block is (green good → red bad), outlined = picked for training
const tGrid = $("tGrid");
function drawGrid() {
  const W = innerWidth, H = innerHeight;
  if (tGrid.width !== W || tGrid.height !== H) { tGrid.width = W; tGrid.height = H; }
  const g = tGrid.getContext("2d"); g.clearRect(0, 0, W, H);
  const cells = trainCells(), bw = W / T_COLS, bh = H / T_ROWS;
  for (let i = 0; i < cells.length; i++) {
    const x = (i % T_COLS) * bw, y = Math.floor(i / T_COLS) * bh, c = cells[i];
    if (c.n > 0) {
      const q = clamp((c.err - 40) / 160, 0, 1);                    // 40px or better = green, 200px+ = red
      g.fillStyle = `hsla(${Math.round(130 - 130 * q)}, 70%, 50%, 0.13)`; g.fillRect(x, y, bw, bh);
    }
    if (TR.sel.has(i)) { g.fillStyle = "#e5192b1f"; g.fillRect(x, y, bw, bh); g.strokeStyle = "#e5192b"; g.lineWidth = 3; g.strokeRect(x + 1.5, y + 1.5, bw - 3, bh - 3); }
    else { g.strokeStyle = "#16181c14"; g.lineWidth = 1; g.strokeRect(x + 0.5, y + 0.5, bw, bh); }
  }
}
// clicking the target trains; clicking / dragging anywhere else picks or un-picks blocks
$("train").addEventListener("mousedown", e => {
  if (!TR.on || e.button !== 0) return;
  const onTarget = TR.started && TR.target && Math.hypot(e.clientX - TR.target.x, e.clientY - TR.target.y) <= 34;
  if (!TR.started || onTarget) { TR.down = { target: true, x: e.clientX, y: e.clientY, t: performance.now() }; return; }
  const i = cellOf(e.clientX, e.clientY), add = !TR.sel.has(i);
  TR.down = { target: false, add };
  add ? TR.sel.add(i) : TR.sel.delete(i); drawGrid(); trainStats();
});
$("train").addEventListener("mousemove", e => {
  const D = TR.down; if (!TR.on || !D || D.target) return;
  const i = cellOf(e.clientX, e.clientY);
  if (D.add ? !TR.sel.has(i) : TR.sel.has(i)) { D.add ? TR.sel.add(i) : TR.sel.delete(i); drawGrid(); }
});
$("train").addEventListener("mouseup", e => {
  const D = TR.down; TR.down = null;
  if (!TR.on || !D || e.button !== 0) return;
  if (D.target) { trainClick(D.x, D.y, D.t); return; }
  trainStats();
  if (TR.started && TR.target && TR.sel.size && !TR.sel.has(TR.target.cell)) showTarget();
  trainPrompt(TR.sel.size ? `Training ${TR.sel.size} block${TR.sel.size > 1 ? "s" : ""} — targets only appear there. “Whole screen” undoes it.` : "Targets anywhere on the screen again", 3000);
});
function trainClick(cx, cy, now) {
  if (!TR.started) { TR.started = true; $("tHelp").style.display = "none"; $("tTarget").style.display = "block"; showTarget(); return; }
  const tg = TR.target;
  if (Math.hypot(cx - tg.x, cy - tg.y) > 34) { $("tTarget").classList.add("miss"); return; }
  // frames where your eyes were on the target: after it appeared (+250ms for the eyes to arrive), up to the click
  const from = Math.max(TR.shownAt + 250, now - 900);
  if (PG.on && PG.phase !== "train") return;
  const got = TR.frames.filter(f => f.t >= from && f.t <= now - 30 && !f.fz && f.ok).map(f => f.r);
  if (got.length < 2) {
    TR.fast = (TR.fast || 0) + 1;
    if (TR.fast >= 3) { trainPrompt("Slow down a little — look at the target for a moment before clicking", 3500); TR.fast = 0; }
  } else {
    TR.fast = 0;
    // honest score first (model hasn't learned this target yet)
    const P = got.map(predict);
    const err = Math.hypot(median(P.map(p => p[0])) - tg.x, median(P.map(p => p[1])) - tg.y);
    TR.errs.push(err);
    const cell = trainCells()[tg.cell]; cell.n++; cell.err = cell.err * 0.6 + err * 0.4;
    if (TR.firstErr === null && TR.errs.length >= 5) TR.firstErr = Math.round(median(TR.errs));
    if (TR.errs.length % 10 === 0) { TR.spark.push(median(TR.errs.slice(-30))); if (TR.spark.length > 80) TR.spark.shift(); }
    // then learn from it (up to 10 frames, evenly spread)
    const keep = PG.on ? 6 : 10, step = Math.max(1, got.length / keep);
    const pose = PG.on ? POSES[PG.idx].id : undefined;
    for (let i = 0; i < got.length && i / step < keep; i += step) samples.push({ r: got[Math.floor(i)], x: tg.x, y: tg.y, w: 1, ep: epoch, kind: "train", pose });
    TR.n++; TR.total++; TR.sinceFit++;
    const big = samples.length > 20000;
    if (TR.sinceFit >= (big ? 30 : 15)) { TR.sinceFit = 0; trainRefit(TR.n % (big ? 180 : 90) < (big ? 30 : 15)); }
    if (TR.n % (big ? 60 : 20) === 0) saveCalSoon(300);         // saved often, nothing lost
    if (PG.on) { if (poseTargetDone()) { trainStats(); return; } }
    else if (TR.n % 45 === 0) trainPrompt(POSTURES[(TR.total / 45 - 1 + POSTURES.length * 10) % POSTURES.length | 0]);
  }
  trainStats();
  showTarget();
}

// ---------- position training programme ----------
// 108 sitting positions = distance × left/right × height × head turn, most likely first.
// For each one: match the position (four live bars + camera), then click targets until it has
// `per` good targets there. Drift out of position and it pauses and guides you back.
const POSE_DIMS = {
  dist: [{ t: "", f: 1, c: 0 }, { t: "sit closer", f: 1.2, c: 1 }, { t: "sit further back", f: 0.85, c: 1 }, { t: "sit much further back", f: 0.72, c: 2 }],
  side: [{ t: "", d: 0, c: 0 }, { t: "move to your left", d: 1, c: 1 }, { t: "move to your right", d: -1, c: 1 }],
  height: [{ t: "", d: 0, c: 0 }, { t: "sit lower (slouch a little)", d: 1, c: 1.2 }, { t: "sit up higher", d: -1, c: 1.2 }],
  turn: [{ t: "", d: 0, c: 0 }, { t: "turn your head to the left", d: 1, c: 1 }, { t: "turn your head to the right", d: -1, c: 1 }]
};
const POSES = (() => {
  const L = [];
  for (const a of POSE_DIMS.dist) for (const b of POSE_DIMS.side) for (const c of POSE_DIMS.height) for (const d of POSE_DIMS.turn)
    L.push({ dist: a.f, side: b.d, height: c.d, turn: d.d, cost: a.c + b.c + c.c + d.c,
             text: [a.t, b.t, c.t, d.t].filter(Boolean).join(" · ") || "sit normally, the way you usually do" });
  return L.map((p, i) => ({ ...p, id: i })).sort((x, y) => x.cost - y.cost || x.id - y.id);
})();
const SIDE = 0.12, HEIGHT = 0.07, TURN = 0.26;          // how far each move is (frame widths / radians)
const TOL = { dist: 0.06, side: 0.045, height: 0.04, turn: 0.09 };
const PG = { on: false, idx: 0, home: null, yawSign: 1, counts: {}, matchSince: 0, lostSince: 0, phase: "", ok: false };
function poseDelta(r) {
  const h = PG.home;
  return { dist: r.fw / h.fw, side: (r.nx - h.nx) / SIDE, height: (r.ny - h.ny) / HEIGHT, turn: (r.yaw - h.yaw) * PG.yawSign / TURN };
}
function poseMatch(r, P) {
  const d = poseDelta(r);
  return {
    dist: Math.abs(d.dist - P.dist) < TOL.dist * P.dist,
    side: Math.abs(d.side - P.side) * SIDE < TOL.side,
    height: Math.abs(d.height - P.height) * HEIGHT < TOL.height,
    turn: Math.abs(d.turn - P.turn) * TURN < TOL.turn, d
  };
}
// four bars: where you are (marker) vs where to be (green zone); all moving the way you move on screen
const BARS = [
  { k: "dist", lo: 0.6, hi: 1.35, l: "further", r: "closer", v: d => d.dist, z: P => [P.dist * (1 - TOL.dist), P.dist * (1 + TOL.dist)] },
  { k: "side", lo: -1.8, hi: 1.8, l: "your left", r: "your right", v: d => -d.side, z: P => [-P.side - TOL.side / SIDE, -P.side + TOL.side / SIDE] },
  { k: "height", lo: -1.8, hi: 1.8, l: "lower", r: "higher", v: d => -d.height, z: P => [-P.height - TOL.height / HEIGHT, -P.height + TOL.height / HEIGHT] },
  { k: "turn", lo: -1.8, hi: 1.8, l: "turned left", r: "turned right", v: d => -d.turn, z: P => [-P.turn - TOL.turn / TURN, -P.turn + TOL.turn / TURN] }
];
function drawBars(m, P) {
  for (const B of BARS) {
    const row = $("pb_" + B.k); if (!row) continue;
    const pos = v => clamp((v - B.lo) / (B.hi - B.lo), 0, 1) * 100;
    const [a, b] = B.z(P);
    row.querySelector(".zone").style.left = pos(a) + "%"; row.querySelector(".zone").style.width = Math.max(2, pos(b) - pos(a)) + "%";
    row.querySelector(".mark").style.left = pos(B.v(m.d)) + "%";
    row.classList.toggle("good", m[B.k]);
  }
}
const poseDone = P => (PG.counts[P.id] || 0) >= (settings.posePer || 300);
function nextPoseIdx(from = 0) {
  for (let k = 0; k < POSES.length; k++) { const i = (from + k) % POSES.length; if (!poseDone(POSES[i])) return i; }
  return -1;
}
function showPoseScreen(note = "") {
  const P = POSES[PG.idx], per = settings.posePer || 300;
  PG.phase = "match"; PG.matchSince = 0; TR.started = false;
  $("tTarget").style.display = "none"; $("tHelp").style.display = "none";
  $("pose").style.display = "block";
  $("camWrap").classList.add("big"); $("camWrap").style.display = "block";
  const done = POSES.filter(poseDone).length;
  $("poseTitle").textContent = `Position ${PG.idx + 1} of ${POSES.length}` + (note ? ` · ${note}` : "");
  $("poseText").textContent = P.text[0].toUpperCase() + P.text.slice(1);
  $("poseSub").textContent = `${PG.counts[P.id] || 0} / ${per} targets here · ${done} of ${POSES.length} positions finished · keep your eyes on the screen`;
}
function hidePoseScreen() {
  $("pose").style.display = "none"; $("camWrap").classList.remove("big"); showCam();
}
// called every frame while the programme runs
function poseFrame(r, now) {
  if (PG.phase === "home") return;
  const P = POSES[PG.idx]; if (!P) return;
  const m = poseMatch(r, P), all = m.dist && m.side && m.height && m.turn;
  PG.ok = all;
  if (PG.phase === "match") {
    drawBars(m, P);
    PG.matchSince = all ? (PG.matchSince || now) : 0;
    $("poseHint").textContent = all ? "Hold still…" : "Move until all four bars are green";
    if (all && now - PG.matchSince > 1200) {
      PG.phase = "train"; hidePoseScreen();
      TR.started = true; $("tTarget").style.display = "block"; showTarget(); trainStats();
    }
  } else if (PG.phase === "train") {
    PG.lostSince = all ? 0 : (PG.lostSince || now);
    if (!all && now - PG.lostSince > 1500) showPoseScreen("paused — you moved out of position");
  }
}
async function captureHome() {
  PG.phase = "home";
  $("pose").style.display = "block"; $("camWrap").classList.add("big"); $("camWrap").style.display = "block";
  $("poseBars").style.display = "none";
  $("poseTitle").textContent = "First: your normal position";
  $("poseText").textContent = "Sit the way you usually sit, looking at the middle of the screen";
  $("poseSub").textContent = "Hold still for a moment…"; $("poseHint").textContent = "";
  await wait(2500); await waitForFace();
  const snap = []; for (let i = 0; i < 25 && PG.on; i++) { if (latest) snap.push(latest); await wait(60); }
  if (!PG.on || snap.length < 5) return false;
  PG.home = { nx: median(snap.map(r => r.nx)), ny: median(snap.map(r => r.ny)), fw: median(snap.map(r => r.fw)), yaw: median(snap.map(r => r.yaw)) };
  // learn which way "turning left" moves the head-turn reading
  $("poseText").textContent = "Now turn your head to your LEFT (keep looking at the screen)";
  $("poseSub").textContent = "Then come back to normal";
  const t0 = performance.now();
  while (PG.on && performance.now() - t0 < 12000) {
    await wait(80);
    if (latest && Math.abs(latest.yaw - PG.home.yaw) > 0.15) { PG.yawSign = Math.sign(latest.yaw - PG.home.yaw); break; }
  }
  $("poseBars").style.display = "block";
  saveCalSoon(300);
  return PG.on;
}
async function startPoseTraining() {
  if (TR.on) return;
  startTraining(); if (!TR.on) return;
  PG.on = true; $("tHelp").style.display = "none";
  if (!PG.home && !(await captureHome())) return;
  PG.idx = nextPoseIdx(PG.idx);
  if (PG.idx < 0) { toast("Every position is finished! Raise “targets per position” in the panel to keep going."); stopTraining(); return; }
  showPoseScreen();
}
function poseTargetDone() {
  const P = POSES[PG.idx];
  PG.counts[P.id] = (PG.counts[P.id] || 0) + 1;
  if (poseDone(P)) {
    saveCalSoon(300);
    const nx = nextPoseIdx(PG.idx + 1);
    if (nx < 0) { trainPrompt("All positions finished — brilliant!", 5000); stopTraining(); return true; }
    PG.idx = nx; showPoseScreen("previous position finished ✓");
    return true;
  }
  return false;
}
$("poseSkip").addEventListener("mousedown", e => {
  e.stopPropagation();
  const nx = nextPoseIdx(PG.idx + 1); if (nx >= 0) { PG.idx = nx; showPoseScreen("skipped"); }
});
$("poseStop").addEventListener("mousedown", e => { e.stopPropagation(); stopTraining(); });

// ---------- save / load calibration ----------
let saveTimer = 0;
setInterval(() => { if (model && !calibrating) saveCal(); }, 120000);
function saveCalSoon(ms = 4000) { clearTimeout(saveTimer); saveTimer = setTimeout(saveCal, ms); }
function saveCal() {
  if (!model) return;
  const W = innerWidth, H = innerHeight;
  const data = {
    v: 2, epoch, B: { ...B }, base,
    training: { total: TR.total, cells: TR.cells, spark: TR.spark, firstErr: TR.firstErr, sel: [...TR.sel] },
    positions: { home: PG.home, yawSign: PG.yawSign, counts: PG.counts, idx: PG.idx },
    samples: samples.map(s => ({ r: s.r, x: s.x / W, y: s.y / H, w: s.w, ep: s.ep, kind: s.kind })),
    corrections: corrections.map(c => ({ x: c.x / W, y: c.y / H, dx: c.dx / W, dy: c.dy / H }))
  };
  G.saveCal(JSON.stringify(data, (k, v) => typeof v === "number" && !Number.isInteger(v) ? +v.toPrecision(6) : v));
}
async function loadCal() {
  return (await loadCalFrom(G.loadCal)) || (await loadCalFrom(G.loadCalBackup));
}
async function loadCalFrom(getter) {
  try {
    const txt = await getter(); if (!txt) return false;
    const d = JSON.parse(txt); if (!d || !d.samples?.length) return false;
    const W = innerWidth, H = innerHeight;
    if (d.B) Object.assign(B, d.B);
    if (typeof d.base === "number") base = d.base;
    epoch = d.epoch || 0;
    if (d.positions) Object.assign(PG, { home: d.positions.home || null, yawSign: d.positions.yawSign || 1, counts: d.positions.counts || {}, idx: d.positions.idx || 0 });
    if (d.training) Object.assign(TR, { total: d.training.total || 0, cells: d.training.cells || null, spark: d.training.spark || [],
                                        firstErr: d.training.firstErr ?? null, sel: new Set(d.training.sel || []) });
    samples = d.samples.map(s => ({ r: s.r, x: s.x * W, y: s.y * H, w: s.w || 1, ep: s.ep ?? 0, kind: s.kind || "grid" }));
    corrections = (d.corrections || []).map(c => ({ x: c.x * W, y: c.y * H, dx: c.dx * W, dy: c.dy * H }));
    await fitAsync();
    return !!model;
  } catch { return false; }
}

// ---------- learn from your real mouse clicks anywhere on the computer ----------
let realMoveAt = 0;
G.on("real-move", () => { realMoveAt = performance.now(); });
G.on("real-click", p => {
  if (!settings.learn || headMode() || calibrating || paused || TR.on || zoom || !latest || !model || frozen(performance.now())) return;
  const [px, py] = predict(latest);
  if (Math.hypot(px - p.x, py - p.y) > 0.25 * Math.hypot(innerWidth, innerHeight)) return; // you weren't looking there
  for (let i = 0; i < 3; i++) samples.push({ r: latest, x: p.x, y: p.y, w: 1, ep: epoch, kind: "click" });
  trimSamples(); fitSoon(); saveCalSoon(6000);
});

// ---------- main loop ----------
let lastMove = { x: -1, y: -1 }, lastFaceAt = 0;
const faceInd = $("faceInd");
function loop() {
  if (!running) return;
  const now = performance.now();
  if (!paused && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const res = landmarker.detectForVideo(video, now);
    if (res.faceLandmarks?.length) {
      const r = measure(res);
      feedAI(res.faceLandmarks[0], now);
      r.ai = aiNow(now);
      latest = r; lastFaceAt = now;
      onBlinkFrame(r.blink, now);
      watchMovement(r, now);
      if (blinkRec) blinkRec.push([now, r.blink]);
      const fz = frozen(now);
      if (collecting && !fz) collecting.push(r);
      if (TR.on && PG.on) poseFrame(r, now);
      if (TR.on) { TR.frames.push({ r, t: now, fz, ok: !PG.on || PG.ok }); while (TR.frames.length && now - TR.frames[0].t > 2500) TR.frames.shift(); }
      if (headMode() && !calibrating && !TR.on) {
        const p = headFrame(r, now);
        if (p) {
          dot.style.left = p.x + "px"; dot.style.top = p.y + "px"; dot.style.display = "block"; dot.style.opacity = "1";
          dot.classList.remove("frozen");
          zoomWatch(p, now); dwellFrame(p, now);
          if (settings.mode === "cursor" && !zoom && now - realMoveAt > 1500 && Math.hypot(p.x - lastMove.x, p.y - lastMove.y) > 2) {
            G.move(p.x, p.y); lastMove = { x: p.x, y: p.y };
          }
        }
      } else if (model && !calibrating && !TR.on) {
        if (!fz) {
          const [px, py] = predict(r);
          if (!isFinite(px) || !isFinite(py)) { requestAnimationFrame(loop); return; }
          const sx = fx.f(px, now), sy = fy.f(py, now);
          const [cx, cy] = corrAt(sx, sy);
          rawPos = { x: sx, y: sy };
          gaze.x = clamp(sx + cx + nudge.x, 2, innerWidth - 2);
          gaze.y = clamp(sy + cy + nudge.y, 2, innerHeight - 2);
          history.push([now, gaze.x, gaze.y]); while (history.length > 90) history.shift();
        }
        const p = fz && hold ? hold : gaze;
        dot.style.left = p.x + "px"; dot.style.top = p.y + "px";
        dot.classList.toggle("frozen", fz);
        if (!dot.classList.contains("found")) dot.style.display = settings.mode === "cursor" && !zoom ? "none" : "block";
        if (!fz) { zoomWatch(p, now); dwellFrame(p, now); }
        if (settings.mode === "cursor" && !fz && !zoom && now - realMoveAt > 1500 &&
            Math.hypot(p.x - lastMove.x, p.y - lastMove.y) > 2) {
          G.move(p.x, p.y); lastMove = { x: p.x, y: p.y };
        }
      }
    } else { latest = null; if (headMode() && !calibrating) dot.style.opacity = "0.35"; }
  }
  if (calibrating) { const ok = now - lastFaceAt < 500; faceInd.className = ok ? "ok" : "bad"; faceInd.textContent = ok ? "Camera sees you" : "Can’t see your face — look at the screen"; }
  requestAnimationFrame(loop);
}

// ---------- camera ----------
async function openCamera() {
  const tries = [
    { video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" } },
    { video: { width: { ideal: 640 }, height: { ideal: 480 } } },
    { video: true }
  ];
  let last;
  for (let round = 0; round < 2; round++) for (const c of tries) {
    try { return await navigator.mediaDevices.getUserMedia(c); }
    catch (e) { last = e; if (e.name === "NotAllowedError") throw e; await wait(800); }
  }
  throw last;
}
async function startCamera() {
  stream = await openCamera();
  video.srcObject = stream; await video.play();
}
function stopCamera() { stream?.getTracks().forEach(t => t.stop()); stream = null; video.srcObject = null; }

// ---------- hotkeys from the app ----------
let nudgeTimer = 0;
const NUDGE = { "nudge-up": [0, -3], "nudge-down": [0, 3], "nudge-left": [-3, 0], "nudge-right": [3, 0] };
G.on("hotkey", async k => {
  if (NUDGE[k]) {
    if (!model || calibrating || paused) return;
    nudge.x += NUDGE[k][0]; nudge.y += NUDGE[k][1];
    clearTimeout(nudgeTimer); nudgeTimer = setTimeout(() => { commitNudge(); saveCalSoon(1000); }, 450);
    return;
  }
  if (k === "cancel-zoom") { if (zoom) { closeZoom(); toast("Zoom cancelled"); } return; }
  if (k === "pause") {
    if (calibrating) return;
    paused = !paused; G.paused(paused); G.state({ calibrating, paused, ready: !!model });
    if (paused) { closeZoom(); stopCamera(); dot.style.display = "none"; setStatus("Paused — camera off. Ctrl+Alt+P to resume."); }
    else { try { await startCamera(); setStatus("Resumed."); } catch { paused = true; G.paused(true); setStatus("Camera didn’t start — close other camera apps and press Ctrl+Alt+P."); } }
    showCam(); return;
  }
  if (headMode() && (k === "recentre" || k === "recalibrate" || k === "head-setup" || k === "head-centre")) {
    if (TR.on) await stopTraining();
    await headSetup(k === "recalibrate" || k === "head-setup"); return;
  }
  const CAL = { recalibrate: "full", "cal-full": "full", "cal-eyes": "eyes", "cal-head": "head", "cal-check": "check", recentre: "recentre" };
  if (CAL[k]) {
    if (calibrating) return;
    if (TR.on) await stopTraining();
    if (paused) { toast("Resume first (Ctrl+Alt+P)."); return; }
    await calibrate(CAL[k]); showCam(); return;
  }
  if (k === "train") { TR.on ? stopTraining() : startTraining(); return; }
  if (k === "stop-training") { stopTraining(); return; }
  if (k === "train-positions") { TR.on ? stopTraining() : startPoseTraining(); return; }
  if (k === "toggle-clicking") { settings = await G.setSettings({ fingerClick: !settings.fingerClick }); clickingIndicator(); toast(settings.fingerClick ? "Clicking ON — hold the dot still to click" : "Clicking PAUSED — Ctrl+Alt+K to turn back on"); return; }
  if (k === "clear-training") {
    samples = samples.filter(s => s.kind !== "train" && s.kind !== "click");
    Object.assign(TR, { total: 0, cells: null, spark: [], firstErr: null, sel: new Set() });
    Object.assign(PG, { home: null, yawSign: 1, counts: {}, idx: 0 });
    await fitAsync(true); saveCal(); setStatus("Training data cleared. Calibration kept."); return;
  }
  if (k === "clear-nudges") { corrections = []; saveCal(); toast("Fine‑tune nudges cleared."); return; }
});
G.on("settings", s => {
  const was = headMode(); settings = s; showCam(); clickingIndicator();
  if (was && !headMode()) { if (model) revealDot(); else { dot.style.display = "none"; toast("Eye tracking needs a calibration: Control panel → Full calibration."); } }
  if (!was && headMode()) { dot.style.display = "block"; if (!settings.head) headSetup(true); else toast("Head pointer on — turn your head to move the dot; hold still to click."); }
});
G.on("toast", t => toast(t));
G.on("save-now", () => { clearTimeout(saveTimer); saveCal(); });
G.on("screen-changed", () => toast("Screen size changed — press Ctrl+Alt+C to recalibrate if the dot is off."));

// ---------- start ----------
(async () => {
  try {
    setStatus("Starting the camera…");
    await startCamera();
    showCam();
    setStatus("Loading the eye‑tracking model…");
    await initModel();
    running = true; loop();
    for (let i = 0; i < 50 && !latest; i++) await wait(100);
    const hadCal = await loadCal();
    if (headMode()) {
      dot.style.display = "block"; showCam();
      G.state({ calibrating: false, paused, ready: true });
      if (!settings.head) await headSetup(true);
      else setStatus("Head pointer ready: turn your head to move the dot; hold still on something to click it. Ctrl+Alt+R re-centres.");
    } else if (hadCal) {
      revealDot(); showCam();
      G.state({ calibrating: false, paused, ready: true });
      setStatus("Loaded your calibration. Hold the dot still on something to click it. Moved the camera? Ctrl+Alt+R re‑centres in 5 seconds.");
    } else {
      await wait(600);
      await calibrate("full"); showCam();
    }
  } catch (err) {
    const n = err?.name;
    setStatus(n === "NotReadableError" || n === "AbortError" || /timeout/i.test(err?.message || "")
      ? "Your camera isn’t responding (stuck or in use by another app). Close other camera apps, then restart Gaze Clicker."
      : n === "NotAllowedError" ? "Camera access is blocked. Turn it on in Windows Settings → Privacy & security → Camera, then restart."
      : "Couldn’t start: " + (err?.message || err));
  }
})();
