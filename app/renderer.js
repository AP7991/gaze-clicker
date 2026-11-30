// Gaze Clicker overlay — camera, eye tracking, calibration, blink detection, zoom-to-click.
// Tracking, calibration and double-blink code is the same as the browser version you tuned.
import { FaceLandmarker, FilesetResolver } from "/node_modules/@mediapipe/tasks-vision/vision_bundle.mjs";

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

// ---------- measurements ----------
function eyeFeat(L, a, b, iris) {
  const A = L[a], B = L[b], I = L[iris];
  const ux = B.x - A.x, uy = B.y - A.y, w = Math.hypot(ux, uy) || 1e-6;
  const nx = ux / w, ny = uy / w, mx = (A.x + B.x) / 2, my = (A.y + B.y) / 2;
  const dx = I.x - mx, dy = I.y - my;
  return [(dx * nx + dy * ny) / w, (-dx * ny + dy * nx) / w];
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
    m
  };
}

// Feature vector: eye-in-head signals + head pose + 3D gaze-ray hits on the screen plane.
let off = { ex: 0, ey: 0 };
function features(r) {
  const m = r.m, f = [m[8], m[9], m[10]], ax = [m[0], m[1], m[2]], ay = [m[4], m[5], m[6]], t = [m[12], m[13], m[14]];
  const ex = r.ex - off.ex, ey = r.ey - off.ey;
  const h = (r.hL + r.hR) / 2, v = (r.vL + r.vR) / 2;
  const out = [r.rx, r.ry, r.lx, r.ly, r.hL, r.vL, r.hR, r.vR, r.open, ex * ex, ey * ey, ex * ey, h * v, ey * r.open,
               f[0], f[1], t[0], t[1], t[2]];
  for (const sx of [1, -1]) for (const sy of [1, -1]) {
    const a = 2.5 * sx * ex + 0.35 * sx * h, b = 4 * sy * ey - 0.35 * sy * v;
    const d = [f[0] + a * ax[0] + b * ay[0], f[1] + a * ax[1] + b * ay[1], f[2] + a * ax[2] + b * ay[2]];
    const s = Math.abs(t[2]) / Math.max(Math.abs(d[2]), 0.2);
    out.push(s * d[0], s * d[1]);
  }
  return out;
}

// ---------- ridge regression with outlier rejection ----------
let samples = [];  // {r, x, y, w}
let model = null;
function solve(A, b) {
  const n = b.length;
  for (let i = 0; i < n; i++) {
    let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k;
    [A[i], A[p]] = [A[p], A[i]]; [b[i], b[p]] = [b[p], b[i]];
    const d = A[i][i] || 1e-9;
    for (let k = i + 1; k < n; k++) { const q = A[k][i] / d; for (let j = i; j < n; j++) A[k][j] -= q * A[i][j]; b[k] -= q * b[i]; }
  }
  const x = new Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let j = i + 1; j < n; j++) s -= A[i][j] * x[j]; x[i] = s / (A[i][i] || 1e-9); }
  return x;
}
function fitOnce(rows) {
  const d = rows[0].f.length, N = rows.length;
  const mu = new Array(d).fill(0), sd = new Array(d).fill(0);
  for (const s of rows) s.f.forEach((v, i) => mu[i] += v / N);
  for (const s of rows) s.f.forEach((v, i) => sd[i] += (v - mu[i]) ** 2 / N);
  for (let i = 0; i < d; i++) sd[i] = Math.sqrt(sd[i]) || 1;
  const D = d + 1, lam = 1.5;
  const A = Array.from({ length: D }, () => new Array(D).fill(0)), bx = new Array(D).fill(0), by = new Array(D).fill(0);
  for (const s of rows) {
    const z = [1, ...s.f.map((v, i) => (v - mu[i]) / sd[i])], w = s.w;
    for (let i = 0; i < D; i++) { bx[i] += w * z[i] * s.x; by[i] += w * z[i] * s.y; for (let j = 0; j < D; j++) A[i][j] += w * z[i] * z[j]; }
  }
  for (let i = 1; i < D; i++) A[i][i] += lam;
  return { mu, sd, bx: solve(A.map(r => r.slice()), bx.slice()), by: solve(A.map(r => r.slice()), by.slice()) };
}
function predictWith(M, f) {
  const z = [1, ...f.map((v, i) => (v - M.mu[i]) / M.sd[i])];
  let x = 0, y = 0; for (let i = 0; i < z.length; i++) { x += z[i] * M.bx[i]; y += z[i] * M.by[i]; }
  return [x, y];
}
function fit() {
  if (samples.length < 40) return;
  let rows = samples.map(s => ({ f: features(s.r), x: s.x, y: s.y, w: s.w }));
  let M = fitOnce(rows);
  const err = rows.map(s => { const [px, py] = predictWith(M, s.f); return Math.hypot(px - s.x, py - s.y); });
  const med = [...err].sort((a, b) => a - b)[err.length >> 1];
  const kept = rows.filter((_, i) => err[i] < 2.5 * med + 25);
  if (kept.length > 40) M = fitOnce(kept);
  model = M;
}
const predict = r => predictWith(model, features(r));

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
        if (blinks.length >= 2 && t > cooldownUntil && !calibrating && model && !paused) {
          const p = hold || gaze; onDoubleBlink({ ...p }); blinks = []; cooldownUntil = t + 900;
        } else settleUntil = Math.max(settleUntil, t + win * 0.6); // keep the dot parked for the 2nd blink
      } else blinks = [];
    } else if (t - closedAt > 1500) { phase = "open"; settleUntil = t + 300; blinks = []; }
  }
}


// ---------- clicking (real Windows clicks) + zoom-to-click ----------
function ripple(x, y) {
  const r = document.createElement("div"); r.className = "ripple";
  r.style.left = x + "px"; r.style.top = y + "px"; document.body.appendChild(r);
  setTimeout(() => r.remove(), 650);
}
async function realClick(x, y, snap) {
  ripple(x, y);
  await G.click(x, y, snap);
}
let zoom = null, zoomTimer = 0;
function closeZoom() {
  zoom = null; clearTimeout(zoomTimer);
  $("zoom").style.display = "none"; $("zoomCap").style.display = "none";
  G.zoomOpen(false);
}
async function openZoom(p) {
  const mag = 3;
  const pw = Math.round(Math.min(innerWidth * 0.62, 1150)), ph = Math.round(pw * 0.6);
  const rw = pw / mag, rh = ph / mag;
  const rx = clamp(p.x - rw / 2, 0, innerWidth - rw), ry = clamp(p.y - rh / 2, 0, innerHeight - rh);
  document.body.classList.add("capturing");
  await new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)));
  const url = await G.capture({ x: rx, y: ry, width: rw, height: rh });
  document.body.classList.remove("capturing");
  if (!url) { await realClick(p.x, p.y, 48); return; }
  // put the magnified view centred where you were looking (kept on screen)
  const px = clamp(p.x - pw / 2, 10, innerWidth - pw - 10), py = clamp(p.y - ph / 2, 40, innerHeight - ph - 10);
  const z = $("zoom"); z.style.left = px + "px"; z.style.top = py + "px"; z.style.width = pw + "px"; z.style.height = ph + "px";
  $("zoomImg").src = url; z.style.display = "block";
  const cap = $("zoomCap"); cap.style.left = px + pw / 2 + "px"; cap.style.top = py + ph + 8 + "px"; cap.style.display = "block";
  zoom = { rx, ry, px, py, pw, ph, mag };
  G.zoomOpen(true);
  clearTimeout(zoomTimer); zoomTimer = setTimeout(closeZoom, 9000);
}
async function onDoubleBlink(p) {
  if (paused) return;
  if (zoom) {
    const z = zoom;
    const inside = p.x >= z.px - 30 && p.x <= z.px + z.pw + 30 && p.y >= z.py - 30 && p.y <= z.py + z.ph + 30;
    closeZoom();
    if (!inside) { toast("Zoom cancelled"); return; }
    const ox = z.rx + clamp(p.x - z.px, 0, z.pw) / z.mag, oy = z.ry + clamp(p.y - z.py, 0, z.ph) / z.mag;
    await realClick(ox, oy, 14);
    return;
  }
  if (settings.zoom) await openZoom(p);
  else await realClick(p.x, p.y, 48);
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


// ---------- double-blink calibration ----------
// Records 5 double-blinks, then sets the closed/open levels, blink length and the gap between the two blinks to match you.
async function blinkStep() {
  cDot.className = "c"; place(.5, .5);
  await say("Step 3 of 4 — teach it your double‑blink. Each time the dot turns black, look at it and double‑blink the way you’ll do it to click.", 4500);
  const spots = [[.3, .35], [.7, .35], [.5, .5], [.3, .65], [.7, .65]];
  const trials = [];
  for (let i = 0; i < spots.length; i++) {
    place(...spots[i]); cDot.className = "c"; hint.textContent = "Get ready…"; await wait(1100);
    cDot.style.setProperty("background", "#16181c");
    hint.textContent = `Double‑blink now (${i + 1} of ${spots.length})`;
    blinkRec = []; await wait(2400);
    trials.push(blinkRec); blinkRec = null;
    cDot.style.removeProperty("background"); hint.textContent = "";
  }
  const durs = [], gaps = [], depths = [], bases = [];
  for (const tr of trials) {
    if (tr.length < 10) continue;
    const vals = tr.map(p => p[1]).sort((a, b) => a - b);
    const b0 = vals[Math.floor(vals.length * 0.2)], pk = vals[vals.length - 1];
    if (pk - b0 < 0.18) continue;
    const mid = b0 + 0.5 * (pk - b0), segs = []; let st = null;
    for (const [t, b] of tr) {
      if (b > mid && st === null) st = t;
      else if (b <= mid && st !== null) { segs.push([st, t]); st = null; }
    }
    if (segs.length < 2) continue;
    depths.push(pk - b0); bases.push(b0);
    durs.push(segs[0][1] - segs[0][0], segs[1][1] - segs[1][0]);
    gaps.push(segs[1][1] - segs[0][1]);
  }
  if (depths.length >= 2) {
    const depth = median(depths);
    B.close = clamp(depth * 0.5, 0.15, 0.5);   // halfway down = "closed"
    B.onset = B.close * 0.4;                   // first sign of the lids moving
    B.reopen = B.close * 0.45;
    B.minDur = clamp(Math.min(...durs) * 0.4, 20, 80);
    B.maxDur = clamp(Math.max(...durs) * 1.8, 250, 800);
    base = median(bases);
    const w = clamp(Math.round((Math.max(...gaps) * 1.5 + 150) / 50) * 50, 400, 1200);
    settings = await G.setSettings({ win: w });
  }
  return depths.length;
}


// ---------- calibration ----------
const cal = $("cal"), cDot = $("calDot"), msg = $("calMsg"), hint = $("calHint");
async function say(text, ms) { msg.textContent = text; msg.style.display = "block"; await wait(ms); msg.style.display = "none"; }
function place(px, py) { cDot.style.left = px * innerWidth + "px"; cDot.style.top = py * innerHeight + "px"; }
async function calibrate() {
  calibrating = true; model = null; samples = []; corrections = []; nudge = { x: 0, y: 0 }; dot.style.display = "none";
  cal.style.display = "block"; hint.textContent = ""; cDot.className = "c"; place(.5, .5);
  await say("Step 1 of 4 — keep your head still and follow the red dot with only your eyes. Look right at its centre, even in the corners.", 3500);

  // 25-point grid reaching the edges, snake order, centre first
  const g = [0.03, 0.27, 0.5, 0.73, 0.97];
  const pts = [[.5, .5]];
  g.forEach((y, j) => (j % 2 ? [...g].reverse() : g).forEach(x => pts.push([x, y])));
  const centre = [];
  for (const [px, py] of pts) {
    cDot.className = "c";
    place(px, py); await wait(600);
    cDot.classList.add("go");
    collecting = []; await wait(800);
    const s = collecting.map(r => ({ r, x: px * innerWidth, y: py * innerHeight, w: 1 })); collecting = null;
    samples.push(...s);
    if (px === .5 && py === .5) centre.push(...s);
  }
  if (centre.length) {
    off.ex = centre.reduce((a, s) => a + s.r.ex, 0) / centre.length;
    off.ey = centre.reduce((a, s) => a + s.r.ey, 0) / centre.length;
  }

  // head-movement step: eyes fixed, head moves -> learn to cancel the head
  cDot.className = "c"; place(.5, .5);
  await say("Step 2 of 4 — keep your eyes locked on the dot and slowly move your head around: turn left and right, tilt up and down, lean a little.", 4000);
  cDot.className = "c head";
  for (const [px, py] of [[.5, .5], [.15, .2], [.85, .2], [.85, .8], [.15, .8]]) {
    place(px, py); hint.textContent = "Eyes on the dot · slowly move your head"; await wait(700);
    collecting = []; await wait(3200);
    samples.push(...collecting.map(r => ({ r, x: px * innerWidth, y: py * innerHeight, w: 1 }))); collecting = null;
  }
  hint.textContent = "";
  fit();
  if (!model) { cal.style.display = "none"; calibrating = false; setStatus("Couldn’t see your eyes clearly. Improve the lighting and press Ctrl+Alt+C."); return; }

  // double-blink calibration
  const nBlinks = await blinkStep();

  // accuracy check (then fold those points into the model too)
  cDot.className = "c"; place(.5, .5);
  await say("Step 4 of 4 — quick accuracy check. Look at each dot.", 2200);
  const errs = [];
  for (const [px, py] of [[.1, .9], [.9, .1], [.5, .5], [.9, .9], [.1, .1]]) {
    place(px, py); await wait(700);
    collecting = []; await wait(700);
    const got = collecting; collecting = null;
    if (got.length) {
      const pred = got.map(predict), mx = pred.reduce((a, p) => a + p[0], 0) / pred.length, my = pred.reduce((a, p) => a + p[1], 0) / pred.length;
      errs.push(Math.hypot(mx - px * innerWidth, my - py * innerHeight));
      samples.push(...got.map(r => ({ r, x: px * innerWidth, y: py * innerHeight, w: 1 })));
    }
  }
  fit();
  cal.style.display = "none"; calibrating = false; dot.style.display = settings.mode === "cursor" ? "none" : "block";
  const e = errs.length ? Math.round(errs.reduce((a, b) => a + b, 0) / errs.length) : null;
  const pct = e === null ? "" : ` · Average error ${e}px (${Math.round(100 * e / Math.hypot(innerWidth, innerHeight))}% of screen)`;
  const bl = nBlinks >= 2 ? ` · Double‑blink learned (${nBlinks}/5)` : " · Double‑blink not picked up — press Ctrl+Alt+C and blink a bit firmer";
  setStatus(`Tracking${pct}${bl}.`);
}


// ---------- save / load calibration ----------
let saveTimer = 0;
setInterval(() => { if (model && !calibrating) saveCal(); }, 120000);
function saveCalSoon(ms = 4000) { clearTimeout(saveTimer); saveTimer = setTimeout(saveCal, ms); }
function saveCal() {
  if (!model) return;
  const W = innerWidth, H = innerHeight;
  const data = {
    v: 1, off, B: { ...B },
    samples: samples.slice(-4000).map(s => ({ r: s.r, x: s.x / W, y: s.y / H, w: s.w })),
    corrections: corrections.map(c => ({ x: c.x / W, y: c.y / H, dx: c.dx / W, dy: c.dy / H }))
  };
  G.saveCal(JSON.stringify(data));
}
async function loadCal() {
  return (await loadCalFrom(G.loadCal)) || (await loadCalFrom(G.loadCalBackup));
}
async function loadCalFrom(getter) {
  try {
    const txt = await getter(); if (!txt) return false;
    const d = JSON.parse(txt); if (!d || d.v !== 1 || !d.samples?.length) return false;
    const W = innerWidth, H = innerHeight;
    off = d.off; Object.assign(B, d.B);
    samples = d.samples.map(s => ({ r: s.r, x: s.x * W, y: s.y * H, w: s.w }));
    corrections = (d.corrections || []).map(c => ({ x: c.x * W, y: c.y * H, dx: c.dx * W, dy: c.dy * H }));
    fit();
    return !!model;
  } catch { return false; }
}

// ---------- learn from your real mouse clicks anywhere on the computer ----------
let realMoveAt = 0;
G.on("real-move", () => { realMoveAt = performance.now(); });
G.on("real-click", p => {
  if (!settings.learn || calibrating || paused || zoom || !latest || !model || frozen(performance.now())) return;
  const [px, py] = predict(latest);
  if (Math.hypot(px - p.x, py - p.y) > 0.25 * Math.hypot(innerWidth, innerHeight)) return; // you weren't looking there
  for (let i = 0; i < 3; i++) samples.push({ r: latest, x: p.x, y: p.y, w: 1 });
  if (samples.length > 4000) samples.splice(0, samples.length - 4000);
  fit(); saveCalSoon();
});

// ---------- main loop ----------
let lastMove = { x: -1, y: -1 };
function loop() {
  if (!running) return;
  const now = performance.now();
  if (!paused && video.readyState >= 2 && video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const res = landmarker.detectForVideo(video, now);
    if (res.faceLandmarks?.length) {
      const r = measure(res);
      latest = r;
      onBlinkFrame(r.blink, now);
      if (blinkRec) blinkRec.push([now, r.blink]);
      const fz = frozen(now);
      if (collecting && !fz) collecting.push(r);
      if (model && !calibrating) {
        if (!fz) {
          const [px, py] = predict(r);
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
        dot.style.display = settings.mode === "cursor" && !zoom ? "none" : "block";
        if (settings.mode === "cursor" && !fz && !zoom && now - realMoveAt > 1500 &&
            Math.hypot(p.x - lastMove.x, p.y - lastMove.y) > 2) {
          G.move(p.x, p.y); lastMove = { x: p.x, y: p.y };
        }
      }
    } else latest = null;
  }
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
    paused = !paused; G.paused(paused);
    if (paused) { closeZoom(); stopCamera(); dot.style.display = "none"; setStatus("Paused — camera off. Ctrl+Alt+P to resume."); }
    else { try { await startCamera(); setStatus("Resumed."); } catch { paused = true; G.paused(true); setStatus("Camera didn’t start — close other camera apps and press Ctrl+Alt+P."); } }
    showCam(); return;
  }
  if (k === "recalibrate") {
    if (calibrating || paused) return;
    closeZoom(); await runCalibration();
  }
});
G.on("settings", s => { settings = s; showCam(); if (!settings.zoom) closeZoom(); });
G.on("toast", t => toast(t));
G.on("save-now", () => { clearTimeout(saveTimer); saveCal(); });
G.on("screen-changed", () => toast("Screen size changed — press Ctrl+Alt+C to recalibrate if the dot is off."));

async function runCalibration() {
  showCam();
  await calibrate();
  showCam();
  if (model) saveCal();
}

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
    if (await loadCal()) {
      dot.style.display = "block"; showCam();
      setStatus("Loaded your calibration. Double‑blink to click · Ctrl+Alt+C to recalibrate.");
    } else {
      await wait(600);
      await runCalibration();
    }
  } catch (err) {
    const n = err?.name;
    setStatus(n === "NotReadableError" || n === "AbortError" || /timeout/i.test(err?.message || "")
      ? "Your camera isn’t responding (stuck or in use by another app). Close other camera apps, then restart Gaze Clicker."
      : n === "NotAllowedError" ? "Camera access is blocked. Turn it on in Windows Settings → Privacy & security → Camera, then restart."
      : "Couldn’t start: " + (err?.message || err));
  }
})();
