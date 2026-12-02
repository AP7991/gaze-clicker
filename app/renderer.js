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
  const MAX = 36000;
  if (samples.length <= MAX) return;
  const extra = s => s.kind === "click" || s.kind === "train";
  const fixed = samples.filter(s => !extra(s)), more = samples.filter(extra);
  samples = [...fixed, ...more.slice(-Math.max(0, MAX - fixed.length))];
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
        if (blinks.length >= 2 && BT.on) { BT.liveHits.push(t); blinks = []; }
        else if (blinks.length >= 2 && t > cooldownUntil && !calibrating && model && !paused && !TR.on) {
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
  if (paused || TR.on) return;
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

// Double-blink: records 5 double-blinks and sets the thresholds, blink length and gap to match you
async function stepBlink(label) {
  cDot.className = "c"; place(.5, .5);
  await say(`${label} — teach it your double‑blink. Each time the dot turns black, look at it and double‑blink the way you’ll do it to click.`, 4500);
  const spots = [[.3, .35], [.7, .35], [.5, .5], [.3, .65], [.7, .65]];
  const trials = [];
  for (let i = 0; i < spots.length; i++) {
    place(...spots[i]); cDot.className = "c"; await waitForFace(); hint.textContent = "Get ready…"; await wait(1100);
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
    B.close = clamp(depth * 0.5, 0.15, 0.5);
    B.onset = B.close * 0.4;
    B.reopen = B.close * 0.45;
    B.minDur = clamp(Math.min(...durs) * 0.4, 20, 80);
    B.maxDur = clamp(Math.max(...durs) * 1.8, 250, 800);
    base = median(bases);
    const w = clamp(Math.round((Math.max(...gaps) * 1.5 + 150) / 50) * 50, 400, 1200);
    settings = await G.setSettings({ win: w });
  }
  return depths.length;
}

// What each recalibration option runs
const CAL_KINDS = {
  full: "Full calibration", eyes: "Eyes", head: "Head movement", blink: "Double‑blink", check: "Accuracy check", recentre: "Quick re‑centre"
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
      await stepEyes("Step 1 of 4");
      await stepHead("Step 2 of 4");
      msg.textContent = "Training on your eyes…"; msg.style.display = "block";
      ok = !!(await fitAsync());
      msg.style.display = "none";
      if (ok) { nBlinks = await stepBlink("Step 3 of 4"); err = await stepCheck("Step 4 of 4"); }
    } else if (kind === "eyes") { await stepEyes("Eyes"); ok = !!(await fitAsync()); if (ok) err = await stepCheck("Then"); }
    else if (kind === "head") { await stepHead("Head movement"); ok = !!(await fitAsync()); if (ok) err = await stepCheck("Then"); }
    else if (kind === "recentre") { await stepRecentre(); ok = !!(await fitAsync()); }
    else if (kind === "blink") { nBlinks = await stepBlink("Double‑blink"); }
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
    if (nBlinks !== null) parts.push(nBlinks >= 2 ? `double‑blink learned (${nBlinks}/5)` : "double‑blink not picked up — try Double‑blink again, a bit firmer");
    setStatus(parts.join(" · ") + ".");
    saveCal();
  }
  G.state({ calibrating: false, paused, ready: !!model });
}

// After calibrating: always show the dot (even in cursor mode, briefly) and pulse it so you can find it
function revealDot() {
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
  if (!model || calibrating || paused) return;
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
             cells: null, sinceFit: 0, fitBusy: false, firstErr: null, promptTimer: 0, region: null, down: null };
const T_COLS = 8, T_ROWS = 5;
const POSTURES = ["Sit back a little further from the screen", "Lean in a little closer", "Sit normally again",
                  "Move your head a little to the left", "Move your head a little to the right", "Sit normally again",
                  "Tilt your head slightly while you keep going", "Sit normally again"];
function trainCells() {
  if (!TR.cells) TR.cells = Array.from({ length: T_COLS * T_ROWS }, () => ({ n: 0, err: 120 }));
  return TR.cells;
}
function inPoly(x, y, P) {
  let c = false;
  for (let i = 0, j = P.length - 1; i < P.length; j = i++)
    if ((P[i][1] > y) !== (P[j][1] > y) && x < (P[j][0] - P[i][0]) * (y - P[i][1]) / (P[j][1] - P[i][1]) + P[i][0]) c = !c;
  return c;
}
function cellOf(x, y) {
  const W = innerWidth, H = innerHeight;
  return clamp(Math.floor(y / H * T_ROWS), 0, T_ROWS - 1) * T_COLS + clamp(Math.floor(x / W * T_COLS), 0, T_COLS - 1);
}
function pickTarget() {
  const W = innerWidth, H = innerHeight, E = 18;   // keep the whole target on screen
  const clear = (x, y) => !(y < 75 && Math.abs(x - W / 2) < 340);
  // focus area drawn by you: targets only inside it
  if (TR.region) {
    const R = TR.region, xs = R.map(p => p[0]), ys = R.map(p => p[1]);
    const x0 = Math.max(E, Math.min(...xs)), x1 = Math.min(W - E, Math.max(...xs)), y0 = Math.max(E, Math.min(...ys)), y1 = Math.min(H - E, Math.max(...ys));
    for (let k = 0; k < 300; k++) {
      const x = x0 + Math.random() * (x1 - x0), y = y0 + Math.random() * (y1 - y0);
      if (inPoly(x, y, R) && clear(x, y)) return { x, y, cell: cellOf(x, y) };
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
  const mx = 0.02 * W, my = 0.03 * H;
  const cw = (W - 2 * mx) / T_COLS, ch = (H - 2 * my) / T_ROWS;
  let x = mx + (cx + Math.random()) * cw, y = my + (cy + Math.random()) * ch;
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
  const parts = [`${TR.n} this session · ${TR.total} total`, cur === null ? "accuracy: measuring…" : `accuracy now ${cur}px (${pct(cur)}% of screen)`];
  if (TR.firstErr !== null && cur !== null) parts.push(`first ever ${TR.firstErr}px`);
  $("tRegion").style.display = TR.region ? "inline-block" : "none";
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
  if (TR.on || BT.on) return;
  if (calibrating || paused) { toast(paused ? "Resume first (Ctrl+Alt+P)." : "Finish calibrating first."); return; }
  if (!model) { toast("Do a Full calibration first, then train."); return; }
  closeZoom();
  Object.assign(TR, { on: true, started: false, n: 0, frames: [], errs: [], sinceFit: 0, down: null });   // total, map, history and focus area carry on
  $("train").style.display = "block"; $("tHelp").style.display = "block"; $("tTarget").style.display = "none";
  drawRegion();
  dot.style.display = "none";
  G.training(true); G.state({ calibrating, paused, ready: !!model, training: true });
  trainStats();
}
async function stopTraining() {
  if (!TR.on) return;
  TR.on = false;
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
$("tRegion").addEventListener("mousedown", e => { e.stopPropagation(); TR.region = null; drawRegion(); trainStats(); trainPrompt("Targets anywhere on the screen again", 2500); });
const tDraw = $("tDraw");
function drawRegion(live) {
  tDraw.width = innerWidth; tDraw.height = innerHeight;
  const g = tDraw.getContext("2d"); g.clearRect(0, 0, tDraw.width, tDraw.height);
  const P = live || TR.region; if (!P || P.length < 2) return;
  g.beginPath(); P.forEach((p, i) => i ? g.lineTo(p[0], p[1]) : g.moveTo(p[0], p[1]));
  if (!live) { g.closePath(); g.fillStyle = "#e5192b14"; g.fill(); }
  g.setLineDash(live ? [] : [10, 8]); g.lineWidth = 3; g.strokeStyle = "#e5192b"; g.stroke();
}
$("train").addEventListener("mousedown", e => {
  if (!TR.on || e.button !== 0) return;
  TR.down = { x: e.clientX, y: e.clientY, t: performance.now(), path: [[e.clientX, e.clientY]], drawing: false };
});
$("train").addEventListener("mousemove", e => {
  const D = TR.down; if (!TR.on || !D) return;
  if (!D.drawing && Math.hypot(e.clientX - D.x, e.clientY - D.y) > 18) D.drawing = true;
  if (D.drawing) { D.path.push([e.clientX, e.clientY]); drawRegion(D.path); }
});
$("train").addEventListener("mouseup", e => {
  const D = TR.down; TR.down = null;
  if (!TR.on || !D || e.button !== 0) return;
  if (D.drawing) {
    const xs = D.path.map(p => p[0]), ys = D.path.map(p => p[1]);
    if (D.path.length > 8 && Math.max(...xs) - Math.min(...xs) > 50 && Math.max(...ys) - Math.min(...ys) > 30) {
      TR.region = D.path; trainPrompt("Focus area set — targets will appear inside it. “Whole screen” undoes it.", 3500);
      if (TR.started) showTarget();
    }
    drawRegion(); trainStats(); return;
  }
  trainClick(D.x, D.y, D.t);
});
function trainClick(cx, cy, now) {
  if (!TR.started) { TR.started = true; $("tHelp").style.display = "none"; $("tTarget").style.display = "block"; showTarget(); return; }
  const tg = TR.target;
  if (Math.hypot(cx - tg.x, cy - tg.y) > 34) { $("tTarget").classList.add("miss"); return; }
  // frames where your eyes were on the target: after it appeared (+250ms for the eyes to arrive), up to the click
  const from = Math.max(TR.shownAt + 250, now - 900);
  const got = TR.frames.filter(f => f.t >= from && f.t <= now - 30 && !f.fz).map(f => f.r);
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
    const step = Math.max(1, got.length / 10);
    for (let i = 0; i < got.length && i / step < 10; i += step) samples.push({ r: got[Math.floor(i)], x: tg.x, y: tg.y, w: 1, ep: epoch, kind: "train" });
    TR.n++; TR.total++; TR.sinceFit++;
    if (TR.sinceFit >= 15) { TR.sinceFit = 0; trainRefit(TR.n % 90 < 15); }
    if (TR.n % 20 === 0) saveCalSoon(300);                    // saved often, nothing lost
    if (TR.n % 45 === 0) trainPrompt(POSTURES[(TR.total / 45 - 1 + POSTURES.length * 10) % POSTURES.length | 0]);
  }
  trainStats();
  showTarget();
}

// ---------- endless double-blink training ----------
// Alternates "double-blink now" with "blink once normally" / "just relax", records your eyelid signal,
// and tunes the detector so it catches your double-blinks but ignores ordinary blinks.
// Live ✓/✗ after every try. Runs until you stop; every recording is kept for next time.
const BT = { on: false, traces: [], liveHits: [], results: [], k: 0 };
function simDetect(tr, P, win, startT) {
  let base = median(tr.slice(0, 8).map(p => p[1])), prev = tr[0][1], phase = "open", onsetAt = 0, closedAt = 0, settle = 0, bl = [], hits = 0;
  for (const [t, b] of tr) {
    const rel = b - base, rising = b - prev; prev = b;
    if (phase === "open") {
      if (rel > P.onset && (rising > 0.05 || rel > P.close * 0.85)) { phase = "closing"; onsetAt = t; }
      else if (t >= settle) { base += 0.04 * (b - base); base = Math.min(base, 0.55); }
    } else if (phase === "closing") {
      if (rel > P.close) { phase = "closed"; closedAt = t; }
      else if (rel < P.onset * 0.6 || t - onsetAt > 300) { phase = "open"; settle = t + 120; }
    } else {
      if (rel < P.reopen) {
        phase = "open"; settle = t + 260;
        const dur = t - closedAt;
        if (dur > P.minDur && dur < P.maxDur) {
          bl = bl.filter(x => t - x < win); bl.push(t);
          if (bl.length >= 2) { if (t >= startT) hits++; bl = []; } else settle = Math.max(settle, t + win * 0.6);
        } else bl = [];
      } else if (t - closedAt > 1500) { phase = "open"; settle = t + 300; bl = []; }
    }
  }
  return hits;
}
function judge(x, P, win) { const h = simDetect(x.tr, P, win, x.start); return x.type === "pos" ? h > 0 : h === 0; }
function tuneBlink() {
  const pos = BT.traces.filter(x => x.type === "pos"), neg = BT.traces.filter(x => x.type === "neg");
  if (pos.length < 3) return null;
  const depth = median(pos.map(x => { const v = x.tr.map(p => p[1]).sort((a, b) => a - b); return v[v.length - 1] - v[Math.floor(v.length * 0.2)]; }));
  let best = null;
  for (const f of [0.3, 0.4, 0.5, 0.6, 0.7]) for (const maxDur of [250, 350, 450, 600, 800]) for (const minDur of [15, 30, 60]) for (let win = 400; win <= 1200; win += 100) {
    const close = clamp(depth * f, 0.08, 0.6), P = { close, onset: close * 0.4, reopen: close * 0.45, minDur, maxDur };
    const tp = pos.filter(x => judge(x, P, win)).length / pos.length;
    const fp = neg.length ? neg.filter(x => !judge(x, P, win)).length / neg.length : 0;
    const score = tp - 1.5 * fp - win / 20000 - Math.abs(f - 0.5) / 50;
    if (!best || score > best.score) best = { score, P, win, tp, fp };
  }
  return best;
}
function btStats() {
  const pos = BT.traces.filter(x => x.type === "pos"), neg = BT.traces.filter(x => x.type === "neg");
  const P = { ...B }, win = settings.win;
  const tp = pos.filter(x => judge(x, P, win)).length, fp = neg.filter(x => !judge(x, P, win)).length;
  $("btStats").textContent = `With current settings: catches ${tp}/${pos.length} double‑blinks · ${fp}/${neg.length} accidental clicks from normal blinks · ${BT.traces.length} recordings saved`;
}
function btChip(ok, label) {
  const c = document.createElement("span"); c.className = ok ? "ok" : "bad"; c.textContent = (ok ? "✓ " : "✗ ") + label;
  const row = $("btChips"); row.appendChild(c); while (row.children.length > 12) row.firstChild.remove();
}
const BT_STEPS = [
  { type: "pos", text: "Double‑blink now", sub: "the way you’ll do it to click" },
  { type: "pos", text: "Double‑blink now", sub: "" },
  { type: "neg", text: "Blink once, normally", sub: "this one should NOT click" },
  { type: "pos", text: "Double‑blink now", sub: "" },
  { type: "neg", text: "Just relax and look at the dot", sub: "blink naturally if you need to" },
  { type: "pos", text: "Double‑blink now", sub: "a bit faster this time" },
  { type: "neg", text: "Blink once, normally", sub: "" },
  { type: "pos", text: "Double‑blink now", sub: "a bit slower this time" }
];
async function startBlinkTraining() {
  if (BT.on || TR.on) return;
  if (calibrating || paused) { toast(paused ? "Resume first (Ctrl+Alt+P)." : "Finish calibrating first."); return; }
  BT.on = true; closeZoom(); dot.style.display = "none";
  $("bt").style.display = "block"; $("btChips").innerHTML = "";
  G.training(true); G.state({ calibrating, paused, ready: !!model, training: true });
  btStats();
  while (BT.on) {
    const step = BT_STEPS[BT.k++ % BT_STEPS.length];
    $("btDot").className = "wait"; $("btText").textContent = "Get ready…"; $("btSub").textContent = step.text;
    blinkRec = [];
    const t0 = performance.now();
    while (BT.on && performance.now() - t0 < 1300) await wait(50);
    if (!BT.on) break;
    if (!faceVisible()) { $("btText").textContent = "Can’t see your face — look at the screen"; await waitForFace(); continue; }
    const start = performance.now(); BT.liveHits = [];
    $("btDot").className = "go"; $("btText").textContent = step.text; $("btSub").textContent = step.sub;
    while (BT.on && performance.now() - start < 2600) await wait(50);
    const tr = blinkRec.map(([t, b]) => [Math.round(t), +b.toFixed(4)]); blinkRec = null;
    if (!BT.on || tr.length < 15) continue;
    const x = { type: step.type, tr, start: Math.round(start) };
    BT.traces.push(x); if (BT.traces.length > 150) BT.traces.shift();
    const live = BT.liveHits.length > 0, ok = step.type === "pos" ? live : !live;
    btChip(ok, step.type === "pos" ? (live ? "clicked" : "missed") : (live ? "clicked by mistake" : "ignored"));
    if (BT.traces.length % 4 === 0) {
      const t = tuneBlink();
      if (t) { Object.assign(B, t.P); settings = await G.setSettings({ win: t.win }); }
      saveCalSoon(300);
    }
    btStats();
  }
}
async function stopBlinkTraining() {
  if (!BT.on) return;
  BT.on = false; blinkRec = null;
  const t = tuneBlink();
  if (t) { Object.assign(B, t.P); settings = await G.setSettings({ win: t.win }); }
  $("bt").style.display = "none";
  G.training(false); G.state({ calibrating, paused, ready: !!model, training: false });
  saveCal();
  if (model) revealDot();
  const pos = BT.traces.filter(x => x.type === "pos").length, neg = BT.traces.filter(x => x.type === "neg").length;
  setStatus(t ? `Double‑blink tuned on ${pos + neg} recordings: catches ${Math.round(t.tp * 100)}% of double‑blinks, ${Math.round(t.fp * 100)}% accidental clicks from normal blinks.`
              : "Double‑blink training stopped — do a few more double‑blinks next time so it can tune.");
}
$("btStop").addEventListener("mousedown", e => { e.stopPropagation(); stopBlinkTraining(); });

// ---------- save / load calibration ----------
let saveTimer = 0;
setInterval(() => { if (model && !calibrating) saveCal(); }, 120000);
function saveCalSoon(ms = 4000) { clearTimeout(saveTimer); saveTimer = setTimeout(saveCal, ms); }
function saveCal() {
  if (!model) return;
  const W = innerWidth, H = innerHeight;
  const data = {
    v: 2, epoch, B: { ...B }, base,
    training: { total: TR.total, cells: TR.cells, spark: TR.spark, firstErr: TR.firstErr, region: TR.region },
    blinkTraces: BT.traces.slice(-150),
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
    if (d.training) Object.assign(TR, { total: d.training.total || 0, cells: d.training.cells || null, spark: d.training.spark || [],
                                        firstErr: d.training.firstErr ?? null, region: d.training.region || null });
    if (Array.isArray(d.blinkTraces)) BT.traces = d.blinkTraces;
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
  if (!settings.learn || calibrating || paused || TR.on || zoom || !latest || !model || frozen(performance.now())) return;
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
      if (TR.on) { TR.frames.push({ r, t: now, fz }); while (TR.frames.length && now - TR.frames[0].t > 2500) TR.frames.shift(); }
      if (model && !calibrating && !TR.on) {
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
        if (settings.mode === "cursor" && !fz && !zoom && now - realMoveAt > 1500 &&
            Math.hypot(p.x - lastMove.x, p.y - lastMove.y) > 2) {
          G.move(p.x, p.y); lastMove = { x: p.x, y: p.y };
        }
      }
    } else latest = null;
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
  const CAL = { recalibrate: "full", "cal-full": "full", "cal-eyes": "eyes", "cal-head": "head", "cal-blink": "blink", "cal-check": "check", recentre: "recentre" };
  if (CAL[k]) {
    if (calibrating) return;
    if (TR.on) await stopTraining();
    if (paused) { toast("Resume first (Ctrl+Alt+P)."); return; }
    await calibrate(CAL[k]); showCam(); return;
  }
  if (k === "train") { TR.on ? stopTraining() : startTraining(); return; }
  if (k === "stop-training") { BT.on ? stopBlinkTraining() : stopTraining(); return; }
  if (k === "train-blink") { BT.on ? stopBlinkTraining() : startBlinkTraining(); return; }
  if (k === "clear-training") {
    samples = samples.filter(s => s.kind !== "train" && s.kind !== "click");
    Object.assign(TR, { total: 0, cells: null, spark: [], firstErr: null, region: null });
    await fitAsync(true); saveCal(); setStatus("Training data cleared. Calibration kept."); return;
  }
  if (k === "clear-nudges") { corrections = []; saveCal(); toast("Fine‑tune nudges cleared."); return; }
});
G.on("settings", s => { settings = s; showCam(); if (!settings.zoom) closeZoom(); });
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
    if (await loadCal()) {
      revealDot(); showCam();
      G.state({ calibrating: false, paused, ready: true });
      setStatus("Loaded your calibration. Double‑blink to click. Moved the camera? Ctrl+Alt+R re‑centres in 5 seconds.");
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
