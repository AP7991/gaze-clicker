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

/*@@CORE@@*/

/*@@STATE@@*/

/*@@BLINK@@*/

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

/*@@NUDGE@@*/

/*@@BLINKCAL@@*/

/*@@CAL@@*/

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
