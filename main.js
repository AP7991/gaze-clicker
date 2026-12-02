// Gaze Clicker — Windows desktop app (Electron main process)
// Owns: the click-through overlay window, real mouse movement/clicks, screen capture for zoom-to-click,
// button snapping (Windows UI Automation helper), global hotkeys, global mouse listening and the tray icon.
const { app, BrowserWindow, screen, globalShortcut, ipcMain, Tray, Menu, nativeImage,
        desktopCapturer, protocol, session, net } = require("electron");
const path = require("path");
const fs = require("fs");
const { spawn } = require("child_process");

app.commandLine.appendSwitch("disable-renderer-backgrounding");
app.commandLine.appendSwitch("disable-background-timer-throttling");
app.commandLine.appendSwitch("disable-features", "CalculateNativeWinOcclusion");

if (!app.requestSingleInstanceLock()) { app.quit(); }
app.on("second-instance", () => { if (app.isReady()) showPanel(); });

protocol.registerSchemesAsPrivileged([{
  scheme: "app", privileges: { standard: true, secure: true, supportFetchAPI: true, corsEnabled: true, stream: true }
}]);

// ---------- settings + calibration storage ----------
const DATA = () => app.getPath("userData");
const SETTINGS_FILE = () => path.join(DATA(), "settings.json");
const CAL_FILE = () => path.join(DATA(), "calibration.json");
const DEFAULTS = { mode: "dot", zoom: true, snap: true, learn: true, showCam: false, win: 700, fingerClick: true, posePer: 300, input: "air", airSpeed: 1, airSteady: 3 };
let settings = { ...DEFAULTS };
function loadSettings() {
  try { settings = { ...DEFAULTS, ...JSON.parse(fs.readFileSync(SETTINGS_FILE(), "utf8")) }; } catch { settings = { ...DEFAULTS }; }
}
function saveSettings() {
  try { fs.mkdirSync(DATA(), { recursive: true }); fs.writeFileSync(SETTINGS_FILE(), JSON.stringify(settings, null, 2)); } catch {}
}

// ---------- native mouse control (user32.dll via koffi; no compiling needed) ----------
let user32 = null;
try {
  const koffi = require("koffi");
  const u = koffi.load("user32.dll");
  koffi.struct("POINT", { x: "long", y: "long" });
  user32 = {
    SetCursorPos: u.func("bool __stdcall SetCursorPos(int x, int y)"),
    mouse_event: u.func("void __stdcall mouse_event(uint32_t dwFlags, uint32_t dx, uint32_t dy, uint32_t dwData, uintptr_t dwExtraInfo)"),
    GetCursorPos: u.func("bool __stdcall GetCursorPos(_Out_ POINT *lpPoint)")
  };
} catch (e) { console.error("Mouse control unavailable:", e.message); }

let display = null;
let lastSet = { t: 0, x: -1, y: -1 }, lastSynthetic = 0;
function toPhysical(x, y) {
  const p = { x: Math.round(display.bounds.x + x), y: Math.round(display.bounds.y + y) };
  return process.platform === "win32" ? screen.dipToScreenPoint(p) : p;
}
function toLocalDip(px, py) {
  const d = process.platform === "win32" ? screen.screenToDipPoint({ x: px, y: py }) : { x: px, y: py };
  return { x: d.x - display.bounds.x, y: d.y - display.bounds.y };
}
function moveCursor(x, y) {
  if (!user32) return;
  const p = toPhysical(x, y);
  user32.SetCursorPos(p.x, p.y);
  lastSet = { t: Date.now(), x: p.x, y: p.y };
}
function clickAt(x, y) {
  if (!user32) return;
  moveCursor(x, y);
  lastSynthetic = Date.now();
  user32.mouse_event(0x0002, 0, 0, 0, 0);               // left down
  setTimeout(() => user32.mouse_event(0x0004, 0, 0, 0, 0), 35); // left up
}

// ---------- air mouse: relative moves from wherever the cursor is now (works on every monitor) ----------
let carry = { x: 0, y: 0 };
function moveRelative(dx, dy) {
  if (!user32) return;
  const sf = display?.scaleFactor || 1;
  carry.x += dx * sf; carry.y += dy * sf;                         // keep sub-pixel movement so slow moves stay smooth
  const ix = Math.trunc(carry.x), iy = Math.trunc(carry.y);
  if (!ix && !iy) return;
  carry.x -= ix; carry.y -= iy;
  const pt = {}; user32.GetCursorPos(pt);
  user32.SetCursorPos(pt.x + ix, pt.y + iy);
  lastSet = { t: Date.now(), x: pt.x + ix, y: pt.y + iy };
}
function mouseButton(kind) {
  if (!user32) return;
  lastSynthetic = Date.now();
  const F = { down: 0x0002, up: 0x0004, rdown: 0x0008, rup: 0x0010 };
  if (kind === "right") { user32.mouse_event(F.rdown, 0, 0, 0, 0); setTimeout(() => user32.mouse_event(F.rup, 0, 0, 0, 0), 35); }
  else user32.mouse_event(F[kind], 0, 0, 0, 0);
}
function wheel(steps) { if (user32) user32.mouse_event(0x0800, 0, 0, (steps * 120) >>> 0, 0); }
ipcMain.on("move-rel", (_e, d) => moveRelative(d.dx, d.dy));
// tell the overlay where the cursor is, so the red dot can sit on it (air mouse)
let lastCur = null;
setInterval(() => {
  if (!user32 || settings.input === "gaze" || !win || win.isDestroyed() || !display) return;
  const pt = {}; user32.GetCursorPos(pt);
  if (lastCur && lastCur.x === pt.x && lastCur.y === pt.y) return;
  lastCur = { x: pt.x, y: pt.y };
  send("cursor", toLocalDip(pt.x, pt.y));
}, 16);
ipcMain.on("mouse-btn", (_e, kind) => mouseButton(kind));
ipcMain.on("wheel", (_e, steps) => wheel(steps));

// ---------- snap to real buttons (persistent PowerShell + UI Automation helper) ----------
let snapProc = null, snapReady = false, snapQueue = [], snapBuf = "";
function startSnap() {
  if (process.platform !== "win32") return;
  try {
    snapProc = spawn("powershell.exe", ["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", path.join(__dirname, "snap.ps1")],
      { windowsHide: true, stdio: ["pipe", "pipe", "ignore"] });
    snapProc.stdout.setEncoding("utf8");
    snapProc.stdout.on("data", d => {
      snapBuf += d;
      let i;
      while ((i = snapBuf.indexOf("\n")) >= 0) {
        const line = snapBuf.slice(0, i).trim(); snapBuf = snapBuf.slice(i + 1);
        if (line === "ready") { snapReady = true; continue; }
        const job = snapQueue.shift(); if (job) job(line);
      }
    });
    snapProc.on("exit", () => { snapProc = null; snapReady = false; snapQueue.splice(0).forEach(j => j("none")); });
  } catch { snapProc = null; }
}
function snapPoint(x, y, radius) {
  return new Promise(resolve => {
    if (!snapProc || !snapReady || radius <= 0) return resolve({ x, y });
    const p = toPhysical(x, y), sf = display.scaleFactor || 1;
    let done = false;
    const finish = v => { if (!done) { done = true; resolve(v); } };
    const timer = setTimeout(() => finish({ x, y }), 900);
    snapQueue.push(line => {
      clearTimeout(timer);
      const m = /^(-?[\d.]+),(-?[\d.]+)$/.exec(line);
      if (!m) return finish({ x, y });
      finish(toLocalDip(Math.round(+m[1]), Math.round(+m[2])));
    });
    snapProc.stdin.write(`${p.x},${p.y},${Math.round(radius * sf)}\n`);
  });
}

// ---------- overlay window ----------
let win = null, panel = null, tray = null, paused = false;
let lastStatus = "", lastState = { calibrating: false, paused: false, ready: false };
const send = (ch, data) => { if (win && !win.isDestroyed()) win.webContents.send(ch, data); };
const sendPanel = (ch, data) => { if (panel && !panel.isDestroyed()) panel.webContents.send(ch, data); };

// ---------- control panel window ----------
function showPanel() {
  if (lastState.calibrating) { panelWasOpen = true; return; }
  if (panel && !panel.isDestroyed()) { panel.show(); panel.focus(); return; }
  const wa = screen.getPrimaryDisplay().workArea;
  panel = new BrowserWindow({
    width: 470, height: Math.min(860, wa.height - 20), resizable: false, maximizable: false, fullscreenable: false, show: false,
    title: "Gaze Clicker", icon: path.join(__dirname, "assets", "icon.png"), autoHideMenuBar: true,
    webPreferences: { preload: path.join(__dirname, "preload.js"), contextIsolation: true, nodeIntegration: false }
  });
  panel.setMenu(null);
  if (process.env.GAZE_DEBUG) panel.webContents.on("console-message", (e, ...a) => console.log("[panel]", e.message ?? a[1]));
  panel.loadURL("app://gaze/panel.html");
  panel.once("ready-to-show", () => panel.show());
  panel.on("close", e => { if (!quitting) { e.preventDefault(); panel.hide(); } });
}

const MIME = { ".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css",
  ".wasm": "application/wasm", ".json": "application/json", ".png": "image/png", ".task": "application/octet-stream", ".tflite": "application/octet-stream" };
function registerProtocol() {
  protocol.handle("app", req => {
    const u = new URL(req.url);
    const rel = decodeURIComponent(u.pathname).replace(/^\/+/, "");
    const root = rel.startsWith("node_modules/") ? __dirname : path.join(__dirname, "app");
    const file = path.normalize(path.join(root, rel));
    if (process.env.GAZE_DEBUG && /vendor|\.onnx|\.wasm/.test(rel)) console.log("[serve]", rel);
    if (!file.startsWith(__dirname)) return new Response("Forbidden", { status: 403 });
    try {
      const body = fs.readFileSync(file);
      return new Response(body, { headers: { "content-type": MIME[path.extname(file).toLowerCase()] || "application/octet-stream" } });
    } catch { return new Response("Not found", { status: 404 }); }
  });
}

function createOverlay() {
  display = screen.getPrimaryDisplay();
  const b = display.bounds;
  win = new BrowserWindow({
    x: b.x, y: b.y, width: b.width, height: b.height,
    transparent: true, frame: false, resizable: false, movable: false, minimizable: false, maximizable: false,
    fullscreenable: false, skipTaskbar: true, focusable: false, hasShadow: false, alwaysOnTop: true, show: false,
    backgroundColor: "#00000000",
    webPreferences: { preload: path.join(__dirname, "preload.js"), contextIsolation: true, nodeIntegration: false, backgroundThrottling: false }
  });
  win.setAlwaysOnTop(true, "screen-saver");
  win.setIgnoreMouseEvents(true);
  win.setVisibleOnAllWorkspaces(true);
  if (process.env.GAZE_DEBUG) {
    win.webContents.on("console-message", (e, ...a) => console.log("[overlay]", e.message ?? a[1]));
    win.webContents.on("did-fail-load", (_e, code, desc, url) => console.log("[load-fail]", code, desc, url));
  }
  win.loadURL("app://gaze/overlay.html");
  win.once("ready-to-show", () => win.showInactive());
  // keep the overlay covering the screen if resolution/scaling changes
  const refit = () => { display = screen.getPrimaryDisplay(); const d = display.bounds; win.setBounds(d); send("screen-changed"); };
  screen.on("display-metrics-changed", refit);
  screen.on("display-added", refit);
  screen.on("display-removed", refit);
  // stay above the taskbar: Windows lifts the taskbar whenever it's touched, so re-assert every second
  setInterval(() => { if (win && !win.isDestroyed()) { win.setAlwaysOnTop(true, "screen-saver", 1); win.moveTop(); } }, 1000);
}

// ---------- IPC from the overlay ----------
ipcMain.handle("get-settings", () => settings);
ipcMain.handle("set-settings", (_e, patch) => {
  Object.assign(settings, patch); saveSettings(); buildTray();
  send("settings", settings); sendPanel("settings", settings);
  return settings;
});
ipcMain.on("action", (_e, name) => send("hotkey", name));
// hand-tracking model for finger clicks: downloaded once from Google's official MediaPipe storage
const HAND_MODEL = () => path.join(__dirname, "app", "models", "hand_landmarker.task");
let handDl = null;
ipcMain.handle("hand-model", () => {
  if (fs.existsSync(HAND_MODEL())) return true;
  handDl = handDl || (async () => {
    try {
      const r = await net.fetch("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task");
      if (!r.ok) return false;
      const buf = Buffer.from(await r.arrayBuffer());
      fs.mkdirSync(path.dirname(HAND_MODEL()), { recursive: true });
      fs.writeFileSync(HAND_MODEL() + ".tmp", buf); fs.renameSync(HAND_MODEL() + ".tmp", HAND_MODEL());
      return true;
    } catch { return false; } finally { handDl = null; }
  })();
  return handDl;
});
ipcMain.handle("get-version", () => localVersion());
ipcMain.on("check-updates", () => checkForUpdates(true));
const loginOpts = () => ({ path: process.execPath, args: [app.getAppPath(), "--hidden"] });
ipcMain.handle("get-login", () => app.getLoginItemSettings(loginOpts()).openAtLogin);
ipcMain.handle("set-login", (_e, on) => { app.setLoginItemSettings({ openAtLogin: !!on, ...loginOpts() }); buildTray(); return app.getLoginItemSettings(loginOpts()).openAtLogin; });
ipcMain.handle("get-panel-state", () => ({ status: lastStatus, state: lastState }));
let panelWasOpen = false;
ipcMain.on("state", (_e, st) => {
  const was = lastState.calibrating;
  lastState = st; sendPanel("state", st);
  // keep the control panel out of the way while calibrating, bring it back afterwards
  if (st.calibrating && !was && panel && !panel.isDestroyed() && panel.isVisible()) { panelWasOpen = true; panel.hide(); }
  if (!st.calibrating && was && panelWasOpen) { panelWasOpen = false; if (panel && !panel.isDestroyed()) panel.showInactive(); }
});
ipcMain.handle("load-cal", () => { try { return fs.readFileSync(CAL_FILE(), "utf8"); } catch { return null; } });
ipcMain.handle("save-cal", (_e, json) => {
  try {
    fs.mkdirSync(DATA(), { recursive: true });
    const tmp = CAL_FILE() + ".tmp";
    fs.writeFileSync(tmp, json);                                   // write fully first…
    if (fs.existsSync(CAL_FILE())) fs.copyFileSync(CAL_FILE(), path.join(DATA(), "calibration.backup.json"));
    fs.renameSync(tmp, CAL_FILE());                                // …then swap in, so a crash can't corrupt it
    return true;
  } catch { return false; }
});
ipcMain.handle("load-cal-backup", () => { try { return fs.readFileSync(path.join(DATA(), "calibration.backup.json"), "utf8"); } catch { return null; } });
ipcMain.on("move", (_e, p) => moveCursor(p.x, p.y));
ipcMain.handle("click", async (_e, p) => {
  const q = settings.snap ? await snapPoint(p.x, p.y, p.snap || 0) : { x: p.x, y: p.y };
  clickAt(q.x, q.y);
  return q;
});
ipcMain.handle("capture", async (_e, r) => {
  try {
    const sf = display.scaleFactor || 1;
    const size = { width: Math.round(display.bounds.width * sf), height: Math.round(display.bounds.height * sf) };
    const sources = await desktopCapturer.getSources({ types: ["screen"], thumbnailSize: size });
    const src = sources.find(s => s.display_id === String(display.id)) || sources[0];
    if (!src) return null;
    const img = src.thumbnail, isz = img.getSize(), k = isz.width / display.bounds.width;
    return img.crop({ x: Math.round(r.x * k), y: Math.round(r.y * k), width: Math.round(r.width * k), height: Math.round(r.height * k) }).toDataURL();
  } catch { return null; }
});
// training mode: the overlay takes mouse clicks (targets) and Esc stops it
let trainEsc = false;
ipcMain.on("training", (_e, on) => {
  if (!win || win.isDestroyed()) return;
  win.setIgnoreMouseEvents(!on);
  if (on && !trainEsc) trainEsc = globalShortcut.register("Escape", () => send("hotkey", "stop-training"));
  if (!on && trainEsc) { globalShortcut.unregister("Escape"); trainEsc = false; }
  if (on && panel && !panel.isDestroyed() && panel.isVisible()) { panelWasOpen = true; panel.hide(); }
  if (!on && panelWasOpen) { panelWasOpen = false; if (panel && !panel.isDestroyed()) panel.showInactive(); }
});
let escRegistered = false;
ipcMain.on("zoom-open", (_e, open) => {
  if (trainEsc) return;
  if (open && !escRegistered) escRegistered = globalShortcut.register("Escape", () => send("hotkey", "cancel-zoom"));
  if (!open && escRegistered) { globalShortcut.unregister("Escape"); escRegistered = false; }
});
ipcMain.on("status", (_e, text) => {
  lastStatus = text; sendPanel("status", text);
  if (tray) tray.setToolTip(("Gaze Clicker — " + text).slice(0, 120));
});
ipcMain.on("paused", (_e, v) => { paused = v; buildTray(); });

// ---------- hotkeys ----------
function toggle(key, label) {
  settings[key] = !settings[key]; saveSettings(); buildTray();
  send("settings", settings); sendPanel("settings", settings); send("toast", `${label}: ${settings[key] ? "on" : "off"}`);
}
function setMode(m) {
  settings.mode = m; saveSettings(); buildTray(); send("settings", settings); sendPanel("settings", settings);
  send("toast", m === "cursor" ? "Mouse cursor follows your eyes" : "Red dot mode — the cursor only moves when you click");
}
function registerHotkeys() {
  const reg = (k, fn) => { try { globalShortcut.register(k, fn); } catch {} };
  reg("CommandOrControl+Alt+P", () => send("hotkey", "pause"));
  reg("CommandOrControl+Alt+C", () => send("hotkey", "recalibrate"));
  reg("CommandOrControl+Alt+R", () => send("hotkey", "recentre"));
  reg("CommandOrControl+Alt+T", () => send("hotkey", "train"));
  reg("CommandOrControl+Alt+K", () => send("hotkey", "toggle-clicking"));
  reg("CommandOrControl+Alt+G", () => showPanel());
  reg("CommandOrControl+Alt+M", () => setMode(settings.mode === "dot" ? "cursor" : "dot"));
  reg("CommandOrControl+Alt+Z", () => toggle("zoom", "Zoom‑to‑click"));
  reg("CommandOrControl+Alt+V", () => toggle("showCam", "Camera preview"));
  for (const d of ["Up", "Down", "Left", "Right"]) reg("CommandOrControl+Alt+" + d, () => send("hotkey", "nudge-" + d.toLowerCase()));
}

// ---------- learn from your real mouse clicks anywhere (global mouse hook) ----------
function startMouseHook() {
  try {
    const { uIOhook } = require("uiohook-napi");
    let lastMoveSent = 0;
    uIOhook.on("mousedown", e => {
      if (e.button !== 1 || Date.now() - lastSynthetic < 400) return;
      const p = toLocalDip(e.x, e.y);
      if (p.x < 0 || p.y < 0 || p.x > display.bounds.width || p.y > display.bounds.height) return;
      send("real-click", p);
    });
    uIOhook.on("mousemove", e => {
      if (Math.hypot(e.x - lastSet.x, e.y - lastSet.y) < 4) return; // that's our own cursor move
      if (Date.now() - lastSynthetic < 200) return;
      if (Date.now() - lastMoveSent > 250) { lastMoveSent = Date.now(); send("real-move"); }
    });
    uIOhook.start();
    app.on("will-quit", () => { try { uIOhook.stop(); } catch {} });
  } catch (e) { console.error("Global mouse hook unavailable:", e.message); }
}

// ---------- automatic updates from GitHub ----------
// Code updates replace only the app's files. Your calibration and settings live in %APPDATA%\gaze-clicker and are kept.
const REPO = "AP7991/gaze-clicker", BRANCH = "main";
const RAW = `https://raw.githubusercontent.com/${REPO}/${BRANCH}/`;
const wait = ms => new Promise(r => setTimeout(r, ms));
function localVersion() {
  try { return JSON.parse(fs.readFileSync(path.join(__dirname, "version.json"), "utf8")).version || 0; } catch { return 0; }
}
let updating = false;
async function checkForUpdates(manual = false) {
  if (updating) return;
  updating = true;
  try {
    // Ask GitHub for the newest upload, then read files pinned to it (avoids GitHub's few-minute file cache)
    let base = RAW;
    try {
      const c = await net.fetch(`https://api.github.com/repos/${REPO}/commits/${BRANCH}`,
        { cache: "no-store", headers: { "Accept": "application/vnd.github+json", "User-Agent": "GazeClicker" } });
      if (c.ok) { const sha = (await c.json()).sha; if (/^[0-9a-f]{40}$/.test(sha)) base = `https://raw.githubusercontent.com/${REPO}/${sha}/`; }
    } catch {}
    const r = await net.fetch(base + "version.json", { cache: "no-store" });
    if (!r.ok) throw new Error("GitHub answered " + r.status);
    const remote = await r.json();
    if (!(remote.version > localVersion())) {
      if (manual) send("toast", `You have the latest version (v${localVersion()}).`);
      updating = false; return;
    }
    send("toast", `Updating to version ${remote.version}…`);
    const tmp = path.join(app.getPath("temp"), "gaze-update-" + Date.now());
    const files = [...new Set([...(remote.files || []), "version.json"])];
    for (const f of files) {
      if (!/^[\w\-. /]+$/.test(f) || f.includes("..") || path.isAbsolute(f)) throw new Error("bad file name " + f);
      const res = await net.fetch(base + f.split("/").map(encodeURIComponent).join("/"), { cache: "no-store" });
      if (!res.ok) throw new Error(`couldn't download ${f}`);
      const out = path.join(tmp, f);
      fs.mkdirSync(path.dirname(out), { recursive: true });
      fs.writeFileSync(out, Buffer.from(await res.arrayBuffer()));
    }
    const same = (a, b) => { try { return fs.readFileSync(a).equals(fs.readFileSync(b)); } catch { return false; } };
    const depsChanged = files.includes("package.json") && !same(path.join(tmp, "package.json"), path.join(__dirname, "package.json"));
    send("save-now"); await wait(600);                               // make sure calibration is on disk
    for (const f of files) {                                         // everything downloaded fine → swap in
      const dest = path.join(__dirname, f);
      fs.mkdirSync(path.dirname(dest), { recursive: true });
      fs.copyFileSync(path.join(tmp, f), dest);
    }
    try { fs.rmSync(tmp, { recursive: true, force: true }); } catch {}
    send("toast", `Updated to version ${remote.version} — restarting…`); await wait(1200);
    quitting = true;
    if (depsChanged && process.platform === "win32") {
      // new parts needed: install them after we exit, then start again
      spawn("cmd.exe", ["/c", `timeout /t 2 >nul & cd /d "${__dirname}" & npm install --no-fund --no-audit & wscript.exe "${path.join(__dirname, "Start Gaze Clicker.vbs")}"`],
        { detached: true, windowsHide: true, stdio: "ignore" }).unref();
      app.exit(0);
    } else { app.relaunch(); app.exit(0); }
  } catch (e) {
    if (manual) send("toast", "Couldn't update: " + e.message);
    updating = false;
  }
}

// ---------- tray ----------
function buildTray() {
  if (!tray) {
    tray = new Tray(nativeImage.createFromPath(path.join(__dirname, "assets", "icon.png")));
    tray.setToolTip("Gaze Clicker");
    tray.on("click", () => showPanel());
  }
  const login = app.getLoginItemSettings(loginOpts()).openAtLogin;
  tray.setContextMenu(Menu.buildFromTemplate([
    { label: "Open control panel  (Ctrl+Alt+G)", click: () => showPanel() },
    { label: paused ? "Resume  (Ctrl+Alt+P)" : "Pause  (Ctrl+Alt+P)", click: () => send("hotkey", "pause") },
    { label: "Quick re‑centre  (Ctrl+Alt+R)", click: () => send("hotkey", "recentre") },
    { label: "Full calibration  (Ctrl+Alt+C)", click: () => send("hotkey", "recalibrate") },
    { label: "Train by clicking targets  (Ctrl+Alt+T)", click: () => send("hotkey", "train") },
    { label: "Train every sitting position", click: () => send("hotkey", "train-positions") },
    { type: "separator" },
    { label: "Air mouse (hand)", type: "radio", checked: settings.input !== "gaze", click: () => { settings.input = "air"; saveSettings(); buildTray(); send("settings", settings); sendPanel("settings", settings); } },
    { label: "Eye tracking", type: "radio", checked: settings.input === "gaze", click: () => { settings.input = "gaze"; saveSettings(); buildTray(); send("settings", settings); sendPanel("settings", settings); } },
    { type: "separator" },
    { label: "Red dot — click with a raised finger", type: "radio", checked: settings.mode === "dot", click: () => setMode("dot") },
    { label: "Mouse cursor follows my eyes", type: "radio", checked: settings.mode === "cursor", click: () => setMode("cursor") },
    { type: "separator" },
    { label: "Click with a raised finger  (Ctrl+Alt+K)", type: "checkbox", checked: settings.fingerClick !== false, click: () => send("hotkey", "toggle-clicking") },
    { label: "Zoom‑to‑click  (Ctrl+Alt+Z)", type: "checkbox", checked: settings.zoom, click: () => toggle("zoom", "Zoom‑to‑click") },
    { label: "Snap to buttons", type: "checkbox", checked: settings.snap, click: () => toggle("snap", "Snap to buttons") },
    { label: "Keep learning from my mouse clicks", type: "checkbox", checked: settings.learn, click: () => toggle("learn", "Learning from clicks") },
    { label: "Show camera  (Ctrl+Alt+V)", type: "checkbox", checked: settings.showCam, click: () => toggle("showCam", "Camera preview") },
    { label: "Start with Windows", type: "checkbox", checked: login, click: i => {
        app.setLoginItemSettings({ openAtLogin: i.checked, ...loginOpts() }); } },
    { type: "separator" },
    { label: `Check for updates  (version ${localVersion()})`, click: () => checkForUpdates(true) },
    { label: "Quit Gaze Clicker", click: () => app.quit() }
  ]));
}

app.whenReady().then(() => {
  loadSettings();
  session.defaultSession.setPermissionRequestHandler((_wc, perm, cb) => cb(perm === "media"));
  session.defaultSession.setPermissionCheckHandler((_wc, perm) => perm === "media");
  registerProtocol();
  createOverlay();
  registerHotkeys();
  buildTray();
  startSnap();
  startMouseHook();
  if (!process.argv.includes("--hidden")) showPanel();
  setTimeout(() => checkForUpdates(false), 8000);
  setInterval(() => checkForUpdates(false), 6 * 60 * 60 * 1000);
});

// save calibration before quitting
let quitting = false;
app.on("before-quit", e => {
  if (quitting) return;
  e.preventDefault(); quitting = true;
  send("save-now");
  setTimeout(() => app.quit(), 500);
});
app.on("will-quit", () => { globalShortcut.unregisterAll(); try { snapProc?.kill(); } catch {} });
app.on("window-all-closed", () => app.quit());
