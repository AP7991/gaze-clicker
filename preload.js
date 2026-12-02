const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("gaze", {
  getSettings: () => ipcRenderer.invoke("get-settings"),
  setSettings: patch => ipcRenderer.invoke("set-settings", patch),
  loadCal: () => ipcRenderer.invoke("load-cal"),
  loadCalBackup: () => ipcRenderer.invoke("load-cal-backup"),
  saveCal: json => ipcRenderer.invoke("save-cal", json),
  move: (x, y) => ipcRenderer.send("move", { x, y }),
  moveRel: (dx, dy) => ipcRenderer.send("move-rel", { dx, dy }),
  mouseBtn: kind => ipcRenderer.send("mouse-btn", kind),
  wheel: steps => ipcRenderer.send("wheel", steps),
  click: (x, y, snap) => ipcRenderer.invoke("click", { x, y, snap }),
  capture: rect => ipcRenderer.invoke("capture", rect),
  zoomOpen: open => ipcRenderer.send("zoom-open", open),
  status: text => ipcRenderer.send("status", text),
  paused: v => ipcRenderer.send("paused", v),
  state: st => ipcRenderer.send("state", st),
  training: on => ipcRenderer.send("training", on),
  handModel: () => ipcRenderer.invoke("hand-model"),
  // control panel
  action: name => ipcRenderer.send("action", name),
  getVersion: () => ipcRenderer.invoke("get-version"),
  checkUpdates: () => ipcRenderer.send("check-updates"),
  getLogin: () => ipcRenderer.invoke("get-login"),
  setLogin: on => ipcRenderer.invoke("set-login", on),
  getPanelState: () => ipcRenderer.invoke("get-panel-state"),
  on: (channel, cb) => {
    const ok = ["hotkey", "settings", "toast", "real-click", "real-move", "screen-changed", "save-now", "status", "state", "cursor"];
    if (ok.includes(channel)) ipcRenderer.on(channel, (_e, data) => cb(data));
  }
});
