const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("gaze", {
  getSettings: () => ipcRenderer.invoke("get-settings"),
  setSettings: patch => ipcRenderer.invoke("set-settings", patch),
  loadCal: () => ipcRenderer.invoke("load-cal"),
  loadCalBackup: () => ipcRenderer.invoke("load-cal-backup"),
  saveCal: json => ipcRenderer.invoke("save-cal", json),
  move: (x, y) => ipcRenderer.send("move", { x, y }),
  click: (x, y, snap) => ipcRenderer.invoke("click", { x, y, snap }),
  capture: rect => ipcRenderer.invoke("capture", rect),
  zoomOpen: open => ipcRenderer.send("zoom-open", open),
  status: text => ipcRenderer.send("status", text),
  paused: v => ipcRenderer.send("paused", v),
  on: (channel, cb) => {
    const ok = ["hotkey", "settings", "toast", "real-click", "real-move", "screen-changed", "save-now"];
    if (ok.includes(channel)) ipcRenderer.on(channel, (_e, data) => cb(data));
  }
});
