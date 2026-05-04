import { ipcRenderer, contextBridge } from "electron";

// Whitelist of valid channels
const validChannels = ["main-process-message"];

contextBridge.exposeInMainWorld("ipcRenderer", {
  on(channel: string, func: (...args: unknown[]) => void) {
    if (validChannels.includes(channel)) {
      const subscription = (_event: Electron.IpcRendererEvent, ...args: unknown[]) =>
        func(...args);
      ipcRenderer.on(channel, subscription);
      return () => {
        ipcRenderer.removeListener(channel, subscription);
      };
    }
    return undefined;
  },
  send(channel: string, ...args: unknown[]) {
    if (validChannels.includes(channel)) {
      ipcRenderer.send(channel, ...args);
    }
  },
});
