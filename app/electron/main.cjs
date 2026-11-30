// Electron main process: starts the Python MPC server from the local venv, then opens
// a window on the React UI (Vite dev server in `npm run dev`, built files otherwise).
const { app, BrowserWindow } = require("electron");
const { spawn, spawnSync } = require("node:child_process");
const path = require("node:path");
const fs = require("node:fs");

const PORT = process.env.TAG_MPC_PORT || "8765";
const backendDir = path.resolve(__dirname, "..", "..", "backend");
let backend = null;

function pythonPath() {
  const win = path.join(backendDir, ".venv", "Scripts", "python.exe");
  const nix = path.join(backendDir, ".venv", "bin", "python");
  if (fs.existsSync(win)) return win;
  if (fs.existsSync(nix)) return nix;
  console.warn("[tag-mpc] backend/.venv not found, falling back to system python");
  return process.platform === "win32" ? "python" : "python3";
}

function startBackend() {
  if (process.env.TAG_MPC_NO_BACKEND) return; // backend started separately
  backend = spawn(pythonPath(), ["-m", "tag_mpc.server", "--port", PORT], {
    cwd: backendDir,
    stdio: "inherit",
    windowsHide: true,
  });
  backend.on("exit", (code) => console.log(`[tag-mpc] backend exited (${code})`));
}

function createWindow() {
  const win = new BrowserWindow({
    width: 1280,
    height: 820,
    minWidth: 900,
    minHeight: 600,
    backgroundColor: "#0f1115",
    title: "Tag MPC",
    autoHideMenuBar: true,
    webPreferences: { contextIsolation: true, nodeIntegration: false },
  });
  const devUrl = process.env.VITE_DEV_SERVER_URL;
  if (devUrl) win.loadURL(devUrl);
  else win.loadFile(path.join(__dirname, "..", "dist", "index.html"));
}

app.whenReady().then(() => {
  startBackend();
  createWindow();
});

function stopBackend() {
  if (!backend || backend.exitCode !== null) return;
  if (process.platform === "win32") {
    // A venv's python.exe is a launcher that spawns the real interpreter as a child;
    // kill the whole tree or the server is orphaned and keeps holding the port.
    spawnSync("taskkill", ["/pid", String(backend.pid), "/T", "/F"], { windowsHide: true });
  } else {
    backend.kill();
  }
  backend = null;
}
app.on("window-all-closed", () => {
  stopBackend();
  app.quit();
});
app.on("before-quit", stopBackend);
