const path = require("path");
const fs   = require("fs");
const express = require("express");
const cors    = require("cors");
const { spawn } = require("child_process");

const app = express();
app.use(cors());
app.use(express.json());

const exePath = path.resolve(__dirname, "..", "add.exe");
const REQUEST_TIMEOUT_MS = 3600000; // 1 hr timeout // changed to 1 hour as per request to not have GPU time limit.

let worker       = null;
let pending      = [];        // { resolve, reject }[]
let stdoutBuffer = "";
let stderrBuffer = "";        // accumulated but not acted on

function startWorker() {
  if (worker) return;

  if (!fs.existsSync(exePath))
    throw new Error(`Executable not found at ${exePath}`);

  worker = spawn(exePath, ["--serve"], { stdio: ["pipe", "pipe", "pipe"] });

  worker.on("error", (err) => {
    worker = null;
    stdoutBuffer = "";
    drainPending(err);
  });

  worker.stdout.on("data", (chunk) => {
    stdoutBuffer += chunk.toString();
    let idx;
    while ((idx = stdoutBuffer.indexOf("\n")) >= 0) {
      const line = stdoutBuffer.slice(0, idx).trim();
      stdoutBuffer = stdoutBuffer.slice(idx + 1);
      if (!line) continue;

      if (line.startsWith("RESULT ")) {
        const payload = line.slice("RESULT ".length).trim();
        const resolver = pending.shift();
        if (!resolver) { console.warn("Unexpected RESULT with no pending request"); continue; }
        try {
          resolver.resolve(JSON.parse(payload));
        } catch {
          resolver.reject(new Error("Invalid JSON from worker: " + payload));
        }
      } else if (line.startsWith("ERROR")) {
        const resolver = pending.shift();
        if (resolver) resolver.reject(new Error(line));
      }
      // Any other stdout lines (startup banners etc.) are silently ignored
    }
  });

  // ✅ FIX 1 — stderr is for logging only; never touches pending
  stderrBuffer = "";
  worker.stderr.on("data", (chunk) => {
    stderrBuffer += chunk.toString();
    console.error("[worker stderr]", chunk.toString().trimEnd());
  });

  worker.on("exit", (code) => {
    worker = null;
    stdoutBuffer = "";
    if (pending.length)
      drainPending(new Error(`Worker exited unexpectedly (code ${code})`));
  });
}

function drainPending(err) {
  const snapshot = pending.splice(0);   // atomically clear queue
  for (const r of snapshot) r.reject(err);
}

function stopWorker() {
  if (!worker) return;
  worker.kill();
  worker = null;
  stdoutBuffer = "";
}

// ✅ FIX 2 + 3 + 4
function runSearch(len, target, maxAttempts) {
  // FIX 3 — surface startWorker errors as a rejected promise
  try {
    startWorker();
  } catch (err) {
    return Promise.reject(err);
  }

  return new Promise((resolve, reject) => {
    // FIX 2 — keep a reference to the entry so the timeout can remove it
    const entry = {
      resolve: (data) => { clearTimeout(timer); resolve(data); },
      reject:  (err)  => { clearTimeout(timer); reject(err);  },
    };

    const timer = setTimeout(() => {
      // Remove only this entry from the queue
      const idx = pending.indexOf(entry);
      if (idx !== -1) pending.splice(idx, 1);
      stopWorker();
      reject(new Error("Search timed out"));
    }, REQUEST_TIMEOUT_MS);

    pending.push(entry);

    // FIX 4 — guard against a dying stdin
    if (!worker || !worker.stdin.writable) {
      pending.pop();
      clearTimeout(timer);
      return reject(new Error("Worker stdin not writable"));
    }

    const attempts = Number.isFinite(maxAttempts) ? maxAttempts : 0;
    worker.stdin.write(`${len} ${target} ${attempts}\n`);
  });
}

// Routes unchanged
app.get("/health", (_req, res) => res.json({ ok: true }));

app.post("/search", async (req, res) => {
  const { length, target, maxAttempts } = req.body || {};
  const len = Number(length);

  if (!Number.isInteger(len) || len < 1 || len > 20)
    return res.status(400).json({ error: "length must be 1..20" });

  if (typeof target !== "string" || target.length !== len || !/^[\x20-\x7E]+$/.test(target))
    return res.status(400).json({ error: "target must be printable ASCII with matching length" });

  const attempts = maxAttempts === undefined ? 0 : Number(maxAttempts);
  if (!Number.isInteger(attempts) || attempts < 0)
    return res.status(400).json({ error: "maxAttempts must be a non-negative integer" });

  try {
    res.json(await runSearch(len, target, attempts));
  } catch (err) {
    res.status(500).json({ error: err.message || "worker error" });
  }
});

const PORT = process.env.PORT || 3001;
app.listen(PORT, () => console.log(`Backend listening on http://localhost:${PORT}`));