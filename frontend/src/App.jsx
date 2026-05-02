import { useState, useEffect } from "react";

const API_URL = "http://localhost:3001";

export default function App() {
  const [length, setLength] = useState(4);
  const [target, setTarget] = useState("CUDA");
  const [maxAttempts, setMaxAttempts] = useState(0);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  
  // Timer and animation states
  const [elapsed, setElapsed] = useState(0);
  const [searchedCount, setSearchedCount] = useState(0);

  useEffect(() => {
    let timer;
    if (loading) {
      const startTime = Date.now();
      timer = setInterval(() => {
        const now = Date.now();
        const diff = now - startTime;
        setElapsed(diff);
        // Simulate ~2B hashes/sec for visuals (or ~2 hashes per nanosecond)
        setSearchedCount(Math.floor(diff * 2000000));
      }, 50);
    } else {
      setElapsed(0);
      setSearchedCount(0);
    }
    return () => clearInterval(timer);
  }, [loading]);

  const handleLengthChange = (e) => {
    const len = Number(e.target.value);
    setLength(len);
    setTarget((prev) => {
      const trimmed = prev.slice(0, len);
      if (trimmed.length === len) return trimmed;
      return trimmed.padEnd(len, "A");
    });
  };

  const handleTargetChange = (e) => {
    setTarget(e.target.value.slice(0, length));
  };

  const handleAttemptsChange = (e) => {
    const value = e.target.value.replace(/\D/g, "");
    setMaxAttempts(value === "" ? 0 : Number(value));
  };

  const runSearch = async () => {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const res = await fetch(`${API_URL}/search`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ length, target, maxAttempts }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Request failed");
      setResult(data);
    } catch (err) {
      setError(err.message || "Error");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      <div className="main-panel cyber-container">
        <h1>CUDA Password Search</h1>
        <p className="sub">GPU-accelerated brute force search (DJB2 hash)</p>

        <div className="form">
          <label>
            <span className="label-text">Password length (1–20)</span>
            <select value={length} onChange={handleLengthChange}>
              {Array.from({ length: 20 }, (_, i) => i + 1).map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
          </label>

          <label>
            <span className="label-text">Target string</span>
            <input
              value={target}
              onChange={handleTargetChange}
              placeholder="e.g. CUDA"
            />
          </label>

          <label>
            <span className="label-text">Max attempts (0 = full search)</span>
            <input
              value={maxAttempts}
              onChange={handleAttemptsChange}
              placeholder="10000000"
            />
          </label>

          <button onClick={runSearch} disabled={loading || target.length !== length}>
            {loading ? "Initializing Kernels..." : "Execute Search"}
          </button>
        </div>

        {error && <div className="error">ERROR: {error}</div>}

        {result && (
          <div className="result terminal-box">
            <div className="row">
              <span>Status</span>
              <strong className={result.found ? "success" : "fail"}>
                {result.found ? "MATCH FOUND" : "NOT FOUND"}
              </strong>
            </div>
            <div className="divider"></div>
            <div className="row">
              <span>Password</span>
              <strong className="highlight">{result.password || "(none)"}</strong>
            </div>
            <div className="row">
              <span>CPU Time</span>
              <strong>{result.cpu_time.toFixed(4)} s</strong>
            </div>
            {result.cpu_timed_out && (
              <div className="row">
                <span>CPU Status</span>
                <strong className="fail">Timed out (20s)</strong>
              </div>
            )}
            <div className="row">
              <span>GPU Time</span>
              <strong>{result.gpu_time.toFixed(4)} s</strong>
            </div>
            <div className="row">
              <span>Performance</span>
              <strong className="highlight">{result.speedup.toFixed(2)}x Speedup</strong>
            </div>
            <div className="row">
              <span>Total Attempts</span>
              <strong>{result.attempts.toLocaleString()}</strong>
            </div>
            <div className="row">
              <span>Truncated</span>
              <strong>{String(result.truncated)}</strong>
            </div>
          </div>
        )}
      </div>

      <div className="side-panel">
        <div className="cyber-container telemetry">
          <div className="telemetry-bar"></div>
          <p className={loading ? "blinking" : ""}>
            UPLINK: {loading ? "ACTIVE" : "IDLE"}
          </p>
          <p>
            ELAPSED: <span className="highlight">{(elapsed / 1000).toFixed(2)}s</span>
          </p>
          <p>
            VRAM EST. HASHES: <span className="highlight">{searchedCount.toLocaleString()}</span>
          </p>
          <div className="divider" style={{ margin: "16px 0" }}></div>
          <p style={{ fontSize: "0.8rem", color: "#58a590" }}>
            Kernel: sm_89<br/>
            Threads/Block: 256<br/>
            Blocks: 65535
          </p>
        </div>
      </div>
    </div>
  );
}
