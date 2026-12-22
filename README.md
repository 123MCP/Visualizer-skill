# Antigravity Visualizer

Real-time anatomical workspace scanner, live unified-diff file watcher, process
poller, quota ledger, and multi-agent swarm telemetry server for Antigravity.

## Quick Start (First-Time Setup, Windows PowerShell)

1. Open the Visualizer folder (for example, `$env:USERPROFILE\.gemini\antigravity\skills\visualizer` if installed as an Antigravity skill, or wherever you cloned this repo):
   ```powershell
   cd "<path-to-visualizer>"
   ```
2. Create a Python virtual environment:
   ```powershell
   python -m venv .venv
   ```
3. Install the backend dependencies:
   ```powershell
   .\.venv\Scripts\pip.exe install -r backend\requirements.txt
   ```

## Launch the Visualizer

Start the local server and open the UI in your default browser:

```powershell
Set-Location "<path-to-visualizer>"
.\.venv\Scripts\python.exe launch.py --workspace "<path-to-your-project>" --port 4173 --open
```

- `--workspace` tells Visualizer which codebase to watch (use `--workspace .` to inspect the Visualizer repo itself).
- Open <http://localhost:4173> if it does not open automatically.
- Press `Ctrl+C` in the PowerShell window to stop the server.

### Frontend Dev Mode (Optional)

For frontend development with Vite hot reload, run the backend and frontend in separate PowerShell windows. Start the backend without `--open`, then run:

```powershell
Set-Location "<path-to-visualizer>\frontend"
npm install
npm run dev
```

Open <http://localhost:5173> for the development site. Vite proxies API and WebSocket requests to the backend on port `4173`.

## Architecture

Visualizer maps any watched codebase into four deterministic anatomical zones
(`medulla`, `cervical_clavicle`, `thoracic`, `cauda_equina`) and streams unified
telemetry frames conforming to [`contracts/schema.json`](./contracts/schema.json):

- `backend/project_scanner.py` — Stack fingerprinting (`pyproject.toml`,
  `package.json`, `_quarto.yml`, `Cargo.toml`, `go.mod`, etc.) and deterministic
  4-zone directory/file mapping while ignoring build/VCS artifacts (`.git`,
  `.venv`, `node_modules`, `__pycache__`, `dist`, `build`, `.visualizer`).
- `backend/watcher.py` — Debounced `watchdog` observer emitting `file_added`,
  `file_modified`, and `file_removed` frames with unified diffs (`git diff` or
  cached `difflib.unified_diff` fallback) and exact `linesAdded`/`linesRemoved`.
- `backend/telemetry.py` — Non-blocking `psutil` process scanner tracking active
  and recently exited workspace commands (`python`, `pytest`, `quarto`, `node`,
  `npm`, `vite`, `uvicorn`, `git`).
- `backend/quota.py` — Thread-safe, atomically persisted model quota manager
  defaulting to `~/.visualizer/quota.json`.
- `backend/swarm_reader.py` — Real-time byte-offset tailer for
  `<workspace>/.visualizer/events.jsonl` (plus optional `plan.json` seeding).
- `backend/server.py` — FastAPI REST + `/ws` WebSocket broadcaster serving
  `backend/static/index.html` (or a fallback status HUD before frontend build).

## Wave 1 CLI Usage

### Launch Server

```powershell
.\.venv\Scripts\python.exe launch.py --workspace "<path-to-your-project>" --port 4173 --open
```

### Emit Swarm Agent Event

```powershell
.\.venv\Scripts\python.exe emit_event.py --workspace . --agent W1 --role worker --status working --task "Editing watcher.py" --file backend/watcher.py
```

Optional flags:
- `--id <ID>`: Explicit agent ID (defaults to `--agent`).
- `--port <PORT>`: Live server port (default `4173`).
- `--no-post`: Append only to `<workspace>/.visualizer/events.jsonl`.

### Run Backend Tests

```powershell
.\.venv\Scripts\pytest.exe tests\test_backend.py -q
```

## Live Swarm Simulation

With the Visualizer server running, replay a short file and agent choreography
in the watched workspace. The harness dispatches `W1:Watcher`, `W4:MainHive`,
and `W7:GLSLShaders`, creates/modifies/removes a temporary
`_sim_visualizer_test.py`, then returns all three agents to `idle` in cleanup:

```powershell
.\.venv\Scripts\python.exe tests\simulate_swarm.py --workspace "<path-to-your-project>" --port 4173 --speed 1.0
```

`--speed 4` plays the waits four times faster. The default workspace is this
Visualizer skill directory. The harness refuses to overwrite an existing
`_sim_visualizer_test.py` and removes the file it creates on success, error, or
Ctrl+C.

## Live Release Gate

Build the frontend before the end-to-end test so the server can serve the
current static entry and its JavaScript/CSS assets, then run the test:

```powershell
Set-Location "<path-to-visualizer>\frontend"
npx tsc --noEmit
npm run build
Set-Location "<path-to-visualizer>"
.\.venv\Scripts\pytest.exe tests\test_e2e_live.py -q
```

The live test launches the real server against a temporary workspace and an
isolated temporary user home. It checks static assets, health/quota REST,
quota persistence and WebSocket broadcast, ping/pong, normalized snapshot
paths, file lifecycle diffs, and all simulated agent lifecycle events. The
temporary home prevents test quota writes from reaching the user's quota file.

## REST & WebSocket Endpoints

| Method / Protocol | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns `{"status": "ok", "workspace": "...", "version": "1.0.0"}` |
| `GET` | `/api/quota` | Returns persisted quota state (`model`, `weeklyUsed`, `weeklyLimit`, `hourlyUsed`, `hourlyLimit`) |
| `PUT` | `/api/quota` | Partially updates and persists quota fields; broadcasts `quota_update` |
| `POST` | `/api/events` | Updates swarm agent state, increments quota on `status == "working"`, broadcasts `agent_update` + `quota_update` |
| `WS` | `/ws` | Emits initial `snapshot` on connect, replies `ping` -> `pong` (`clientTs`, `serverTs`), and streams `file_*`, `agent_update`, `process_update`, and `quota_update` frames |
