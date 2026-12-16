---
name: visualizer
description: >-
  Launch and stream live workspace, file-diff, process, quota, and multi-agent
  swarm telemetry to the Antigravity Visualizer web UI. Activate this skill when
  the user says "launch visualizer", "open visualizer", "visualize swarm",
  "start visualizer", or asks to monitor live codebase and swarm activity.
---

# Visualizer Skill

Real-time anatomical workspace and multi-agent swarm telemetry dashboard powered
by FastAPI, Watchdog, psutil, and WebSockets (`127.0.0.1:4173`).

## Trigger Phrases

Activate this skill whenever the user requests any of the following:
- `"launch visualizer"`
- `"open visualizer"`
- `"visualize swarm"`
- `"show live swarm activity"` or `"monitor workspace in visualizer"`

## Launching Visualizer (Windows PowerShell)

Start the Visualizer server as a background daemon pointed at the active
workspace using the skill's dedicated virtual environment:

```powershell
& "C:\Users\mukun\.gemini\antigravity\skills\visualizer\.venv\Scripts\python.exe" "C:\Users\mukun\.gemini\antigravity\skills\visualizer\launch.py" --workspace "<WORKSPACE_PATH>" --port 4173 --open
```

- Omit `--open` for headless startup when a browser tab is already open at
  `http://localhost:4173`.
- Verify server readiness in PowerShell:

```powershell
Invoke-RestMethod -Uri "http://localhost:4173/api/health"
```

Expected response:

```json
{
  "status": "ok",
  "workspace": "<RESOLVED_WORKSPACE_PATH>",
  "version": "1.0.0"
}
```

> **First-time setup fallback:** If `.venv\Scripts\python.exe` does not exist
> yet, initialize it once:
> ```powershell
> python -m venv "C:\Users\mukun\.gemini\antigravity\skills\visualizer\.venv"
> & "C:\Users\mukun\.gemini\antigravity\skills\visualizer\.venv\Scripts\pip.exe" install -r "C:\Users\mukun\.gemini\antigravity\skills\visualizer\backend\requirements.txt"
> ```

## Multi-Agent Swarm 1-Line Event Emission Protocol

Every coordinator, squad head, and worker in an active swarm must emit
lifecycle transitions (`idle` / `working` / `completed` / `error`) using the
1-line CLI helper [`emit_event.py`](./emit_event.py). Include this command in
each spawned worker's brief so the Visualizer HUD tracks live file targets and
quota consumption:

```powershell
& "C:\Users\mukun\.gemini\antigravity\skills\visualizer\.venv\Scripts\python.exe" "C:\Users\mukun\.gemini\antigravity\skills\visualizer\emit_event.py" --workspace "<WORKSPACE_PATH>" --agent "<AGENT_NAME>" --role worker --status working --task "<SHORT_TASK>" --file "<RELATIVE_FILE_PATH>"
```

### Lifecycle Emission Rules for Swarms

1. **On Dispatch (`Coordinator` / `Head`):**
   ```powershell
   & "C:\Users\mukun\.gemini\antigravity\skills\visualizer\.venv\Scripts\python.exe" "C:\Users\mukun\.gemini\antigravity\skills\visualizer\emit_event.py" --workspace "." --agent "W1" --role worker --status idle --task "Assigned backend watcher"
   ```
2. **On Active File Work (`Worker`):**
   ```powershell
   & "C:\Users\mukun\.gemini\antigravity\skills\visualizer\.venv\Scripts\python.exe" "C:\Users\mukun\.gemini\antigravity\skills\visualizer\emit_event.py" --workspace "." --agent "W1" --role worker --status working --task "Editing watcher.py" --file "backend/watcher.py"
   ```
3. **On Completion or Failure (`Worker`):**
   ```powershell
   & "C:\Users\mukun\.gemini\antigravity\skills\visualizer\.venv\Scripts\python.exe" "C:\Users\mukun\.gemini\antigravity\skills\visualizer\emit_event.py" --workspace "." --agent "W1" --role worker --status completed --task "Finished watcher.py" --file "backend/watcher.py"
   ```

### Dual-Path Delivery Guarantee

- `emit_event.py` atomically appends an `agent_update` JSON line matching
  [`contracts/schema.json`](./contracts/schema.json) to
  `<workspace>/.visualizer/events.jsonl` (tailed in real time by `SwarmReader`).
- It also sends a best-effort `POST http://localhost:4173/api/events` (or
  `--port <PORT>`) for instant WebSocket broadcast and quota accounting,
  silently succeeding even when the server is offline.

## Live Simulation and Verification

To preview file-node and agent lifecycle animation while the server is
running, use [`tests/simulate_swarm.py`](./tests/simulate_swarm.py):

```powershell
& "C:\Users\mukun\.gemini\antigravity\skills\visualizer\.venv\Scripts\python.exe" "C:\Users\mukun\.gemini\antigravity\skills\visualizer\tests\simulate_swarm.py" --workspace "<WORKSPACE_PATH>" --port 4173 --speed 1.0
```

It emits `W1:Watcher`, `W4:MainHive`, and `W7:GLSLShaders` events and uses a
temporary `_sim_visualizer_test.py` for add/modify/remove events. Cleanup
removes its temporary file and emits `idle` for each simulated agent, including
when interrupted. `--speed 4` shortens the choreography waits.

For the live release gate, build the frontend first, then run
`tests\test_e2e_live.py`. The test starts a real backend on an ephemeral port,
uses a temporary workspace and isolated temporary home for quota persistence,
and checks the static bundle, REST endpoints, WebSocket events, watcher diffs,
and simulation cleanup. See the `Live Release Gate` section in `README.md` for
PowerShell commands.
