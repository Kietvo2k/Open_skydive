# Open_skydive — Architecture & Design Specification

## 1. Goal & Design Constraints

Build an open-source, ToS-compliant desktop computer-use agent competing with **OpenAI Skydive**, designed around five hard constraints:

1. **No Live API required:** Works purely on top of standard request/response or streaming-JSON turns.
2. **Official Antigravity integration (ToS-safe):** Uses the user's existing Google Antigravity sign-in exclusively via official `agy` CLI (`agy server`, `--input-format stream-json --output-format stream-json`, `--json-schema`, `agy acp`) and **MCP** — never extracts raw OAuth tokens or calls undocumented endpoints.
3. **Continuous local perception & reflex at ≥ 15 FPS:** Local frame pipeline runs continuously at 15–30+ FPS (`< 30 ms` local processing latency) without spamming cloud models.
4. **Model-agnostic vision adapter (future-proof for image-only agents):** Current Gemini models support video/images, while future or third-party models may only accept static images. Layer 1 converts temporal screen changes into **Delta JSON (UIA + OCR)** plus a **timestamped `2x2` Keyframe Strip** image so *any* image-only model understands motion over time.
5. **Human-first safety:** Any user mouse movement or `Esc` keypress immediately interrupts queued actions; destructive actions pause behind an explicit approval gate.

---

## 2. System Architecture (4 Decoupled Layers)

```mermaid
flowchart TD
    Screen["Desktop Screen (30-60 Hz)"] --> L1["Layer 1: Local Perception Stream\n(>=15-30 FPS, DXGI/mss + Diff + UIA + Dirty-Rect OCR)"]
    L1 --> State["SharedState (In-Memory Ring Buffer + Delta Queue)"]
    State --> L2["Layer 2: Local Reflex & Action Runtime\n(>=15 FPS micro-policies + Human Override + Approval Gate)"]
    State --> Adapter["Model-Agnostic Frame Adapter\n(Delta JSON + 2x2 Keyframe Strip)"]
    Adapter --> L3["Layer 3: Pipelined Fast Workers\n(2-3 warm `agy` stream-json workers, gemini-4-hydrogen-low)"]
    Adapter --> L4["Layer 4: Deep Planner & Verifier\n(1 warm `agy` worker, gemini-4-neon-medium/high)"]
    L4 -- "Multi-step Plan & Reflex Rules" --> L2
    L4 -- "Tactical Guidance" --> L3
    L3 -- "ActionSpec / ReflexRule JSON" --> L2
    L2 --> OS["OS Input (Dry-Run or Live Mouse/Keyboard)"]
    MCP["Official MCP Stdio Server"] <--> State
    MCP <--> L2
```

### Layer 1 — Local Perception Stream (`src/open_skydive/perception/`)
- **`capture.py`:** High-speed screen capture using `dxcam` (DXGI Desktop Duplication on Windows) with automatic fallback to `mss`. Reports rolling FPS and capture latency.
- **`diff.py`:** Fast vectorized `numpy` frame differencing on downscaled luma grids to compute `change_ratio` and bounding boxes (`dirty_rects`) of changed screen regions.
- **`uia.py`:** Lightweight Windows UI Automation (`uiautomation`) snapshot of the focused window (buttons, edits, tabs, window title, exact bounding boxes) throttled independently so it never blocks the 15–30 FPS capture loop.
- **`ocr.py`:** Pluggable local OCR (`RapidOCR` via ONNX Runtime, with graceful no-op fallback if unavailable). Runs **only on dirty rects** and throttled to changed regions so CPU/GPU usage stays low.
- **`adapter.py`:** **Model-Agnostic Frame Adapter.** Builds:
  1. Compact **Delta JSON** (active window, UIA controls, newly appeared/changed OCR lines, cursor position, recent action outcomes).
  2. **Timestamped `2x2` Keyframe Strip** (PNG/JPEG) stitched from the last 4 significant keyframes — allowing image-only models to perceive motion/transitions without video APIs.
- **`stream.py`:** Runs the continuous ≥15 FPS loop, maintains a bounded ring buffer (`SharedState`), and emits `ScreenDelta` events when meaningful change occurs.

### Layer 2 — Local Reflex & Action Runtime (`src/open_skydive/runtime/`)
- **`safety.py`:**
  - `HumanOverrideMonitor`: Watches cursor delta and `Esc` key via `pynput`. If the user moves the mouse outside expected executor motion or presses `Esc`, triggers an immediate `ABORT` flag clearing all pending actions.
  - `ApprovalGate`: Classifies actions by risk (`safe`, `confirm`, `blocked`). Destructive hotkeys (`Alt+F4`, `Shift+Delete`), terminal destructive commands, or sensitive sends require explicit confirmation.
- **`executor.py`:** Executes typed `ActionSpec` (`click`, `double_click`, `type_text`, `hotkey`, `scroll`, `wait`, `move`) with `dry_run=True` default for safe testing.
- **`reflex.py`:** Evaluates active **ReflexRules** at ≥15 FPS directly against `SharedState` (e.g., `when_text_appears("Continue") -> click_match`, `scroll_until_text("Submit")`). This delivers true `< 30 ms` local reactivity without waiting for cloud round-trips.

### Layer 3 — Pipelined Fast Workers (`src/open_skydive/workers/fast_pool.py`)
- Uses `AgyStreamWorker` (`agy_client.py`): spawns persistent `agy` CLI processes using official flags:
  - `--model gemini-4-hydrogen-low`
  - `--input-format stream-json --output-format stream-json`
  - `--disable-slash-commands --print`
- Maintains **2–3 staggered/pipelined workers** behind a **token-bucket rate limiter** (`max_calls_per_minute`, `min_interval_sec`) and **change gate** (never calls cloud when the screen is idle).
- Outputs strict structured JSON (`ActionSpec` + optional `ReflexRule` + `escalate_to_planner` flag).

### Layer 4 — Deep Planner & Verifier (`src/open_skydive/workers/deep_planner.py`)
- Runs a dedicated slower worker (`gemini-4-neon-medium` or `gemini-4-hydrogen-high`).
- Invoked on:
  1. Initial user goal decomposition.
  2. Escalation from Layer 3 (stuck loop, repeated action failure, unexpected modal).
  3. Final goal verification before reporting completion.
- Produces a `PlanSpec` (ordered milestones, active `ReflexRule` hints, and stop criteria).

### MCP Server (`src/open_skydive/mcp_server.py`)
- Exposes Layer 1 & Layer 2 over official **Model Context Protocol (stdio)** so Antigravity, Claude Code, Codex, or any future agent can read real-time `get_screen_state`, `get_keyframe_strip`, `register_reflex_rule`, and `execute_action` directly.

---

## 3. Why Not 15 Cloud Requests/Second?

Pipelining 15 concurrent cloud subagents to hit 15 decisions/sec has two fatal flaws:
1. **Latency ≠ Throughput:** Even with 15 parallel workers, each decision is still ~1–2 seconds stale relative to the live screen.
2. **Quota & Rate-Limit Risk:** 900 cloud requests/minute risks quota exhaustion and account flags.

By pushing **15–30 FPS perception + reflex execution** into Layers 1–2 (local) and keeping cloud calls **change-gated at ~0.2–1 req/s** in Layers 3–4, the system achieves both smooth real-time responsiveness and ToS/quota safety.

---

## 4. Roadmap for Review & Upgrades

Areas intentionally structured for easy iteration by a reviewing agent:
1. **Visual Grounding Upgrade:** Plug in `OmniParser v2` / `Florence-2` / local YOLO on RTX 3060 (12GB VRAM) inside `perception/ocr.py` for icon-level bounding boxes in games and canvas apps where UIA has no nodes.
2. **Context Compaction in Persistent Workers:** Automatically recycle `AgyStreamWorker` sessions after `N` turns (e.g., 20 turns) while carrying forward only the compact `PlanSpec` + last 5 actions so prompt cache stays fast and context never bloats.
3. **Voice Input (Local ASR):** Add `faster-whisper` (runs on RTX 3060 in <150ms) feeding voice steering directly into `Orchestrator.update_goal()` to match Skydive's full voice-steering UX.
4. **Desktop Overlay HUD:** Lightweight transparent PySide6/Tkinter overlay showing live FPS, active plan, reflex rules, and 1-click pause/approve.
5. **ACP Native Client:** Add an `agy acp` client backend alongside `stream-json` in `agy_client.py` for even tighter IDE/desktop integration.

---

## 5. Verified Baseline Benchmarks (2026-12-30, Windows 11, i5-12400F, RTX 3060 12GB)

| Benchmark | Command | Measured Result |
|---|---|---|
| **Layer 1 Local Perception** (`mss` + `rapidocr-onnxruntime` + `uiautomation` all enabled) | `open-skydive bench-fps --seconds 3 --target-fps 25` | **18.19 FPS sustained** (68 frames / 3.74s), avg capture+diff **38.53 ms**, `target_met_15fps: true` |
| **Layer 3 `agy` Persistent Worker (`gemini-4-hydrogen-low`) — Turn 1 (cold cache)** | `open-skydive bench-agy --model gemini-4-hydrogen-low --turns 2` | **4,237.6 ms** (`cache_read_tokens: 0`) |
| **Layer 3 `agy` Persistent Worker (`gemini-4-hydrogen-low`) — Turn 2 (warm cache)** | `open-skydive bench-agy --model gemini-4-hydrogen-low --turns 2` | **2,235.1 ms** (`cache_read_tokens: 16,402` — ~47% latency reduction) |
