# Open_skydive

Open-source, ToS-compliant **4-layer real-time desktop computer-use agent** competing with OpenAI Skydive — built to run on top of an existing **Google Antigravity (`agy`)** sign-in (via official `agy` CLI `stream-json` / `server` and MCP), **without** requiring Gemini Live API, and designed to stay **model-agnostic** for future image-only AI agents.

## Why 4 Layers?

Streaming 15–30 FPS directly to a cloud LLM violates rate limits and still suffers ~1–2s round-trip latency. `Open_skydive` decouples **continuous local perception & reflex (≥15–30 FPS, <30ms)** from **event-driven cloud reasoning**:

1. **Layer 1 — Local Perception Stream (`≥15–30 FPS`):** DXGI (`dxcam`) / `mss` capture + numpy dirty-rect diff + Windows UI Automation (`uiautomation`) + local OCR (`RapidOCR` on dirty regions) + **Model-Agnostic Frame Adapter** (Delta JSON + timestamped `2x2` Keyframe Strip so image-only models understand motion over time).
2. **Layer 2 — Local Action & Reflex Runtime (`≥15 FPS`):** Executes micro-policies locally (e.g., *wait-for-text-then-click*, *scroll-until-visible*) with **hard human-override** (moving the mouse or pressing `Esc` cancels all queued actions immediately) and **approval gates** for destructive actions.
3. **Layer 3 — Pipelined Fast Workers (`agy` CLI + `gemini-4-hydrogen-low`):** 2–3 warm persistent `agy` processes using official `--input-format stream-json --output-format stream-json` + `--json-schema`, rate-limited and change-gated so cloud calls stay within ~0.2–1 req/s.
4. **Layer 4 — Deep Planner & Verifier (`agy` CLI + `gemini-4-neon-medium/high`):** Runs asynchronously for complex multi-step plans, stuck recovery, and final verification, pushing updated rules/plans down to Layers 2–3.

## Quick Start

```powershell
# 1. Create venv & install
uv venv .venv
uv pip install -e ".[dev,mcp]"

# Optional Windows acceleration & local OCR
uv pip install dxcam uiautomation rapidocr-onnxruntime

# 2. Check environment, agy auth, GPU, capture backends
.venv\Scripts\open-skydive doctor

# 3. Benchmark local Layer 1 stream FPS (target >= 15 FPS)
.venv\Scripts\open-skydive bench-fps --seconds 5 --target-fps 20

# 4. Benchmark persistent agy stream-json worker latency
.venv\Scripts\open-skydive bench-agy --model gemini-4-hydrogen-low --turns 2

# 5. Launch the always-on-top Skydive Desktop Overlay HUD (pre-warmed, live steering)
.venv\Scripts\open-skydive app

# 6. Or run dry-run demo from CLI
.venv\Scripts\open-skydive run --goal "Inspect active window and report next step"

# 7. Or run as an official MCP server for Antigravity / Claude / Codex
.venv\Scripts\open-skydive mcp
```

## Documentation

- Full architecture, trade-offs, benchmarks, and upgrade roadmap: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
