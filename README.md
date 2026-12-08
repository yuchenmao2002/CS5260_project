# SmartFlight - Intelligent Travel Planning Agent

> Multi-turn travel assistant for flights, hotels, itineraries, and attractions — NUS CS5260 Deep Learning II project.

SmartFlight chats in natural language (Chinese / English), keeps durable trip context across turns, and only executes the products the user asked for **this turn**. Live quotes come from real sources when available; otherwise the UI shows historical reference or an honest “unavailable” state with booking links — never LLM-invented prices.

## Architecture (selected)

- **LangGraph Reason ↔ Tools dual-node ReAct** — one reasoner call may emit several tools; tools run in parallel under an execution budget; final reply unbinds tool schemas.
- **Structured state** — `trip_context`, layered `user_preferences` / `preference_overrides`, SQLite checkpointer, and deterministic temporal resolution for cross-turn inheritance, corrections, clarification, and resume.
- **Context efficiency (X13)** — final-reply history compaction of older tool batches; clear temporary preference overlays when the real trip origin/destination changes; no extra Interpret LLM / TodoList / FSM.

Five business tools: `search_flights`, `search_hotels`, `plan_itinerary`, `query_attractions`, `record_trip`.

## What it does

- **Flights** — live Google Flights search via the existing protobuf/`fast_flights` path (within a configurable horizon, default 30 days). Book Now opens Google Flights directly.
- **Hotels** — live Browser Quote (Playwright) when healthy, with circuit breaker; falls back to historical / booking-site links.
- **Itineraries** — LLM-assisted day plans; only re-run when the user asks to plan or adjust.
- **Attractions / 5A** — local China 5A catalog plus Wikipedia map enrichment for wiki + map links.
- **User profiles** — optional home city, hotel prefs, direct-only, interests/pace; applied when the user attaches prefs for that chat.

### Turn isolation (important)

| Persist across turns | Execute only if this turn’s ops say so |
|---|---|
| TripContext (dates, city, travelers, …) | `search_flights` / `search_hotels` / `plan_itinerary` / attractions ops |
| Historical ResultStore | Cards shown for this turn’s result types only |

Refreshing flights or hotels does **not** re-ask itinerary preferences or regenerate the plan. Frontend cards (itinerary, hotels, attractions, flights) share the same trip-card layout with clear section titles.

## Cross evaluation (Ours X13 vs Baseline)

Frozen **96 tasks / 278 dialogue turns**, shared clock `2026-12-07 15:00 Asia/Shanghai`, model `deepseek-chat`, **temperature 0**, unified **final-result Oracle** (result visibility + necessary business action family + hard-constraint checks). Action-layer tool-name JTAA is diagnostic only and is **not** used to fail Baseline.

Baseline: frozen tip of [zhenyanlab/SmartFlight-Agent](https://github.com/zhenyanlab/SmartFlight-Agent) (`0aa9e903…`).  
Ours: selected lightweight build **X13** = E1 prompt/schema slim + final-reply context compaction + preference-override cleanup on trip identity change.

| Metric (executable business subset, n=74) | **Ours X13** | Baseline |
|---|---:|---:|
| Business TCR (expected behavior) | **81.1%** | 62.2% |
| Multi-turn TCR (expected behavior, n=29) | **100%** | 79.3% |
| Robust retention (chitchat / switch / pref-override) | **100%** | 81.3% |
| TAR / TPS (tokens ÷ expected successes) | 32410 | **28912** |
| Same-success subset token ratio (Ours ÷ Baseline) | 1.54× | 1.0 |
| P95 latency | **15.8 s** | 136.0 s |
| Usage coverage | 100% | 100% |

Relative to Baseline under this Oracle: expected-behavior success **+18.9 pp**; P95 latency **−88.4%** (136.0s → 15.8s). Ours remains lighter to deploy (SQLite checkpointer; no MySQL / Playwright supplier chain for the agent control path) but still uses more tokens on matched successes (~1.54×).

## Quick Start

### Prerequisites

- Python 3.11+
- Node.js 20+
- (Optional) Docker / Dev Containers
- (Optional) Playwright Chromium for hotel Browser Quote: `python -m playwright install chromium`

### Development

**Option 1: DevContainer (recommended)**

1. Open in VS Code/Cursor
2. "Reopen in Container"
3. In terminal:
   - Backend: `cd backend && python -m uvicorn smartflight.main:app --reload --host 0.0.0.0 --port 8000`
   - Frontend: `cd frontend && npm run dev`
4. Open http://localhost:5173

If an existing container reports a missing Python package such as `ModuleNotFoundError: No module named 'mcp'`, rerun the setup script from the workspace root:

```bash
bash .devcontainer/post-create.sh
```

Alternatively, rebuild the container so VS Code runs the script automatically.

**Option 2: Local**

```bash
# Backend
cd backend
cp .env.example .env
pip install -r requirements.txt
pip install -e ../flights-search
pip install -e .
python -m uvicorn smartflight.main:app --reload --port 8000

# Frontend (new terminal)
cd frontend
npm install
npm run dev
```

Common local ports used in this repo: API `8000` or `8001`, Vite `5173`.

### Environment Variables

Backend-only secrets stay in the backend runtime environment (`backend/.env`). See `backend/.env.example`.

| Variable | Purpose |
|---|---|
| `DEEPSEEK_API_KEY` | LLM extraction / planning (DeepSeek by default) |
| `LLM_BASE_URL` / `LLM_MODEL` / `LLM_FAST_MODEL` | Optional model overrides |
| `FLIGHT_LIVE_SEARCH_HORIZON_DAYS` | Live flight API window (default `30`) |
| `BROWSER_QUOTE_*` | Hotel Playwright quote service, breaker, cache, concurrency |
| `BROWSER_QUOTE_FLIGHTS_COMPARE` | Optional Playwright flight shadow compare (default `false`; flights stay on `fast_flights`) |

Do not put API keys in the frontend. Frontend `VITE_*` variables are exposed to the browser.

Example Docker Compose pattern for the backend service:

```yaml
services:
  backend:
    build: ./backend
    env_file:
      - ./backend/.env
    environment:
      DEEPSEEK_API_KEY: ${DEEPSEEK_API_KEY}
```

### Tests

```bash
cd backend
$env:PYTHONPATH="src"   # PowerShell
pytest

# Turn isolation / FSM / quote degrade focused set
pytest tests/test_turn_isolation.py tests/test_trip_fsm_modes.py tests/test_trip_planning.py tests/test_arch_simplify.py -q
```

Point-to-point acceptance dialogues (chat API): `backend/_e2e_p2p_runner.py` against a live API on `http://127.0.0.1:8001`. Specs live under `docs/`.

## Project Structure

```
├── backend/                 # FastAPI (src layout)
│   ├── src/smartflight/
│   │   ├── main.py
│   │   ├── agent/           # LangGraph Reason ↔ Tools ReAct (+ v4_context / runtime)
│   │   ├── routers/         # /api/chat, conversations, profiles, …
│   │   ├── services/        # preferences, temporal, privacy, scenic_5a, …
│   │   └── data/            # 5A catalog, geo seed, quote reference samples
│   ├── tests/
│   ├── scripts/             # quote stability / catalog tooling
│   └── pyproject.toml
├── frontend/                # React + Vite chat UI, profiles, conversation list
├── docs/                    # Point-to-point acceptance cases
├── flights-search/          # Local Google Flights client package
└── .devcontainer/
```

## Quote & degrade policy

1. Prefer **live** verified quotes (`live_quote`).
2. Else **historical_reference** from stored real quotes (traceable).
3. Else **unavailable** + correct Google Flights / Hotels / Booking.com links.
4. Never fill prices with LLM estimates or invented defaults.
5. Google Hotels access blocks trip the circuit breaker; do not retry through a blocked source until cooldown.
