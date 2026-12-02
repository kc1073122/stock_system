# tw_quant_system

A pure-Python Taiwan stock (TWSE) quantitative backtesting, technical/chip research, and AI-assisted strategy studio. Packaged as a single all-in-one Docker image (`kc1073122/quant-system:latest`) running both the FastAPI backend (`8080`) and Next.js Web dashboard (`3000`) with zero `.env` configuration required, plus optional remote Raspberry Pi / Linux live execution mode.

> **Disclaimer**: This software is provided for quantitative research, historical backtesting, and educational purposes only. It does **not** constitute financial or investment advice. Past backtest performance does not guarantee future results.

## Quick Start (All-in-One Docker)

No `.env` file editing or Python environment setup is required. Both the **Next.js** frontend (`3000`) and **FastAPI** backend (`8080`) run inside the single `kc1073122/quant-system:latest` container:

### Option A — Docker Compose (recommended)

```bash
docker compose up -d
```

To build the all-in-one image locally from source instead of pulling:

```bash
docker compose up -d --build
```

### Option B — Direct `docker run`

```bash
docker run -d \
  --name tw-quant-system \
  -p 127.0.0.1:3000:3000 \
  -p 127.0.0.1:8080:8080 \
  -v "$(pwd)/data:/app/data" \
  -v "$(pwd)/plugins:/app/plugins" \
  kc1073122/quant-system:latest
```

Then open **http://localhost:3000** in your browser:

1. Click the **⚙️ Settings** icon in the sidebar header to configure your preferred AI Copilot provider (**Google Gemini**, **OpenAI**, **Anthropic Claude**, **Ollama local LLM**, or any **OpenAI-compatible** endpoint) and default capital/risk parameters. Settings are saved to `data/user_settings.json` and apply immediately without restarting the container.
2. Pick a symbol (e.g. `2330`, `0050`) or `ALL` (cross-sectional universe), choose a screener & execution plugin, and click **RUN BACKTEST** (or **TWSE Backfill** to fetch historical quotes, institutional chips, and margin data directly from TWSE).

## Optional: Remote Host / Raspberry Pi Live Deploy

If you run a separate Linux/Raspberry Pi live trading host and want to enable the **Pi Sync** and **Remote Deploy** tab:

1. Start the single `quant-system` service with the remote override so `~/.ssh` is mounted read-only:
   ```bash
   docker compose -f docker-compose.yml -f docker-compose.remote.yml up -d
   ```
2. Open **⚙️ Settings** in the Web UI, enable **Remote Host / Raspberry Pi SSH Deploy**, and enter your host IP, SSH user, and remote directory.

## Local Development & Advanced Usage

- **Python Virtual Environment (`.venv`)**:
  ```bash
  python3 -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  .venv/bin/pip install -r requirements.txt
  cp .env.example .env
  ```
- **Backtest Engine (`core/backtest_engine.py`)**:
  - Supports Single-Symbol (`NONE` screener) and Cross-Sectional Portfolio (`ALL`) backtesting via `plugins/screeners/` and `plugins/executions/`.
- **Web Dashboard & FastAPI Backend (`web/server.py` + `web/frontend/`)**:
  - FastAPI backend on port `8080` and Next.js dashboard on port `3000` for candlestick/equity visualization, Monaco Python strategy editing, multi-LLM AI Copilot, and optional guarded remote deployment.
- **Discord Bot (`bot/discord_bot.py`)**:
  - Two-way `/positions`, `/stats`, and `/queue` commands with interactive buttons and webhook notifications.
- **MCP Server (`mcp_server.py`)**:
  - Registered as `tw-quant-mcp` for running backtests, inspecting plugins, querying local SQLite DBs, and guarded deployments.
- **Run unit tests**:
  ```bash
  .venv/bin/pytest -v
  ```
