# Data Factory OS — Client Docker Deployment

## 1. Quick Start (1 Step)

1. Launch the unified starter (creates `.env` interactively on first run, checks for updates automatically, starts the container, and opens the Web UI):
   * **Windows (PowerShell):** `.\start.ps1`
   * **Linux / macOS:** `chmod +x start.sh && ./start.sh`
2. Open `http://localhost:8000` in your browser to upload datasets, launch econometric analyses, and download PDF reports.

## 2. Execution Modes

* **Web UI & REST API (default):** Available at `http://localhost:8000` (Swagger API docs at `/docs`).
* **Batch Inbox Processing:** Place datasets inside `./inbox` and run:
  * Windows: `.\start.ps1 batch`
  * Linux / macOS: `./start.sh batch`
* **CLI Inspection and Compute:**
  ```bash
  docker compose --profile cli run --rm cli inspect data/sample_sales.csv
  ```
