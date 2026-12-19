# n8n Automation Workflows for Data Factory OS

This directory contains standardized automation workflows to integrate Data Factory OS with the n8n orchestration platform.
Each JSON workflow file can be directly imported into the n8n web interface using the *Import from File* command.

---

## 1. Workflow Catalog

1. `inbox_file_watcher_workflow.json`  
   Executes scheduled polling every 15 minutes across the local or cloud inbox dropzone. Upon detecting a new structured dataset (supported formats: CSV, Parquet, Excel, Stata DTA), it invokes `POST /api/v1/analyze`, awaits headless vector PDF compilation, and dispatches an executive notification with the attached deliverable to Telegram.

2. `webhook_api_orchestrator_workflow.json`  
   Exposes the `POST /webhook/data-factory-analyze` webhook endpoint within the n8n instance. It receives incoming HTTP requests with a JSON payload specifying dataset pointers and analytical directives, forwards execution to the FastAPI worker, and returns job execution status alongside a direct download link for the deliverable.

3. `scheduled_weekly_batch_workflow.json`  
   Triggers a recurring cron schedule every Monday at 08:00 AM. It sequentially processes registered operational datasets, updates econometric models, and delivers an executive briefing to Telegram.

4. `caal_loop_workflow.json`  
   Implements a **Controllable Autonomous Agentic Loop (CAAL)** with dual triggers (15-minute `/app/inbox` polling and `POST /webhook/caal-analyze`). It executes `POST /api/v1/analyze` first in `decoupled` mode, automatically escalates to `react` if the Quality Gate or execution fails (`maxAttempts = 2`), pauses at a webhook `Wait` checkpoint only when retries are exhausted so a human can inspect or override parameters, and downloads the PDF upon completion.

---

## 2. Docker Stack & Environment Configuration

`docker-compose.yml` includes the `n8n` service (`data-factory-n8n` on port `5678`) on the shared `data-factory-net` bridge network:

- **Worker Endpoint:** `DATA_FACTORY_API_URL=http://data-factory-worker:8000`
- **Inbox Mount:** `${HOST_INBOX_DIR:-./inbox}` mounted at `/app/inbox` (read-only in `n8n`, read-write in `worker-api`)
- **External Projects Mount:** `${HOST_PROJECTS_DIR:-./data}` mounted read-only at `/app/projects` in `worker-api` and authorized via `DATA_FACTORY_ALLOWED_DATA_DIRS=/app/projects` (pass `/app/projects/...` in webhook payloads without copying files)
- **Optional Telegram Credentials:** `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` (required only if using Telegram notification nodes)

---

## 3. Import & Verification Procedure

1. Open the n8n web interface and select *Workflows* from the sidebar.
2. Click the three dots in the upper right corner and select *Import from File*.
3. Select one of the JSON workflow templates from this directory.
4. Verify HTTP Request and Telegram nodes by binding appropriate environment credentials.
5. Click *Test step* or *Execute workflow* to confirm end-to-end integration with the worker service.
