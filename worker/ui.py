"""
Interfaccia Web leggera per Data Factory OS servita direttamente da FastAPI su GET /.
Progettata senza dipendenze CDN esterne per funzionare anche in ambienti offline o aziendali.
"""


import html as html_lib

from worker.i18n import get_default_author, get_default_author_role


def render_dashboard_html() -> str:
    default_author = html_lib.escape(get_default_author(), quote=True)
    default_author_role = html_lib.escape(get_default_author_role() or "", quote=True)
    html = """<!DOCTYPE html>
<html lang="it">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Data Factory OS</title>
  <style>
    :root {
      --navy: #0f2942;
      --navy-light: #1a3d5c;
      --accent: #d97706;
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --ok-bg: #dcfce7;
      --ok-fg: #166534;
      --warn-bg: #fef3c7;
      --warn-fg: #92400e;
      --err-bg: #fee2e2;
      --err-fg: #991b1b;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.5;
    }
    header {
      background: var(--navy);
      color: #fff;
      padding: 18px 28px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    .brand h1 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -0.02em; }
    .brand p { margin: 2px 0 0; font-size: 13px; color: #cbd5e1; }
    .header-actions { display: flex; align-items: center; gap: 12px; }
    .badge {
      padding: 5px 12px;
      border-radius: 999px;
      font-size: 12px;
      font-weight: 600;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    .badge-ok { background: var(--ok-bg); color: var(--ok-fg); }
    .badge-warn { background: var(--warn-bg); color: var(--warn-fg); }
    .badge-err { background: var(--err-bg); color: var(--err-fg); }
    .api-link {
      color: #e2e8f0;
      text-decoration: none;
      font-size: 13px;
      border: 1px solid rgba(255,255,255,0.25);
      padding: 6px 12px;
      border-radius: 6px;
    }
    .api-link:hover { background: rgba(255,255,255,0.1); }
    main {
      max-width: 1120px;
      margin: 28px auto;
      padding: 0 20px;
      display: grid;
      grid-template-columns: 1.1fr 0.9fr;
      gap: 24px;
    }
    @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
    .card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 22px;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .card h2 { margin: 0 0 14px; font-size: 16px; color: var(--navy); }
    label { display: block; font-size: 13px; font-weight: 600; margin-bottom: 6px; color: var(--text); }
    input[type="text"], input[type="password"], select, textarea {
      width: 100%;
      padding: 10px 12px;
      border: 1px solid var(--border);
      border-radius: 7px;
      font-size: 14px;
      font-family: inherit;
      background: #fff;
    }
    textarea { resize: vertical; min-height: 76px; }
    .field { margin-bottom: 16px; }
    .row-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
    .dropzone {
      border: 2px dashed #cbd5e1;
      border-radius: 8px;
      padding: 16px;
      text-align: center;
      cursor: pointer;
      background: #f8fafc;
      font-size: 13px;
      color: var(--muted);
      transition: border-color 0.15s, background 0.15s;
    }
    .dropzone:hover, .dropzone.drag { border-color: var(--navy); background: #eff6ff; color: var(--navy); }
    .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
    .chip {
      font-size: 12px;
      padding: 4px 10px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: #f1f5f9;
      cursor: pointer;
      color: var(--text);
    }
    .chip:hover { background: #e2e8f0; }
    .checkbox-row { display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--muted); }
    .btn {
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      padding: 11px 18px;
      border-radius: 7px;
      border: none;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
      text-decoration: none;
    }
    .btn-primary { background: var(--navy); color: #fff; width: 100%; }
    .btn-primary:hover { background: var(--navy-light); }
    .btn-primary:disabled { opacity: 0.6; cursor: not-allowed; }
    .btn-sm { padding: 6px 11px; font-size: 12px; }
    .btn-accent { background: var(--accent); color: #fff; }
    .btn-outline { background: #fff; color: var(--navy); border: 1px solid var(--border); }
    .license-banner {
      max-width: 1120px;
      margin: 20px auto 0;
      padding: 0 20px;
      display: none;
    }
    .license-box {
      background: var(--err-bg);
      border: 1px solid #fecaca;
      color: var(--err-fg);
      border-radius: 10px;
      padding: 16px 20px;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 12px;
    }
    .license-form { display: flex; gap: 8px; flex: 1; min-width: 260px; max-width: 480px; }
    .job-item {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 14px;
      margin-bottom: 10px;
      background: #fff;
    }
    .job-head { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }
    .job-title { font-size: 13px; font-weight: 600; color: var(--text); word-break: break-all; }
    .job-meta { font-size: 12px; color: var(--muted); margin-bottom: 8px; }
    .job-actions { display: flex; gap: 8px; flex-wrap: wrap; }
    .alert { font-size: 13px; padding: 10px 12px; border-radius: 7px; margin-top: 12px; display: none; }
    .alert-err { background: var(--err-bg); color: var(--err-fg); }
    .alert-ok { background: var(--ok-bg); color: var(--ok-fg); }
  </style>
</head>
<body>
  <header>
    <div class="brand">
      <h1>Data Factory OS</h1>
      <p>Deterministic Econometrics &amp; Executive PDF Synthesis</p>
    </div>
    <div class="header-actions">
      <span id="licenseBadge" class="badge badge-warn">Verifica licenza...</span>
      <a class="api-link" href="/docs" target="_blank" rel="noopener">API Docs</a>
    </div>
  </header>

  <section id="licenseBanner" class="license-banner">
    <div class="license-box">
      <div>
        <strong>Licenza richiesta per dataset personalizzati</strong>
        <div id="licenseMessage" style="font-size:13px;">Inserisci la chiave ricevuta via email per sbloccare l'upload e i tuoi dataset, oppure prova gratis sul dataset dimostrativo <code>data/sample_sales.csv</code>.</div>
      </div>
      <div class="license-form">
        <input id="licenseKeyInput" type="password" placeholder="DATA_FACTORY_LICENSE_KEY" />
        <button class="btn btn-accent btn-sm" onclick="activateLicenseKey()">Attiva</button>
      </div>
    </div>
  </section>

  <main>
    <section class="card">
      <h2>1. Nuova Analisi Econometrica</h2>

      <div class="field">
        <label>Carica un dataset (.csv, .parquet, .xlsx, .dta, .feather)</label>
        <div id="dropzone" class="dropzone" onclick="document.getElementById('fileInput').click()">
          Trascina qui il file oppure clicca per selezionarlo dal computer
          <input id="fileInput" type="file" hidden accept=".csv,.tsv,.parquet,.pq,.xlsx,.xls,.dta,.feather,.arrow" />
        </div>
      </div>

      <div class="field">
        <label for="datasetSelect">Oppure seleziona un dataset presente in workspace (Demo gratuita su sample_sales.csv)</label>
        <select id="datasetSelect"></select>
      </div>

      <div class="row-2 field">
        <div>
          <label for="audienceSelect">Dominio di generazione</label>
          <select id="audienceSelect" onchange="toggleCustomDomain()">
            <option value="executive">Business &amp; Direzione Strategica</option>
            <option value="academic">Ricerca Accademica &amp; Econometria</option>
            <option value="technical_operative">Audit Tecnico &amp; Data Quality</option>
            <option value="custom">Personalizzato (a scelta)</option>
          </select>
        </div>
        <div id="customDomainWrap" style="display:none;">
          <label for="customDomainInput">Specifica il tuo dominio</label>
          <input id="customDomainInput" type="text" placeholder="Es. Healthcare Operations, Real Estate, Retail" />
        </div>
      </div>

      <div class="field">
        <label for="objectiveInput">Obiettivo e richieste specifiche per la generazione</label>
        <textarea id="objectiveInput" placeholder="Descrivi l'obiettivo quantitativo e le domande specifiche a cui il report deve rispondere...">Identify margin drivers, distributional anomalies, and statistically robust relationships.</textarea>
        <div class="chips">
          <button type="button" class="chip" onclick="setObjective('Identify margin drivers, distributional anomalies, and statistically robust relationships.')">Driver di margine</button>
          <button type="button" class="chip" onclick="setObjective('Evaluate causal treatment effects, selection bias, and heterogeneity across segments.')">Impatto causale</button>
          <button type="button" class="chip" onclick="setObjective('Analyze time series stationarity, cointegration, and out-of-sample forecast stability.')">Serie storiche</button>
        </div>
      </div>

      <div class="row-2 field">
        <div>
          <label for="langSelect">Lingua del report PDF</label>
          <select id="langSelect">
            <option value="it">Italiano</option>
            <option value="en">English</option>
          </select>
        </div>
        <div>
          <label for="authorInput">Autore in calce</label>
          <input id="authorInput" type="text" value="__DEFAULT_AUTHOR__" placeholder="Your Name" />
        </div>
      </div>

      <div class="field">
        <label for="authorRoleInput">Titolo / Ruolo professionale (opzionale)</label>
        <input id="authorRoleInput" type="text" value="__DEFAULT_AUTHOR_ROLE__" placeholder="es. Senior ML Engineer, Data Analyst" />
      </div>

      <details class="field" style="border:1px solid var(--border); border-radius:8px; padding:10px 12px; background:#f8fafc;">
        <summary style="cursor:pointer; font-size:13px; font-weight:600; color:var(--navy);">Motore LLM &amp; Chiavi API (Google, OpenAI, DeepSeek, Locale)</summary>
        <div style="margin-top:12px;">
          <div class="row-2 field">
            <div>
              <label for="llmProviderSelect">Provider AI</label>
              <select id="llmProviderSelect" onchange="onProviderChange()">
                <option value="">Predefinito (.env)</option>
                <option value="gemini">Google Gemini</option>
                <option value="openai">OpenAI</option>
                <option value="deepseek">DeepSeek</option>
                <option value="mistral">Mistral AI</option>
                <option value="ollama">Ollama Locale (senza chiave)</option>
                <option value="custom">Endpoint Custom OpenAI-compatible</option>
              </select>
            </div>
            <div>
              <label for="llmModelInput">Modello</label>
              <input id="llmModelInput" type="text" placeholder="es. gemini-2.5-flash, gpt-4o-mini, deepseek-chat" />
            </div>
          </div>
          <div class="row-2">
            <div>
              <label for="llmBaseUrlInput">Base URL</label>
              <input id="llmBaseUrlInput" type="text" placeholder="Compilato automaticamente dal provider" />
            </div>
            <div>
              <label for="llmApiKeyInput">API Key (solo in memoria per la sessione)</label>
              <input id="llmApiKeyInput" type="password" placeholder="Incolla la tua chiave API..." />
            </div>
          </div>
          <div class="field" style="margin-top:10px; margin-bottom:0;">
            <label for="workerApiKeyInput">Worker Access Key (opzionale, se DATA_FACTORY_API_KEY è attiva)</label>
            <input id="workerApiKeyInput" type="password" placeholder="Lascia vuoto in esecuzione locale aperta" />
          </div>
        </div>
      </details>

      <div class="field checkbox-row">
        <input id="dryRunCheck" type="checkbox" />
        <label for="dryRunCheck" style="margin:0; font-weight:500;">Modalità deterministica locale (senza chiamate API LLM)</label>
      </div>

      <button id="runBtn" class="btn btn-primary" onclick="submitAnalysis()">Genera Report PDF</button>
      <div id="formAlert" class="alert"></div>
    </section>

    <section class="card">
      <h2>2. Report &amp; Coda Esecuzioni</h2>
      <div id="jobsList" style="font-size:13px; color:var(--muted);">Caricamento esecuzioni recenti...</div>
    </section>
  </main>

  <script>
    let pollTimer = null;

    function esc(value) {
      return String(value ?? "").replace(/[&<>"']/g, ch => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;"
      }[ch]));
    }

    function apiFetch(url, options = {}) {
      const headers = new Headers(options.headers || {});
      const apiKeyEl = document.getElementById("workerApiKeyInput");
      const workerKey = apiKeyEl ? apiKeyEl.value.trim() : "";
      if (workerKey) {
        headers.set("X-API-Key", workerKey);
      }
      return fetch(url, { ...options, headers });
    }

    const PROVIDER_DEFAULTS = {
      gemini: { url: "https://generativelanguage.googleapis.com/v1beta/openai", model: "gemini-2.5-flash" },
      openai: { url: "https://api.openai.com/v1", model: "gpt-4o-mini" },
      deepseek: { url: "https://api.deepseek.com/v1", model: "deepseek-chat" },
      mistral: { url: "https://api.mistral.ai/v1", model: "mistral-small-latest" },
      ollama: { url: "http://host.docker.internal:11434/v1", model: "llama3.1:8b" }
    };

    function toggleCustomDomain() {
      const sel = document.getElementById("audienceSelect").value;
      document.getElementById("customDomainWrap").style.display = sel === "custom" ? "block" : "none";
    }

    function onProviderChange() {
      const p = document.getElementById("llmProviderSelect").value;
      const preset = PROVIDER_DEFAULTS[p];
      if (preset) {
        document.getElementById("llmBaseUrlInput").value = preset.url;
        document.getElementById("llmModelInput").value = preset.model;
      } else if (!p) {
        document.getElementById("llmBaseUrlInput").value = "";
        document.getElementById("llmModelInput").value = "";
      }
    }

    function setObjective(text) {
      document.getElementById("objectiveInput").value = text;
    }

    function showAlert(msg, isError) {
      const el = document.getElementById("formAlert");
      el.textContent = msg;
      el.className = "alert " + (isError ? "alert-err" : "alert-ok");
      el.style.display = "block";
    }

    async function loadLicenseStatus() {
      try {
        const res = await apiFetch("/api/v1/license/status");
        const data = await res.json();
        const badge = document.getElementById("licenseBadge");
        const banner = document.getElementById("licenseBanner");
        if (data.valid) {
          badge.className = data.mode === "offline_grace" ? "badge badge-warn" : "badge badge-ok";
          badge.textContent = data.mode === "open_core" ? "Local Engine" : (data.mode === "dev_bypass" ? "Dev Mode" : (data.mode === "offline_grace" ? "Licenza Offline" : "Licenza Attiva"));
          banner.style.display = "none";
        } else {
          badge.className = "badge badge-err";
          badge.textContent = "Licenza Richiesta";
          document.getElementById("licenseMessage").textContent = data.message || "Inserisci una chiave valida.";
          banner.style.display = "block";
        }
      } catch (e) {
        console.error(e);
      }
    }

    async function activateLicenseKey() {
      const key = document.getElementById("licenseKeyInput").value.trim();
      if (!key) return;
      const res = await apiFetch("/api/v1/license/activate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ license_key: key })
      });
      const data = await res.json();
      if (res.ok && data.valid) {
        showAlert("Licenza attivata con successo.", false);
        await loadLicenseStatus();
        await loadDatasets();
      } else {
        document.getElementById("licenseMessage").textContent = data.detail || data.message || "Attivazione fallita.";
      }
    }

    async function loadDatasets() {
      const sel = document.getElementById("datasetSelect");
      try {
        const res = await apiFetch("/api/v1/datasets");
        if (!res.ok) {
          sel.innerHTML = "<option value=''>Dataset non disponibili</option>";
          return;
        }
        const files = await res.json();
        if (!files.length) {
          sel.innerHTML = "<option value=''>Nessun dataset caricato</option>";
          return;
        }
        sel.innerHTML = files.map(f => `<option value="${esc(f)}">${esc(f)}</option>`).join("");
      } catch (e) {
        sel.innerHTML = "<option value=''>Errore lettura dataset</option>";
      }
    }

    async function uploadFile(file) {
      const fd = new FormData();
      fd.append("file", file);
      showAlert("Caricamento dataset in corso...", false);
      const res = await apiFetch("/api/v1/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        showAlert(data.detail || "Upload non riuscito.", true);
        return;
      }
      await loadDatasets();
      document.getElementById("datasetSelect").value = data.path;
      showAlert(`Dataset pronto: ${data.path}`, false);
    }

    async function submitAnalysis() {
      const csvPath = document.getElementById("datasetSelect").value;
      if (!csvPath) {
        showAlert("Seleziona o carica prima un dataset.", true);
        return;
      }
      const btn = document.getElementById("runBtn");
      btn.disabled = true;
      try {
        const res = await apiFetch("/api/v1/analyze", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            csv_path: csvPath,
            objective: document.getElementById("objectiveInput").value.trim(),
            lang: document.getElementById("langSelect").value,
            author: document.getElementById("authorInput").value.trim() || "Quantitative Advisory",
            author_role: document.getElementById("authorRoleInput").value.trim() || null,
            audience_profile: document.getElementById("audienceSelect").value,
            custom_domain: document.getElementById("customDomainInput").value.trim() || null,
            llm_provider: document.getElementById("llmProviderSelect").value || null,
            llm_model: document.getElementById("llmModelInput").value.trim() || null,
            llm_base_url: document.getElementById("llmBaseUrlInput").value.trim() || null,
            llm_api_key: document.getElementById("llmApiKeyInput").value.trim() || null,
            dry_run: document.getElementById("dryRunCheck").checked,
            async_mode: true
          })
        });
        const data = await res.json();
        if (!res.ok) {
          showAlert(data.detail || "Avvio analisi non riuscito.", true);
        } else {
          showAlert(`Analisi avviata (${data.job_id}).`, false);
          await loadJobs();
        }
      } finally {
        btn.disabled = false;
      }
    }

    async function loadJobs() {
      const container = document.getElementById("jobsList");
      try {
        const res = await apiFetch("/api/v1/jobs?limit=8");
        const jobs = await res.json();
        if (!jobs.length) {
          container.innerHTML = "<p>Nessuna analisi eseguita finora.</p>";
          return;
        }
        let hasActive = false;
        container.innerHTML = jobs.map(j => {
          if (j.status === "pending" || j.status === "running") hasActive = true;
          const badgeClass = j.status === "completed" ? "badge-ok" : (j.status === "failed" ? "badge-err" : "badge-warn");
          const dur = j.duration_seconds != null ? `${j.duration_seconds}s` : "in corso";
          const actions = j.status === "completed" && j.pdf_url
            ? `<div class="job-actions">
                 <a class="btn btn-primary btn-sm" style="width:auto;" href="${esc(j.pdf_url)}" target="_blank" rel="noopener">Scarica PDF</a>
                 ${j.audit_url ? `<a class="btn btn-outline btn-sm" href="${esc(j.audit_url)}" target="_blank" rel="noopener">Audit JSON</a>` : ""}
               </div>`
            : (j.error ? `<div style="color:var(--err-fg); font-size:12px;">${esc(j.error)}</div>` : "");
          return `<div class="job-item">
            <div class="job-head">
              <span class="job-title">${esc(j.csv_path.split(/[\\\\/]/).pop())}</span>
              <span class="badge ${badgeClass}">${esc(j.status)}</span>
            </div>
            <div class="job-meta">${esc(j.job_id)} · ${esc(dur)} · ${esc(j.lang || "en")}</div>
            ${actions}
          </div>`;
        }).join("");

        if (hasActive && !pollTimer) {
          pollTimer = setInterval(loadJobs, 2000);
        } else if (!hasActive && pollTimer) {
          clearInterval(pollTimer);
          pollTimer = null;
        }
      } catch (e) {
        container.innerHTML = "<p>Errore nel recupero dei job.</p>";
      }
    }

    const dz = document.getElementById("dropzone");
    const fi = document.getElementById("fileInput");
    fi.addEventListener("change", e => { if (e.target.files[0]) uploadFile(e.target.files[0]); });
    dz.addEventListener("dragover", e => { e.preventDefault(); dz.classList.add("drag"); });
    dz.addEventListener("dragleave", () => dz.classList.remove("drag"));
    dz.addEventListener("drop", e => {
      e.preventDefault();
      dz.classList.remove("drag");
      if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
    });

    loadLicenseStatus();
    loadDatasets();
    loadJobs();
  </script>
</body>
</html>
"""
    return (
        html.replace("__DEFAULT_AUTHOR__", default_author)
        .replace("__DEFAULT_AUTHOR_ROLE__", default_author_role)
    )
