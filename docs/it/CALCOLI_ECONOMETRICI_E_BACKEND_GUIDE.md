# Calcoli Econometrici e Guida all'Avvio Backend — Data Factory OS

Documento tecnico ad uso interno per mappare le formulazioni matematiche, i controlli statistici e le procedure operative di avvio del motore computazionale in modalità solo backend.

---

## 1. Mappatura dei Calcoli e delle Operazioni Econometriche

Data Factory OS isola l'intero calcolo numerico all'interno di moduli deterministici Python (`worker/econometric_engine.py`, `worker/econometric_advanced.py`, `worker/econometric_timeseries.py`, `worker/sensitivity.py`, `worker/cleaner.py`).

### 1.1 Pipeline Neurosimbolica di Pulizia e Integrità Campionaria (`worker/cleaner.py`)

La pulizia dei dati applica contratti formali ODCS (Open Data Contract Standard) attraverso quattro stadi sequenziali:

1. **Deduplicazione Strutturale:**
   Tracciamento esplicito delle osservazioni lorde \(N_{\text{raw}}\) rispetto a quelle uniche \(N_{\text{dedup}}\) sulle chiavi primarie dichiarate (`primary_keys`).

2. **Filtro di Feasibility Economica:**
   Applicazione di vincoli teorici di dominio (es. fatturato \( \ge 0 \), tassi di sconto compresi in \([0, 1]\)). Le osservazioni non conformi vengono scartate con tracciamento nella tabella di attrito (`table1_sample_attrition.csv`).

3. **Bonifica Sentinelle e Flag di Imputazione:**
   Conversione deterministica di codici sentinella (`-999`, `N/A`, `null`, `9999`) in valori mancanti (`np.nan`). Per ogni colonna imputata viene generato il flag booleano `{colonna}_is_imputed` per consentire modelli di controllo dell'attrito nei regressori.

4. **Monitoraggio del Selection Drift sul Target:**
   Calcolo della variazione percentuale della media del target tra campione grezzo e campione bonificato:
   $$\Delta \mu = \frac{|\mu_{\text{post}} - \mu_{\text{pre}}|}{\mu_{\text{pre}}} \times 100$$
   Se \(\Delta \mu\) supera la soglia di tolleranza contrattuale (default: 15%), il cleaner solleva l'eccezione bloccante `SelectionDriftError`, impedendo che la selezione campionaria introduca distorsioni sistematiche sui parametri.

5. **Digest Crittografico del Campione:**
   Generazione dell'hash SHA-256 univoco calcolato sulla matrice dei dati puliti per garantire la replicabilità crittografica dei risultati econometrici.

---

### 1.2 Batteria Statistica ed Econometrica di Base (`worker/econometric_engine.py`)

* **Indice di Concentrazione Herfindahl-Hirschman (HHI):**
  Misura la concentrazione del fatturato o dell'esposizione economica tra entità o categorie:
  $$\text{HHI} = \sum_{k=1}^K s_k^2, \quad \text{dove } s_k = \frac{Y_k}{\sum_{j=1}^K Y_j} \times 100$$
  Intervallo teorico: \([0, 10.000]\). Valori superiori a 2.500 denotano mercati o portafogli altamente concentrati.

* **Indice di Disuguaglianza di Gini:**
  Valuta la dispersione delle distribuzioni monetarie:
  $$G = \frac{\sum_{i=1}^n \sum_{j=1}^n |y_i - y_j|}{2 n^2 \bar{y}}$$
  Calcolato con algoritmo vettorizzato a complessità \(O(n \log n)\).

* **Test Non Parametrico di Mann-Whitney U:**
  Verifica la dominanza stocastica tra due distribuzioni indipendenti senza assumere normalità:
  $$U = n_1 n_2 + \frac{n_1 (n_1 + 1)}{2} - R_1$$
  dove \(R_1\) è la somma dei ranghi assegnati al primo gruppo.

* **Diagnostica di Multicollinairità VIF (Variance Inflation Factor):**
  Inversione della matrice di correlazione per quantificare l'inflazione della varianza dovuta a collinearità:
  $$\text{VIF}_j = \frac{1}{1 - R_j^2}$$
  Soglia di allerta impostata a \(\text{VIF} > 5.0\).

* **Limiti di Outlier Tukey Estremi:**
  Rilevazione code pesanti tramite scarti interquartilici:
  $$\text{Tukey Lower} = Q_1 - 1.5 \times \text{IQR}, \quad \text{Tukey Upper} = Q_3 + 1.5 \times \text{IQR}$$

---

### 1.3 Modelli Econometrici Avanzati (`worker/econometric_advanced.py`)

* **Regressione OLS Robusta (White HC3 e Cluster CR1) con Diagnostica di Rango:**
  Stima dei minimi quadrati ordinari con correzione eteroschedastica HC3:
  $$\widehat{\text{Var}}(\hat{\beta}) = (X'X)^{-1} X' \text{diag}\left(\frac{e_i^2}{(1 - h_{ii})^2}\right) X (X'X)^{-1}$$
  dove \(h_{ii}\) rappresenta la leva dell'osservazione \(i\). Prima della pseudoinversione, il motore verifica rango matriciale (`rank_deficient`) e numero di condizionamento (`condition_number > 1e6`) emettendo `collinearity_warning`, oltre a segnalare rischi su piccoli campioni o leve elevate (`n < 30` o `max_h > 0.8` tramite `small_sample_leverage_warning`). Nei modelli con identificatore di gruppo, il calcolo impiega la formulazione clusterizzata CR1 di Cameron-Miller.

* **Decomposizione della Varianza e Verifica Paradosso di Simpson:**
  Scomposizione della varianza totale in quota tra gruppi (*between*) e quota nei gruppi (*within*):
  $$\text{SST} = \text{SSB} + \text{SSW} = \sum_{g} N_g (\bar{y}_g - \bar{y})^2 + \sum_{g} \sum_{i} (y_{gi} - \bar{y}_g)^2$$
  Il modulo esegue un test di concordanza di segno tra il coefficiente OLS aggregato e la media pesata delle pendenze intra-gruppo, segnalando esplicitamente eventuali inversioni causate dal Paradosso di Simpson.

* **Cliff's Delta ed Effect Size non Parametrico:**
  $$\delta_{\text{Cliff}} = \frac{\sum_{i=1}^{n_1} \sum_{j=1}^{n_2} \mathbf{1}(x_{1i} > x_{2j}) - \sum_{i=1}^{n_1} \sum_{j=1}^{n_2} \mathbf{1}(x_{1i} < x_{2j})}{n_1 n_2}$$
  Accompagnato dal \(d\) di Cohen per grandezze parametriche basato sulla deviazione standard pooled.

* **Correzione Benjamini-Hochberg per Confronti Multipli:**
  Controllo del False Discovery Rate (FDR) su vettori di \(p\)-value:
  $$P_{(k)} \le \frac{k}{m} Q$$
  Ordinamento crescente dei \(p\)-value e calcolo dei \(q\)-value corrispondenti.

* **Difference-in-Differences Staggered alla Callaway-Sant'Anna (2021):**
  Stima degli effetti coorte-tempo $ATT(g, t)$ confrontando ciascuna coorte trattata rispetto ai controlli mai trattati, con errori standard via funzione d'influenza a livello di unità (robusti alla correlazione seriale post-trattamento), test multi-coorte pre-trend con correzione Bonferroni e aggregazione dinamica `event_study` per tempo relativo al trattamento.
* **Clustering ML e Cache SHA-256 (`worker/ml_engine.py`, `worker/cache.py`):**
  Il clustering non supervisionato K-Means standardizza le feature tramite `RobustScaler` (mediana e IQR) per evitare distorsioni dovute alle code asimmetriche economiche. Il modulo `worker/cache.py` salva in `results/.cache/` i dossier già stimati indicizzati sull'hash SHA-256 di dataset e parametri (`--use-cache`).

* **Regression Discontinuity Design (RDD) Locale Lineare:**
  Stima dell'effetto locale al cutoff attraverso regressioni lineari pesate con kernel triangolare entro la banda ottimale di Imbens-Kalyanaraman, integrata dal test di continuità della densità della running variable al cutoff (McCrary).

---

### 1.4 Motore di Sensibilità e Robustezza ai Confondenti (`worker/sensitivity.py`)

* **Parametro Delta di Oster (2019):**
  Quantifica il grado di selezione sulle variabili non osservate rispetto alle variabili osservate necessario per annullare l'effetto stimato:
  $$\delta = \frac{(\beta_R - \beta) (R_{\max} - \tilde{R})}{(\beta - \tilde{\beta}) (\tilde{R} - R_R)}$$
  dove \(\tilde{\beta}, \tilde{R}\) provengono dalla regressione con controlli completi, mentre \(\beta_R, R_R\) provengono dalla regressione ristretta. Un valore \(|\delta| \ge 1.0\) denota robustezza metodologica a confondenti omessi.

* **Curva delle Specificazioni (Specification Curve):**
  Stima combinatoria su tutti i sottoinsiemi ammissibili di controlli escludendo preventivamente le variabili vietate (anti-collisori definiti nei contratti).

### 1.5 Serie Storiche, Modelli ARMA e Cointegrazione (`worker/econometric_timeseries.py`)

* **Profilazione dell'Ordine di Integrazione (ADF e KPSS):**
  Combina i test di radice unitaria Augmented Dickey-Fuller (specifiche `c`, `ct`, `n`) con il test di stazionarietà KPSS (`c`, `ct`) su livelli, differenze prime e differenze seconde per classificare ogni serie come `I(0)`, `I(1)` o `I(2)`, bloccando automaticamente le specifiche `I(2)` incompatibili con i modelli ARDL Bounds:
  $$\Delta y_t = \alpha + \beta t + \gamma y_{t-1} + \sum_{i=1}^{k} \delta_i \Delta y_{t-i} + \varepsilon_t$$

* **Identificazione ARMA/ARIMA e Validazione Walk-Forward:**
  Seleziona l'ordine $(p, d, q)$ ottimo tramite ricerca su griglia per AIC, BIC e HQIC verificando la stabilità delle radici AR e MA. I residui vengono verificati con Ljung-Box corretto per i gradi di libertà (`model_df = p + q` dopo il burn-in), ARCH-LM ed esame di normalità Jarque-Bera. La qualità predittiva fuori campione viene valutata tramite walk-forward a finestra espandibile e indice $U_2$ di Theil contro il Random Walk:
  $$U_2 = \frac{\text{RMSE}_{\text{ARMA}}}{\text{RMSE}_{\text{RW}}}$$

* **Regressioni Spurie, Engle-Granger ECM, ARDL Bounds Test e Johansen:**
  Rileva regressioni spurie di Granger-Newbold ($R^2 > DW$ e residui non stazionari). Stima il modello di cointegrazione a due stadi di Engle-Granger con $p$-value di MacKinnon e relativo Error Correction Model ($\phi < 0$ significativo). Applica il Bounds Test di Pesaran, Shin & Smith (2001) su modello Unrestricted ECM (Casi 1–5 per la statistica $F$ e Tabella CII(iii) per la statistica $t$ nel Caso 3), integrando moltiplicatori di lungo periodo con errore standard delta-method, diagnostiche Breusch-Godfrey, Breusch-Pagan, Jarque-Bera, test di stabilità CUSUM e ranghi di cointegrazione multivariata di Johansen (Trace e Max-Eigenvalue).

---

## 2. Modalità di Avvio Solo Backend

Il sistema supporta tre modalità operative indipendenti dal desktop e prive di interfaccia grafica.

### Modalità 1: Microservizio HTTP FastAPI (Consigliata per orchestrazione API / n8n)

Consente di esporre Data Factory OS come servizio REST headless:

1. **Avvio del server HTTP:**
   ```powershell
   uvicorn worker.api:app --host 127.0.0.1 --port 8000
   ```

2. **Verifica dello stato di salute del servizio (Healthcheck):**
   ```powershell
   curl http://127.0.0.1:8000/health
   ```
   Risposta attesa:
   ```json
   {"status":"healthy","service":"data-factory-worker"}
   ```

3. **Invocazione sincrona con dataset locale:**
   ```powershell
   curl -X POST http://127.0.0.1:8000/api/v1/analyze-sync `
     -H "Content-Type: application/json" `
     -d '{
       "csv_path": "data/sample_sales.csv",
       "objective": "Analizzare i driver di margine, il rischio churn e le anomalie di sconto",
       "author": "Il Tuo Nome",
       "mode": "decoupled"
     }'
   ```

4. **Invocazione asincrona con polling del task:**
   ```powershell
   # 1. Invio del job asincrono
   curl -X POST http://127.0.0.1:8000/api/v1/analyze `
     -H "Content-Type: application/json" `
     -d '{"csv_path": "data/sample_sales.csv", "author": "Il Tuo Nome", "async_mode": true, "mode": "decoupled"}'
   
   # Risposta: {"job_id": "<ID_UUID>", "status": "pending", "mode": "decoupled", ...}

   # 2. Verifica dello stato
   curl http://127.0.0.1:8000/api/v1/jobs/<ID_UUID>
   ```

---

### Modalità 2: Harness Deterministico CLI (`worker/factory_cli.py`)

Modalità pura a riga di comando che esegue i moduli computazionali senza avviare server di rete e senza chiamate LLM:

1. **Ispezione dello schema e del consumo di memoria a riposo:**
   ```powershell
   python worker/factory_cli.py inspect data/sample_sales.csv --out results/schema_sales.json
   ```

2. **Esecuzione della pulizia con contratto ODCS e generazione tabella di attrito:**
   ```powershell
   python worker/factory_cli.py clean data/sample_sales.csv `
     --contract domain_contracts/default_economic_contract.json `
     --out results/clean_sales.parquet `
     --attrition results/table1_attrition.csv
   ```

3. **Calcolo completo del dossier econometrico (Gini, OLS, VIF, Tukey) con downsampling per entità e cache SHA-256:**
   ```powershell
   python worker/factory_cli.py compute results/clean_sales.parquet `
     --lang it `
     --entity-col customer_id `
     --use-cache `
     --out results/dossier_sales.json
   ```

4. **Analisi di sensibilità Oster e curva delle specificazioni:**
   ```powershell
   python worker/factory_cli.py sensitivity results/clean_sales.parquet `
     --dependent churn_risk `
     --treatment discount_rate `
     --controls revenue `
     --dossier results/dossier_sales.json `
     --out results/sensitivity_sales.json
   ```

5. **Analisi Time Series (ARMA univariato, ADF/KPSS, Engle-Granger ECM e ARDL Bounds Test):**
   ```powershell
   python worker/factory_cli.py timeseries results/clean_macro.parquet `
     --date timestamp `
     --target y `
     --regressors x1,x2 `
     --mode both `
     --ic bic `
     --bounds-case 3 `
     --out results/ts_dossier.json
   ```

---

### Modalità 3: Container Docker Hardened Non-Root

Esecuzione del backend in ambiente isolato 1:1 con vincoli hardware preimpostati (4 GB RAM, 2.0 CPU):

1. **Compilazione ed avvio in background:**
   ```powershell
   docker compose up -d worker-api
   ```

2. **Monitoraggio dello stato del container:**
   ```powershell
   docker compose ps
   docker compose logs -f worker-api
   ```

3. **Esecuzione chiamata test nel container:**
   ```powershell
   curl http://localhost:8000/health
   ```

4. **Arresto del servizio:**
   ```powershell
   docker compose down
   ```
