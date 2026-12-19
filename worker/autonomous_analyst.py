"""
Autonomous Analyst Engine — Data Factory OS
Loop ReAct compatto in puro Python nativo con tool-calling su Mistral AI (OpenAI-compatible)
e ancoraggio computazionale alla Sandbox locale.
"""

import re
import sys
import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from dotenv import load_dotenv


# Import relativo robusto del sandbox locale
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from worker.reader import load_dataset_memory_safe, get_dataset_loader_snippet
from worker.i18n import load_prompt, detect_language
from worker.llm_client import LLMClient, resolve_llm_config
from worker.sandbox import CodeSandbox
from worker.profiler import DataProfiler
from worker.taxonomy import SemanticSchemaMapper
from worker.econometric_engine import EconometricEngine
from worker.strategic_economist import StrategicEconomist

# Caricamento trasparente delle variabili d'ambiente dal file .env se presente
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AutonomousAnalyst")


# Caricamento trasparente del prompt di sistema esternalizzato
SYSTEM_PROMPT = load_prompt("analyst_system", "en")

TOOL_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "execute_python_code",
            "description": "Esegue codice Python nella sandbox locale per analizzare il dataset. Pandas e Polars sono disponibili. Il codice deve usare print() per mostrare i risultati numerici.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Snippet Python eseguibile completo. Es: import pandas as pd; df = pd.read_csv('...'); print(df.describe())"
                    }
                },
                "required": ["code"]
            }
        }
    }
]


class AutonomousAnalyst:
    """
    Agente ReAct autonomo minimale senza dipendenze da framework esterni.

    #     Utilizza HTTP standard verso le API OpenAI-compatible di Mistral AI.
    Questo disaccoppia il sistema da SDK pesanti o chiusi, permettendo
    l'intercambiabilità immediata del modello (es. Codestral, Mistral Small, Ollama locale).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        max_iterations: int = 7,
        sandbox_timeout: int = 15,
        inter_call_delay: float = 2.0
    ):
        cfg = resolve_llm_config(api_key=api_key, base_url=base_url, model=model)
        self._llm_client = LLMClient(cfg, inter_call_delay=inter_call_delay)
        self.api_key = cfg.api_key
        self.base_url = cfg.base_url
        self.model = cfg.model

        self.max_iterations = max_iterations
        self.sandbox = CodeSandbox(default_timeout=sandbox_timeout, max_output_chars=1500)
        self.inter_call_delay = inter_call_delay
        self._last_call_timestamp: float = 0.0

    def analyze_dataset(
        self,
        csv_path: Path,
        objective: str,
        auto_clean: bool = True,
        mode: str = "decoupled",
        lang: Optional[str] = None,
        audience_profile: Optional[str] = None,
        custom_domain: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Esegue l'analisi sul file tabulare specificato.
        - mode="decoupled" (default): Calcolo deterministico (EconometricEngine) + sintesi LLM (StrategicEconomist).
        - mode="react": Ciclo ReAct multi-turno con esecuzione sandbox legacy.
        """
        if not self.api_key:
            raise ValueError(
                "Nessuna chiave API trovata nell'ambiente o nel file .env.\n"
                "Configura LLM_API_KEY, MISTRAL_API_KEY o OPENAI_API_KEY seguendo .env.example, "
                "oppure specifica un LLM_BASE_URL locale compatibile (es. Ollama/vLLM)."
            )

        csv_abs_path = Path(csv_path).resolve()
        if not csv_abs_path.exists():
            raise FileNotFoundError(f"Dataset non trovato al percorso: {csv_abs_path}")

        selected_lang = detect_language(objective, explicit_lang=lang)

        # EFFICIENZA COMPUTAZIONALE & DUALISMO EDA 1 / EDA 2:
        # Diagnosi preventiva di igiene con DataProfiler (nomi colonne, anomalie di tipo, valori sentinella, ruoli funzionali)
        schema_info = ""
        clean_note = None
        try:
            hygiene = DataProfiler.inspect_hygiene(csv_abs_path)
            schema_info = f"\n\n{hygiene['eda1_summary']}"

            # PRE-PULIZIA DETERMINISTICA AUTOMATICA (DataCleaner):
            # Se il dataset presenta anomalie, viene bonificato prima del loop ReAct, liberando il 100% dei turni per EDA 2.
            if auto_clean and not hygiene.get("is_pre_cleaned", True):
                from worker.cleaner import DataCleaner
                cleaner = DataCleaner()
                cleaned_csv_path = self.sandbox.scratch_dir / f"cleaned_{csv_abs_path.name}"
                _, cleaning_audit = cleaner.clean(csv_abs_path, output_path=cleaned_csv_path)
                csv_abs_path = cleaned_csv_path
                if selected_lang == "en":
                    clean_note = (
                        f"\n\n[AUTOMATIC DETERMINISTIC PRE-CLEANING APPLIED (DataCleaner)]:\n"
                        f"The raw dataset exhibited formatting/sentinel anomalies and was pre-cleaned successfully.\n"
                        f"- Active dataset path: '{cleaned_csv_path.as_posix()}'\n"
                        f"- Cleaned dimensions: {cleaning_audit.clean_rows:,} rows x {cleaning_audit.clean_cols} columns\n"
                        f"- Applied operations: {', '.join(cleaning_audit.transformations_applied) if cleaning_audit.transformations_applied else 'Schema normalization'}\n"
                        f"All iterations are dedicated 100% to EDA 2 (Post-Cleaning Strategic Decisioning)."
                    )
                else:
                    clean_note = (
                        f"\n\n[PRE-PULIZIA DETERMINISTICA AUTOMATICA APPLICATA (DataCleaner)]:\n"
                        f"Il dataset originale presentava anomalie di formattazione/sentinelle ed è stato pre-bonificato con successo.\n"
                        f"- Percorso dataset attivo: '{cleaned_csv_path.as_posix()}'\n"
                        f"- Dimensioni bonificate: {cleaning_audit.clean_rows:,} righe x {cleaning_audit.clean_cols} colonne\n"
                        f"- Operazioni applicate: {', '.join(cleaning_audit.transformations_applied) if cleaning_audit.transformations_applied else 'Normalizzazione schema'}\n"
                        f"Tutte le tue iterazioni sono ora dedicate al 100% ad EDA 2 (Decisioning Strategico Post-Pulizia)."
                    )
                schema_info += clean_note
                logger.info(f"Dataset pre-bonificato automaticamente in: {cleaned_csv_path.name}")
        except Exception as e:
            logger.debug(f"Pre-ispezione non riuscita: {e}")

        # DISACCOPPIAMENTO ECONOMETRICO DETERMINISTICO (FASE 2):
        if mode == "decoupled":
            logger.info(f"Esecuzione disaccoppiata ({selected_lang.upper()}) su: {csv_abs_path.name}")
            df, _, _ = load_dataset_memory_safe(csv_abs_path)
            mapper = SemanticSchemaMapper()
            mapping = mapper.map_dataframe(df)
            dossier = EconometricEngine.compute_dossier(
                df, mapping, dataset_name=csv_abs_path.name, cleaning_summary=clean_note, lang=selected_lang
            )

            economist = StrategicEconomist(api_key=self.api_key, base_url=self.base_url, model=self.model)
            memo = economist.synthesize_memo(
                dossier,
                objective=objective,
                lang=selected_lang,
                audience_profile=audience_profile,
                custom_domain=custom_domain,
                extra_user_note=clean_note,
                llm_caller=lambda msgs: self._call_llm(msgs, force_completion=True),
            )
            memo["code_executions"] = 0
            memo["dataset"] = csv_abs_path.name
            return memo

        # MODALITÀ LEGACY: LOOP REACT CON EXECUTION SANDBOX
        user_message = (
            f"Obiettivo dell'analisi: {objective}\n\n"
            f"Dataset disponibile sul disco locale: '{csv_abs_path.as_posix()}'.{schema_info}\n\n"
            f"Formula le tue verifiche computazionali e procedi all'analisi a 4 livelli."
        )

        sys_prompt = load_prompt("analyst_system", lang=selected_lang)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_message}
        ]

        logger.info(f"Avvio ReAct loop su: {csv_abs_path.name} | Modello: {self.model} | Max it: {self.max_iterations}")

        iterations_used = 0
        code_executions = 0
        api_calls_count = 0

        # TOKEN THRIFTINESS: Loop limitato rigorosamente a max_iterations turni
        while iterations_used < self.max_iterations:
            iterations_used += 1
            logger.info(f"--- Iterazione {iterations_used}/{self.max_iterations} ---")

            # Se siamo all'ultimo turno, forziamo l'emissione del report testuale disattivando i tool
            is_final_turn = (iterations_used == self.max_iterations)
            if is_final_turn:
                logger.info("Ultima iterazione disponibile: forzatura generazione del report strategico finale.")
                messages.append({
                    "role": "user",
                    "content": (
                        "Budget di verifiche computazionali esaurito. Sintetizza ora tutte le evidenze numeriche raccolte "
                        "ed emetti il tuo REPORT STRATEGICO FINALE in formato Markdown secondo la struttura gerarchica a 4 sezioni, "
                        "con il blocco ```charts``` alla fine e la roadmap operativa a 3 priorità. Non richiedere ulteriori tool."
                    )
                })

            api_calls_count += 1
            response_payload = self._call_llm(messages, force_completion=is_final_turn)
            choices = response_payload.get("choices")
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise RuntimeError(f"Risposta API LLM priva di 'choices' validi: {response_payload}")
            message = choices[0].get("message") or {}
            messages.append(message)

            tool_calls = message.get("tool_calls", [])

            # Se l'LLM non richiede più tool call (o siamo stati forzati), ha concluso ed emesso il report
            if not tool_calls:
                logger.info("Report finale generato con successo dall'agente.")
                return {
                    "success": True,
                    "report": message.get("content", ""),
                    "iterations": iterations_used,
                    "code_executions": code_executions,
                    "api_calls": api_calls_count,
                    "model": self.model,
                    "dataset": csv_abs_path.name
                }

            # Esecuzione dei tool richiesti
            for tool_call in tool_calls:
                fn_name = tool_call["function"]["name"]
                tool_call_id = tool_call["id"]

                if fn_name == "execute_python_code":
                    code_executions += 1
                    raw_args = tool_call["function"].get("arguments", "{}")
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        code = args.get("code", "")
                    except json.JSONDecodeError:
                        code = raw_args

                    # AUTO-INJECTION DATAFRAME & IMPORTS:
                    # Garantisce la continuità dello stato per l'agente che assume 'df' già in memoria
                    # supportando qualsiasi formato (.csv, .parquet, .dta, .xlsx, .feather)
                    has_read_call = any(r in code for r in ["read_csv", "read_parquet", "read_stata", "read_excel", "read_feather", "read_table"])
                    if re.search(r'\bdf\b', code) and not has_read_call:
                        loader_cmd = get_dataset_loader_snippet(csv_abs_path, "df")
                        code = f"import pandas as pd\n{loader_cmd}\n" + code
                    elif "pd." in code and "import pandas" not in code:
                        code = "import pandas as pd\n" + code

                    # AUTO-HEALING PATH DATASET:
                    # Sanifica e corregge qualsiasi path errato, relativo o allucinato
                    # forzandolo sempre all'esatto path assoluto certificato del file in analisi.
                    def _fix_dataset_path(match):
                        fn_call = match.group(1)
                        p_str = match.group(2).replace('\\\\', '/').replace('\\', '/')
                        if not Path(p_str).exists() and (csv_abs_path.stem.lower() in p_str.lower() or not Path(p_str).suffix or "desktop" in p_str.lower() or "onedrive" in p_str.lower()):
                            return f"{fn_call}(r'{csv_abs_path.as_posix()}'"
                        return match.group(0)

                    code = re.sub(r"(pd\.read_\w+)\(\s*['\"]([^'\"]+)['\"]", _fix_dataset_path, code)

                    logger.info("Esecuzione snippet Python nella sandbox...")
                    exec_result = self.sandbox.execute(code)


                    # STRUTTURAZIONE RISULTATO TOOL:
                    if exec_result.success:
                        if not exec_result.stdout.strip():
                            tool_content = "AVVISO: Codice eseguito con successo, ma nessun output prodotto in stdout. Assicurati di usare print() espliciti per visualizzare i risultati numerici calcolati."
                        else:
                            tool_content = f"STDOUT:\n{exec_result.stdout}"
                            if iterations_used >= self.max_iterations - 2:
                                tool_content += (
                                    "\n\n[DIRETTIVA GUIDATA]: Hai raccolto dati sufficienti. "
                                    "Nella PROSSIMA iterazione procedi alla redazione del report strategico finale completo "
                                    "in Markdown con la struttura a 4 sezioni, il blocco ```charts``` e la roadmap operativa a 3 priorità."
                                )
                        logger.info(f"Esecuzione completata con successo ({len(exec_result.stdout)} caratteri).")
                    else:
                        reflexion_prompt = (
                            f"ERRORE DI ESECUZIONE (exit code {exec_result.returncode}):\n{exec_result.stderr}\n\n"
                            "[REFLEXION AUTO-DIAGNOSI GUIDATA (Shinn et al. 2023)]:\n"
                            "L'esecuzione del codice ha riscontrato un errore. Prima di generare il nuovo snippet:\n"
                            "1. THOUGHT: Identifica la causa radice esatta (KeyError su colonne, mismatch di tipo, sentinella non gestita o blocco sandbox).\n"
                            "2. CORREZIONE: Esplicita quale logica modificherai per superare il blocco.\n"
                            "3. Rigenera il codice Python verificando di includere import pandas as pd e leggere esplicitamente il CSV."
                        )
                        if "SecurityError" in exec_result.stderr:
                            reflexion_prompt += (
                                "\n[SICUREZZA OWASP]: Tentativo di operazione non autorizzata. Non tentare di accedere a .env "
                                "o cancellare file. Esegui solo calcoli in memoria."
                            )
                        tool_content = reflexion_prompt
                        logger.warning(f"Errore di esecuzione (Reflexion attivata):\n{exec_result.stderr[:300]}")

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call_id,
                        "name": fn_name,
                        "content": tool_content
                    })

            # TOKEN PRUNING & ANTI-CONTEXT-ROT:
            messages = self._prune_error_history(messages)

        # Fallback di sicurezza estrema
        logger.warning("Raggiunto il limite massimo di iterazioni. Forzatura emissione report.")
        messages.append({
            "role": "user",
            "content": "Budget di iterazioni completato. Genera ORA il tuo report strategico finale basandoti sulle evidenze numeriche raccolte."
        })
        api_calls_count += 1
        final_payload = self._call_llm(messages, force_completion=True)
        final_choices = final_payload.get("choices")
        if not isinstance(final_choices, list) or not final_choices or not isinstance(final_choices[0], dict):
            raise RuntimeError(f"Risposta API LLM priva di 'choices' validi: {final_payload}")
        final_report = (final_choices[0].get("message") or {}).get("content", "")

        return {
            "success": True,
            "report": final_report,
            "iterations": iterations_used,
            "code_executions": code_executions,
            "api_calls": api_calls_count,
            "model": self.model,
            "dataset": csv_abs_path.name,
            "warning": "Raggiunto limite iterazioni."
        }


    def _call_llm(
        self,
        messages: List[Dict[str, Any]],
        force_completion: bool = False,
        max_retries: int = 6
    ) -> Dict[str, Any]:
        """Delega la chiamata al client HTTP condiviso con supporto tool-calling opzionale."""
        self._llm_client.inter_call_delay = self.inter_call_delay
        result = self._llm_client.chat_completion(
            messages,
            tools=None if force_completion else TOOL_SCHEMA,
            tool_choice=None if force_completion else "auto",
            temperature=0.1,
            max_tokens=3000,
            max_retries=max_retries,
        )
        self.model = self._llm_client.config.model
        self._last_call_timestamp = self._llm_client._last_call_timestamp
        return result

    def _prune_error_history(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        TOKEN THRIFTINESS:
        Compatta la cronologia per non saturare la finestra TPM (Tokens Per Minute).
        Mantiene invariati System prompt, User prompt iniziale e gli ultimi 3 messaggi.
        Comprime stdout prolissi dei turni intermedi (> 400 caratteri) a 350 caratteri.
        """
        if len(messages) <= 5:
            return messages

        header = messages[:2]
        tail = messages[-3:]
        middle = messages[2:-3]

        pruned_middle = []
        for msg in middle:
            if msg.get("role") == "tool":
                content = msg.get("content", "")
                if "ERRORE DI ESECUZIONE" in content:
                    pruned_middle.append({
                        "role": "tool",
                        "tool_call_id": msg.get("tool_call_id"),
                        "name": msg.get("name"),
                        "content": "[ERRORE DI RUNTIME PRECEDENTEMENTE RISOLTO DALL'AGENTE]"
                    })
                elif len(content) > 400:
                    pruned_middle.append({
                        "role": "tool",
                        "tool_call_id": msg.get("tool_call_id"),
                        "name": msg.get("name"),
                        "content": content[:350] + "\n[... Output intermedio compattato ...]"
                    })
                else:
                    pruned_middle.append(msg)
            else:
                pruned_middle.append(msg)

        return header + pruned_middle + tail
