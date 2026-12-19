"""
Strategic Economist — Data Factory OS
Modulo di sintesi cognitiva specializzato:
Riceve l'EconometricDossier immutabile pre-calcolato dal motore deterministico
ed emette in una singola chiamata LLM mirata:
1. Titolo strategico dinamico in sentence case.
2. Intrigue Hook ad alta tensione economica (Frame Control / Oren Klaff style).
3. Inquadramento analitico e trade-off a somma non zero.
4. Roadmap a 3 priorità di governance quantitativa (Zero Fake Deadlines, Zero Fake Roles).
5. Commenti strategici per gli exhibit grafici raccomandati.

Zero esecuzione di codice Python, zero allucinazioni numeriche, latenza minima.
"""

import json
import logging
from typing import Dict, Any, Optional, List, Callable

from worker.contracts import EconometricDossier
from worker.i18n import load_prompt, detect_language
from worker.llm_client import LLMClient, resolve_llm_config

logger = logging.getLogger("data_factory.economist")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")


# Caricamento trasparente del prompt di sistema esternalizzato
SYSTEM_PROMPT = load_prompt("strategic_economist", "en")


class StrategicEconomist:
    """
    Sintetizzatore strategico probabilistico (LLM).
    Consuma il Dossier immutabile ed emette il deliverable finale in 1 singola chiamata API.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None
    ):
        cfg = resolve_llm_config(api_key=api_key, base_url=base_url, model=model)
        if not cfg.api_key and not cfg.is_local:
            raise ValueError(
                "Nessuna API Key configurata. Imposta GEMINI_API_KEY / LLM_API_KEY / MISTRAL_API_KEY in .env "
                "o configura un server locale in LLM_BASE_URL (es. http://localhost:11434/v1)."
            )

        self._llm_client = LLMClient(cfg, inter_call_delay=1.5)
        self.api_key = cfg.api_key
        self.base_url = cfg.base_url
        self.model = cfg.model
        self.inter_call_delay = self._llm_client.inter_call_delay
        self._last_call_timestamp = 0.0

    @staticmethod
    def _domain_directive(
        audience_profile: Optional[str],
        custom_domain: Optional[str],
        lang: str,
    ) -> str:
        prof = (audience_profile or "executive").strip().lower()
        is_it = (lang == "it")
        if prof == "academic":
            return (
                "\n\nDOMAIN CALIBRATION (ACADEMIC / EMPIRICAL RESEARCH): Write in the register of an empirical econometrics working paper. "
                "Focus strictly on identification assumptions, statistical significance, variance decomposition, and specification sensitivity. "
                "Avoid corporate jargon, business roadmaps, or promotional phrasing."
                if not is_it else
                "\n\nCALIBRAZIONE DI DOMINIO (RICERCA ACCADEMICA): Redigi il documento nel registro di un working paper econometrico. "
                "Concentrati su assunzioni di identificazione, significatività statistica, decomposizione della varianza e robustezza delle specificazioni. "
                "Evita gergo aziendale, roadmap commerciali o formule promozionali."
            )
        if prof == "technical_operative":
            return (
                "\n\nDOMAIN CALIBRATION (TECHNICAL / DATA AUDIT): Focus on data hygiene, sample attrition, distributional anomalies, multicollinearity (VIF), and reproducibility."
                if not is_it else
                "\n\nCALIBRAZIONE DI DOMINIO (AUDIT TECNICO): Concentrati su igiene dei dati, attrito campionario, anomalie distributive, multicollinearità (VIF) e replicabilità."
            )
        if prof == "custom":
            dom = (custom_domain or "").strip() or ("Custom Industry Domain" if not is_it else "Dominio Settoriale Personalizzato")
            return (
                f"\n\nDOMAIN CALIBRATION (CUSTOM DOMAIN: {dom}): Frame all quantitative findings, KPI interpretations, and operational implications specifically for the '{dom}' domain."
                if not is_it else
                f"\n\nCALIBRAZIONE DI DOMINIO (DOMINIO PERSONALIZZATO: {dom}): Inquadra tutte le evidenze quantitative, l'interpretazione dei KPI e le implicazioni operative specificamente per il contesto '{dom}'."
            )
        return (
            "\n\nDOMAIN CALIBRATION (BUSINESS / EXECUTIVE): Frame findings around margin drivers, risk exposure, capital allocation trade-offs, and actionable executive priorities."
            if not is_it else
            "\n\nCALIBRAZIONE DI DOMINIO (BUSINESS / DIREZIONE): Inquadra le evidenze sui driver di margine, l'esposizione al rischio, i trade-off di allocazione del capitale e le priorità decisionali."
        )

    def synthesize_memo(
        self,
        dossier: EconometricDossier,
        objective: str = "",
        dry_run: bool = False,
        lang: Optional[str] = None,
        audience_profile: Optional[str] = None,
        custom_domain: Optional[str] = None,
        extra_user_note: Optional[str] = None,
        llm_caller: Optional[Callable[[List[Dict[str, Any]]], Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Emette il memorandum esecutivo a partire dall'EconometricDossier con supporto bilingue IT/EN.
        """
        selected_lang = detect_language(objective, explicit_lang=lang)
        if dry_run:
            logger.info(f"Modalità dry-run attiva ({selected_lang.upper()}): generazione simulata deterministica.")
            return self._generate_mock_memo(dossier, objective, lang=selected_lang)

        user_content = self._build_user_prompt(dossier, objective, lang=selected_lang)
        if extra_user_note:
            user_content += f"\n\n{extra_user_note}"
        system_prompt = load_prompt("strategic_economist", lang=selected_lang)
        system_prompt += self._domain_directive(audience_profile, custom_domain, selected_lang)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content}
        ]

        logger.info(f"Invio Dossier Econometrico ({selected_lang.upper()}) a {self.model} ({self.base_url})...")
        caller = llm_caller or self._call_llm
        response_payload = caller(messages)
        choices = response_payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise RuntimeError(f"Risposta API LLM priva di 'choices' validi: {response_payload}")
        report_text = (choices[0].get("message") or {}).get("content", "")

        return {
            "success": True,
            "report": report_text,
            "dossier": dossier.model_dump(),
            "iterations": 1,
            "api_calls": 1,
            "model": self.model,
            "dataset": dossier.dataset_name
        }

    def _build_user_prompt(self, dossier: EconometricDossier, objective: str, lang: Optional[str] = None) -> str:
        active_lang = detect_language(objective, explicit_lang=lang)
        if active_lang == "en":
            prompt_lines = [
                f"EXECUTIVE OBJECTIVE: {objective or 'Maximize margin visibility, quantify risk exposure, and mitigate systemic vulnerabilities.'}",
                "\nCERTIFIED GROUND TRUTH ECONOMETRIC DOSSIER:",
                f"- Dataset: {dossier.dataset_name} ({dossier.total_rows:,} rows x {dossier.total_cols} columns)",
                f"- Domain Archetype: {dossier.domain_archetype}",
                "\nVERIFIED ECONOMETRIC FACTS:"
            ]

            for fact in dossier.ground_truth_facts:
                prompt_lines.append(f"  * {fact}")

            if dossier.kpis:
                prompt_lines.append("\nDYNAMIC EXECUTIVE KPIS:")
                for kpi in dossier.kpis:
                    prompt_lines.append(f"  * {kpi.label}: {kpi.value} ({kpi.sub})")

            if dossier.concentration:
                c = dossier.concentration
                prompt_lines.append(f"\nINDUSTRIAL CONCENTRATION ({c.dimension_col}):")
                prompt_lines.append(f"  * HHI Index: {c.hhi_index:,.0f} ({c.hhi_qualification})")
                prompt_lines.append(f"  * Top 20% Pareto Share: {c.top_20_pct_share_pareto:.1f}%")
                prompt_lines.append(f"  * Top 1 Share: {c.top_1_share_pct:.1f}%, Top 4 Share: {c.top_4_share_pct:.1f}%")

            if dossier.hypothesis_tests:
                prompt_lines.append("\nHYPOTHESIS TESTING (MANN-WHITNEY U):")
                for ht in dossier.hypothesis_tests[:3]:
                    sig = "SIGNIFICANT (p < 0.05)" if ht.is_statistically_significant else "not significant"
                    prompt_lines.append(
                        f"  * Feature '{ht.feature}' vs Target '{ht.target}': median delta {ht.delta_median_pct:.1f}% "
                        f"({ht.effect_direction}), p-value = {ht.p_value:.4e} ({sig})"
                    )

            if dossier.multicollinear_pairs:
                prompt_lines.append("\nMULTICOLLINEARITY ALERTS (VIF / PEARSON):")
                for mp in dossier.multicollinear_pairs[:2]:
                    prompt_lines.append(f"  * {mp.feature_a} <-> {mp.feature_b}: r = {mp.pearson_r:.3f} ({mp.status})")

            # Iniezione degli exhibit raccomandati dall'Engine per validazione e commento
            prompt_lines.append("\nRECOMMENDED EXHIBITS (To include and comment in the ```charts block):")
            exhibit_dicts = [e.model_dump() for e in dossier.recommended_exhibits]
            prompt_lines.append(json.dumps(exhibit_dicts, indent=2, ensure_ascii=False))

            prompt_lines.append(
                "\nDraft now the Executive Memorandum adhering to the mandatory structure, "
                "exercising Frame Control and rigorously avoiding mathematical hallucinations."
            )
        else:
            prompt_lines = [
                f"OBIETTIVO STRATEGICO DELLA DIREZIONE: {objective or 'Massimizzare la visibilità sui margini e mitigare i rischi sistemici.'}",
                "\nDOSSIER ECONOMETRICO CERTIFICATO (GROUND TRUTH):",
                f"- Dataset: {dossier.dataset_name} ({dossier.total_rows:,} righe x {dossier.total_cols} colonne)",
                f"- Archetipo di Dominio: {dossier.domain_archetype}",
                "\nFATTI ECONOMETRICI VERIFICATI:"
            ]

            for fact in dossier.ground_truth_facts:
                prompt_lines.append(f"  * {fact}")

            if dossier.kpis:
                prompt_lines.append("\nKPI DINAMICI CALCOLATI:")
                for kpi in dossier.kpis:
                    prompt_lines.append(f"  * {kpi.label}: {kpi.value} ({kpi.sub})")

            if dossier.concentration:
                c = dossier.concentration
                prompt_lines.append(f"\nCONCENTRAZIONE INDUSTRIALE ({c.dimension_col}):")
                prompt_lines.append(f"  * Indice HHI: {c.hhi_index:,.0f} ({c.hhi_qualification})")
                prompt_lines.append(f"  * Quota Top 20% Pareto: {c.top_20_pct_share_pareto:.1f}%")
                prompt_lines.append(f"  * Quota Top 1: {c.top_1_share_pct:.1f}%, Top 4: {c.top_4_share_pct:.1f}%")

            if dossier.hypothesis_tests:
                prompt_lines.append("\nTEST DI SIGNIFICATIVITÀ (MANN-WHITNEY U):")
                for ht in dossier.hypothesis_tests[:3]:
                    sig = "SIGNIFICATIVO (p < 0.05)" if ht.is_statistically_significant else "non significativo"
                    prompt_lines.append(
                        f"  * Feature '{ht.feature}' vs Target '{ht.target}': delta mediana {ht.delta_median_pct:.1f}% "
                        f"({ht.effect_direction}), p-value = {ht.p_value:.4e} ({sig})"
                    )

            if dossier.multicollinear_pairs:
                prompt_lines.append("\nALLERTE MULTICOLLINEARITÀ (VIF / PEARSON):")
                for mp in dossier.multicollinear_pairs[:2]:
                    prompt_lines.append(f"  * {mp.feature_a} <-> {mp.feature_b}: r = {mp.pearson_r:.3f} ({mp.status})")

            # Iniezione degli exhibit raccomandati dall'Engine per validazione e commento
            prompt_lines.append("\nEXHIBIT GRAFICI RACCOMANDATI DALL'ENGINE (Da includere e commentare nel blocco ```charts):")
            exhibit_dicts = [e.model_dump() for e in dossier.recommended_exhibits]
            prompt_lines.append(json.dumps(exhibit_dicts, indent=2, ensure_ascii=False))

            prompt_lines.append(
                "\nRedigi ora il Memorandum Esecutivo rispettando la struttura prescritta, "
                "applicando Frame Control ed evitando accuratamente qualsiasi allucinazione di numeri."
            )

        return "\n".join(prompt_lines)

    def _generate_mock_memo(self, dossier: EconometricDossier, objective: str, lang: str = "it") -> Dict[str, Any]:
        """Genera un memorandum deterministico completo per testing offline (zero API) in IT o EN."""
        first_kpi = dossier.kpis[1] if len(dossier.kpis) > 1 else dossier.kpis[0]

        if lang == "en":
            title = f"# TITLE: Asymmetric Capital Exposure and Empirical Optimization on {dossier.dataset_name}"
            body = [
                title,
                "",
                "## 1. Executive Summary & Core Stakes",
                f"Quantitative audit across the audited perimeter of **{dossier.total_rows:,} observations** "
                f"isolates significant value concentration around the primary driver ({first_kpi.label}: **{first_kpi.value}**). "
                f"Divergence between aggregate dispersion and cost centers requires immediate executive oversight "
                f"to prevent hidden margin leakage.",
                "",
                "## 2. Economic Landscape & Distributive Asymmetries",
                "Distribution morphology reveals pronounced structural skewness. "
            ]
            if dossier.concentration:
                body.append(
                    f"The Herfindahl-Hirschman Concentration Index at **{dossier.concentration.hhi_index:,.0f} points** "
                    f"confirms **{dossier.concentration.hhi_qualification}**, with the top 20% cohort controlling "
                    f"**{dossier.concentration.top_20_pct_share_pareto:.1f}%** of total exposure."
                )
            body.extend([
                "",
                "## 3. Causal Drivers, Risk & Operational Efficiency"
            ])
            if dossier.hypothesis_tests:
                ht = dossier.hypothesis_tests[0]
                sig_txt = "statistically significant (p < 0.05)" if ht.is_statistically_significant else "not statistically significant"
                body.append(
                    f"Non-parametric Mann-Whitney U testing attests to a median delta of **{ht.delta_median_pct:.1f}%** "
                    f"along feature **{ht.feature}** (p-value = **{ht.p_value:.4e}**, {sig_txt})."
                )
            else:
                body.append(
                    "Bivariate correlations indicate a moderate linear alignment between operational volume and net margin."
                )
            body.extend([
                "",
                "## 4. Conclusions & Strategic Roadmap",
                "1. **Operational threshold realignment**: Align contract parameters to actual median to protect profitability.",
                "2. **Scale concentration mitigation**: Establish liquidity buffers on the dominant cluster to limit systemic risk.",
                "3. **Periodic quantitative governance**: Deploy weekly statistical drift audits to monitor structural shifts.",
                "",
                "```charts",
                json.dumps([e.model_dump() for e in dossier.recommended_exhibits], indent=2, ensure_ascii=False),
                "```"
            ])
        else:
            title = f"# TITOLO: Asimmetria quantitativa e governo dell'esposizione economica su {dossier.dataset_name}"
            body = [
                title,
                "",
                "## 1. Sintesi Esecutiva & Posta in Gioco",
                f"L'analisi quantitativa condotta sul perimetro censito di **{dossier.total_rows:,} osservazioni** "
                f"isola una rilevante concentrazione del valore attorno al driver principale ({first_kpi.label}: **{first_kpi.value}**). "
                f"La divergenza tra dispersione aggregata e centri di costo richiede un presidio decisionale tempestivo "
                f"per prevenire l'erosione occulta dei margini.",
                "",
                "## 2. Inquadramento Economico & Asimmetrie Distributive",
                "La morfologia delle distribuzioni evidenzia una divergenza strutturale. "
            ]

            if dossier.concentration:
                body.append(
                    f"L'Indice di Concentrazione Herfindahl-Hirschman a **{dossier.concentration.hhi_index:,.0f} punti** "
                    f"conferma una condizione di **{dossier.concentration.hhi_qualification}**, con il primo 20% degli operatori "
                    f"che controlla il **{dossier.concentration.top_20_pct_share_pareto:.1f}%** dell'intera esposizione."
                )

            body.extend([
                "",
                "## 3. Driver Causali, Rischio & Efficienza Operativa"
            ])

            if dossier.hypothesis_tests:
                ht = dossier.hypothesis_tests[0]
                sig_txt = "statisticamente significativa (p < 0,05)" if ht.is_statistically_significant else "non significativa"
                body.append(
                    f"Il test non parametrico di Mann-Whitney U attesta una divergenza mediana del **{ht.delta_median_pct:.1f}%** "
                    f"lungo la dimensione **{ht.feature}** (p-value pari a **{ht.p_value:.4e}**, {sig_txt})."
                )
            else:
                body.append(
                    "Le correlazioni bivariate indicano una relazione lineare moderata tra i volumi operativi e la marginalità netta."
                )

            body.extend([
                "",
                "## 4. Conclusioni & Roadmap Operativa",
                "1. **Ribilanciamento delle soglie operative**: Allineare i parametri contrattuali alla mediana effettiva per proteggere la marginalità.",
                "2. **Mitigazione della concentrazione di scala**: Istituire buffer di sicurezza sul segmento dominante per ridurre l'esposizione al rischio sistemico.",
                "3. **Governance quantitativa periodica**: Implementare il monitoraggio settimanale dei test di drift per intercettare rotture strutturali.",
                "",
                "```charts",
                json.dumps([e.model_dump() for e in dossier.recommended_exhibits], indent=2, ensure_ascii=False),
                "```"
            ])

        return {
            "success": True,
            "report": "\n".join(body),
            "dossier": dossier.model_dump(),
            "iterations": 1,
            "api_calls": 0,
            "model": "deterministic-mock",
            "dataset": dossier.dataset_name
        }

    def _call_llm(self, messages: List[Dict[str, Any]], max_retries: int = 5) -> Dict[str, Any]:
        self._llm_client.inter_call_delay = self.inter_call_delay
        result = self._llm_client.chat_completion(
            messages,
            temperature=0.1,
            max_tokens=2500,
            max_retries=max_retries,
        )
        self.model = self._llm_client.config.model
        self._last_call_timestamp = self._llm_client._last_call_timestamp
        return result
