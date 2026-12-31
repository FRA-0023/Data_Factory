"""
Client HTTP condiviso per provider LLM OpenAI-compatible (Data Factory OS).
Centralizza risoluzione credenziali, validazione SSRF dell'endpoint, pacing e retry.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from urllib.parse import urlparse

import httpx

from worker.security import redact_secrets, validate_outbound_url

logger = logging.getLogger("data_factory.llm_client")

_LOCAL_ENDPOINT_HOSTS = {
    "localhost",
    "127.0.0.1",
    "::1",
    "0.0.0.0",
    "host.docker.internal",
    "ollama",
    "vllm",
}


def is_local_llm_endpoint(base_url: str) -> bool:
    """Identifica endpoint locali confrontando il solo hostname estratto dall'URL."""
    try:
        hostname = (urlparse((base_url or "").strip()).hostname or "").lower()
    except Exception:
        return False
    if not hostname:
        return False
    return hostname in _LOCAL_ENDPOINT_HOSTS or hostname.endswith(".localhost")


@dataclass
class LLMConfig:
    api_key: str
    base_url: str
    model: str
    is_local: bool


def resolve_llm_config(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    model: Optional[str] = None,
) -> LLMConfig:
    """Risolve chiave API, endpoint base e modello secondo la gerarchia provider-agnostica."""
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    resolved_key = (
        api_key
        or os.getenv("LLM_API_KEY")
        or gemini_key
        or os.getenv("OPENAI_API_KEY")
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("MISTRAL_API_KEY")
        or ""
    )

    if base_url:
        resolved_url = base_url.rstrip("/")
    elif gemini_key and not os.getenv("LLM_BASE_URL") and not os.getenv("GEMINI_BASE_URL") and not api_key:
        resolved_url = "https://generativelanguage.googleapis.com/v1beta/openai"
    else:
        resolved_url = (
            os.getenv("LLM_BASE_URL")
            or os.getenv("GEMINI_BASE_URL")
            or os.getenv("MISTRAL_BASE_URL")
            or os.getenv("OPENAI_BASE_URL", "https://api.mistral.ai/v1")
        ).rstrip("/")

    if "generativelanguage.googleapis.com" in resolved_url:
        resolved_model = (
            model
            or os.getenv("GEMINI_MODEL")
            or os.getenv("LLM_MODEL")
            or "gemini-2.5-flash"
        )
    else:
        resolved_model = (
            model
            or os.getenv("LLM_MODEL")
            or os.getenv("MISTRAL_MODEL", "mistral-small-latest")
        )

    local_endpoint = is_local_llm_endpoint(resolved_url)
    if local_endpoint and not resolved_key:
        resolved_key = "local-provider"

    return LLMConfig(
        api_key=resolved_key,
        base_url=resolved_url,
        model=resolved_model,
        is_local=local_endpoint,
    )


class LLMClient:
    """Porta HTTP condivisa per chiamate chat/completions con retry, pacing e fallback."""

    def __init__(
        self,
        config: LLMConfig,
        inter_call_delay: float = 1.5,
    ):
        self.config = config
        self.inter_call_delay = inter_call_delay
        self._last_call_timestamp: float = 0.0
        self._timeout_config = httpx.Timeout(connect=10.0, read=60.0, write=10.0, pool=10.0)
        self._http_client: Optional[httpx.Client] = None

    def _get_client(self) -> httpx.Client:
        if self._http_client is None or self._http_client.is_closed:
            self._http_client = httpx.Client(timeout=self._timeout_config)
        return self._http_client

    def close(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            self._http_client.close()
            self._http_client = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        *,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 2500,
        max_retries: int = 5,
    ) -> Dict[str, Any]:
        if not self.config.is_local:
            url_ok, url_reason = validate_outbound_url(self.config.base_url)
            if not url_ok:
                raise ValueError(url_reason or "Endpoint LLM non consentito dalla policy SSRF.")

        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools is not None:
            payload["tools"] = tools
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

        url = f"{self.config.base_url}/chat/completions"
        last_exception: Optional[Exception] = None
        last_error_detail: Optional[str] = None
        client = self._get_client()

        for attempt in range(1, max_retries + 1):
            now = time.time()
            elapsed = now - self._last_call_timestamp
            if elapsed < self.inter_call_delay:
                time.sleep(self.inter_call_delay - elapsed)
            self._last_call_timestamp = time.time()

            try:
                response = client.post(url, headers=headers, json=payload)

                if response.status_code == 429:
                    last_error_detail = f"HTTP 429 Rate Limit: {redact_secrets(response.text)}"
                    retry_after = response.headers.get("retry-after")
                    try:
                        retry_val = float(retry_after) if retry_after else 0.0
                    except ValueError:
                        retry_val = 0.0
                    base_wait = 4.0 * (1.8 ** (attempt - 1))
                    wait_seconds = max(retry_val, base_wait) + (attempt * 0.5)
                    logger.warning(
                        f"Rate limit raggiunto (HTTP 429). Attesa di decongestione: {wait_seconds:.1f}s. "
                        f"Tentativo {attempt}/{max_retries}..."
                    )
                    time.sleep(wait_seconds)
                    continue

                if response.status_code in (502, 503, 504):
                    last_error_detail = f"HTTP {response.status_code}: {redact_secrets(response.text)}"
                    if (
                        "generativelanguage.googleapis.com" in self.config.base_url
                        and payload.get("model") != "gemini-2.5-flash-lite"
                    ):
                        logger.info(
                            f"Fallback antifragile: passaggio automatico da {payload.get('model')} "
                            f"a gemini-2.5-flash-lite su HTTP {response.status_code}."
                        )
                        payload["model"] = "gemini-2.5-flash-lite"
                        self.config.model = "gemini-2.5-flash-lite"
                    wait_seconds = 3.0 * attempt
                    logger.warning(
                        f"Risposta transitoria server ({response.status_code}). "
                        f"Tentativo {attempt}/{max_retries}. Attesa {wait_seconds:.1f}s..."
                    )
                    time.sleep(wait_seconds)
                    continue

                if response.status_code != 200:
                    raise RuntimeError(
                        f"Errore chiamata API LLM ({response.status_code}): {redact_secrets(response.text)}"
                    )

                data = response.json()
                choices = data.get("choices")
                if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                    raise RuntimeError(f"Risposta API LLM priva di 'choices' validi: {data}")
                return data

            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_exception = exc
                wait_seconds = 3.0 * attempt
                logger.warning(
                    f"Timeout o errore di rete verso API LLM ({type(exc).__name__}). "
                    f"Tentativo {attempt}/{max_retries}. Attesa {wait_seconds:.1f}s..."
                )
                time.sleep(wait_seconds)

        raise RuntimeError(
            f"Chiamata API LLM fallita dopo {max_retries} tentativi. "
            f"Dettaglio: {redact_secrets(str(last_error_detail or last_exception))}"
        )
