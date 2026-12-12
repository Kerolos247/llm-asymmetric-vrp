"""Unified LLM Client (Gemini, Groq, OpenAI-compatible) with strict live/mock separation.

In live mode (mock_mode=False), this client NEVER falls back to hardcoded or
mock heuristic templates. If all configured API retries fail, it returns an
explicit invalid API-error marker so the evolutionary engine can retry or skip
the candidate cleanly without contaminating live evolutionary provenance.
"""

from __future__ import annotations

import logging
import os
import re
import time
from typing import Any

import requests
from dotenv import load_dotenv

logger = logging.getLogger(__name__)
load_dotenv(override=True)

LLM_API_ERROR_PREFIX: str = "llm_api_error_"


def extract_python_code(raw_text: str) -> str:
    """Extract Python source code from a markdown fenced block or raw text."""
    fenced = re.findall(r"```(?:python)?\s*(.*?)```", raw_text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        for block in fenced:
            if "def decompose_orders" in block:
                return block.strip()
        return fenced[0].strip()
    return raw_text.strip()


class LLMClient:
    """Unified LLM API client (Gemini, Groq, OpenAI-compatible) with retry and fallback model."""

    def __init__(
        self,
        settings: dict[str, Any] | None = None,
        mock_mode: bool = False,
        domain: str = "cairo_osrm",
    ) -> None:
        load_dotenv(override=True)
        evo_cfg = (settings or {}).get("evolution", {})
        llm_cfg = evo_cfg.get("llm", {})

        self.api_key: str = os.getenv("LLM_API_KEY", "").strip()
        self.base_url: str = os.getenv(
            "LLM_BASE_URL",
            str(llm_cfg.get("base_url", "https://api.groq.com/openai/v1")),
        ).rstrip("/")
        self.model: str = os.getenv(
            "LLM_MODEL", str(llm_cfg.get("model", "llama-3.3-70b-versatile"))
        )
        self.fallback_model: str = os.getenv(
            "LLM_FALLBACK_MODEL", str(llm_cfg.get("fallback_model", "llama-3.1-8b-instant"))
        )
        self.temperature: float = float(llm_cfg.get("temperature", 0.7))
        self.max_tokens: int = int(llm_cfg.get("max_tokens", 12288))
        self.reasoning_effort: str = str(llm_cfg.get("reasoning_effort", "")).strip()
        self.timeout_sec: float = float(llm_cfg.get("request_timeout_sec", 90.0))
        self.domain: str = domain

        has_valid_key = bool(self.api_key) and self.api_key != "your_api_key_here"
        self.mock_mode: bool = bool(mock_mode)
        self._mock_provider: Any = None

        if self.mock_mode:
            # Mock heuristic templates live strictly under tests/ and are loaded ONLY
            # when mock_mode=True is explicitly requested.
            from tests.mock_heuristics import MockEvolutionProvider

            self._mock_provider = MockEvolutionProvider(domain=domain)
        elif not has_valid_key:
            raise RuntimeError(
                "LLM_API_KEY is missing or unconfigured while mock_mode=False. "
                "Refusing to silently fall back to mock heuristics; configure .env "
                "or pass mock_mode=True explicitly for offline smoke testing."
            )

        self._live_call_counter: int = 0
        self._last_request_ts: float = 0.0
        self._primary_rate_limited_until: float = 0.0
        self.last_model_used: str = "mock" if self.mock_mode else self.model
        self.model_usage_counts: dict[str, int] = {}
        self.api_error_count: int = 0
        self.last_error_message: str = ""

    def _call_chat_completion(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens_override: int | None = None,
    ) -> str:
        """Execute an OpenAI-compatible /chat/completions request with rate-limit retry & model fallback."""
        endpoint = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        now = time.monotonic()
        if (
            now < self._primary_rate_limited_until
            and self.fallback_model
            and self.fallback_model != self.model
        ):
            models_to_try = [self.fallback_model, self.model]
        elif self.fallback_model and self.fallback_model != self.model:
            models_to_try = [self.model, self.fallback_model]
        else:
            models_to_try = [self.model]

        last_error: Exception | None = None

        for model_name in models_to_try:
            for attempt in range(1, 4):
                since_last = time.monotonic() - self._last_request_ts
                if since_last < 1.1:
                    time.sleep(1.1 - since_last)

                payload: dict[str, Any] = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": self.temperature,
                    "max_tokens": max_tokens_override or self.max_tokens,
                }
                if self.reasoning_effort and "gemini" in model_name.lower():
                    payload["reasoning_effort"] = self.reasoning_effort
                try:
                    self._last_request_ts = time.monotonic()
                    response = requests.post(
                        endpoint,
                        headers=headers,
                        json=payload,
                        timeout=self.timeout_sec,
                    )
                    if response.status_code == 429:
                        retry_after_raw = response.headers.get("retry-after", "")
                        try:
                            wait_sec = float(retry_after_raw)
                        except ValueError:
                            wait_sec = min(12.0, 2.5 * attempt)

                        body_text = response.text[:300]
                        logger.warning(
                            "Rate-limited (HTTP 429) on model=%s (attempt %d/3, retry_after=%.1fs): %s",
                            model_name,
                            attempt,
                            wait_sec,
                            body_text,
                        )
                        if (
                            "tokens per day" in body_text.lower()
                            or "tpd" in body_text.lower()
                            or wait_sec > 25.0
                        ):
                            if model_name == self.model:
                                self._primary_rate_limited_until = time.monotonic() + 300.0
                            break
                        if attempt < 3:
                            time.sleep(min(wait_sec + 0.5, 15.0))
                            continue
                        if model_name == self.model:
                            self._primary_rate_limited_until = time.monotonic() + 60.0
                        break

                    if response.status_code >= 500:
                        logger.warning(
                            "Transient HTTP %d on model=%s (attempt %d/3); retrying...",
                            response.status_code,
                            model_name,
                            attempt,
                        )
                        time.sleep(2.0 * attempt)
                        continue

                    response.raise_for_status()
                    body = response.json()
                    choices = body.get("choices", [])
                    if not choices:
                        raise RuntimeError(f"Empty choices returned from LLM API: {body}")
                    content_val = choices[0].get("message", {}).get("content")
                    if not content_val or not str(content_val).strip():
                        logger.warning(
                            "Empty message content on model=%s (finish_reason=%s, attempt %d/3); retrying...",
                            model_name,
                            choices[0].get("finish_reason"),
                            attempt,
                        )
                        time.sleep(1.5)
                        continue

                    self.last_model_used = model_name
                    self.model_usage_counts[model_name] = (
                        self.model_usage_counts.get(model_name, 0) + 1
                    )
                    return str(content_val)
                except requests.RequestException as exc:
                    last_error = exc
                    logger.warning(
                        "Network/API error on model=%s (attempt %d/3): %s",
                        model_name,
                        attempt,
                        exc,
                    )
                    if attempt < 3:
                        time.sleep(2.0 * attempt)

        raise RuntimeError(
            f"All configured LLM models {models_to_try} failed after retries. Last error: {last_error}"
        )

    def generate_reflection(self, system_prompt: str, reflection_prompt: str) -> str:
        """Generate a concise failure-reflection diagnosis for the current generation."""
        if self.mock_mode:
            assert self._mock_provider is not None
            return str(self._mock_provider.generate_reflection())

        try:
            return self._call_chat_completion(
                system_prompt,
                reflection_prompt,
                max_tokens_override=4096,
            )
        except Exception as exc:
            self.api_error_count += 1
            self.last_error_message = str(exc)
            logger.error(
                "Live LLM reflection request failed after all retries (%s); "
                "proceeding without reflection (no hardcoded domain hints injected).",
                exc,
            )
            return "Reflection unavailable due to transient API error; rely on parent metrics and diagnostics."

    def generate_heuristic(
        self,
        system_prompt: str,
        user_prompt: str,
        operator_tag: str = "mut",
    ) -> tuple[str, str]:
        """Generate a new Python heuristic (name, code) via live LLM or explicit mock mode.

        In live mode (mock_mode=False), API failures NEVER fall back to mock or
        human-authored heuristic templates; instead, an explicit invalid marker
        `(f'llm_api_error_{operator_tag}', '')` is returned so the engine marks
        or skips the candidate cleanly.
        """
        if self.mock_mode:
            assert self._mock_provider is not None
            return self._mock_provider.next_heuristic(operator_tag)

        try:
            raw = self._call_chat_completion(system_prompt, user_prompt)
            code = extract_python_code(raw)
            self._live_call_counter += 1
            lm = self.last_model_used.lower()
            if "lite" in lm:
                short_model = "gem_lite"
            elif "gemini" in lm:
                short_model = "gem_flash"
            elif "70b" in lm:
                short_model = "groq70b"
            elif "8b" in lm:
                short_model = "groq8b"
            else:
                short_model = "llm"
            return f"{short_model}_{operator_tag}_{self._live_call_counter}", code
        except Exception as exc:
            self.api_error_count += 1
            self.last_error_message = str(exc)
            logger.error(
                "Live LLM heuristic generation failed after all retries (%s); "
                "returning explicit API-error marker (no mock fallback).",
                exc,
            )
            return f"{LLM_API_ERROR_PREFIX}{operator_tag}", ""
