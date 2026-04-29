
import json
import re
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

import requests
from huggingface_hub import InferenceClient
from langchain_openai import ChatOpenAI
from config import (
    HUGGINGFACE_API_KEY,
    HUGGINGFACE_BASE_URL,
    DEFAULT_MODEL,
    TEMPERATURE,
)


class BaseAgent(ABC):
    """
    Shared LLM interface using Hugging Face router.
    Handles common failure modes: looping content, auth errors, timeouts.
    """

    def __init__(self, model: str = DEFAULT_MODEL, temperature: float = TEMPERATURE):
        self.model = model
        self.llm = ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=HUGGINGFACE_API_KEY,
            base_url=HUGGINGFACE_BASE_URL,
        )
        # Fallback path when HF Router token lacks "Inference Providers" scope.
        self.hf_fallback_client = InferenceClient(
            model=model,
            token=HUGGINGFACE_API_KEY,
        )

    def call_llm(self, prompt: str, fallback: Optional[str] = None) -> str:
        """
        Invoke the LLM with graceful error handling.

        Router-specific errors handled:
          • 400 "looping content" — strip repetitive sections and retry once
          • 401 auth errors       — re-raise with a clear message
          • 403 permission errors — fallback to HF text-generation API
          • Any other exception   — return fallback or empty string
        """
        try:
            response = self.llm.invoke(prompt)
            return response.content

        except Exception as exc:
            err_str = str(exc).lower()

            # ── OpenRouter loop-detection (400) ─────────────────────
            if "looping" in err_str or "loop" in err_str:
                print(
                    "\n[BASE] [WARN] OpenRouter loop-detection triggered. "
                    "Retrying with condensed prompt..."
                )
                condensed = self._condense_prompt(prompt)
                try:
                    response = self.llm.invoke(condensed)
                    return response.content
                except Exception as exc2:
                    print(f"[BASE] [ERR] Retry also failed: {exc2}")
                    return fallback or ""

            # ── HF Router permission error: fallback to text-generation API ─
            if (
                "403" in err_str
                or "permissiondenied" in err_str
                or "insufficient permissions" in err_str
                or "inference providers" in err_str
            ):
                print(
                    "\n[BASE] [WARN] HF Router denied permission. "
                    "Falling back to Hugging Face text-generation API..."
                )
                try:
                    return self._call_hf_fallback(prompt)
                except Exception as exc2:
                    print(f"[BASE] [ERR] HF fallback failed: {exc2}")
                    return fallback or ""

            # ── Auth errors — nothing we can do except tell the user ─
            if "401" in err_str or "user not found" in err_str:
                raise  # Let this bubble up — user must fix the API key

            # ── All other errors (rate limit, timeout, etc.) ─────────
            print(f"[BASE] [ERR] LLM call failed: {exc}")
            return fallback or ""

    def _call_hf_fallback(self, prompt: str) -> str:
        """
        Call Hugging Face Inference API directly as a backup path.
        """
        try:
            response = self.hf_fallback_client.chat_completion(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
                max_tokens=1200,
                temperature=0.0,
            )
            if response and response.choices:
                return response.choices[0].message.content or ""
        except Exception:
            pass

        # Last-resort fallback to direct Inference API endpoint.
        candidate_models = [
            self.model,
            "google/flan-t5-small",
            "google/flan-t5-base",
        ]
        headers = {"Authorization": f"Bearer {HUGGINGFACE_API_KEY}"}
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 1200,
                "temperature": 0.0,
                "return_full_text": False,
            },
        }

        last_error = None
        for model_name in candidate_models:
            try:
                url = f"https://api-inference.huggingface.co/models/{model_name}"
                resp = requests.post(url, headers=headers, json=payload, timeout=90)
                resp.raise_for_status()
                data = resp.json()
                if isinstance(data, list) and data and isinstance(data[0], dict):
                    text = data[0].get("generated_text", "") or ""
                    if text:
                        return text
                if isinstance(data, dict):
                    text = data.get("generated_text", "") or ""
                    if text:
                        return text
            except Exception as exc:
                last_error = exc
                continue

        raise RuntimeError(last_error or "No fallback model produced output")

    def _condense_prompt(self, prompt: str) -> str:
        """
        Remove repetitive sections from a prompt that triggered loop detection.
        Specifically:
          - Truncates long JSON blocks
          - Removes duplicate row narratives
          - Keeps the instruction part intact
        """
        lines = prompt.splitlines()
        seen   = set()
        deduped = []
        for line in lines:
            stripped = line.strip()
            # Drop near-duplicate lines (e.g. repeated "Row N | ..." lines)
            key = re.sub(r"\b\d+\b", "N", stripped)  # normalise numbers
            if key in seen and stripped:
                continue
            seen.add(key)
            deduped.append(line)

        condensed = "\n".join(deduped)

        # Hard cap on total length
        if len(condensed) > 6000:
            condensed = condensed[:6000] + "\n...[truncated for brevity]"

        return condensed

    def parse_json(self, raw: str) -> Dict[str, Any]:
        """Robust JSON extraction from model output."""

        if not raw:
            return {"_parse_error": True, "raw": ""}

        # Strip markdown fences
        cleaned = re.sub(
            r"```(?:json)?\s*\n?(.*?)\n?\s*```",
            r"\1",
            raw,
            flags=re.DOTALL,
        ).strip()

        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            pass

        # Try to find a JSON object anywhere in the text
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

        return {
            "_parse_error": True,
            "raw": raw[:1000],
        }

    @abstractmethod
    def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        pass