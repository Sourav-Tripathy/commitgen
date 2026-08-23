from __future__ import annotations

import os
from typing import Any

import requests

from commitgen.prompts.system_prompts import AMEND_PROMPT, BASE_SYSTEM_PROMPT
from commitgen.providers.base import BaseProvider


class GeminiProvider(BaseProvider):
    def __init__(self, config: dict):
        super().__init__(config)
        self.api_key = config.get("api_key", "")
        self.model: str = config.get("model", "gemini-1.5-flash")

    def is_available(self) -> bool:
        if not self.api_key:
            self.api_key = os.getenv("GEMINI_API_KEY", "")
        return bool(self.api_key)

    def get_model_name(self) -> str:
        return self.model

    def generate_commit_message(
        self,
        diff: str,
        file_summary: str,
        context: str | None = None,
        amend: bool = False,
        last_message: str = "",
        system_prompt: str | None = None,
    ) -> str:
        if not self.is_available():
            raise ValueError(
                "Google Gemini API key not configured. "
                "Set it in config or via GEMINI_API_KEY environment variable."
            )

        active_sys_prompt = system_prompt or BASE_SYSTEM_PROMPT

        if amend:
            user_prompt = AMEND_PROMPT.format(
                current_message=last_message, file_summary=file_summary
            )
            if diff.strip():
                user_prompt += f"\n\nDiff details:\n{diff[:3000]}"
        else:
            user_prompt = f"""File changes:
{file_summary}

Diff:
{diff[:3000]}

Generate a conventional commit message."""

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        headers = {"Content-Type": "application/json"}
        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": user_prompt}]}],
            "systemInstruction": {"parts": [{"text": active_sys_prompt}]},
            "generationConfig": {"temperature": 0.7, "maxOutputTokens": 200},
        }

        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        res_data = response.json()

        try:
            content = res_data["candidates"][0]["content"]["parts"][0]["text"]
            return str(content).strip()
        except (KeyError, IndexError, TypeError):
            raise ValueError(f"Failed to parse response from Gemini API: {res_data}")

    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        """Send a raw prompt to Google Gemini API"""
        if not self.is_available():
            raise ValueError("Google Gemini API key not configured.")

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"
        headers = {"Content-Type": "application/json"}
        active_sys_prompt = system_prompt or BASE_SYSTEM_PROMPT

        payload: dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "systemInstruction": {"parts": [{"text": active_sys_prompt}]},
            "generationConfig": {"temperature": 0.7, "maxOutputTokens": 1000},
        }

        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        res_data = response.json()

        try:
            content = res_data["candidates"][0]["content"]["parts"][0]["text"]
            return str(content).strip()
        except (KeyError, IndexError, TypeError):
            raise ValueError(f"Failed to parse response from Gemini API: {res_data}")
