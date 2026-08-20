from __future__ import annotations

from openai import OpenAI

from commitgen.prompts.system_prompts import AMEND_PROMPT, BASE_SYSTEM_PROMPT
from commitgen.providers.base import BaseProvider


class OpenRouterProvider(BaseProvider):
    """
    OpenRouter provider - access to free models like:
    - google/gemma-2-9b-it:free
    - meta-llama/llama-3.1-8b-instruct:free
    - microsoft/phi-3-mini-128k-instruct:free
    """

    @staticmethod
    def get_available_models() -> list[tuple[str, str, bool]]:
        """
        Fetch all available models from OpenRouter API.
        Returns:
            list of (model_id, model_name, is_free)
        """
        import requests

        try:
            response = requests.get("https://openrouter.ai/api/v1/models", timeout=10)
            response.raise_for_status()
            models_data = response.json().get("data", [])

            models = []
            for m in models_data:
                model_id = str(m.get("id", ""))
                name = str(m.get("name", ""))
                pricing = m.get("pricing", {})

                try:
                    prompt_price = float(pricing.get("prompt", 0))
                    completion_price = float(pricing.get("completion", 0))
                    is_free = prompt_price == 0.0 and completion_price == 0.0
                except (ValueError, TypeError):
                    is_free = False

                if model_id:
                    models.append((model_id, name or model_id, is_free))
            return models
        except Exception:
            return []

    def __init__(self, config: dict):
        super().__init__(config)
        self.api_key = config.get("api_key", "")
        if not self.api_key:
            import os

            self.api_key = os.getenv("OPENROUTER_API_KEY", "")

        self.model: str = config.get("model", "openrouter/free")
        self.site_url = config.get("site_url", "")
        self.site_name = config.get("site_name", "commitgen")
        self.client: OpenAI | None = None

        if self.api_key:
            self.client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=self.api_key)
        else:
            self.client = None

    def is_available(self) -> bool:
        return bool(self.api_key and self.client)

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
        """Generate commit message using OpenRouter API"""
        if not self.is_available() or not self.client:
            raise ValueError("OpenRouter API key not configured")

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

        extra_headers = {}
        if self.site_url:
            extra_headers["HTTP-Referer"] = self.site_url
        if self.site_name:
            extra_headers["X-Title"] = self.site_name

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": active_sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            extra_headers=extra_headers,
            max_tokens=200,
        )

        content = response.choices[0].message.content
        return content.strip() if content else ""

    def generate_text(self, prompt: str, system_prompt: str | None = None) -> str:
        """Send a raw prompt to OpenRouter"""
        if not self.is_available() or not self.client:
            raise ValueError("OpenRouter API key not configured")

        active_sys_prompt = system_prompt or BASE_SYSTEM_PROMPT
        extra_headers = {}
        if self.site_url:
            extra_headers["HTTP-Referer"] = self.site_url
        if self.site_name:
            extra_headers["X-Title"] = self.site_name

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": active_sys_prompt},
                {"role": "user", "content": prompt},
            ],
            extra_headers=extra_headers,
            max_tokens=1000,
        )

        content = response.choices[0].message.content
        return content.strip() if content else ""
