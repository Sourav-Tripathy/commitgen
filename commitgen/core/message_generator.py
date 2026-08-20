from __future__ import annotations

import re

from commitgen.core.config_manager import ConfigManager
from commitgen.core.diff_processor import DiffProcessor
from commitgen.core.git_handler import GitHandler
from commitgen.providers.base import BaseProvider
from commitgen.providers.ollama_provider import OllamaProvider
from commitgen.providers.openrouter_provider import OpenRouterProvider


class MessageGenerator:
    def __init__(self, config_manager: ConfigManager):
        self.config = config_manager.load()
        self.git_handler = GitHandler()
        self.diff_processor = DiffProcessor(
            max_tokens_per_chunk=self.config.ollama.max_tokens_per_chunk
        )

    def _get_provider(self, provider_override: str | None = None) -> BaseProvider:
        """Get appropriate provider based on config or override"""
        provider_name = provider_override or self.config.general.provider

        if provider_name == "ollama":
            return OllamaProvider(self.config.ollama.model_dump())
        elif provider_name == "openrouter":
            return OpenRouterProvider(self.config.openrouter.model_dump())
        elif provider_name == "gemini":
            from commitgen.providers.gemini_provider import GeminiProvider

            return GeminiProvider(self.config.gemini.model_dump())
        else:
            raise ValueError(f"Unknown provider: {provider_name}")

    def generate(
        self,
        provider_override: str | None = None,
        model_override: str | None = None,
        amend: bool = False,
    ) -> str:
        """
        Main generation flow:
        1. Get staged diff (or last commit diff if amending without staged changes)
        2. Filter and process diff
        3. Generate file summary
        4. Call AI provider
        5. Validate and format result
        """
        # Check for staged changes
        has_staged = self.git_handler.has_staged_changes()
        if not has_staged and not amend:
            raise ValueError("No staged changes found. Use 'git add' first.")

        # Get diff and files
        if amend and not has_staged:
            raw_diff = self.git_handler.get_last_commit_diff()
            staged_files = self.git_handler.get_last_commit_files()
        else:
            raw_diff = self.git_handler.get_staged_diff()
            staged_files = self.git_handler.get_staged_files()

        # Filter if enabled
        if self.config.advanced.filter_generated_files:
            diff = self.diff_processor.filter_diff(raw_diff, staged_files)
        else:
            diff = raw_diff

        # Generate summary
        file_summary = self.diff_processor.summarize_changes(staged_files)

        # Get provider
        provider = self._get_provider(provider_override)

        # Override model if specified
        if model_override:
            provider.model = model_override

        # Check availability
        if not provider.is_available():
            raise ValueError(
                f"Provider '{provider_override or self.config.general.provider}' "
                f"is not available. Check configuration."
            )

        # Construct system prompt dynamically
        from commitgen.prompts.system_prompts import BASE_SYSTEM_PROMPT

        system_prompt = BASE_SYSTEM_PROMPT
        if self.config.general.custom_instructions:
            system_prompt += f"\n\nAdditional Team/Project Guidelines:\n{self.config.general.custom_instructions}"

        # Generate message
        last_message = self.git_handler.get_last_commit_message() if amend else ""
        commit_message = provider.generate_commit_message(
            diff, file_summary, amend=amend, last_message=last_message, system_prompt=system_prompt
        )

        # Validate and format
        commit_message = self._validate_and_format(commit_message)

        return commit_message

    def generate_changelog(self, commits: list[str], provider_override: str | None = None) -> str:
        """
        Generate a markdown changelog from a list of commit messages using the active provider.
        """
        if not commits:
            return "No commits found to generate changelog."

        # Get provider
        provider = self._get_provider(provider_override)

        # Check availability
        if not provider.is_available():
            raise ValueError(
                f"Provider '{provider_override or self.config.general.provider}' "
                f"is not available. Check configuration."
            )

        from commitgen.prompts.system_prompts import CHANGELOG_PROMPT

        # Build prompt
        commit_list_str = "\n".join([f"- {c}" for c in commits])
        prompt = CHANGELOG_PROMPT.format(commits=commit_list_str)
        system_prompt = "You are an expert at writing clear, release-ready developer changelogs in Markdown format."

        # Reuse provider interface to send the query
        changelog = provider.generate_commit_message(
            diff=prompt, file_summary="", system_prompt=system_prompt
        )

        return changelog

    def _validate_and_format(self, message: str) -> str:
        """Ensure message follows conventions and length limits"""
        lines = message.strip().split("\n")
        first_line = lines[0]

        # Enforce max length on first line
        if len(first_line) > self.config.general.max_length:
            first_line = first_line[: self.config.general.max_length]
            lines[0] = first_line

        # Ensure conventional commits format if enabled
        if self.config.general.conventional_commits and not self._is_conventional_format(
            first_line
        ):
            # Try to fix by adding "chore: " prefix if completely missing type
            # But be careful not to double prefix if it's just malformed
            first_line = f"chore: {first_line}"
            lines[0] = first_line

        return "\n".join(lines)

    def _is_conventional_format(self, line: str) -> bool:
        """Check if line follows conventional commits format"""
        pattern = r"^(feat|fix|docs|style|refactor|test|chore|perf|ci|build|revert)(\(.+\))?: .+"
        return bool(re.match(pattern, line))


def generate_commit_message(
    provider: str | None = None, model: str | None = None, amend: bool = False
) -> str:
    """
    Convenience function for generating commit messages
    """
    config_manager = ConfigManager()
    generator = MessageGenerator(config_manager)
    return generator.generate(provider_override=provider, model_override=model, amend=amend)
