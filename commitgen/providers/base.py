from __future__ import annotations

from abc import ABC, abstractmethod


class BaseProvider(ABC):
    """Base class for AI providers"""

    def __init__(self, config: dict):
        self.config = config
        self.model: str = ""

    @abstractmethod
    def generate_commit_message(
        self,
        diff: str,
        file_summary: str,
        context: str | None = None,
        amend: bool = False,
        last_message: str = "",
        system_prompt: str | None = None,
    ) -> str:
        """
        Generate commit message from diff

        Args:
            diff: Git diff content
            file_summary: High-level summary of changed files
            context: Optional additional context

        Returns:
            Generated commit message
        """

    @abstractmethod
    def is_available(self) -> bool:
        """Check if provider is available and configured"""

    @abstractmethod
    def get_model_name(self) -> str:
        """Get the model being used"""

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        system_prompt: str | None = None,
    ) -> str:
        """
        Send a raw prompt to the LLM.
        """
