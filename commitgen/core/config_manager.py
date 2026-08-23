from __future__ import annotations

from pathlib import Path
from typing import Any

import toml
from pydantic import BaseModel, Field


class OllamaConfig(BaseModel):
    model: str = "llama3.2:1b"
    host: str = "http://localhost:11434"
    timeout: int = 30
    max_tokens_per_chunk: int = 1000


class OpenRouterConfig(BaseModel):
    api_key: str = ""
    model: str = "openrouter/free"
    site_url: str = ""
    site_name: str = "commitgen"


class GeminiConfig(BaseModel):
    api_key: str = ""
    model: str = "gemini-1.5-flash"


class GeneralConfig(BaseModel):
    provider: str = "ollama"
    max_length: int = 72
    conventional_commits: bool = True
    language: str = "en"
    custom_instructions: str = ""


class AdvancedConfig(BaseModel):
    filter_generated_files: bool = True
    filter_lock_files: bool = True
    filter_minified: bool = True
    chunk_large_diffs: bool = True


class Config(BaseModel):
    general: GeneralConfig = Field(default_factory=GeneralConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    openrouter: OpenRouterConfig = Field(default_factory=OpenRouterConfig)
    gemini: GeminiConfig = Field(default_factory=GeminiConfig)
    advanced: AdvancedConfig = Field(default_factory=AdvancedConfig)


def _merge_dicts(dict1: dict, dict2: dict) -> dict:
    """Recursively merge dict2 into dict1"""
    for k, v in dict2.items():
        if isinstance(v, dict) and k in dict1 and isinstance(dict1[k], dict):
            dict1[k] = _merge_dicts(dict1[k], v)
        else:
            dict1[k] = v
    return dict1


class ConfigManager:
    def __init__(self) -> None:
        self.config_dir = Path.home() / ".config" / "commitgen"
        self.config_file = self.config_dir / "config.toml"
        self._config_cache: Config | None = None

    def load(self) -> Config:
        """Load configuration from file, merge with repo-level overrides, or create default"""
        if self._config_cache:
            return self._config_cache

        global_data = {}
        if self.config_file.exists():
            try:
                with open(self.config_file, "r") as f:
                    global_data = toml.load(f)
            except Exception:
                pass

        # Check for project-specific overrides (.commitgen.toml or commitgen.toml)
        local_data = {}
        try:
            from git import Repo

            repo = Repo(".", search_parent_directories=True)
            if repo.working_tree_dir:
                git_root = Path(repo.working_tree_dir)
                for name in (".commitgen.toml", "commitgen.toml"):
                    local_file = git_root / name
                    if local_file.exists():
                        try:
                            with open(local_file, "r") as f:
                                local_data = toml.load(f)
                            break
                        except Exception:
                            pass
        except Exception:
            pass

        # Merge local on top of global
        merged_data = _merge_dicts(global_data, local_data)

        if not merged_data:
            return self._create_default()

        try:
            self._config_cache = Config(**merged_data)
            return self._config_cache
        except Exception:
            return self._create_default()

    def _create_default(self) -> Config:
        """Create and save default configuration"""
        default_config = Config()
        self.save(default_config)
        return default_config

    def save(self, config: Config) -> None:
        """Save configuration to file"""
        self.config_dir.mkdir(parents=True, exist_ok=True)
        with open(self.config_file, "w") as f:
            toml.dump(config.model_dump(), f)
        self._config_cache = config

    def get(self, key: str) -> Any:
        """Get a specific config value (dot notation)"""
        config = self.load()
        parts = key.split(".")
        value = config
        for part in parts:
            if hasattr(value, part):
                value = getattr(value, part)
            elif isinstance(value, dict) and part in value:
                value = value[part]
            else:
                return None
        return value

    def set(self, key: str, value: Any) -> None:
        """Set a specific config value (dot notation)"""
        config = self.load()
        parts = key.split(".")
        target = config

        # Navigate to the parent of the target key
        for part in parts[:-1]:
            if hasattr(target, part):
                target = getattr(target, part)
            else:
                raise ValueError(f"Invalid config key: {key}")

        final_key = parts[-1]
        if hasattr(target, final_key):
            # Try to cast value to the correct type
            current_value = getattr(target, final_key)
            if isinstance(current_value, bool) and isinstance(value, str):
                value = value.lower() == "true"
            elif isinstance(current_value, int) and isinstance(value, str):
                value = int(value)

            setattr(target, final_key, value)
            self.save(config)
        else:
            raise ValueError(f"Invalid config key: {key}")
