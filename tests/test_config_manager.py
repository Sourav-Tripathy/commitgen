import toml
from pathlib import Path
from git import Repo
from commitgen.core.config_manager import ConfigManager


def test_config_manager_global_only(tmp_path, monkeypatch):
    # Mock user home directory to use tmp_path
    monkeypatch.setattr(Path, "home", lambda: tmp_path)

    manager = ConfigManager()

    # Initially no config file exists, should load defaults
    config = manager.load()
    assert config.general.provider == "ollama"
    assert config.general.custom_instructions == ""

    # Create a global config file
    manager.config_dir.mkdir(parents=True, exist_ok=True)
    with open(manager.config_file, "w") as f:
        toml.dump(
            {"general": {"provider": "gemini", "custom_instructions": "Global instructions"}}, f
        )

    # Reset cache
    manager._config_cache = None
    config = manager.load()
    assert config.general.provider == "gemini"
    assert config.general.custom_instructions == "Global instructions"


def test_config_manager_local_override(tmp_path, monkeypatch):
    # Mock user home directory to use tmp_path/home
    home_dir = tmp_path / "home"
    home_dir.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home_dir)

    # Initialize a git repository in tmp_path/repo
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    repo = Repo.init(repo_dir)

    # Write a global config
    manager = ConfigManager()
    manager.config_dir.mkdir(parents=True, exist_ok=True)
    with open(manager.config_file, "w") as f:
        toml.dump({"general": {"provider": "ollama", "custom_instructions": "Global"}}, f)

    # Switch working directory to repo_dir to simulate running inside git repo
    monkeypatch.chdir(repo_dir)

    # Write a local override config
    local_config_file = repo_dir / ".commitgen.toml"
    with open(local_config_file, "w") as f:
        toml.dump(
            {"general": {"provider": "openrouter", "custom_instructions": "Local Override"}}, f
        )

    # Reset cache and load
    manager._config_cache = None
    config = manager.load()

    # provider and custom_instructions should be overridden by local config
    assert config.general.provider == "openrouter"
    assert config.general.custom_instructions == "Local Override"
