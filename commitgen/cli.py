from __future__ import annotations

import stat
import sys
import termios
import tty
from pathlib import Path

import click
import ollama
from rich.console import Console
from rich.prompt import Confirm, Prompt

from commitgen.core.config_manager import ConfigManager
from commitgen.core.git_handler import GitHandler
from commitgen.core.message_generator import generate_commit_message

console = Console()


def read_key() -> str:
    """Read a single key press from terminal in raw mode"""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":  # Escape sequence
            ch2 = sys.stdin.read(1)
            if ch2 == "[":
                ch3 = sys.stdin.read(1)
                if ch3 == "A":
                    return "up"
                elif ch3 == "B":
                    return "down"
                elif ch3 == "C":
                    return "right"
                elif ch3 == "D":
                    return "left"
        elif ch in ("\r", "\n"):
            return "enter"
        elif ch == "\x03":  # Ctrl+C
            return "ctrl+c"
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return ch


def select_menu(
    options: list[tuple[str, str]], title: str = "Select an option:", window_size: int = 8
) -> int:
    """Renders a navigable menu in the terminal using arrow keys."""
    sys.stdout.write("\033[?25l")
    sys.stdout.flush()

    selected_idx = 0
    num_options = len(options)

    console.print(f"[bold cyan]❯ {title}[/bold cyan]")

    def get_window_bounds(selected: int, total: int, size: int) -> tuple[int, int]:
        half = size // 2
        start = max(0, selected - half)
        end = min(total, start + size)
        if end - start < size:
            start = max(0, end - size)
        return start, end

    start_idx, end_idx = get_window_bounds(selected_idx, num_options, window_size)

    # Draw initial window
    for idx in range(start_idx, end_idx):
        _, label = options[idx]
        if idx == selected_idx:
            console.print(f" [green]▶[/green] [bold green]{label}[/bold green]")
        else:
            console.print(f"   {label}")

    drawn_lines = end_idx - start_idx

    try:
        while True:
            key = read_key()
            if key == "ctrl+c":
                raise KeyboardInterrupt()
            elif key == "up":
                selected_idx = (selected_idx - 1) % num_options
            elif key == "down":
                selected_idx = (selected_idx + 1) % num_options
            elif key == "enter":
                break

            sys.stdout.write(f"\033[{drawn_lines}A")
            sys.stdout.flush()

            start_idx, end_idx = get_window_bounds(selected_idx, num_options, window_size)
            drawn_lines = end_idx - start_idx

            for idx in range(start_idx, end_idx):
                _, label = options[idx]
                sys.stdout.write("\033[K")
                if idx == selected_idx:
                    console.print(f" [green]▶[/green] [bold green]{label}[/bold green]")
                else:
                    console.print(f"   {label}")
    finally:
        sys.stdout.write("\033[?25h")
        sys.stdout.flush()

    return selected_idx


@click.group()
@click.version_option()
def main() -> None:
    """AI-powered git commit message generator"""


@main.command()
@click.option("--auto", is_flag=True, help="Automatically commit with generated message")
@click.option("--amend", is_flag=True, help="Amend the last commit")
@click.option("--provider", type=str, help="Override configured provider")
@click.option("--model", type=str, help="Override configured model")
@click.option(
    "--hook",
    type=click.Path(exists=False),
    help="Path to commit message file (runs in git hook mode)",
)
@click.option("--hook-source", type=str, help="Source of commit message in hook mode")
def commit(
    auto: bool,
    amend: bool,
    provider: str | None,
    model: str | None,
    hook: str | None,
    hook_source: str | None,
) -> None:
    """Generate a commit message for staged changes"""
    try:
        if hook:
            # We are running as a git hook.
            handler = GitHandler()
            is_amending_in_hook = hook_source == "commit"
            if not is_amending_in_hook and not handler.has_staged_changes():
                return

            try:
                # Generate message
                message = generate_commit_message(
                    provider=provider, model=model, amend=is_amending_in_hook
                )

                # Prepend message to the commit message file
                hook_path = Path(hook)
                original_content = ""
                if hook_path.exists():
                    original_content = hook_path.read_text(encoding="utf-8")

                # Write back: generated message + original content
                hook_path.write_text(f"{message}\n\n{original_content}", encoding="utf-8")

            except Exception as e:
                # Do not block the commit if generation fails
                console.print(f"[yellow]CommitGen failed to generate message: {e}[/yellow]")
            return

        with console.status("[bold green]Generating commit message..."):
            message = generate_commit_message(provider=provider, model=model, amend=amend)

        console.print("\n[bold]Generated Commit Message:[/bold]")
        console.print(f"[green]{message}[/green]\n")

        if auto:
            # Auto commit
            handler = GitHandler()
            success = (
                handler.amend_commit(message) if amend else handler.commit_with_message(message)
            )
            if success:
                console.print("[bold green]✓ Commit successful![/bold green]")
            else:
                console.print("[bold red]✗ Commit failed![/bold red]")
        else:
            # Interactive confirmation
            action = Prompt.ask(
                "Do you want to commit with this message?", choices=["y", "n", "e"], default="y"
            )

            if action == "y":
                handler = GitHandler()
                success = (
                    handler.amend_commit(message) if amend else handler.commit_with_message(message)
                )
                if success:
                    console.print("[bold green]✓ Commit successful![/bold green]")
                else:
                    console.print("[bold red]✗ Commit failed![/bold red]")
            elif action == "e":
                # Edit functionality
                new_message = click.edit(message)
                if new_message:
                    handler = GitHandler()
                    success = (
                        handler.amend_commit(new_message.strip())
                        if amend
                        else handler.commit_with_message(new_message.strip())
                    )
                    if success:
                        console.print("[bold green]✓ Commit successful![/bold green]")
                    else:
                        console.print("[bold red]✗ Commit failed![/bold red]")
                else:
                    console.print("[yellow]Commit aborted.[/yellow]")
            else:
                console.print("[yellow]Commit aborted.[/yellow]")

    except ValueError as e:
        console.print(f"[bold red]Error:[/bold red] {e!s}")
    except Exception as e:
        console.print(f"[bold red]Unexpected Error:[/bold red] {e!s}")


@main.command()
@click.option("--set", "set_value", type=str, help="Set config value (key=value)")
@click.option("--get", "get_key", type=str, help="Get config value")
@click.option("--reset", is_flag=True, help="Reset configuration to defaults")
def config(set_value: str | None, get_key: str | None, reset: bool) -> None:
    """Manage commitgen configuration"""
    manager = ConfigManager()

    if reset:
        if Confirm.ask("Are you sure you want to reset all configuration to defaults?"):
            manager._create_default()
            console.print("[green]Configuration reset to defaults.[/green]")
        else:
            console.print("[yellow]Reset aborted.[/yellow]")

    elif set_value:
        try:
            key, val = set_value.split("=", 1)
            manager.set(key, val)
            console.print(f"[green]Set {key} = {val}[/green]")
        except ValueError:
            console.print("[red]Invalid format. Use key=value[/red]")
        except Exception as e:
            console.print(f"[red]Error setting config: {e}[/red]")

    elif get_key:
        val = manager.get(get_key)
        console.print(f"{get_key} = {val}")
    else:
        # Show simplified config
        cfg = manager.load()
        console.print(cfg.model_dump_json(indent=2))


@main.command()
def init() -> None:
    """Interactive configuration wizard"""
    manager = ConfigManager()
    console.print("[bold]Welcome to CommitGen Setup![/bold]")

    provider_options = [
        ("ollama", "Ollama (Local models)"),
        ("openrouter", "OpenRouter (Cloud models)"),
        ("gemini", "Google Gemini (Fast & free cloud models)"),
    ]
    provider_idx = select_menu(provider_options, "Choose default provider:")
    provider = provider_options[provider_idx][0]
    manager.set("general.provider", provider)

    if provider == "ollama":
        from commitgen.providers.ollama_provider import OllamaProvider

        console.print("[cyan]Checking Ollama status...[/cyan]")
        host = "http://localhost:11434"

        # Check if Ollama is running
        try:
            client = ollama.Client(host=host)
            client.list()
            is_running = True
        except Exception:
            is_running = False

        if is_running:
            models = OllamaProvider.get_installed_models(host)
            if models:
                ollama_options = [(m, m) for m in models]
                model_idx = select_menu(ollama_options, "Select Ollama model:")
                model = ollama_options[model_idx][0]
            else:
                if Confirm.ask(
                    "Ollama is running but no models found. Download base model (llama3.2:1b)?",
                    default=True,
                ):
                    console.print("[cyan]Downloading llama3.2:1b (this may take a while)...[/cyan]")
                    import subprocess

                    try:
                        subprocess.run(["ollama", "pull", "llama3.2:1b"], check=True)
                        console.print("[green]Model downloaded![/green]")
                        model = "llama3.2:1b"
                    except (subprocess.CalledProcessError, FileNotFoundError):
                        console.print("[yellow]CLI pull failed, trying API...[/yellow]")
                        if OllamaProvider.pull_model("llama3.2:1b", host):
                            console.print("[green]Model downloaded![/green]")
                            model = "llama3.2:1b"
                        else:
                            console.print("[red]Download failed.[/red]")
                            model = Prompt.ask("Enter model name manually", default="llama3.2:1b")
                else:
                    model = Prompt.ask("Enter model name manually", default="llama3.2:1b")
        else:
            console.print("[yellow]Ollama service not detected on localhost:11434[/yellow]")

            import shutil

            if shutil.which("ollama"):
                console.print("Ollama is installed but not running.")
                if Confirm.ask("Start Ollama service now?", default=True):
                    import subprocess

                    console.print("Please start 'ollama serve' in another terminal.")
            else:
                console.print("[red]Ollama is NOT installed.[/red]")
                console.print(
                    "Please install Ollama from [link=https://ollama.ai]https://ollama.ai[/link]"
                )

            model = Prompt.ask(
                "Enter model name to use once Ollama is running", default="llama3.2:1b"
            )

        manager.set("ollama.model", model)

    elif provider == "openrouter":
        key = Prompt.ask(
            "OpenRouter API Key (press Enter to skip if using environment variable)",
            password=True,
            default="",
        )
        if key:
            manager.set("openrouter.api_key", key)

        mode_options = [
            ("1", "Auto Free Router (routes dynamically to available free models - Recommended)"),
            ("2", "Select a specific Free Model"),
            ("3", "Select a specific Paid Model"),
            ("4", "Enter model ID manually"),
        ]
        mode_idx = select_menu(mode_options, "Select OpenRouter Model Mode:")
        mode = mode_options[mode_idx][0]

        if mode == "1":
            model = "openrouter/free"
            console.print("[green]Selected auto free routing ('openrouter/free').[/green]")
        elif mode in ("2", "3"):
            console.print("[cyan]Fetching models from OpenRouter...[/cyan]")
            from commitgen.providers.openrouter_provider import OpenRouterProvider

            models_list = OpenRouterProvider.get_available_models()

            if not models_list:
                console.print(
                    "[red]Failed to fetch models from OpenRouter API. Falling back to manual entry.[/red]"
                )
                model = Prompt.ask("Enter model ID manually", default="openrouter/free")
            else:
                is_free_target = mode == "2"
                filtered_models = [m for m in models_list if m[2] == is_free_target]

                if not filtered_models:
                    console.print(
                        f"[yellow]No {'free' if is_free_target else 'paid'} models found. Enter ID manually.[/yellow]"
                    )
                    model = Prompt.ask("Enter model ID", default="openrouter/free")
                else:
                    limit = 40
                    model_options = [(m[0], f"{m[1]} ({m[0]})") for m in filtered_models[:limit]]
                    sel_idx = select_menu(
                        model_options, f"Select a {'Free' if is_free_target else 'Paid'} Model:"
                    )
                    model = model_options[sel_idx][0]
                    console.print(f"[green]Selected: {model}[/green]")
        else:
            model = Prompt.ask("Enter model ID manually", default="openrouter/free")

        manager.set("openrouter.model", model)

    elif provider == "gemini":
        key = Prompt.ask(
            "Google Gemini API Key (press Enter to skip if using environment variable)",
            password=True,
            default="",
        )
        if key:
            manager.set("gemini.api_key", key)

        model = Prompt.ask("Enter Gemini model", default="gemini-1.5-flash")
        manager.set("gemini.model", model)

    console.print("[green]Configuration saved![/green]")


@main.command()
def install_hook() -> None:
    """Install git prepare-commit-msg hook"""
    try:
        handler = GitHandler()
        if not handler.repo:
            console.print("[bold red]Error: Not in a valid git repository.[/bold red]")
            return

        git_dir = Path(handler.repo.git_dir)
        hooks_dir = git_dir / "hooks"
        hooks_dir.mkdir(exist_ok=True)
        hook_file = hooks_dir / "prepare-commit-msg"

        # Point to the generic commitgen command
        hook_content = """#!/bin/sh
# CommitGen prepare-commit-msg hook
# Automatically generated by commitgen install-hook

COMMIT_MSG_FILE="$1"
COMMIT_SOURCE="$2"

# Only generate message if commit source is empty (regular commit) or 'template'
if [ -z "$COMMIT_SOURCE" ] || [ "$COMMIT_SOURCE" = "template" ]; then
    commitgen commit --hook "$COMMIT_MSG_FILE" --hook-source "$COMMIT_SOURCE"
fi
"""

        if hook_file.exists():
            if not Confirm.ask("prepare-commit-msg hook already exists. Overwrite it?"):
                console.print("[yellow]Installation aborted.[/yellow]")
                return

        hook_file.write_text(hook_content, encoding="utf-8")

        # Make the hook executable
        current_mode = hook_file.stat().st_mode
        hook_file.chmod(current_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        console.print("[bold green]✓ prepare-commit-msg hook installed successfully![/bold green]")

    except Exception as e:
        console.print(f"[bold red]Error installing hook:[/bold red] {e}")


@main.command()
@click.option(
    "--from-ref",
    type=str,
    help="Starting git reference (tag, commit, branch). Auto-detects latest tag if omitted.",
)
@click.option("--to-ref", type=str, default="HEAD", help="Ending git reference (defaults to HEAD).")
@click.option("--output", type=click.Path(), help="Save generated changelog to a markdown file.")
@click.option("--provider", type=str, help="Override default AI provider.")
def changelog(from_ref: str | None, to_ref: str, output: str | None, provider: str | None) -> None:
    """Generate a markdown changelog from git history"""
    try:
        handler = GitHandler()
        if not handler.repo:
            console.print("[bold red]Error: Not in a valid git repository.[/bold red]")
            return

        # Auto-detect latest tag if from_ref is not specified
        start_ref = from_ref
        if not start_ref:
            start_ref = handler.get_latest_tag()
            if start_ref:
                console.print(f"[cyan]Auto-detected latest tag: [bold]{start_ref}[/bold][/cyan]")
            else:
                console.print("[cyan]No git tags found. Fetching the last 50 commits...[/cyan]")

        # Fetch commits
        commits = handler.get_commits_between(start_ref, to_ref)
        if not commits:
            console.print("[yellow]No commits found in the specified range.[/yellow]")
            return

        console.print(f"[cyan]Fetched {len(commits)} commits. Generating changelog...[/cyan]")

        # Generate changelog using LLM
        from commitgen.core.message_generator import MessageGenerator

        config_manager = ConfigManager()
        generator = MessageGenerator(config_manager)

        changelog_content = generator.generate_changelog(commits, provider_override=provider)

        # Output to terminal or file
        if output:
            out_path = Path(output)
            out_path.write_text(changelog_content, encoding="utf-8")
            console.print(f"[bold green]✓ Changelog successfully written to {output}![/bold green]")
        else:
            console.print("\n[bold green]--- Generated Changelog ---[/bold green]")
            console.print(changelog_content)
            console.print("[bold green]---------------------------[/bold green]")

    except Exception as e:
        console.print(f"[bold red]Error generating changelog:[/bold red] {e}")


if __name__ == "__main__":
    main()
