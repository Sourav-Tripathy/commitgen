import pytest
from git import Repo
from commitgen.core.git_handler import GitHandler


def test_git_handler_no_repo(tmp_path):
    # Test GitHandler with a non-git directory
    handler = GitHandler(str(tmp_path))
    assert handler.repo is None
    assert not handler.has_staged_changes()
    assert handler.get_staged_diff() == ""
    assert handler.get_staged_files() == []


def test_git_handler_with_repo(tmp_path):
    # Initialize a git repo in tmp_path
    repo = Repo.init(tmp_path)

    # Set up config for the git repo so we can commit
    with repo.config_writer() as cw:
        cw.set_value("user", "name", "Test User")
        cw.set_value("user", "email", "test@example.com")

    handler = GitHandler(str(tmp_path))
    assert handler.repo is not None
    assert not handler.has_staged_changes()

    # Create a file and commit it
    file_path = tmp_path / "test.txt"
    file_path.write_text("hello", encoding="utf-8")

    # Stage the file
    repo.index.add(["test.txt"])
    assert handler.has_staged_changes()

    staged_files = handler.get_staged_files()
    assert len(staged_files) == 1
    assert staged_files[0][0] == "test.txt"

    diff = handler.get_staged_diff()
    assert "test.txt" in diff


def test_git_handler_changelog_helpers(tmp_path):
    repo = Repo.init(tmp_path)

    with repo.config_writer() as cw:
        cw.set_value("user", "name", "Test User")
        cw.set_value("user", "email", "test@example.com")

    handler = GitHandler(str(tmp_path))

    # Create first commit
    file_path = tmp_path / "test.txt"
    file_path.write_text("v1", encoding="utf-8")
    repo.index.add(["test.txt"])
    repo.index.commit("feat: initial commit")

    # Create tag v1.0.0
    repo.create_tag("v1.0.0")

    # Create second commit
    file_path.write_text("v2", encoding="utf-8")
    repo.index.add(["test.txt"])
    repo.index.commit("fix: update file to v2")

    # Verify latest tag detection
    assert handler.get_latest_tag() == "v1.0.0"

    # Verify commits between tag and HEAD
    commits = handler.get_commits_between("v1.0.0", "HEAD")
    assert len(commits) == 1
    assert "fix: update file to v2" in commits[0]
