from __future__ import annotations

import git
from git import Repo


class GitHandler:
    def __init__(self, repo_path: str | None = None):
        """Initialize with repository path (defaults to current directory)"""
        self.repo_path = repo_path or "."
        self.repo: Repo | None = None
        try:
            self.repo = Repo(self.repo_path, search_parent_directories=True)
        except git.exc.InvalidGitRepositoryError:
            print(f"Error: {self.repo_path} is not a valid git repository.")
            # Handle nicely later or let it crash if critical
            self.repo = None

    def has_staged_changes(self) -> bool:
        """Check if there are staged changes"""
        if not self.repo:
            return False
        try:
            # Check for staged changes against HEAD
            # diff(HEAD) checks differences between index and HEAD (staged changes)
            return len(self.repo.index.diff("HEAD")) > 0
        except git.exc.BadName:
            # If HEAD doesn't exist (e.g. initial commit)
            # Check if there are any files in the index
            # git ls-files --cached
            try:
                # If ls-files has output, we have staged files
                return bool(self.repo.git.ls_files(cached=True))
            except Exception:
                return False
        except Exception:
            # Fallback to checking dirty status of index specifically
            try:
                return self.repo.is_dirty(index=True, working_tree=False)
            except Exception:
                return False

    def get_staged_diff(self) -> str:
        """
        Get diff of staged changes
        Returns: Full diff string
        """
        if not self.repo:
            return ""
        try:
            # Diff index against HEAD (staged vs HEAD)
            diff = self.repo.git.diff("--cached", "--unified=3")
            return str(diff)
        except git.exc.GitCommandError:
            # Maybe initial commit
            try:
                # Diff against empty tree for initial commit
                diff = self.repo.git.diff("--cached", "--unified=3", git.NULL_TREE)
                return str(diff)
            except Exception:
                return ""

    def get_staged_files(self) -> list[tuple[str, str]]:
        """
        Get list of staged files with their change type
        Returns: List of (filename, change_type) tuples
        change_type: A=Added, M=Modified, D=Deleted, R=Renamed
        """
        if not self.repo:
            return []
        files = []
        try:
            # Use diff against HEAD
            diffs = self.repo.index.diff("HEAD")
            if not diffs:  # Maybe initial commit
                diffs = self.repo.index.diff(git.NULL_TREE)

            for d in diffs:
                change_type = str(d.change_type) if d.change_type else ""
                filename = str(d.a_path if change_type == "D" else d.b_path)
                files.append((filename, change_type))
        except Exception:
            # Fallback if HEAD doesn't exist
            try:
                diffs = self.repo.index.diff(git.NULL_TREE)
                for d in diffs:
                    change_type = str(d.change_type) if d.change_type else ""
                    filename = str(d.a_path if change_type == "D" else d.b_path)
                    files.append((filename, change_type))
            except Exception:
                pass
        return files

    def get_branch_name(self) -> str:
        """Get current branch name"""
        if not self.repo:
            return ""
        try:
            return str(self.repo.active_branch.name)
        except TypeError:
            return "DETACHED_HEAD"

    def get_last_commit_message(self) -> str:
        """Get the last commit message"""
        if not self.repo:
            return ""
        try:
            msg = self.repo.head.commit.message
            if isinstance(msg, bytes):
                return msg.decode("utf-8").strip()
            return str(msg).strip()
        except Exception:
            return ""

    def get_last_commit_diff(self) -> str:
        """Get diff of the last commit (HEAD~1 vs HEAD)"""
        if not self.repo:
            return ""
        try:
            diff = self.repo.git.diff("HEAD~1", "HEAD", "--unified=3")
            return str(diff)
        except Exception:
            return ""

    def get_last_commit_files(self) -> list[tuple[str, str]]:
        """Get list of files changed in the last commit"""
        if not self.repo:
            return []
        files = []
        try:
            diffs = self.repo.commit("HEAD~1").diff("HEAD")
            for d in diffs:
                change_type = str(d.change_type) if d.change_type else ""
                filename = str(d.a_path if change_type == "D" else d.b_path)
                files.append((filename, change_type))
        except Exception:
            pass
        return files

    def get_latest_tag(self) -> str | None:
        """Get the name of the latest tag in the repository"""
        if not self.repo:
            return None
        try:
            tags = sorted(self.repo.tags, key=lambda t: t.commit.committed_date)
            if tags:
                return str(tags[-1].name)
            return None
        except Exception:
            return None

    def get_commits_between(self, from_ref: str | None, to_ref: str = "HEAD") -> list[str]:
        """Get list of commit messages between two references"""
        if not self.repo:
            return []
        try:
            if from_ref:
                commits = list(self.repo.iter_commits(f"{from_ref}..{to_ref}"))
            else:
                commits = list(self.repo.iter_commits(to_ref, max_count=50))
            return [str(c.message).strip() for c in commits if c.message]
        except Exception:
            return []

    def commit_with_message(self, message: str) -> bool:
        """Execute git commit with message"""
        if not self.repo:
            return False
        try:
            self.repo.index.commit(message)
            return True
        except Exception as e:
            print(f"Commit failed: {e}")
            return False

    def amend_commit(self, message: str) -> bool:
        """Amend the last commit with new message"""
        if not self.repo:
            return False
        try:
            self.repo.git.commit("--amend", "-m", message)
            return True
        except Exception as e:
            print(f"Amend failed: {e}")
            return False
