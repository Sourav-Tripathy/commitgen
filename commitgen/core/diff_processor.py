from __future__ import annotations

import re

import tiktoken


class DiffProcessor:
    def __init__(self, max_tokens_per_chunk: int = 1000):
        self.max_tokens_per_chunk = max_tokens_per_chunk
        try:
            self.encoding = tiktoken.get_encoding("cl100k_base")  # GPT tokenizer
        except ValueError:
            self.encoding = tiktoken.get_encoding("gpt2")  # Fallback

        # Patterns for filtering (using re.search)
        self.generated_patterns = [
            r"\.min\.js$",
            r"\.min\.css$",
            r"(^|/)package-lock\.json$",
            r"(^|/)yarn\.lock$",
            r"(^|/)poetry\.lock$",
            r"(^|/)Pipfile\.lock$",
            r"(^|/).*-lock\.json$",
            r"\.bundle\.js$",
            r"(^|/)dist/",
            r"(^|/)build/",
            r"\.generated\.",
            r"(^|/)__pycache__/",
        ]

    def filter_diff(self, diff: str, files: list[tuple[str, str]]) -> str:
        """
        Filter out generated files, lock files from diff
        Args:
            diff: Full git diff
            files: List of (filename, change_type)
        Returns:
            Filtered diff
        """
        if not diff:
            return ""

        # Basic string based filtering for now based on file list
        # We need to construct a new diff string excluding filtered files.
        # This is tricky because diff string is one big blob.
        # Smarter way: iterate over hunks.

        # But wait, GitPython gives diff objects.
        # However, the input here is a string `diff`.

        # A simple approach: split by `diff --git a/`
        chunks = diff.split("diff --git a/")
        filtered_chunks = []

        for chunk in chunks:
            if not chunk.strip():
                continue

            # Re-add prefix stripped by split
            full_chunk = f"diff --git a/{chunk}"

            # Extract filename from first line
            # format: path/to/file b/path/to/file
            first_line = chunk.split("\n")[0]
            filename = first_line.split(" b/")[0]

            # Check against patterns
            should_exclude = False
            for pattern in self.generated_patterns:
                if re.search(pattern, filename):
                    should_exclude = True
                    break

            if not should_exclude:
                filtered_chunks.append(full_chunk)

        return "".join(filtered_chunks)

    def extract_file_diffs(self, diff: str) -> dict[str, str]:
        """
        Extract individual file diffs from combined diff
        Returns: Dict mapping filename -> file diff
        """
        chunks = diff.split("diff --git a/")
        file_diffs = {}

        for chunk in chunks:
            if not chunk.strip():
                continue

            full_chunk = f"diff --git a/{chunk}"
            first_line = chunk.split("\n")[0]
            try:
                filename = first_line.split(" b/")[0]
                file_diffs[filename] = full_chunk
            except IndexError:
                continue

        return file_diffs

    def _split_file_diff_by_hunks(self, file_diff: str) -> list[str]:
        """
        Split a single file diff into smaller chunks by grouping its hunks,
        each prefixed with the original file header.
        """
        lines = file_diff.split("\n")
        header_lines = []
        hunks = []
        current_hunk: list[str] = []

        for line in lines:
            if line.startswith("@@"):
                if current_hunk:
                    hunks.append("\n".join(current_hunk))
                current_hunk = [line]
            elif current_hunk:
                current_hunk.append(line)
            else:
                header_lines.append(line)

        if current_hunk:
            hunks.append("\n".join(current_hunk))

        header = "\n".join(header_lines) + "\n"
        header_tokens = self.estimate_tokens(header)

        file_chunks = []
        current_group: list[str] = []
        current_group_tokens = header_tokens

        for hunk in hunks:
            hunk_tokens = self.estimate_tokens(hunk)
            # If a single hunk + header is already too large, make it its own chunk
            if header_tokens + hunk_tokens > self.max_tokens_per_chunk:
                if current_group:
                    file_chunks.append(header + "\n".join(current_group))
                    current_group = []
                    current_group_tokens = header_tokens
                file_chunks.append(header + hunk)
            else:
                # Check if adding this hunk exceeds context
                if current_group_tokens + hunk_tokens > self.max_tokens_per_chunk:
                    file_chunks.append(header + "\n".join(current_group))
                    current_group = [hunk]
                    current_group_tokens = header_tokens + hunk_tokens
                else:
                    current_group.append(hunk)
                    current_group_tokens += hunk_tokens

        if current_group:
            file_chunks.append(header + "\n".join(current_group))

        return file_chunks

    def chunk_diff(self, diff: str) -> list[str]:
        """
        Split diff into chunks that fit in small model context
        Intelligently splits by file, then by hunk if needed

        Args:
            diff: Filtered git diff
        Returns:
            List of diff chunks
        """
        file_diffs = self.extract_file_diffs(diff)
        chunks = []
        current_chunk: list[str] = []
        current_tokens = 0

        for file_diff in file_diffs.values():
            file_tokens = self.estimate_tokens(file_diff)

            if file_tokens > self.max_tokens_per_chunk:
                # File too large - split by hunks!
                if current_chunk:
                    chunks.append("\n".join(current_chunk))
                    current_chunk = []
                    current_tokens = 0

                hunk_chunks = self._split_file_diff_by_hunks(file_diff)
                chunks.extend(hunk_chunks)
            else:
                # File fits
                if current_tokens + file_tokens > self.max_tokens_per_chunk:
                    # Current chunk full - start new one
                    chunks.append("\n".join(current_chunk))
                    current_chunk = [file_diff]
                    current_tokens = file_tokens
                else:
                    current_chunk.append(file_diff)
                    current_tokens += file_tokens

        if current_chunk:
            chunks.append("\n".join(current_chunk))

        return chunks

    def summarize_changes(self, files: list[tuple[str, str]]) -> str:
        """
        Create high-level summary of changes

        Example output:
        - Added: 3 files (authentication.py, user_model.py, test_auth.py)
        - Modified: 2 files (config.py, README.md)
        - Deleted: 1 file (legacy_auth.py)
        """
        added = []
        modified = []
        deleted = []
        renamed = []

        for f, change_type in files:
            if change_type == "A":
                added.append(f)
            elif change_type == "M":
                modified.append(f)
            elif change_type == "D":
                deleted.append(f)
            elif change_type == "R":
                renamed.append(f)

        summary = []
        if added:
            summary.append(
                f"- Added: {len(added)} files ({', '.join(added[:3])}{'...' if len(added) > 3 else ''})"
            )
        if modified:
            summary.append(
                f"- Modified: {len(modified)} files ({', '.join(modified[:3])}{'...' if len(modified) > 3 else ''})"
            )
        if deleted:
            summary.append(
                f"- Deleted: {len(deleted)} files ({', '.join(deleted[:3])}{'...' if len(deleted) > 3 else ''})"
            )
        if renamed:
            summary.append(
                f"- Renamed: {len(renamed)} files ({', '.join(renamed[:3])}{'...' if len(renamed) > 3 else ''})"
            )

        return "\n".join(summary)

    def estimate_tokens(self, text: str) -> int:
        """Estimate token count for text"""
        return len(self.encoding.encode(text))
