import pytest
import os
from commitgen.core.diff_processor import DiffProcessor


class TestDiffProcessor:
    @pytest.fixture
    def processor(self):
        return DiffProcessor(max_tokens_per_chunk=1000)

    def test_filter_lock_files(self, processor):
        """Test that lock files are filtered out"""
        files = [
            ("src/main.py", "M"),
            ("package-lock.json", "M"),
            ("poetry.lock", "M"),
            ("README.md", "M"),
        ]

        # Mock diff with these files
        diff = """diff --git a/src/main.py b/src/main.py
+++ changed
diff --git a/package-lock.json b/package-lock.json
+++ lock file changes"""

        filtered = processor.filter_diff(diff, files)

        assert "package-lock.json" not in filtered
        assert "src/main.py" in filtered

    def test_summarize_changes(self, processor):
        """Test change summary generation"""
        files = [("src/auth.py", "A"), ("src/config.py", "M"), ("old_file.py", "D")]

        summary = processor.summarize_changes(files)

        assert "Added: 1 files" in summary
        assert "Modified: 1 files" in summary
        assert "Deleted: 1 files" in summary

    def test_chunk_large_diff(self, processor):
        """Test that large diffs are chunked by hunks properly"""
        # Set max_tokens_per_chunk to a small number to force chunking
        processor.max_tokens_per_chunk = 20

        # A file diff with multiple hunks
        diff = (
            "diff --git a/file.py b/file.py\n"
            "--- a/file.py\n"
            "+++ b/file.py\n"
            "@@ -1,3 +1,4 @@\n"
            " line1\n"
            "+line2\n"
            " line3\n"
            "@@ -10,3 +10,4 @@\n"
            " line10\n"
            "+line11\n"
            " line12\n"
        )

        chunks = processor.chunk_diff(diff)

        # It should split into two chunks (one per hunk), each with the header prefix
        assert len(chunks) == 2
        assert "diff --git a/file.py" in chunks[0]
        assert "line2" in chunks[0]
        assert "diff --git a/file.py" in chunks[1]
        assert "line11" in chunks[1]
