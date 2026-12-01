"""Unit tests for scripts.autopilot.context_budget (B3-17 / B3-22)."""

from __future__ import annotations

from scripts.autopilot.context_budget import chars_for_tokens, truncate_to_budget


class TestTruncateToBudget:
    def test_chars_for_tokens(self):
        assert chars_for_tokens(100) == 400
        assert chars_for_tokens(0) == 0

    def test_under_budget_unchanged(self):
        text = "line 1\nline 2\nline 3"
        assert truncate_to_budget(text, budget_tokens=100) == text

    def test_over_budget_preserves_lines_and_adds_marker(self):
        lines = [f"Line number {i}: " + "x" * 50 for i in range(100)]
        text = "\n".join(lines)
        out = truncate_to_budget(text, budget_tokens=100)  # 400 chars
        assert len(out) <= 450  # budget + marker tolerance
        assert "lines truncated to fit 100-token budget" in out
        assert out.startswith("Line number 0:")

    def test_empty_string_safe(self):
        assert truncate_to_budget("", budget_tokens=10) == ""
