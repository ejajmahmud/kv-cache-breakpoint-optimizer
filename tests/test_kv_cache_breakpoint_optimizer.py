"""Unit tests for kv_cache_breakpoint_optimizer."""
import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

from kv_cache_breakpoint_optimizer import (
    BreakpointConfig,
    BreakpointError,
    Mutability,
    PromptSegment,
    optimize_breakpoints,
)
from kv_cache_breakpoint_optimizer.cli import main


class TestKvCacheBreakpointOptimizer(unittest.TestCase):
    def test_skips_ephemeral_tail_and_respects_min_token_threshold(self) -> None:
        segs = [
            PromptSegment("small", "Tiny Prefix", "abc", token_count=400, mutability=Mutability.STATIC, expected_reuses=10),
            PromptSegment("tools", "Tool Schema", "def", token_count=900, mutability=Mutability.STATIC, expected_reuses=10),
            PromptSegment("volatile", "User Input", "hi", token_count=500, mutability=Mutability.EPHEMERAL, expected_reuses=0),
        ]
        plan = optimize_breakpoints(segs, BreakpointConfig(max_breakpoints=4, min_cache_tokens=1024))
        self.assertEqual(plan.breakpoint_segment_ids, ("tools",))
        self.assertEqual(plan.cached_tokens, 1300)
        self.assertGreater(plan.net_token_savings, 0.0)

    def test_respects_max_breakpoints_cap(self) -> None:
        segs = [
            PromptSegment(f"s{i}", f"Seg {i}", "x" * 4096, token_count=1100, mutability=Mutability.STATIC, expected_reuses=10 - i)
            for i in range(6)
        ]
        plan = optimize_breakpoints(segs, BreakpointConfig(max_breakpoints=2, min_cache_tokens=1024))
        self.assertLessEqual(len(plan.breakpoint_indices), 2)
        self.assertGreater(plan.cached_tokens, 0)

    def test_empty_and_validation_errors(self) -> None:
        empty = optimize_breakpoints([])
        self.assertEqual(empty.cached_tokens, 0)

        with self.assertRaises(BreakpointError):
            optimize_breakpoints([], BreakpointConfig(max_breakpoints=0))

        with self.assertRaises(BreakpointError):
            optimize_breakpoints([
                PromptSegment("dup", "A", "a", token_count=100),
                PromptSegment("dup", "B", "b", token_count=100),
            ])

    def test_cli_demo_and_error(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            rc = main(["--demo", "--max-breakpoints", "4"])
        self.assertEqual(rc, 0)
        data = json.loads(out.getvalue())
        self.assertEqual(data["status"], "ok")
        self.assertNotIn("chat-turn", data["breakpoint_segment_ids"])

        err = io.StringIO()
        with redirect_stderr(err):
            rc_err = main(["--min-tokens", "0"])
        self.assertEqual(rc_err, 1)
