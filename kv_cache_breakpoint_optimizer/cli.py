"""CLI entrypoint for kv-cache-breakpoint-optimizer."""
import argparse
import json
import sys
from typing import List, Optional

from .core import BreakpointConfig, BreakpointError, Mutability, PromptSegment, optimize_breakpoints


def _demo_segments() -> List[PromptSegment]:
    return [
        PromptSegment("sys-rules", "System Prompt", "S" * 4800, token_count=1200, mutability=Mutability.STATIC, expected_reuses=15),
        PromptSegment("tool-defs", "Tool Schemas", "T" * 5600, token_count=1400, mutability=Mutability.STATIC, expected_reuses=12),
        PromptSegment("rag-docs", "Retrieved Docs", "R" * 4400, token_count=1100, mutability=Mutability.SESSION, expected_reuses=4),
        PromptSegment("chat-turn", "Current User Turn", "Fix cache bug now", token_count=180, mutability=Mutability.EPHEMERAL, expected_reuses=0),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="kv-cache-breakpoint-optimizer",
        description="Optimize prompt cache-control breakpoint placement under min-token constraints.",
    )
    parser.add_argument("--max-breakpoints", type=int, default=4, help="Maximum cache breakpoints")
    parser.add_argument("--min-tokens", type=int, default=1024, help="Minimum prefix tokens to cache")
    parser.add_argument("--demo", action="store_true", help="Run built-in segment optimization demo")
    args = parser.parse_args(argv)

    try:
        plan = optimize_breakpoints(
            _demo_segments(),
            BreakpointConfig(max_breakpoints=args.max_breakpoints, min_cache_tokens=args.min_tokens),
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "breakpoint_segment_ids": list(plan.breakpoint_segment_ids),
                    "cached_tokens": plan.cached_tokens,
                    "cached_bytes": plan.cached_bytes,
                    "uncached_tokens": plan.uncached_tokens,
                    "net_token_savings": plan.net_token_savings,
                    "net_cost_savings_ratio": plan.net_cost_savings_ratio,
                },
                indent=2,
            )
        )
        return 0
    except BreakpointError as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
