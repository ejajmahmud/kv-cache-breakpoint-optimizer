"""KV Cache Breakpoint Optimizer: exact DP placement of prompt cache-control breakpoints."""
from .core import (
    BreakpointConfig,
    BreakpointError,
    BreakpointPlan,
    Mutability,
    PromptSegment,
    SegmentReport,
    optimize_breakpoints,
)

__version__ = "0.1.0"
__all__ = [
    "BreakpointConfig",
    "BreakpointError",
    "BreakpointPlan",
    "Mutability",
    "PromptSegment",
    "SegmentReport",
    "optimize_breakpoints",
]
