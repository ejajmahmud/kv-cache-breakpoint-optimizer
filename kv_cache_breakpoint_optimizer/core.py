"""Core prompt segment mutability analysis and exact DP breakpoint placement."""
import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Sequence, Tuple


class BreakpointError(ValueError):
    """Raised when segments or cache breakpoint config are invalid."""


class Mutability(str, Enum):
    """Expected mutation frequency of a prompt segment across turns."""

    STATIC = "static"
    SESSION = "session"
    EPHEMERAL = "ephemeral"


DEFAULT_VOLATILITY: Dict[Mutability, float] = {
    Mutability.STATIC: 0.0,
    Mutability.SESSION: 0.05,
    Mutability.EPHEMERAL: 0.95,
}


@dataclass(frozen=True)
class PromptSegment:
    """Ordered segment inside a structured LLM prompt."""

    segment_id: str
    name: str
    content: str
    token_count: Optional[int] = None
    byte_len: Optional[int] = None
    mutability: Mutability = Mutability.SESSION
    expected_reuses: float = 5.0
    volatility: Optional[float] = None

    def resolved_tokens(self) -> int:
        if self.token_count is not None:
            if self.token_count < 0:
                raise BreakpointError(f"Negative token_count on {self.segment_id}")
            return self.token_count
        stripped = self.content.strip()
        return max(1, math.ceil(len(stripped) / 4.0)) if stripped else 0

    def resolved_bytes(self) -> int:
        if self.byte_len is not None:
            if self.byte_len < 0:
                raise BreakpointError(f"Negative byte_len on {self.segment_id}")
            return self.byte_len
        return len(self.content.encode("utf-8"))

    def resolved_volatility(self) -> float:
        vol = self.volatility if self.volatility is not None else DEFAULT_VOLATILITY[self.mutability]
        if not (0.0 <= vol <= 1.0):
            raise BreakpointError(f"volatility must be in [0.0, 1.0] on {self.segment_id}")
        return vol


@dataclass(frozen=True)
class BreakpointConfig:
    """Provider prompt-caching economics and breakpoint limits."""

    max_breakpoints: int = 4
    min_cache_tokens: int = 1024
    cache_write_multiplier: float = 1.25
    cache_read_multiplier: float = 0.10


@dataclass(frozen=True)
class SegmentReport:
    """Per-segment breakpoint annotation and prefix stability metadata."""

    segment_id: str
    tokens: int
    byte_len: int
    cumulative_tokens: int
    effective_prefix_reuses: float
    has_breakpoint: bool


@dataclass(frozen=True)
class BreakpointPlan:
    """Optimal cache-control breakpoint placement plan."""

    breakpoint_indices: Tuple[int, ...]
    breakpoint_segment_ids: Tuple[str, ...]
    segment_reports: Tuple[SegmentReport, ...]
    total_tokens: int
    cached_tokens: int
    cached_bytes: int
    uncached_tokens: int
    net_token_savings: float
    net_cost_savings_ratio: float


def _validate_config(cfg: BreakpointConfig) -> None:
    if cfg.max_breakpoints < 1:
        raise BreakpointError("max_breakpoints must be >= 1.")
    if cfg.min_cache_tokens < 1:
        raise BreakpointError("min_cache_tokens must be >= 1.")
    if cfg.cache_write_multiplier < 1.0 or not (0.0 <= cfg.cache_read_multiplier <= 1.0):
        raise BreakpointError("Invalid cache read/write cost multipliers.")


def optimize_breakpoints(
    segments: Sequence[PromptSegment],
    config: Optional[BreakpointConfig] = None,
) -> BreakpointPlan:
    """Place up to max_breakpoints cache markers maximizing expected net token savings."""
    cfg = config or BreakpointConfig()
    _validate_config(cfg)

    if not segments:
        return BreakpointPlan((), (), (), 0, 0, 0, 0, 0.0, 0.0)

    seen_ids = set()
    tokens: List[int] = []
    byte_lens: List[int] = []
    cum_tokens: List[int] = []
    cum_bytes: List[int] = []
    eff_reuses: List[float] = []

    running_tok = 0
    running_bytes = 0
    prefix_stability = 1.0
    min_reuse = float("inf")

    for seg in segments:
        if seg.segment_id in seen_ids:
            raise BreakpointError(f"Duplicate segment_id: {seg.segment_id}")
        seen_ids.add(seg.segment_id)
        if seg.expected_reuses < 0:
            raise BreakpointError(f"Negative expected_reuses on {seg.segment_id}")

        tok = seg.resolved_tokens()
        blen = seg.resolved_bytes()
        vol = seg.resolved_volatility()

        running_tok += tok
        running_bytes += blen
        prefix_stability *= (1.0 - vol)
        min_reuse = min(min_reuse, seg.expected_reuses)

        tokens.append(tok)
        byte_lens.append(blen)
        cum_tokens.append(running_tok)
        cum_bytes.append(running_bytes)
        eff_reuses.append(min_reuse * prefix_stability)

    n = len(segments)
    read_gain = 1.0 - cfg.cache_read_multiplier
    write_overhead = cfg.cache_write_multiplier - 1.0

    def block_savings(prev_idx: int, cur_idx: int) -> float:
        prev_tok = cum_tokens[prev_idx] if prev_idx >= 0 else 0
        delta = cum_tokens[cur_idx] - prev_tok
        if delta <= 0 or cum_tokens[cur_idx] < cfg.min_cache_tokens:
            return -1.0
        return delta * (eff_reuses[cur_idx] * read_gain - write_overhead)

    # DP over k in 1..max_breakpoints and last breakpoint index i in 0..n-1
    max_k = min(cfg.max_breakpoints, n)
    best_total = 0.0
    best_chain: Tuple[int, ...] = ()

    dp: List[List[Tuple[float, Tuple[int, ...]]]] = [
        [(-1.0, ()) for _ in range(n)] for _ in range(max_k + 1)
    ]

    for i in range(n):
        sav = block_savings(-1, i)
        if sav > 0.0:
            dp[1][i] = (sav, (i,))
            if sav > best_total:
                best_total = sav
                best_chain = (i,)

    for k in range(2, max_k + 1):
        for i in range(k - 1, n):
            best_val = -1.0
            best_path: Tuple[int, ...] = ()
            for p in range(k - 2, i):
                prev_val, prev_path = dp[k - 1][p]
                if prev_val <= 0.0:
                    continue
                inc = block_savings(p, i)
                if inc <= 0.0:
                    continue
                cand = prev_val + inc
                if cand > best_val:
                    best_val = cand
                    best_path = prev_path + (i,)
            if best_val > 0.0:
                dp[k][i] = (best_val, best_path)
                if best_val > best_total:
                    best_total = best_val
                    best_chain = best_path

    bp_set = set(best_chain)
    last_bp = best_chain[-1] if best_chain else -1
    cached_toks = cum_tokens[last_bp] if last_bp >= 0 else 0
    cached_bytes = cum_bytes[last_bp] if last_bp >= 0 else 0
    uncached_toks = running_tok - cached_toks

    # Baseline uncached token-calls over weighted horizon
    baseline_tok_calls = sum(
        tokens[i] * (1.0 + eff_reuses[i]) for i in range(n)
    )
    savings_ratio = (best_total / baseline_tok_calls) if baseline_tok_calls > 0 else 0.0

    reports = tuple(
        SegmentReport(
            segment_id=segments[i].segment_id,
            tokens=tokens[i],
            byte_len=byte_lens[i],
            cumulative_tokens=cum_tokens[i],
            effective_prefix_reuses=round(eff_reuses[i], 4),
            has_breakpoint=(i in bp_set),
        )
        for i in range(n)
    )

    return BreakpointPlan(
        breakpoint_indices=best_chain,
        breakpoint_segment_ids=tuple(segments[i].segment_id for i in best_chain),
        segment_reports=reports,
        total_tokens=running_tok,
        cached_tokens=cached_toks,
        cached_bytes=cached_bytes,
        uncached_tokens=uncached_toks,
        net_token_savings=round(best_total, 4),
        net_cost_savings_ratio=round(savings_ratio, 4),
    )
