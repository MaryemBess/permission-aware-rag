"""Model price table and cost estimate.

Prices are USD per 1M tokens on the paid standard tier (Google's public
pricing pages, checked 2026-12-16). On the FREE tier the real cost is 0:
these numbers show what the same traffic would cost at scale.
"""

from __future__ import annotations

# model -> (input USD / 1M tokens, output USD / 1M tokens)
PRICES_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash": (1.50, 9.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
}


def estimate_cost(model: str | None, input_tokens: int | None, output_tokens: int | None) -> float:
    """Estimated USD cost of one call (0 if unknown model or no tokens)."""
    if model not in PRICES_PER_1M:
        return 0.0
    p_in, p_out = PRICES_PER_1M[model]
    return ((input_tokens or 0) * p_in + (output_tokens or 0) * p_out) / 1_000_000
