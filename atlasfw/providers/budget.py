"""Spend ceiling for metered providers.

A metered provider refuses to send anything until a human has set a ceiling,
in dollars (estimated) or in calls. There is no default that spends money on
the operator's behalf: an unconfigured budget is not "unlimited", it is
"nothing authorised". Local endpoints (Ollama, LM Studio, vLLM on this
machine) are never metered and never consult the budget.

The dollar figure is an ESTIMATE from list prices. It exists to stop a runaway
loop, not to reconcile an invoice. A model this table does not know is priced
at a deliberately high fallback, because guessing low on an unknown model is
the error that costs money.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .base import ProviderError


class BudgetExceeded(ProviderError):
    """Spending is not authorised, or the ceiling has been reached. A hard stop."""


# USD per million tokens, (input, output). Anthropic first-party list prices,
# from the Anthropic API reference cached 2026-11-03.
ANTHROPIC_PRICES_USD: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.0, 40.0),
    "claude-mythos-5-2": (8.0, 40.0),
    "claude-fable-5-1": (10.0, 50.0),
    "claude-mythos-5-1": (10.0, 50.0),
    "claude-fable-5": (10.0, 50.0),
    "claude-opus-5-5": (4.0, 20.0),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-opus-4-6": (5.0, 25.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    # Haiku 5.5 is $0.50/$2.50 above 100K prompt tokens; the higher tier is
    # used so the estimate errs high.
    "claude-haiku-5-5": (0.50, 2.50),
    "claude-haiku-4-5": (1.0, 5.0),
}

# Above every listed price, on purpose.
FALLBACK_PRICE_USD: tuple[float, float] = (15.0, 75.0)


@dataclass
class Budget:
    """Ceiling for one process. Share one instance across every provider in it."""

    max_usd: float | None = None
    max_calls: int | None = None
    prices: dict[str, tuple[float, float]] | None = None
    spent_usd: float = 0.0
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    unpriced_models: set[str] = field(default_factory=set)

    @property
    def configured(self) -> bool:
        """True only when a human supplied a ceiling. Zero is a ceiling."""
        return self.max_usd is not None or self.max_calls is not None

    def price_of(self, model: str) -> tuple[float, float]:
        """(input, output) USD per million tokens for `model`."""
        for table in (self.prices or {}, ANTHROPIC_PRICES_USD):
            if model in table:
                return tuple(table[model])  # type: ignore[return-value]
        # Routers prefix the vendor ("anthropic/claude-opus-5-5"); try the bare id.
        bare = model.rsplit("/", 1)[-1]
        for table in (self.prices or {}, ANTHROPIC_PRICES_USD):
            if bare in table:
                return tuple(table[bare])  # type: ignore[return-value]
        self.unpriced_models.add(model)
        return FALLBACK_PRICE_USD

    def cost_of(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        rate_in, rate_out = self.price_of(model)
        return prompt_tokens / 1e6 * rate_in + completion_tokens / 1e6 * rate_out

    def check(self) -> None:
        """Raise unless another metered request is authorised. Call BEFORE sending,
        so the ceiling is never overshot by a whole call."""
        if not self.configured:
            raise BudgetExceeded(
                "no spend ceiling is set for this metered provider. Set one "
                "explicitly (--max-usd / --max-calls, or budget: in the config); "
                "there is no default that spends money on your behalf. Local "
                "endpoints need no ceiling."
            )
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise BudgetExceeded(
                f"call ceiling reached: {self.calls} of {self.max_calls} calls "
                f"(estimated spend ${self.spent_usd:.4f})"
            )
        if self.max_usd is not None and self.spent_usd >= self.max_usd:
            raise BudgetExceeded(
                f"spend ceiling reached: ${self.spent_usd:.4f} estimated over "
                f"{self.calls} calls (ceiling ${self.max_usd:.2f})"
            )

    def record(self, model: str, prompt_tokens: int, completion_tokens: int) -> float:
        cost = self.cost_of(model, prompt_tokens, completion_tokens)
        self.spent_usd += cost
        self.calls += 1
        self.prompt_tokens += int(prompt_tokens)
        self.completion_tokens += int(completion_tokens)
        return cost

    def summary(self) -> dict[str, Any]:
        return {
            "configured": self.configured,
            "max_usd": self.max_usd,
            "max_calls": self.max_calls,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "estimated_usd": round(self.spent_usd, 6),
            "unpriced_models": sorted(self.unpriced_models),
            "note": "estimate from list prices; unknown models priced at a high fallback",
        }
