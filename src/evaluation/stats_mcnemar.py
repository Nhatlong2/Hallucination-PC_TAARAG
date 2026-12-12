"""Statistical significance (McNemar's test) and Bootstrap 95% CI (EVALUATION_PLAN.md §1)."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict


class McNemarResult(BaseModel):
    """Result of continuity-corrected McNemar's test comparing two models on the same N items."""

    model_config = ConfigDict(extra="forbid")

    statistic: float
    p_value: float
    n01: int
    n10: int
    n00: int
    n11: int
    total: int
    significant_at_0_05: bool

    def as_tuple(self) -> tuple[float, float, int, int]:
        """Return canonical ``(statistic, p_value, n01, n10)`` tuple."""
        return (self.statistic, self.p_value, self.n01, self.n10)

    def __iter__(self) -> Iterator[float | int]:  # type: ignore[override]
        yield self.statistic
        yield self.p_value
        yield self.n01
        yield self.n10


class BootstrapCIResult(BaseModel):
    """Deterministic percentile Bootstrap confidence interval for accuracy."""

    model_config = ConfigDict(extra="forbid")

    mean: float
    ci_low: float
    ci_high: float
    confidence_level: float
    n_boot: int
    seed: int


def mcnemar_test(
    correct_a: Sequence[bool | int],
    correct_b: Sequence[bool | int],
) -> McNemarResult:
    """Run Edwards continuity-corrected McNemar's test on paired correctness arrays.

    Counts discordant pairs:
      - ``n01``: Model A wrong, Model B correct
      - ``n10``: Model A correct, Model B wrong
    """
    if len(correct_a) != len(correct_b):
        raise ValueError("correct_a and correct_b must have equal length")
    if not correct_a:
        raise ValueError("Cannot run McNemar's test on empty inputs")

    n00 = 0
    n01 = 0
    n10 = 0
    n11 = 0
    for a_raw, b_raw in zip(correct_a, correct_b, strict=True):
        a_ok = bool(a_raw)
        b_ok = bool(b_raw)
        if a_ok and b_ok:
            n11 += 1
        elif (not a_ok) and (not b_ok):
            n00 += 1
        elif (not a_ok) and b_ok:
            n01 += 1
        else:
            n10 += 1

    discordant = n01 + n10
    if discordant == 0:
        statistic = 0.0
        p_value = 1.0
    else:
        corrected_diff = max(0.0, abs(n01 - n10) - 1.0)
        statistic = (corrected_diff * corrected_diff) / discordant
        # Exact two-sided chi-square(df=1) survival function: erfc(sqrt(x / 2))
        p_value = math.erfc(math.sqrt(statistic / 2.0))

    return McNemarResult(
        statistic=statistic,
        p_value=p_value,
        n01=n01,
        n10=n10,
        n00=n00,
        n11=n11,
        total=len(correct_a),
        significant_at_0_05=p_value < 0.05,
    )


def bootstrap_accuracy_ci(
    correct: Sequence[bool | int],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    confidence_level: float = 0.95,
) -> BootstrapCIResult:
    """Compute a deterministic percentile Bootstrap confidence interval for accuracy."""
    if not correct:
        raise ValueError("Cannot compute bootstrap CI on empty correctness sequence")
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie strictly in (0, 1)")

    arr = np.asarray([1.0 if bool(x) else 0.0 for x in correct], dtype=float)
    n_samples = arr.shape[0]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n_samples, size=(n_boot, n_samples))
    boot_means = arr[indices].mean(axis=1)

    alpha = 1.0 - confidence_level
    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = (float(x) for x in np.percentile(boot_means, [low_pct, high_pct]))

    return BootstrapCIResult(
        mean=float(np.mean(arr)),
        ci_low=ci_low,
        ci_high=ci_high,
        confidence_level=confidence_level,
        n_boot=n_boot,
        seed=seed,
    )
