"""Number formatting for the reported tables and figure labels.

Values are stored with six decimals; for reporting they are rounded once, half away from zero, so that exact ties
(differences of comparison counts such as 0.125) are rounded as in the paper.
"""
from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal


def rnd(x: float, n: int) -> float:
    """Round half away from zero to n decimals (after removing floating-point noise below 1e-6)."""
    return float(Decimal(repr(round(float(x), 6))).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))


def fmt(x: float, n: int = 2) -> str:
    return f"{rnd(x, n):.{n}f}"


def signed(x: float, n: int = 2) -> str:
    """'+0.12' / '−0.12' with a typographic minus."""
    return ("−" if rnd(x, n) < 0 else "+") + fmt(abs(x), n)


def pvalue(p: float) -> str:
    """Two-sided p: '< 0.001', three decimals below 0.1, two decimals otherwise."""
    return "p < 0.001" if p < 0.001 else f"p = {fmt(p, 3)}" if p < 0.1 else f"p = {fmt(p, 2)}"
