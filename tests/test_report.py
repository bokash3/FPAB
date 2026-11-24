import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpab import report as R  # noqa: E402


def test_ties_round_half_away_from_zero():
    assert R.fmt(0.125) == "0.13" and R.fmt(-0.125) == "-0.13"
    assert R.fmt(0.12499999999999734) == "0.13"          # an exact tie carrying floating-point noise
    assert R.signed(-0.12504783773440456) == "−0.13"
    assert R.fmt(0.1849) == "0.18" and R.fmt(0.1851) == "0.19"


def test_pvalue_format():
    assert R.pvalue(0.0004) == "p < 0.001"
    assert R.pvalue(0.0054) == "p = 0.005"
    assert R.pvalue(0.0998) == "p = 0.100"
    assert R.pvalue(0.2398) == "p = 0.24"
