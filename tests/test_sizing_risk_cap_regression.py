"""Regression test: sizing leverage-aware tidak pernah melanggar cap risiko.

Skenario insiden 2026-12-14: equity 1.000, niat risiko 1%, leverage 5,
conf_mult 0,75 -> rumus lama meminta risiko 37,5 USDT (ditolak cap 20).
Rumus baru harus meminta <= cap policy 2% untuk semua parameter.
"""
import math
import random


def _size_stake(equity, risk_pct, sl_pct, lev_raw, mult=1.0,
                cost_buffer=0.10, policy_pct=0.02, min_stake=1.0):
    lev = max(1.0, float(math.ceil(lev_raw)))
    effective = equity * risk_pct * (1.0 - cost_buffer)
    final = effective / (sl_pct * lev) * mult
    max_by_risk = equity * policy_pct * 0.90 / (sl_pct * lev)
    if final > max_by_risk:
        final = max_by_risk
    if final < min_stake and min_stake > max_by_risk:
        return 0.0, lev
    return max(min_stake, final), lev


def _gateway_risk(stake_margin, lev, sl_pct):
    return stake_margin * lev * sl_pct


def test_incident_scenario_within_cap():
    for sl in (0.01, 0.015, 0.03, 0.05):
        stake, lev = _size_stake(1000, 0.01, sl, 5.0, mult=0.75)
        assert _gateway_risk(stake, lev, sl) <= 20.0
        assert _gateway_risk(stake, lev, sl) <= 10.0


def test_max_multipliers_within_cap():
    stake, lev = _size_stake(1000, 0.01, 0.02, 5.0, mult=1.25)
    assert _gateway_risk(stake, lev, 0.02) <= 18.0


def test_fractional_leverage_rounded_up():
    stake, lev = _size_stake(1000, 0.01, 0.02, 2.5, mult=1.0)
    assert lev == 3.0
    assert _gateway_risk(stake, 3.0, 0.02) <= 10.0


def test_tiny_equity_below_minimum_skips():
    stake, _ = _size_stake(20, 0.01, 0.03, 5.0, mult=1.0, min_stake=5.0)
    assert stake == 0.0


def test_property_risk_never_exceeds_policy():
    rng = random.Random(42)
    for _ in range(2000):
        eq = rng.uniform(50, 50000)
        sl = rng.uniform(0.005, 0.08)
        lev_raw = rng.uniform(1, 5)
        mult = rng.uniform(0.1, 1.6)
        stake, lev = _size_stake(eq, 0.01, sl, lev_raw, mult=mult)
        if stake > 0:
            assert _gateway_risk(stake, lev, sl) <= eq * 0.02 + 1e-9
