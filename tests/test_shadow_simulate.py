"""Unit test logika simulasi shadow (candle sintetis untuk menguji
pipeline, bukan pengalaman trading). Memastikan: TP/SL, pesimistis
saat keduanya tersentuh, biaya mengurangi PnL, status open."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "shadow_evaluator",
    Path(__file__).resolve().parents[1] / "scripts" / "shadow_evaluator.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

INTENT = {"side": "buy", "amount": 1.0, "price": 100.0, "stop_loss": 98.0}


def candles(*rows):
    return [{"open": o, "high": h, "low": l, "close": c} for o, h, l, c in rows]


def test_take_profit_2r():
    r = mod.simulate(INTENT, candles((100, 101, 99.5, 100.5),
                                     (100.5, 104.5, 100, 104)), "original")
    assert r["status"] == "closed" and r["exit_reason"] == "take_profit"
    assert 1.8 < r["r_multiple"] < 2.0  # biaya mengurangi dari 2R


def test_stop_loss_pessimistic_when_both_touched():
    r = mod.simulate(INTENT, candles((100, 105, 97, 100)), "original")
    assert r["exit_reason"] == "stop_loss"
    assert r["r_multiple"] < -1.0  # -1R dikurangi biaya


def test_open_when_data_insufficient():
    r = mod.simulate(INTENT, candles((100, 100.5, 99.5, 100.2)), "original")
    assert r["status"] == "open"


def test_short_side():
    intent = {"side": "sell", "amount": 1.0, "price": 100.0, "stop_loss": 102.0}
    r = mod.simulate(intent, candles((100, 100.5, 95.5, 96)), "original")
    assert r["exit_reason"] == "take_profit" and r["pnl_usdt"] > 0
