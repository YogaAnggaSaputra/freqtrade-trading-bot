# =============================================================================
# AI TRADING PROFESSIONAL STRATEGY v2.4 (FULLY ENHANCED)
# Freqtrade Futures Strategy - Binance USDT-M Perpetual
# Based on: AI_TRADING_SKILL_v2.md + AI_TRADING_SKILL_v2_ADDENDUM.md
#
# CHANGELOG v2.2: Regime vectorized, confluence MTF, entry simplified, partial TP
# CHANGELOG v2.3: SL trail order fixed, confirm_trade_exit hook, volume fix, RSI short fix
#
# CHANGELOG v2.4 (feature additions):
# [NEW-CRITICAL] Real daily P&L circuit breaker via Trade persistence (bukan per-trade profit)
# [NEW-CRITICAL] Liquidation price check sebelum entry (SL harus sebelum likuidasi)
# [NEW-MAJOR]    BTC/USDT macro filter sebagai @informative (gate altcoin vs BTC arah)
# [NEW-MAJOR]    Freqtrade protections property (CooldownPeriod, StoplossGuard, MaxDrawdown)
# [NEW-MAJOR]    OBV slope + VWAP distance masuk confluence score (Kategori C & D)
# [NEW-MAJOR]    Max trade age timeout exit (24h flat trade = forced exit)
# [NEW-MINOR]    Fee-aware RR: 0.08% round-trip fee diperhitungkan sebelum entry
# [NEW-MINOR]    Real funding rate via exchange.fetch_funding_rate() (bukan ATR proxy)
# [NEW-MINOR]    Correlation guard: tolak entry jika pair terlalu mirip posisi open lain
# [NEW-MINOR]    CustomHyperOptLoss berbasis Calmar Ratio (lebih relevan untuk futures)
# =============================================================================

import logging
import os
import time
import json
from datetime import UTC, datetime, timezone
from typing import Any, Optional

import freqtrade.vendor.qtpylib.indicators as qtpylib
import numpy as np
import pandas as pd
import talib.abstract as ta
from freqtrade.optimize.hyperopt import IHyperOptLoss
from freqtrade.persistence import Trade, CustomDataWrapper
from freqtrade.strategy import DecimalParameter, IntParameter, IStrategy, informative, stoploss_from_absolute

# HYGIENE (no logic change): populate_indicators inserts ~100 columns one-by-one,
# which pandas reports as "DataFrame is highly fragmented" every analyze() call.
# The frame is de-fragmented at the end via dataframe.copy(); the warning is
# stderr/log spam only. Suppress exactly this warning, nothing else.
import warnings as _warnings
try:
    from pandas.errors import PerformanceWarning as _PandasPerformanceWarning
    _warnings.filterwarnings("ignore", category=_PandasPerformanceWarning)
except Exception:  # pragma: no cover - older pandas
    _warnings.filterwarnings("ignore", message=".*is highly fragmented.*")

from pandas import DataFrame
from shared.quant.position import position_health, exit_consensus
from shared.quant.allocation import exposure_multiplier
from shared.quant.correlation import pearson, average_correlation
from shared.quant.predictive import measured_move, liquidity_levels
from shared.quant.stochastic import hurst_exponent
from shared.engines.qlib_research import compute_kbar_factors
from shared.engines.hummingbot_microstructure import (
    MultiRegimeController,
    OrderBook as L2OrderBook,
    PositionExecutor,
    TripleBarrierConfig,
)
from shared.engines.finrl_rl import AdaptiveRLPolicy, load_verified_policy
from shared.engines.lean_framework import (
    MaximumSectorExposureRiskManagementModel,
    PortfolioState,
    PortfolioTarget,
    resolve_crypto_sector,
)
from shared.feedback_contract import FEATURE_CONTRACT, MODEL_FEATURE_NAMES

_rl_sizing_policy: AdaptiveRLPolicy | None = None
_rl_policy_checked_path: str | None = None
_multi_regime_controller = MultiRegimeController()

logger = logging.getLogger(__name__)

# Taker fee Binance Futures (VIP0) — dipakai untuk fee-aware RR
EXCHANGE_TAKER_FEE = 0.0005   # 0.05% per side → 0.10% round trip

# ── ML Integration (model-inference service) ─────────────────────────────────
# Helper sync untuk memanggil service ML dari hooks Freqtrade yang synchronous.
# Pakai asyncio.run() + timeout ketat + cache per-pair agar tidak memblokir
# proses setiap candle. Jika service down → fallback fail-open (strategi tetap
# berjalan dengan logika existing), dan kegagalan di-cache sebentar agar tidak
# spam HTTP retry di setiap candle.
MODEL_INFERENCE_URL = os.getenv("MODEL_INFERENCE_URL", "http://model-inference:8000")
_ml_cache: dict[tuple[str, str], dict] = {}       # key: (pair, kind) → {result, ts}
_ml_fail_cache: dict[tuple[str, str], float] = {} # key: (pair, kind) → epoch ts (backoff)
_ML_CACHE_MAX_ENTRIES = 500
_ML_CACHE_TTL_S = 55                              # sedikit di bawah 1x candle 5m
_ML_FAIL_BACKOFF_S = 300                          # 5 menit backoff jika service down
# Nonaktifkan ML call di backtest (service ML tidak berjalan, dan HTTP call
# hanya memperlambat). Set true via env untuk force-disable juga.
ML_DISABLED = os.getenv("ML_DISABLED", "false").lower() == "true"
PREDICTIVE_LAYER_ENABLED = os.getenv("PREDICTIVE_LAYER_ENABLED", "true").lower() == "true"


def _runmode(strategy) -> str:
    runmode = getattr(strategy, "config", {}).get("runmode", "")
    return str(getattr(runmode, "value", runmode)).lower()


def _is_offline_run(strategy) -> bool:
    return _runmode(strategy) in {
        "backtest", "hyperopt", "utility", "util_exchange", "util_no_exchange",
    }


def _ml_enabled(strategy) -> bool:
    return not ML_DISABLED and not _is_offline_run(strategy)


def _ml_cached(pair: str, kind: str, candle_ts: str | None = None) -> dict | None:
    """Ambil hasil ML dari cache jika masih fresh.

    Jika candle_ts diberikan, cache hanya valid untuk candle yang sama
    (satu inference per pair/side/candle 5m) dengan batas usia pengaman
    360 detik. Tanpa candle_ts, perilaku lama: TTL _ML_CACHE_TTL_S.
    """
    item = _ml_cache.get((pair, kind))
    if not item:
        return None
    age = time.time() - item["ts"]
    if candle_ts is not None:
        if item.get("candle_ts") != candle_ts or age > 360:
            return None
        return item["result"]
    if age > _ML_CACHE_TTL_S:
        return None
    return item["result"]


def _ml_call(url_path: str, payload: dict) -> dict | None:
    """Panggil endpoint ML via aiohttp dengan timeout ketat.

    Aman dipanggil dari dalam event loop yang sedang berjalan (live mode
    freqtrade memakai asyncio). Di backtest / saat service down → fail-open.
    """
    import asyncio

    import aiohttp

    async def _do():
        timeout = aiohttp.ClientTimeout(total=3)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(f"{MODEL_INFERENCE_URL}{url_path}", json=payload) as resp:
                if resp.status != 200:
                    return None
                return await resp.json()

    try:
        # Jika sudah ada running loop (live mode), jalankan via ensure_future.
        # Jika tidak (backtest/script), buat loop baru.
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(_do())
        else:
            # Live mode: running loop exists — run aiohttp in a worker thread
            # so we never touch the running loop (run_until_complete would
            # raise RuntimeError "event loop already running").
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, _do()).result(timeout=4)
    except Exception as e:  # noqa: BLE001
        logger.debug("[ML] call failed %s: %s", url_path, e)
        return None


def _prune_ml_caches(now_ts: float | None = None) -> None:
    """Keep ML caches bounded across rotating 40-500 dynamic universe pairs."""
    ref = time.time() if now_ts is None else now_ts
    if len(_ml_cache) > _ML_CACHE_MAX_ENTRIES:
        expired = [k for k, v in _ml_cache.items() if ref - v.get("ts", 0.0) > _ML_CACHE_TTL_S]
        for k in expired:
            _ml_cache.pop(k, None)
        while len(_ml_cache) > _ML_CACHE_MAX_ENTRIES:
            _ml_cache.pop(next(iter(_ml_cache)), None)
    if len(_ml_fail_cache) > _ML_CACHE_MAX_ENTRIES:
        expired_f = [k for k, ts in _ml_fail_cache.items() if ref - ts > _ML_FAIL_BACKOFF_S]
        for k in expired_f:
            _ml_fail_cache.pop(k, None)
        while len(_ml_fail_cache) > _ML_CACHE_MAX_ENTRIES:
            _ml_fail_cache.pop(next(iter(_ml_fail_cache)), None)


def _row_candle_timestamp(row) -> str:
    """Extract genuine candle ISO timestamp from Freqtrade `date` column (never integer RangeIndex)."""
    raw = row["date"] if "date" in row.index else row.name
    if raw is not None and not pd.isna(raw):
        if hasattr(raw, "isoformat"):
            return raw.isoformat()
        if not isinstance(raw, (int, np.integer)):
            try:
                return pd.Timestamp(raw).isoformat()
            except Exception:
                return str(raw)
    return datetime.now(UTC).isoformat()


def _fetch_ml_prediction(pair: str, dataframe: DataFrame, side: str, strategy: Any = None) -> dict | None:
    """Fetch ML probability + regime dari model-inference /predict.

    Cache per-pair. Fail-open: return None jika service down (logika
    strategi existing tetap berjalan). Nonaktif di backtest.
    """
    if strategy is not None and not _ml_enabled(strategy):
        return None

    req_side = "short" if str(side).lower() in ("short", "sell") else "long"
    cache_kind = f"predict:{req_side}"
    cache_key = (pair, cache_kind)
    # Cache per-candle: satu inference per pair/side/candle 5m, bukan
    # refresh tiap TTL 55 detik selama candle yang sama.
    try:
        candle_ts = _row_candle_timestamp(dataframe.iloc[-1]) if len(dataframe) else None
    except Exception:
        candle_ts = None
    cached = _ml_cached(pair, cache_kind, candle_ts=candle_ts)
    if cached is not None:
        return cached

    # Backoff jika baru saja gagal
    if time.time() - _ml_fail_cache.get(cache_key, 0) < _ML_FAIL_BACKOFF_S:
        return None

    try:
        candles = []
        for _, row in dataframe.tail(60).iterrows():
            candles.append({
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
                "timestamp": _row_candle_timestamp(row),
            })
        if len(candles) < 50:
            return None

        result = _ml_call("/predict", {
            "pair": pair,
            "timeframe": "5m",
            "candles": candles,
            "side": req_side,
            "strategy_version": "AITradingStrategy",
        })
        if not result:
            _ml_fail_cache[cache_key] = time.time()
            _prune_ml_caches()
            return None

        _ml_cache[cache_key] = {"result": result, "ts": time.time(), "candle_ts": candle_ts}
        _prune_ml_caches()
        return result
    except Exception as e:  # noqa: BLE001
        logger.debug("[ML] predict fetch error %s: %s", pair, e)
        _ml_fail_cache[cache_key] = time.time()
        _prune_ml_caches()
        return None


def _fetch_mae_mfe(pair: str, side: str, entry_price: float, dataframe: DataFrame, strategy: Any = None) -> dict | None:
    """Fetch MAE/MFE SL/TP rekomendasi dari model-inference.

    Fail-open: return None jika service down (pakai SL/TP ATR existing).
    Nonaktif di backtest.
    """
    if strategy is not None and not _ml_enabled(strategy):
        return None

    req_side = "BUY" if str(side).lower() in ("buy", "long") else "SELL"
    cache_kind = f"mae_mfe:{req_side}:{round(float(entry_price), 6)}"
    cache_key = (pair, cache_kind)
    cached = _ml_cached(pair, cache_kind)
    if cached is not None:
        return cached

    if time.time() - _ml_fail_cache.get(cache_key, 0) < _ML_FAIL_BACKOFF_S:
        return None

    try:
        candles = []
        for _, row in dataframe.tail(60).iterrows():
            candles.append({
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "volume": float(row["volume"]),
                "timestamp": _row_candle_timestamp(row),
            })
        if len(candles) < 50:
            return None

        result = _ml_call("/mae-mfe-predict", {
            "pair": pair,
            "side": req_side,
            "entry_price": float(entry_price),
            "candles": candles,
        })
        if not result:
            _ml_fail_cache[cache_key] = time.time()
            _prune_ml_caches()
            return None

        _ml_cache[cache_key] = {"result": result, "ts": time.time()}
        _prune_ml_caches()
        return result
    except Exception as e:  # noqa: BLE001
        logger.debug("[ML] mae_mfe fetch error %s: %s", pair, e)
        _ml_fail_cache[cache_key] = time.time()
        _prune_ml_caches()
        return None


_funding_cache: dict[str, tuple[float, float]] = {}
_FUNDING_CACHE_TTL_S = 180.0
_FUNDING_CACHE_MAX_SIZE = 500
MARKET_DATA_GW_URL = os.getenv("MARKET_DATA_GATEWAY_URL", "http://market-data-gateway:8000")


def _normalize_symbol_for_api(pair: str) -> str:
    raw = str(pair).upper().strip()
    if "/" in raw:
        base, rest = raw.split("/", 1)
        quote = rest.split(":", 1)[0] if ":" in rest else rest
        return (base + quote).replace(":", "")
    return raw.replace(":", "")


def _fetch_pair_funding_rate(pair: str, last_row: Any = None, strategy: Any = None) -> float | None:
    """Return latest 8h funding rate (decimal, e.g. 0.0001 = 0.01%) with TTL caching.

    Checks (1) dataframe column (backtest/archive), (2) TTL cache,
    (3) market-data-gateway /funding/{symbol}, (4) exchange.fetch_funding_rate(pair).
    """
    if last_row is not None:
        try:
            raw_col = last_row.get("funding_rate") if hasattr(last_row, "get") else None
            if raw_col is not None and not pd.isna(raw_col):
                val = float(raw_col)
                if np.isfinite(val):
                    return val
        except Exception:
            pass

    if strategy is not None and _is_offline_run(strategy):
        return None

    sym = _normalize_symbol_for_api(pair)
    now_ts = time.time()
    cached = _funding_cache.get(sym)
    if cached is not None and (now_ts - cached[1]) < _FUNDING_CACHE_TTL_S:
        return cached[0]

    rate: float | None = None
    try:
        req = urllib.request.Request(f"{MARKET_DATA_GW_URL}/funding/{sym}", method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:  # noqa: S310
            if resp.status == 200:
                payload = json.loads(resp.read().decode("utf-8"))
                raw_r = payload.get("funding_rate_8h")
                if raw_r is not None:
                    r_val = float(raw_r)
                    if np.isfinite(r_val):
                        rate = r_val
    except Exception:
        rate = None

    if rate is None and strategy is not None and getattr(strategy, "exchange", None):
        try:
            fd = strategy.exchange.fetch_funding_rate(pair)
            if fd and fd.get("fundingRate") is not None:
                r_val = float(fd["fundingRate"])
                if np.isfinite(r_val):
                    rate = r_val
        except Exception:
            rate = None

    if rate is not None:
        if len(_funding_cache) >= _FUNDING_CACHE_MAX_SIZE:
            oldest = sorted(_funding_cache.items(), key=lambda kv: kv[1][1])[: len(_funding_cache) - _FUNDING_CACHE_MAX_SIZE + 1]
            for k, _ in oldest:
                _funding_cache.pop(k, None)
        _funding_cache[sym] = (rate, now_ts)
    return rate


# =============================================================================
# [FIX-CRITICAL] MARKET REGIME DETECTOR — VECTORIZED (no lookahead bias)
# Output: pd.Series dengan nilai "TRENDING_BULL"/"TRENDING_BEAR"/"RANGING"/"CHOPPY"
# per baris, dihitung hanya dari data yang ada di atau sebelum baris tersebut.
# =============================================================================
def detect_regime_vectorized(df: DataFrame) -> pd.Series:
    """
    Vectorized regime detection — setiap baris dihitung dari data historis
    sampai baris itu saja. Tidak ada lookahead bias.
    """
    close = df["close"]
    high  = df["high"]
    low   = df["low"]

    ema50  = ta.EMA(close, 50)
    ema200 = ta.EMA(close, 200)
    adx    = ta.ADX(high, low, close, 14)
    atr    = ta.ATR(high, low, close, 14)

    # Rolling range check (choppy)
    rolling_high = high.rolling(20).max()
    rolling_low  = low.rolling(20).min()
    range_pct    = (rolling_high - rolling_low) / (rolling_low + 1e-10) * 100
    avg_atr_pct  = (atr / (close + 1e-10) * 100).rolling(20).mean()

    # Kondisi per baris
    is_trending_bull = (adx > 25) & (close > ema50) & (ema50 > ema200)
    is_trending_bear = (adx > 25) & (close < ema50) & (ema50 < ema200)
    is_choppy        = range_pct < (avg_atr_pct * 3)

    # Priority: trending > choppy > ranging
    regime = pd.Series("RANGING", index=df.index)
    regime = regime.where(~is_choppy,        "CHOPPY")
    regime = regime.where(~is_trending_bear, "TRENDING_BEAR")
    regime = regime.where(~is_trending_bull, "TRENDING_BULL")

    return regime


# =============================================================================
# [FIX-CRITICAL] CONFLUENCE SCORE — VECTORIZED, MTF-AWARE
# Menggunakan kolom _1d / _4h / _1h yang sudah di-inject oleh @informative.
# Output: pd.Series skor 0-100 per baris.
# =============================================================================
def calc_confluence_score(df: DataFrame, direction: str) -> pd.Series:
    """
    Score 0-100 berdasarkan 5 kategori (v2.4: tambah OBV + VWAP + BTC macro):
    A. Trend Proxy / HTF-like  (max 20) — D1 & 4H EMAs + BTC macro alignment
    B. HTF Technical             (max 30) — 4H EMA, structure, volume (4h)
    C. TTF Setup                 (max 25) — BB squeeze, OB/FVG, VWAP distance
    D. ETF Confirmation          (max 25) — candle, BOS, RSI/Stoch/MACD, OBV slope
    """
    s = pd.Series(0.0, index=df.index)
    close = df["close"]

    # ── Kategori A: Trend Proxy + BTC Macro (max 20) ──
    a = pd.Series(0.0, index=df.index)
    if "ema50_4h" in df.columns and "ema200_4h" in df.columns:
        if direction == "long":
            a += np.where(df["ema50_4h"] > df["ema200_4h"], 7, 0)
            a += np.where(close > df["ema50_4h"], 3, 0)
        else:
            a += np.where(df["ema50_4h"] < df["ema200_4h"], 7, 0)
            a += np.where(close < df["ema50_4h"], 3, 0)
    if "adx_4h" in df.columns:
        a += np.where(df["adx_4h"] > 20, 3, 0)
    # [NEW] BTC macro alignment — cegah entry altcoin melawan trend BTC
    if "btc_ema50_1h" in df.columns and "btc_rsi_1h" in df.columns:
        if direction == "long":
            # BTC harus bullish atau netral untuk long altcoin
            a += np.where(df["btc_ema50_1h"] > df["btc_ema50_1h"].shift(3), 4, 0)
            a += np.where(df["btc_rsi_1h"] > 45, 3, 0)
        else:
            # BTC harus bearish atau netral untuk short altcoin
            a += np.where(df["btc_ema50_1h"] < df["btc_ema50_1h"].shift(3), 4, 0)
            a += np.where(df["btc_rsi_1h"] < 55, 3, 0)
    s += a.clip(0, 20)

    # ── Kategori B: HTF Technical (max 30) ──
    b = pd.Series(0.0, index=df.index)
    if "ema50_4h" in df.columns and "ema200_4h" in df.columns:
        if direction == "long":
            b += np.where(close > df["ema50_4h"], 10, 0)
            b += np.where(df["ema50_4h"] > df["ema200_4h"], 5, 0)
        else:
            b += np.where(close < df["ema50_4h"], 10, 0)
            b += np.where(df["ema50_4h"] < df["ema200_4h"], 5, 0)
    if "rsi_4h" in df.columns:
        if direction == "long":
            b += np.where(df["rsi_4h"] > 50, 5, 0)
        else:
            b += np.where(df["rsi_4h"] < 50, 5, 0)
    # Gunakan volume_4h vs volume_ma20_4h (apple-to-apple HTF comparison)
    if "volume_ma20_4h" in df.columns:
        if "volume_4h" in df.columns:
            b += np.where(df["volume_4h"] > df["volume_ma20_4h"], 5, 0)
        elif "volume_ratio" in df.columns:
            b += np.where(df["volume_ratio"] > 1.2, 5, 0)  # Fallback: TTF spike
    if "adx_4h" in df.columns:
        b += np.where(df["adx_4h"] > 25, 5, 0)
    s += b.clip(0, 30)

    # ── Kategori C: TTF Setup + VWAP (max 25) ──
    c = pd.Series(0.0, index=df.index)
    if "bb_squeeze" in df.columns:
        c += np.where(df["bb_squeeze"] == 1, 8, 0)
    if direction == "long":
        if "bos_bull" in df.columns:
            c += np.where(df["bos_bull"] == 1, 6, 0)
        if all(x in df.columns for x in ["high", "low"]):
            fvg_bull = df["low"] > df["high"].shift(2)
            c += np.where(fvg_bull, 5, 0)
        # [NEW] VWAP sebagai dynamic support: harga di atas VWAP = bullish bias
        if "vwap" in df.columns:
            c += np.where(close > df["vwap"], 6, 0)
    else:
        if "bos_bear" in df.columns:
            c += np.where(df["bos_bear"] == 1, 6, 0)
        if all(x in df.columns for x in ["high", "low"]):
            fvg_bear = df["high"] < df["low"].shift(2)
            c += np.where(fvg_bear, 5, 0)
        # [NEW] VWAP sebagai dynamic resistance: harga di bawah VWAP = bearish bias
        if "vwap" in df.columns:
            c += np.where(close < df["vwap"], 6, 0)
    s += c.clip(0, 25)

    # ── Kategori D: ETF Confirmation + OBV Slope (max 25) ──
    d = pd.Series(0.0, index=df.index)
    if "rsi_14" in df.columns:
        if direction == "long":
            d += np.where(df["rsi_14"].between(45, 65), 4, 0)
        else:
            d += np.where(df["rsi_14"].between(55, 75), 4, 0)
    if "stoch_k" in df.columns and "stoch_d" in df.columns:
        if direction == "long":
            d += np.where(df["stoch_k"] > df["stoch_d"], 4, 0)
        else:
            d += np.where(df["stoch_k"] < df["stoch_d"], 4, 0)
    if "macd_hist" in df.columns:
        if direction == "long":
            d += np.where(df["macd_hist"] > 0, 4, 0)
        else:
            d += np.where(df["macd_hist"] < 0, 4, 0)
    if "engulfing" in df.columns:
        if direction == "long":
            d += np.where(df["engulfing"] > 0, 4, 0)
            d += np.where(df.get("hammer", pd.Series(0, index=df.index)) > 0, 2, 0)
        else:
            d += np.where(df["engulfing"] < 0, 4, 0)
            d += np.where(df.get("shooting_star", pd.Series(0, index=df.index)) < 0, 2, 0)
    if "volume_ratio" in df.columns:
        d += np.where(df["volume_ratio"] > 1.5, 2, 0)
    # [NEW] OBV slope: konfirmasi volume momentum searah dengan price
    if "obv_slope" in df.columns:
        if direction == "long":
            d += np.where(df["obv_slope"] > 0, 5, 0)   # OBV naik = akumulasi
        else:
            d += np.where(df["obv_slope"] < 0, 5, 0)   # OBV turun = distribusi
    s += d.clip(0, 25)

    return s.clip(0, 100)


# =============================================================================
# MAIN STRATEGY
# =============================================================================
class AITradingStrategy(IStrategy):
    """
    AI Trading Professional Strategy v2.4
    Freqtrade Futures — Binance USDT-M Perpetual

    v2.4 additions:
    - BTC macro filter (altcoin entry aligned to BTC direction)
    - Real daily P&L circuit breaker (Trade persistence query)
    - Liquidation price check (SL must precede liq price)
    - Freqtrade protections (CooldownPeriod, StoplossGuard, MaxDrawdown)
    - OBV slope + VWAP in confluence score
    - Max trade age timeout (24h flat = exit)
    - Fee-aware RR (0.08% round-trip included)
    - Real funding rate via exchange API
    - Correlation guard (max 2 correlated open positions)
    - CustomHyperOptLoss: Calmar Ratio
    """

    INTERFACE_VERSION = 3
    strategy_name    = "AITradingStrategy"
    timeframe        = "5m"
    can_short        = True

    # ── Risk parameters (aktif dipakai) ──
    # [FIX] Ganti risk_per_trade tiered menjadi satu nilai yang direferensikan
    # custom_stake_amount akan override ini, tapi nilai ini dipakai sebagai baseline
    risk_pct_default = 0.01        # 1% default risk per trade

    # [FIX] min_rrr sekarang dipakai di confirm_trade_entry untuk validasi
    # Skala scalping: RR 1.2+ cukup (TP1 = 1R, runner = 3R)
    # [ENTRY-TIGHTEN] 0.3 → 0.8: entry RR rendah = EV negatif setelah fee.
    # Setup yang lolos harus punya potensi minimal 0.8R per 1R risiko.
    # [ENTRY-TIGHTEN-2] 0.8 → 1.0 (2026-09-03): gate 1.3 reject SEMUA sinyal
    # mikro (fee-adjusted RR selalu <1.3 karena fee 0.08% + struktur swing jauh).
    # 1.0 = minimal RR realistis utk stake $1 micro-account; kualitas disaring
    # lagi oleh confluence + SL cap + liq check di gate berikutnya.
    min_rrr = 1.0                  # Minimum Risk:Reward sebelum entry

    min_confluence_score = 60      # [ENTRY-TIGHTEN] 50 → 60: sinyal lemah di-block
    max_daily_drawdown   = 0.10    # 10% hard stop harian untuk micro-account
    max_consecutive_losses_global = 3  # cooldown entry setelah 3 loss beruntun
    _consecutive_loss_flag = 0
    # ponytail: hard stop 10%; upgrade ke persistent risk service saat multi-instance.
    sl_atr_multiplier    = 1.5     # ATR multiplier untuk SL
    # [RISK-CAP] Batas atas implied SL saat entry. Kalau struktur swing terlalu
    # jauh dari entry (implied SL > cap), setup tidak cocok untuk ukuran akun →
    # tolak di gate, JANGAN buka posisi lalu pasang SL lebar. Sumber risiko
    # (struktur lebar) diblokir sebelum jadi posisi terbuka. 3% price × 5x = 15%
    # (naik dari 10% ke 15% — gate 2% reject terlalu banyak setup valid utk
    # akun mikro $1 @5x; trade EDGE & MUBARAK dengan struktur swing 2-3% layak
    # masuk dengan sizing lebih konservatif di risk-pct, bukan di-block).
    max_entry_sl_pct     = 0.03

    # Partial TP levels (R-multiple) — dipakai di adjust_trade_position
    # [FIX 2026-08-28] Turunkan dari 5R/10R/20R → 1.5R/2.5R/4R
    # Data 149 trade: Mean 1.16R, Median 1.00R, Max 5.00R
    # Hanya 0.7% trade capai ≥5R, 7.9% capai ≥2R, 73.6% capai ≥1R
    # TP statis terlalu tinggi = jarang tercapai → stoploss_exit mendominasi
    tp1_rrr       = 1.5     # TP1 di 1.5R (realistis: 73.6% trade capai ≥1R)
    tp2_rrr       = 2.5     # TP2 di 2.5R (realistis: 7.9% trade capai ≥2R)
    tp3_rrr       = 4.0     # TP3 di 4.0R (max observed 5R, buffer 4R cukup)
    tp1_close_pct = 0.40    # Close 40% di TP1
    tp2_close_pct = 0.35    # Close 35% di TP2 (sisanya runner ke TP3)

    # Built-in trailing_stop dimatikan karena dikelola penuh oleh custom_stoploss.
    trailing_stop                       = False
    trailing_stop_positive              = 0.004
    trailing_stop_positive_offset       = 0.006
    trailing_only_offset_is_reached     = True

    startup_candle_count: int = 250

    # [ROI-SAFETY-NET] HANYA key "0" statis = single source of truth dgn config
    # generated di services/freqtrade-runtime/main.py ({"0":0.50}). ROI cuma
    # safety-net darurat (profit >50% margin); exit utama = custom_stoploss L1-4
    # trailing + custom_exit. Decay bertahap DIHAPUS: dulu {"0":0.05,...} bikin
    # jual full di +5% sebelum trailing sempat ngejar tren (kasus MUBARAK).
    minimal_roi = {"0": 0.50}
    # Safe hard-floor exchange stoploss (-15% leveraged = -3% price @ 5x, safely inside liquidation)
    stoploss    = -0.15
    use_custom_stoploss = True
    position_adjustment_enable = True
    process_only_new_candles = False

    order_types = {
        "entry":                         "limit",
        "exit":                          "limit",
        "emergency_exit":                "market",
        "force_exit":                    "market",
        "force_entry":                   "market",
        "stoploss":                      "market",
        # Hard exchange-side STOP_MARKET di server Binance menggunakan mark price
        # (tahan VPS crash/disconnect dan anti wick-hunt).
        "stoploss_on_exchange":          True,
        "stoploss_on_exchange_interval": 60,
        "stoploss_price_type":           "mark",
    }

    # ── Hyperopt parameters ──
    adx_threshold        = IntParameter(20, 35, default=25, space="buy", optimize=True)
    volume_spike_factor  = DecimalParameter(1.2, 2.0, default=1.5, space="buy", optimize=True)
    min_conf_long        = IntParameter(40, 85, default=60, space="buy", optimize=True)
    min_conf_short       = IntParameter(40, 85, default=65, space="sell", optimize=True)

    # Max trade hold time (jam) sebelum flat trade di-force exit
    # Skala scalping: trade yang tidak bergerak 3 jam sudah tidak produktif.
    max_trade_age_hours  = 3

    # Korelasi: max pair open dengan "kelompok" BTC/ETH/altcoin besar
    max_correlated_open  = 2

    def __init__(self, config: dict) -> None:
        super().__init__(config)
        # Per-instance mutable state (never shared across backtest/strategy instances)
        self.consecutive_losses: dict = {}
        self.partial_tp_done: dict = {}
        self._position_executors: dict = {}
        self._pending_imbalance: dict = {}
        self._counted_closed_trades: set[int] = set()

    def _record_closed_trade_streak(self, pair: str, trade_id: Any, profit_val: float) -> None:
        """Update per-pair consecutive-loss counter exactly once per closed trade."""
        tid = None
        if trade_id is not None:
            try:
                tid = int(trade_id)
            except (TypeError, ValueError):
                tid = None
        counted = getattr(self, "_counted_closed_trades", None)
        if counted is None:
            counted = set()
            self._counted_closed_trades = counted
        if tid is not None:
            if tid in counted:
                return
            if len(counted) >= 500:
                counted.clear()
            counted.add(tid)

        if profit_val < 0:
            self.consecutive_losses[pair] = self.consecutive_losses.get(pair, 0) + 1
            if self.consecutive_losses[pair] >= 3:
                logger.critical(
                    f"[{pair}] AUTO-PAUSE: {self.consecutive_losses[pair]} consecutive losses"
                )
        else:
            self.consecutive_losses[pair] = 0

    def _cleanup_trade_state(self, trade_id: Any) -> None:
        """Release per-trade runtime state once a position is fully closed."""
        if trade_id in self.partial_tp_done:
            del self.partial_tp_done[trade_id]
        exec_map = getattr(self, "_position_executors", None)
        if isinstance(exec_map, dict):
            exec_map.pop(str(trade_id), None)

    # =========================================================================
    # [NEW] FREQTRADE PROTECTIONS — Safety net bawaan Freqtrade
    # =========================================================================
    @property
    def protections(self):
        return [
            {
                # Cooldown 5 candle setelah setiap trade (kurangi overtrading)
                "method": "CooldownPeriod",
                "stop_duration_candles": 5,
            },
            {
                # Pause pair jika 3 SL dalam 60 candle terakhir
                "method": "StoplossGuard",
                "lookback_period_candles": 60,
                "trade_limit": 3,
                "stop_duration_candles": 60,
                "only_per_pair": True,
            },
            {
                # Global pause jika drawdown > 5% dari 5 trade terakhir
                "method": "MaxDrawdown",
                "lookback_period_candles": 48,
                "trade_limit": 5,
                "max_allowed_drawdown": 0.05,
                "stop_duration_candles": 30,
            },
        ]

    # =========================================================================
    # INFORMATIVE INDICATORS (MTF — @informative decorator)
    # 1d REMOVED — macro bias pakai 4h saja (utk speed analysis <75s).
    # =========================================================================

    @informative("4h")
    def populate_indicators_4h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema50"]       = ta.EMA(dataframe["close"], 50)
        dataframe["ema200"]      = ta.EMA(dataframe["close"], 200)
        dataframe["rsi"]         = ta.RSI(dataframe["close"], 14)
        macd, sig, hist          = ta.MACD(dataframe["close"])
        dataframe["macd_hist"]   = hist
        dataframe["adx"]         = ta.ADX(dataframe["high"], dataframe["low"], dataframe["close"], 14)
        dataframe["atr"]         = ta.ATR(dataframe["high"], dataframe["low"], dataframe["close"], 14)
        dataframe["volume_ma20"] = dataframe["volume"].rolling(20).mean()
        bb_u, bb_m, bb_l         = ta.BBANDS(dataframe["close"], timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        dataframe["bb_width"]    = (bb_u - bb_l) / (bb_m + 1e-10)
        return dataframe

    @informative("1h")
    def populate_indicators_1h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema50"]       = ta.EMA(dataframe["close"], 50)
        dataframe["rsi"]         = ta.RSI(dataframe["close"], 14)
        dataframe["adx"]         = ta.ADX(dataframe["high"], dataframe["low"], dataframe["close"], 14)
        dataframe["atr"]         = ta.ATR(dataframe["high"], dataframe["low"], dataframe["close"], 14)
        dataframe["vwap"]        = qtpylib.rolling_vwap(dataframe)
        dataframe["stoch_k"], dataframe["stoch_d"] = ta.STOCH(
            dataframe["high"], dataframe["low"], dataframe["close"]
        )
        dataframe["volume_ma20"] = dataframe["volume"].rolling(20).mean()
        dataframe["obv"]         = ta.OBV(dataframe["close"], dataframe["volume"])
        # Gate 3c: hitung Hurst di TF 1h ASLI sebelum di-forward-fill ke 5m
        # (menghindari 11/12 return bernilai 0 pada 5m ffill yang membuat H jatuh ~0.32).
        returns_1h = dataframe["close"].pct_change()
        dataframe["hurst"] = (
            returns_1h.rolling(64, min_periods=32)
            .apply(lambda x: hurst_exponent(x.dropna().tolist()), raw=False)
            .fillna(0.5)
        )
        return dataframe

    @informative("15m")
    def populate_indicators_15m(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema13"]       = ta.EMA(dataframe["close"], 13)
        dataframe["ema34"]       = ta.EMA(dataframe["close"], 34)
        dataframe["rsi"]         = ta.RSI(dataframe["close"], 14)
        macd, sig, hist          = ta.MACD(dataframe["close"])
        dataframe["macd_hist"]   = hist
        dataframe["atr"]         = ta.ATR(dataframe["high"], dataframe["low"], dataframe["close"], 14)
        dataframe["volume_ma20"] = dataframe["volume"].rolling(20).mean()
        dataframe["adx"]         = ta.ADX(dataframe["high"], dataframe["low"], dataframe["close"], 14)
        return dataframe

    # [NEW] BTC macro filter — inject kolom btc_{column}_1h ke semua pair
    # fmt="btc_{column}_{timeframe}" → ema50 jadi btc_ema50_1h, rsi jadi btc_rsi_1h
    # Hanya BTC/USDT:USDT yang perlu; altcoin lain memakai kolom ini sebagai macro gate.
    @informative("1h", "BTC/USDT:USDT", fmt="btc_{column}_{timeframe}")
    def populate_indicators_btc_1h(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["ema50"] = ta.EMA(dataframe["close"], 50)
        dataframe["ema200"]= ta.EMA(dataframe["close"], 200)
        dataframe["rsi"]   = ta.RSI(dataframe["close"], 14)
        dataframe["adx"]   = ta.ADX(dataframe["high"], dataframe["low"], dataframe["close"], 14)
        return dataframe

    # =========================================================================
    # POPULATE INDICATORS (5m)
    # =========================================================================
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:

        close = dataframe["close"]
        high  = dataframe["high"]
        low   = dataframe["low"]
        open_ = dataframe["open"]
        vol   = dataframe["volume"]

        # ── Trend ──
        for p in [8, 13, 21, 34, 50, 89, 144, 200]:
            dataframe[f"ema{p}"] = ta.EMA(close, p)
        for p in [20, 50, 200]:
            dataframe[f"sma{p}"] = ta.SMA(close, p)

        # VWAP
        dataframe["vwap"] = qtpylib.rolling_vwap(dataframe)

        # Ichimoku
        hi9  = high.rolling(9).max();  lo9  = low.rolling(9).min()
        hi26 = high.rolling(26).max(); lo26 = low.rolling(26).min()
        hi52 = high.rolling(52).max(); lo52 = low.rolling(52).min()
        dataframe["ichi_conv"]    = (hi9  + lo9)  / 2
        dataframe["ichi_base"]    = (hi26 + lo26) / 2
        dataframe["ichi_cloud_a"] = (dataframe["ichi_conv"] + dataframe["ichi_base"]) / 2
        dataframe["ichi_cloud_b"] = (hi52 + lo52) / 2

        # SuperTrend (simplified)
        atr7 = ta.ATR(high, low, close, 7)
        hl2  = (high + low) / 2
        dataframe["st_upper"] = hl2 + 3 * atr7
        dataframe["st_lower"] = hl2 - 3 * atr7

        # ── Momentum ──
        dataframe["rsi_14"]   = ta.RSI(close, 14)
        dataframe["rsi_7"]    = ta.RSI(close, 7)
        dataframe["rsi_21"]   = ta.RSI(close, 21)
        dataframe["rsi_slope"]= dataframe["rsi_14"].diff(3)

        macd, sig, hist = ta.MACD(close, 12, 26, 9)
        dataframe["macd"]        = macd
        dataframe["macd_signal"] = sig
        dataframe["macd_hist"]   = hist

        macd_f, sig_f, hist_f = ta.MACD(close, 5, 13, 6)
        dataframe["macd_fast_hist"] = hist_f

        dataframe["stoch_k"], dataframe["stoch_d"] = ta.STOCH(high, low, close, 14, 3, 3)
        dataframe["srsi_k"], dataframe["srsi_d"]   = ta.STOCHRSI(close, 14, 5, 3)
        dataframe["cci"]   = ta.CCI(high, low, close, 14)
        dataframe["willr"] = ta.WILLR(high, low, close, 14)
        dataframe["mfi"]   = ta.MFI(high, low, close, vol, 14)
        dataframe["roc"]   = ta.ROC(close, 10)

        # ── Volatility ──
        dataframe["atr"]      = ta.ATR(high, low, close, 14)
        dataframe["atr_pct"]  = dataframe["atr"] / (close + 1e-10) * 100
        dataframe["atr_avg20"]= dataframe["atr"].rolling(20).mean()
        dataframe["atr_ratio"]= dataframe["atr"] / (dataframe["atr_avg20"] + 1e-10)

        bb_u, bb_m, bb_l = ta.BBANDS(close, timeperiod=20, nbdevup=2.0, nbdevdn=2.0)
        dataframe["bb_upper"] = bb_u
        dataframe["bb_mid"]   = bb_m
        dataframe["bb_lower"] = bb_l
        dataframe["bb_width"] = (bb_u - bb_l) / (bb_m + 1e-10)
        dataframe["bb_pct"]   = (close - bb_l) / (bb_u - bb_l + 1e-10)

        # Keltner Channel
        kc_atr = ta.ATR(high, low, close, 20)
        kc_mid = ta.EMA(close, 20)
        dataframe["kc_upper"] = kc_mid + 1.5 * kc_atr
        dataframe["kc_lower"] = kc_mid - 1.5 * kc_atr

        # BB Squeeze: BB inside KC
        dataframe["bb_squeeze"] = (
            (bb_u < dataframe["kc_upper"]) &
            (bb_l > dataframe["kc_lower"])
        ).astype(int)

        # Donchian
        dataframe["don_high"] = high.rolling(20).max()
        dataframe["don_low"]  = low.rolling(20).min()

        # ── Volume ──
        dataframe["obv"]          = ta.OBV(close, vol)
        dataframe["obv_slope"]    = dataframe["obv"].pct_change(5)
        dataframe["volume_ma20"]  = vol.rolling(20).mean()
        dataframe["volume_ratio"] = vol / (dataframe["volume_ma20"] + 1e-10)
        dataframe["volume_slope"] = vol.pct_change(5)

        mf_mult = ((close - low) - (high - close)) / (high - low + 1e-10)
        dataframe["cmf"] = (mf_mult * vol).rolling(20).sum() / (vol.rolling(20).sum() + 1e-10)

        dataframe["vwma"] = (close * vol).rolling(20).sum() / (vol.rolling(20).sum() + 1e-10)

        # ── Trend Strength ──
        dataframe["adx"]      = ta.ADX(high, low, close, 14)
        dataframe["plus_di"]  = ta.PLUS_DI(high, low, close, 14)
        dataframe["minus_di"] = ta.MINUS_DI(high, low, close, 14)

        # ── Candle Patterns ──
        dataframe["engulfing"]           = ta.CDLENGULFING(open_, high, low, close)
        dataframe["hammer"]              = ta.CDLHAMMER(open_, high, low, close)
        dataframe["shooting_star"]       = ta.CDLSHOOTINGSTAR(open_, high, low, close)
        dataframe["doji"]                = ta.CDLDOJI(open_, high, low, close)
        dataframe["morning_star"]        = ta.CDLMORNINGSTAR(open_, high, low, close)
        dataframe["evening_star"]        = ta.CDLEVENINGSTAR(open_, high, low, close)
        dataframe["three_ws"]            = ta.CDL3WHITESOLDIERS(open_, high, low, close)
        dataframe["three_bc"]            = ta.CDL3BLACKCROWS(open_, high, low, close)
        dataframe["inside_bar"]          = (
            (high < high.shift(1)) & (low > low.shift(1))
        ).astype(int)

        # ── Break of Structure ──
        dataframe["swing_high5"]  = high.rolling(5).max()
        dataframe["swing_low5"]   = low.rolling(5).min()
        dataframe["bos_bull"]     = (close > dataframe["swing_high5"].shift(1)).astype(int)
        dataframe["bos_bear"]     = (close < dataframe["swing_low5"].shift(1)).astype(int)

        # ── Fibonacci (50-candle swing) ──
        rh = high.rolling(50).max()
        rl = low.rolling(50).min()
        fr = rh - rl
        dataframe["fib_236"] = rh - fr * 0.236
        dataframe["fib_382"] = rh - fr * 0.382
        dataframe["fib_500"] = rh - fr * 0.500
        dataframe["fib_618"] = rh - fr * 0.618
        dataframe["fib_786"] = rh - fr * 0.786

        # ── Pivot Points ──
        ph = high.shift(1); pl = low.shift(1); pc = close.shift(1)
        dataframe["pivot"] = (ph + pl + pc) / 3
        dataframe["r1"]    = 2 * dataframe["pivot"] - pl
        dataframe["s1"]    = 2 * dataframe["pivot"] - ph
        dataframe["r2"]    = dataframe["pivot"] + (ph - pl)
        dataframe["s2"]    = dataframe["pivot"] - (ph - pl)

        # ── Candle Analytics + Qlib Alpha158 Kbar Geometry Factors ──
        dataframe["body"]              = abs(close - open_)
        dataframe["candle_range"]      = high - low
        dataframe["body_ratio"]        = dataframe["body"] / (dataframe["candle_range"] + 1e-10)
        dataframe["candle_range_ratio"]= dataframe["candle_range"] / (dataframe["atr"] + 1e-10)
        try:
            kbar = compute_kbar_factors(
                open_.to_numpy(dtype=float),
                high.to_numpy(dtype=float),
                low.to_numpy(dtype=float),
                close.to_numpy(dtype=float),
            )
            dataframe["qlib_kmid"]  = kbar["KMID"]
            dataframe["qlib_klen"]  = kbar["KLEN"]
            dataframe["qlib_kup"]   = kbar["KUP"]
            dataframe["qlib_klow"]  = kbar["KLOW"]
            dataframe["qlib_kmid2"] = kbar["KMID2"]
            dataframe["qlib_kup2"]  = kbar["KUP2"]
            dataframe["qlib_klow2"] = kbar["KLOW2"]
            dataframe["qlib_ksft2"] = kbar["KSFT2"]
        except Exception as _kbar_exc:
            logger.debug("Qlib Kbar factors skipped: %s", _kbar_exc)

        # Shared side_profit_v1 model contract columns (identical definitions to FeatureEngine)
        vol_mean20 = vol.rolling(20).mean()
        vol_std20  = vol.rolling(20).std(ddof=0) + 1e-9
        dataframe["volume_zscore"] = ((vol - vol_mean20) / vol_std20).fillna(0.0)
        hi20 = high.rolling(20).max()
        lo20 = low.rolling(20).min()
        dataframe["price_position_20"] = np.where(
            (hi20 - lo20) > 1e-12, (close - lo20) / (hi20 - lo20 + 1e-12), 0.5
        )
        dataframe["roc_5"]  = ((close - close.shift(5)) / (close.shift(5) + 1e-9) * 100.0).fillna(0.0)
        dataframe["roc_10"] = ((close - close.shift(10)) / (close.shift(10) + 1e-9) * 100.0).fillna(0.0)

        # ── [FIX-CRITICAL] Regime — VECTORIZED, no lookahead ──
        dataframe["regime"] = detect_regime_vectorized(dataframe)

        # ── [P1] PISAH MACRO vs TACTICAL REGIME ──
        # MACRO (4H): arah struktural — EMA50 vs EMA200 4h + ADX 4h (1d dropped utk speed)
        macro_bull = (dataframe["ema50_4h"] > dataframe["ema200_4h"]) & (dataframe["adx_4h"] > 20)
        macro_bear = (dataframe["ema50_4h"] < dataframe["ema200_4h"]) & (dataframe["adx_4h"] > 20)
        dataframe["regime_macro"] = np.select(
            [macro_bull, macro_bear],
            ["TRENDING_BULL", "TRENDING_BEAR"],
            default="RANGING",
        )
        # TACTICAL (1H): arah eksekusi — close vs EMA50 1h + RSI 1h
        tac_bull = (dataframe["close_1h"] > dataframe["ema50_1h"]) & (dataframe["rsi_1h"] > 50)
        tac_bear = (dataframe["close_1h"] < dataframe["ema50_1h"]) & (dataframe["rsi_1h"] < 50)
        dataframe["regime_tactical"] = np.select(
            [tac_bull, tac_bear],
            ["TRENDING_BULL", "TRENDING_BEAR"],
            default="RANGING",
        )

        # Multi-timeframe momentum alignment used by open-position health.
        mtf_parts = []
        if "ema13_15m" in dataframe:
            mtf_parts.append(np.where(dataframe["close"] >= dataframe["ema13_15m"], 1.0, -1.0))
        if "ema50_1h" in dataframe:
            mtf_parts.append(np.where(dataframe["close"] >= dataframe["ema50_1h"], 1.0, -1.0))
        if "ema50_4h" in dataframe:
            mtf_parts.append(np.where(dataframe["close"] >= dataframe["ema50_4h"], 1.0, -1.0))
        dataframe["mtf_alignment"] = np.nanmean(np.vstack(mtf_parts), axis=0) if mtf_parts else 0.0

        # ── Kill Zone (Session) — DISABLED: trading 24/7 ──
        dataframe["session_dead"]   = 0
        dataframe["in_killzone"]    = 1

        # ── Anti-FOMO lock (candle > 2x ATR) ──
        dataframe["big_candle"] = (dataframe["candle_range_ratio"] > 2.0).astype(int)
        dataframe["fomo_lock"]  = dataframe["big_candle"].shift(1).fillna(0).astype(int)

        # ── [FIX-CRITICAL] Confluence Score — pakai kolom MTF informative ──
        # Kolom _1d/_4h/_1h di-inject oleh @informative sebelum populate_indicators dipanggil
        dataframe["conf_score_long"]  = calc_confluence_score(dataframe, "long")
        dataframe["conf_score_short"] = calc_confluence_score(dataframe, "short")

        # Defragment frame: ratusan kolom assignment lewat __setitem__ membuat
        # DataFrame "fragmented" (internal blocks terpisah) -> PerformanceWarning
        # + slowdown per candle. copy() konsolidasi jadi single block.
        return dataframe.copy()

    # =========================================================================
    # [FIX-MAJOR] ENTRY — 3 Hard Gates + Confluence Score
    # (sebelumnya 16 AND conditions yang menyebabkan nyaris 0 trade)
    #
    # STRUKTUR BARU:
    # Gate 1 (HARD): Kill Zone aktif
    # Gate 2 (HARD): Tidak FOMO-lock
    # Gate 3 (HARD): Regime tidak berlawanan arah
    # Gate 4 (SCORE): Confluence >= min_conf
    # Sisa indikator sudah masuk sebagai bobot dalam calc_confluence_score().
    # =========================================================================
    def populate_entry_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        pair = metadata.get("pair", "")

        # ── ML Confirmation Layer (model-inference) ──
        # Kolom ml_probability/ml_signal_direction diisi dari service ML per-sisi
        # sesuai kontrak side_profit_v1 (long dan short ditanyakan terpisah).
        # Jika service down → NaN → gate ML pass (fail-open), strategi tetap
        # berjalan dengan logika konfluensi existing.
        ml_prob, ml_signal = self._attach_ml_columns(dataframe, pair, side="long")
        ml_short_prob, ml_short_signal = self._attach_ml_columns(dataframe, pair, side="short")
        dataframe["ml_probability"]              = ml_prob
        dataframe["ml_signal_direction"]         = ml_signal
        dataframe["ml_short_probability"]        = ml_short_prob
        dataframe["ml_short_signal_direction"]   = ml_short_signal

        # ML gate: hanya aktif jika ML punya data (bukan NaN).
        # Long butuh sinyal side=long tidak SELL; Short butuh sinyal side=short tidak BUY.
        ml_long_ok  = dataframe["ml_signal_direction"].isna() | (dataframe["ml_signal_direction"] != "SELL")
        ml_short_ok = dataframe["ml_short_signal_direction"].isna() | (dataframe["ml_short_signal_direction"] != "BUY")

        # Gate 3c: Hurst regime filter — baca hasil kalkulasi 1h asli dari populate_indicators_1h.
        # H < 0.45 = mean-reverting/ranging → skip entry trend-following.
        if "hurst_1h" in dataframe.columns:
            dataframe["hurst_1h"] = dataframe["hurst_1h"].fillna(0.5)
        else:
            dataframe["hurst_1h"] = 0.5

        # Gate 3b BTC macro helper (defensive if BTC informative columns absent in synthetic tests)
        has_btc_macro = all(c in dataframe.columns for c in ("btc_rsi_1h", "btc_close_1h", "btc_ema50_1h"))
        btc_long_ok = (
            dataframe["btc_rsi_1h"].ge(40) | dataframe["btc_close_1h"].ge(dataframe["btc_ema50_1h"])
            if has_btc_macro
            else pd.Series(True, index=dataframe.index)
        )
        btc_short_ok = (
            dataframe["btc_rsi_1h"].le(60) | dataframe["btc_close_1h"].le(dataframe["btc_ema50_1h"])
            if has_btc_macro
            else pd.Series(True, index=dataframe.index)
        )

        # === LONG ===
        long_gates = (
            (dataframe["in_killzone"]        == 1)         &  # Gate 1: Kill zone
            (dataframe["fomo_lock"]          == 0)         &  # Gate 2: No FOMO
            (dataframe["regime_macro"]       != "TRENDING_BEAR")  &  # Gate 3: Macro (D1)
            (dataframe["regime_tactical"]    != "TRENDING_BEAR")  &  # Gate 3a: Tactical (1H) — anti-trend pullback
            (dataframe["regime_tactical"]    != "RANGING")         &  # Gate 3b: [P3] RANGING/CHOPPY 1H + LONG = sel terburuk (WR 28%, net -0.85) — butuh arah 1H jelas
            # Gate 3c: Hurst regime — H < 0.45 = mean-reverting, tolak entry trend-following
            (dataframe["hurst_1h"].ge(0.45)) &
            btc_long_ok &
            (dataframe["conf_score_long"]    >= self.min_conf_long.value)  &  # Gate 4: Score
            (dataframe["adx"]                >= self.adx_threshold.value)  &  # Gate 5: Trend
            (dataframe["volume_ratio"]       >= self.volume_spike_factor.value)  &  # Gate 6: Volume
            ml_long_ok                                              # Gate 7: ML confirmation
        )
        # [DEBUG] Log gate pass/fail counts untuk diagnosa 0-trade.
        # Hanya log setiap 100 candle (jangan spam log).
        if len(dataframe) % 100 == 0:
            import logging
            _gw_log = logging.getLogger("freqtrade.gates")
            if _gw_log.isEnabledFor(logging.DEBUG):
                g1 = (dataframe["in_killzone"] == 1).sum()
                g2 = (dataframe["fomo_lock"] == 0).sum()
                g3a = (dataframe["regime_macro"] != "TRENDING_BEAR").sum()
                g3b = (dataframe["regime_tactical"] != "TRENDING_BEAR").sum()
                g3c = (dataframe["regime_tactical"] != "RANGING").sum()
                g4 = (dataframe["conf_score_long"] >= self.min_conf_long.value).sum()
                g5 = (dataframe["adx"] >= self.adx_threshold.value).sum()
                g6 = (dataframe["volume_ratio"] >= self.volume_spike_factor.value).sum()
                g7 = (dataframe["ml_signal_direction"].isna() | (dataframe["ml_signal_direction"] != "SELL")).sum()
                long_passes = long_gates.sum()
                _gw_log.debug(
                    "Gate stats %s: g1=%d g2=%d g3a=%d g3b=%d g4=%d g5=%d g6=%d g7=%d → long=%d",
                    pair, g1, g2, g3a, g3b, g4, g5, g6, g7, long_passes
                )

        dataframe.loc[long_gates, "enter_long"] = 1
        dataframe.loc[long_gates, "enter_tag"]  = "mtf_confluence_long"

        # === SHORT ===
        short_gates = (
            (dataframe["in_killzone"]        == 1)         &
            (dataframe["fomo_lock"]          == 0)         &
            (dataframe["regime_macro"]       != "TRENDING_BULL")  &  # Gate 3: Macro (D1)
            (dataframe["regime_tactical"]    != "TRENDING_BULL")  &  # Gate 3a: Tactical (1H)
            (dataframe["hurst_1h"].ge(0.45)) &  # Gate 3c: Hurst — tolak mean-reverting
            btc_short_ok &
            (dataframe["conf_score_short"]   >= self.min_conf_short.value) &
            (dataframe["adx"]                >= self.adx_threshold.value) &
            (dataframe["volume_ratio"]       >= self.volume_spike_factor.value) &
            ml_short_ok
        )

        # [DEBUG] Log gate pass/fail counts untuk diagnosa 0-trade.
        if len(dataframe) % 100 == 0:
            import logging
            _gw_log = logging.getLogger("freqtrade.gates")
            if _gw_log.isEnabledFor(logging.DEBUG):
                s1 = (dataframe["in_killzone"] == 1).sum()
                s2 = (dataframe["fomo_lock"] == 0).sum()
                s3a = (dataframe["regime_macro"] != "TRENDING_BULL").sum()
                s3b = (dataframe["regime_tactical"] != "TRENDING_BULL").sum()
                sc = (dataframe["hurst_1h"].ge(0.45)).sum()
                s4 = (dataframe["conf_score_short"] >= self.min_conf_short.value).sum()
                s5 = (dataframe["adx"] >= self.adx_threshold.value).sum()
                s6 = (dataframe["volume_ratio"] >= self.volume_spike_factor.value).sum()
                s7 = (dataframe["ml_short_signal_direction"].isna() | (dataframe["ml_short_signal_direction"] != "BUY")).sum()
                short_passes = short_gates.sum()
                _gw_log.debug(
                    "Gate stats %s: g1=%d g2=%d g3a=%d g3b=%d g4=%d g5=%d g6=%d g7=%d → short=%d",
                    pair, s1, s2, s3a, s3b, s4, s5, s6, s7, short_passes
                )
        dataframe.loc[short_gates, "enter_short"] = 1
        dataframe.loc[short_gates, "enter_tag"]   = "mtf_confluence_short"

        # Signal funnel analytics: catat gate terakhir per pair/sisi
        # (counter ringan, di-flush berkala oleh bot_loop_start).
        try:
            self._funnel_record(pair, dataframe, long_gates, short_gates)
        except Exception:
            pass

        return dataframe

    def _attach_ml_columns(self, dataframe: DataFrame, pair: str, side: str = "long"):
        """Ambil probabilitas & signal ML per-sisi untuk bar terakhir, isi kolom.

        Nilai hanya diisi di baris terakhir (candle yang sedang diproses);
        baris lain diisi NaN agar tidak mempengaruhi backtest historis.
        """
        n = len(dataframe)
        prob = pd.Series(np.nan, index=dataframe.index)
        # object dtype agar bisa menampung string ("BUY"/"SELL"/"HOLD") tanpa
        # FutureWarning "incompatible dtype with float64" (akan jadi error di
        # pandas versi berikutnya).
        signal = pd.Series(np.nan, index=dataframe.index, dtype=object)

        if n < 50 or not pair:
            return prob, signal

        result = _fetch_ml_prediction(pair, dataframe, side, self)
        if not result:
            return prob, signal

        try:
            p = float(result.get("probability", 0.0))
            sig = str(result.get("signal", "HOLD")).upper()
            if sig in ("BUY", "SELL"):
                prob.iloc[-1]    = p
                signal.iloc[-1]  = sig
            else:
                prob.iloc[-1]    = p
                signal.iloc[-1]  = "HOLD"
        except Exception as e:  # noqa: BLE001
            logger.debug("[ML] attach columns error %s: %s", pair, e)

        return prob, signal

    def populate_exit_trend(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        dataframe["exit_long"]  = 0
        dataframe["exit_short"] = 0
        return dataframe

    # =========================================================================
    # [FIX-MINOR] CUSTOM STOPLOSS — sign diperbaiki & diuji per sisi
    # Freqtrade: return value adalah stoploss relatif ke current_rate.
    # Untuk long: return negatif (misal -0.03 = SL 3% di bawah harga saat ini)
    # Untuk short: return positif (misal +0.03 = SL 3% di atas harga saat ini)
    # =========================================================================
    def _capture_entry_feedback(
        self,
        pair: str,
        trade,
        dataframe,
        current_time: datetime | None = None,
    ) -> None:
        """Persist side_profit_v1 entry features & calibration once a filled trade has an id."""
        if getattr(trade, "fb_entry", None) or not getattr(trade, "id", None) or len(dataframe) < 1:
            return
        last = dataframe.iloc[-1]
        trade_mode = "live" if _runmode(self) == "live" or self.config.get("dry_run") is False else "dry_run"
        feature_version = os.getenv("FEATURE_VERSION", "v1.0")
        alias_map = {
            "adx_14": "adx",
            "bb_position": "bb_pct",
        }
        features: dict[str, Any] = {}
        for contract_col in MODEL_FEATURE_NAMES[:-1]:
            src_col = contract_col if contract_col in last.index else alias_map.get(contract_col, contract_col)
            if (
                src_col in last.index
                and isinstance(last[src_col], (int, float, np.number))
                and not pd.isna(last[src_col])
            ):
                features[contract_col] = float(last[src_col])
        extra_cols = [
            "ema8", "ema13", "ema21", "ema34", "ema50", "ema89", "ema200",
            "sma20", "sma50", "sma200", "rsi_7", "rsi_21",
            "macd", "macd_signal", "macd_hist", "stoch_k", "stoch_d",
            "srsi_k", "srsi_d", "cci", "willr", "mfi", "roc", "atr",
            "atr_ratio", "bb_squeeze", "kc_upper", "kc_lower", "don_high",
            "don_low", "obv_slope", "volume_ratio", "volume_slope", "cmf", "vwma",
            "ema50_4h", "ema200_4h", "adx_4h", "rsi_4h",
            "btc_ema50_1h", "btc_rsi_1h", "mtf_alignment",
            "qlib_kmid2", "qlib_kup2", "qlib_klow2", "qlib_ksft2",
        ]
        for name in extra_cols:
            if (
                name not in features
                and name in last.index
                and isinstance(last[name], (int, float, np.number))
                and not pd.isna(last[name])
            ):
                features[name] = float(last[name])
        features.update({"feature_version": feature_version, "candle_count": int(len(dataframe))})
        regime = str(last.get("regime", "RANGING"))
        now_dt = current_time or datetime.now(UTC)
        candle_dt = last.get("date") if "date" in last.index else last.name
        feature_close_iso = (
            pd.Timestamp(candle_dt).isoformat()
            if candle_dt is not None and not pd.isna(candle_dt)
            else now_dt.isoformat()
        )
        decision_iso = (getattr(trade, "open_date_utc", None) or now_dt).isoformat()
        ob_probe = (getattr(self, "_pending_imbalance", None) or {}).get(pair) or {}
        ob_calibration = {}
        if ob_probe.get("vwap_estimated_price") and float(getattr(trade, "open_rate", 0) or 0) > 0:
            est_px = float(ob_probe["vwap_estimated_price"])
            act_px = float(trade.open_rate)
            sign = 1.0 if not trade.is_short else -1.0
            ob_calibration = {
                "estimated_vwap": est_px,
                "actual_fill_price": act_px,
                "vwap_error_bps": round(sign * (act_px - est_px) / est_px * 10000.0, 4),
                "estimated_slippage_bps": ob_probe.get("vwap_slippage_bps"),
                "spread_bps": ob_probe.get("spread_bps"),
            }
        ml_sig_col = "ml_short_signal_direction" if trade.is_short and "ml_short_signal_direction" in last.index else "ml_signal_direction"
        ml_prob_col = "ml_short_probability" if trade.is_short and "ml_short_probability" in last.index else "ml_probability"
        raw_ml_sig = last.get(ml_sig_col, "HOLD")
        raw_ml_prob = last.get(ml_prob_col, 0.5)
        ml_sig_val = "HOLD" if pd.isna(raw_ml_sig) else str(raw_ml_sig)
        ml_prob_val = 0.5 if pd.isna(raw_ml_prob) else float(raw_ml_prob)

        from shared.feedback import snapshot_entry_conditions
        snapshot_entry_conditions(
            trade=trade,
            regime=regime,
            predicted_rr=float(last.get("predicted_rr", self.tp3_rrr) or self.tp3_rrr),
            ml_signal=ml_sig_val,
            ml_prob=ml_prob_val,
            conf=float(last.get("conf_score_short" if trade.is_short else "conf_score_long", 0) or 0),
            atr_ratio=float(last.get("atr_ratio", 1.0) or 1.0),
            side="short" if trade.is_short else "long",
            entry_rate=float(trade.open_rate),
            features=features,
        )
        if hasattr(trade, "fb_entry") and isinstance(trade.fb_entry, dict):
            trade.fb_entry.update({
                "trade_mode": trade_mode,
                "feature_contract": FEATURE_CONTRACT,
                "feature_version": feature_version,
                "decision_at": decision_iso,
                "feature_close_at": feature_close_iso,
                "orderbook_calibration": ob_calibration,
            })
        trade.entry_regime = regime

    # ── Single Source of Truth: risk policy dari risk-gateway ──
    # Strategi menyinkronkan policy dari GET /policy risk-gateway (otoritas
    # tertinggi), dengan cache + checksum + audit log perubahan. Nilai
    # efektif untuk cap sizing = min(policy gateway, ceiling env) agar
    # pengetatan policy langsung berlaku tetapi pelonggaran tidak pernah
    # menaikkan risiko strategi secara diam-diam. Cache basi/gagal fetch
    # -> fallback ceiling env (fail-closed ke nilai konservatif yang sama).
    def _refresh_risk_policy(self) -> None:
        import hashlib as _hashlib
        import time as _time

        now = _time.time()
        cache = getattr(self, "_risk_policy_cache", None)
        if cache and now - cache["fetched_at"] < 300:
            return
        if _is_offline_run(self):
            return
        try:
            from urllib.request import Request as _Req, urlopen as _urlopen

            url = os.getenv("RISK_GATEWAY_URL", "http://risk-gateway:8000")
            req = _Req(f"{url}/policy", method="GET")
            with _urlopen(req, timeout=2) as resp:
                policy = json.loads(resp.read().decode("utf-8"))
            if not isinstance(policy, dict) or "risk_per_trade_pct" not in policy:
                raise ValueError("policy payload tidak valid")
            checksum = _hashlib.sha256(
                json.dumps(policy, sort_keys=True).encode("utf-8")
            ).hexdigest()[:16]
            if not cache or cache.get("checksum") != checksum:
                logger.info(
                    "Risk policy synced from gateway: risk_per_trade_pct=%s "
                    "max_leverage=%s max_open_trades=%s checksum=%s",
                    policy.get("risk_per_trade_pct"),
                    policy.get("max_leverage"),
                    policy.get("max_open_trades"),
                    checksum,
                )
            self._risk_policy_cache = {
                "policy": policy, "fetched_at": now, "checksum": checksum,
            }
        except Exception as exc:
            logger.debug("Risk policy sync skipped: %s", exc)
            # Tandai percobaan agar tidak spam fetch tiap iterasi.
            if cache:
                cache["fetched_at"] = now
            else:
                self._risk_policy_cache = {"policy": None, "fetched_at": now, "checksum": None}

    def _policy_risk_pct(self) -> float:
        """Cap risiko efektif: min(policy gateway segar, ceiling env)."""
        import time as _time

        ceiling = float(os.getenv("RISK_PER_TRADE_PCT", "0.02"))
        cache = getattr(self, "_risk_policy_cache", None)
        if cache and cache.get("policy") and _time.time() - cache["fetched_at"] < 900:
            try:
                gateway_pct = float(cache["policy"]["risk_per_trade_pct"])
                if gateway_pct > 0:
                    if abs(gateway_pct - ceiling) > 1e-12:
                        logger.warning(
                            "Risk policy mismatch: gateway=%.4f env_ceiling=%.4f "
                            "-> memakai %.4f (yang lebih ketat)",
                            gateway_pct, ceiling, min(gateway_pct, ceiling),
                        )
                    return min(gateway_pct, ceiling)
            except (TypeError, ValueError, KeyError):
                pass
        return ceiling

    def _funnel_record(self, pair, dataframe, long_gates, short_gates) -> None:
        last = dataframe.iloc[-1]
        def _b(cond):
            try:
                return bool(cond)
            except Exception:
                return False
        gates = {
            "killzone": _b(last.get("in_killzone") == 1),
            "no_fomo": _b(last.get("fomo_lock") == 0),
            "macro_ok": _b(last.get("regime_macro") != "TRENDING_BEAR"),
            "tactical_ok": _b(last.get("regime_tactical") not in ("TRENDING_BEAR", "RANGING")),
            "hurst_ok": _b(float(last.get("hurst_1h", 0.5) or 0.5) >= 0.45),
            "conf_long": _b(float(last.get("conf_score_long", 0) or 0) >= self.min_conf_long.value),
            "conf_short": _b(float(last.get("conf_score_short", 0) or 0) >= self.min_conf_short.value),
            "adx_ok": _b(float(last.get("adx", 0) or 0) >= self.adx_threshold.value),
            "volume_ok": _b(float(last.get("volume_ratio", 0) or 0) >= self.volume_spike_factor.value),
            "enter_long": _b(bool(long_gates.iloc[-1])),
            "enter_short": _b(bool(short_gates.iloc[-1])),
        }
        funnel = getattr(self, "_funnel", None)
        if funnel is None:
            funnel = self._funnel = {}
        entry = funnel.setdefault(pair, {"evaluations": 0, "gates": {}})
        entry["evaluations"] += 1
        for name, passed in gates.items():
            g = entry["gates"].setdefault(name, {"pass": 0, "fail": 0})
            g["pass" if passed else "fail"] += 1

    def _funnel_flush(self) -> None:
        funnel = getattr(self, "_funnel", None)
        if not funnel:
            return
        import json as _json
        path = os.getenv("FUNNEL_PATH", "/freqtrade/user_data/signal_funnel.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as fh:
            _json.dump({"updated_at": datetime.utcnow().isoformat(),
                        "pairs": funnel}, fh)
        os.replace(tmp, path)

    def bot_loop_start(self, current_time: datetime, **kwargs) -> None:
        self._refresh_risk_policy()
        # Flush funnel maks tiap 5 menit (atomik via os.replace).
        try:
            last_flush = getattr(self, "_funnel_last_flush", 0.0)
            now_ts = current_time.timestamp()
            if now_ts - last_flush >= 300:
                self._funnel_last_flush = now_ts
                self._funnel_flush()
        except Exception:
            pass

    def _effective_initial_sl_pct(self, last, rate: float, side: str) -> tuple[float, float]:
        """Jarak SL awal efektif (fraksi harga) — SATU sumber kebenaran.

        Dipakai bersama oleh position sizing, payload risk-gateway, dan
        persistensi sl_pct saat fill, agar risiko yang disetujui gateway
        sama dengan risiko SL aktual. Formula identik dengan yang dulu
        inline di custom_stoploss after_fill:
        max(ATR x multiplier, floor 1,5%, jarak struktural swing + pad),
        di-clamp ke [1,5%, max_entry_sl_pct].
        Return (eff_pct_terclamp, eff_pct_mentah).
        """
        raw_atr = last.get("atr", rate * 0.01) if last is not None else rate * 0.01
        try:
            atr = float(raw_atr)
            if not np.isfinite(atr) or atr <= 0:
                atr = rate * 0.01
        except (TypeError, ValueError):
            atr = rate * 0.01
        eff_dist = max(self.sl_atr_multiplier * atr, rate * 0.015)
        swing = last.get("swing_high5" if side == "short" else "swing_low5") if last is not None else None
        pad = max(self.sl_atr_multiplier * atr * 0.35, rate * 0.0025)
        if swing is not None and not pd.isna(swing):
            try:
                swing_f = float(swing)
            except (TypeError, ValueError):
                swing_f = 0.0
            if np.isfinite(swing_f) and swing_f > 0:
                struct_dist = ((swing_f + pad) - rate if side == "short"
                               else rate - (swing_f - pad))
                if np.isfinite(struct_dist) and struct_dist > 0:
                    eff_dist = max(struct_dist, eff_dist)
        raw_pct = eff_dist / rate if rate > 0 else float(self.max_entry_sl_pct)
        eff_pct = min(max(raw_pct, 0.015), float(self.max_entry_sl_pct))
        return float(eff_pct), float(raw_pct)

    def custom_stoploss(self, pair: str, trade, current_time: datetime,
                         current_rate: float, current_profit: float,
                         after_fill: bool, **kwargs) -> float:

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if len(dataframe) < 1:
            return -0.15

        # [FIX] Persist sl_pct saat fill. `trade.fb_entry` tidak reliable di
        # callback ini (object bisa berbeda), jadi hitung ulang dari candle fill.
        if after_fill and trade.id is not None:
            try:
                self._capture_entry_feedback(pair, trade, dataframe, current_time=current_time)
                # sl_pct persisten dari helper yang sama dengan sizing &
                # payload gateway (konsistensi risiko aktual vs disetujui).
                sl_pct_fill, _raw_pct = self._effective_initial_sl_pct(
                    dataframe.iloc[-1], current_rate,
                    "short" if trade.is_short else "long",
                )
                if np.isfinite(sl_pct_fill) and sl_pct_fill > 0:
                    CustomDataWrapper.set_custom_data(trade.id, "sl_pct", float(sl_pct_fill))
            except Exception as exc:
                logger.debug(f"[{pair}] sl_pct persist after_fill skipped: {exc}")

        # [LINK-OUTCOME] Persist I(t) orderbook probe ke trade record (biar
        # pas closed nanti, nilai imbalance nempel di trade yang sama — gak
        # perlu grep log manual). Ambil dari _pending_imbalance (di-set di
        # confirm_trade_entry). max_open_trades=10 → dict per-pair.
        try:
            entry = getattr(self, "_pending_imbalance", {}).get(pair)
            if entry:
                CustomDataWrapper.set_custom_data(
                    trade.id, "entry_imbalance",
                    float(entry["imb"]))
                self._pending_imbalance[pair] = None
        except Exception as exc:
            logger.debug(f"[{pair}] orderbook telemetry persist skipped: {exc}")

        # ── ML MAE/MFE dynamic SL (fail-open) ──
        # Jika model-inference punya rekomendasi SL yang lebih ketat/optimal,
        # gunakan sebagai SL awal (hanya saat posisi masih belum profit).
        # Jika service down / belum profit / data invalid → fallback ATR.
        if current_profit <= 0:
            ml_sl = self._ml_dynamic_stop_loss(pair, trade, dataframe)
            if ml_sl is not None:
                # Guard risiko: SL dinamis tidak boleh lebih lebar dari
                # jarak awal yang disetujui risk-gateway (sl_pct tersimpan).
                try:
                    _cd0 = {d.cd_key: d.value for d in
                            CustomDataWrapper.get_custom_data(trade_id=trade.id)}
                    _init_pct = float(_cd0.get("sl_pct") or 0)
                except Exception:
                    _init_pct = 0.0
                if _init_pct > 0:
                    _max_dist = _init_pct * float(trade.open_rate)
                    _dist = abs(float(trade.open_rate) - float(ml_sl))
                    if _dist > _max_dist:
                        ml_sl = (float(trade.open_rate) + _max_dist) if trade.is_short \
                            else (float(trade.open_rate) - _max_dist)
                        logger.warning(
                            f"[{pair}] ML SL di-clamp ke risiko awal disetujui "
                            f"({_init_pct:.2%})"
                        )
                return ml_sl

        last      = dataframe.iloc[-1]
        raw_atr   = last.get("atr", current_rate * 0.01)
        atr       = float(raw_atr) if (raw_atr is not None and not pd.isna(raw_atr) and np.isfinite(float(raw_atr)) and float(raw_atr) > 0) else (current_rate * 0.01)
        sl_dist   = self.sl_atr_multiplier * atr
        sl_offset = sl_dist * 0.025        # 2.5% anti stop-hunt buffer
        swing_low  = last.get("swing_low5")
        swing_high = last.get("swing_high5")
        # [LAYER-2] Structure-based base stop: bawah/atas swing terakhir (guard against NaN/Inf).
        struct_pad = max(sl_dist * 0.35, current_rate * 0.0025)
        if swing_low is not None and not pd.isna(swing_low) and np.isfinite(float(swing_low)):
            struct_long = float(swing_low) - struct_pad
        else:
            struct_long = None
        if swing_high is not None and not pd.isna(swing_high) and np.isfinite(float(swing_high)):
            struct_short = float(swing_high) + struct_pad
        else:
            struct_short = None

        open_rate = float(trade.open_rate)
        trade_lev = max(float(getattr(trade, "leverage", 1.0) or 1.0), 1.0)
        unleveraged_profit = current_profit / trade_lev
        # 1R = jarak entry→SL yang disimpan saat entry (konsisten dgn custom_exit
        # & adjust_trade_position). ATR live nyusut → R meledak palsu.
        # Sumber kebenaran: CustomDataWrapper (DB native) → fallback fb_entry.
        fb_entry = getattr(trade, "fb_entry", {}) or {}
        sl_pct = None
        try:
            cd = {d.cd_key: d.value for d in
                  CustomDataWrapper.get_custom_data(trade_id=trade.id)}
            sl_pct = cd.get("sl_pct")
        except Exception:
            pass
        if not sl_pct:
            sl_pct = fb_entry.get("sl_pct") or getattr(trade, "sl_pct", None)
        if not sl_pct:
            sl_pct = max((self.sl_atr_multiplier * atr) / open_rate, 0.005)
        # ── [FIX] SL floor 1.5% — kompromi antara proteksi wick & kelancaran entry.
        #    Trade-off: -7.5% margin loss per trade (vs -10% di 2%, -5% di 1%).
        #    ADX filter + trailing L1-4 sudah jadi pengaman exit utama.
        _risk_mitigated = False
        try:
            _risk_mitigated = bool(cd.get("risk_mitigated"))
        except Exception:
            pass
        if sl_pct and sl_pct < 0.015 and not _risk_mitigated:
            logger.debug(f"[{pair}] SL floor override: {sl_pct:.2%} → 1.5%")
            sl_pct = 0.015
        one_r     = float(sl_pct) * open_rate    # 1R dalam harga absolute (konsisten)
        sl_dist_eff = max(sl_dist, open_rate * 0.015)  # default floor, overridden by struct below

        # Hitung current profit dalam harga absolute
        if trade.is_short:
            profit_abs = open_rate - current_rate   # positif jika profit
        else:
            profit_abs = current_rate - open_rate   # positif jika profit

        # [LAYER-3] Grace period: 5 candle pertama (25 menit di TF 5m) setelah
        # entry, SL awal (struktur) doang — tanpa trailing agresif. Entry-noise
        # wajar di candle pertama; trailing baru aktif setelah struktur konfirm.
        try:
            age_candles = (current_time - trade.open_date_utc).total_seconds() / 300.0
        except Exception:
            age_candles = 999.0
        grace_active = age_candles < 5.0

        # [FIX-BUG] Hard floor: jika custom_stoploss return < 1.5%, Freqtrade
        # bisa override dengan external SL (Binance conditional order, etc).
        # Enforce 1.5% di sini sebagai guard terakhir sebelum return.
        if not _risk_mitigated:
            sl_pct = max(sl_pct, 0.015)

        # ── [LAYER-5] Progressive Lock di zona runner (2R+) ──
        # Tambah step lock baru: 3R lock 1.5R, 4R lock 2.5R
        # Ini mencegah runner revert jauh sebelum TP3
        if profit_abs >= 4 * one_r:
            # Lock 2.5R di 4R profit (hampir TP3)
            if trade.is_short:
                sl_price = open_rate - 2.5 * one_r
            else:
                sl_price = open_rate + 2.5 * one_r
        elif profit_abs >= 3 * one_r:
            # Lock 1.5R di 3R profit
            if trade.is_short:
                sl_price = open_rate - 1.5 * one_r
            else:
                sl_price = open_rate + 1.5 * one_r
        elif profit_abs >= 2 * one_r:
            # Lock 0.5R di 2R profit (TP2)
            if trade.is_short:
                sl_price = open_rate - 0.5 * one_r
            else:
                sl_price = open_rate + 0.5 * one_r
        # Trail ke breakeven setelah 1R profit
        elif profit_abs >= one_r:
            sl_price = open_rate       # Breakeven (sama untuk long & short)
        else:
            # SL awal berbasis ATR — tapi dengan FLOOR minimum.
            # ATR 5m di pair murah (DOGE dkk) bisa 0.1%, yang terlalu rapat:
            # kena noise & fee lebih besar dari SL. Floor 0.5% agar SL realistis.
            # [LAYER-2] Kalau struktur tersedia (swing_low5/swing_high5), jarak
            # SL = jarak ke struktur + padding — adaptif, bukan angka arbitrer.
            if trade.is_short and struct_short is not None:
                sl_dist_eff = max((struct_short - open_rate) / 1.0, open_rate * 0.015)
            elif not trade.is_short and struct_long is not None:
                sl_dist_eff = max((open_rate - struct_long) / 1.0, open_rate * 0.015)
            else:
                sl_dist_eff = max(sl_dist, open_rate * 0.015)

            # ── [LAYER-1] Dynamic Trail Percentage ──
            # Trail makin ketat seiring profit naik (0→1R zone):
            # - 0→0.5R: trail 50% peak (longgar, beri ruang)
            # - 0.5R→1R: trail 30% peak (mulai ketat)
            # Ini lebih adaptif daripada fixed 40%
            if trade.is_short:
                sl_initial = open_rate + sl_dist_eff + sl_offset  # SL awal di atas entry
                peak_profit_abs = max(0.0, open_rate - (trade.min_rate or current_rate))

                # Dynamic trail percentage
                if peak_profit_abs >= 0.5 * one_r:
                    trail_pct = 0.30  # 30% trail saat profit 0.5R+
                else:
                    trail_pct = 0.50  # 50% trail saat profit <0.5R

                # Grace period: SL awal doang, tanpa trail — biar entry-noise
                # (1-2 candle) gak langsung sapu. Setelah 5 candle baru trail.
                if grace_active:
                    sl_price = sl_initial
                elif peak_profit_abs > 0 and unleveraged_profit >= 0.005:
                    # [LAYER-3] ATR-Based Trail Width
                    atr_trail_width = max(0.5 * atr, current_rate * 0.010)
                    trail_sl = current_rate + (trail_pct * peak_profit_abs)
                    # Pastikan trail tidak lebih lebar dari ATR trail width
                    sl_price = min(sl_initial, max(trail_sl, current_rate + atr_trail_width))
                else:
                    sl_price = sl_initial
                # [SAFETY] SL short HARUS di atas harga minimal 0.3% — cegah -2021.
                sl_price = max(sl_price, current_rate * 1.003)
            else:
                sl_initial = open_rate - sl_dist_eff - sl_offset  # SL awal di bawah entry
                peak_profit_abs = max(0.0, (trade.max_rate or current_rate) - open_rate)

                # Dynamic trail percentage
                if peak_profit_abs >= 0.5 * one_r:
                    trail_pct = 0.30  # 30% trail saat profit 0.5R+
                else:
                    trail_pct = 0.50  # 50% trail saat profit <0.5R

                # Grace period: SL awal doang, tanpa trail — biar entry-noise
                # (1-2 candle) gak langsung sapu. Setelah 5 candle baru trail.
                if grace_active:
                    sl_price = sl_initial
                elif peak_profit_abs > 0 and unleveraged_profit >= 0.005:
                    # [LAYER-3] ATR-Based Trail Width
                    atr_trail_width = max(0.5 * atr, current_rate * 0.010)
                    trail_sl = current_rate - (trail_pct * peak_profit_abs)
                    sl_price = max(sl_initial, min(trail_sl, current_rate - atr_trail_width))
                else:
                    sl_price = sl_initial
                # [SAFETY] SL long HARUS di bawah harga minimal 0.3% — cegah -2021.
                sl_price = min(sl_price, current_rate * 0.997)

            # ── [LAYER-4] Ratchet SL — SL hanya boleh NAIK, tidak boleh TURUN ──
            try:
                prev_sl_data = CustomDataWrapper.get_custom_data(
                    trade_id=trade.id, cd_key="current_sl"
                )
                if prev_sl_data:
                    prev_sl = float(prev_sl_data[0].value)
                    if np.isfinite(prev_sl) and prev_sl > 0:
                        if trade.is_short:
                            sl_price = min(sl_price, prev_sl)  # Short: SL di atas, makin kecil makin baik
                        else:
                            sl_price = max(sl_price, prev_sl)  # Long: SL di bawah, makin besar makin baik
            except Exception:
                pass  # Fail-open, pakai SL yang dihitung

        if not np.isfinite(sl_price) or sl_price <= 0:
            return None

        # ── [LAYER-6] Simpan SL saat ini ke CustomDataWrapper ──
        try:
            CustomDataWrapper.set_custom_data(
                trade.id, "current_sl", float(sl_price)
            )
        except Exception:
            pass

        # [FIX-TRIGGER] Cegah "Order would immediately trigger" (-2021).
        # Validasi terhadap current_rate live sebelum konversi leverage-aware.
        if trade.is_short:
            if sl_price <= current_rate:
                logger.debug(
                    f"[{pair}] SL short {sl_price:.4f} <= current {current_rate:.4f} — skip update"
                )
                return None  # Skip update, biarkan SL lama
        else:
            if sl_price >= current_rate:
                logger.debug(
                    f"[{pair}] SL long {sl_price:.4f} >= current {current_rate:.4f} — skip update"
                )
                return None  # Skip update, biarkan SL lama

        # [FIX-LEVERAGE] Konversi harga absolut -> rasio relatif leverage-aware
        # via stoploss_from_absolute() resmi Freqtrade. Tanpa leverage scaling,
        # SL 1.5% pada 5x terpasang hanya 0.30% dari harga dan mudah kena wick.
        trade_lev = max(float(getattr(trade, "leverage", 1.0) or 1.0), 1.0)
        stoploss_pct = stoploss_from_absolute(
            sl_price,
            current_rate=current_rate,
            is_short=trade.is_short,
            leverage=trade_lev,
        )
        # Jaga batas aman minimum (0.3% price move * leverage) agar tidak terlalu rapat.
        min_rel = 0.003 * trade_lev
        if stoploss_pct is None or not np.isfinite(stoploss_pct):
            return None
        if abs(stoploss_pct) < min_rel:
            stoploss_pct = min_rel if stoploss_pct >= 0 else -min_rel
        return float(stoploss_pct)

    def _ml_dynamic_stop_loss(self, pair: str, trade, dataframe: DataFrame) -> float | None:
        """SL dinamis dari MAE/MFE model terlatih (fail-open, capped & ratchet-safe).

        Hanya override ATR+struktur jika model MAE/MFE benar-benar terlatih (`source == 'ml_model'`),
        mematuhi `max_entry_sl_pct`, serta mematuhi One-Way Ratchet (`current_sl`).
        """
        try:
            entry_rate = float(trade.open_rate)
            if entry_rate <= 0:
                return None
            side = "short" if trade.is_short else "long"
            ml = _fetch_mae_mfe(pair, side, entry_rate, dataframe, self)
            if not ml:
                return None

            # Jangan biarkan rule_based fallback (belum terlatih) menimpa 6-layer structure SL!
            if str(ml.get("source", "")).lower() != "ml_model":
                return None

            sl_price = ml.get("stop_loss")
            if sl_price is None:
                return None
            sl_price = float(sl_price)
            if not np.isfinite(sl_price) or sl_price <= 0:
                return None

            # Validasi arah & batas SL (floor 1.5% .. cap max_entry_sl_pct)
            if trade.is_short and sl_price <= entry_rate:
                return None
            if not trade.is_short and sl_price >= entry_rate:
                return None

            min_sl_dist = entry_rate * 0.015
            max_sl_dist = entry_rate * float(getattr(self, "max_entry_sl_pct", 0.03))
            dist = abs(sl_price - entry_rate)
            if dist < min_sl_dist or dist > max_sl_dist:
                return None

            # Enforce Layer-4 One-Way Ratchet (ML SL tidak boleh melonggarkan prev_sl!)
            try:
                prev_sl_data = CustomDataWrapper.get_custom_data(trade_id=trade.id, cd_key="current_sl")
                if prev_sl_data:
                    prev_sl = float(prev_sl_data[0].value)
                    if np.isfinite(prev_sl) and prev_sl > 0:
                        sl_price = min(sl_price, prev_sl) if trade.is_short else max(sl_price, prev_sl)
            except Exception:
                pass

            # Simpan TP dinamis ke state trade hanya jika arah valid
            tp_price = ml.get("take_profit")
            if tp_price:
                try:
                    tp_f = float(tp_price)
                    tp_valid = (
                        np.isfinite(tp_f)
                        and tp_f > 0
                        and ((trade.is_short and tp_f < entry_rate) or (not trade.is_short and tp_f > entry_rate))
                    )
                    if tp_valid:
                        if not hasattr(trade, "ml_sl_tp"):
                            trade.ml_sl_tp = {}
                        trade.ml_sl_tp["take_profit"] = tp_f
                        trade.ml_sl_tp["sl_price"] = sl_price
                        trade.ml_sl_tp["side"] = side
                        trade.ml_sl_tp["entry"] = entry_rate
                except (TypeError, ValueError):
                    pass

            current_rate = float(dataframe["close"].iloc[-1]) if len(dataframe) > 0 else float(trade.open_rate)
            if current_rate <= 0:
                return None

            # Cegah -2021 immediate trigger
            if (trade.is_short and sl_price <= current_rate) or (not trade.is_short and sl_price >= current_rate):
                return None

            try:
                CustomDataWrapper.set_custom_data(trade.id, "current_sl", float(sl_price))
            except Exception:
                pass

            trade_lev = max(float(getattr(trade, "leverage", 1.0) or 1.0), 1.0)
            rel = stoploss_from_absolute(
                sl_price,
                current_rate=current_rate,
                is_short=trade.is_short,
                leverage=trade_lev,
            )
            return float(rel) if rel is not None and np.isfinite(rel) else None
        except Exception as e:  # noqa: BLE001
            logger.debug("[ML] dynamic SL error %s: %s", pair, e)
            return None

    # =========================================================================
    # [FIX-MAJOR] PARTIAL TP via adjust_trade_position()
    # TP1 (1.5R) → close 30%, TP2 (2.5R) → close 40%, runner ke TP3 (4R)
    # =========================================================================
    def adjust_trade_position(self, trade, current_time: datetime,
                               current_rate: float, current_profit: float,
                               min_stake: float | None, max_stake: float,
                               current_entry_rate: float, current_exit_rate: float,
                               current_entry_profit: float, current_exit_profit: float,
                               **kwargs) -> float | None:
        """
        Partial close di TP1 dan TP2 (MIN_NOTIONAL-aware untuk akun micro & besar).
        Return nilai negatif = reduce position (close sebagian).
        Return None = tidak ada perubahan.
        """
        # Jangan kirim partial close baru saat order exit/adjustment masih pending.
        if getattr(trade, "has_open_orders", False):
            return None

        cur_stake = float(getattr(trade, "stake_amount", 0.0) or 0.0)
        if cur_stake <= 0 or not np.isfinite(cur_stake):
            return None

        if trade.id not in self.partial_tp_done:
            self.partial_tp_done[trade.id] = {"tp1": False, "tp2": False}
            # Recover state dari CustomDataWrapper (persist lintas restart di DB)
            try:
                cd = {d.cd_key: d.value for d in
                      CustomDataWrapper.get_custom_data(trade_id=trade.id)}
                if cd.get("tp1_done"):
                    self.partial_tp_done[trade.id]["tp1"] = True
                if cd.get("tp2_done"):
                    self.partial_tp_done[trade.id]["tp2"] = True
            except Exception:
                pass

        state = self.partial_tp_done[trade.id]

        # Hitung R-multiple saat ini
        pair      = trade.pair
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if len(dataframe) < 1:
            return None

        raw_atr = dataframe["atr"].iloc[-1]
        atr = (
            float(raw_atr)
            if (raw_atr is not None and not pd.isna(raw_atr) and np.isfinite(float(raw_atr)) and float(raw_atr) > 0)
            else (float(current_rate) * 0.01)
        )
        # 1R dari jarak SL yang disimpan saat entry (bukan ATR live yg nyusut).
        # Sumber kebenaran: CustomDataWrapper (DB native) → fallback fb_entry.
        fb_entry = getattr(trade, "fb_entry", {}) or {}
        sl_pct = None
        try:
            cd = {d.cd_key: d.value for d in
                  CustomDataWrapper.get_custom_data(trade_id=trade.id)}
            sl_pct = cd.get("sl_pct")
        except Exception:
            pass
        if not sl_pct:
            sl_pct = fb_entry.get("sl_pct") or getattr(trade, "sl_pct", None)
        if not sl_pct:
            sl_pct = max((self.sl_atr_multiplier * atr) / trade.open_rate, 0.005)
        sl_pct = float(sl_pct)
        one_r  = sl_pct  # 1R dalam fraksi (mis. 0.0157 = 1.57%)

        if one_r <= 0 or not np.isfinite(one_r):
            return None

        # Normalisasi leverage: current_profit Freqtrade Futures sudah dikali leverage,
        # sedangkan one_r (sl_pct) adalah jarak harga unleveraged (1x).
        trade_lev = max(float(getattr(trade, "leverage", 1.0) or 1.0), 1.0)
        unleveraged_profit = current_profit / trade_lev
        r_multiple = unleveraged_profit / one_r
        if not np.isfinite(r_multiple):
            return None

        # Hitung batas margin minimum agar BOTH leg partial close DAN sisa runner >= MIN_NOTIONAL Binance
        min_notional = 5.0
        try:
            if getattr(self, "exchange", None):
                mkt = self.exchange.get_market(pair)
                min_notional = max(5.0, float(mkt.get("limits", {}).get("cost", {}).get("min", 5.0) or 5.0))
        except Exception:
            min_notional = 5.0
        effective_min_stake = max(float(min_stake or 0.0), (min_notional * 1.10) / trade_lev)

        tp1_rrr = float(self.tp1_rrr)
        tp2_rrr = float(self.tp2_rrr)
        atr_ratio = float(dataframe.iloc[-1].get("atr_ratio", 1.0) or 1.0)
        tp1_close_pct = self.tp1_close_pct
        tp2_close_pct = self.tp2_close_pct
        if atr_ratio > 2.0:
            # Volatility-adjusted partials: realize more earlier when the
            # chance of a runner reverting is materially higher.
            tp1_close_pct = min(0.50, tp1_close_pct + 0.10)
            tp2_close_pct = min(0.45, tp2_close_pct + 0.05)

        # TP1: quant-engine calibrated R level → close adaptive percentage
        if not state["tp1"] and r_multiple >= tp1_rrr:
            close_stake = cur_stake * tp1_close_pct
            remaining_stake = cur_stake - close_stake
            if close_stake < effective_min_stake or remaining_stake < effective_min_stake:
                # Akun micro: partial close melanggar MIN_NOTIONAL / menyisakan dust → skip aman, biarkan trailing SL
                logger.debug(
                    "[%s] TP1 partial skipped (micro notional guard: close=%.2f, rem=%.2f < min=%.2f)",
                    pair, close_stake, remaining_stake, effective_min_stake,
                )
                return None
            state["tp1"] = True
            logger.info(f"[{pair}] TP1 hit ({r_multiple:.2f}R) → close {tp1_close_pct:.0%} ({close_stake:.2f} USDT margin)")
            try:
                CustomDataWrapper.set_custom_data(trade.id, "tp1_done", True)
            except Exception:
                pass
            return -close_stake

        # TP2: quant-engine calibrated R level → close adaptive percentage
        if not state["tp2"] and r_multiple >= tp2_rrr:
            close_stake = cur_stake * tp2_close_pct
            remaining_stake = cur_stake - close_stake
            if close_stake < effective_min_stake or remaining_stake < effective_min_stake:
                logger.debug(
                    "[%s] TP2 partial skipped (micro notional guard: close=%.2f, rem=%.2f < min=%.2f)",
                    pair, close_stake, remaining_stake, effective_min_stake,
                )
                return None
            state["tp2"] = True
            logger.info(f"[{pair}] TP2 hit ({r_multiple:.2f}R) → close {tp2_close_pct:.0%} ({close_stake:.2f} USDT margin)")
            try:
                CustomDataWrapper.set_custom_data(trade.id, "tp2_done", True)
            except Exception:
                pass
            return -close_stake

        # Runner berjalan ke TP3 via trailing SL
        return None

    # =========================================================================
    # CUSTOM EXIT
    # =========================================================================
    def custom_exit(self, pair: str, trade, current_time: datetime,
                     current_rate: float, current_profit: float,
                     **kwargs) -> str | None:

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if len(dataframe) < 1:
            return None

        last   = dataframe.iloc[-1]
        atr    = last.get("atr", current_rate * 0.01)
        # 1R = jarak entry→SL yang disimpan saat entry (akurat, ATR-live nyusut).
        # Sumber kebenaran: CustomDataWrapper (DB native) → fallback fb_entry.
        fb_entry = getattr(trade, "fb_entry", {}) or {}
        sl_pct = None
        try:
            cd = {d.cd_key: d.value for d in
                  CustomDataWrapper.get_custom_data(trade_id=trade.id)}
            sl_pct = cd.get("sl_pct")
        except Exception:
            pass
        if not sl_pct:
            sl_pct = fb_entry.get("sl_pct") or getattr(trade, "sl_pct", None)
        if not sl_pct:
            sl_pct = (self.sl_atr_multiplier * atr) / trade.open_rate
            sl_pct = max(float(sl_pct), 0.005)
        sl_pct = float(sl_pct)
        one_r  = sl_pct
        # Normalisasi leverage agar r_mult dan peak_r_mult sama-sama unleveraged.
        trade_lev = max(float(getattr(trade, "leverage", 1.0) or 1.0), 1.0)
        unleveraged_profit = current_profit / trade_lev
        r_mult = unleveraged_profit / one_r if one_r > 0 else 0
        consensus_enabled = os.getenv("EXIT_CONSENSUS_ENABLED", "true").lower() == "true"
        health = {"score": 100.0, "momentum_decay": 0.0, "thesis_valid": True}
        peak_r_mult = max(0.0, r_mult)
        mtf_alignment = float(last.get("mtf_alignment", 1.0) or 1.0)
        # Trade-health telemetry is always safe; exit consensus is opt-in until
        # enough historical calibration exists.
        try:
            peak_rate = float(getattr(trade, "min_rate", 0) or 0) if trade.is_short else float(getattr(trade, "max_rate", 0) or 0)
            peak_profit = ((float(trade.open_rate) - peak_rate) / float(trade.open_rate)
                           if trade.is_short else
                           (peak_rate - float(trade.open_rate)) / float(trade.open_rate))
            peak_r_mult = max(0.0, peak_profit / one_r) if one_r > 0 else r_mult
            health = position_health(
                r_mult, peak_r_mult, str(last.get("regime", "unknown")),
                getattr(trade, "entry_regime", None) or (fb_entry.get("regime") if fb_entry else None),
                mtf_alignment,
            )
            logger.debug("[%s] trade_health=%s", pair, health)
        except Exception as e:
            logger.debug("[%s] trade health skipped: %s", pair, e)

        # ── [NEW] Real daily P&L circuit breaker ──
        # Hitung total P&L USDT dari semua trade yang ditutup hari ini (naive UTC cocok SQLite Trade.close_date)
        try:
            today_start = (
                current_time.astimezone(timezone.utc).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
                if getattr(current_time, "tzinfo", None) is not None
                else current_time.replace(hour=0, minute=0, second=0, microsecond=0)
            )
            closed_today = Trade.get_trades([
                Trade.close_date >= today_start,
                Trade.is_open.is_(False),
            ]).all()
            daily_pnl = sum(
                t.close_profit_abs for t in closed_today
                if t.close_profit_abs is not None
            )
            try:
                total_capital = self.wallets.get_total("USDT")
            except Exception:
                total_capital = 1000.0
            daily_loss_pct = daily_pnl / (total_capital + 1e-10)
            if daily_loss_pct < -self.max_daily_drawdown:
                logger.warning(
                    f"[{pair}] DAILY DRAWDOWN BREAKER: {daily_loss_pct:.2%} loss today"
                )
                return "daily_drawdown_circuit_breaker"
        except Exception as e:
            logger.debug(f"[{pair}] Daily P&L check skipped: {e}")

        # ── [HARDEN] GLOBAL consecutive-loss breaker (portfolio-wide) ──
        # Cegah spiral negatif: kalau sudah rugi N trade beruntun hari ini,
        # stop buka posisi baru (block entry lewat confirm_trade_entry).
        try:
            today_start = (
                current_time.astimezone(timezone.utc).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
                if getattr(current_time, "tzinfo", None) is not None
                else current_time.replace(hour=0, minute=0, second=0, microsecond=0)
            )
            closed_today = Trade.get_trades([
                Trade.close_date >= today_start,
                Trade.is_open.is_(False),
            ]).all()
            # Hitung beruntun dari trade terakhir mundur
            consecutive = 0
            for t in sorted(
                closed_today,
                key=lambda x: (
                    x.close_date.replace(tzinfo=None)
                    if getattr(x.close_date, "tzinfo", None) is not None
                    else x.close_date
                ),
                reverse=True,
            ):
                if t.close_profit_abs is not None and t.close_profit_abs < 0:
                    consecutive += 1
                else:
                    break
            if consecutive >= self.max_consecutive_losses_global:
                logger.warning(
                    f"[{pair}] GLOBAL CONSECUTIVE LOSS BREAKER: {consecutive} rugi beruntun"
                )
                # Set flag di persistor supaya confirm_trade_entry blokir entry baru
                try:
                    self._consecutive_loss_flag = consecutive
                except Exception:
                    pass
        except Exception as e:
            logger.debug(f"[{pair}] Consecutive-loss check skipped: {e}")

        # ── [NEW] Max trade age timeout (flat trade — unleveraged move < 0.3%) ──
        hours_open = (current_time - trade.open_date_utc).total_seconds() / 3600
        if hours_open > self.max_trade_age_hours and abs(unleveraged_profit) < 0.003:
            logger.info(f"[{pair}] TIMEOUT: flat trade {hours_open:.1f}h, unlev_profit {unleveraged_profit:.3%}")
            return "timeout_flat_exit"

        # ── Regime change exit ──
        # [P1] gunakan tactical (1H) untuk exit — 1H flip = exit cepat,
        # jangan nunggu D1 (macro) berbalik (terlambat untuk intraday).
        # Hard tactical flip SELALU aktif (tidak pernah dibungkam oleh consensus).
        regime = last.get("regime", "RANGING")
        regime_tactical = last.get("regime_tactical", regime)
        tp3_rrr = float(self.tp3_rrr)
        regime_exit = (not trade.is_short and regime_tactical == "TRENDING_BEAR") or (trade.is_short and regime_tactical == "TRENDING_BULL")
        if regime_exit:
            return "regime_change_to_bear" if not trade.is_short else "regime_change_to_bull"
        funding_exit = False
        funding = 0.0

        # Funding cost guard while a position is open (adverse direction only).
        # Guard terhadap false trigger pada menit awal: hanya aktif jika
        # (a) trade sudah terbuka >=4 jam dan akumulasi biaya funding memakan >=50% profit
        #     sekaligus >=10 bps notional (atau >=8 jam flat/loss dengan >=20 bps funding burn),
        # ATAU (b) extreme funding spike >=0.10%/8h (~110% APR) saat trade >=1 jam & profit <0.5%.
        if os.getenv("POSITION_RISK_ENABLED", "true").lower() == "true":
            try:
                fetched_funding = _fetch_pair_funding_rate(pair, last_row=last, strategy=self)
                funding = float(fetched_funding) if fetched_funding is not None else 0.0
                adverse = (not trade.is_short and funding > 0) or (trade.is_short and funding < 0)
                stake_amt = abs(float(getattr(trade, "stake_amount", 0.0) or 0.0))
                notional = stake_amt * trade_lev
                elapsed_periods = max(hours_open / 8.0, 0.0)
                funding_cost = notional * abs(funding) * elapsed_periods
                expected_profit = stake_amt * max(current_profit, 0.0)
                if adverse and notional > 0:
                    extreme_spike = abs(funding) >= 0.0010 and hours_open >= 1.0 and unleveraged_profit < 0.005
                    profit_eroded = (
                        hours_open >= 4.0
                        and expected_profit > 0
                        and funding_cost >= max(expected_profit * 0.50, notional * 0.0010)
                    )
                    loss_bleed = (
                        hours_open >= 8.0
                        and unleveraged_profit <= 0.0
                        and funding_cost >= notional * 0.0020
                    )
                    if extreme_spike or profit_eroded or loss_bleed:
                        funding_exit = True
            except Exception as e:
                logger.debug("[%s] funding impact skipped: %s", pair, e)

        if funding_exit:
            return "funding_cost_exceed_exit"

        # ── Reversal kuat (ADX + volume + dual-candle confirmation) ──
        # [UPDATE 2026-08-26] Filter ganda anti-false-signal di 5m:
        #  (A) ADX < 30 → tren lemah/ranging (saat kuat pattern = pullback)
        #  (B) Volume ratio >= 1.3x → konfirmasi institusi, bukan retail noise
        #  (C) Dual-candle confirmation: 2 candle berturut-turut signal reversal
        # Pattern reversal 5m tanpa filter ini false-positive rate tinggi.
        # Lolos ketiganya = reversal kuat, boleh full-exit.
        adx_now = last.get("adx", 25)
        volume_now = float(last.get("volume_ratio", 1.0) or 1.0)
        prev = dataframe.iloc[-2] if len(dataframe) >= 2 else last
        reversal_signal = False

        if current_profit > 0 and float(adx_now or 0) < 30 and volume_now >= 1.3:
            # Konfirmasi 2 candle: pattern sekarang + 1 candle sebelumnya searah
            if not trade.is_short:
                cur_signal = (last.get("engulfing", 0) < 0 or last.get("shooting_star", 0) < 0)
                prev_signal = (prev.get("engulfing", 0) < 0 or prev.get("shooting_star", 0) < 0)
                if cur_signal and prev_signal:
                    reversal_signal = True
            else:
                cur_signal = (last.get("engulfing", 0) > 0 or last.get("hammer", 0) > 0)
                prev_signal = (prev.get("engulfing", 0) > 0 or prev.get("hammer", 0) > 0)
                if cur_signal and prev_signal:
                    reversal_signal = True

        if reversal_signal:
            return "reversal_dual_candle_exit"

        # Multi-signal exit consensus bersifat ADITIF (proteksi dini saat beberapa
        # indikator melemah serentak setelah grace period 15m, tanpa membungkam hard exit).
        if consensus_enabled and hours_open >= 0.25:
            ml_exit = bool(getattr(trade, "ml_exit_signal", False))
            if not ml_exit:
                side_key = "short" if trade.is_short else "long"
                cached_ml = _ml_cached(pair, f"predict:{side_key}")
                if cached_ml:
                    sig_ml = str(cached_ml.get("signal", "HOLD")).upper()
                    if (not trade.is_short and sig_ml == "SELL") or (trade.is_short and sig_ml == "BUY"):
                        ml_exit = True
            weak_thesis = (not bool(health.get("thesis_valid", True))) or (mtf_alignment < 0.4)
            signals = {
                "regime": regime_exit,
                "ml": ml_exit,
                "momentum": float(health.get("momentum_decay", 0.0) or 0.0) > 0.35,
                "reversal": reversal_signal,
                "weak_thesis": weak_thesis,
                "funding": funding_exit,
            }
            consensus_weights = {
                "regime": 0.25,
                "ml": 0.20,
                "momentum": 0.20,
                "reversal": 0.20,
                "weak_thesis": 0.15,
                "funding": 0.10,
            }
            should_exit, score = exit_consensus(
                signals,
                weights=consensus_weights,
                threshold=float(os.getenv("EXIT_CONSENSUS_THRESHOLD", "0.55")),
            )
            if should_exit:
                logger.info("[%s] Exit consensus score %.2f signals=%s", pair, score, signals)
                return "exit_consensus"

        # ── Dynamic TP dari ML MAE/MFE ──
        # Jika model merekomendasikan take_profit spesifik (dari data historis),
        # exit penuh saat harga mencapai level itu. Lebih pintar dari R statis
        # karena menyesuaikan kondisi pasar saat entry.
        ml_tp = getattr(trade, "ml_sl_tp", None)
        if ml_tp and ml_tp.get("take_profit"):
            try:
                tp_price = float(ml_tp["take_profit"])
                if tp_price > 0:
                    if (not trade.is_short and current_rate >= tp_price) or \
                       (trade.is_short and current_rate <= tp_price):
                        logger.info(
                            f"[{pair}] Dynamic TP hit: {current_rate:.4f} "
                            f"(ML TP {tp_price:.4f})"
                        )
                        return "ml_dynamic_tp"
            except (TypeError, ValueError):
                pass

        # ── Hummingbot Strategy V2 Triple-Barrier PositionExecutor check ──
        if os.getenv("TRIPLE_BARRIER_EXECUTOR_ENABLED", "true").lower() == "true" and trade.open_rate:
            try:
                exec_map = getattr(self, "_position_executors", None)
                if exec_map is None:
                    exec_map = {}
                    self._position_executors = exec_map
                ex_key = str(trade.id)
                ex = exec_map.get(ex_key)
                if ex is None:
                    directive = _multi_regime_controller.resolve(
                        regime_macro=str(last.get("regime_macro", "RANGING")),
                        regime_tactical=str(last.get("regime_tactical", "RANGING")),
                        hurst=float(last.get("hurst_1h", 0.5) or 0.5),
                        atr_ratio=float(last.get("atr_ratio", 1.0) or 1.0),
                    )
                    opened_ts = trade.open_date_utc.timestamp() if getattr(trade, "open_date_utc", None) else current_time.timestamp()
                    ex = PositionExecutor(
                        executor_id=ex_key,
                        symbol=pair,
                        side="SHORT" if trade.is_short else "LONG",
                        entry_price=float(trade.open_rate),
                        quantity=float(getattr(trade, "amount", 1.0) or 1.0),
                        opened_at_ts=opened_ts,
                        config=directive.barriers,
                    )
                    exec_map[ex_key] = ex
                tb_dec = ex.evaluate(float(current_rate), current_time.timestamp())
                if tb_dec.action in {"CLOSE_TP", "CLOSE_TIME_LIMIT"}:
                    exec_map.pop(ex_key, None)
                    return f"triple_barrier_{tb_dec.action.lower()}"
            except Exception as _tb_exc:
                logger.debug(f"[{pair}] Triple-barrier executor check skipped: {_tb_exc}")

        # ── TP3 / Full runner exit ──
        if r_mult >= tp3_rrr:
            return "tp3_full_runner_exit"

        # ── Dead zone exit dengan profit kecil (unleveraged > 0.3%) ──
        if last.get("session_dead", 0) == 1 and unleveraged_profit > 0.003:
            return "dead_session_profit_lock"

        return None

    # =========================================================================
    # ADAPTIVE POSITION SIZING
    # =========================================================================
    def custom_stake_amount(self, current_time: datetime, current_rate: float,
                             proposed_stake: float, min_stake: float | None,
                             max_stake: float, entry_tag: str | None,
                             side: str, **kwargs) -> float:
        try:
            total_capital = self.wallets.get_total("USDT")
        except Exception:
            total_capital = proposed_stake * 10

        # Tier risiko berdasarkan ukuran modal
        if total_capital < 10:
            risk_pct = 0.005
        elif total_capital < 100:
            risk_pct = 0.008
        elif total_capital < 1000:
            risk_pct = 0.010
        else:
            risk_pct = 0.010

        if os.getenv("CAPITAL_ALLOCATION_ENABLED", "false").lower() == "true":
            try:
                pair_for_alloc = kwargs.get("pair") or ""
                frame, _ = self.dp.get_analyzed_dataframe(pair_for_alloc, self.timeframe)
                regime = str(frame.iloc[-1].get("regime", "unknown")) if len(frame) else "unknown"
                closed = Trade.get_trades([Trade.is_open.is_(False)]).all()
                pnl = sum(float(t.close_profit_abs or 0) for t in closed)
                drawdown = max(0.0, -pnl / max(float(total_capital), 1e-9))
                risk_pct *= exposure_multiplier(drawdown, regime)
            except Exception as e:
                logger.debug("Capital allocation skipped: %s", e)

        risk_amount = total_capital * risk_pct

        pair = kwargs.get("pair", "BTCUSDT")
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        _sizing_sl_pct: float | None = None
        _sizing_lev: float | None = None

        if len(dataframe) > 0:
            last       = dataframe.iloc[-1]
            atr        = last.get("atr", current_rate * 0.01)
            atr_ratio  = last.get("atr_ratio", 1.0)
            conf_key   = "conf_score_long" if side == "long" else "conf_score_short"
            confluence = last.get(conf_key, 75)

            # Position sizing berbasis risiko, leverage-aware.
            # Kerugian saat SL = stake_margin x leverage x sl_pct, jadi
            # stake_margin = risk_budget / (sl_pct x leverage).
            # (Rumus lama tidak membagi leverage sehingga risiko aktual
            # = leverage x risiko yang dimaksud: 1% niat -> 3,75-5% aktual
            # pada leverage 5x, selalu ditolak risk-gateway cap 2%.)
            # Sisihkan buffer biaya (fee + slippage + funding) dari budget.
            risk_per_unit = max(atr * self.sl_atr_multiplier, current_rate * 0.01)
            # Sizing memakai jarak SL efektif aktual (termasuk struktural &
            # floor 1,5%), bukan hanya ATR — konsisten dengan SL yang
            # benar-benar dipasang dan risiko yang divalidasi gateway.
            try:
                _sizing_sl_pct, _sizing_sl_raw = self._effective_initial_sl_pct(
                    last, current_rate, side
                )
            except Exception:
                _sizing_sl_pct = risk_per_unit / current_rate
            try:
                _lev_raw = float(self.leverage(
                    pair, current_time, current_rate,
                    proposed_leverage=5.0, max_leverage=5.0,
                    entry_tag=entry_tag, side=side,
                ))
            except Exception:
                _lev_raw = 5.0  # asumsi konservatif = policy max leverage
            # Bulatkan ke atas: exchange memakai leverage integer; sizing
            # dengan leverage lebih besar tidak pernah melebihi budget risiko.
            import math as _math
            _sizing_lev = max(1.0, float(_math.ceil(_lev_raw)))
            _cost_buffer = float(os.getenv("SIZING_COST_BUFFER_PCT", "0.10"))
            _effective_risk = risk_amount * max(0.0, 1.0 - _cost_buffer)
            base_stake = _effective_risk / (_sizing_sl_pct * _sizing_lev + 1e-10)

            # Volatility adjustment
            if   atr_ratio > 2.0: vol_mult = 0.5
            elif atr_ratio > 1.5: vol_mult = 0.75
            elif atr_ratio < 0.5: vol_mult = 1.25
            else:                  vol_mult = 1.0

            # Confluence adjustment
            if   confluence >= 90: conf_mult = 1.00
            elif confluence >= 75: conf_mult = 0.75
            else:                  conf_mult = 0.50

            # [FIX] min_rrr validation — cek apakah RR tercapai
            # Estimasi TP (2R) vs SL (1R) dari ATR
            sl_pct = _sizing_sl_pct
            tp_pct = sl_pct * self.min_rrr
            # Jika ATR ratio terlalu besar, TP mungkin tidak realistis
            if tp_pct > 0.15:  # TP > 15% dari harga → skip
                logger.info(f"[{pair}] Stake rejected: TP {tp_pct:.1%} too large (ATR ratio {atr_ratio:.2f})")
                return min_stake if min_stake else 1.0

            # Streak adjustment
            streak_mult = 1.0
            losses = self.consecutive_losses.get(pair, 0)
            if   losses >= 5: return min_stake if min_stake else 1.0
            elif losses >= 3: streak_mult = 0.50
            elif losses >= 2: streak_mult = 0.75

            # Opt-in FinRL adaptive sizing multiplier: ONLY uses a verified offline-trained
            # frozen checkpoint (never random initial weights); invalid/missing -> neutral 1.0.
            rl_mult = 1.0
            if os.getenv("RL_ADAPTIVE_SIZING_ENABLED", "false").lower() == "true":
                try:
                    global _rl_sizing_policy, _rl_policy_checked_path
                    artifact_path = (os.getenv("RL_POLICY_ARTIFACT_PATH") or "").strip()
                    expected_sha = (os.getenv("RL_POLICY_ARTIFACT_SHA256") or "").strip() or None
                    if artifact_path != _rl_policy_checked_path:
                        _rl_sizing_policy = load_verified_policy(
                            artifact_path, expected_obs_dim=6, expected_sha256=expected_sha
                        )
                        _rl_policy_checked_path = artifact_path
                        if _rl_sizing_policy is None:
                            logger.warning(
                                "[%s] RL_ADAPTIVE_SIZING_ENABLED=true but artifact '%s' is missing/untrained/invalid — using neutral 1.0x",
                                pair, artifact_path,
                            )
                    if _rl_sizing_policy is not None:
                        feat_vec = [
                            (float(last.get("rsi_14", 50.0) or 50.0) - 50.0) / 50.0,
                            float(last.get("adx", 20.0) or 20.0) / 50.0,
                            float(atr_ratio) - 1.0,
                            float(last.get("qlib_kmid2", 0.0) or 0.0),
                            float(last.get("mtf_alignment", 0.0) or 0.0),
                            min(float(last.get("volume_ratio", 1.0) or 1.0), 5.0) - 1.0,
                        ]
                        rl_mult = _rl_sizing_policy.sizing_multiplier(
                            feat_vec, side=side, min_mult=0.60, max_mult=1.25
                        )
                except Exception as _rl_exc:
                    logger.debug(f"[{pair}] FinRL sizing skipped (neutral 1.0x): {_rl_exc}")

            # Hummingbot MultiRegimeController size scaling (trend=1.0, maker=0.65, standby=0.25 floor)
            regime_mult = 1.0
            if os.getenv("MULTI_REGIME_CONTROLLER_ENABLED", "true").lower() == "true":
                try:
                    directive = _multi_regime_controller.resolve(
                        regime_macro=str(last.get("regime_macro", "RANGING")),
                        regime_tactical=str(last.get("regime_tactical", "RANGING")),
                        hurst=float(last.get("hurst_1h", 0.5) or 0.5),
                        atr_ratio=float(atr_ratio or 1.0),
                    )
                    if directive.size_scale > 0:
                        regime_mult = directive.size_scale
                    else:
                        regime_mult = 0.25
                except Exception as _mr_exc:
                    logger.debug(f"[{pair}] MultiRegimeController sizing skipped: {_mr_exc}")

            final_stake = base_stake * vol_mult * conf_mult * streak_mult * rl_mult * regime_mult

            # Opt-in QuantConnect LEAN crypto sector exposure cap
            if os.getenv("LEAN_SECTOR_CAP_ENABLED", "false").lower() == "true" and total_capital > 0:
                try:
                    max_sec_w = float(os.getenv("LEAN_MAX_SECTOR_WEIGHT", "0.45"))
                    open_trades = Trade.get_trades([Trade.is_open.is_(True)]).all()
                    targets = [
                        PortfolioTarget(
                            symbol=t.pair,
                            target_weight=float(t.stake_amount or 0.0) / float(total_capital),
                            reason="open_position",
                        )
                        for t in open_trades
                    ]
                    cand_w = final_stake / float(total_capital)
                    targets.append(
                        PortfolioTarget(symbol=pair, target_weight=cand_w, reason="candidate")
                    )
                    sec_model = MaximumSectorExposureRiskManagementModel(max_sector_weight=max_sec_w)
                    sec_report = sec_model.manage_risk(
                        PortfolioState(equity=float(total_capital), prices={pair: float(current_rate)}),
                        targets,
                    )
                    for adj in sec_report.targets:
                        if adj.symbol == pair and adj.reason.startswith("candidate"):
                            final_stake = min(final_stake, abs(adj.target_weight) * float(total_capital))
                            break
                except Exception as _lean_exc:
                    logger.debug(f"[{pair}] LEAN sector cap skipped: {_lean_exc}")
        else:
            final_stake = total_capital * risk_pct

        min_s = min_stake if min_stake else 1.0
        final = max(min_s, min(final_stake, max_stake))

        # ── Micro-account floor ──
        # Dengan modal kecil (<$50), risk-based sizing menghasilkan stake di bawah
        # minNotional exchange ($5) → order akan ditolak Binance. Floor ke margin
        # minimum (minNotional ÷ leverage) agar order bisa jalan tanpa menolak
        # leverage. Contoh: minNotional $5 @ 5x → margin minimum $1.
        try:
            min_notional = 5.0  # Binance USDT-M futures default
            # Coba ambil dari exchange kalau tersedia (get_market sudah ada)
            if hasattr(self, "exchange") and self.exchange:
                mkt = self.exchange.get_market(pair)
                min_notional = float(mkt.get("limits", {}).get("cost", {}).get("min", 5.0))
            # Leverage aktual dari metode leverage() — floor dibagi leverage
            # biar margin minimum konsisten dengan notional minimum exchange.
            try:
                lev = self.leverage(pair, current_time, current_rate,
                                    proposed_leverage=5.0, max_leverage=5.0,
                                    entry_tag=entry_tag, side=side)
                lev = max(lev, 1.0)
            except Exception:
                lev = 1.0
            # +15% buffer agar pembulatan stepSize tidak bikin notional jatuh di bawah $5 (-4164)
            min_margin = (min_notional * 1.15) / lev
            final = min(max_stake, max(final, min_margin))
        except Exception as e:  # noqa: BLE001
            logger.debug(f"[{pair}] Min-notional floor skipped: {e}")

        # ── Post-sizing risk validation ──
        # Selaras policy risk-gateway (risk_per_trade_pct, default 2% equity)
        # dengan headroom 10% untuk pembulatan quantity/fee. Risk-gateway
        # tetap otoritas akhir; cap ini mencegah strategi meminta risiko
        # di atas policy sejak awal.
        if _sizing_sl_pct and _sizing_lev and total_capital > 0:
            try:
                _policy_pct = self._policy_risk_pct()
            except Exception:
                _policy_pct = float(os.getenv("RISK_PER_TRADE_PCT", "0.02"))
            _gateway_cap = total_capital * _policy_pct * 0.90
            _max_stake_by_risk = _gateway_cap / (_sizing_sl_pct * _sizing_lev)
            if final > _max_stake_by_risk:
                logger.info(
                    f"[{pair}] Stake capped by risk policy: {final:.2f} -> "
                    f"{_max_stake_by_risk:.2f} (risk cap {_gateway_cap:.2f} USDT)"
                )
                final = _max_stake_by_risk
            if final < min_s and min_s > _max_stake_by_risk:
                # Stake minimum exchange pun melanggar cap risiko:
                # skip entry, jangan paksa min_stake.
                logger.info(
                    f"[{pair}] Min stake {min_s:.2f} exceeds risk-capped stake "
                    f"{_max_stake_by_risk:.2f} - skip entry"
                )
                return 0.0

        return max(min_s, final)

    # =========================================================================
    # ADAPTIVE LEVERAGE
    # =========================================================================
    def leverage(self, pair: str, current_time: datetime, current_rate: float,
                 proposed_leverage: float, max_leverage: float,
                 entry_tag: str | None, side: str) -> float:
        try:
            total_capital = self.wallets.get_total("USDT")
        except Exception:
            total_capital = 100.0

        if   total_capital < 100:  base_lev = 5.0
        elif total_capital < 1000: base_lev = 4.0
        else:                      base_lev = 5.0

        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if len(dataframe) > 0:
            atr_ratio = dataframe["atr_ratio"].iloc[-1]
            if   atr_ratio > 2.0: base_lev = max(1.0, base_lev * 0.5)
            elif atr_ratio > 1.5: base_lev = max(1.0, base_lev * 0.75)

        return min(base_lev, max_leverage, 5.0)

    # =========================================================================
    # CONFIRM ENTRY — validation pipeline lengkap (v2.4)
    # =========================================================================
    def confirm_trade_entry(self, pair: str, order_type: str, amount: float,
                             rate: float, time_in_force: str,
                             current_time: datetime, entry_tag: str | None,
                             side: str, **kwargs) -> bool:
        try:
            return self._confirm_trade_entry(pair, order_type, amount, rate, time_in_force, current_time, entry_tag, side)
        except Exception:
            logger.exception("[%s] Entry confirmation failed. Blocking entry.", pair)
            return False

    def _confirm_trade_entry(self, pair: str, order_type: str, amount: float,
                              rate: float, time_in_force: str,
                              current_time: datetime, entry_tag: str | None,
                              side: str) -> bool:
        use_runtime_services = not _is_offline_run(self)
        dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        # Butuh cukup data untuk indikator matang. 250 candle 5m = 20+ jam —
        # terlalu lama untuk mulai trade. Turunkan ke 100 (8 jam) agar bot
        # mulai lebih cepat, indikator EMA200/ADX sudah cukup stabil.
        if len(dataframe) < 100:
            return False

        last      = dataframe.iloc[-1]
        conf_key  = "conf_score_long" if side == "long" else "conf_score_short"
        conf      = last.get(conf_key, 0)
        atr_ratio = last.get("atr_ratio", 1.0)
        atr       = last.get("atr", rate * 0.01)
        confluence_threshold = float(self.min_confluence_score)
        sl_multiplier = float(self.sl_atr_multiplier)
        sl_dist   = sl_multiplier * atr
        # Floor SL 0.5% — konsisten dengan custom_stoploss. ATR 5m pair murah
        # bisa sangat kecil, SL terlalu rapat → noise & fee makan RR.
        sl_dist   = max(sl_dist, rate * 0.01)
        sl_pct    = sl_dist / rate

        # ── 1. Confluence check ──
        if conf < confluence_threshold:
            logger.info(f"[{pair}] REJECTED: confluence {conf} < {confluence_threshold}")
            return False

        # ── 1b. ML confirmation check (fail-CLOSED) ──
        # [HARDEN] Fail-closed: kalau model-inference down/error/timeout,
        # entry DIBLOKIR. ML adalah konfirmasi penting; masuk tanpa ML saat
        # market tidak normal = risiko loss-streak (persis akar masalah lama).
        # NOTE: di backtest/hyperopt ML nonaktif → gate di-skip, bukan fail-closed
        # (kalau tidak, semua entry keblokir karena _fetch_ml_prediction
        # return None saat ML disabled).
        # HOLD default saat ML disabled / tidak tersedia → tidak memblokir entry.
        ml_signal = "HOLD"
        ml_prob   = 0.5
        if _ml_enabled(self):
            ml_result = _fetch_ml_prediction(pair, dataframe, side, self)
            if ml_result is None:
                logger.info(
                    f"[{pair}] REJECTED: ML service unavailable (fail-closed) — "
                    f"entry blocked sampai ML respons"
                )
                return False
            ml_signal = str(ml_result.get("signal", "HOLD")).upper()
            ml_prob   = float(ml_result.get("probability", 0.5))
        if side == "long" and ml_signal == "SELL":
            logger.info(
                f"[{pair}] REJECTED: ML signal SELL (prob {ml_prob:.2f}) vs long intent"
            )
            return False
        if side == "short" and ml_signal == "BUY":
            logger.info(
                f"[{pair}] REJECTED: ML signal BUY (prob {ml_prob:.2f}) vs short intent"
            )
            return False

        # ── 6b. Predictive liquidity telemetry (fail-open) ──
        # Liquidity clustering dari swing highs/lows → entry zone proximity.
        # HANYA telemetry (log), tidak memblokir entry — diukur dulu apakah
        # ada sinyal prediktif sebelum dijadikan hard gate.
        if PREDICTIVE_LAYER_ENABLED:
            try:
                _highs = dataframe["high"].tail(50).tolist()
                _lows  = dataframe["low"].tail(50).tolist()
                _levels = liquidity_levels(_highs, _lows, tolerance=0.001)
                if _levels:
                    _near = min(_levels, key=lambda x: abs(float(x) - rate))
                    _dist_pct = abs(float(_near) - rate) / rate
                    if _dist_pct is not None and _dist_pct <= 0.003:
                        logger.info(
                            f"[{pair}] predictive-liquidity: entry {rate:.4f} near "
                            f"swing zone {float(_near):.4f} (Δ {_dist_pct:.2%}) — telemetry only"
                        )
            except Exception as exc:
                logger.debug(f"[{pair}] predictive liquidity telemetry skipped: {exc}")

        # ── 6c. Measured-move TP telemetry (fail-open) ──
        if PREDICTIVE_LAYER_ENABLED:
            try:
                _ph = last.get("r1", last.get("r2", rate * 1.02))
                _pl = last.get("s1", last.get("s2", rate * 0.98))
                _mm = measured_move(float(_ph), float(_pl), breakout_up=(side == "long"))
                _mm_dist = abs(float(_mm) - rate) / rate
                logger.info(
                    f"[{pair}] predictive measured-move TP ≈ {float(_mm):.4f} "
                    f"(Δ {_mm_dist:.2%}) side={side} — telemetry only"
                )
            except Exception as exc:
                logger.debug(f"[{pair}] measured-move telemetry skipped: {exc}")

        # ── 2. Dead zone & FOMO lock ──
        if last.get("session_dead", 0) == 1:
            return False
        if last.get("fomo_lock", 0) == 1:
            return False

        # ── 3. Extreme volatility ──
        if atr_ratio > 3.0:
            logger.info(f"[{pair}] REJECTED: ATR ratio {atr_ratio:.2f} (extreme)")
            return False

        # ── 4. Consecutive loss streak ──
        if self.consecutive_losses.get(pair, 0) >= 5:
            logger.warning(f"[{pair}] REJECTED: 5 consecutive losses — strategy halted")
            return False

        # ── 4b. [HARDEN] GLOBAL loss breaker (harian) ──
        # Hitung loss beruntun HARI INI (00:00 UTC s.d. sekarang) dari DB.
        # Normalisasi tzinfo -> naive UTC agar cocok dengan kolom SQLite Trade.close_date.
        try:
            from datetime import timezone as _tz
            today_start = (
                current_time.astimezone(_tz.utc).replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
                if getattr(current_time, "tzinfo", None) is not None
                else current_time.replace(hour=0, minute=0, second=0, microsecond=0)
            )
            closed_today = Trade.get_trades([
                Trade.close_date >= today_start,
                Trade.is_open.is_(False),
            ]).all()
            consecutive_today = 0
            for t in sorted(
                closed_today,
                key=lambda x: (
                    x.close_date.replace(tzinfo=None)
                    if getattr(x.close_date, "tzinfo", None) is not None
                    else x.close_date
                ),
                reverse=True,
            ):
                if t.close_profit_abs is not None and t.close_profit_abs < 0:
                    consecutive_today += 1
                else:
                    break
            if consecutive_today >= self.max_consecutive_losses_global:
                logger.warning(
                    f"[{pair}] REJECTED: GLOBAL consecutive-loss breaker aktif "
                    f"({consecutive_today} losses hari ini) — entry blocked"
                )
                return False
        except Exception as exc:
            logger.debug(f"[{pair}] Global loss breaker check skipped: {exc}")

        # ── 5. Fee-aware RR check ──
        # Round-trip fee = 2x taker fee (entry + exit)
        fee_cost = 2 * EXCHANGE_TAKER_FEE
        if side == "long":
            potential_tp = last.get("r2", rate * (1 + sl_pct * self.min_rrr))
        else:
            potential_tp = last.get("s2", rate * (1 - sl_pct * self.min_rrr))
        gross_rr = abs(potential_tp - rate) / (sl_dist + 1e-10)
        # RR efektif setelah fee (SL juga kena fee, jadi net_sl_pct += fee)
        net_sl_pct = sl_pct + fee_cost
        net_tp_pct = abs(potential_tp - rate) / rate - fee_cost
        estimated_rr = net_tp_pct / (net_sl_pct + 1e-10)
        if estimated_rr < self.min_rrr:
            logger.info(
                f"[{pair}] REJECTED: fee-adjusted RR {estimated_rr:.2f} < {self.min_rrr} "
                f"(gross RR {gross_rr:.2f}, fee {fee_cost:.3%})"
            )
            return False

        # ── 5b. [RISK-CAP] Structure-implied SL cap ──
        # Hitung implied SL dari struktur swing (SAMA dgn custom_stoploss L2).
        # Kalau struktur terlalu jauh → implied SL > cap → setup tak cocok utk
        # ukuran akun ini. Tolak DI SINI, jangan buka posisi lalu pasang SL lebar
        # (akar anomali MUBARAK/ACU). Emergency-loosen (×1.5 restart) beda konteks
        # — itu darurat teknis di custom_stoploss, di-handle terpisah + alert.
        struct_pad = max(sl_dist * 0.35, rate * 0.0025)
        if side == "long":
            swing = last.get("swing_low5")
            implied_sl_dist = (rate - (float(swing) - struct_pad)) if swing is not None and not pd.isna(swing) else sl_dist
        else:
            swing = last.get("swing_high5")
            implied_sl_dist = ((float(swing) + struct_pad) - rate) if swing is not None and not pd.isna(swing) else sl_dist
        implied_sl_pct = max(implied_sl_dist, sl_dist) / rate
        if implied_sl_pct > self.max_entry_sl_pct:
            logger.info(
                f"[{pair}] REJECTED: implied SL {implied_sl_pct:.2%} > cap "
                f"{self.max_entry_sl_pct:.2%} (struktur swing terlalu jauh — "
                f"setup tak cocok utk ukuran akun)"
            )
            return False

        # ── 6. Liquidation price check (MMR-aware) ──
        # Pastikan SL terlebar (termasuk structure swing SL) berada SEBELUM harga likuidasi Binance isolated
        try:
            leverage = max(
                1.0,
                float(self.leverage(
                    pair=pair, current_time=current_time, current_rate=rate,
                    proposed_leverage=3.0, max_leverage=5.0,
                    entry_tag=entry_tag, side=side
                )),
            )
            effective_sl_dist = max(sl_dist, implied_sl_dist)
            base_sym = pair.split("/")[0].replace(":", "").upper()
            mmr = 0.005 if base_sym in {"BTC", "ETH", "BTCUSDT", "ETHUSDT"} else 0.015
            if side == "long":
                liq_price = rate * (1.0 - 1.0 / leverage) / max(1.0 - mmr, 0.5)
                sl_price = rate - effective_sl_dist
                if sl_price <= 0 or sl_price <= liq_price:
                    logger.warning(
                        f"[{pair}] REJECTED: SL {sl_price:.4f} at or below MMR-adjusted liq price "
                        f"{liq_price:.4f} (lev {leverage}x, mmr {mmr:.2%})"
                    )
                    return False
            else:
                liq_price = rate * (1.0 + 1.0 / leverage) / (1.0 + mmr)
                sl_price = rate + effective_sl_dist
                if sl_price >= liq_price:
                    logger.warning(
                        f"[{pair}] REJECTED: SL {sl_price:.4f} at or above MMR-adjusted liq price "
                        f"{liq_price:.4f} (lev {leverage}x, mmr {mmr:.2%})"
                    )
                    return False
        except Exception as e:
            logger.debug(f"[{pair}] Liquidation check skipped: {e}")

        # ── 7. Real funding rate check via market-data-gateway / Exchange API ──
        try:
            funding_rate = _fetch_pair_funding_rate(pair, last_row=last, strategy=self) if use_runtime_services else None
            if funding_rate is not None:
                # funding rate > 0.05% per 8h = cost signifikan untuk long
                if side == "long" and funding_rate > 0.0005:
                    logger.info(
                        f"[{pair}] REJECTED long: funding rate {funding_rate:.4%} too high (cost)"
                    )
                    return False
                if side == "short" and funding_rate < -0.0005:
                    logger.info(
                        f"[{pair}] REJECTED short: funding rate {funding_rate:.4%} negative (cost)"
                    )
                    return False
            else:
                raise AttributeError("funding rate not available")
        except Exception:
            # Fallback: pakai ATR% proxy jika exchange API tidak tersedia
            atr_pct = last.get("atr_pct", 1.0)
            if atr_pct < 0.3:
                logger.info(
                    f"[{pair}] REJECTED: ATR {atr_pct:.2f}% too small vs estimated funding"
                )
                return False

        # ── 8. Computed correlation guard (Supreme Math Edition) ──
        # Hitung Pearson correlation real-time antara candidate pair dan open positions
        try:
            open_trades = Trade.get_trades([Trade.is_open.is_(True)]).all()
            if open_trades:
                cand_df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
                cand_returns = cand_df["close"].pct_change().dropna().tail(50).tolist() if len(cand_df) >= 20 else []

                high_corr_found = False
                for t in open_trades:
                    if t.pair == pair:
                        continue
                    t_df, _ = self.dp.get_analyzed_dataframe(t.pair, self.timeframe)
                    t_returns = t_df["close"].pct_change().dropna().tail(50).tolist() if len(t_df) >= 20 else []
                    if cand_returns and t_returns:
                        corr_val = pearson(cand_returns, t_returns)
                        if corr_val >= 0.85:
                            logger.info(
                                f"[{pair}] REJECTED: high computed correlation r={corr_val:.2f} "
                                f"with open position {t.pair} (max 0.85)"
                            )
                            return False
                    else:
                        # Fallback ke cluster btc jika data return kurang
                        btc_cluster = {"BTC", "ETH", "BNB", "SOL", "XRP"}
                        b_cand = pair.split("/")[0].split(":")[0]
                        b_open = t.pair.split("/")[0].split(":")[0]
                        if b_cand in btc_cluster and b_open in btc_cluster:
                            high_corr_found = True

                if high_corr_found:
                    correlated_count = sum(
                        1 for t in open_trades
                        if t.pair.split("/")[0].split(":")[0] in {"BTC", "ETH", "BNB", "SOL", "XRP"}
                    )
                    if correlated_count >= self.max_correlated_open:
                        logger.info(
                            f"[{pair}] REJECTED: {correlated_count} correlated cluster positions open "
                            f"(max {self.max_correlated_open})"
                        )
                        return False
        except Exception as e:
            logger.debug(f"[{pair}] Correlation check skipped: {e}")

        logger.info(
            f"[{pair}] CONFIRMED: side={side}, conf={conf:.0f}, "
            f"atr_ratio={atr_ratio:.2f}, fee_adj_rr={estimated_rr:.2f}"
        )

        # ── [ORDERBOOK-GATE] Hummingbot L2 OrderBook VWAP + Micro-Price + OBI ──
        # I(t) = (B-A)/(B+A). Always recorded; rejection controlled by ORDERBOOK_GATE_ENABLED.
        try:
            book = self.dp.orderbook(pair, 10) if use_runtime_services else None
            if book and book.get("bids") and book.get("asks"):
                l2 = L2OrderBook(symbol=pair, venue="binance")
                l2.apply_snapshot(book["bids"], book["asks"])
                imb = l2.order_book_imbalance(depth=10)
                vwap_res = l2.get_vwap_for_volume(is_buy=(side == "long"), volume=float(amount))
                micro_px = l2.micro_price()
                spread_bps = l2.spread_bps
                bid_vol = sum(float(b[1]) for b in book["bids"])
                ask_vol = sum(float(a[1]) for a in book["asks"])
                side_ok = (side == "long" and imb > 0) or (side == "short" and imb < 0)
                logger.info(
                    f"[ORDERBOOK-PROBE] [{pair}] I(t)={imb:+.3f} "
                    f"({'side-aligned' if side_ok else 'CONTRA'}) | spread={spread_bps:.2f}bps "
                    f"vwap_slip={vwap_res.slippage_bps:.2f}bps micro={micro_px:.4f} "
                    f"| bids={bid_vol:.2f} asks={ask_vol:.2f}"
                )
                if not hasattr(self, "_pending_imbalance") or self._pending_imbalance is None:
                    self._pending_imbalance = {}
                self._pending_imbalance[pair] = {
                    "imb": float(imb),
                    "spread_bps": round(float(spread_bps), 4),
                    "vwap_slippage_bps": round(float(vwap_res.slippage_bps), 4),
                    "vwap_estimated_price": float(vwap_res.vwap_price),
                    "micro_price": float(micro_px),
                    "sector": resolve_crypto_sector(pair),
                    "ts": str(current_time),
                }
                if os.getenv("ORDERBOOK_GATE_ENABLED", "false").lower() == "true":
                    min_imb = float(os.getenv("ORDERBOOK_GATE_MIN_IMBALANCE", "0.08"))
                    max_slip = float(os.getenv("ORDERBOOK_MAX_SLIPPAGE_BPS", "0"))
                    if abs(imb) >= min_imb and not side_ok:
                        logger.info(f"[{pair}] REJECTED: orderbook imbalance contra intent ({imb:+.3f})")
                        return False
                    if max_slip > 0 and vwap_res.slippage_bps > max_slip:
                        logger.info(
                            f"[{pair}] REJECTED: L2 VWAP slippage {vwap_res.slippage_bps:.2f}bps > {max_slip:.2f}bps"
                        )
                        return False
        except Exception as e:
            logger.debug(f"[{pair}] orderbook probe skipped: {e}")

        # ── 8. Risk Gateway validation (fail-closed di live/dry, skip di backtest) ──
        if use_runtime_services:
            # Rejection cooldown: sinyal yang sama dalam candle 5m yang sama
            # tidak divalidasi ulang ke risk-gateway. Tanpa ini, penolakan
            # di-retry setiap iterasi bot (~1 detik) selama sinyal persisten
            # (659 penolakan = retry beberapa sinyal, bukan sinyal unik).
            # Candle baru = kondisi baru = validasi ulang penuh.
            _candle_key = current_time.replace(
                minute=current_time.minute - current_time.minute % 5,
                second=0, microsecond=0,
            )
            _rej_cache = getattr(self, "_risk_reject_cache", None)
            if _rej_cache is None:
                _rej_cache = self._risk_reject_cache = {}
            _rej_key = (pair, side)
            _prev_rej = _rej_cache.get(_rej_key)
            if _prev_rej and _prev_rej[0] == _candle_key:
                logger.debug(
                    f"[{pair}] Entry suppressed by rejection cooldown "
                    f"(candle {_candle_key:%H:%M}, reason: {_prev_rej[1]})"
                )
                return False
            try:
                import uuid as _uuid
                from urllib.request import Request as _Req, urlopen as _urlopen
                RISK_GATEWAY_URL = os.getenv("RISK_GATEWAY_URL", "http://risk-gateway:8000")
                _p_up = str(pair).upper().strip()
                if "/" in _p_up:
                    _base, _rest = _p_up.split("/", 1)
                    _quote = _rest.split(":", 1)[0] if ":" in _rest else _rest
                    _norm_pair = (_base + _quote).replace(":", "")
                else:
                    _clean_p = _p_up.replace(":", "")
                    _norm_pair = _clean_p if _clean_p.endswith("USDT") else f"{_clean_p}USDT"
                # stop_loss payload = SL awal efektif aktual (ATR + struktural
                # + floor 1,5%, cap max_entry_sl_pct) agar risiko yang
                # dihitung gateway = risiko SL yang benar-benar dipasang.
                try:
                    _eff_sl_pct, _eff_sl_raw = self._effective_initial_sl_pct(last, rate, side)
                    _eff_sl_dist = _eff_sl_pct * rate
                except Exception:
                    _eff_sl_dist = min(
                        max(sl_dist, rate * 0.015),
                        rate * float(self.max_entry_sl_pct),
                    )
                _stop_loss = float(rate - _eff_sl_dist) if side == "long" else float(rate + _eff_sl_dist)
                if _stop_loss <= 0:
                    logger.warning(f"[{pair}] REJECTED: invalid non-positive stop_loss {_stop_loss}")
                    return False
                _trade_id = f"{_norm_pair}_{current_time.strftime('%Y%m%d%H%M%S')}_{_uuid.uuid4().hex[:6]}"
                _side = "buy" if side == "long" else "sell"
                try:
                    _lev = int(round(self.leverage(
                        pair=pair, current_time=current_time, current_rate=rate,
                        proposed_leverage=5.0, max_leverage=5.0,
                        entry_tag=entry_tag, side=side,
                    )))
                except Exception:
                    _lev = 3
                intent = {
                    "trade_id": _trade_id,
                    "client_order_id": _trade_id,
                    "strategy_version": "AITradingStrategy",
                    "config_version": "freqtrade",
                    "pair": _norm_pair,
                    "side": _side,
                    "order_type": "limit",
                    "amount": float(amount),
                    "price": float(rate),
                    "leverage": max(1, _lev),
                    "margin_mode": "isolated",
                    "stop_loss": _stop_loss,
                    "timeframe": self.timeframe,
                    "trade_mode": "live" if _runmode(self) == "live" or self.config.get("dry_run") is False else "dry_run",
                }
                if intent["trade_mode"] == "dry_run":
                    intent["paper_equity"] = str(self.wallets.get_total(self.config.get("stake_currency", "USDT")))
                req = _Req(
                    f"{RISK_GATEWAY_URL}/validate",
                    data=json.dumps(intent).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with _urlopen(req, timeout=3) as resp:  # noqa: S310
                    if resp.status != 200:
                        logger.warning(f"[{pair}] risk-gateway returned {resp.status} - FAIL CLOSED")
                        _rej_cache[_rej_key] = (_candle_key, f"gateway_http_{resp.status}")
                        return False
                    result = json.loads(resp.read().decode("utf-8"))
                    decision = result.get("decision", "rejected")
                    if decision != "approved":
                        reason = result.get("reason", "unknown")
                        logger.info(f"[{pair}] REJECTED by risk-gateway: {reason}")
                        _rej_cache[_rej_key] = (_candle_key, str(reason)[:160])
                        return False
                    logger.info(f"[{pair}] APPROVED by risk-gateway")
                    _rej_cache.pop(_rej_key, None)
            except Exception as e:
                logger.warning(f"[{pair}] risk-gateway error: {e} - FAIL CLOSED")
                _rej_cache[_rej_key] = (_candle_key, "gateway_unavailable")
                return False

        return True

    # =========================================================================
    # [FASE 1 FEEDBACK LOOP] order_filled — dual-write trade outcome saat exit
    # Freqtrade 2026.3: order_filled(self, pair, trade, order, current_time)
    # dipanggil setiap kali sebuah order TERISI (entry maupun exit).
    # Kita hanya emit saat trade sudah benar-benar tertutup (exit fill terakhir).
    # =========================================================================
    def order_filled(self, pair: str, trade, order, current_time: datetime,
                     **kwargs) -> None:
        if _is_offline_run(self):
            return
        try:
            trade_mode = "live" if _runmode(self) == "live" or self.config.get("dry_run") is False else "dry_run"
            feature_version = os.getenv("FEATURE_VERSION", "v1.0")
            # Entry fill adalah titik pertama ketika objek trade sudah
            # persisten. Snapshot kondisi entry disimpan di sini dengan skema
            # kontrak fitur side_profit_v1 yang identik dengan model-inference.
            if trade.is_open:
                if not getattr(trade, "fb_entry", None):
                    dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
                    if len(dataframe):
                        self._capture_entry_feedback(pair, trade, dataframe, current_time=current_time)
                # Verifikasi risiko aktual pasca-fill: quantity & harga fill
                # nyata x jarak SL efektif, dibandingkan cap policy.
                try:
                    _df, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
                    _eff_pct, _ = self._effective_initial_sl_pct(
                        _df.iloc[-1] if len(_df) else None,
                        float(trade.open_rate),
                        "short" if trade.is_short else "long",
                    )
                    _actual_risk = float(trade.amount) * float(trade.open_rate) * _eff_pct
                    _equity = float(self.wallets.get_total(
                        self.config.get("stake_currency", "USDT")))
                    _cap = _equity * self._policy_risk_pct()
                    CustomDataWrapper.set_custom_data(
                        trade.id, "actual_risk_usdt", float(_actual_risk))
                    CustomDataWrapper.set_custom_data(
                        trade.id, "risk_policy_ok", bool(_actual_risk <= _cap))
                    if _actual_risk > _cap:
                        # Mitigasi aktif (bukan hanya log): persempit jarak
                        # SL tersimpan agar risiko aktual kembali <= cap.
                        _allowed_pct = _cap / max(
                            float(trade.amount) * float(trade.open_rate), 1e-12)
                        CustomDataWrapper.set_custom_data(
                            trade.id, "sl_pct",
                            float(min(_eff_pct, _allowed_pct)))
                        CustomDataWrapper.set_custom_data(
                            trade.id, "risk_mitigated", True)
                        logger.warning(
                            f"[{pair}] POST-FILL RISK {_actual_risk:.2f} USDT exceeds "
                            f"policy cap {_cap:.2f} USDT (sl_pct={_eff_pct:.2%})"
                        )
                    else:
                        logger.info(
                            f"[{pair}] Post-fill risk {_actual_risk:.2f} USDT "
                            f"within policy cap {_cap:.2f} USDT"
                        )
                except Exception as _rf_exc:
                    logger.debug(f"[{pair}] post-fill risk check skipped: {_rf_exc}")
                return

            # Hanya proses close penuh (bukan entry / partial fill).
            # Update streak & bersihkan state per-trade di sini juga, karena
            # stoploss_on_exchange tidak memanggil confirm_trade_exit().
            pnl_pct = float(trade.close_profit or 0.0)
            self._record_closed_trade_streak(pair, getattr(trade, "id", None), pnl_pct)
            self._cleanup_trade_state(getattr(trade, "id", None))

            fb = getattr(trade, "fb_entry", {}) or {}
            side = "short" if trade.is_short else "long"
            entry_rate = float(trade.open_rate or fb.get("entry_rate") or 0.0)
            exit_rate = float(trade.close_rate or 0.0)

            # actual_rr: unleveraged |profit%| / |risk%| (fallback ke sl_pct CDW/fb_entry)
            predicted_rr = fb.get("predicted_rr")
            trade_lev = max(float(getattr(trade, "leverage", 1.0) or 1.0), 1.0)
            unlev_pnl_pct = pnl_pct / trade_lev
            actual_rr = None
            try:
                risk_pct = None
                sl_price = (getattr(trade, "ml_sl_tp", {}) or {}).get("sl_price")
                if sl_price and entry_rate > 0:
                    risk_pct = abs(entry_rate - float(sl_price)) / entry_rate
                if not risk_pct:
                    try:
                        cd = {d.cd_key: d.value for d in CustomDataWrapper.get_custom_data(trade_id=trade.id)}
                        risk_pct = float(cd.get("sl_pct")) if cd.get("sl_pct") else None
                    except Exception:
                        risk_pct = None
                if not risk_pct:
                    risk_pct = float(fb.get("sl_pct")) if fb.get("sl_pct") else None
                if risk_pct and risk_pct > 1e-9:
                    actual_rr = abs(unlev_pnl_pct) / risk_pct * (1 if unlev_pnl_pct >= 0 else -1)
            except Exception:
                actual_rr = None

            outcome = {
                "trade_id": int(trade.id),
                "trade_mode": fb.get("trade_mode", trade_mode),
                "pair": pair,
                "timeframe": self.timeframe,
                "entry_conditions": {
                    "trade_mode": fb.get("trade_mode", trade_mode),
                    "feature_contract": fb.get("feature_contract", FEATURE_CONTRACT),
                    "feature_version": fb.get("feature_version", feature_version),
                    "decision_at": fb.get("decision_at") or (trade.open_date_utc or current_time).isoformat(),
                    "feature_close_at": fb.get("feature_close_at") or (trade.open_date_utc or current_time).isoformat(),
                    "regime": fb.get("regime"),
                    "predicted_rr": predicted_rr,
                    "ml_signal": fb.get("ml_signal"),
                    "ml_prob": fb.get("ml_prob"),
                    "conf_score": fb.get("conf_score"),
                    "atr_ratio": fb.get("atr_ratio"),
                    "side": side,
                    "entry_rate": entry_rate,
                    "exit_rate": exit_rate,
                    "orderbook_calibration": fb.get("orderbook_calibration") or {},
                    "features": fb.get("features") or {},
                },
                "exit_reason": str(trade.exit_reason or "unknown"),
                "pnl_pct": pnl_pct,
                "pnl_abs": float(trade.close_profit_abs or 0.0),
                "predicted_rr": predicted_rr,
                "actual_rr": actual_rr,
                "regime_at_entry": fb.get("regime"),
                "timestamp_entry": trade.open_date_utc.isoformat() if trade.open_date_utc else current_time.isoformat(),
                "timestamp_exit": (trade.close_date_utc or current_time).isoformat(),
            }

            # Dual-write async tanpa blocking trading loop (fire-and-forget).
            import asyncio as _asyncio
            from shared.feedback import emit_trade_closed
            try:
                loop = _asyncio.get_running_loop()
                if loop.is_running():
                    loop.create_task(emit_trade_closed(outcome))
                else:
                    loop.run_until_complete(emit_trade_closed(outcome))
            except RuntimeError:
                _asyncio.run(emit_trade_closed(outcome))
            logger.info(f"[{pair}] feedback loop: TRADE_CLOSED emitted (trade_id={trade.id})")
        except Exception as e:
            # WAJIB non-fatal: kegagalan feedback loop tidak boleh crash strategy
            logger.warning(f"[{pair}] order_filled feedback emit failed: {e}")

    # =========================================================================
    # [FIX-MAJOR] STREAK TRACKER — via confirm_trade_exit (hook resmi Freqtrade v3)
    # confirm_trade_exit() dipanggil setiap kali trade akan ditutup.
    # =========================================================================
    def confirm_trade_exit(self, pair: str, trade, order_type: str, amount: float,
                           rate: float, time_in_force: str, exit_reason: str,
                           current_time: datetime, **kwargs) -> bool:
        """
        Dipanggil Freqtrade sebelum order exit dieksekusi.
        Untuk FULL exit: update streak tracker & cleanup partial TP state.
        Untuk PARTIAL exit (adjust_trade_position): JANGAN hapus state trade!
        """
        trade_amt = float(getattr(trade, "amount", 0.0) or 0.0)
        is_partial = (
            "partial" in str(exit_reason or "").lower()
            or (trade_amt > 0 and amount > 0 and float(amount) < trade_amt * 0.99)
        )
        if not is_partial:
            # Estimasi profit dari rate exit vs open_rate (close_profit belum tersedia)
            if trade.open_rate and rate:
                if trade.is_short:
                    est_profit = (trade.open_rate - rate) / trade.open_rate
                else:
                    est_profit = (rate - trade.open_rate) / trade.open_rate
                self._record_closed_trade_streak(pair, getattr(trade, "id", None), est_profit)
            self._cleanup_trade_state(getattr(trade, "id", None))

        return True  # Selalu izinkan exit

    # =========================================================================
    # INFORMATIVE PAIRS
    # =========================================================================
    def informative_pairs(self):
        pairs = self.dp.current_whitelist()
        informative = [(p, tf) for p in pairs for tf in ["15m", "1h", "4h"]]
        # [NEW] BTC macro filter: tambahkan BTC/USDT:USDT 1h untuk semua pair
        informative.append(("BTC/USDT:USDT", "1h"))
        return informative


# =============================================================================
# [NEW] CUSTOM HYPEROPT LOSS — Calmar Ratio
# Calmar = Total Profit / Max Drawdown → lebih relevan untuk futures daripada Sharpe
# Penalti berat pada drawdown besar, reward untuk trade konsisten profit.
# =============================================================================
class CalmarRatioHyperOptLoss(IHyperOptLoss):
    """
    Custom HyperOpt Loss Function berbasis Calmar Ratio.
    Calmar Ratio = Annualized Return / Max Drawdown

    Cocok untuk futures karena:
    - Penalti sangat berat pada drawdown besar (capital preservation)
    - Reward untuk strategi dengan equity curve smooth
    - Tidak ter-bias oleh volatility tinggi seperti Sharpe

    Cara pakai:
        freqtrade hyperopt --hyperopt-loss CalmarRatioHyperOptLoss ...
    """

    @staticmethod
    def hyperopt_loss_function(results: DataFrame, trade_count: int,
                               min_date: datetime, max_date: datetime,
                               *args, **kwargs) -> float:
        if trade_count < 10:
            return 1.0  # Terlalu sedikit trade → penalty

        total_profit = results["profit_abs"].sum()
        if total_profit <= 0:
            return 1.0  # Tidak profitable

        # Hitung max drawdown dari equity curve
        equity = results["profit_abs"].cumsum()
        peak   = equity.cummax()
        dd     = (equity - peak)
        max_dd = abs(dd.min())

        if max_dd < 1e-6:
            max_dd = 1e-6  # Avoid division by zero

        # Annualization factor (365 hari)
        days = max((max_date - min_date).days, 1)
        annual_factor = 365.0 / days
        annualized_return = total_profit * annual_factor

        calmar = annualized_return / max_dd

        # Penalty jika trade count terlalu sedikit (< 1 trade/day)
        trades_per_day = trade_count / days
        if trades_per_day < 0.5:
            calmar *= 0.5

        # Return nilai negatif (HyperOpt minimize loss)
        return -calmar


# =============================================================================
# CONFIG TEMPLATE
# =============================================================================
CONFIG_TEMPLATE = {
    "max_open_trades": 3,
    "stake_currency": "USDT",
    "stake_amount": "unlimited",
    "tradable_balance_ratio": 0.20,
    "fiat_display_currency": "USD",
    "timeframe": "5m",
    "dry_run": True,
    "dry_run_wallet": 100,
    "cancel_open_orders_on_exit": True,
    "trading_mode": "futures",
    "margin_mode": "isolated",
    "position_adjustment_enable": True,
    "minimal_roi": {"0": 0.50},
    "stoploss": -0.15,
    "use_custom_stoploss": True,
    "trailing_stop": False,
    "order_types": {
        "entry": "limit",
        "exit": "limit",
        "emergency_exit": "market",
        "force_exit": "market",
        "force_entry": "market",
        "stoploss": "market",
        "stoploss_on_exchange": True,
        "stoploss_on_exchange_interval": 60,
        "stoploss_price_type": "mark",
    },
    "unfilledtimeout": {"entry": 5, "exit": 15, "exit_timeout_count": 3, "unit": "minutes"},
    "exchange": {
        "name": "binanceusdm",
        "key": "YOUR_API_KEY",
        "secret": "YOUR_SECRET_KEY",
        "ccxt_config": {"options": {"defaultType": "future"}}
    },
    "telegram": {"enabled": False, "token": "YOUR_TOKEN", "chat_id": "YOUR_CHAT_ID"},
    "strategy": "AITradingStrategy",
    "initial_state": "running",
    "force_entry_enable": False,
    "internals": {"process_throttle_secs": 5}
}


if __name__ == "__main__":
    import json
    print("AI Trading Strategy v2.4 - Fully Enhanced & Ready")
    print("\n=== v2.2 Fixes ===")
    print("  [CRITICAL] Regime detection vectorized (no lookahead bias)")
    print("  [CRITICAL] ConfluenceScorer now uses real MTF informative columns")
    print("  [MAJOR]    Entry conditions: 3 hard gates + confluence score")
    print("  [MAJOR]    Partial TP via adjust_trade_position() (TP1/TP2/TP3 working)")
    print("  [MINOR]    SL sign + min_rrr + funding proxy fixed")
    print("\n=== v2.3 Bug Fixes ===")
    print("  [CRITICAL] SL trail logic order fixed (2R before 1R)")
    print("  [MAJOR]    confirm_trade_exit() for streak tracking")
    print("  [MAJOR]    Volume cross-timeframe fixed, RSI short range fixed")
    print("  [MINOR]    minimal_roi safety net, dead vars removed")
    print("\n=== v2.4 New Features ===")
    print("  [CRITICAL] Real daily P&L circuit breaker (Trade persistence)")
    print("  [CRITICAL] Liquidation price check before entry")
    print("  [MAJOR]    BTC macro filter @informative (altcoin aligned to BTC)")
    print("  [MAJOR]    Freqtrade protections (CooldownPeriod + StoplossGuard + MaxDrawdown)")
    print("  [MAJOR]    OBV slope + VWAP in confluence score")
    print("  [MAJOR]    Max trade age timeout (24h flat exit)")
    print("  [MINOR]    Fee-aware RR (0.08% round-trip included)")
    print("  [MINOR]    Real funding rate via exchange.fetch_funding_rate() + ATR fallback")
    print("  [MINOR]    Correlation guard (max 2 correlated majors open)")
    print("  [MINOR]    CalmarRatioHyperOptLoss for hyperopt")
    print("\nConfig template:")
    print(json.dumps(CONFIG_TEMPLATE, indent=2))
