#!/usr/bin/env python3
"""Shadow Trading + Counterfactual evaluator.

Mengevaluasi setiap trade_intent yang tercatat (termasuk yang ditolak
kill switch / risk-gateway) secara hipotetis terhadap market_candles
aktual, TANPA kemampuan mengirim order apa pun. Hasil persisten di
tabel shadow_outcomes, terhubung correlation ID trade_id.

Varian counterfactual per sinyal:
  original, sl_tight (0.75x), sl_wide (1.5x), entry_delay_1 (candle
  berikutnya), tp_1.5r, tp_3r. TP default 2R bila intent tanpa TP.

Asumsi biaya (konservatif, terdokumentasi):
  fee entry maker 0.02%, fee exit taker 0.05%, slippage exit 2 bps,
  funding estimasi 0.01% per 8 jam holding (biaya, arah tidak diketahui).
  Jika SL dan TP tersentuh candle yang sama -> SL dianggap duluan.
  Horizon maksimum 24 jam (288 candle 5m); belum exit & data habis ->
  status 'open' dan dievaluasi ulang pada run berikutnya.
"""
import asyncio
import os
from datetime import timedelta

import asyncpg

FEE_ENTRY = 0.0002
FEE_EXIT = 0.0005
SLIPPAGE_EXIT = 0.0002
FUNDING_PER_8H = 0.0001
HORIZON_CANDLES = 288

VARIANTS = {
    "original": {"sl_mult": 1.0, "tp_r": 2.0, "delay": 0},
    "sl_tight": {"sl_mult": 0.75, "tp_r": 2.0, "delay": 0},
    "sl_wide": {"sl_mult": 1.5, "tp_r": 2.0, "delay": 0},
    "entry_delay_1": {"sl_mult": 1.0, "tp_r": 2.0, "delay": 1},
    "tp_1.5r": {"sl_mult": 1.0, "tp_r": 1.5, "delay": 0},
    "tp_3r": {"sl_mult": 1.0, "tp_r": 3.0, "delay": 0},
}

DDL = """
CREATE TABLE IF NOT EXISTS shadow_outcomes (
    id BIGSERIAL PRIMARY KEY,
    trade_id VARCHAR(64) NOT NULL,
    variant VARCHAR(32) NOT NULL,
    pair VARCHAR(32) NOT NULL,
    side VARCHAR(8) NOT NULL,
    decision VARCHAR(16),
    status VARCHAR(16) NOT NULL,
    entry_price DOUBLE PRECISION,
    exit_price DOUBLE PRECISION,
    exit_reason VARCHAR(16),
    pnl_usdt DOUBLE PRECISION,
    r_multiple DOUBLE PRECISION,
    mfe_pct DOUBLE PRECISION,
    mae_pct DOUBLE PRECISION,
    holding_minutes DOUBLE PRECISION,
    costs_usdt DOUBLE PRECISION,
    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (trade_id, variant)
);
CREATE INDEX IF NOT EXISTS idx_shadow_pair ON shadow_outcomes (pair);
CREATE INDEX IF NOT EXISTS idx_shadow_status ON shadow_outcomes (status);
"""


def candle_pair(intent_pair: str) -> str:
    p = intent_pair.upper().replace("/", "").replace(":", "")
    if p.endswith("USDT"):
        return f"{p[:-4]}/USDT:USDT"
    return intent_pair


def simulate(intent, candles, variant):
    """candles: list dict ts/open/high/low/close terurut naik."""
    cfg = VARIANTS[variant]
    side = intent["side"]  # buy/sell
    long = side == "buy"
    amount = float(intent["amount"])
    entry = float(intent["price"])
    sl0 = float(intent["stop_loss"])
    risk_dist = abs(entry - sl0) * cfg["sl_mult"]
    if risk_dist <= 0 or entry <= 0 or amount <= 0:
        return {"status": "invalid"}
    start = cfg["delay"]
    if start >= len(candles):
        return {"status": "open"}
    if cfg["delay"]:
        entry = float(candles[start]["open"])
    sl = entry - risk_dist if long else entry + risk_dist
    tp = entry + cfg["tp_r"] * risk_dist if long else entry - cfg["tp_r"] * risk_dist
    mfe = mae = 0.0
    exit_price = exit_reason = None
    held = 0
    for i, c in enumerate(candles[start:start + HORIZON_CANDLES]):
        held = i + 1
        hi, lo = float(c["high"]), float(c["low"])
        fav = (hi - entry) / entry if long else (entry - lo) / entry
        adv = (entry - lo) / entry if long else (hi - entry) / entry
        mfe, mae = max(mfe, fav), max(mae, adv)
        hit_sl = lo <= sl if long else hi >= sl
        hit_tp = hi >= tp if long else lo <= tp
        if hit_sl:  # pesimistis: SL duluan bila keduanya tersentuh
            exit_price, exit_reason = sl, "stop_loss"
            break
        if hit_tp:
            exit_price, exit_reason = tp, "take_profit"
            break
    window = candles[start:start + HORIZON_CANDLES]
    if exit_price is None:
        if len(window) < HORIZON_CANDLES:
            return {"status": "open", "mfe_pct": mfe * 100, "mae_pct": mae * 100}
        exit_price = float(window[-1]["close"])
        exit_reason = "timeout_24h"
    slip = exit_price * SLIPPAGE_EXIT
    exit_eff = exit_price - slip if long else exit_price + slip
    gross = (exit_eff - entry) * amount if long else (entry - exit_eff) * amount
    fees = entry * amount * FEE_ENTRY + exit_eff * amount * FEE_EXIT
    funding = entry * amount * FUNDING_PER_8H * (held * 5 / 480)
    pnl = gross - fees - funding
    risk_usdt = risk_dist * amount
    return {
        "status": "closed", "entry_price": entry, "exit_price": exit_eff,
        "exit_reason": exit_reason, "pnl_usdt": pnl,
        "r_multiple": pnl / risk_usdt if risk_usdt else None,
        "mfe_pct": mfe * 100, "mae_pct": mae * 100,
        "holding_minutes": held * 5.0, "costs_usdt": fees + funding,
    }


async def main():
    url = os.getenv("DATABASE_URL")
    if not url:
        from urllib.parse import quote
        url = (
            f"postgresql://{os.getenv('DB_USER', 'botbinance')}:"
            f"{quote(os.getenv('DB_PASSWORD', ''), safe='')}@"
            f"{os.getenv('DB_HOST', 'postgres')}:{os.getenv('DB_PORT', '5432')}/"
            f"{os.getenv('DB_NAME', 'botbinance')}"
        )
    url = url.replace("postgresql+asyncpg://", "postgresql://")
    conn = await asyncpg.connect(url)
    await conn.execute(DDL)
    intents = await conn.fetch("""
        SELECT i.trade_id, i.pair, i.side::text AS side, i.amount, i.price,
               i.stop_loss, i.created_at,
               (SELECT d.decision::text FROM risk_decisions d
                WHERE d.trade_id = i.trade_id ORDER BY d.id DESC LIMIT 1) AS decision
        FROM trade_intents i
        WHERE NOT EXISTS (
            SELECT 1 FROM shadow_outcomes s
            WHERE s.trade_id = i.trade_id AND s.variant = 'original'
              AND s.status IN ('closed', 'invalid'))
        ORDER BY i.created_at LIMIT 200
    """)
    done = 0
    for intent in intents:
        pair = candle_pair(intent["pair"])
        # Anti look-ahead: simulasi hanya memakai candle yang MULAI
        # setelah intent dibuat. Candle yang sedang berjalan saat
        # keputusan dibuat mengandung gerakan harga masa depan relatif
        # terhadap keputusan, jadi tidak boleh dipakai.
        candles = await conn.fetch("""
            SELECT timestamp AS ts, open, high, low, close FROM market_candles
            WHERE pair = $1 AND timeframe = '5m' AND timestamp > $2
            ORDER BY timestamp LIMIT $3
        """, pair, intent["created_at"], HORIZON_CANDLES + 2)
        ref_row = await conn.fetchrow("""
            SELECT close FROM market_candles
            WHERE pair = $1 AND timeframe = '5m' AND timestamp <= $2
            ORDER BY timestamp DESC LIMIT 1
        """, pair, intent["created_at"])
        if not candles:
            continue  # data belum ada; coba lagi run berikutnya
        # candle pertama harus dekat waktu intent (data tidak kedaluwarsa)
        if candles[0]["ts"] > intent["created_at"] + timedelta(minutes=15):
            for variant in VARIANTS:
                await conn.execute("""
                    INSERT INTO shadow_outcomes (trade_id, variant, pair, side,
                        decision, status)
                    VALUES ($1,$2,$3,$4,$5,'invalid')
                    ON CONFLICT (trade_id, variant) DO UPDATE
                    SET status='invalid', evaluated_at=now()
                """, intent["trade_id"], variant, intent["pair"],
                    intent["side"], intent["decision"])
            continue
        # Sanity: harga entry intent harus masuk akal terhadap candle
        # pertama (menolak intent sintetis/korup, bukan sinyal asli).
        ref = float(ref_row["close"]) if ref_row else float(candles[0]["open"])
        if ref > 0 and abs(float(intent["price"]) - ref) / ref > 0.05:
            for variant in VARIANTS:
                await conn.execute("""
                    INSERT INTO shadow_outcomes (trade_id, variant, pair, side,
                        decision, status)
                    VALUES ($1,$2,$3,$4,$5,'invalid')
                    ON CONFLICT (trade_id, variant) DO UPDATE
                    SET status='invalid', pnl_usdt=NULL, r_multiple=NULL,
                        exit_reason=NULL, evaluated_at=now()
                """, intent["trade_id"], variant, intent["pair"],
                    intent["side"], intent["decision"])
            continue
        for variant in VARIANTS:
            r = simulate(intent, [dict(c) for c in candles], variant)
            await conn.execute("""
                INSERT INTO shadow_outcomes (trade_id, variant, pair, side,
                    decision, status, entry_price, exit_price, exit_reason,
                    pnl_usdt, r_multiple, mfe_pct, mae_pct, holding_minutes,
                    costs_usdt)
                VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)
                ON CONFLICT (trade_id, variant) DO UPDATE SET
                    status=EXCLUDED.status, entry_price=EXCLUDED.entry_price,
                    exit_price=EXCLUDED.exit_price,
                    exit_reason=EXCLUDED.exit_reason,
                    pnl_usdt=EXCLUDED.pnl_usdt,
                    r_multiple=EXCLUDED.r_multiple, mfe_pct=EXCLUDED.mfe_pct,
                    mae_pct=EXCLUDED.mae_pct,
                    holding_minutes=EXCLUDED.holding_minutes,
                    costs_usdt=EXCLUDED.costs_usdt, evaluated_at=now()
            """, intent["trade_id"], variant, intent["pair"], intent["side"],
                intent["decision"], r["status"], r.get("entry_price"),
                r.get("exit_price"), r.get("exit_reason"), r.get("pnl_usdt"),
                r.get("r_multiple"), r.get("mfe_pct"), r.get("mae_pct"),
                r.get("holding_minutes"), r.get("costs_usdt"))
        done += 1
    print(f"shadow: {done} intent dievaluasi dari {len(intents)} kandidat")
    await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
