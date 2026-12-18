#!/usr/bin/env python3
"""Historical market replay + E2E verification.

Replay: sinyal hipotetis momentum sederhana pada candle historis,
disimulasikan dengan engine shadow yang sama, disimpan terpisah di
replay_outcomes (TIDAK dicampur experience aktual). Menguji pipeline
dan efektivitas filter volume secara berpasangan.

Verify: pemeriksaan integrasi end-to-end (tabel, kesegaran funnel,
backlog shadow, registry, insiden) dengan status PASS/FAIL eksplisit.
"""
import asyncio
import importlib.util
import os
import statistics
import sys

import asyncpg

spec = importlib.util.spec_from_file_location(
    "shadow_evaluator", os.path.join(os.path.dirname(__file__), "shadow_evaluator.py"))
shadow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shadow)

DDL = """
CREATE TABLE IF NOT EXISTS replay_outcomes (
    id BIGSERIAL PRIMARY KEY,
    pair VARCHAR(32) NOT NULL,
    signal_ts TIMESTAMPTZ NOT NULL,
    with_volume_filter BOOLEAN NOT NULL,
    status VARCHAR(16) NOT NULL,
    r_multiple DOUBLE PRECISION,
    exit_reason VARCHAR(16),
    UNIQUE (pair, signal_ts, with_volume_filter)
);
"""


async def connect():
    url = os.getenv("DATABASE_URL")
    if not url:
        from urllib.parse import quote
        url = (f"postgresql://{os.getenv('DB_USER', 'botbinance')}:"
               f"{quote(os.getenv('DB_PASSWORD', ''), safe='')}@"
               f"{os.getenv('DB_HOST', 'postgres')}:{os.getenv('DB_PORT', '5432')}/"
               f"{os.getenv('DB_NAME', 'botbinance')}")
    conn = await asyncpg.connect(url.replace("postgresql+asyncpg://", "postgresql://"))
    await conn.execute(DDL)
    return conn


async def replay(conn):
    pairs = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
    total = 0
    for pair in pairs:
        candles = await conn.fetch("""
            SELECT timestamp AS ts, open, high, low, close, volume
            FROM market_candles WHERE pair=$1 AND timeframe='5m'
              AND timestamp > now() - interval '7 days'
            ORDER BY timestamp
        """, pair)
        candles = [dict(c) for c in candles]
        if len(candles) < 400:
            print(f"replay {pair}: candle tidak cukup ({len(candles)})")
            continue
        closes = [float(c["close"]) for c in candles]
        vols = [float(c["volume"] or 0) for c in candles]
        for i in range(60, len(candles) - 290, 12):
            # Sinyal momentum: close > SMA20 dan naik 1 jam; hanya data
            # sampai i (keputusan), simulasi mulai candle i+1.
            sma20 = statistics.mean(closes[i-19:i+1])
            if not (closes[i] > sma20 and closes[i] > closes[i-12]):
                continue
            atr_proxy = statistics.mean(
                [float(candles[j]["high"]) - float(candles[j]["low"])
                 for j in range(i-13, i+1)])
            entry = closes[i]
            intent = {"side": "buy", "amount": 1000 / entry, "price": entry,
                      "stop_loss": entry - 1.5 * atr_proxy}
            vol_ok = vols[i] >= 1.5 * statistics.mean(vols[i-20:i])
            for with_filter in (True, False):
                if with_filter and not vol_ok:
                    continue
                r = shadow.simulate(intent, candles[i+1:i+1+290], "original")
                await conn.execute("""
                    INSERT INTO replay_outcomes (pair, signal_ts,
                        with_volume_filter, status, r_multiple, exit_reason)
                    VALUES ($1,$2,$3,$4,$5,$6)
                    ON CONFLICT (pair, signal_ts, with_volume_filter) DO NOTHING
                """, pair, candles[i]["ts"], with_filter, r["status"],
                    r.get("r_multiple"), r.get("exit_reason"))
                total += 1
    agg = await conn.fetch("""
        SELECT with_volume_filter, count(*) AS n,
               round(avg(r_multiple)::numeric,3) AS exp_r,
               round(avg(CASE WHEN r_multiple>0 THEN 1.0 ELSE 0 END)::numeric,3) AS wr
        FROM replay_outcomes WHERE status='closed' GROUP BY 1 ORDER BY 1
    """)
    print(f"replay: {total} simulasi diproses")
    for a in agg:
        print(f"  filter_volume={a['with_volume_filter']} n={a['n']} "
              f"expectancy={a['exp_r']}R win_rate={a['wr']}")


async def verify(conn):
    checks = []
    for tbl in ("trade_intents", "risk_decisions", "shadow_outcomes",
                "experience_records", "dataset_versions", "model_registry",
                "pair_scores", "funnel_snapshots", "strategy_candidates",
                "replay_outcomes", "incidents"):
        exists = await conn.fetchval(
            "SELECT to_regclass($1) IS NOT NULL", tbl)
        checks.append((f"tabel {tbl}", bool(exists)))
    funnel_age = await conn.fetchval("""
        SELECT extract(epoch FROM now() - max(captured_at)) / 60
        FROM funnel_snapshots""")
    checks.append((f"funnel segar (<130 menit, aktual "
                   f"{funnel_age:.0f} menit)" if funnel_age is not None
                   else "funnel ada", funnel_age is not None and funnel_age < 130))
    backlog = await conn.fetchval("""
        SELECT count(*) FROM trade_intents i WHERE NOT EXISTS (
            SELECT 1 FROM shadow_outcomes s WHERE s.trade_id=i.trade_id
              AND s.variant='original' AND s.status IN ('closed','invalid'))
          AND i.created_at < now() - interval '26 hours'""")
    checks.append((f"shadow backlog nol (aktual {backlog})", backlog == 0))
    fresh = await conn.fetchval("""
        SELECT count(*) FROM (SELECT pair, max(timestamp) last_ts
        FROM market_candles WHERE timeframe='5m' GROUP BY pair) t
        WHERE last_ts > now() - interval '15 minutes'""")
    checks.append((f"pair aktif segar >=30 (aktual {fresh})", fresh >= 30))
    db_size = await conn.fetchval(
        "SELECT pg_size_pretty(pg_database_size(current_database()))")
    print(f"ukuran database: {db_size}")
    failed = 0
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
        failed += 0 if ok else 1
    print(f"verify: {len(checks)-failed}/{len(checks)} PASS")
    return failed


async def main():
    conn = await connect()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("all", "replay"):
        await replay(conn)
    failed = 0
    if cmd in ("all", "verify"):
        failed = await verify(conn)
    await conn.close()
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
