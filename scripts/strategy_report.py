#!/usr/bin/env python3
"""Strategy intelligence report: metrik lengkap per varian shadow dan
segmentasi pair/sisi/regime dari experience records. Sampel kecil
ditandai eksplisit; tidak ada kesimpulan profitabilitas prematur.
"""
import asyncio
import os

import asyncpg


async def main():
    url = os.getenv("DATABASE_URL")
    if not url:
        from urllib.parse import quote
        url = (f"postgresql://{os.getenv('DB_USER', 'botbinance')}:"
               f"{quote(os.getenv('DB_PASSWORD', ''), safe='')}@"
               f"{os.getenv('DB_HOST', 'postgres')}:{os.getenv('DB_PORT', '5432')}/"
               f"{os.getenv('DB_NAME', 'botbinance')}")
    conn = await asyncpg.connect(url.replace("postgresql+asyncpg://", "postgresql://"))
    print("== Per varian shadow (closed) ==")
    rows = await conn.fetch("""
        SELECT variant, count(*) AS n,
               round(avg(r_multiple)::numeric,3) AS exp_r,
               round((sum(r_multiple) FILTER (WHERE r_multiple>0) /
                      NULLIF(-sum(r_multiple) FILTER (WHERE r_multiple<0),0))::numeric,2) AS pf,
               round(avg(CASE WHEN r_multiple>0 THEN 1.0 ELSE 0 END)::numeric,2) AS wr,
               round(avg(mfe_pct)::numeric,2) AS mfe,
               round(avg(mae_pct)::numeric,2) AS mae,
               round(avg(costs_usdt)::numeric,3) AS avg_cost,
               round(avg(holding_minutes)::numeric,0) AS hold_min
        FROM shadow_outcomes WHERE status='closed'
        GROUP BY variant ORDER BY variant""")
    for r in rows:
        flag = " (sampel kecil)" if r["n"] < 50 else ""
        print(f"{r['variant']:14s} n={r['n']:3d} exp={r['exp_r']}R PF={r['pf']} "
              f"WR={r['wr']} MFE={r['mfe']}% MAE={r['mae']}% "
              f"cost={r['avg_cost']} hold={r['hold_min']}m{flag}")
    print("== Experience per sisi & regime tren ==")
    seg = await conn.fetch("""
        SELECT side, CASE WHEN trend_pct >= 0 THEN 'tren_naik'
                          ELSE 'tren_turun' END AS regime,
               count(*) AS n, round(avg(r_multiple)::numeric,3) AS exp_r
        FROM experience_records GROUP BY 1,2 ORDER BY 1,2""")
    for s in seg:
        print(f"{s['side']:5s} {s['regime']:11s} n={s['n']:3d} exp={s['exp_r']}R")
    print("== Experience per pair ==")
    seg = await conn.fetch("""
        SELECT pair, count(*) AS n, round(avg(r_multiple)::numeric,3) AS exp_r
        FROM experience_records GROUP BY 1 ORDER BY n DESC LIMIT 10""")
    for s in seg:
        print(f"{s['pair']:12s} n={s['n']:3d} exp={s['exp_r']}R")
    # Entry timing: original vs entry_delay_1 berpasangan
    timing = await conn.fetchrow("""
        SELECT count(*) AS n,
               round(avg(d.r_multiple - o.r_multiple)::numeric,3) AS diff_r
        FROM shadow_outcomes o
        JOIN shadow_outcomes d ON d.trade_id=o.trade_id
             AND d.variant='entry_delay_1'
        WHERE o.variant='original' AND o.status='closed' AND d.status='closed'""")
    print(f"== Entry timing: delay-1candle vs original berpasangan "
          f"n={timing['n']} selisih={timing['diff_r']}R "
          f"(positif = entry cenderung terlalu dini)")
    print("== Self-reflection: failure attribution (original) ==")
    refl = await conn.fetch("""
        SELECT exit_reason, r_multiple, mfe_pct, mae_pct, holding_minutes
        FROM shadow_outcomes WHERE variant='original' AND status='closed'""")
    cats = {"false_positive_entry": 0, "exit_too_late": 0,
            "tp_too_far": 0, "clean_win": 0, "clean_loss": 0}
    for r in refl:
        r_mult = float(r["r_multiple"] or 0)
        mfe = float(r["mfe_pct"] or 0)
        if r_mult > 0:
            cats["clean_win"] += 1
        elif mfe >= 2.0:
            cats["exit_too_late"] += 1  # sempat profit besar lalu berbalik
        elif r["exit_reason"] == "timeout_24h":
            cats["tp_too_far"] += 1
        elif float(r["holding_minutes"] or 999) <= 60:
            cats["false_positive_entry"] += 1  # SL cepat: konfirmasi palsu
        else:
            cats["clean_loss"] += 1
    for k, v in cats.items():
        print(f"  {k}: {v}")
    print("  catatan: atribusi deskriptif, bukan bukti sebab-akibat; "
          "confidence calibration menunggu conf score tersimpan per sinyal")
    await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
