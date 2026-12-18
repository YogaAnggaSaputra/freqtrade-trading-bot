#!/usr/bin/env python3
"""Rejection intelligence report dari risk_decisions + shadow_outcomes.

Membedakan penolakan kondisi pasar vs bug sistem: alasan yang mengandung
kata kunci sistem (kill switch, stale, unavailable, reservation, error)
diklasifikasikan 'system', sisanya 'market/risk'. Shadow outcome varian
original dipakai untuk avoided-loss vs missed-opportunity.
"""
import asyncio
import os
import re
from collections import Counter

import asyncpg

SYSTEM_PAT = re.compile(
    r"kill switch|stale|unavailable|reservation|error|timeout|snapshot|"
    r"environment|critical alert", re.I)


async def main():
    url = os.getenv("DATABASE_URL")
    if not url:
        from urllib.parse import quote
        url = (f"postgresql://{os.getenv('DB_USER', 'botbinance')}:"
               f"{quote(os.getenv('DB_PASSWORD', ''), safe='')}@"
               f"{os.getenv('DB_HOST', 'postgres')}:{os.getenv('DB_PORT', '5432')}/"
               f"{os.getenv('DB_NAME', 'botbinance')}")
    conn = await asyncpg.connect(url.replace("postgresql+asyncpg://", "postgresql://"))
    rows = await conn.fetch("""
        SELECT d.decision::text AS decision, d.reason, d.timestamp, i.pair
        FROM risk_decisions d JOIN trade_intents i USING (trade_id)
        ORDER BY d.timestamp
    """)
    print(f"Total keputusan tercatat: {len(rows)}")
    by_decision = Counter(r["decision"] for r in rows)
    print("Per keputusan:", dict(by_decision))
    causes = Counter()
    classes = Counter()
    for r in rows:
        if r["decision"] == "rejected":
            first = r["reason"].split(";")[0].strip()
            causes[first] += 1
            classes["system" if SYSTEM_PAT.search(r["reason"]) else "market/risk"] += 1
    print("Klasifikasi penolakan:", dict(classes))
    print("Penyebab teratas:")
    for cause, n in causes.most_common(10):
        print(f"  {n:5d}  {cause[:100]}")
    by_pair = Counter(r["pair"] for r in rows if r["decision"] == "rejected")
    print("Penolakan per pair:", dict(by_pair.most_common(10)))
    shadow = await conn.fetch("""
        SELECT decision, status, count(*) AS n,
               coalesce(sum(pnl_usdt), 0) AS pnl
        FROM shadow_outcomes WHERE variant = 'original'
        GROUP BY decision, status ORDER BY decision, status
    """)
    print("Shadow (varian original):")
    for s in shadow:
        print(f"  decision={s['decision']} status={s['status']} "
              f"n={s['n']} pnl_hipotetis={float(s['pnl']):.2f} USDT")
    await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
