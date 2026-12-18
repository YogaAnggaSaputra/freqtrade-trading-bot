#!/usr/bin/env python3
"""Intelligence pipeline: experience store, dataset, pair intelligence,
self-diagnostics, learning gate + model registry, dashboard.

Semua data berasal dari tabel aktual (trade_intents, risk_decisions,
shadow_outcomes, market_candles). Tidak ada data dummy. Fitur regime
dihitung hanya dari candle SEBELUM intent (anti look-ahead).
Pembelajaran hanya berjalan bila sampel memenuhi syarat minimum;
sebelum itu sistem mengumpulkan data dan melaporkan status menunggu.
Model challenger tidak pernah dipromosikan otomatis tanpa approval.
"""
import asyncio
import hashlib
import json
import math
import os
import statistics
import sys
from datetime import datetime, timezone

import asyncpg

MIN_LEARNING_SAMPLES = 100
MIN_CLASS_SAMPLES = 20

DDL = """
CREATE TABLE IF NOT EXISTS experience_records (
    trade_id VARCHAR(64) PRIMARY KEY,
    pair VARCHAR(32) NOT NULL,
    side VARCHAR(8) NOT NULL,
    decision VARCHAR(16),
    entry_price DOUBLE PRECISION,
    sl_pct DOUBLE PRECISION,
    trend_pct DOUBLE PRECISION,
    volatility_pct DOUBLE PRECISION,
    volume_ratio DOUBLE PRECISION,
    hour_utc INT,
    outcome_status VARCHAR(16),
    exit_reason VARCHAR(16),
    r_multiple DOUBLE PRECISION,
    pnl_usdt DOUBLE PRECISION,
    mfe_pct DOUBLE PRECISION,
    mae_pct DOUBLE PRECISION,
    holding_minutes DOUBLE PRECISION,
    costs_usdt DOUBLE PRECISION,
    created_at TIMESTAMPTZ,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE experience_records ADD COLUMN IF NOT EXISTS strategy_version VARCHAR(64) DEFAULT 'AITradingStrategy';
ALTER TABLE experience_records ADD COLUMN IF NOT EXISTS feature_set_version VARCHAR(32) DEFAULT 'regime-v1';
ALTER TABLE experience_records ADD COLUMN IF NOT EXISTS model_version VARCHAR(64);
CREATE TABLE IF NOT EXISTS hypothesis_registry (
    id BIGSERIAL PRIMARY KEY,
    hypothesis TEXT NOT NULL UNIQUE,
    evidence TEXT NOT NULL,
    status VARCHAR(24) NOT NULL DEFAULT 'proposed',
    sample_count INT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS market_regime (
    id BIGSERIAL PRIMARY KEY,
    regime VARCHAR(32) NOT NULL,
    btc_trend_pct DOUBLE PRECISION,
    volatility_pct DOUBLE PRECISION,
    captured_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS dataset_versions (
    version VARCHAR(32) PRIMARY KEY,
    row_count INT NOT NULL,
    checksum VARCHAR(64) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS model_registry (
    id BIGSERIAL PRIMARY KEY,
    name VARCHAR(64) NOT NULL,
    role VARCHAR(16) NOT NULL,
    status VARCHAR(16) NOT NULL,
    dataset_version VARCHAR(32),
    sample_count INT,
    metrics JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS funnel_snapshots (
    id BIGSERIAL PRIMARY KEY,
    pair VARCHAR(32) NOT NULL,
    evaluations INT NOT NULL,
    gates JSONB NOT NULL,
    captured_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS strategy_candidates (
    id BIGSERIAL PRIMARY KEY,
    variant VARCHAR(32) NOT NULL,
    sample_count INT NOT NULL,
    expectancy_r DOUBLE PRECISION,
    baseline_expectancy_r DOUBLE PRECISION,
    win_rate DOUBLE PRECISION,
    status VARCHAR(16) NOT NULL,
    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS pair_scores (
    pair VARCHAR(32) PRIMARY KEY,
    liquidity_score DOUBLE PRECISION,
    volatility_pct DOUBLE PRECISION,
    range_pct DOUBLE PRECISION,
    completeness_pct DOUBLE PRECISION,
    shadow_n INT,
    shadow_expectancy_r DOUBLE PRECISION,
    score DOUBLE PRECISION,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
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


def candle_pair(p):
    p = p.upper().replace("/", "").replace(":", "")
    return f"{p[:-4]}/USDT:USDT" if p.endswith("USDT") else p


async def build_experience(conn):
    rows = await conn.fetch("""
        SELECT i.trade_id, i.pair, i.side::text AS side, i.price,
               i.stop_loss, i.created_at,
               (SELECT d.decision::text FROM risk_decisions d
                WHERE d.trade_id=i.trade_id ORDER BY d.id DESC LIMIT 1) AS decision,
               s.status, s.exit_reason, s.r_multiple, s.pnl_usdt,
               s.mfe_pct, s.mae_pct, s.holding_minutes, s.costs_usdt
        FROM trade_intents i
        LEFT JOIN shadow_outcomes s
          ON s.trade_id=i.trade_id AND s.variant='original'
        WHERE s.status='closed'
          AND i.trade_id NOT IN (SELECT trade_id FROM experience_records)
        LIMIT 500
    """)
    n = 0
    for r in rows:
        prior = await conn.fetch("""
            SELECT close, volume FROM market_candles
            WHERE pair=$1 AND timeframe='5m' AND timestamp <= $2
            ORDER BY timestamp DESC LIMIT 48
        """, candle_pair(r["pair"]), r["created_at"])
        trend = vol = vratio = None
        if len(prior) >= 12:
            closes = [float(c["close"]) for c in reversed(prior)]
            vols = [float(c["volume"] or 0) for c in reversed(prior)]
            sma = statistics.mean(closes)
            trend = (closes[-1] / sma - 1) * 100 if sma else None
            rets = [math.log(closes[i] / closes[i-1])
                    for i in range(1, len(closes)) if closes[i-1] > 0]
            vol = statistics.pstdev(rets) * 100 if len(rets) > 2 else None
            avg_v = statistics.mean(vols[:-1]) if len(vols) > 1 else 0
            vratio = vols[-1] / avg_v if avg_v else None
        entry = float(r["price"] or 0)
        sl_pct = abs(entry - float(r["stop_loss"] or entry)) / entry * 100 if entry else None
        await conn.execute("""
            INSERT INTO experience_records (trade_id, pair, side, decision,
                entry_price, sl_pct, trend_pct, volatility_pct, volume_ratio,
                hour_utc, outcome_status, exit_reason, r_multiple, pnl_usdt,
                mfe_pct, mae_pct, holding_minutes, costs_usdt, created_at)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19)
            ON CONFLICT (trade_id) DO NOTHING
        """, r["trade_id"], r["pair"], r["side"], r["decision"], entry, sl_pct,
            trend, vol, vratio, r["created_at"].hour, r["status"],
            r["exit_reason"], r["r_multiple"], r["pnl_usdt"], r["mfe_pct"],
            r["mae_pct"], r["holding_minutes"], r["costs_usdt"], r["created_at"])
        n += 1
    total = await conn.fetchval("SELECT count(*) FROM experience_records")
    print(f"experience: +{n} baru, total {total}")
    return total


async def build_dataset(conn):
    rows = await conn.fetch(
        "SELECT * FROM experience_records ORDER BY created_at")
    payload = json.dumps([dict(r) for r in rows], default=str, sort_keys=True)
    checksum = hashlib.sha256(payload.encode()).hexdigest()
    version = "ds-" + checksum[:12]
    await conn.execute("""
        INSERT INTO dataset_versions (version, row_count, checksum)
        VALUES ($1,$2,$3) ON CONFLICT (version) DO NOTHING
    """, version, len(rows), checksum)
    print(f"dataset: {version} rows={len(rows)}")
    return version, rows


async def pair_intelligence(conn):
    pairs = await conn.fetch("""
        SELECT pair, count(*) AS n, avg(volume*close) AS quote_vol,
               avg((high-low)/NULLIF(close,0))*100 AS range_pct,
               max(timestamp) AS last_ts, min(timestamp) AS first_ts
        FROM market_candles WHERE timeframe='5m'
          AND timestamp > now() - interval '24 hours'
        GROUP BY pair
    """)
    if not pairs:
        print("pair intelligence: tidak ada candle 24 jam terakhir")
        return
    max_qv = max(float(p["quote_vol"] or 0) for p in pairs) or 1
    for p in pairs:
        completeness = min(100.0, p["n"] / 288 * 100)
        liq = math.log10(1 + float(p["quote_vol"] or 0)) / math.log10(1 + max_qv) * 100
        shadow = await conn.fetchrow("""
            SELECT count(*) AS n, avg(r_multiple) AS exp_r FROM shadow_outcomes
            WHERE variant='original' AND status='closed'
              AND replace(replace(pair,'/',''),':','') =
                  replace(replace($1,'/',''),':','')
        """, p["pair"])
        score = 0.5 * liq + 0.5 * completeness
        await conn.execute("""
            INSERT INTO pair_scores (pair, liquidity_score, range_pct,
                completeness_pct, shadow_n, shadow_expectancy_r, score)
            VALUES ($1,$2,$3,$4,$5,$6,$7)
            ON CONFLICT (pair) DO UPDATE SET liquidity_score=EXCLUDED.liquidity_score,
                range_pct=EXCLUDED.range_pct,
                completeness_pct=EXCLUDED.completeness_pct,
                shadow_n=EXCLUDED.shadow_n,
                shadow_expectancy_r=EXCLUDED.shadow_expectancy_r,
                score=EXCLUDED.score, updated_at=now()
        """, p["pair"], liq, float(p["range_pct"] or 0), completeness,
            shadow["n"], shadow["exp_r"], score)
    top = await conn.fetch(
        "SELECT pair, round(score::numeric,1) AS s FROM pair_scores "
        "ORDER BY score DESC LIMIT 5")
    print("pair intelligence:", [(t["pair"], float(t["s"])) for t in top])


async def diagnostics(conn):
    issues = []
    # Pair yang rotasi keluar universe dinamis memang berhenti terisi;
    # itu bukan kegagalan feed. Yang abnormal: pair aktif (candle dalam
    # 2 jam terakhir) tiba-tiba berhenti >20 menit.
    stale = await conn.fetchval("""
        SELECT count(*) FROM (SELECT pair, max(timestamp) AS last_ts
        FROM market_candles WHERE timeframe='5m' GROUP BY pair) t
        WHERE last_ts < now() - interval '20 minutes'
          AND last_ts > now() - interval '2 hours'
    """)
    # Rotasi universe membuat 1-2 pair berhenti itu normal; stall feed
    # bersifat sistemik (banyak pair bersamaan) -> alarm global.
    # Gangguan satu pair tetap dicatat sebagai insiden info per-pair
    # (dedup 6 jam) tanpa alarm global.
    if stale and stale >= 5:
        issues.append(("stale_market_data", "warning",
                       f"{stale} pair aktif berhenti terisi >20 menit bersamaan"))
    elif stale:
        stalled = await conn.fetch("""
            SELECT pair FROM (SELECT pair, max(timestamp) AS last_ts
            FROM market_candles WHERE timeframe='5m' GROUP BY pair) t
            WHERE last_ts < now() - interval '20 minutes'
              AND last_ts > now() - interval '2 hours'
        """)
        import uuid as _uuid
        for row in stalled:
            recent = await conn.fetchval("""
                SELECT count(*) FROM incidents
                WHERE incident_type='pair_stall' AND title=$1
                  AND created_at > now() - interval '6 hours'
            """, row["pair"])
            if not recent:
                await conn.execute("""
                    INSERT INTO incidents (incident_id, incident_type,
                        severity, title, description, related_ids, status,
                        created_at)
                    VALUES ($1,'pair_stall','info',$2,$3,'{}','open',
                            now() AT TIME ZONE 'utc')
                """, _uuid.uuid4().hex[:16], row["pair"],
                    f"{row['pair']} berhenti terisi >20 menit (satu pair)")
    # Pipeline failure: funnel tidak ter-update >3 jam
    funnel_age = await conn.fetchval("""
        SELECT extract(epoch FROM now() - max(captured_at)) / 3600
        FROM funnel_snapshots""")
    if funnel_age is not None and funnel_age > 3:
        issues.append(("pipeline_failure", "warning",
                       f"funnel tidak ter-update {funnel_age:.1f} jam"))
    # Data drift: rata-rata volatilitas experience 3 hari terakhir vs
    # sebelumnya; butuh minimal 10 sampel tiap sisi agar tidak berisik.
    drift = await conn.fetchrow("""
        SELECT avg(volatility_pct) FILTER (
                   WHERE created_at > now() - interval '3 days') AS recent,
               avg(volatility_pct) FILTER (
                   WHERE created_at <= now() - interval '3 days') AS older,
               count(*) FILTER (
                   WHERE created_at > now() - interval '3 days') AS n_recent,
               count(*) FILTER (
                   WHERE created_at <= now() - interval '3 days') AS n_older
        FROM experience_records""")
    if (drift["n_recent"] >= 10 and drift["n_older"] >= 10
            and drift["older"] and drift["recent"]
            and abs(drift["recent"] / drift["older"] - 1) > 0.5):
        issues.append(("data_drift", "info",
                       f"volatilitas rata-rata berubah "
                       f"{drift['older']:.3f} -> {drift['recent']:.3f}"))
    # Retensi: snapshot funnel >30 hari dibuang (ringkasan tetap di DB
    # melalui snapshot terbaru per pair).
    await conn.execute(
        "DELETE FROM funnel_snapshots WHERE captured_at < now() - interval '30 days'")
    rej = await conn.fetchrow("""
        SELECT count(*) FILTER (WHERE decision='rejected') AS rej,
               count(*) AS total FROM risk_decisions
        WHERE timestamp > now() - interval '1 hour'
    """)
    if rej["total"] >= 20 and rej["rej"] / rej["total"] > 0.95:
        issues.append(("abnormal_rejection_rate", "warning",
                       f"{rej['rej']}/{rej['total']} ditolak dalam 1 jam"))
    backlog = await conn.fetchval("""
        SELECT count(*) FROM trade_intents i WHERE NOT EXISTS (
            SELECT 1 FROM shadow_outcomes s WHERE s.trade_id=i.trade_id
              AND s.variant='original' AND s.status IN ('closed','invalid'))
          AND i.created_at < now() - interval '26 hours'
    """)
    if backlog:
        issues.append(("shadow_backlog", "warning",
                       f"{backlog} intent >26 jam belum ter-evaluasi shadow"))
    import uuid
    for kind, sev, detail in issues:
        await conn.execute("""
            INSERT INTO incidents (incident_id, incident_type, severity,
                title, description, related_ids, status, created_at)
            VALUES ($1,$2,$3,$4,$5,'{}','open', now() AT TIME ZONE 'utc')
        """, uuid.uuid4().hex[:16], kind, sev, kind, detail)
    print(f"diagnostics: {len(issues)} isu", [i[0] for i in issues])
    return issues


async def learning_gate(conn):
    rows = await conn.fetch("""
        SELECT * FROM experience_records
        WHERE r_multiple IS NOT NULL ORDER BY created_at
    """)
    wins = sum(1 for r in rows if r["r_multiple"] > 0)
    losses = len(rows) - wins
    ess = effective_sample_size(rows)
    print(f"learning gate: sampel={len(rows)} ESS={ess:.1f} win={wins} loss={losses} "
          f"(syarat >={MIN_LEARNING_SAMPLES} independen, per kelas >={MIN_CLASS_SAMPLES})")
    if len(rows) < MIN_LEARNING_SAMPLES or min(wins, losses) < MIN_CLASS_SAMPLES:
        print("learning: MENUNGGU sampel — pengumpulan data berlanjut otomatis")
        return
    # Sampel independen: sinyal pair sama dalam jendela 4 jam dihitung
    # satu (mencegah inflasi sampel dari sinyal berkorelasi).
    independent = 0
    last_seen = {}
    for r in rows:
        prev = last_seen.get(r["pair"])
        if prev is None or (r["created_at"] - prev).total_seconds() >= 4 * 3600:
            independent += 1
            last_seen[r["pair"]] = r["created_at"]
    print(f"learning gate: sampel independen={independent}")
    if independent < MIN_LEARNING_SAMPLES:
        print("learning: MENUNGGU sampel independen — pengumpulan berlanjut")
        return
    # Rolling walk-forward 3 fold berbasis waktu; fold terakhir juga
    # grouped: pair di test tidak muncul di train fold tersebut bila
    # memungkinkan (pencegahan leakage antar-pair).
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    def feats(r):
        return [1.0 if r["side"] == "buy" else 0.0, r["sl_pct"] or 0,
                r["trend_pct"] or 0, r["volatility_pct"] or 0,
                r["volume_ratio"] or 1.0, (r["hour_utc"] or 0) / 24]
    aucs = []
    n = len(rows)
    # Purged walk-forward: sampel train yang horizon outcome-nya
    # (maks 24 jam) tumpang tindih awal test dibuang; embargo 24 jam
    # setelah fold test sebelum fold berikutnya memakai data itu.
    from datetime import timedelta as _td
    for fold in range(3):
        cut = int(n * (0.5 + 0.15 * fold))
        end = int(n * (0.65 + 0.15 * fold)) if fold < 2 else n
        test = rows[cut:end]
        if not test:
            continue
        purge_before = test[0]["created_at"] - _td(hours=24)
        train = [r for r in rows[:cut] if r["created_at"] <= purge_before]
        if fold == 2:
            test_pairs = {r["pair"] for r in test}
            grouped = [r for r in train if r["pair"] not in test_pairs]
            if len(grouped) >= 40:
                train = grouped
        ytr = [1 if r["r_multiple"] > 0 else 0 for r in train]
        yte = [1 if r["r_multiple"] > 0 else 0 for r in test]
        if len(set(ytr)) < 2 or len(set(yte)) < 2:
            continue
        model = LogisticRegression(max_iter=500).fit(
            [feats(r) for r in train], ytr)
        aucs.append(roc_auc_score(
            yte, model.predict_proba([feats(r) for r in test])[:, 1]))
    auc = sum(aucs) / len(aucs) if aucs else None
    version, _ = await build_dataset(conn)
    await conn.execute("""
        INSERT INTO model_registry (name, role, status, dataset_version,
            sample_count, metrics)
        VALUES ('shadow-win-classifier','challenger','candidate',$1,$2,$3)
    """, version, len(rows),
        json.dumps({"auc_walkforward": auc, "folds": aucs, "independent_samples": independent, "wins": wins, "losses": losses}))
    print(f"learning: challenger terdaftar candidate, AUC OOS={auc} "
          "(promosi butuh approval Noir)")



async def funnel_ingest(conn):
    path = os.getenv("FUNNEL_PATH", "/tmp/signal_funnel.json")
    if not os.path.exists(path):
        print("funnel: berkas belum ada (menunggu flush strategi)")
        return
    with open(path) as fh:
        data = json.load(fh)
    pairs = data.get("pairs", {})
    for pair, entry in pairs.items():
        await conn.execute("""
            INSERT INTO funnel_snapshots (pair, evaluations, gates)
            VALUES ($1,$2,$3)
        """, pair, entry.get("evaluations", 0), json.dumps(entry.get("gates", {})))
    # Gerbang paling memblokir secara agregat
    blockers = {}
    for entry in pairs.values():
        for gate, counts in entry.get("gates", {}).items():
            if gate.startswith("enter_"):
                continue
            blockers[gate] = blockers.get(gate, 0) + counts.get("fail", 0)
    top = sorted(blockers.items(), key=lambda kv: -kv[1])[:5]
    print(f"funnel: {len(pairs)} pair, gerbang paling memblokir: {top}")


async def candidate_evaluation(conn):
    """Self-improving: evaluasi varian shadow sebagai kandidat strategi.
    Kandidat hanya berstatus 'candidate' — penerapan butuh approval."""
    rows = await conn.fetch("""
        SELECT variant, count(*) AS n, avg(r_multiple) AS exp_r,
               avg(CASE WHEN r_multiple > 0 THEN 1.0 ELSE 0.0 END) AS wr,
               avg(costs_usdt) AS avg_cost
        FROM shadow_outcomes WHERE status='closed' GROUP BY variant
    """)
    # Perbandingan berpasangan per sinyal asal + drawdown kurva R kumulatif
    paired = {}
    diffs = await conn.fetch("""
        SELECT v.variant, (v.r_multiple - o.r_multiple) AS diff
        FROM shadow_outcomes v
        JOIN shadow_outcomes o
          ON o.trade_id = v.trade_id AND o.variant = 'original'
        WHERE v.status='closed' AND o.status='closed'
          AND v.variant <> 'original'
    """)
    for d in diffs:
        paired.setdefault(d["variant"], []).append(float(d["diff"]))
    curves = await conn.fetch("""
        SELECT variant, r_multiple FROM shadow_outcomes
        WHERE status='closed' ORDER BY variant, evaluated_at
    """)
    drawdowns = {}
    state = {}
    for c in curves:
        s = state.setdefault(c["variant"], {"cum": 0.0, "peak": 0.0, "dd": 0.0})
        s["cum"] += float(c["r_multiple"] or 0)
        s["peak"] = max(s["peak"], s["cum"])
        s["dd"] = max(s["dd"], s["peak"] - s["cum"])
        drawdowns[c["variant"]] = s["dd"]
    base = next((r for r in rows if r["variant"] == "original"), None)
    for r in rows:
        if r["variant"] == "original":
            continue
        status = "insufficient_sample"
        d = paired.get(r["variant"], [])
        t_stat = None
        if len(d) >= 10:
            mean_d = statistics.mean(d)
            sd_d = statistics.pstdev(d) or 1e-9
            t_stat = mean_d / (sd_d / math.sqrt(len(d)))
        if r["n"] >= 50 and base and base["exp_r"] is not None:
            better = (r["exp_r"] or 0) > base["exp_r"]
            confident = t_stat is not None and t_stat > 1.65
            dd_ok = drawdowns.get(r["variant"], 0) <= drawdowns.get("original", 0) * 1.25 + 1e-9
            status = ("candidate" if (better and confident and dd_ok)
                      else "rejected_by_evidence")
        await conn.execute("""
            INSERT INTO strategy_candidates (variant, sample_count,
                expectancy_r, baseline_expectancy_r, win_rate, status)
            VALUES ($1,$2,$3,$4,$5,$6)
        """, r["variant"], r["n"], r["exp_r"],
            base["exp_r"] if base else None, r["wr"], status)
    print("candidates:", [(r["variant"], r["n"]) for r in rows] or "belum ada sampel closed")


def effective_sample_size(rows):
    """ESS: sampel yang tumpang tindih waktu (<4 jam, pair apa pun karena
    korelasi pasar) dihitung berbobot menurun. ESS = (sum w)^2/sum w^2
    dengan w=1 untuk sampel pertama klaster, 0.25 untuk yang berdekatan."""
    weights = []
    last_ts = None
    for r in rows:
        if last_ts is None or (r["created_at"] - last_ts).total_seconds() >= 4 * 3600:
            weights.append(1.0)
            last_ts = r["created_at"]
        else:
            weights.append(0.25)
    if not weights:
        return 0.0
    s = sum(weights)
    return s * s / sum(w * w for w in weights)


async def regime_and_hypotheses(conn):
    btc = await conn.fetch("""
        SELECT close FROM market_candles
        WHERE pair='BTC/USDT:USDT' AND timeframe='5m'
        ORDER BY timestamp DESC LIMIT 288""")
    if len(btc) >= 100:
        closes = [float(c["close"]) for c in reversed(btc)]
        trend = (closes[-1] / statistics.mean(closes) - 1) * 100
        rets = [math.log(closes[i]/closes[i-1]) for i in range(1, len(closes))]
        vol = statistics.pstdev(rets) * 100
        regime = ("trending_up" if trend > 0.5 else
                  "trending_down" if trend < -0.5 else "ranging")
        if vol > 0.25:
            regime += "_highvol"
        await conn.execute("""
            INSERT INTO market_regime (regime, btc_trend_pct, volatility_pct)
            VALUES ($1,$2,$3)""", regime, trend, vol)
        print(f"regime: {regime} trend={trend:.2f}% vol={vol:.3f}%")
    # Hipotesis dari bukti varian (koreksi multiple testing: 5 varian,
    # ambang signifikansi dibagi 5 — dicatat, bukan diklaim lolos).
    rows = await conn.fetch("""
        SELECT variant, count(*) AS n, avg(r_multiple) AS exp_r
        FROM shadow_outcomes WHERE status='closed' GROUP BY variant""")
    base = next((r for r in rows if r["variant"] == "original"), None)
    if base and base["n"] >= 10:
        for r in rows:
            if r["variant"] == "original" or r["n"] < 10:
                continue
            diff = float(r["exp_r"] or 0) - float(base["exp_r"] or 0)
            if abs(diff) >= 0.1:
                hyp = (f"Varian {r['variant']} {'lebih baik' if diff>0 else 'lebih buruk'} "
                       f"dari original sebesar {diff:+.3f}R")
                await conn.execute("""
                    INSERT INTO hypothesis_registry (hypothesis, evidence,
                        status, sample_count)
                    VALUES ($1,$2,'proposed',$3)
                    ON CONFLICT (hypothesis) DO NOTHING
                """, hyp,
                    f"n={r['n']} vs baseline n={base['n']}; "
                    f"multiple-testing: 5 varian, perlu konfirmasi OOS",
                    r["n"])
    print("hypotheses: registry diperbarui")

async def dashboard(conn, path):
    intents = await conn.fetchval("SELECT count(*) FROM trade_intents")
    decisions = await conn.fetch(
        "SELECT decision::text AS d, count(*) AS n FROM risk_decisions GROUP BY 1")
    shadow = await conn.fetch("""
        SELECT variant, status, count(*) AS n,
               round(coalesce(sum(pnl_usdt),0)::numeric,2) AS pnl,
               round(avg(r_multiple)::numeric,3) AS exp_r
        FROM shadow_outcomes GROUP BY variant, status ORDER BY variant, status""")
    experience = await conn.fetchval("SELECT count(*) FROM experience_records")
    pairs = await conn.fetch("""
        SELECT pair, round(score::numeric,1) AS s, shadow_n,
               round(completeness_pct::numeric,0) AS comp,
               round(coalesce(shadow_expectancy_r,0)::numeric,3) AS exp_r
        FROM pair_scores ORDER BY score DESC LIMIT 15""")
    incidents = await conn.fetch(
        "SELECT incident_type AS kind, severity, description AS detail, "
        "created_at FROM incidents ORDER BY created_at DESC LIMIT 10")
    models = await conn.fetch(
        "SELECT name, role, status, sample_count FROM model_registry "
        "ORDER BY id DESC LIMIT 5")
    candidates = await conn.fetch("""
        SELECT DISTINCT ON (variant) variant, sample_count, status,
               round(coalesce(expectancy_r,0)::numeric,3) AS exp_r
        FROM strategy_candidates ORDER BY variant, id DESC""")
    funnel = await conn.fetch("""
        SELECT DISTINCT ON (pair) pair, evaluations, gates
        FROM funnel_snapshots ORDER BY pair, id DESC""")
    blockers = {}
    for f in funnel:
        gates = f["gates"] if isinstance(f["gates"], dict) else json.loads(f["gates"])
        for gate, counts in gates.items():
            if not gate.startswith("enter_"):
                blockers[gate] = blockers.get(gate, 0) + counts.get("fail", 0)
    exp_rows = await conn.fetch(
        "SELECT created_at FROM experience_records ORDER BY created_at")
    ess = effective_sample_size(exp_rows)
    traces = await conn.fetch("""
        SELECT i.trade_id, i.pair, i.side::text AS side,
               d.decision::text AS decision, s.exit_reason,
               round(s.r_multiple::numeric,2) AS r
        FROM trade_intents i
        LEFT JOIN risk_decisions d ON d.trade_id=i.trade_id
        LEFT JOIN shadow_outcomes s ON s.trade_id=i.trade_id
             AND s.variant='original'
        ORDER BY i.created_at DESC LIMIT 10""")
    hyps = await conn.fetch(
        "SELECT hypothesis, status, sample_count FROM hypothesis_registry "
        "ORDER BY id DESC LIMIT 10")
    regime_row = await conn.fetchrow(
        "SELECT regime, captured_at FROM market_regime ORDER BY id DESC LIMIT 1")
    freshness = await conn.fetchval("""
        SELECT extract(epoch FROM now() - max(timestamp)) / 60
        FROM market_candles WHERE timeframe='5m'""")
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    def table(headers, rows, cls=""):
        h = "".join(f"<th>{x}</th>" for x in headers)
        b = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>"
                    for r in rows) or "<tr><td colspan=9>belum ada data</td></tr>"
        return f"<div class=wrap><table class='{cls}'><tr>{h}</tr>{b}</table></div>"

    def bars(items):
        if not items:
            return "<p>belum ada data</p>"
        mx = max(abs(v) for _, v in items) or 1
        out = []
        for label, v in items:
            w = abs(v) / mx * 100
            color = "#4caf7d" if v >= 0 else "#e05d5d"
            out.append(
                f"<div class=bar><span>{label}</span>"
                f"<div class=track><div style='width:{w:.0f}%;background:{color}'></div></div>"
                f"<b>{v}</b></div>")
        return "".join(out)

    shadow_pnl = [(s["variant"], float(s["pnl"])) for s in shadow
                  if s["status"] == "closed"]
    html = f"""<!DOCTYPE html><html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="refresh" content="300">
<title>Trading Intelligence Dashboard</title>
<style>
body{{font-family:system-ui;margin:1.5rem;background:#0f1115;color:#e6e6e6;max-width:1100px}}
.wrap{{overflow-x:auto}}table{{border-collapse:collapse;margin:.5rem 0 1.5rem;width:100%}}
td,th{{border:1px solid #2c313a;padding:.35rem .7rem;text-align:left;font-size:.92rem}}
th{{background:#1a1e26}}h2{{margin-top:2rem;font-size:1.15rem}}
.bar{{display:flex;align-items:center;gap:.6rem;margin:.25rem 0}}
.bar span{{width:150px;font-size:.9rem}}.track{{flex:1;background:#1a1e26;height:14px;border-radius:3px}}
.track div{{height:100%;border-radius:3px}}
input{{background:#1a1e26;color:#e6e6e6;border:1px solid #2c313a;padding:.4rem .6rem;border-radius:4px}}
.cards{{display:flex;gap:1rem;flex-wrap:wrap}}.card{{background:#161a21;padding:1rem;border-radius:8px;min-width:150px}}
.card b{{font-size:1.5rem;display:block}}
</style></head><body>
<h1>Trading Intelligence Dashboard</h1>
<p>Data aktual per {now} · DRY-RUN/demo · kill switch ORANGE (menunggu reset Noir) · auto-refresh 5 menit</p>
<div class=cards>
<div class=card><b>{intents}</b>total intent</div>
<div class=card><b>{experience}</b>experience (syarat belajar {MIN_LEARNING_SAMPLES})</div>
<div class=card><b>{len(pairs)}</b>pair ter-skor</div>
<div class=card><b>{len(incidents)}</b>insiden terakhir</div>
<div class=card><b>{ess:.1f}</b>effective sample size</div>
<div class=card><b>{regime_row['regime'] if regime_row else '-'}</b>regime pasar BTC</div>
<div class=card><b>{freshness:.0f} mnt</b>usia candle terakhir</div>
</div>
<p>Learning readiness: {experience}/{MIN_LEARNING_SAMPLES} sampel, ESS {ess:.1f} — {'siap evaluasi training' if ess >= MIN_LEARNING_SAMPLES else 'belum cukup, pengumpulan berlanjut'}</p>
<h2>Signal Funnel — gerbang paling memblokir</h2>
{bars(sorted(blockers.items(), key=lambda kv: -kv[1]))}
<h2>Keputusan Risk-Gateway</h2>
{table(['keputusan','jumlah'], [(d['d'], d['n']) for d in decisions])}
<h2>Shadow Trading — PnL hipotetis per varian (closed)</h2>
{bars(shadow_pnl)}
{table(['varian','status','n','PnL USDT','expectancy R'],
       [(s['variant'], s['status'], s['n'], s['pnl'], s['exp_r']) for s in shadow])}
<h2>Kandidat Strategi (self-improving)</h2>
{table(['varian','sampel','expectancy R','status'],
       [(c['variant'], c['sample_count'], c['exp_r'], c['status']) for c in candidates])}
<h2>Pair Intelligence</h2>
<input id=f placeholder="filter pair..." oninput="document.querySelectorAll('#pairs tr').forEach((r,i)=>{{if(i)r.style.display=r.textContent.toLowerCase().includes(this.value.toLowerCase())?'':'none'}})">
{table(['pair','score','kelengkapan %','shadow n','expectancy R'],
       [(p['pair'], p['s'], p['comp'], p['shadow_n'], p['exp_r']) for p in pairs], cls='')}
<script>document.querySelectorAll('table')[3].id='pairs'</script>
<h2>Model Registry</h2>
{table(['nama','role','status','sampel'],
       [(m['name'], m['role'], m['status'], m['sample_count']) for m in models])}
<h2>Decision Trace Terakhir</h2>
{table(['trade_id','pair','sisi','keputusan','exit shadow','R'],
       [(t['trade_id'][:28], t['pair'], t['side'], t['decision'],
         t['exit_reason'], t['r']) for t in traces])}
<h2>Hypothesis Registry</h2>
{table(['hipotesis','status','sampel'],
       [(h['hypothesis'], h['status'], h['sample_count']) for h in hyps])}
<h2>Insiden Terakhir</h2>
{table(['jenis','severity','detail','waktu'],
       [(i['kind'], i['severity'], i['detail'], i['created_at']) for i in incidents])}
</body></html>"""
    with open(path, "w") as f:
        f.write(html)
    print(f"dashboard: {path}")

async def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    conn = await connect()
    if cmd in ("all", "experience"):
        await build_experience(conn)
        await build_dataset(conn)
    if cmd in ("all", "regime"):
        await regime_and_hypotheses(conn)
    if cmd in ("all", "funnel"):
        await funnel_ingest(conn)
        await candidate_evaluation(conn)
    if cmd in ("all", "pairs"):
        await pair_intelligence(conn)
    if cmd in ("all", "diagnostics"):
        await diagnostics(conn)
    if cmd in ("all", "learning"):
        await learning_gate(conn)
    if cmd in ("all", "dashboard"):
        await dashboard(conn, os.getenv("DASHBOARD_PATH", "/tmp/dashboard.html"))
    await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
