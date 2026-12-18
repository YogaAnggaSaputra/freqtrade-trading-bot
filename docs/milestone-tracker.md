# Milestone Tracker — Risk Recovery & Trading Intelligence
Terakhir diperbarui: 2026-12-14 (sesi lanjutan 3, otorisasi Noir)

| # | Milestone | Status | Bukti / Catatan |
|---|---|---|---|
| 01 | Controlled kill switch recovery | **BLOCKED — menunggu reset Noir** | Pre-check semua lulus; reset API resmi ditolak HTTP 403 butuh PIN. ORANGE dibiarkan aktif sesuai instruksi Noir; tidak diungkit berulang. Historical trigger: unknown. |
| 02 | Actual SL & risk consistency | **DEPLOYED + RUNTIME VERIFIED** | Helper SL efektif satu sumber; guard ML dynamic SL tidak boleh lebih lebar dari risiko awal disetujui; mitigasi pasca-fill aktif (persempit sl_pct tersimpan, floor tidak membatalkan). |
| 03 | Single source of truth policy | **DEPLOYED (inti)** | Sync /policy + checksum + cap min(policy, ceiling). Atomic reservation live: Lua Redis, release saat ditolak (audit kode). Dry-run maks 1 posisi oleh freqtrade. |
| 04 | Comprehensive testing | **TESTED — 148/148 PASS** | 3 failure lama teratasi: 2x tenacity (dependensi adapter tidak ada di image runtime → scripts/run_tests.sh), 1x test kill-switch outdated (guard TRADE_MODE=live benar; test diperbarui + subtest demo). Assertion tidak dilemahkan. |
| 05 | Persistent rejection intelligence | **DEPLOYED + analytics** | Persist intent+decision; scripts/rejection_report.py (klasifikasi system vs market/risk, penyebab teratas, per pair, shadow avoided-loss). Sampel masih 1 (intent uji). |
| 06 | Shadow trading engine | **DEPLOYED + RUNTIME VERIFIED** | scripts/shadow_evaluator.py, cron 15 menit (flock), tabel shadow_outcomes, 6 varian counterfactual, fee/slippage/funding estimasi, SL-duluan pesimistis, sanity harga entry, dedup (trade_id, variant). Tanpa akses order. Intent sintetis terverifikasi 'invalid'. Menunggu sinyal asli. |
| 07 | Adaptive learning | **DEPLOYED (gate aktif)** | Experience store + dataset versioning (checksum) + learning gate min 100 sampel/20 per kelas + model registry champion-challenger (promosi butuh approval Noir). Status: menunggu sampel, pengumpulan otomatis tiap jam. |
| 08 | Market & pair intelligence | **DEPLOYED (pair scoring)** | pair_scores dari candle aktual 24 jam (likuiditas, kelengkapan data, range, expectancy shadow). Top: BTC 99,8. Regime features anti look-ahead di experience store. Ablation belum. |
| 09 | Observability dashboard | **DEPLOYED** | docs/dashboard.html digenerate tiap jam dari data aktual (keputusan, shadow per varian, pair scores, model registry, insiden). Beszel/Uptime Kuma tetap. |
| 10 | Self-diagnostics | **DEPLOYED (deteksi)** | Pipeline tiap jam: stale market data, abnormal rejection rate, shadow backlog → tabel incidents existing. Temuan pertama: stale_market_data. Safe self-healing terbatas pada recovery terverifikasi dead-man; sisanya human approval. |
| 11 | Performance optimization | **DEPLOYED (inti)** | ML cache per-candle. Resource 2026-12-14 09:37 WIB: RAM 2,1/3,6 GiB, disk 59%, runtime CPU sesaat 101% saat candle baru (normal), gateway 84 MiB. Proses nyangkut 75% CPU sudah hilang sendiri. |
| 12 | Long-running dry-run validation | **MENUNGGU reset ORANGE oleh Noir** | Shadow berjalan selama menunggu. |

## Aturan tetap
- Risk per trade maks 2%, base strategi 1%, leverage maks 5x, maks 1 posisi.
- Tidak ada live order. Risk-gateway otoritas akhir.
- Backup pra-perubahan: scratch/backup-20261214-083231/
- Laporan: docs/risk-audit-2026-12-14.md
- Test: ./scripts/run_tests.sh (152 passed, termasuk test simulasi shadow)
- Shadow: cron */15 log ~/logs/shadow.log; intelligence pipeline cron tiap jam log ~/logs/intelligence.log

## Sesi lanjutan 3 (2026-12-14)
- Stale market data terdiagnosis: 66 pair basi adalah pair yang rotasi keluar universe dinamis (residu historis 5-13 Des), bukan kegagalan feed; 48 pair aktif segar. Diagnostics kini hanya alarm bila >=5 pair aktif stall bersamaan (sistemik). Hasil: 0 isu.
- Signal Funnel Analytics ter-deploy: strategi mencatat pass/fail tiap gerbang per pair (counter ringan, flush atomik 5 menit ke signal_funnel.json), pipeline mengingest ke funnel_snapshots. Data pertama: 41 pair, pemblokir teratas conf_short, conf_long, volume_ok, tactical_ok, adx_ok. Strategi tidak dilonggarkan.
- Adaptive learning disempurnakan: rolling walk-forward 3 fold, fold terakhir grouped per pair, syarat sampel independen (pair sama <4 jam dihitung satu).
- Self-improving: strategy_candidates dievaluasi dari varian shadow (min 50 closed, expectancy vs baseline); status candidate/rejected_by_evidence/insufficient_sample; penerapan butuh approval.
- Dashboard v2: kartu ringkasan, grafik batang funnel & shadow PnL, filter pair, auto-refresh 5 menit, responsif, data aktual.
- Regression: 152/152 PASS. Resource: RAM 2,1/3,6 GiB, load 0,05-0,30.

## Deep System Validation (2026-12-14)
- E2E verify 14/14 PASS (scripts/replay_verify.py): semua tabel pipeline ada, funnel segar 2 menit, shadow backlog 0, 47 pair aktif segar. Ukuran DB 631 MB.
- Historical replay terpisah dari experience aktual (replay_outcomes): 218 simulasi momentum BTC/ETH/SOL 7 hari. Expectancy negatif dengan filter volume (-0,229R, n=35) maupun tanpa (-0,158R, n=183) — bukti filter volume saja tidak menciptakan edge; strategi konfluensi memang harus selektif.
- Learning: purged walk-forward (purge horizon 24 jam) + embargo + grouped + sampel independen.
- Kandidat strategi: perbandingan berpasangan per sinyal asal, t-stat >1,65, drawdown kurva R <=1,25x baseline, min 50 closed.
- Diagnostics: stall satu pair = insiden info dedup 6 jam; stall sistemik >=5 pair = warning global. Retensi funnel_snapshots 30 hari.
- Regression 152/152 PASS. RAM 2,1/3,6 GiB, disk 59%.

## Autonomous Learning & Execution Readiness (2026-12-16)
- Sampel 2 hari: 17 intent asli (semua ditolak ORANGE), 60 shadow closed, 13 experience (tanpa duplikat, fitur lengkap). Expectancy original -0,132R PF 0,82 WR 31% (sampel kecil, belum signifikan). Varian: sl_tight 0,00R, entry_delay +0,233R, tp_3r -0,655R. Entry timing berpasangan selisih 0,001R (tidak terbukti terlalu dini).
- Experience: kolom strategy_version/feature_set_version/model_version ditambah. Counterfactual tidak dihitung sampel independen (hanya original).
- Strategy report: scripts/strategy_report.py (PF, MAE/MFE, biaya, segmentasi sisi/regime/pair).
- Dashboard HP: http://100.120.231.48:8091/ hanya via Tailscale (nginx bind IP Tailscale, terverifikasi 200; publik tidak terjangkau). Regenerasi tiap jam.
- Diagnostics: pipeline-failure (funnel >3 jam), data drift volatilitas (min 10+10 sampel).
- Backup: pg_dump tabel intelligence harian 03:23, retensi 7 hari.
- Regression 152/152 PASS. Blocker tetap: reset ORANGE oleh Noir; sampel belajar 13/100.

## Self-Evolution Engine (2026-12-16)
- ESS terimplementasi: 13 record = ESS 9,3 (klastering temporal). Learning gate memakai ESS.
- Market regime BTC tercatat tiap jam (terakhir trending_down -3,96%).
- Hypothesis registry otomatis dari bukti varian + catatan multiple-testing.
- Self-reflection: false_positive 3, exit_too_late 3, clean_win 4, clean_loss 3 (deskriptif).
- Dashboard: ESS, learning readiness, decision trace, hypothesis registry, regime, freshness. HTTP 200 via Tailscale.
- Backup restore test terisolasi PASS (17/102/13 baris pulih); backup diperbaiki --exclude-table=market_candles (enum types ikut).
- Bug ditemukan & diperbaiki: strategy_candidates.status varchar(16) terlalu pendek.
- Regression 152/152. Confidence calibration menunggu conf score tersimpan per sinyal.
