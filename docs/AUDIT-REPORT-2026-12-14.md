# Trading Bot Risk Audit & Repair — 2026-12-14

## Executive Summary
659 entry ditolak dalam 2 hari bukan karena strategi tidak menghasilkan sinyal,
dan bukan karena risk-gateway terlalu ketat. Tiga penyebab terbukti dari kode + log:

1. **Bug leverage di position sizing** — strategi menghitung stake seolah leverage 1x,
   padahal leverage aktual 5x. Risiko yang dimaksud 1% equity (10 USDT) menjadi
   3,75% (37,5 USDT) dan selalu ditolak cap policy 2% (20 USDT).
2. **Kill switch ORANGE basi (stale)** — tidak ada TTL dan tidak ada auto-recovery.
   Trigger (feed stale/anomaly) sudah tidak aktif (feed segar 22 detik saat audit),
   tetapi orange menetap selamanya sampai reset manual ber-PIN.
3. **Retry spam** — sinyal yang ditolak divalidasi ulang setiap iterasi bot (~1 detik)
   tanpa cooldown. 659 penolakan = retry beberapa sinyal persisten (7 pair),
   bukan 659 sinyal unik.

Semua perbaikan di bawah sudah diimplementasikan, diuji, dan di-deploy ke dry-run.
Tidak ada batas risiko yang dinaikkan, kill switch tidak dimatikan paksa,
tidak ada bypass, tidak ada live order.

## Current Architecture (terverifikasi)
Docker Compose: freqtrade-runtime (strategi AITradingStrategy, 5m, 40 pair futures
Binance, dry-run 1.000 USDT), risk-gateway (otoritas akhir entry, policy.yaml:
risk 2%/trade, max leverage 5, max 1 posisi), market-data-gateway,
model-inference (ML /predict + /mae-mfe-predict), binance-adapter, redis,
postgres/timescaledb, watchdog cron 5 menit, beszel + uptime-kuma.
Strategi: gerbang konfluensi multi-timeframe (regime makro/taktikal, Hurst,
BTC macro, conf score >= 60/65, ADX >= 25, volume ratio >= 1,5, ML tidak kontra),
custom_stake_amount berbasis ATR, custom_stoploss, confirm_trade_entry memanggil
risk-gateway /validate (fail-closed).

## Root Cause Analysis (bukti)
### RC1 — Leverage double-count di sizing
`base_stake = risk_amount / sl_pct` menghasilkan NOTIONAL, tetapi dipakai sebagai
stake MARGIN. Kerugian saat SL = margin x leverage x sl_pct.
Equity 1.000, risk_pct strategi 1% -> risk_amount 10; conf_mult 0,75 (conf=75 di log);
risiko gateway = 10 x 5 x 0,75 = **37,5** — persis angka di semua penolakan.
Gateway menghitung `actual_risk = |price - stop_loss| x amount` (benar).
Konfigurasi tidak stale; equity kedua sisi sama (paper_equity dikirim strategi).
Ini murni kesalahan formula di strategi.

### RC2 — Kill switch tanpa recovery
`kill_switch:level` di Redis = "orange", TTL -1 (tanpa expiry).
Trigger: market anomaly (severity high), execution alert (nonaktif default),
dead-man feed stale > 600 detik. Dead-man loop mempublikasikan alert "recovered"
saat feed segar lagi tetapi TIDAK membersihkan kill switch. Anomaly handler juga
tidak pernah membersihkan. Satu-satunya jalan keluar: POST /killswitch ber-PIN
atau discord-bot. Saat audit feed segar (22 detik) -> orange adalah stale state.
Source pemicu orange saat ini tidak tercatat (tidak ada metadata) -> tidak dapat
diverifikasi -> TIDAK dibersihkan otomatis (sesuai aturan: recovery hanya setelah
trigger terverifikasi teratasi).

### RC3 — Rejection retry tanpa cooldown
Log: CONFIRMED 659x = REJECTED 659x, interval ~1 detik untuk pair yang sama
(mis. FIGHT 21:29:58, 21:29:59, 21:30:20 UTC). process_only_new_candles=False
membuat confirm_trade_entry dipanggil tiap iterasi selama sinyal persisten.

### RC4 — ML inference volume
144.619 POST /predict. Cache ada (TTL 55 detik) tetapi candle 5m: 40 pair x
2 sisi = 80 key, refresh tiap 55 detik -> hingga ~125 ribu/hari by design.
Bukan infinite retry; TTL tidak selaras candle.

## Implemented Fixes
### F1 — Adaptive sizing leverage-aware (strategi)
- `stake_margin = risk_budget x (1 - cost_buffer) / (sl_pct x leverage)`,
  cost_buffer default 10% (env SIZING_COST_BUFFER_PCT) untuk fee/slippage/funding.
- Leverage dibulatkan ke atas (exchange integer) agar risiko tidak pernah
  melebihi budget; fallback konservatif 5x bila leverage() gagal.
- Post-sizing validation: cap risiko <= policy 2% equity x 0,90 headroom
  (env RISK_PER_TRADE_PCT, default 0,02 selaras policy.yaml; gateway tetap
  otoritas akhir). Jika stake minimum exchange pun melanggar cap -> skip entry
  (return 0), bukan memaksa min_stake.
- Hasil skenario insiden: risiko diminta 37,5 -> **6,75 USDT** (<= cap 20).

### F2 — Rejection cooldown per candle (strategi)
Penolakan risk-gateway (termasuk gateway unavailable, fail-closed) dicatat per
(pair, side, candle 5m). Sinyal sama dalam candle sama tidak divalidasi ulang;
candle baru = validasi penuh. Log penolakan kini maks 1x/pair/candle.

### F3 — ML cache per-candle (strategi)
Cache /predict valid untuk candle yang sama (batas usia pengaman 360 detik):
maks 1 inference/pair/side/candle = 80/5m (~23 ribu/hari, turun ~5x).
Caller exit-consensus tanpa konteks candle tetap memakai TTL lama.

### F4 — Kill switch metadata + verified recovery (risk-gateway, discord-bot)
- Setiap set kill switch menulis kill_switch:meta {level, reason, source, set_at}.
  Level key lama dipertahankan (backward compatible).
- Dead-man: orange source=dead_man dibersihkan otomatis HANYA setelah feed
  segar terus-menerus >= DEAD_MAN_RECOVERY_SECONDS (default 180) dan meta
  membuktikan source=dead_man. Orange manual/anomaly/execution/unknown tidak
  pernah dibersihkan otomatis. Transisi dicatat di log + alert channel.
- Discord-bot menulis meta source=manual agar override manusia tidak
  terhapus auto-recovery. (Container discord-bot saat ini tidak berjalan.)

## Modified Files
- configs/freqtrade/strategies/AITradingStrategy.py (F1, F2, F3)
- services/risk-gateway/engine.py (F4 meta)
- services/risk-gateway/main.py (F4 source/reason + recovery)
- services/discord-bot/main.py (F4 meta manual)
Backup asli: scratch/backup-20261214-083231/ di server.
Deploy: restart freqtrade-runtime; rebuild + recreate risk-gateway. Keduanya healthy.

## Test Results
- py_compile semua file yang diubah: OK.
- Unit test formula sizing (replica murni): skenario insiden sl 1%-5% ->
  risiko 6,75 <= 20 PASS; multiplier maks <= cap PASS; leverage pecahan
  dibulatkan ke atas PASS; equity kecil di bawah minimum -> skip PASS;
  property test 2.000 kasus acak: risiko tidak pernah > 2% equity PASS.
- Runtime pasca-deploy: container healthy, heartbeat RUNNING, dry-run aktif,
  kill switch orange tetap (tidak terhapus restart — perilaku benar).

## Before vs After
| Metrik | Sebelum | Sesudah |
|---|---|---|
| Risiko diminta per entry | 37,5 USDT (3,75%) | 6,75 USDT (0,675%) |
| Penolakan risk-limit | 659 / 2 hari | 0 yang diharapkan (cap tidak lagi dilanggar) |
| Validasi ulang sinyal sama | ~1/detik | maks 1/candle 5m |
| ML /predict | hingga ~125 rb/hari | maks ~23 rb/hari |
| Kill switch recovery | manual saja, tanpa jejak | metadata + recovery terverifikasi (dead-man) |

Catatan: entry tetap terblokir kill switch ORANGE saat ini sampai reset manual.
Itu perilaku yang benar menurut policy; lihat Recommended Next Milestones.

## Known Limitations / Belum Dikerjakan (jujur)
- Orange saat ini: source tidak diketahui (sebelum metadata ada) -> perlu
  keputusan manusia untuk reset via PIN/discord setelah verifikasi kondisi.
  Kondisi saat audit: feed segar, semua container healthy, 0 posisi terbuka.
- Single Source of Truth risiko: strategi membaca RISK_PER_TRADE_PCT dari env
  (default selaras policy.yaml); belum ada sinkronisasi otomatis dari gateway.
- Shadow trading, rejection analytics persisten (DB), adaptive learning,
  regime intelligence lanjutan, dan dashboard observability penuh BELUM
  dibangun dalam sesi ini. Fondasi yang sudah ada: shared/quant, shared/engines,
  feedback loop order_filled, 14 file test, beszel/uptime-kuma, watchdog.
  Membangunnya perlu milestone terpisah agar tidak mengorbankan stabilitas.
- custom_stoploss dapat memakai jarak struktural lebih lebar dari sl_dist ATR
  yang dikirim ke gateway; risiko realisasi bisa sedikit di atas estimasi
  gateway. Buffer 10% + headroom cap 10% memitigasi, belum mengeliminasi.
- Test suite repo (tests/) belum dijalankan penuh (pytest tidak tersedia di
  host; perlu environment container/venv proyek).

## Rollback Procedure
1. Salin kembali file dari scratch/backup-20261214-083231/ ke lokasi asal.
2. `docker compose restart freqtrade-runtime`
3. `docker compose build risk-gateway && docker compose up -d risk-gateway`
4. Verifikasi: container healthy, heartbeat RUNNING, kill switch tidak berubah.

## Recommended Next Milestones
1. Keputusan reset kill switch orange saat ini (manual, ber-PIN) setelah
   membaca laporan ini — atau biarkan orange dan amati dry-run tetap nol entry.
2. Amati 24 jam dry-run: pastikan tidak ada lagi penolakan "exceeds limit",
   dan entry pertama (bila orange direset) berukuran sesuai risiko <= 2%.
3. Rejection analytics persisten + shadow trading untuk sinyal tertolak.
4. Sinkronisasi risk policy strategi <- risk-gateway (single source of truth).
5. Jalankan test suite repo di environment yang benar; tambah test sizing ke repo.

## Production Readiness
Dry-run: siap lanjut observasi. Live: TIDAK direkomendasikan sebelum milestone
1-2 dan 5 selesai dan dry-run menunjukkan trade nyata yang sehat. trading_mode
policy = demo; tidak ada live order yang diaktifkan dalam pekerjaan ini.
