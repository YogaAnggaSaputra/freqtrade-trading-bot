"""Unit test formula sizing baru (replica murni dari custom_stake_amount).

Skenario wajib Phase 12 #1: risiko lama 37,5 USDT dengan batas 20 USDT
harus menghasilkan penyesuaian ukuran posisi, bukan bypass.
"""
import math

def size_stake(equity, risk_pct, sl_pct, lev_raw, mult=1.0,
               cost_buffer=0.10, policy_pct=0.02, min_stake=1.0):
    lev = max(1.0, float(math.ceil(lev_raw)))
    risk_amount = equity * risk_pct
    effective = risk_amount * (1.0 - cost_buffer)
    base = effective / (sl_pct * lev)
    final = base * mult
    gateway_cap = equity * policy_pct * 0.90
    max_by_risk = gateway_cap / (sl_pct * lev)
    if final > max_by_risk:
        final = max_by_risk
    if final < min_stake and min_stake > max_by_risk:
        return 0.0, lev
    return max(min_stake, final), lev

def gateway_risk(stake_margin, lev, sl_pct):
    # rumus risk-gateway: |price - stop_loss| x amount = notional x sl_pct
    return stake_margin * lev * sl_pct

fails = 0
def check(name, cond, detail=""):
    global fails
    print(("PASS" if cond else "FAIL"), name, detail)
    if not cond:
        fails += 1

# Insiden aktual: equity 1000, niat risiko 1%, lev 5, conf_mult 0.75.
# sl_pct berapa pun, rumus lama memberi risiko = 10 x 5 x 0.75 = 37,5.
for sl in (0.01, 0.015, 0.03, 0.05):
    stake, lev = size_stake(1000, 0.01, sl, 5.0, mult=0.75)
    r = gateway_risk(stake, lev, sl)
    check(f"insiden sl={sl}: risiko {r:.2f} <= 20", r <= 20.0, f"stake={stake:.2f}")
    check(f"insiden sl={sl}: risiko mendekati niat 1% (<=10)", r <= 10.0)

# Multiplier maksimum bertumpuk (vol 1.25 x conf 1.0 x regime 1.0)
stake, lev = size_stake(1000, 0.01, 0.02, 5.0, mult=1.25)
check("mult maks: risiko <= cap 18", gateway_risk(stake, lev, 0.02) <= 18.0,
      f"risiko={gateway_risk(stake, lev, 0.02):.2f}")

# Leverage pecahan dibulatkan ke atas (2.5 -> sizing pakai 3)
stake, lev = size_stake(1000, 0.01, 0.02, 2.5, mult=1.0)
check("lev 2.5 dibulatkan ke 3", lev == 3.0)
check("lev 2.5: risiko aktual di lev 3 <= 10", gateway_risk(stake, 3.0, 0.02) <= 10.0)

# Equity kecil: cap mengikat di bawah min stake -> skip (0.0), bukan bypass
stake, lev = size_stake(20, 0.01, 0.03, 5.0, mult=1.0, min_stake=5.0)
check("equity kecil di bawah minimum -> 0 (skip)", stake == 0.0, f"stake={stake}")

# Property: untuk grid parameter, risiko tidak pernah melebihi cap policy
import itertools, random
random.seed(42)
ok = True
for _ in range(2000):
    eq = random.uniform(50, 50000)
    sl = random.uniform(0.005, 0.08)
    lev_raw = random.uniform(1, 5)
    mult = random.uniform(0.1, 1.6)
    stake, lev = size_stake(eq, 0.01, sl, lev_raw, mult=mult)
    if stake > 0 and gateway_risk(stake, lev, sl) > eq * 0.02 + 1e-9:
        ok = False
        print("  pelanggaran:", eq, sl, lev_raw, mult, stake)
        break
check("property 2000 kasus: risiko <= 2% equity selalu", ok)

print("\nHASIL:", "SEMUA PASS" if fails == 0 else f"{fails} FAIL")
raise SystemExit(1 if fails else 0)
