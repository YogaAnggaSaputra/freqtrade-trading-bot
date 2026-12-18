import json
import os
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

import aiohttp
import redis.asyncio as redis
from policy import CheckResult, PolicyConfig, RiskCheckResult
from spread_guard import SpreadGuard
from sqlalchemy import and_, func, select

from shared.db.models import Deployment, Order, Position, TradeDossier
from shared.db.session import AsyncSessionLocal
from shared.live_account import (
    ENTRY_RESERVATION_SECONDS,
    KILL_SWITCH_KEY,
    LIVE_ACCOUNT_KEY,
    LIVE_ENTRY_KEY,
    LiveAccountSnapshot,
    RELEASE_LIVE_ENTRY_LUA,
    RESERVE_LIVE_ENTRY_LUA,
    verify_live_snapshot,
)
from shared.schemas import OrderStatusEnum, RiskDecisionEnum
from shared.security import get_secret
from shared.engines.lean_framework import (
    BinanceFundingRateModel,
    BinanceTieredMarginModel,
    MaximumSectorExposureRiskManagementModel,
    PortfolioState,
    PortfolioTarget,
    resolve_crypto_sector,
)

MARKET_DATA_GW_URL = os.getenv("MARKET_DATA_GATEWAY_URL", "http://market-data-gateway:8000")
MODEL_INFERENCE_URL = os.getenv("MODEL_INFERENCE_URL", "http://model-inference:8000")


class RiskGateway:
    def __init__(self, policy: PolicyConfig, macro_filter: Any | None = None):
        self.policy = policy
        self._redis: redis.Redis | None = None
        self.macro_filter = macro_filter  # MacroFilter instance (opsional)
        self.margin_model = BinanceTieredMarginModel()
        self.funding_model = BinanceFundingRateModel()

    async def _get_redis(self) -> redis.Redis:
        if self._redis is None:
            self._redis = redis.Redis(
                host=os.getenv("REDIS_HOST", "redis"),
                port=int(os.getenv("REDIS_PORT", "6379")),
                password=get_secret("redis_password"),
                decode_responses=True,
            )
        return self._redis

    async def _set_kill_switch(self, level: str, reason: str = "", source: str = "") -> None:
        """Tulis level kill switch ke Redis (konsisten dengan yang dibaca check_kill_switch).

        Nilai 'green' / None / '' → hapus key (normal operation).
        Metadata (level, reason, source, set_at) disimpan di
        kill_switch:meta untuk audit trail dan verifikasi recovery:
        auto-recovery hanya boleh untuk source yang kondisinya dapat
        diverifikasi ulang (mis. dead_man), bukan untuk override manual.
        """
        r = await self._get_redis()
        if not level or level.lower() in ("green", "none", ""):
            await r.delete("kill_switch:level")
            await r.delete("kill_switch:meta")
        else:
            await r.set("kill_switch:level", level.lower())
            await r.set("kill_switch:meta", json.dumps({
                "level": level.lower(),
                "reason": reason,
                "source": source,
                "set_at": datetime.now(UTC).isoformat(),
            }))

    async def get_kill_switch_meta(self) -> dict | None:
        """Metadata kill switch aktif, atau None jika tidak ada/tidak valid."""
        r = await self._get_redis()
        raw = await r.get("kill_switch:meta")
        if not raw:
            return None
        try:
            meta = json.loads(raw)
            return meta if isinstance(meta, dict) else None
        except (ValueError, TypeError):
            return None

    async def check_kill_switch(self) -> CheckResult:
        r = await self._get_redis()
        level = await r.get("kill_switch:level")
        if level:
            return CheckResult(
                name="kill_switch",
                passed=False,
                reason=f"Kill switch active: {level}",
                details={"level": level}
            )
        return CheckResult(name="kill_switch", passed=True, reason="No active kill switch")

    async def check_macro_event(self) -> CheckResult:
        """
        Cek apakah ada high-impact economic event yang sedang memblokir trading.
        Jika MacroFilter tidak terpasang, check ini selalu pass (fail-open).
        Event FOMC/CPI/Fed → window 2x lebih panjang dari event biasa.
        """
        if self.macro_filter is None:
            return CheckResult(name="macro_event", passed=True, reason="Macro filter not configured")

        is_blocked, reason, event_details = self.macro_filter.check_blocking()
        if is_blocked:
            return CheckResult(
                name="macro_event",
                passed=False,
                reason=reason,
                details=event_details,
            )
        return CheckResult(
            name="macro_event",
            passed=True,
            reason="No high-impact macro events in active block window",
        )

    async def check_environment(self, trade_mode: str) -> CheckResult:
        normalized_req = "demo" if str(trade_mode).lower() in ("demo", "dry", "dry_run", "testnet") else str(trade_mode).lower()
        normalized_pol = "demo" if str(self.policy.trading_mode).lower() in ("demo", "dry", "dry_run", "testnet") else str(self.policy.trading_mode).lower()
        if normalized_req != normalized_pol:
            return CheckResult(
                name="environment",
                passed=False,
                reason=f"Trade mode mismatch: requested {trade_mode}, policy {self.policy.trading_mode}"
            )
        return CheckResult(name="environment", passed=True, reason=f"Mode: {normalized_req}")

    async def check_pair_allowlist(self, pair: str) -> CheckResult:
        normalized = self._normalize_symbol(pair)

        denylist = {
            s.strip().upper()
            for s in os.getenv("PAIR_DENYLIST", "").split(",")
            if s.strip()
        }
        if normalized in denylist:
            return CheckResult(
                name="pair_allowlist",
                passed=False,
                reason=f"Pair {pair} is explicitly denylisted",
            )

        dynamic_enabled = os.getenv("DYNAMIC_UNIVERSE_ENABLED", "false").lower() == "true"
        if dynamic_enabled:
            import json as _json
            max_age = float(os.getenv("UNIVERSE_MAX_AGE_SECONDS", "180"))
            try:
                r = await self._get_redis()
                raw_uni = await r.get("market:universe:active")
            except Exception as exc:
                return CheckResult(
                    name="pair_allowlist",
                    passed=False,
                    reason=f"Dynamic universe unavailable (Redis error, fail-closed): {type(exc).__name__}",
                )
            if not raw_uni:
                return CheckResult(
                    name="pair_allowlist",
                    passed=False,
                    reason="Dynamic universe missing or expired in Redis (fail-closed)",
                )
            try:
                parsed = _json.loads(raw_uni)
            except ValueError:
                return CheckResult(
                    name="pair_allowlist",
                    passed=False,
                    reason="Dynamic universe payload malformed JSON (fail-closed)",
                )
            if not isinstance(parsed, dict) or parsed.get("verified") is not True:
                return CheckResult(
                    name="pair_allowlist",
                    passed=False,
                    reason="Dynamic universe payload unverified or missing metadata (fail-closed)",
                )
            raw_updated = parsed.get("updated_at")
            if not raw_updated:
                return CheckResult(
                    name="pair_allowlist",
                    passed=False,
                    reason="Dynamic universe missing updated_at timestamp (fail-closed)",
                )
            try:
                upd_ts = datetime.fromisoformat(str(raw_updated).replace("Z", "+00:00"))
                if upd_ts.tzinfo is None:
                    upd_ts = upd_ts.replace(tzinfo=UTC)
            except ValueError:
                return CheckResult(
                    name="pair_allowlist",
                    passed=False,
                    reason=f"Dynamic universe invalid updated_at timestamp: {raw_updated}",
                )
            age = (datetime.now(UTC) - upd_ts).total_seconds()
            if age > max_age or age < -30.0:
                return CheckResult(
                    name="pair_allowlist",
                    passed=False,
                    reason=f"Dynamic universe stale ({age:.0f}s > {max_age:.0f}s, fail-closed)",
                    details={"age_seconds": round(age, 1), "max_age_seconds": max_age},
                )
            symbols_raw = parsed.get("symbols")
            if not isinstance(symbols_raw, list) or not symbols_raw:
                return CheckResult(
                    name="pair_allowlist",
                    passed=False,
                    reason="Dynamic universe symbol list empty (fail-closed)",
                )
            active_syms = {self._normalize_symbol(str(s)) for s in symbols_raw if str(s).strip()}
            if normalized in active_syms:
                return CheckResult(
                    name="pair_allowlist",
                    passed=True,
                    reason=f"Pair {pair} allowed (verified dynamic universe, {len(active_syms)} symbols, age={age:.0f}s)",
                    details={"universe_size": len(active_syms), "age_seconds": round(age, 1)},
                )
            return CheckResult(
                name="pair_allowlist",
                passed=False,
                reason=f"Pair {pair} not in active dynamic universe ({len(active_syms)} symbols)",
            )

        if normalized not in self.policy.pair_allowlist:
            return CheckResult(
                name="pair_allowlist",
                passed=False,
                reason=f"Pair {pair} not in allowlist: {self.policy.pair_allowlist}"
            )
        return CheckResult(name="pair_allowlist", passed=True, reason=f"Pair {pair} allowed")

    @staticmethod
    def _pair_variants(pair: str) -> list[str]:
        norm = RiskGateway._normalize_symbol(pair)
        variants = {pair.upper().strip(), norm}
        if norm.endswith("USDT") and len(norm) > 4:
            variants.add(f"{norm[:-4]}/USDT:USDT")
            variants.add(f"{norm[:-4]}/USDT")
        return sorted(variants)

    async def check_reconciliation(self, pair: str) -> CheckResult:
        variants = self._pair_variants(pair)
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(Order).where(
                    and_(
                        Order.pair.in_(variants),
                        Order.status.in_([
                            OrderStatusEnum.SUBMITTED,
                            OrderStatusEnum.PARTIALLY_FILLED,
                            OrderStatusEnum.PROTECTION_PENDING,
                            OrderStatusEnum.UNKNOWN,
                            OrderStatusEnum.RECONCILIATION_REQUIRED,
                        ]),
                    )
                )
            )
            local_orders = result.scalars().all()

            if local_orders:
                return CheckResult(
                    name="reconciliation",
                    passed=False,
                    reason=f"Unreconciled orders exist for {pair}",
                    details={"count": len(local_orders)}
                )
        return CheckResult(name="reconciliation", passed=True, reason="No pending orders")

    async def check_market_data_freshness(self, pair: str, max_age_seconds: int | None = None) -> CheckResult:
        if max_age_seconds is None:
            max_age_seconds = self.policy.market_data_freshness_seconds
        r = await self._get_redis()
        normalized = self._normalize_symbol(pair)
        last_update = await r.get(f"market:last_update:{normalized}")
        if not last_update:
            return CheckResult(
                name="market_data_freshness",
                passed=False,
                reason=f"No market data for {pair}"
            )

        try:
            last_ts = datetime.fromisoformat(str(last_update).replace("Z", "+00:00"))
        except ValueError:
            return CheckResult(
                name="market_data_freshness",
                passed=False,
                reason=f"Invalid market data timestamp: {last_update}"
            )
        if last_ts.tzinfo is None:
            last_ts = last_ts.replace(tzinfo=UTC)

        age = (datetime.now(UTC) - last_ts).total_seconds()
        if age < -30.0:
            return CheckResult(
                name="market_data_freshness",
                passed=False,
                reason=f"Market data timestamp in future (skew={age:.0f}s)",
                details={"age_seconds": age},
            )
        if age > max_age_seconds:
            return CheckResult(
                name="market_data_freshness",
                passed=False,
                reason=f"Market data stale: {age:.0f}s > {max_age_seconds}s",
                details={"age_seconds": age}
            )
        return CheckResult(name="market_data_freshness", passed=True, reason=f"Data fresh: {age:.1f}s")

    async def check_critical_alerts(self) -> CheckResult:
        r = await self._get_redis()
        critical = await r.get("alert:critical")
        if critical:
            return CheckResult(
                name="critical_alerts",
                passed=False,
                reason=f"Critical alert active: {critical}"
            )
        return CheckResult(name="critical_alerts", passed=True, reason="No critical alerts")

    async def check_stop_loss_valid(self, stop_loss: Decimal, entry_price: Decimal, side: str) -> CheckResult:
        if not self.policy.stoploss_mandatory:
            return CheckResult(name="stop_loss", passed=True, reason="SL not mandatory per policy")

        if entry_price <= 0:
            return CheckResult(
                name="stop_loss",
                passed=False,
                reason="Entry/reference price must be > 0 to validate stop loss and risk",
            )

        if stop_loss <= 0:
            return CheckResult(
                name="stop_loss",
                passed=False,
                reason="Stop loss must be > 0"
            )

        side_norm = str(side).strip().lower()
        if side_norm in ("buy", "long"):
            if stop_loss >= entry_price:
                return CheckResult(
                    name="stop_loss",
                    passed=False,
                    reason="Long stop loss must be below entry price"
                )
        elif side_norm in ("sell", "short"):
            if stop_loss <= entry_price:
                return CheckResult(
                    name="stop_loss",
                    passed=False,
                    reason="Short stop loss must be above entry price"
                )
        else:
            return CheckResult(
                name="stop_loss",
                passed=False,
                reason=f"Invalid order side: {side}",
            )
        return CheckResult(name="stop_loss", passed=True, reason="Stop loss valid")

    async def check_risk_per_trade(self, equity: Decimal, risk_amount: Decimal) -> CheckResult:
        eff_pct = Decimal(str(self.policy.risk_per_trade_pct))
        micro_enabled = os.getenv("MICRO_ACCOUNT_MODE", "false").lower() == "true"
        if micro_enabled and Decimal("5") <= equity <= Decimal("25"):
            micro_pct = Decimal(str(os.getenv("MICRO_RISK_PER_TRADE_PCT", "0.06")))
            eff_pct = max(eff_pct, micro_pct)
        max_risk = equity * eff_pct
        if risk_amount > max_risk:
            return CheckResult(
                name="risk_per_trade",
                passed=False,
                reason=f"Risk {risk_amount} exceeds limit {max_risk} ({float(eff_pct)*100:.1f}% equity)"
            )
        return CheckResult(name="risk_per_trade", passed=True, reason=f"Risk {risk_amount} within limit {max_risk}")

    async def check_leverage(self, leverage: int) -> CheckResult:
        if leverage < 1:
            return CheckResult(
                name="leverage",
                passed=False,
                reason=f"Leverage {leverage}x must be >= 1x",
            )
        if leverage > self.policy.max_leverage:
            return CheckResult(
                name="leverage",
                passed=False,
                reason=f"Leverage {leverage}x exceeds max {self.policy.max_leverage}x"
            )
        return CheckResult(name="leverage", passed=True, reason=f"Leverage {leverage}x within limit")

    async def check_exposure(self, current_exposure: Decimal, new_notional: Decimal, equity: Decimal) -> CheckResult:
        max_exposure = equity * Decimal(str(self.policy.max_total_exposure_pct))
        projected = current_exposure + new_notional
        if projected > max_exposure:
            return CheckResult(
                name="exposure",
                passed=False,
                reason=f"Projected exposure {projected} exceeds limit {max_exposure}"
            )
        return CheckResult(name="exposure", passed=True, reason=f"Exposure {projected} within limit {max_exposure}")

    @staticmethod
    def _normalize_symbol(pair: str) -> str:
        if "/" in pair:
            base, rest = pair.split("/", 1)
            quote = rest.split(":", 1)[0] if ":" in rest else rest
            return (base + quote).upper().replace(":", "")
        return pair.upper().replace(":", "")

    async def get_verified_live_snapshot(self, now: datetime | None = None) -> tuple[LiveAccountSnapshot | None, str]:
        """Load and validate the reconciled exchange account snapshot from Redis."""
        try:
            r = await self._get_redis()
            raw = await r.get(LIVE_ACCOUNT_KEY)
        except Exception as exc:
            return None, f"Redis unavailable for live account snapshot: {type(exc).__name__}"
        return verify_live_snapshot(raw, now=now)

    async def reserve_live_entry(self, client_order_id: str) -> CheckResult:
        """Atomically reserve the single live entry slot in Redis to block parallel entries."""
        try:
            r = await self._get_redis()
            rc = await r.eval(
                RESERVE_LIVE_ENTRY_LUA,
                3,
                KILL_SWITCH_KEY,
                LIVE_ACCOUNT_KEY,
                LIVE_ENTRY_KEY,
                client_order_id,
                str(ENTRY_RESERVATION_SECONDS),
            )
        except Exception as exc:
            return CheckResult(
                name="live_entry_reservation",
                passed=False,
                reason=f"Could not acquire live entry reservation: {type(exc).__name__}",
            )
        if rc == 1:
            return CheckResult(
                name="live_entry_reservation",
                passed=True,
                reason=f"Reserved live entry slot for {client_order_id}",
                details={"client_order_id": client_order_id, "ttl_seconds": ENTRY_RESERVATION_SECONDS},
            )
        reason_map = {
            -1: "Kill switch active during atomic entry reservation",
            -2: "Verified live account snapshot missing during atomic entry reservation",
            0: "Parallel live entry already in progress",
        }
        return CheckResult(
            name="live_entry_reservation",
            passed=False,
            reason=reason_map.get(int(rc), f"Live entry reservation denied (code={rc})"),
        )

    async def release_live_entry(self, client_order_id: str) -> None:
        """Release live entry reservation only if held by this client_order_id."""
        try:
            r = await self._get_redis()
            await r.eval(RELEASE_LIVE_ENTRY_LUA, 1, LIVE_ENTRY_KEY, client_order_id)
        except Exception:
            pass

    def check_live_account_capacity(
        self,
        snapshot: LiveAccountSnapshot,
        pair: str,
        new_margin: Decimal,
    ) -> CheckResult:
        """Verify live slot capacity, symbol uniqueness, one-way mode, and available margin."""
        symbol = self._normalize_symbol(pair)
        if not snapshot.one_way:
            return CheckResult(
                name="live_account_capacity",
                passed=False,
                reason="Live exchange account is not in one-way position mode",
            )
        occupied = snapshot.occupied_symbols
        if symbol in occupied:
            return CheckResult(
                name="live_account_capacity",
                passed=False,
                reason=f"Symbol {symbol} already occupied by an open position or pending entry order",
                details={"occupied_symbols": sorted(occupied)},
            )
        if len(occupied) >= self.policy.max_open_trades:
            return CheckResult(
                name="live_account_capacity",
                passed=False,
                reason=f"Max open positions reached ({len(occupied)}/{self.policy.max_open_trades})",
                details={"occupied_symbols": sorted(occupied), "max_open_trades": self.policy.max_open_trades},
            )
        if snapshot.available_balance < new_margin:
            return CheckResult(
                name="live_account_capacity",
                passed=False,
                reason=f"Available balance {snapshot.available_balance} < required margin {new_margin}",
                details={"available_balance": str(snapshot.available_balance), "new_margin": str(new_margin)},
            )
        return CheckResult(
            name="live_account_capacity",
            passed=True,
            reason=f"Live capacity OK ({len(occupied)}/{self.policy.max_open_trades}, avail={snapshot.available_balance})",
            details={"occupied_symbols": sorted(occupied), "available_balance": str(snapshot.available_balance)},
        )

    async def check_lean_sector_exposure(
        self,
        pair: str,
        new_margin: Decimal,
        equity: Decimal,
        live_snapshot: LiveAccountSnapshot | None = None,
    ) -> CheckResult:
        """QuantConnect LEAN MaximumSectorExposureRiskManagementModel check."""
        sector = resolve_crypto_sector(pair)
        max_sector_weight = float(os.getenv("LEAN_MAX_SECTOR_WEIGHT", "0.45"))
        enforce = os.getenv("LEAN_SECTOR_RISK_ENABLED", "false").lower() == "true"
        if equity <= 0:
            return CheckResult(
                name="lean_sector_exposure",
                passed=True,
                reason="Skipped (equity <= 0)",
                details={"sector": sector, "enforced": enforce},
            )
        targets: list[PortfolioTarget] = []
        if live_snapshot is not None:
            # Use verified mark-price positions + open order margin from exchange snapshot.
            for pos in live_snapshot.positions:
                targets.append(
                    PortfolioTarget(
                        symbol=pos.symbol,
                        target_weight=float(pos.margin / equity),
                        reason="live_position_mark",
                    )
                )
            pending_entries = [o for o in live_snapshot.orders if not o.closing]
            if pending_entries and live_snapshot.open_order_margin > 0:
                per_order_margin = live_snapshot.open_order_margin / Decimal(len(pending_entries))
                for order in pending_entries:
                    targets.append(
                        PortfolioTarget(
                            symbol=order.symbol,
                            target_weight=float(per_order_margin / equity),
                            reason="live_pending_entry",
                        )
                    )
        else:
            try:
                async with AsyncSessionLocal() as db:
                    res = await db.execute(select(Position).where(Position.size != 0))
                    for pos in res.scalars().all():
                        lev = max(int(pos.leverage or 1), 1)
                        mark = Decimal(str(pos.mark_price or pos.entry_price))
                        margin = abs(Decimal(str(pos.size)) * mark) / Decimal(lev)
                        targets.append(
                            PortfolioTarget(
                                symbol=str(pos.pair),
                                target_weight=float(margin / equity),
                                reason="open_position",
                            )
                        )
            except Exception as exc:
                return CheckResult(
                    name="lean_sector_exposure",
                    passed=True,
                    reason=f"LEAN sector check skipped: {exc}",
                    details={"sector": sector, "enforced": enforce},
                )

        targets.append(
            PortfolioTarget(
                symbol=pair,
                target_weight=float(new_margin / equity),
                reason="candidate",
            )
        )
        model = MaximumSectorExposureRiskManagementModel(max_sector_weight=max_sector_weight)
        report = model.manage_risk(PortfolioState(equity=float(equity)), targets)
        if report.breaches and enforce:
            return CheckResult(
                name="lean_sector_exposure",
                passed=False,
                reason=f"LEAN sector exposure cap breached: {', '.join(report.breaches)}",
                details={"sector": sector, "breaches": report.breaches, "enforced": True},
            )
        return CheckResult(
            name="lean_sector_exposure",
            passed=True,
            reason=(
                f"LEAN sector {sector} within cap ({max_sector_weight:.0%})"
                if not report.breaches
                else f"LEAN sector telemetry (unenforced): {', '.join(report.breaches)}"
            ),
            details={"sector": sector, "breaches": report.breaches, "enforced": enforce},
        )

    async def check_obi(self, pair: str, side: str, trade_mode: str = "demo") -> CheckResult:
        """
        Cek Order Book Imbalance (OBI) dari market-data-gateway dengan normalisasi simbol
        dan validasi freshness snapshot.
        """
        sym = self._normalize_symbol(pair)
        fail_closed = os.getenv("OBI_FAIL_CLOSED", "false").lower() == "true"
        max_age = float(os.getenv("OBI_MAX_AGE_SECONDS", "15.0"))
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2)) as session:
                async with session.get(f"{MARKET_DATA_GW_URL}/orderbook/{sym}") as resp:
                    if resp.status != 200:
                        if fail_closed:
                            return CheckResult(
                                name="obi",
                                passed=False,
                                reason=f"OBI data unavailable for {sym} (HTTP {resp.status}, fail-closed)",
                            )
                        return CheckResult(
                            name="obi",
                            passed=True,
                            reason=f"OBI data unavailable for {sym} (HTTP {resp.status}) — skipped",
                            details={"available": False, "symbol": sym},
                        )
                    data = await resp.json()

            if data.get("available") is False:
                if fail_closed:
                    return CheckResult(name="obi", passed=False, reason=f"OBI snapshot unavailable for {sym}")
                return CheckResult(name="obi", passed=True, reason=f"OBI unavailable for {sym} — skipped", details={"available": False})

            raw_ts = data.get("exchange_timestamp") or data.get("timestamp")
            if raw_ts:
                try:
                    snap_ts = datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00"))
                    if snap_ts.tzinfo is None:
                        snap_ts = snap_ts.replace(tzinfo=UTC)
                    age = (datetime.now(UTC) - snap_ts).total_seconds()
                    if age > max_age or age < -15.0:
                        return CheckResult(
                            name="obi",
                            passed=not fail_closed,
                            reason=f"OBI snapshot stale for {sym} ({age:.1f}s > {max_age:.0f}s)",
                            details={"stale": True, "age_seconds": round(age, 1)},
                        )
                except ValueError:
                    return CheckResult(
                        name="obi",
                        passed=not fail_closed,
                        reason=f"OBI snapshot has invalid timestamp for {sym}",
                        details={"stale": True},
                    )

            obi = float(data.get("obi", 0.0))
            sweep = str(data.get("liquidity_sweep", "none"))
            signal = str(data.get("signal", "NEUTRAL"))
            side_upper = str(side).upper()

            if side_upper == "BUY" and sweep == "ask_sweep":
                return CheckResult(
                    name="obi",
                    passed=False,
                    reason="Liquidity ask_sweep detected — institutional selling, blocking BUY",
                    details={"obi": obi, "sweep": sweep, "signal": signal},
                )
            if side_upper == "SELL" and sweep == "bid_sweep":
                return CheckResult(
                    name="obi",
                    passed=False,
                    reason="Liquidity bid_sweep detected — institutional buying, blocking SELL",
                    details={"obi": obi, "sweep": sweep, "signal": signal},
                )

            if side_upper == "BUY" and obi < -0.65:
                return CheckResult(
                    name="obi",
                    passed=False,
                    reason=f"OBI {obi:.3f} strongly negative — order book heavily skewed SELL, blocking BUY",
                    details={"obi": obi, "signal": signal},
                )
            if side_upper == "SELL" and obi > 0.65:
                return CheckResult(
                    name="obi",
                    passed=False,
                    reason=f"OBI {obi:.3f} strongly positive — order book heavily skewed BUY, blocking SELL",
                    details={"obi": obi, "signal": signal},
                )

            return CheckResult(
                name="obi",
                passed=True,
                reason=f"OBI {obi:.3f} acceptable for {side_upper} — signal: {signal}",
                details={"obi": obi, "sweep": sweep, "signal": signal, "symbol": sym},
            )
        except Exception as e:
            if fail_closed:
                return CheckResult(name="obi", passed=False, reason=f"OBI check error (fail-closed): {e}")
            return CheckResult(name="obi", passed=True, reason=f"OBI check skipped: {e}")

    async def check_spread_guard(self, pair: str, trade_mode: str = "demo") -> CheckResult:
        """
        Guard real-time untuk bid-ask spread abnormal dan ATR velocity surge.
        Tolak snapshot/candle stale agar data lama tidak pernah dianggap segar.
        """
        fail_closed_stale = (
            str(trade_mode).lower() == "live"
            and os.getenv("SPREAD_GUARD_FAIL_CLOSED_LIVE", "true").lower() == "true"
        )
        result = await SpreadGuard.check(pair, fail_closed_on_stale=fail_closed_stale)
        if not result.passed:
            return CheckResult(
                name="spread_guard",
                passed=False,
                reason=result.reason,
                details=result.details,
            )
        return CheckResult(
            name="spread_guard",
            passed=True,
            reason=result.reason,
            details=result.details,
        )

    async def check_binance_margin_and_funding(
        self,
        pair: str,
        side: str,
        amount: Decimal,
        price: Decimal,
        leverage: int,
        trade_mode: str = "demo",
    ) -> CheckResult:
        """LEAN CryptoFuture check: tiered liquidation buffer + fresh adverse 8h funding filter."""
        import json as _json
        import math as _math

        sym = self._normalize_symbol(pair)
        entry_px = float(price)
        qty = float(amount)
        if not (_math.isfinite(entry_px) and _math.isfinite(qty) and entry_px > 0 and qty > 0):
            return CheckResult(
                name="binance_margin_funding",
                passed=False,
                reason="Invalid price or quantity for margin/liquidation check (must be > 0)",
            )

        min_buf = float(os.getenv("MIN_LIQUIDATION_BUFFER_PCT", "0.08"))
        ok_liq, liq_px, dist_pct, liq_reason = self.margin_model.check_liquidation_buffer(
            symbol=sym, side=side, entry_price=entry_px, quantity=qty, leverage=leverage, min_buffer_pct=min_buf
        )
        if not ok_liq:
            return CheckResult(
                name="binance_margin_funding",
                passed=False,
                reason=liq_reason,
                details={"liq_price": round(liq_px, 6), "distance_pct": round(dist_pct, 4)},
            )

        funding_enabled = os.getenv("FUNDING_COST_FILTER_ENABLED", "true").lower() == "true"
        funding_max_age = float(os.getenv("FUNDING_MAX_AGE_SECONDS", "300"))
        fail_closed_missing = (
            str(trade_mode).lower() == "live"
            and os.getenv("FUNDING_FAIL_CLOSED_LIVE", "true").lower() == "true"
        )
        funding_rate: float | None = None
        if funding_enabled:
            raw_fr = None
            try:
                r = await self._get_redis()
                raw_fr = await r.get(f"market:funding:{sym}")
            except Exception as exc:
                if fail_closed_missing:
                    return CheckResult(
                        name="binance_margin_funding",
                        passed=False,
                        reason=f"Funding rate Redis check failed in live mode: {type(exc).__name__}",
                    )
                raw_fr = None

            if raw_fr is not None:
                parsed_rate: float | None = None
                try:
                    if isinstance(raw_fr, str) and raw_fr.strip().startswith("{"):
                        obj = _json.loads(raw_fr)
                        parsed_rate = float(obj["rate"])
                        ts_raw = obj.get("exchange_ts") or obj.get("updated_at")
                        if not ts_raw:
                            return CheckResult(
                                name="binance_margin_funding",
                                passed=False,
                                reason=f"Funding rate payload missing timestamp for {sym}",
                            )
                        parsed_ts = datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                        if parsed_ts.tzinfo is None:
                            parsed_ts = parsed_ts.replace(tzinfo=UTC)
                        age = (datetime.now(UTC) - parsed_ts).total_seconds()
                        if age > funding_max_age or age < -30.0:
                            return CheckResult(
                                name="binance_margin_funding",
                                passed=False,
                                reason=f"Funding rate stale for {sym} ({age:.0f}s > {funding_max_age:.0f}s)",
                                details={"funding_age_seconds": round(age, 1)},
                            )
                    else:
                        if fail_closed_missing:
                            return CheckResult(
                                name="binance_margin_funding",
                                passed=False,
                                reason=f"Untimestamped funding rate rejected in live mode for {sym}",
                            )
                        parsed_rate = float(raw_fr)
                except (ValueError, KeyError, TypeError):
                    return CheckResult(
                        name="binance_margin_funding",
                        passed=False,
                        reason=f"Malformed funding rate payload for {sym}",
                    )
                if parsed_rate is None or not _math.isfinite(parsed_rate):
                    return CheckResult(
                        name="binance_margin_funding",
                        passed=False,
                        reason=f"Non-finite funding rate for {sym}",
                    )
                funding_rate = parsed_rate
            elif fail_closed_missing:
                return CheckResult(
                    name="binance_margin_funding",
                    passed=False,
                    reason=f"Live funding rate missing/expired in Redis for {sym} (fail-closed)",
                )

            if funding_rate is not None:
                assessment = self.funding_model.evaluate_entry(side=side, funding_rate_8h=funding_rate)
                if not assessment.passed:
                    return CheckResult(
                        name="binance_margin_funding",
                        passed=False,
                        reason=assessment.reason,
                        details={
                            "funding_rate_8h": assessment.funding_rate_8h,
                            "expected_funding_cost_bps": assessment.expected_funding_cost_bps,
                        },
                    )

        return CheckResult(
            name="binance_margin_funding",
            passed=True,
            reason=liq_reason,
            details={"liq_price": round(liq_px, 6), "distance_pct": round(dist_pct, 4), "funding_rate_8h": funding_rate},
        )

    async def check_daily_loss(self, equity: Decimal | None = None, trade_mode: str = "demo") -> CheckResult:
        """Cek net P&L harian dari TradeDossier, atau fallback ke trade_outcomes/paper_trade_outcomes."""
        import os
        base_equity = equity or Decimal(os.getenv("EQUITY_FALLBACK_USDT", "10000"))
        async with AsyncSessionLocal() as db:
            today = datetime.now(UTC).date()
            start = datetime.combine(today, datetime.min.time())

            result = await db.execute(
                select(func.sum(TradeDossier.realized_pnl)).where(
                    TradeDossier.closed_at >= start,
                )
            )
            raw_dossier_pnl = result.scalar()
            if raw_dossier_pnl is not None:
                daily_net_pnl = Decimal(str(raw_dossier_pnl))
            else:
                daily_net_pnl = Decimal("0")
                try:
                    import shared.db.models as _db_models
                    is_live_mode = str(trade_mode or "").lower() == "live"
                    outcome_cls = getattr(_db_models, "TradeOutcome" if is_live_mode else "PaperTradeOutcome", None)
                    if outcome_cls is not None:
                        out_res = await db.execute(
                            select(func.sum(outcome_cls.pnl_abs)).where(
                                outcome_cls.timestamp_exit >= start,
                            )
                        )
                        out_pnl = out_res.scalar()
                        if out_pnl is not None:
                            daily_net_pnl = Decimal(str(out_pnl))
                except Exception:
                    pass

            # Live equity from exchange already includes past realized PnL;
            # reconstruct start-of-day equity by subtracting today's realized PnL.
            starting_equity = base_equity - daily_net_pnl
            if starting_equity <= 0:
                starting_equity = base_equity

            if daily_net_pnl < 0:
                loss_pct = abs(daily_net_pnl) / starting_equity if starting_equity > 0 else Decimal("0")
                if loss_pct >= Decimal(str(self.policy.daily_loss_limit_pct)):
                    return CheckResult(
                        name="daily_loss",
                        passed=False,
                        reason=f"Daily loss {loss_pct*100:.2f}% exceeds limit {self.policy.daily_loss_limit_pct*100}%",
                        details={"daily_net_pnl": str(daily_net_pnl), "limit_pct": self.policy.daily_loss_limit_pct}
                    )
        return CheckResult(name="daily_loss", passed=True, reason="Daily net P&L within limit")

    async def check_max_drawdown(self, equity: Decimal | None = None, trade_mode: str = "demo") -> CheckResult:
        """Cek max drawdown sepanjang history (TradeDossier atau fallback trade_outcomes/paper_trade_outcomes)."""
        import os
        base_equity = equity or Decimal(os.getenv("EQUITY_FALLBACK_USDT", "10000"))
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(TradeDossier)
                .where(TradeDossier.closed_at.isnot(None))
                .order_by(TradeDossier.closed_at, TradeDossier.created_at)
                .limit(10000)  # Guard: prevent OOM on large DB
            )
            trades = result.scalars().all()
            pnl_series: list[Decimal] = [Decimal(str(t.realized_pnl or 0)) for t in trades]

            if not pnl_series:
                try:
                    import shared.db.models as _db_models
                    is_live_mode = str(trade_mode or "").lower() == "live"
                    outcome_cls = getattr(_db_models, "TradeOutcome" if is_live_mode else "PaperTradeOutcome", None)
                    if outcome_cls is not None:
                        out_res = await db.execute(
                            select(outcome_cls)
                            .where(outcome_cls.timestamp_exit.isnot(None))
                            .order_by(outcome_cls.timestamp_exit, outcome_cls.trade_id)
                            .limit(10000)
                        )
                        outcomes = out_res.scalars().all()
                        pnl_series = [Decimal(str(o.pnl_abs or 0)) for o in outcomes]
                except Exception:
                    pnl_series = []

            if not pnl_series:
                return CheckResult(name="max_drawdown", passed=True, reason="No trades yet")

            # Reconstruct initial equity before recorded trades so live balance is not double-counted.
            total_hist_pnl = sum(pnl_series, Decimal("0"))
            initial_equity = base_equity - total_hist_pnl
            if initial_equity <= 0:
                initial_equity = base_equity

            running_equity = initial_equity
            peak = running_equity
            max_dd = Decimal("0")

            for pnl_val in pnl_series:
                running_equity += pnl_val
                if running_equity > peak:
                    peak = running_equity
                dd = (peak - running_equity) / peak if peak > 0 else Decimal("0")
                if dd > max_dd:
                    max_dd = dd

            if max_dd >= Decimal(str(self.policy.max_drawdown_pct)):
                return CheckResult(
                    name="max_drawdown",
                    passed=False,
                    reason=f"Max drawdown {max_dd*100:.2f}% exceeds limit {self.policy.max_drawdown_pct*100}%"
                )
        return CheckResult(name="max_drawdown", passed=True, reason=f"Max DD {max_dd*100:.2f}% within limit")

    async def check_strategy_approved(self, strategy_version: str) -> CheckResult:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(Deployment).where(
                    and_(
                        Deployment.strategy_version == strategy_version,
                        Deployment.status == "active"
                    )
                )
            )
            deployment = result.scalar_one_or_none()
            if not deployment:
                return CheckResult(
                    name="strategy_approved",
                    passed=False,
                    reason=f"Strategy {strategy_version} not deployed/active"
                )
        return CheckResult(name="strategy_approved", passed=True, reason="Strategy active")

    async def check_config_consistency(self, strategy_version: str, config_version: str) -> CheckResult:
        async with AsyncSessionLocal() as db:
            result = await db.execute(
                select(Deployment).where(
                    and_(
                        Deployment.strategy_version == strategy_version,
                        Deployment.config_version == config_version,
                        Deployment.status == "active"
                    )
                )
            )
            deployment = result.scalar_one_or_none()
            if not deployment:
                return CheckResult(
                    name="config_consistency",
                    passed=False,
                    reason=f"Config {config_version} not matching active deployment for {strategy_version}"
                )
        return CheckResult(name="config_consistency", passed=True, reason="Config matches deployment")

    async def validate_trade(
        self,
        trade_id: str,
        client_order_id: str,
        strategy_version: str,
        config_version: str,
        pair: str,
        side: str,
        order_type: str,
        amount: Decimal,
        price: Decimal | None,
        leverage: int,
        margin_mode: str,
        stop_loss: Decimal,
        take_profit: Decimal | None,
        timeframe: str,
        equity: Decimal,
        trade_mode: str = "demo",
        live_snapshot: LiveAccountSnapshot | None = None,
    ) -> RiskCheckResult:
        checks: list[CheckResult] = []
        is_live = str(trade_mode).lower() == "live"
        reserved_entry = False

        try:
            checks.append(await self.check_kill_switch())
            checks.append(await self.check_environment(trade_mode))
            checks.append(await self.check_pair_allowlist(pair))
            checks.append(await self.check_market_data_freshness(pair))
            checks.append(await self.check_critical_alerts())

            effective_equity = equity
            if is_live:
                snapshot = live_snapshot
                if snapshot is None:
                    snapshot, snap_reason = await self.get_verified_live_snapshot()
                else:
                    snap_reason = "ok"
                if snapshot is None:
                    checks.append(CheckResult(name="live_account_snapshot", passed=False, reason=snap_reason))
                    failed = [c for c in checks if not c.passed]
                    return RiskCheckResult(
                        decision=RiskDecisionEnum.REJECTED,
                        reason="; ".join([c.reason for c in failed]),
                        checks=checks,
                        approved_size=None,
                    )
                checks.append(CheckResult(
                    name="live_account_snapshot",
                    passed=True,
                    reason="Verified fresh exchange account snapshot",
                    details={"captured_at": snapshot.captured_at.isoformat(), "equity": str(snapshot.equity)},
                ))
                effective_equity = snapshot.equity
            else:
                snapshot = None

            # Guard murah (in-memory/network ringan) di depan sebelum DB queries mahal
            checks.append(await self.check_spread_guard(pair=pair, trade_mode=trade_mode))    # Spread & volatility guard
            checks.append(await self.check_macro_event())              # Macro news calendar block
            checks.append(await self.check_obi(pair=pair, side=side, trade_mode=trade_mode))  # OBI liquidity check
            checks.append(await self.check_reconciliation(pair))

            if amount is None or amount <= 0:
                checks.append(CheckResult(name="order_quantity", passed=False, reason="Order amount must be > 0"))

            entry_price = price if (price is not None and price > 0) else Decimal("0")
            if entry_price <= 0:
                checks.append(
                    CheckResult(
                        name="reference_price",
                        passed=False,
                        reason="Valid positive price/reference price is required to evaluate risk and margin",
                    )
                )
            checks.append(await self.check_stop_loss_valid(stop_loss, entry_price, side))
            if entry_price > 0 and stop_loss > 0 and amount > 0:
                sl_distance = abs(entry_price - stop_loss)
                actual_risk = sl_distance * amount
            else:
                actual_risk = Decimal("0")
            checks.append(await self.check_risk_per_trade(effective_equity, actual_risk))
            checks.append(await self.check_leverage(leverage))
            checks.append(
                await self.check_binance_margin_and_funding(
                    pair, side, amount, entry_price, leverage, trade_mode=trade_mode
                )
            )

            leverage_safe = leverage if leverage > 0 else 1
            new_margin = amount * entry_price / Decimal(leverage_safe) if entry_price > 0 else Decimal("0")

            if snapshot is not None:
                current_exposure = snapshot.current_margin
                checks.append(self.check_live_account_capacity(snapshot, pair, new_margin))
            else:
                async with AsyncSessionLocal() as db:
                    result = await db.execute(
                        select(
                            func.coalesce(
                                func.sum(Position.size * Position.entry_price / func.greatest(Position.leverage, 1)),
                                0,
                            )
                        ).where(Position.size != 0)
                    )
                    current_exposure = result.scalar() or Decimal("0")

            checks.append(await self.check_exposure(current_exposure, new_margin, effective_equity))
            checks.append(
                await self.check_lean_sector_exposure(pair, new_margin, effective_equity, live_snapshot=snapshot)
            )

            checks.append(await self.check_daily_loss(equity=effective_equity, trade_mode=trade_mode))
            checks.append(await self.check_max_drawdown(equity=effective_equity, trade_mode=trade_mode))
            checks.append(await self.check_strategy_approved(strategy_version))
            checks.append(await self.check_config_consistency(strategy_version, config_version))

            # Atomic live slot reservation runs ONLY after all deterministic risk checks pass
            if is_live and all(c.passed for c in checks):
                res_check = await self.reserve_live_entry(client_order_id)
                checks.append(res_check)
                reserved_entry = res_check.passed

            failed = [c for c in checks if not c.passed]
            decision = RiskDecisionEnum.REJECTED if failed else RiskDecisionEnum.APPROVED
            if decision == RiskDecisionEnum.REJECTED and reserved_entry:
                await self.release_live_entry(client_order_id)
                reserved_entry = False
            reason = "; ".join([c.reason for c in failed]) if failed else "All checks passed"

            return RiskCheckResult(
                decision=decision,
                reason=reason,
                checks=checks,
                approved_size=amount if decision == RiskDecisionEnum.APPROVED else None,
            )
        except Exception:
            if reserved_entry:
                await self.release_live_entry(client_order_id)
            raise
