"""Bridge dated V4 stock authorization to the original funded V2 engine."""
from __future__ import annotations

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import polars as pl

from portfolio_execution.equity_simulator.core.cache import atomic_json, file_digest
from portfolio_execution.equity_simulator.core.ledgers import ParquetLedger
from portfolio_execution.equity_simulator.core.portfolio import _calendar_and_codes, _load_cost_schedule, _security_dates, _terminal_events
from evaluation.drawdown.execution import _execution_arrays, _normalize_daily_dates, _replay_arm


PARITY_FIELDS = [
    "nav", "nav_start", "net_return", "cash", "cash_weight", "costs_cash",
    "bought_notional_cny", "sold_notional_cny", "turnover_one_way", "filled_buys",
    "filled_sells", "stock_count", "achieved_equity_weight_at_close",
]
TERMINAL_CASH_EVENTS = {"terminal_settlement", "terminal_recovery_after_writeoff"}
TERMINAL_UNIT_EVENTS = {"terminal_writeoff", "terminal_settlement"}
AUTH_FIELDS = [
    "formation_date", "model_status", "model_authorizes_rf_orders", "target_source",
    "target_source_formation_date", "stock_orders_authorized", "order_authorization",
    "budget_feasible", "target_equity_weight",
]
PARITY_LEDGER_FIELDS = {
    "trades": ["trade_date", "formation_date", "ts_code", "side", "notional_cny",
               "adjusted_units", "reference_open_hfq", "costs_cash"],
    "events": ["trade_date", "formation_date", "ts_code", "side", "event_type", "reason",
               "requested_notional_cny", "filled_notional_cny"],
}


def _engine_key(book):
    schedule_hash = hashlib.sha256(book["schedule"].to_csv(index=False).encode()).hexdigest()
    targets = book["targets"]
    return schedule_hash, tuple((date, file_digest(targets.paths[date])) for date in targets.months)


def _parity_boundary(original, book):
    # V2 transaction behavior uses the scheduled availability and allocated
    # weights. Compare name, industry and weight to find first possible path change.
    original_rows = original["schedule"].set_index("formation_date")
    proposed_rows = book["schedule"].set_index("formation_date")
    fields = ["ts_code", "index_code", "target_weight"]
    for date, row in proposed_rows.iterrows():
        expected = original_rows.loc[date]
        if row.success != expected.success:
            return row.execution_date
        actual, archived = (b["targets"].read(date, columns=fields).sort_values("ts_code").reset_index(drop=True)
                            for b in (book, original))
        if (len(actual) != len(archived)
                or not actual[fields[:2]].astype(str).equals(archived[fields[:2]].astype(str))
                or not np.allclose(actual["target_weight"], archived["target_weight"], rtol=0, atol=1e-14)):
            return row.execution_date
    return pd.NaT


def _compare_funded_days(saved, funded, boundary):
    mask = funded["trade_date"].lt(boundary) if pd.notna(boundary) else funded["trade_date"].notna()
    left = saved.loc[mask, PARITY_FIELDS]
    right = funded.loc[mask, PARITY_FIELDS]
    if not np.isfinite(left).all().all() or not np.isfinite(right).all().all():
        raise AssertionError("Funded parity requires finite accounting values")
    maximum = left.sub(right).abs().max().fillna(0.0)
    absolute_tolerances = {col: 1e-10 for col in PARITY_FIELDS}
    absolute_tolerances.update(nav=1e-3, nav_start=1e-3, cash=1e-3, costs_cash=1e-5,
                               bought_notional_cny=1e-3, sold_notional_cny=1e-3)
    if (maximum > pd.Series(absolute_tolerances)).any():
        raise AssertionError(f"Original funded parity failed: {maximum.to_dict()}")
    return int(mask.sum()), maximum


def _compare_predivergence_ledgers(archived, replayed, boundary):
    for kind, columns in PARITY_LEDGER_FIELDS.items():
        a, b = ({Path(path).stem: path for path in ledgers[kind].paths} for ledgers in (archived, replayed))
        for month in sorted(set(a) | set(b)):
            if pd.notna(boundary) and pd.Period(month, freq="M") > boundary.to_period("M"):
                break
            rows = [pd.read_parquet(parts[month], columns=columns) if month in parts else
                    pd.DataFrame(columns=columns) for parts in (a, b)]
            if pd.notna(boundary):
                rows = [r.loc[pd.to_datetime(r["trade_date"]).lt(boundary)] for r in rows]
            if not rows[0].empty or not rows[1].empty:
                left, right = (r.reset_index(drop=True) for r in rows)
                pd.testing.assert_frame_equal(left, right, check_dtype=False, rtol=1e-12, atol=1e-6)


def _attach_state(funded, authorization, arm):
    daily = _normalize_daily_dates(funded).merge(
        authorization[AUTH_FIELDS], on="formation_date", how="left", validate="many_to_one",
    )
    if (daily["stock_orders_authorized"].isna().any()
            or not daily["rf_available"].eq(daily["stock_orders_authorized"]).all()):
        raise AssertionError(f"{arm} funded buy permission diverges from the authorized stock targets")
    buy_orders = daily[["attempted_buys", "filled_buys"]].max(axis=1)
    invalid = buy_orders.where(~daily["stock_orders_authorized"], 0)
    if invalid.any():
        raise AssertionError(f"{arm} attempted or filled {invalid.sum()} unauthorized buys")
    return daily.rename(columns={"rf_available": "engine_buy_gate_authorized"}).assign(
        portfolio=arm, realized_equity_weight=daily["achieved_equity_weight_at_close"],
        actionable_open_target_equity_weight=daily["desired_equity_weight_at_open"],
        unauthorized_buy_orders=invalid,
    )


def _fill_safety(trades, data, arrays, calendar, codes, cfg):
    """Verify positive fills against the original executable opening quote and capacity."""
    if trades.empty:
        return
    fill_day = calendar.get_indexer(trades["trade_date"])
    stock = codes.get_indexer(trades["ts_code"].astype(str))
    if (fill_day < 0).any() or (stock < 0).any():
        raise AssertionError("A filled order lacks an exchange session or security identity")
    price = np.asarray(arrays["open"][fill_day, stock], dtype=float)
    raw = np.asarray(arrays["raw_open"][fill_day, stock], dtype=float)
    suspended = np.asarray(arrays["suspended"][fill_day, stock])
    buying = trades["side"].eq("buy").to_numpy()
    if not trades["side"].isin(["buy", "sell"]).all():
        raise AssertionError("Filled order has an unknown side")
    boundary = np.where(buying, arrays["upper"][fill_day, stock], arrays["lower"][fill_day, stock])
    limit_tol = float(cfg["execution"].get("limit_tolerance", 1e-6))
    known = np.isfinite(boundary) & (boundary > 0)
    beyond = np.where(buying, raw >= boundary * (1 - limit_tol), raw <= boundary * (1 + limit_tol))
    delisted = _security_dates(data, codes)[stock]
    fill_dates = pd.to_datetime(trades["trade_date"]).to_numpy(dtype="datetime64[ns]")
    bad_limit = known & (~np.isfinite(raw) | (raw <= 0) | beyond)
    quote_error = (
        ~np.isfinite(price) | (price <= 0) | bad_limit | pd.Series(suspended).fillna(False).astype(bool).to_numpy()
        | ((~pd.isna(delisted)) & (delisted <= fill_dates))
    )
    if quote_error.any() or not np.allclose(price, trades["reference_open_hfq"], atol=1e-10, rtol=1e-12):
        raise AssertionError("A fill violates the original exact opening-price or tradability rule")
    if (trades["notional_cny"].le(0).any() or trades["adjusted_units"].le(0).any()
            or not np.allclose(trades["notional_cny"], trades["adjusted_units"] * price, atol=1e-6, rtol=1e-12)):
        raise AssertionError("Filled adjusted units and opening notional fail reconciliation")
    adv = trades["adv_cny_known_before_open"]
    linked = trades.assign(capacity=adv).groupby(["trade_date", "ts_code"], sort=False)
    notionals = linked["notional_cny"].sum()
    capacities = linked["capacity"].min() * float(cfg["portfolio"]["liquidity_participation_cap"])
    if (adv.isna().any() or adv.le(0).any() or trades["capacity_asof"].ge(trades["trade_date"]).any()
            or trades["capacity_asof"].isna().any() or (notionals > capacities + 1e-5).any()):
        raise AssertionError("A fill exceeds known pre-open trade capacity")


def _holding_unit_errors(days, holdings, trades, events, prior):
    """Check adjusted units for every name held, filled, or settled in a session."""
    dates = pd.DatetimeIndex(days)
    if holdings.empty:
        end = pd.DataFrame(index=dates)
    else:
        end = holdings.pivot(index="trade_date", columns="ts_code", values="adjusted_units").reindex(dates).fillna(0)
    fills = trades.assign(change=trades["adjusted_units"].where(trades["side"].eq("buy"), -trades["adjusted_units"]))
    closed = events.loc[events["event_type"].isin(TERMINAL_UNIT_EVENTS)]
    changes = pd.concat([fills[["trade_date", "ts_code", "change"]],
                         closed[["trade_date", "ts_code"]].assign(change=-closed["outstanding_adjusted_units"])])
    names = end.columns.union(prior.index).union(pd.Index(changes["ts_code"].unique()))
    end = end.reindex(columns=names, fill_value=0.0)
    start = end.shift()
    start.iloc[0] = prior.reindex(names, fill_value=0.0)
    net = (changes.groupby(["trade_date", "ts_code"])["change"].sum().unstack(fill_value=0.0)
           .reindex(index=dates, columns=names, fill_value=0.0))
    error = (end - start - net).abs()
    if (error > 1e-8 + end.abs() * 1e-11).any().any():
        raise AssertionError("Funded holdings do not reconcile to filled and terminal adjusted units")
    return end.iloc[-1].loc[lambda units: units.gt(0)], error.max(axis=1).fillna(0)


def _annotate_orders(ledgers, daily, root, data, arrays, cfg, arm, book):
    calendar, codes = _calendar_and_codes(data)
    daily_formation = daily.set_index("trade_date")["formation_date"]
    auth = book["authorization"].set_index("formation_date")[AUTH_FIELDS[1:]]
    authorized_names = {}
    trades_by_month = {Path(path).stem: path for path in ledgers["trades"].paths}
    events_by_month = {Path(path).stem: path for path in ledgers["events"].paths}
    holdings_by_month = {Path(path).stem: path for path in ledgers["holdings"].paths}
    fills, events = [], []
    ending_units = pd.Series(dtype=float)
    cash_flows = pd.DataFrame(index=daily_formation.index, data={
        "trade_fee_ledger_cny": 0.0, "buy_ledger_cny": 0.0, "sell_ledger_cny": 0.0, "terminal_cash_proceeds_cny": 0.0,
        "max_adjusted_unit_error": 0.0, "roundoff_unit_corrections": 0, "roundoff_unit_correction_cny": 0.0,
    })
    counts = pd.DataFrame(index=daily_formation.index, data={"filled_buy_orders_checked": 0, "filled_sell_orders_checked": 0})
    index_by_side = {"buy": ("buy_ledger_cny", "filled_buy_orders_checked"),
                     "sell": ("sell_ledger_cny", "filled_sell_orders_checked")}
    months = daily_formation.index.to_period("M")
    for period in months.unique():
        month = str(period)
        sessions = daily_formation.index[months == period]
        location = root / "order_audit" / f"month={month}"
        location.mkdir(parents=True, exist_ok=True)
        trade_rows = pd.DataFrame(columns=["trade_date", "ts_code", "side", "adjusted_units"])
        if month in trades_by_month:
            rows = pd.read_parquet(trades_by_month[month])
            _fill_safety(rows, data, arrays, calendar, codes, cfg)
            rows = rows.join(auth, on="formation_date", validate="many_to_one")
            if not rows["formation_date"].eq(rows["trade_date"].map(daily_formation)).all():
                raise AssertionError("A filled order does not use the active formation's targets")
            rows = rows.rename(columns={"rf_available": "engine_buy_gate_authorized"})
            trade_rows = rows
            buys = rows.loc[rows["side"].eq("buy")]
            if rows["stock_orders_authorized"].isna().any() or not buys["stock_orders_authorized"].all():
                raise AssertionError("An executed buy lacks independent target authorization")
            rows["roundoff_unit_correction"] = False
            for formation, selection in buys.groupby("formation_date"):
                if formation not in authorized_names:
                    authorized_names[formation] = set(book["targets"].read(formation, columns=["ts_code"])["ts_code"])
                off_target = selection.loc[~selection["ts_code"].isin(authorized_names[formation])]
                # The frozen engine can repurchase units left fractionally below zero by a sale.
                # Keep those records for parity under its unit and order materiality tolerances.
                if (off_target["adjusted_units"].gt(1e-9).any()
                        or off_target["requested_notional_cny"].gt(1e-8).any()):
                    raise AssertionError("An executed buy is missing from the independently authorized stock targets")
                rows.loc[off_target.index, "roundoff_unit_correction"] = True
            corrections = rows.loc[rows["roundoff_unit_correction"]].groupby("trade_date")["notional_cny"]
            totals = corrections.sum()
            cash_flows.loc[totals.index, "roundoff_unit_correction_cny"] = totals
            cash_flows.loc[totals.index, "roundoff_unit_corrections"] = corrections.size()
            for side, (notionals, count) in index_by_side.items():
                group = rows.loc[rows["side"].eq(side)].groupby("trade_date")["notional_cny"]
                sums = group.sum()
                cash_flows.loc[sums.index, notionals] = sums
                counts.loc[sums.index, count] = group.size()
            fees = rows.groupby("trade_date")["costs_cash"].sum()
            cash_flows.loc[fees.index, "trade_fee_ledger_cny"] = fees
            rows["portfolio"] = arm
            rows["fill_status"] = np.where(rows["notional_cny"].lt(rows["requested_notional_cny"] - 1e-8),
                                           "partially_filled", "filled")
            final = location / "fills.parquet"
            rows.to_parquet(final, index=False)
            fills.append((str(final), len(rows)))
        event_rows = pd.DataFrame(columns=["trade_date", "ts_code", "event_type", "outstanding_adjusted_units"])
        if month in events_by_month:
            rows = pd.read_parquet(events_by_month[month]).join(auth, on="formation_date", validate="many_to_one")
            event_rows = rows
            cash = rows.loc[rows["event_type"].isin(TERMINAL_CASH_EVENTS)].groupby("trade_date")["filled_notional_cny"].sum()
            cash_flows.loc[cash.index, "terminal_cash_proceeds_cny"] = cash
            rows["portfolio"] = arm
            rows["fill_status"] = rows["event_type"].map({
                "unfilled_order": "unfilled", "partially_filled_order": "partially_filled",
                "model_unavailable_buy_block": "blocked", "skipped_rebalance": "skipped",
            }).fillna("book_event")
            final = location / "events.parquet"
            rows.to_parquet(final, index=False)
            events.append((str(final), len(rows)))
        holding_columns = ["trade_date", "ts_code", "adjusted_units"]
        holdings = (pd.read_parquet(holdings_by_month[month], columns=holding_columns)
                    if month in holdings_by_month else pd.DataFrame(columns=holding_columns))
        ending_units, unit_errors = _holding_unit_errors(sessions, holdings, trade_rows, event_rows, ending_units)
        cash_flows.loc[sessions, "max_adjusted_unit_error"] = unit_errors
    for key, pairs in (("authorized_fills", fills), ("audited_order_events", events)):
        ledger = ParquetLedger(tuple(path for path, _ in pairs), sum(n for _, n in pairs))
        atomic_json(root / f"{key}_manifest.json", ledger.manifest())
        ledgers[key] = ledger
    day = daily.set_index("trade_date")
    for field, original in (("buy_ledger_cny", "bought_notional_cny"), ("sell_ledger_cny", "sold_notional_cny"),
                            ("trade_fee_ledger_cny", "costs_cash")):
        if not np.allclose(cash_flows[field], day[original], atol=1e-5, rtol=1e-11):
            raise AssertionError(f"{arm} filled order ledger fails {original} reconciliation")
    if not (counts["filled_buy_orders_checked"].eq(day["filled_buys"]).all()
            and counts["filled_sell_orders_checked"].eq(day["filled_sells"]).all()):
        raise AssertionError(f"{arm} filled count does not match the original V2 engine ledger")
    return cash_flows


def _verify_accounting(arm, daily, cash_flows, ledgers, cfg):
    day = daily.set_index("trade_date").copy()
    tolerance = np.maximum(float(cfg["execution"]["reconciliation_tolerance_cny"]), day["nav_start"] * 1e-10)
    cash_start = day["cash"].shift(fill_value=float(cfg["portfolio"]["initial_capital_cny"]))
    flows = cash_flows.reindex(day.index)
    reconstructed = (cash_start + flows["sell_ledger_cny"] - flows["buy_ledger_cny"] - flows["trade_fee_ledger_cny"]
                     + day["cash_interest"] + flows["terminal_cash_proceeds_cny"])
    cash_error = day["cash"].sub(reconstructed)
    holdings = ledgers["holdings"]
    if holdings.empty:
        grouped = pd.DataFrame({"stock_value": 0.0, "shares_held": 0, "min_units": 0.0}, index=day.index)
    else:
        grouped = (holdings.scan().group_by("trade_date")
                   .agg(pl.col("market_value").sum().alias("stock_value"), pl.len().alias("shares_held"),
                        pl.col("adjusted_units").min().alias("min_units")).collect().to_pandas()
                   .set_index("trade_date").reindex(day.index, fill_value=0.0))
    nav_error = day["nav"] - day["cash"] - grouped["stock_value"]
    if ((cash_error.abs() > tolerance).any() or (nav_error.abs() > tolerance).any()
            or (day["nav_reconciliation_error_cny"].abs() > tolerance).any()
            or not grouped["shares_held"].eq(day["stock_count"]).all()
            or (grouped["min_units"] < 0).any() or (day["cash"] < -1e-9).any()
            or not np.allclose(day["realized_equity_weight"] + day["cash_weight"], 1.0, atol=1e-10, rtol=0)):
        raise AssertionError(f"{arm} failed the funded cash, NAV, holdings, or long-only checks")
    return pd.DataFrame({
        "portfolio": arm, "trade_date": day.index, "cash_reconciliation_error_cny": cash_error.to_numpy(),
        "holding_nav_reconciliation_error_cny": nav_error.to_numpy(),
        "daily_nav_bridge_error_cny": day["nav_reconciliation_error_cny"].to_numpy(),
        "max_adjusted_unit_error": flows["max_adjusted_unit_error"].to_numpy(),
        "roundoff_unit_corrections": flows["roundoff_unit_corrections"].to_numpy(),
        "roundoff_unit_correction_cny": flows["roundoff_unit_correction_cny"].to_numpy(),
        "tolerance_cny": tolerance, "passed": True,
    })


def _monthly(daily):
    frame = daily.assign(month=daily["trade_date"].dt.to_period("M").astype(str))
    return frame.groupby(["portfolio", "month"], sort=False, as_index=False).agg(
        sessions=("trade_date", "size"),
        net_return=("net_return", lambda returns: (1 + returns).prod() - 1),
        realized_equity_weight=("realized_equity_weight", "mean"),
        target_equity_weight=("target_equity_weight", "mean"),
        average_cash_weight=("cash_weight", "mean"), end_cash_weight=("cash_weight", "last"),
        average_holdings=("stock_count", "mean"), end_holdings=("stock_count", "last"),
        rf_authorized_sessions=("model_authorizes_rf_orders", "sum"),
        stock_authorized_sessions=("stock_orders_authorized", "sum"),
        turnover_one_way=("turnover_one_way", "sum"), trading_costs_cny=("costs_cash", "sum"),
        filled_buys=("filled_buys", "sum"), filled_sells=("filled_sells", "sum"),
        blocked_buys_notional_cny=("model_unavailability_buy_blocked_notional_cny", "sum"),
        unfilled_buy_notional_cny=("unfilled_buy_notional_cny", "sum"),
        unfilled_sell_notional_cny=("unfilled_sell_notional_cny", "sum"),
        unauthorized_buy_orders=("unauthorized_buy_orders", "sum"),
    )


def run_replay(inputs, cfg, run_dir, targets):
    """Re-simulate V2 A0 and funded V4 policy arms on the same frozen calendar."""
    root = Path(run_dir) / "portfolios"
    root.mkdir(parents=True, exist_ok=True)
    audits = Path(run_dir) / "audits"
    audits.mkdir(exist_ok=True)
    data, saved = inputs["data"], _normalize_daily_dates(inputs["saved_daily"])
    arrays = _execution_arrays(data)
    fees, terminals = _load_cost_schedule(cfg), _terminal_events(data, cfg)
    by_arm, ledgers, cache_by_target = {}, {}, {}
    checked, matched_checks, accounts = [], [], []
    originals = inputs["baseline_ledgers"]
    for arm, book in targets["books"].items():
        location = root / arm
        location.mkdir(exist_ok=True)
        signature = _engine_key(book)
        if signature not in cache_by_target:
            raw, native = _replay_arm(f"v4_{arm}", cfg, location, inputs, book, arrays, fees, terminals)
            cache_by_target[signature] = raw, native, arm
        else:
            raw, native, source_arm = cache_by_target[signature]
            for name, ledger in native.items():
                atomic_json(location / f"{name}_manifest.json", ledger.manifest())
            atomic_json(location / "identical_engine_replay.json", {"engine_source_arm": source_arm, "sha256": signature[0]})
        native = dict(native)
        if not native.get("holdings") or native["holdings"].empty:
            raise ValueError(f"{arm} has no saved funded holdings")
        daily = _attach_state(raw, book["authorization"], arm)
        pd.testing.assert_series_equal(saved["trade_date"], daily["trade_date"], check_names=False)
        boundary = _parity_boundary(inputs["baseline"], book)
        if arm == "V2_A0" and pd.notna(boundary):
            raise AssertionError("Rebuilt A0 differs from the original formation targets")
        same, deviations = _compare_funded_days(saved, daily, boundary)
        _compare_predivergence_ledgers(originals, native, boundary)
        checked.append({
            "portfolio": arm, "check": "v2_funded_parity" if arm == "V2_A0" else "pre_divergence_funded_parity",
            "first_divergence_execution_date": boundary, "matched_sessions": same, "passed": True,
            **{f"max_absolute_error_{key}": value for key, value in deviations.items()},
        })
        flows = _annotate_orders(native, daily, location, data, arrays, cfg, arm, book)
        accounting = _verify_accounting(arm, daily, flows, native, cfg)
        accounts.append(accounting)
        daily.to_parquet(location / "daily.parquet", index=False)
        by_arm[arm] = daily
        ledgers[arm] = native
    if "V4_B0" in by_arm:
        for arm, book in targets["books"].items():
            if arm in {"V2_A0", "V4_B0"}:
                continue
            boundary = _parity_boundary(targets["books"]["V4_B0"], book)
            same, deviations = _compare_funded_days(by_arm["V4_B0"], by_arm[arm], boundary)
            _compare_predivergence_ledgers(ledgers["V4_B0"], ledgers[arm], boundary)
            matched_checks.append({
                "portfolio": arm, "reference_portfolio": "V4_B0", "check": "matched_budget_pre_divergence_funded_parity",
                "first_divergence_execution_date": boundary, "matched_sessions": same, "passed": True,
                **{f"max_absolute_error_{key}": value for key, value in deviations.items()},
            })
    daily = pd.concat(by_arm.values(), ignore_index=True)
    monthly = _monthly(daily)
    parity = pd.DataFrame(checked)
    accounting = pd.concat(accounts, ignore_index=True)
    daily.to_parquet(root / "daily.parquet", index=False)
    monthly.to_csv(root / "monthly.csv", index=False)
    parity.to_csv(audits / "v2_parity.csv", index=False)
    matched_parity = pd.DataFrame(matched_checks)
    if not matched_parity.empty:
        matched_parity.to_csv(audits / "v4_matched_funded_parity.csv", index=False)
    accounting.to_csv(audits / "execution_reconciliation.csv", index=False)
    daily[["portfolio", "trade_date", "formation_date", "model_status", "model_authorizes_rf_orders",
           "target_source", "order_authorization", "stock_orders_authorized", "target_equity_weight",
           "actionable_open_target_equity_weight", "realized_equity_weight", "cash_weight",
           "filled_buys", "filled_sells", "unauthorized_buy_orders"]].to_csv(
               audits / "daily_target_vs_realized_equity.csv", index=False)
    return {"daily": daily, "by_arm": by_arm, "monthly": monthly, "parity": parity, "matched_parity": matched_parity,
            "authorization": targets["audit"], "accounting": accounting, "ledgers": ledgers,
            "qualification_passed": bool(parity["passed"].all() and accounting["passed"].all()
                                         and not daily["unauthorized_buy_orders"].any())}
