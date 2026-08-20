import json
import heapq
from copy import deepcopy
from typing import Any
import pandas as pd
from main import (
    calculate_all_trade_position_size,
    normalize_tm_plan,
    evaluate_trade_outcome_from_raw,
    Trade,
    build_tm_summary
)
from dataclasses import asdict

def simulate_portfolio_modified(
    raw_trades: list[dict[str, Any]],
    total_capital: float,
    risk_per_trade_pct: float,
    max_position_pct: float,
    max_total_exposure_pct: float,
    commission_pct: float,
    slippage_pct: float,
    selected_symbols_count: int,
    skipped_count: int,
    universe_info: dict[str, Any],
    settings: dict[str, Any],
    trade_management_enabled: bool = False,
    trade_management_targets: list[dict[str, Any]] | None = None,
    exposure_t1: bool = False
) -> dict[str, Any]:

    def round_float(v):
        return round(float(v), 2) if v is not None else None

    cash = float(total_capital)
    exposure = 0.0
    pending_cash_by_date: dict[int, float] = {}
    pending_exposure_by_date: dict[int, float] = {}
    event_queue: list[tuple[int, int, dict[str, Any]]] = []
    event_sequence = 0
    open_symbols: set[str] = set()
    trades: list[Trade] = []

    def schedule_event(event: dict[str, Any], dt_str: str) -> None:
        nonlocal event_sequence
        event_sequence += 1
        dt_clean = dt_str[:10].replace("-", "")
        ts_val = int(dt_clean) if dt_clean.isdigit() else 0
        heapq.heappush(event_queue, (ts_val, event_sequence, event))

    def process_events(until_dt_str: str | None = None) -> None:
        nonlocal cash, exposure
        until_val = (
            int(until_dt_str[:10].replace("-", ""))
            if (until_dt_str and until_dt_str[:10].replace("-", "").isdigit())
            else None
        )
        
        # Flush pending cash and exposure
        for d_val in list(pending_cash_by_date.keys()):
            if until_val is None or d_val < until_val:
                cash += pending_cash_by_date[d_val]
                del pending_cash_by_date[d_val]
                
        for d_val in list(pending_exposure_by_date.keys()):
            if until_val is None or d_val < until_val:
                exposure += pending_exposure_by_date[d_val]
                del pending_exposure_by_date[d_val]

        while event_queue:
            if until_val is not None and event_queue[0][0] > until_val:
                break
            ev_date_val, _, ev = heapq.heappop(event_queue)
            ev_type = ev["type"]
            ev_symbol = ev.get("symbol")
            
            if ev_type in ("partial_exit", "final_exit"):
                if until_val is not None and ev_date_val == until_val:
                    pending_cash_by_date[ev_date_val] = pending_cash_by_date.get(ev_date_val, 0.0) + ev["cash_delta"]
                    
                    if exposure_t1:
                        pending_exposure_by_date[ev_date_val] = pending_exposure_by_date.get(ev_date_val, 0.0) + ev["exposure_delta"]
                    else:
                        exposure += ev["exposure_delta"]
                else:
                    cash += ev["cash_delta"]
                    exposure += ev["exposure_delta"]
                    
                if ev_type == "final_exit" and ev_symbol in open_symbols:
                    open_symbols.remove(ev_symbol)

    sorted_trades = sorted(raw_trades, key=lambda item: (item.get("entry_date", ""), -float(item.get("signal_rsi") or 0.0), item.get("symbol", "")))
    open_until_by_sym: dict[str, str] = {}
    
    for candidate in sorted_trades:
        sym = candidate["symbol"]
        entry_date_str = str(candidate.get("entry_date", ""))
        process_events(entry_date_str)
        
        if sym in open_symbols:
            continue
            
        open_until = open_until_by_sym.get(sym)
        if open_until is not None and open_until > entry_date_str:
            continue

        entry_price = float(candidate.get("entry_price") or 0.0)
        stop_price = float(candidate.get("stop_price") or 0.0)

        if entry_price <= 0:
            continue

        effective_stop = float(stop_price) * (1 - slippage_pct / 100)
        
        # calculate position size with current exposure
        risk_per_share = entry_price - effective_stop
        if risk_per_share <= 0:
            continue
            
        planned_risk = total_capital * (risk_per_trade_pct / 100)
        max_position_value = total_capital * (max_position_pct / 100)
        max_total_exposure_value = total_capital * (max_total_exposure_pct / 100)
        available_exposure_value = max(0.0, max_total_exposure_value - exposure)
        
        cash_for_position = cash
        entry_cost_per_share = entry_price * (1 + commission_pct / 100)
        
        import math
        quantity_by_risk = math.floor(planned_risk / risk_per_share)
        quantity_by_capital = math.floor(max_position_value / entry_price)
        quantity_by_cash = math.floor(cash_for_position / entry_cost_per_share)
        quantity_by_exposure = math.floor(available_exposure_value / entry_price)
        quantity = min(quantity_by_risk, quantity_by_capital, quantity_by_cash, quantity_by_exposure)
        
        if quantity < 1:
            continue

        sizing = {
            "quantity": quantity,
            "actual_risk": quantity * risk_per_share,
            "planned_risk": planned_risk
        }

        tm_plan = (
            normalize_tm_plan(trade_management_targets, entry_price, quantity)
            if (trade_management_enabled and trade_management_targets)
            else None
        )

        outcome = evaluate_trade_outcome_from_raw(
            candidate=candidate,
            quantity=quantity,
            entry_price=entry_price,
            stop_price=stop_price,
            commission_pct=commission_pct,
            slippage_pct=slippage_pct,
            total_capital=total_capital,
            actual_risk=float(sizing["actual_risk"]),
            tm_plan=tm_plan,
        )

        entry_val = quantity * entry_price
        entry_fee = entry_val * (commission_pct / 100)

        trade = Trade(
            symbol=sym,
            signal_month=str(candidate.get("signal_month") or entry_date_str[:7]),
            entry_month=str(candidate.get("entry_month") or entry_date_str[:7]),
            signal_rsi=float(candidate.get("signal_rsi") or 0.0),
            signal_close_position_pct=float(candidate.get("signal_close_position_pct") or 100.0),
            signal_return_pct=float(candidate.get("signal_return_pct") or 0.0),
            roc6_pct=float(candidate.get("roc6_pct") or 0.0),
            close_above_sma12_pct=float(candidate.get("close_above_sma12_pct") or 0.0),
            signal_supertrend=float(candidate.get("signal_supertrend") or 0.0),
            signal_supertrend_direction=str(candidate.get("signal_supertrend_direction") or "Green"),
            entry_gap_pct=float(candidate.get("entry_gap_pct") or 0.0),
            entry_date=entry_date_str,
            entry_price=round(entry_price, 4),
            swing_date=str(candidate.get("swing_date") or entry_date_str),
            swing_low=float(candidate.get("swing_low") or stop_price),
            swing_window=int(candidate.get("swing_window") or 10),
            swing_buffer_pct=float(candidate.get("swing_buffer_pct") or 0.5),
            stop_distance_pct=float(candidate.get("stop_distance_pct") or 0.0),
            stop_price=round(stop_price, 4),
            target_price=round(float(candidate.get("target_price") or entry_price * 2), 4),
            partial_exit_qty_pct=0.0,
            partial_exit_profit_pct=0.0,
            partial_exit_date=outcome["partial_exit_date"],
            partial_exit_price=round_float(outcome["partial_exit_price"]),
            partial_exit_quantity=outcome["partial_exit_quantity"],
            partial_pnl=round(outcome["partial_pnl"], 2),
            stop_after_partial=round_float(outcome["stop_after_partial"]),
            final_exit_quantity=outcome["final_exit_quantity"],
            quantity=quantity,
            position_value=round(entry_val, 2),
            planned_risk=round(sizing["planned_risk"], 2),
            actual_risk=round(sizing["actual_risk"], 2),
            cash_after_entry=round(cash - entry_val - entry_fee, 2),
            entry_fee=round(entry_fee, 2),
            partial_exit_fee=round(outcome["partial_exit_fee"], 2),
            exit_fee=round(outcome["exit_fee"], 2),
            total_fees=round(outcome["total_fees"], 2),
            gross_pnl=round(outcome["gross_pnl"], 2),
            exit_date=outcome["final_exit_date"],
            exit_price=round(outcome["final_exit_price"], 4),
            exit_reason=outcome["final_exit_reason"],
            exit_rsi=round_float(candidate.get("exit_rsi")),
            return_pct=round(outcome["ret_pct"], 2),
            portfolio_return_pct=round(outcome["port_ret_pct"], 4),
            r_multiple=round(outcome["r_mult"], 2),
            pnl=round(outcome["net_pnl"], 2),
            bars_held=int(candidate.get("bars_held") or 0),
            trade_management_enabled=bool(trade_management_enabled and tm_plan),
            trade_management_targets=outcome["tm_targets"],
            trade_management_summary=outcome["tm_summary"],
            trade_management_partial_booked=outcome["tm_booked_any"],
            trade_management_booked_qty_pct=round((outcome["partial_exit_quantity"] / quantity) * 100, 2) if quantity > 0 else 0.0,
            trade_management_remaining_qty_pct=round((outcome["final_exit_quantity"] / quantity) * 100, 2) if quantity > 0 else 0.0,
            trade_management_weighted_return_pct=round(outcome["ret_pct"], 2),
            max_high_reached=round_float(candidate.get("max_high_reached")),
            max_high_pct=round_float(candidate.get("max_high_pct")),
            min_low_reached=round_float(candidate.get("min_low_reached")),
            min_low_pct=round_float(candidate.get("min_low_pct")),
        )

        cash -= entry_val + entry_fee
        exposure += entry_val
        open_symbols.add(sym)
        trades.append(trade)

        for p_ev in outcome["partial_exit_events"]:
            schedule_event(
                {
                    "datetime": None,
                    "date": p_ev["date"],
                    "symbol": sym,
                    "type": "partial_exit",
                    "cash_delta": p_ev["val"] - p_ev["fee"],
                    "exposure_delta": -p_ev["cost"],
                },
                p_ev["date"],
            )

        final_cost = outcome["final_exit_quantity"] * entry_price
        final_val = outcome["final_exit_quantity"] * outcome["final_exit_price"]
        schedule_event(
            {
                "datetime": None,
                "date": outcome["final_exit_date"],
                "symbol": sym,
                "type": "final_exit",
                "cash_delta": final_val - outcome["exit_fee"],
                "exposure_delta": -final_cost,
            },
            outcome["final_exit_date"],
        )
        process_events(entry_date_str)
        open_until_by_sym[sym] = outcome["final_exit_date"]

    process_events()
    return trades, cash

if __name__ == '__main__':
    from regression_test import load_raw_trades_file
    raw_trades = load_raw_trades_file('raw_trades.json').get('raw_trades', [])
    tm_targets = [{'book_pct': 50, 'trigger_pct': 5, 'stoploss_pct': 0}]
    
    trades_t0, cash_t0 = simulate_portfolio_modified(
        raw_trades=raw_trades, total_capital=100000.0, risk_per_trade_pct=1.0, max_position_pct=10.0,
        max_total_exposure_pct=100.0, commission_pct=0.0, slippage_pct=0.0, selected_symbols_count=100,
        skipped_count=0, universe_info={}, settings={}, trade_management_enabled=True, trade_management_targets=tm_targets,
        exposure_t1=False
    )
    
    trades_t1, cash_t1 = simulate_portfolio_modified(
        raw_trades=raw_trades, total_capital=100000.0, risk_per_trade_pct=1.0, max_position_pct=10.0,
        max_total_exposure_pct=100.0, commission_pct=0.0, slippage_pct=0.0, selected_symbols_count=100,
        skipped_count=0, universe_info={}, settings={}, trade_management_enabled=True, trade_management_targets=tm_targets,
        exposure_t1=True
    )
    
    t0_keys = {t.symbol + t.entry_date for t in trades_t0}
    t1_keys = {t.symbol + t.entry_date for t in trades_t1}
    
    print('Trades T0:', len(trades_t0))
    print('Trades T1:', len(trades_t1))
    print('Diff in trades:', len(trades_t0) - len(trades_t1))
    
    rejected_by_t1 = t0_keys - t1_keys
    print('Trades rejected by T1:', len(rejected_by_t1))
    for t in trades_t0:
        if t.symbol + t.entry_date in rejected_by_t1:
            print(f"Rejected: {t.symbol} on {t.entry_date}")
            
    pnl_t0 = sum(t.pnl for t in trades_t0)
    pnl_t1 = sum(t.pnl for t in trades_t1)
    
    print(f'T0 Final Cash/Equity approx: {cash_t0} / PNL: {pnl_t0}')
    print(f'T1 Final Cash/Equity approx: {cash_t1} / PNL: {pnl_t1}')
    print(f'Difference in PNL: {pnl_t0 - pnl_t1}')
