import asyncio
import sys
import os
from datetime import date
from pprint import pprint
import json

from main import (
    BacktestRequest,
    run_backtest,
    RawTradesGenerateRequest,
    generate_raw_trades_endpoint,
    RawTradesSimulateRequest,
    simulate_raw_trades_endpoint
)

DEFAULT_KWARGS = dict(
    universe="nifty50",
    all_symbols=True,
    symbols=[],
    start_date=date(2021, 1, 1),
    end_date=date(2024, 1, 1),
    min_rsi=60.0,
    max_rsi=100.0,
    min_signal_close_position_pct=0.0,
    min_signal_return_pct=0.0,
    min_roc6_pct=0.0,
    min_close_above_sma12_pct=0.0,
    max_entry_gap_pct=2.0,
    min_stop_distance_pct=0.0,
    max_stop_distance_pct=100.0,
    supertrend_direction="Green",
    total_capital=100000.0,
    risk_per_trade_pct=2.0,
    max_position_pct=20.0,
    max_total_exposure_pct=100.0,
    commission_pct=0.1,
    slippage_pct=0.1,
    trade_management_enabled=False,
    trade_management_targets=[],
    rsi_exit_below=40.0,
    rsi_exit_trail_points=20.0,
    supertrend_exit_enabled=True,
    partial_exit_qty_pct=0.0,
    partial_exit_profit_pct=0.0,
    partial_stop_profit_pct=0.0
)

def run_full(kwargs=None):
    kw = DEFAULT_KWARGS.copy()
    if kwargs:
        kw.update(kwargs)
    req = BacktestRequest(**kw)
    res = run_backtest(req)
    # The trades in res might be Trade objects or dicts, depending on return type.
    # Wait, run_backtest_pipeline returns dict with trade objects or dicts?
    # Let's convert them to dict if they are objects.
    if res["trades"] and not isinstance(res["trades"][0], dict):
        res["trades"] = [t.__dict__ for t in res["trades"]]
    return res

def run_fast(kwargs=None):
    kw = DEFAULT_KWARGS.copy()
    if kwargs:
        kw.update(kwargs)
    gen_req = RawTradesGenerateRequest(
        universe=kw["universe"],
        all_symbols=kw["all_symbols"],
        symbols=kw["symbols"],
        start_date=kw["start_date"],
        end_date=kw["end_date"],
        min_rsi=kw["min_rsi"],
        max_rsi=kw["max_rsi"],
        min_signal_close_position_pct=kw["min_signal_close_position_pct"],
        min_signal_return_pct=kw["min_signal_return_pct"],
        min_roc6_pct=kw["min_roc6_pct"],
        min_close_above_sma12_pct=kw["min_close_above_sma12_pct"],
        max_entry_gap_pct=kw["max_entry_gap_pct"],
        min_stop_distance_pct=kw["min_stop_distance_pct"],
        max_stop_distance_pct=kw["max_stop_distance_pct"],
        supertrend_direction=kw["supertrend_direction"]
    )
    raw_res = generate_raw_trades_endpoint(gen_req)
    
    sim_req = RawTradesSimulateRequest(
        filename=raw_res["filename"],
        total_capital=kw["total_capital"],
        risk_per_trade_pct=kw["risk_per_trade_pct"],
        max_position_pct=kw["max_position_pct"],
        max_total_exposure_pct=kw["max_total_exposure_pct"],
        commission_pct=kw["commission_pct"],
        slippage_pct=kw["slippage_pct"],
        universe=kw["universe"],
        all_symbols=kw["all_symbols"],
        symbols=kw["symbols"],
        start_date=kw["start_date"],
        end_date=kw["end_date"],
        trade_management_enabled=kw["trade_management_enabled"],
        trade_management_targets=kw["trade_management_targets"]
    )
    res = simulate_raw_trades_endpoint(sim_req)
    if res.get("trades") and not isinstance(res["trades"][0], dict):
        res["trades"] = [t.__dict__ for t in res["trades"]]
    return res

def compare_trades(fast_trades, full_trades):
    fast_map = {f"{t['symbol']}_{t['entry_date']}_{t['exit_date']}": t for t in fast_trades}
    full_map = {f"{t['symbol']}_{t['entry_date']}_{t['exit_date']}": t for t in full_trades}
    
    match_count = 0
    diffs = []
    
    for key, ft in full_map.items():
        if key in fast_map:
            fst = fast_map[key]
            for field in ["entry_price", "quantity", "exit_price", "pnl", "total_fees", "exit_reason"]:
                if abs(ft[field] - fst[field]) > 0.01 if isinstance(ft[field], (int, float)) else ft[field] != fst[field]:
                    diffs.append(f"Trade {key} diff in {field}: Full={ft[field]}, Fast={fst[field]}")
            match_count += 1
        else:
            diffs.append(f"Trade {key} in Full but not in Fast")
            
    return match_count, len(full_map), len(fast_map), diffs

def main():
    print("Running Fast vs Full Mode comparison...")
    full_res = run_full()
    fast_res = run_fast()
    
    matches, full_len, fast_len, diffs = compare_trades(fast_res["trades"], full_res["trades"])
    print(f"Full Mode Trades: {full_len}, Fast Mode Trades: {fast_len}, Matches: {matches}")
    if diffs:
        for d in diffs[:10]:
            print(d)
            
    fast_dd = fast_res["metrics"]["actual_traded"]["max_drawdown_pct"]
    full_dd = full_res["metrics"]["actual_traded"]["max_drawdown_pct"]
    print(f"Max Drawdown: Fast={fast_dd}%, Full={full_dd}%")
    
    print("\n--- Parameter Isolation Test ---")
    tm_res = run_full({"trade_management_enabled": True, "trade_management_targets": [{"book_pct": 50.0, "trigger_pct": 10.0, "stoploss_pct": 0.0}]})
    
    def get_entries(res):
        return {(t['symbol'], t['entry_date'], t['quantity'], t['entry_price']) for t in res["trades"]}
        
    base_entries = get_entries(full_res)
    tm_entries = get_entries(tm_res)
    
    if base_entries == tm_entries:
        print("TM Change: Signals/Entries/Quantities remained UNCHANGED. (PASS)")
    else:
        print("TM Change: Signals/Entries/Quantities CHANGED! (FAIL)")
        
    sig_res = run_full({"min_rsi": 65.0})
    if len(get_entries(sig_res)) != len(base_entries):
        print("Signal Change: Signal count changed. (PASS)")
    else:
        print("Signal Change: Signal count unchanged. (FAIL)")
        
    size_res = run_full({"risk_per_trade_pct": 1.0})
    size_entries = {(t['symbol'], t['entry_date']) for t in size_res["trades"]}
    base_sig_entries = {(t['symbol'], t['entry_date']) for t in full_res["trades"]}
    if size_entries == base_sig_entries or size_entries.issubset(base_sig_entries) or size_entries.issuperset(base_sig_entries):
        print("Sizing Change: Base signals preserved (subset/superset matches constraint). (PASS)")
    else:
        print("Sizing Change: Base signals lost! (FAIL)")
        
    fee_res = run_full({"commission_pct": 0.5})
    fee_entries = {(t['symbol'], t['entry_date']) for t in fee_res["trades"]}
    if fee_entries == base_sig_entries:
        print("Fee Change: Signals preserved. (PASS)")
    else:
        print("Fee Change: Signals changed! (FAIL)")
        
    print("\n--- Accounting Reconciliation ---")
    metrics = full_res["metrics"]["actual_traded"]
    sum_pnl = sum(t["pnl"] for t in full_res["trades"])
    print(f"Sum of Trade PnL: {sum_pnl:.2f}")
    print(f"Portfolio PnL: {metrics['total_pnl']:.2f}")
    if abs(sum_pnl - metrics['total_pnl']) < 0.01:
        print("PnL matches. (PASS)")
    else:
        print("PnL mismatch! (FAIL)")
        
    ending_eq = metrics['total_capital'] + metrics['total_pnl']
    print(f"Ending Equity (calculated): {ending_eq:.2f}")
    print(f"Ending Equity (metric): {metrics['ending_equity']:.2f}")
    
    sum_fees = sum(t["total_fees"] for t in full_res["trades"])
    print(f"Sum of Trade Fees: {sum_fees:.2f}")
    print(f"Portfolio Fees: {metrics['total_fees']:.2f}")
    if abs(sum_fees - metrics['total_fees']) < 0.01:
        print("Fees match exactly once. (PASS)")
    else:
        print("Fees mismatch! (FAIL)")
    
    qty_ok = True
    for t in full_res["trades"]:
        if t["quantity"] != t["final_exit_quantity"] + (t["partial_exit_quantity"] or 0):
            qty_ok = False
            break
    if qty_ok:
        print("Entry/Exit Quantities match. (PASS)")
    else:
        print("Quantities mismatch! (FAIL)")
        
    eq_curve = full_res.get("equity_curve", [])
    if eq_curve:
        final_eq = eq_curve[-1]["equity"]
        print(f"Final Equity Curve Value: {final_eq:.2f}")
        if abs(ending_eq - final_eq) < 0.01:
            print("Equity curve ends correctly. (PASS)")
        else:
            print("Equity curve ends incorrectly! (FAIL)")
            
    print("\n--- Determinism ---")
    res1 = run_full()
    res2 = run_full()
    res3 = run_full()
    
    def strip_metadata(r):
        return {k: v for k, v in r.items() if k not in ["execution_time_ms"]}
        
    r1_json = json.dumps(strip_metadata(res1), sort_keys=True)
    r2_json = json.dumps(strip_metadata(res2), sort_keys=True)
    r3_json = json.dumps(strip_metadata(res3), sort_keys=True)
    if r1_json == r2_json == r3_json:
        print("Determinism: All 3 runs are byte-for-byte identical. (PASS)")
    else:
        print("Determinism: Runs vary! (FAIL)")

if __name__ == "__main__":
    main()
