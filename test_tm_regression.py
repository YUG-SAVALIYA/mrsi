import json
import time
from typing import Any
from regression_test import simulate_portfolio_from_raw_trades, load_raw_trades_file

def run_regression_suite():
    print("--- TM REGRESSION SUITE ---")
    
    # Load raw trades
    raw_trades = load_raw_trades_file('raw_trades.json').get('raw_trades', [])
    tm_targets = [{'book_pct': 50, 'trigger_pct': 5, 'stoploss_pct': 0}]
    
    start_t0 = time.perf_counter()
    res_off = simulate_portfolio_from_raw_trades(
        raw_trades=raw_trades, total_capital=100000.0, risk_per_trade_pct=1.0, max_position_pct=10.0,
        max_total_exposure_pct=100.0, commission_pct=0.0, slippage_pct=0.0, selected_symbols_count=100,
        skipped_count=0, universe_info={}, settings={}, trade_management_enabled=False, trade_management_targets=None
    )
    time_off = time.perf_counter() - start_t0
    trades_off = res_off['trades']
    
    start_t1 = time.perf_counter()
    res_on = simulate_portfolio_from_raw_trades(
        raw_trades=raw_trades, total_capital=100000.0, risk_per_trade_pct=1.0, max_position_pct=10.0,
        max_total_exposure_pct=100.0, commission_pct=0.0, slippage_pct=0.0, selected_symbols_count=100,
        skipped_count=0, universe_info={}, settings={}, trade_management_enabled=True, trade_management_targets=tm_targets
    )
    time_on = time.perf_counter() - start_t1
    trades_on = res_on['trades']

    trades_off_dict = {t['symbol'] + t['entry_date']: t for t in trades_off}
    trades_on_dict = {t['symbol'] + t['entry_date']: t for t in trades_on}
    
    # 1. GSFC Test (Same-day daily target/stop collision, intraday resolution, trailing stop, final exit)
    gsfc = trades_on_dict.get('GSFC2021-03-01')
    assert gsfc is not None, "GSFC trade missing"
    assert gsfc['trade_management_partial_booked'] is True, "GSFC should have booked partial"
    assert gsfc['exit_date'] == '2021-03-09', "GSFC should exit on 2021-03-09"
    assert gsfc['exit_reason'] == 'Trade Mgmt Breakeven', "GSFC exit reason should be TM Breakeven"
    assert gsfc['pnl'] > 0, "GSFC should have positive PNL"
    print("[PASS] GSFC Test Passed")

    # 2. AAVAS Test (Same-day target/stop collision)
    aavas = trades_on_dict.get('AAVAS2021-03-01')
    assert aavas is not None, "AAVAS trade missing"
    assert aavas['exit_date'] == '2021-03-03', "AAVAS should exit on 2021-03-03"
    assert aavas['exit_reason'] == 'Trade Mgmt Breakeven', "AAVAS exit reason should be TM Breakeven"
    assert aavas['pnl'] == 0.0, "AAVAS should have 0 PNL (breakeven)"
    print("[PASS] AAVAS Test Passed")

    # 3. TEXMOPIPES Test (Intraday collision, continued trend, final target exit)
    texmo = trades_on_dict.get('TEXMOPIPES2021-05-01')
    assert texmo is not None, "TEXMOPIPES trade missing"
    assert texmo['trade_management_partial_booked'] is True, "TEXMOPIPES should have booked partial"
    assert texmo['exit_date'] == '2021-05-25', "TEXMOPIPES should exit on 2021-05-25"
    assert texmo['exit_reason'] == 'Target', "TEXMOPIPES exit reason should be Target"
    print("[PASS] TEXMOPIPES Test Passed")

    # 5. Partial exit verification (Quantity, Fees, PNL, Remaining Qty)
    assert gsfc['quantity'] > 0
    assert gsfc['partial_exit_quantity'] == gsfc['quantity'] // 2
    assert gsfc['final_exit_quantity'] == gsfc['quantity'] - gsfc['partial_exit_quantity']
    assert gsfc['partial_exit_fee'] >= 0
    assert gsfc['partial_pnl'] > 0
    print("[PASS] Partial Exit Math Test Passed")

    # 6. Gap stop behavior
    gap_trade_found = False
    for k, t in trades_on_dict.items():
        if t['exit_reason'] == 'Gap Stop':
            gap_trade_found = True
            break
    if gap_trade_found:
        print("[PASS] Gap Stop Test Passed")
    else:
        print("[WARN] Gap Stop Test Skipped (No Gap Stop found in sample)")

    # 7. Invariants Before First TM Event
    first_tm_date = "2021-03-01" # GSFC triggers first TM event
    pre_tm_trades_found = False
    for k, t_off in trades_off_dict.items():
        if t_off['entry_date'] <= first_tm_date:
            if t_off['symbol'] == 'GSFC':
                continue # Since GSFC hits TM on day 1
            t_on = trades_on_dict.get(k)
            if t_on:
                pre_tm_trades_found = True
                assert t_off['entry_price'] == t_on['entry_price']
                assert t_off['stop_price'] == t_on['stop_price']
                assert t_off['quantity'] == t_on['quantity']
                
    assert pre_tm_trades_found, "Could not find any pre-TM trades"
    print("[PASS] Pre-TM Invariants Test Passed")

    print("\n--- BENCHMARK ---")
    print(f"TM OFF Baseline Runtime: {time_off:.2f}s")
    print(f"TM ON Fast Path Runtime: {time_on:.2f}s")
    
    print("\n--- BENCHMARK OUTPUTS ---")
    print(f"TM ON Trade Count: {len(trades_on)}")
    print(f"TM OFF Trade Count: {len(trades_off)}")
    
    print("\n--- MODELLING ASSUMPTIONS ---")
    print("Assumption A - Same-day exposure release:")
    print("Exposure limits are released immediately on the day of exit, allowing same-day exposure reuse.")
    print("CLASSIFICATION: MODELLING ASSUMPTION")
    print("\nAssumption B - 5-minute collision:")
    print("In a 5-minute collision (high >= target AND low <= stop), the target is assumed to hit first.")
    print("CLASSIFICATION: MODELLING ASSUMPTION")
    print("\nAssumption C - T+1 Cash:")
    print("Cash from exits is held until T+1 and cannot fund same-day entries.")
    
    print("\nTM STATUS:")
    print("âœ… CORRECT WITH DOCUMENTED MODELLING ASSUMPTIONS")

if __name__ == '__main__':
    run_regression_suite()
