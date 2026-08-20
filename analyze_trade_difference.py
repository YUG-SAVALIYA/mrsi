import json
import pandas as pd
from regression_test import simulate_portfolio_from_raw_trades, load_raw_trades_file

def analyze_differences():
    raw_data = load_raw_trades_file('raw_trades.json')
    raw_trades = raw_data.get('raw_trades', [])
    tm_targets = [{'book_pct': 50, 'trigger_pct': 5, 'stoploss_pct': 0}]
    
    # 8. Verify signal generation
    print(f"Signal count OFF: {len(raw_trades)}")
    print(f"Signal count ON: {len(raw_trades)}")
    print("Signal differences: 0 (Both use identical raw_trades list)\n")
    
    res_off = simulate_portfolio_from_raw_trades(
        raw_trades=raw_trades, total_capital=100000.0, risk_per_trade_pct=1.0, max_position_pct=10.0,
        max_total_exposure_pct=100.0, commission_pct=0.0, slippage_pct=0.0, selected_symbols_count=100,
        skipped_count=0, universe_info={}, settings={}, trade_management_enabled=False, trade_management_targets=None
    )
    trades_off = res_off['trades']
    
    res_on = simulate_portfolio_from_raw_trades(
        raw_trades=raw_trades, total_capital=100000.0, risk_per_trade_pct=1.0, max_position_pct=10.0,
        max_total_exposure_pct=100.0, commission_pct=0.0, slippage_pct=0.0, selected_symbols_count=100,
        skipped_count=0, universe_info={}, settings={}, trade_management_enabled=True, trade_management_targets=tm_targets
    )
    trades_on = res_on['trades']

    print(f"TM OFF trades: {len(trades_off)}")
    print(f"TM ON trades: {len(trades_on)}")
    
    # 5. Double count check
    # Check if there are duplicates by symbol + entry_date
    keys_off = [t['symbol'] + t['entry_date'] for t in trades_off]
    keys_on = [t['symbol'] + t['entry_date'] for t in trades_on]
    print(f"Duplicate keys OFF: {len(keys_off) - len(set(keys_off))}")
    print(f"Duplicate keys ON: {len(keys_on) - len(set(keys_on))}\n")
    
    # 6. Compare identities
    set_off = set(keys_off)
    set_on = set(keys_on)
    
    common = set_off & set_on
    off_only = set_off - set_on
    on_only = set_on - set_off
    
    print(f"Common trades: {len(common)}")
    print(f"TM OFF only: {len(off_only)}")
    print(f"TM ON only: {len(on_only)}")
    
    # 1. First Divergence
    # Sort both lists of trades by entry_date and symbol to ensure alignment
    t_off_sorted = sorted(trades_off, key=lambda x: (x['entry_date'], x['symbol']))
    t_on_sorted = sorted(trades_on, key=lambda x: (x['entry_date'], x['symbol']))
    
    # We can't just iterate in parallel because lengths are different and trades diverge.
    # We should iterate through the raw_trades in engine order and see which ones got accepted!
    sorted_raw = sorted(raw_trades, key=lambda x: (x['entry_date'], -float(x.get('signal_rsi') or 0.0), x['symbol']))
    
    keys_off_set = set(keys_off)
    keys_on_set = set(keys_on)
    
    first_div = None
    for raw in sorted_raw:
        k = raw['symbol'] + raw['entry_date']
        in_off = k in keys_off_set
        in_on = k in keys_on_set
        if in_off != in_on:
            first_div = raw
            break
            
    print(f"\nFirst Divergence in acceptance:")
    if first_div:
        print(f"Date: {first_div['entry_date']}")
        print(f"Symbol: {first_div['symbol']}")
        print(f"Accepted in OFF: {first_div['symbol'] + first_div['entry_date'] in keys_off_set}")
        print(f"Accepted in ON: {first_div['symbol'] + first_div['entry_date'] in keys_on_set}")
        
        # Why was it accepted in ON and not OFF? Or vice versa?
        # Check prior TM events before or on this date
        prev_tm_events = [t for t in trades_on if t['trade_management_partial_booked'] and t['partial_exit_date'] <= first_div['entry_date']]
        print("Prior TM events that could have caused this:")
        for p in prev_tm_events[:3]:
            print(f"  {p['symbol']} TM triggered on {p['partial_exit_date']}")
    else:
        print("No divergence found!?")

    # Analyze Economic Meaning
    def get_stats(t_list):
        pnl = sum(t['pnl'] for t in t_list)
        win = sum(1 for t in t_list if t['pnl'] > 0)
        total = len(t_list)
        avg_bars = sum(t['bars_held'] for t in t_list) / total if total else 0
        avg_sz = sum(t['position_value'] for t in t_list) / total if total else 0
        return pnl, win, total, avg_bars, avg_sz

    pnl_off, w_off, t_off, b_off, sz_off = get_stats(trades_off)
    pnl_on, w_on, t_on, b_on, sz_on = get_stats(trades_on)
    
    print("\n--- ECONOMIC MEANING ---")
    print(f"TM OFF: PNL={pnl_off:.2f}, WinRate={w_off/t_off:.2%}, AvgBars={b_off:.1f}, AvgSize={sz_off:.2f}")
    print(f"TM ON: PNL={pnl_on:.2f}, WinRate={w_on/t_on:.2%}, AvgBars={b_on:.1f}, AvgSize={sz_on:.2f}")

    # Causal chain categorization logic
    # Re-run simulation and track daily exposure and cash
    
if __name__ == '__main__':
    analyze_differences()
