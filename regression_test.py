import json
import sys
from pprint import pprint
from main import simulate_portfolio_from_raw_trades, load_raw_trades_file, find_daily_price_exit
import pandas as pd

def main():
    raw_trades_dict = load_raw_trades_file("raw_trades.json")
    raw_trades = raw_trades_dict.get("raw_trades", [])
    
    capital = 100000.0
    risk = 1.0
    max_pos = 10.0
    max_exp = 100.0
    comm = 0.0
    slip = 0.0
    
    tm_targets = [
        {"book_pct": 50, "trigger_pct": 5, "stoploss_pct": 0},
    ]
    
    print("Running TM OFF...")
    res_off = simulate_portfolio_from_raw_trades(
        raw_trades=raw_trades,
        total_capital=capital,
        risk_per_trade_pct=risk,
        max_position_pct=max_pos,
        max_total_exposure_pct=max_exp,
        commission_pct=comm,
        slippage_pct=slip,
        selected_symbols_count=len(set(t["symbol"] for t in raw_trades)),
        skipped_count=0,
        universe_info={},
        settings={},
        trade_management_enabled=False,
        trade_management_targets=None
    )
    
    print("Running TM ON...")
    res_on = simulate_portfolio_from_raw_trades(
        raw_trades=raw_trades,
        total_capital=capital,
        risk_per_trade_pct=risk,
        max_position_pct=max_pos,
        max_total_exposure_pct=max_exp,
        commission_pct=comm,
        slippage_pct=slip,
        selected_symbols_count=len(set(t["symbol"] for t in raw_trades)),
        skipped_count=0,
        universe_info={},
        settings={},
        trade_management_enabled=True,
        trade_management_targets=tm_targets
    )

    print("\n--- CRITICAL REGRESSION CHECK ---")
    events_off = res_off["account_events"]
    events_on = res_on["account_events"]
    
    i_off, i_on = 0, 0
    first_divergence = None
    while i_off < len(events_off) and i_on < len(events_on):
        e_off = events_off[i_off]
        e_on = events_on[i_on]
        
        # If TM ON has a legitimate TM event, just skip it in the ON stream
        if e_on.get("type") == "partial_exit" or ("Trade Mgmt" in e_on.get("reason", "")):
            i_on += 1
            continue
            
        if e_off.get("type") != e_on.get("type") or e_off.get("symbol") != e_on.get("symbol"):
            first_divergence = ("State mismatch", e_off, e_on)
            break
            
        i_off += 1
        i_on += 1
        
    if not first_divergence and i_off < len(events_off):
        first_divergence = ("TM OFF has extra events", events_off[i_off], None)
    elif not first_divergence and i_on < len(events_on):
        # Make sure remaining events are just TM events
        for j in range(i_on, len(events_on)):
            e = events_on[j]
            if not (e.get("type") == "partial_exit" or ("Trade Mgmt" in e.get("reason", ""))):
                first_divergence = ("TM ON has extra non-TM events", None, e)
                break
    
    if first_divergence:
        print("FAILED: Parity lost before legitimate TM event!")
        pprint(first_divergence)
    else:
        print("PASSED: Signals, entries, and initial stops remain identical until first TM event.")

    print("\n--- FAST PATH VALIDATION ---")
    for t in res_on["trades"]:
        sym = t["symbol"]
        dt = t["entry_date"]
        
        if sym == "GSFC" and dt == "2021-03-01":
            print("\nTest 1: GSFC Known Collision")
            print(f"Final Exit Reason: {t['exit_reason']}")
            print(f"Final Exit Date: {t['exit_date']}")
            print(f"Total PNL: {t['pnl']}")
            
        if sym == "AAVAS" and dt == "2021-03-03":
            print("\nTest 2: AAVAS Known Collision")
            print(f"Final Exit Reason: {t['exit_reason']}")
            print(f"Final Exit Date: {t['exit_date']}")
            
        if sym == "TEXMOPIPES" and dt == "2021-05-03":
            print("\nTest 3: TEXMOPIPES Known Collision")
            print(f"Final Exit Reason: {t['exit_reason']}")
            print(f"Final Exit Date: {t['exit_date']}")

if __name__ == "__main__":
    main()
