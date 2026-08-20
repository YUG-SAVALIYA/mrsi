import json
import traceback
from main import backtest_strategy

def run_parity():
    try:
        res_fast = backtest_strategy(
            data_dir=".",
            universe_csv="universe.csv",
            start_date="2021-01-01",
            end_date="2021-12-31",
            starting_capital=100000.0,
            risk_per_trade_pct=1.0,
            max_position_pct=10.0,
            max_total_exposure_pct=100.0,
            commission_pct=0.0,
            slippage_pct=0.0,
            rsi_period=14,
            rsi_lower=40,
            rsi_upper=55,
            roc_period=6,
            roc_threshold=0,
            sma_period=12,
            supertrend_period=10,
            supertrend_multiplier=3.0,
            swing_window=10,
            swing_buffer_pct=0.5,
            stop_distance_pct=0.0,
            gap_threshold_pct=1.0,
            gap_stop_buffer_pct=0.5,
            trade_management_enabled=True,
            trade_management_targets=[{'book_pct': 50, 'trigger_pct': 5, 'stoploss_pct': 0}],
            full_path_simulation=False,
            intraday_data_dir=".",
            use_intraday=True
        )
        print("Fast path done. Trades:", res_fast.get("total_trades"))

        res_full = backtest_strategy(
            data_dir=".",
            universe_csv="universe.csv",
            start_date="2021-01-01",
            end_date="2021-12-31",
            starting_capital=100000.0,
            risk_per_trade_pct=1.0,
            max_position_pct=10.0,
            max_total_exposure_pct=100.0,
            commission_pct=0.0,
            slippage_pct=0.0,
            rsi_period=14,
            rsi_lower=40,
            rsi_upper=55,
            roc_period=6,
            roc_threshold=0,
            sma_period=12,
            supertrend_period=10,
            supertrend_multiplier=3.0,
            swing_window=10,
            swing_buffer_pct=0.5,
            stop_distance_pct=0.0,
            gap_threshold_pct=1.0,
            gap_stop_buffer_pct=0.5,
            trade_management_enabled=True,
            trade_management_targets=[{'book_pct': 50, 'trigger_pct': 5, 'stoploss_pct': 0}],
            full_path_simulation=True,
            intraday_data_dir=".",
            use_intraday=True
        )
        print("Full path done. Trades:", res_full.get("total_trades"))

        t_fast = {t['symbol'] + t['entry_date']: t for t in res_fast.get('trades', [])}
        t_full = {t['symbol'] + t['entry_date']: t for t in res_full.get('trades', [])}

        mismatches = 0
        for k, tf in t_fast.items():
            if k not in t_full:
                print(f"Mismatch: {k} in Fast but not Full")
                mismatches += 1
                continue
            tfl = t_full[k]
            if tf['exit_date'] != tfl['exit_date'] or abs(tf['pnl'] - tfl['pnl']) > 0.1:
                print(f"Mismatch {k}: Fast Exit {tf['exit_date']} PNL {tf['pnl']} | Full Exit {tfl['exit_date']} PNL {tfl['pnl']}")
                mismatches += 1

        print("Total Fast vs Full Mismatches:", mismatches)
    except Exception as e:
        traceback.print_exc()

if __name__ == '__main__':
    run_parity()
