import json
from regression_test import simulate_portfolio_from_raw_trades, load_raw_trades_file

raw_trades = load_raw_trades_file('raw_trades.json').get('raw_trades', [])
tm_targets = [{'book_pct': 50, 'trigger_pct': 5, 'stoploss_pct': 0}]

res_off = simulate_portfolio_from_raw_trades(raw_trades=raw_trades, total_capital=100000.0, risk_per_trade_pct=1.0, max_position_pct=10.0, max_total_exposure_pct=100.0, commission_pct=0.0, slippage_pct=0.0, selected_symbols_count=100, skipped_count=0, universe_info={}, settings={}, trade_management_enabled=False, trade_management_targets=None)

res_on = simulate_portfolio_from_raw_trades(raw_trades=raw_trades, total_capital=100000.0, risk_per_trade_pct=1.0, max_position_pct=10.0, max_total_exposure_pct=100.0, commission_pct=0.0, slippage_pct=0.0, selected_symbols_count=100, skipped_count=0, universe_info={}, settings={}, trade_management_enabled=True, trade_management_targets=tm_targets)

print("--- OFF ---")
for t in res_off['trades']:
    if t['symbol'] in ['GSFC', 'AAVAS', 'TEXMOPIPES']:
        print(f"{t['symbol']} (Entered: {t['entry_date']}) -> Exit: {t['exit_date']} ({t['exit_reason']}), PNL: {t['pnl']}")

print("\n--- ON ---")
for t in res_on['trades']:
    if t['symbol'] in ['GSFC', 'AAVAS', 'TEXMOPIPES']:
        print(f"{t['symbol']} (Entered: {t['entry_date']}) -> Exit: {t['exit_date']} ({t['exit_reason']}), PNL: {t['pnl']}")
