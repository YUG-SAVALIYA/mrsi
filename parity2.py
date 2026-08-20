from main import run_backtest_pipeline
import json

tm_targets = [{'book_pct': 50, 'trigger_pct': 5, 'stoploss_pct': 0}]

# Fast
res_fast = run_backtest_pipeline(
    data_dir='.',
    universe_csv='universe.csv',
    start_date='2021-01-01', end_date='2021-12-31',
    starting_capital=100000.0, risk_per_trade_pct=1.0,
    max_position_pct=10.0, max_total_exposure_pct=100.0,
    commission_pct=0.0, slippage_pct=0.0,
    trade_management_enabled=True,
    trade_management_targets=tm_targets,
    full_path_simulation=False,
    use_intraday=True, intraday_data_dir='.'
)

# Full
res_full = run_backtest_pipeline(
    data_dir='.',
    universe_csv='universe.csv',
    start_date='2021-01-01', end_date='2021-12-31',
    starting_capital=100000.0, risk_per_trade_pct=1.0,
    max_position_pct=10.0, max_total_exposure_pct=100.0,
    commission_pct=0.0, slippage_pct=0.0,
    trade_management_enabled=True,
    trade_management_targets=tm_targets,
    full_path_simulation=True,
    use_intraday=True, intraday_data_dir='.'
)

print('Fast trades:', len(res_fast['trades']))
print('Full trades:', len(res_full['trades']))

t_fast = {t['symbol'] + t['entry_date']: t for t in res_fast['trades']}
t_full = {t['symbol'] + t['entry_date']: t for t in res_full['trades']}

mismatches = 0
for k, tf in t_fast.items():
    if k not in t_full:
        print(f'Mismatch: {k} in Fast but not Full')
        mismatches += 1
        continue
    tfl = t_full[k]
    if tf['exit_date'] != tfl['exit_date'] or abs(tf['pnl'] - tfl['pnl']) > 0.1:
        print(f'Mismatch {k}: Fast Exit {tf["exit_date"]} PNL {tf["pnl"]} | Full Exit {tfl["exit_date"]} PNL {tfl["pnl"]}')
        mismatches += 1
print('Total Mismatches:', mismatches)
