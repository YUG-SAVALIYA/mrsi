import urllib.request
import json

def fetch_backtest(is_full: bool):
    url = "http://localhost:8003/api/backtest"
    req_data = {
        "universe": "all",
        "start_date": "2021-01-01",
        "end_date": "2021-12-31",
        "starting_capital": 100000.0,
        "risk_per_trade_pct": 1.0,
        "max_position_pct": 10.0,
        "max_total_exposure_pct": 100.0,
        "trade_management_enabled": True,
        "trade_management_targets": [{"book_pct": 50, "trigger_pct": 5, "stoploss_pct": 0}],
        "full_path_simulation": is_full
    }
    data = json.dumps(req_data).encode('utf-8')
    req = urllib.request.Request(url, data=data, headers={'Content-Type': 'application/json'}, method='POST')
    with urllib.request.urlopen(req) as response:
        return json.loads(response.read().decode('utf-8'))

res_fast = fetch_backtest(False)
res_full = fetch_backtest(True)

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
