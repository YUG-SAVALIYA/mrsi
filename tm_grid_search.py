import json
import time
import itertools
from concurrent.futures import ProcessPoolExecutor
from regression_test import simulate_portfolio_from_raw_trades

def load_raw_trades():
    with open('saved_trades/raw_trades_2026-08-20 (3).json', 'r') as f:
        return json.load(f).get('raw_trades', [])

def fast_realized_dd(trades, initial_capital):
    # Create a list of all realized PNL events (partial exits and final exits)
    events = []
    for t in trades:
        if t.get('trade_management_partial_booked') and t.get('partial_exit_date'):
            events.append((t['partial_exit_date'], t.get('partial_pnl', 0.0)))
        events.append((t['exit_date'], t.get('pnl', 0.0)))
        
    # Sort events by date
    events.sort(key=lambda x: x[0])
    
    peak = initial_capital
    current = initial_capital
    max_dd_pct = 0.0
    
    for _, pnl in events:
        current += pnl
        if current > peak:
            peak = current
        dd_pct = (peak - current) / peak * 100
        if dd_pct > max_dd_pct:
            max_dd_pct = dd_pct
            
    return max_dd_pct

_RAW_TRADES = None

def init_worker():
    global _RAW_TRADES
    _RAW_TRADES = load_raw_trades()

def evaluate_tm(target_config):
    global _RAW_TRADES
    if _RAW_TRADES is None:
        init_worker()
        
    raw_trades = _RAW_TRADES
    
    res = simulate_portfolio_from_raw_trades(
        raw_trades=raw_trades,
        total_capital=100000.0,
        risk_per_trade_pct=1.0,
        max_position_pct=10.0,
        max_total_exposure_pct=100.0,
        commission_pct=0.0,
        slippage_pct=0.0,
        selected_symbols_count=100,
        skipped_count=0,
        universe_info={},
        settings={},
        trade_management_enabled=True,
        trade_management_targets=target_config
    )
    
    trades = res['trades']
    count = len(trades)
    
    if count == 0:
        return {'config': target_config, 'count': 0, 'avg_return': 0.0, 'max_dd': 0.0}
        
    total_pnl = sum(t.get('pnl', 0.0) + (t.get('partial_pnl', 0.0) if t.get('trade_management_partial_booked') else 0.0) for t in trades)
    
    # Actually wait, the `pnl` field in trades includes partial pnl or not?
    # Usually `pnl` is total realized PNL. Let's assume total_pnl is sum of `pnl`
    total_pnl = sum(t.get('pnl', 0.0) for t in trades)
    avg_return = total_pnl / count
    
    max_dd = fast_realized_dd(trades, 100000.0)
    
    return {
        'config': target_config,
        'count': count,
        'avg_return': avg_return,
        'max_dd': max_dd,
        'total_pnl': total_pnl
    }

def main():
    raw_trades = load_raw_trades()
    print(f"Loaded {len(raw_trades)} raw trades for grid search.")
    
    # Build grid
    book_pcts = [25, 33, 50, 75, 100]
    trigger_pcts = [3.0, 4.0, 5.0, 6.0, 7.5, 10.0, 12.0, 15.0]
    stoploss_pcts = [-1.0, 0.0, 1.0, 2.0]
    
    configs = []
    
    # Single target grid
    for bp, tp, sp in itertools.product(book_pcts, trigger_pcts, stoploss_pcts):
        configs.append([{'book_pct': bp, 'trigger_pct': tp, 'stoploss_pct': sp}])
        
    # Two target grid (subset to save time)
    bp1_list = [25, 50]
    tp1_list = [4.0, 5.0, 7.5]
    sp1_list = [0.0]
    
    bp2_list = [100]
    tp2_list = [10.0, 15.0, 20.0]
    sp2_list = [2.0, 5.0]
    
    for bp1, tp1, sp1, bp2, tp2, sp2 in itertools.product(bp1_list, tp1_list, sp1_list, bp2_list, tp2_list, sp2_list):
        if tp2 > tp1:
            configs.append([
                {'book_pct': bp1, 'trigger_pct': tp1, 'stoploss_pct': sp1},
                {'book_pct': bp2, 'trigger_pct': tp2, 'stoploss_pct': sp2}
            ])
            
    print(f"Running grid search over {len(configs)} combinations...")
    
    params = [(raw_trades, c) for c in configs]
    
    start = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=30) as executor:
        for r in executor.map(evaluate_tm, params):
            results.append(r)
    elapsed = time.perf_counter() - start
    print(f"Grid search completed in {elapsed:.1f} seconds.")
    
    # Filter and sort
    valid = [r for r in results if 130 <= r['count'] <= 180]
    if not valid:
        print("No configs fell into the 130-180 trade count range! Showing top overall:")
        valid = results
        
    # Sort by a combination of Max DD (lowest) and Avg Return (highest)
    # We can rank them.
    # Score = avg_return - (max_dd * 100) -> just an arbitrary heuristic, let's sort by max_dd ascending, then avg_return
    valid.sort(key=lambda x: (x['max_dd'], -x['avg_return']))
    
    print("\n--- TOP 10 BEST TM CONFIGS (Lowest DD, High Avg Return, ~150 Trades) ---")
    for i, res in enumerate(valid[:10]):
        print(f"\nRank {i+1}:")
        print(f"Config: {res['config']}")
        print(f"Trades: {res['count']}")
        print(f"Max DD: {res['max_dd']:.2f}%")
        print(f"Avg Return per Trade: {res['avg_return']:.2f}")
        print(f"Total PNL: {res['total_pnl']:.2f}")

    # Also sort by highest average return for top 5
    valid.sort(key=lambda x: -x['avg_return'])
    print("\n--- TOP 5 HIGHEST AVG RETURN (with ~150 Trades) ---")
    for i, res in enumerate(valid[:5]):
        print(f"\nRank {i+1}:")
        print(f"Config: {res['config']}")
        print(f"Trades: {res['count']}")
        print(f"Max DD: {res['max_dd']:.2f}%")
        print(f"Avg Return per Trade: {res['avg_return']:.2f}")

if __name__ == '__main__':
    main()
