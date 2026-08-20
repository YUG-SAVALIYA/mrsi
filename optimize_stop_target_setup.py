from __future__ import annotations

from collections import Counter

from fastapi.testclient import TestClient

import main


BASE_PAYLOAD = {
    "all_symbols": True,
    "swing_window": 2,
    "swing_buffer_pct": 0.5,
    "min_signal_close_position_pct": 70,
    "min_signal_return_pct": 10,
    "max_entry_gap_pct": 5,
    "min_stop_distance_pct": 0,
    "max_stop_distance_pct": 1000,
    "min_roc6_pct": 75,
    "min_close_above_sma12_pct": 50,
    "total_capital": 1000000,
    "risk_per_trade_pct": 1,
    "max_position_pct": 20,
    "completed_months_only": True,
}

TARGETS = [20, 30, 40, 50, 75, 100, 150, 200]
STOP_RANGES = [
    (0, 5),
    (5, 8),
    (8, 10),
    (10, 12),
    (12, 15),
    (15, 18),
    (18, 20),
    (20, 25),
    (5, 10),
    (5, 12),
    (8, 12),
    (8, 15),
    (10, 15),
    (10, 18),
    (12, 20),
]


def summarize(name: str, target: int, trades: list[dict]) -> dict:
    if not trades:
        return {}

    wins = [trade for trade in trades if trade["pnl"] > 0]
    target_hits = [
        trade for trade in trades if trade["exit_reason"] in {"Target", "Gap Target"}
    ]
    gross_profit = sum(trade["pnl"] for trade in trades if trade["pnl"] > 0)
    gross_loss = abs(sum(trade["pnl"] for trade in trades if trade["pnl"] < 0))
    returns = sorted(trade["return_pct"] for trade in trades)
    median_return = returns[len(returns) // 2]
    avg_stop = sum(trade["stop_distance_pct"] for trade in trades) / len(trades)
    avg_return = sum(trade["return_pct"] for trade in trades) / len(trades)
    avg_r = sum(trade["r_multiple"] for trade in trades) / len(trades)
    target_rate = (len(target_hits) / len(trades)) * 100
    profit_factor = gross_profit / gross_loss if gross_loss else None

    # Rewards high R and profit, penalizes wide stops. Useful for "minimum stop, maximum profit".
    efficiency = (avg_r * max(avg_return, 0)) / max(avg_stop, 0.01)

    return {
        "setup": name,
        "target": target,
        "trades": len(trades),
        "target_rate": round(target_rate, 2),
        "win_rate": round((len(wins) / len(trades)) * 100, 2),
        "avg_return": round(avg_return, 2),
        "median_return": round(median_return, 2),
        "avg_stop": round(avg_stop, 2),
        "avg_r": round(avg_r, 2),
        "total_pnl": round(sum(trade["pnl"] for trade in trades), 2),
        "profit_factor": round(profit_factor, 2) if profit_factor else None,
        "efficiency": round(efficiency, 3),
    }


def print_table(title: str, rows: list[dict], limit: int = 30) -> None:
    print(f"\n{title}")
    print(
        "setup,target,trades,target_rate,win_rate,avg_return,median_return,"
        "avg_stop,avg_r,total_pnl,profit_factor,efficiency"
    )
    for row in rows[:limit]:
        print(
            f"{row['setup']},{row['target']},{row['trades']},{row['target_rate']},"
            f"{row['win_rate']},{row['avg_return']},{row['median_return']},"
            f"{row['avg_stop']},{row['avg_r']},{row['total_pnl']},"
            f"{row['profit_factor']},{row['efficiency']}"
        )


def main_script() -> None:
    client = TestClient(main.app)
    target_results = {}

    for target in TARGETS:
        payload = dict(BASE_PAYLOAD)
        payload["target_pct"] = target
        response = client.post("/api/backtest", json=payload)
        response.raise_for_status()
        data = response.json()
        trades = data["trades"]
        target_results[target] = trades
        print(
            "TARGET",
            target,
            "metrics",
            data["metrics"],
            "exit_reasons",
            Counter(trade["exit_reason"] for trade in trades),
            flush=True,
        )

    setup_rows = []
    for target, trades in target_results.items():
        for low, high in STOP_RANGES:
            subset = [
                trade
                for trade in trades
                if trade["stop_distance_pct"] >= low
                and trade["stop_distance_pct"] < high
            ]
            if len(subset) >= 50:
                setup_rows.append(summarize(f"{low}-{high}% stop", target, subset))

    setup_rows = [row for row in setup_rows if row]
    by_efficiency = sorted(
        setup_rows,
        key=lambda row: (row["efficiency"], row["avg_r"], row["avg_return"]),
        reverse=True,
    )
    by_avg_return = sorted(
        setup_rows,
        key=lambda row: (row["avg_return"], row["avg_r"]),
        reverse=True,
    )
    by_avg_r = sorted(
        setup_rows,
        key=lambda row: (row["avg_r"], row["avg_return"]),
        reverse=True,
    )
    conservative = [
        row
        for row in setup_rows
        if row["avg_stop"] <= 12 and row["trades"] >= 80 and row["profit_factor"] and row["profit_factor"] >= 1.5
    ]
    conservative = sorted(
        conservative,
        key=lambda row: (row["avg_r"], row["avg_return"], row["target_rate"]),
        reverse=True,
    )

    print_table("BEST BY STOP/PROFIT EFFICIENCY", by_efficiency)
    print_table("BEST BY AVG R", by_avg_r)
    print_table("BEST BY AVG RETURN", by_avg_return)
    print_table("BEST LOW-STOP PRACTICAL SETUPS", conservative)

    best_setup = conservative[0] if conservative else by_efficiency[0]
    best_low, best_high = [float(value.replace("%", "")) for value in best_setup["setup"].split(" stop")[0].split("-")]
    best_target = best_setup["target"]
    best_trades = [
        trade
        for trade in target_results[best_target]
        if trade["stop_distance_pct"] >= best_low and trade["stop_distance_pct"] < best_high
    ]
    best_trades.sort(
        key=lambda trade: (
            trade["r_multiple"],
            trade["return_pct"],
            -trade["stop_distance_pct"],
        ),
        reverse=True,
    )

    print("\nBEST TRADE EXAMPLES FROM RECOMMENDED SETUP")
    print(
        "symbol,signal_month,entry_date,exit_date,exit_reason,stop_distance,"
        "target,return_pct,r_multiple,pnl,roc6,above_sma12,signal_return,close_position,entry_gap"
    )
    for trade in best_trades[:50]:
        print(
            f"{trade['symbol']},{trade['signal_month']},{trade['entry_date']},"
            f"{trade['exit_date']},{trade['exit_reason']},{trade['stop_distance_pct']},"
            f"{best_target},{trade['return_pct']},{trade['r_multiple']},{trade['pnl']},"
            f"{trade['roc6_pct']},{trade['close_above_sma12_pct']},"
            f"{trade['signal_return_pct']},{trade['signal_close_position_pct']},"
            f"{trade['entry_gap_pct']}"
        )


if __name__ == "__main__":
    main_script()
