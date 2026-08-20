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
    "target_pct": 100,
    "total_capital": 1000000,
    "risk_per_trade_pct": 1,
    "max_position_pct": 20,
    "completed_months_only": True,
}


def summarize(name: str, trades: list[dict]) -> dict:
    if not trades:
        return {
            "name": name,
            "trades": 0,
            "target_hit_rate": 0,
            "win_rate": 0,
            "avg_return": 0,
            "median_return": 0,
            "avg_stop": 0,
            "avg_r": 0,
            "total_pnl": 0,
            "profit_factor": None,
        }
    wins = [trade for trade in trades if trade["pnl"] > 0]
    target_hits = [
        trade for trade in trades if trade["exit_reason"] in {"Target", "Gap Target"}
    ]
    gross_profit = sum(trade["pnl"] for trade in trades if trade["pnl"] > 0)
    gross_loss = abs(sum(trade["pnl"] for trade in trades if trade["pnl"] < 0))
    returns = sorted(trade["return_pct"] for trade in trades)
    median_return = returns[len(returns) // 2]
    return {
        "name": name,
        "trades": len(trades),
        "target_hit_rate": round((len(target_hits) / len(trades)) * 100, 2),
        "win_rate": round((len(wins) / len(trades)) * 100, 2),
        "avg_return": round(sum(trade["return_pct"] for trade in trades) / len(trades), 2),
        "median_return": round(median_return, 2),
        "avg_stop": round(sum(trade["stop_distance_pct"] for trade in trades) / len(trades), 2),
        "avg_r": round(sum(trade["r_multiple"] for trade in trades) / len(trades), 2),
        "total_pnl": round(sum(trade["pnl"] for trade in trades), 2),
        "profit_factor": round(gross_profit / gross_loss, 2) if gross_loss else None,
    }


def print_rows(title: str, rows: list[dict], limit: int | None = None) -> None:
    print(f"\n{title}")
    print("name,trades,target_hit_rate,win_rate,avg_return,median_return,avg_stop,avg_r,total_pnl,profit_factor")
    for row in rows[:limit]:
        print(
            f"{row['name']},{row['trades']},{row['target_hit_rate']},{row['win_rate']},"
            f"{row['avg_return']},{row['median_return']},{row['avg_stop']},{row['avg_r']},"
            f"{row['total_pnl']},{row['profit_factor']}"
        )


def main_script() -> None:
    client = TestClient(main.app)
    response = client.post("/api/backtest", json=BASE_PAYLOAD)
    response.raise_for_status()
    data = response.json()
    trades = data["trades"]
    print("BASE WITHOUT STOP FILTERS")
    print(data["metrics"])
    print("exit_reasons", Counter(trade["exit_reason"] for trade in trades))

    bands = [
        ("0-5", 0, 5),
        ("5-8", 5, 8),
        ("8-10", 8, 10),
        ("10-12", 10, 12),
        ("12-15", 12, 15),
        ("15-18", 15, 18),
        ("18-20", 18, 20),
        ("20-25", 20, 25),
        ("25-30", 25, 30),
        ("30+", 30, 1000),
    ]
    band_rows = [
        summarize(
            label,
            [
                trade
                for trade in trades
                if trade["stop_distance_pct"] >= low and trade["stop_distance_pct"] < high
            ],
        )
        for label, low, high in bands
    ]
    print_rows("STOP DISTANCE BANDS", band_rows)

    scans = []
    for max_stop in [5, 8, 10, 12, 15, 18, 20, 25, 30]:
        subset = [trade for trade in trades if trade["stop_distance_pct"] <= max_stop]
        scans.append(summarize(f"stop <= {max_stop}", subset))
    for min_stop, max_stop in [
        (0, 8),
        (5, 12),
        (8, 15),
        (10, 18),
        (12, 20),
        (15, 25),
        (18, 25),
    ]:
        subset = [
            trade
            for trade in trades
            if trade["stop_distance_pct"] >= min_stop
            and trade["stop_distance_pct"] <= max_stop
        ]
        scans.append(summarize(f"{min_stop} <= stop <= {max_stop}", subset))
    scans = [row for row in scans if row["trades"] >= 50]
    scans.sort(key=lambda row: (row["avg_r"], row["avg_return"], row["target_hit_rate"]), reverse=True)
    print_rows("BEST STOP SETUPS BY AVG R", scans)

    low_stop_winners = [
        trade
        for trade in trades
        if trade["stop_distance_pct"] <= 12 and trade["return_pct"] >= 50
    ]
    low_stop_winners.sort(
        key=lambda trade: (
            trade["return_pct"] / max(trade["stop_distance_pct"], 0.01),
            trade["return_pct"],
        ),
        reverse=True,
    )

    print("\nBEST LOW-STOP HIGH-PROFIT TRADES")
    print(
        "symbol,signal_month,entry_date,exit_date,exit_reason,stop_distance,return_pct,r_multiple,"
        "roc6,above_sma12,signal_return,close_position,entry_gap"
    )
    for trade in low_stop_winners[:40]:
        print(
            f"{trade['symbol']},{trade['signal_month']},{trade['entry_date']},{trade['exit_date']},"
            f"{trade['exit_reason']},{trade['stop_distance_pct']},{trade['return_pct']},"
            f"{trade['r_multiple']},{trade['roc6_pct']},{trade['close_above_sma12_pct']},"
            f"{trade['signal_return_pct']},{trade['signal_close_position_pct']},{trade['entry_gap_pct']}"
        )

    best_rows = []
    for max_stop in [8, 10, 12, 15]:
        subset = [trade for trade in trades if trade["stop_distance_pct"] <= max_stop]
        for roc6 in [75, 100, 125, 150]:
            for sma12 in [50, 70, 100]:
                filtered = [
                    trade
                    for trade in subset
                    if trade["roc6_pct"] >= roc6
                    and trade["close_above_sma12_pct"] >= sma12
                ]
                if len(filtered) >= 30:
                    row = summarize(
                        f"stop<={max_stop} roc6>={roc6} sma12>={sma12}", filtered
                    )
                    best_rows.append(row)
    best_rows.sort(key=lambda row: (row["avg_r"], row["avg_return"]), reverse=True)
    print_rows("BEST LOW-STOP TREND FILTER COMBOS", best_rows, limit=30)


if __name__ == "__main__":
    main_script()
