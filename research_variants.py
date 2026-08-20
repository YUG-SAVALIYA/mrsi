from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from main import (
    RSI_PERIOD,
    backtest_symbol,
    calculate_wilder_rsi,
    discover_symbols,
    find_exit,
    keep_completed_monthly_candles,
    latest_file_datetime,
    load_ohlcv,
)


@dataclass(frozen=True)
class Variant:
    name: str
    stop: float = 10.0
    target: float = 20.0
    rsi_min: float = 70.0
    predicate: Callable = lambda signal, entry: True


def is_finite(value) -> bool:
    try:
        return math.isfinite(float(value))
    except Exception:
        return False


def prepare_monthly(symbol: str):
    monthly = load_ohlcv(symbol, "monthly")
    monthly = keep_completed_monthly_candles(monthly, latest_file_datetime(symbol, "daily"))
    if len(monthly) <= RSI_PERIOD:
        return monthly

    monthly = monthly.copy()
    monthly["rsi"] = calculate_wilder_rsi(monthly["close"], RSI_PERIOD)
    monthly["sma6"] = monthly["close"].rolling(6).mean()
    monthly["sma12"] = monthly["close"].rolling(12).mean()
    monthly["sma12_prev"] = monthly["sma12"].shift(1)
    monthly["prior_high_12"] = monthly["high"].shift(1).rolling(12).max()
    monthly["roc3"] = (monthly["close"] / monthly["close"].shift(3) - 1) * 100
    monthly["roc6"] = (monthly["close"] / monthly["close"].shift(6) - 1) * 100
    monthly["close_pos"] = (monthly["close"] - monthly["low"]) / (
        monthly["high"] - monthly["low"]
    ).replace(0, np.nan)
    return monthly


def run_custom_variant(symbol: str, monthly, daily, variant: Variant, exit_cache: dict) -> list[float]:
    returns: list[float] = []
    index = 0
    while index < len(monthly) - 1:
        signal = monthly.iloc[index]
        signal_rsi = signal["rsi"]
        if (
            not is_finite(signal_rsi)
            or float(signal_rsi) < variant.rsi_min
            or not variant.predicate(signal, monthly.iloc[index + 1])
        ):
            index += 1
            continue

        entry_index = index + 1
        entry = monthly.iloc[entry_index]
        entry_price = float(entry["open"])
        if entry_price <= 0 or not math.isfinite(entry_price):
            index += 1
            continue

        cache_key = (symbol, entry_index, variant.stop, variant.target)
        exit_info = exit_cache.get(cache_key)
        if exit_info is None:
            exit_info = find_exit(
                monthly=monthly,
                daily=daily,
                start_index=entry_index,
                stop_price=entry_price * (1 - variant.stop / 100),
                target_price=entry_price * (1 + variant.target / 100),
            )
            exit_cache[cache_key] = exit_info
        returns.append(((float(exit_info["exit_price"]) - entry_price) / entry_price) * 100)

        if exit_info["reason"] in {"Target", "Stop Loss", "Gap Target", "Gap Stop Loss"}:
            index = int(exit_info["exit_index"])
        else:
            index = int(exit_info["exit_index"]) + 1

    return returns


def summarize(name: str, returns: list[float]) -> dict:
    wins = [value for value in returns if value > 0]
    losses = [value for value in returns if value < 0]
    gross_win = sum(wins)
    gross_loss = abs(sum(losses))
    return {
        "name": name,
        "trades": len(returns),
        "win_rate": round((len(wins) / len(returns)) * 100, 2) if returns else 0.0,
        "avg_return": round(float(np.mean(returns)), 2) if returns else 0.0,
        "sum_return": round(sum(returns), 2),
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss else None,
        "best": round(max(returns), 2) if returns else 0.0,
        "worst": round(min(returns), 2) if returns else 0.0,
    }


def main() -> None:
    started = time.perf_counter()
    variants = [
        Variant("baseline_rsi70_sl10_t20"),
        Variant("target15_sl10", target=15),
        Variant("target12_sl10", target=12),
        Variant("target10_sl10", target=10),
        Variant("target8_sl10", target=8),
        Variant("rsi75_sl10_t20", rsi_min=75),
        Variant("rsi80_sl10_t20", rsi_min=80),
        Variant("green_signal", predicate=lambda s, e: float(s.close) > float(s.open)),
        Variant(
            "close_above_sma12",
            predicate=lambda s, e: is_finite(s.sma12) and float(s.close) > float(s.sma12),
        ),
        Variant(
            "sma12_rising",
            predicate=lambda s, e: is_finite(s.sma12)
            and is_finite(s.sma12_prev)
            and float(s.close) > float(s.sma12)
            and float(s.sma12) > float(s.sma12_prev),
        ),
        Variant(
            "12m_breakout",
            predicate=lambda s, e: is_finite(s.prior_high_12)
            and float(s.close) > float(s.prior_high_12),
        ),
        Variant(
            "no_entry_gap_gt5",
            predicate=lambda s, e: float(e.open) <= float(s.close) * 1.05,
        ),
        Variant(
            "price_gt50",
            predicate=lambda s, e: float(e.open) >= 50,
        ),
        Variant(
            "close_near_high",
            predicate=lambda s, e: is_finite(s.close_pos) and float(s.close_pos) >= 0.75,
        ),
        Variant(
            "trend_no_gap",
            predicate=lambda s, e: is_finite(s.sma12)
            and float(s.close) > float(s.sma12)
            and float(e.open) <= float(s.close) * 1.05,
        ),
        Variant(
            "trend_green_no_gap",
            predicate=lambda s, e: is_finite(s.sma12)
            and float(s.close) > float(s.sma12)
            and float(s.close) > float(s.open)
            and float(e.open) <= float(s.close) * 1.05,
        ),
        Variant(
            "rsi70_to85",
            predicate=lambda s, e: float(s.rsi) <= 85,
        ),
        Variant(
            "roc3_under60",
            predicate=lambda s, e: is_finite(s.roc3) and float(s.roc3) <= 60,
        ),
    ]

    results = {variant.name: [] for variant in variants}
    symbols = discover_symbols()
    exit_cache = {}

    for count, symbol in enumerate(symbols, start=1):
        monthly = prepare_monthly(symbol)
        if len(monthly) <= RSI_PERIOD or not monthly["rsi"].iloc[:-1].ge(70).any():
            continue

        daily = load_ohlcv(symbol, "daily")
        for variant in variants:
            results[variant.name].extend(run_custom_variant(symbol, monthly, daily, variant, exit_cache))

        if count % 250 == 0:
            print(f"progress {count}/{len(symbols)}", flush=True)

    rows = [summarize(name, returns) for name, returns in results.items()]
    rows.sort(key=lambda row: (row["win_rate"], row["avg_return"]), reverse=True)

    print(f"symbols={len(symbols)} elapsed_sec={round(time.perf_counter() - started, 1)}")
    print("name,trades,win_rate,avg_return,sum_return,profit_factor,best,worst")
    for row in rows:
        print(
            f"{row['name']},{row['trades']},{row['win_rate']},{row['avg_return']},"
            f"{row['sum_return']},{row['profit_factor']},{row['best']},{row['worst']}"
        )


if __name__ == "__main__":
    main()
