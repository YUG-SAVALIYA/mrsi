from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

from main import (
    RSI_PERIOD,
    calculate_wilder_rsi,
    candle_close_position_pct,
    candle_return_pct,
    discover_symbols,
    find_exit,
    find_last_confirmed_swing_low,
    keep_completed_monthly_candles,
    latest_file_datetime,
    load_ohlcv,
    percent_change,
)


TARGET_PCT = 100.0
SWING_WINDOW = 2
SWING_BUFFER_PCT = 0.5
MIN_CLOSE_POSITION = 70.0
MIN_SIGNAL_RETURN = 10.0
MAX_ENTRY_GAP = 5.0
MIN_STOP_DISTANCE = 8.0
MAX_STOP_DISTANCE = 25.0
TARGET_REASONS = {"Target", "Gap Target"}


@dataclass
class FeatureTrade:
    symbol: str
    signal_month: str
    entry_date: str
    exit_reason: str
    hit_target: bool
    return_pct: float
    signal_rsi: float
    signal_close_position_pct: float
    signal_return_pct: float
    signal_range_pct: float
    entry_gap_pct: float
    stop_distance_pct: float
    swing_age_days: int
    months_above_rsi70: int
    close_above_sma6_pct: float
    close_above_sma12_pct: float
    roc3_pct: float
    roc6_pct: float
    prior_month_return_pct: float
    prior_3m_return_pct: float
    entry_price: float


def finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except Exception:
        return False


def safe_pct(value: float, base: float) -> float:
    if base == 0 or not math.isfinite(base):
        return np.nan
    return (value / base) * 100


def prepare_monthly(symbol: str) -> pd.DataFrame:
    monthly = load_ohlcv(symbol, "monthly")
    monthly = keep_completed_monthly_candles(monthly, latest_file_datetime(symbol, "daily"))
    if len(monthly) <= RSI_PERIOD:
        return monthly

    monthly = monthly.copy()
    monthly["rsi"] = calculate_wilder_rsi(monthly["close"], RSI_PERIOD)
    monthly["sma6"] = monthly["close"].rolling(6).mean()
    monthly["sma12"] = monthly["close"].rolling(12).mean()
    monthly["roc3"] = (monthly["close"] / monthly["close"].shift(3) - 1) * 100
    monthly["roc6"] = (monthly["close"] / monthly["close"].shift(6) - 1) * 100
    monthly["prior_month_return_pct"] = (monthly["close"].shift(1) / monthly["open"].shift(1) - 1) * 100
    monthly["prior_3m_return_pct"] = (monthly["close"].shift(1) / monthly["close"].shift(4) - 1) * 100
    return monthly


def months_above_rsi70(monthly: pd.DataFrame, signal_index: int) -> int:
    count = 0
    for index in range(signal_index, -1, -1):
        value = monthly.iloc[index]["rsi"]
        if finite(value) and float(value) >= 70:
            count += 1
        else:
            break
    return count


def build_trades(symbol: str) -> list[FeatureTrade]:
    monthly = prepare_monthly(symbol)
    if len(monthly) <= RSI_PERIOD or not monthly["rsi"].iloc[:-1].ge(70).any():
        return []

    daily = load_ohlcv(symbol, "daily")
    trades: list[FeatureTrade] = []
    index = 0

    while index < len(monthly) - 1:
        signal = monthly.iloc[index]
        signal_rsi = signal["rsi"]
        if not finite(signal_rsi) or float(signal_rsi) < 70:
            index += 1
            continue

        close_position = candle_close_position_pct(signal)
        signal_return = candle_return_pct(signal)
        if (
            close_position is None
            or signal_return is None
            or close_position < MIN_CLOSE_POSITION
            or signal_return < MIN_SIGNAL_RETURN
        ):
            index += 1
            continue

        entry_index = index + 1
        entry = monthly.iloc[entry_index]
        entry_price = float(entry["open"])
        if entry_price <= 0 or not finite(entry_price):
            index += 1
            continue

        entry_gap = percent_change(entry_price, float(signal["close"]))
        if entry_gap is None or entry_gap > MAX_ENTRY_GAP:
            index += 1
            continue

        swing = find_last_confirmed_swing_low(daily, entry["datetime"], SWING_WINDOW)
        if swing is None:
            index += 1
            continue

        swing_low = float(swing["low"])
        stop_price = swing_low * (1 - SWING_BUFFER_PCT / 100)
        if stop_price <= 0 or stop_price >= entry_price:
            index += 1
            continue

        stop_distance = ((entry_price - stop_price) / entry_price) * 100
        if stop_distance < MIN_STOP_DISTANCE or stop_distance > MAX_STOP_DISTANCE:
            index += 1
            continue

        target_price = entry_price * (1 + TARGET_PCT / 100)
        exit_info = find_exit(
            monthly=monthly,
            daily=daily,
            start_index=entry_index,
            stop_price=stop_price,
            target_price=target_price,
        )

        exit_price = float(exit_info["exit_price"])
        return_pct = ((exit_price - entry_price) / entry_price) * 100
        signal_high = float(signal["high"])
        signal_low = float(signal["low"])
        signal_open = float(signal["open"])
        signal_close = float(signal["close"])

        trades.append(
            FeatureTrade(
                symbol=symbol,
                signal_month=signal["datetime"].strftime("%Y-%m"),
                entry_date=entry["datetime"].strftime("%Y-%m-%d"),
                exit_reason=exit_info["reason"],
                hit_target=exit_info["reason"] in TARGET_REASONS,
                return_pct=return_pct,
                signal_rsi=float(signal_rsi),
                signal_close_position_pct=float(close_position),
                signal_return_pct=float(signal_return),
                signal_range_pct=safe_pct(signal_high - signal_low, signal_open),
                entry_gap_pct=float(entry_gap),
                stop_distance_pct=float(stop_distance),
                swing_age_days=int((entry["datetime"] - swing["datetime"]).days),
                months_above_rsi70=months_above_rsi70(monthly, index),
                close_above_sma6_pct=percent_change(signal_close, float(signal["sma6"]))
                if finite(signal["sma6"])
                else np.nan,
                close_above_sma12_pct=percent_change(signal_close, float(signal["sma12"]))
                if finite(signal["sma12"])
                else np.nan,
                roc3_pct=float(signal["roc3"]) if finite(signal["roc3"]) else np.nan,
                roc6_pct=float(signal["roc6"]) if finite(signal["roc6"]) else np.nan,
                prior_month_return_pct=float(signal["prior_month_return_pct"])
                if finite(signal["prior_month_return_pct"])
                else np.nan,
                prior_3m_return_pct=float(signal["prior_3m_return_pct"])
                if finite(signal["prior_3m_return_pct"])
                else np.nan,
                entry_price=entry_price,
            )
        )

        index = max(index + 1, int(exit_info["exit_index"]))

    return trades


def summarize_groups(frame: pd.DataFrame) -> None:
    print("\nGROUP MEDIANS")
    print("feature,target_median,non_target_median,target_mean,non_target_mean")
    features = [
        "signal_rsi",
        "signal_close_position_pct",
        "signal_return_pct",
        "signal_range_pct",
        "entry_gap_pct",
        "stop_distance_pct",
        "swing_age_days",
        "months_above_rsi70",
        "close_above_sma6_pct",
        "close_above_sma12_pct",
        "roc3_pct",
        "roc6_pct",
        "prior_month_return_pct",
        "prior_3m_return_pct",
        "entry_price",
    ]
    for feature in features:
        target = frame.loc[frame["hit_target"], feature].dropna()
        other = frame.loc[~frame["hit_target"], feature].dropna()
        if target.empty or other.empty:
            continue
        print(
            f"{feature},{target.median():.2f},{other.median():.2f},"
            f"{target.mean():.2f},{other.mean():.2f}"
        )


def evaluate_filters(frame: pd.DataFrame) -> pd.DataFrame:
    specs = [
        ("signal_rsi", ">=", [75, 80, 85, 90]),
        ("signal_rsi", "<=", [80, 85, 90]),
        ("signal_close_position_pct", ">=", [75, 80, 85, 90, 95]),
        ("signal_return_pct", ">=", [15, 20, 30, 40, 60, 80]),
        ("signal_range_pct", ">=", [25, 40, 60, 80, 100]),
        ("entry_gap_pct", "<=", [-5, 0, 2, 5]),
        ("entry_gap_pct", ">=", [-5, 0, 2]),
        ("stop_distance_pct", ">=", [10, 12, 15, 18, 20]),
        ("stop_distance_pct", "<=", [10, 12, 15, 18, 20]),
        ("swing_age_days", "<=", [5, 10, 15, 20, 30]),
        ("swing_age_days", ">=", [5, 10, 15, 20]),
        ("months_above_rsi70", "==", [1, 2, 3, 4, 5]),
        ("months_above_rsi70", "<=", [1, 2, 3]),
        ("close_above_sma6_pct", ">=", [10, 20, 30, 40, 60]),
        ("close_above_sma12_pct", ">=", [30, 50, 70, 100]),
        ("roc3_pct", ">=", [20, 40, 60, 80, 100]),
        ("roc3_pct", "<=", [40, 60, 80, 100, 150]),
        ("roc6_pct", ">=", [50, 75, 100, 150, 200]),
        ("prior_month_return_pct", ">=", [0, 5, 10, 20, 40]),
        ("prior_3m_return_pct", ">=", [10, 20, 40, 60, 100]),
        ("entry_price", ">=", [20, 50, 100, 200, 500]),
    ]

    baseline_target_rate = frame["hit_target"].mean() * 100
    baseline_return = frame["return_pct"].mean()
    rows = []
    for feature, operator, thresholds in specs:
        series = frame[feature]
        for threshold in thresholds:
            if operator == ">=":
                subset = frame[series >= threshold]
                label = f"{feature} >= {threshold}"
            elif operator == "<=":
                subset = frame[series <= threshold]
                label = f"{feature} <= {threshold}"
            elif operator == "==":
                subset = frame[series == threshold]
                label = f"{feature} == {threshold}"
            else:
                continue

            if len(subset) < 100:
                continue

            rows.append(
                {
                    "filter": label,
                    "trades": len(subset),
                    "target_rate": subset["hit_target"].mean() * 100,
                    "target_rate_lift": subset["hit_target"].mean() * 100 - baseline_target_rate,
                    "avg_return": subset["return_pct"].mean(),
                    "avg_return_lift": subset["return_pct"].mean() - baseline_return,
                    "kept_pct": (len(subset) / len(frame)) * 100,
                }
            )
    return pd.DataFrame(rows)


def evaluate_combos(frame: pd.DataFrame) -> pd.DataFrame:
    masks = {
        "rsi>=80": frame["signal_rsi"] >= 80,
        "rsi<=85": frame["signal_rsi"] <= 85,
        "close_pos>=80": frame["signal_close_position_pct"] >= 80,
        "close_pos>=90": frame["signal_close_position_pct"] >= 90,
        "signal_ret>=20": frame["signal_return_pct"] >= 20,
        "signal_ret>=30": frame["signal_return_pct"] >= 30,
        "entry_gap<=0": frame["entry_gap_pct"] <= 0,
        "entry_gap<=2": frame["entry_gap_pct"] <= 2,
        "stop_dist>=12": frame["stop_distance_pct"] >= 12,
        "stop_dist<=18": frame["stop_distance_pct"] <= 18,
        "swing_age<=15": frame["swing_age_days"] <= 15,
        "first_rsi70": frame["months_above_rsi70"] == 1,
        "roc3>=40": frame["roc3_pct"] >= 40,
        "roc3<=100": frame["roc3_pct"] <= 100,
        "roc6>=75": frame["roc6_pct"] >= 75,
    }
    rows = []
    names = list(masks)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            subset = frame[masks[first] & masks[second]]
            if len(subset) < 100:
                continue
            rows.append(
                {
                    "filter": f"{first} AND {second}",
                    "trades": len(subset),
                    "target_rate": subset["hit_target"].mean() * 100,
                    "avg_return": subset["return_pct"].mean(),
                    "kept_pct": (len(subset) / len(frame)) * 100,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    started = time.perf_counter()
    rows = []
    symbols = discover_symbols()
    for count, symbol in enumerate(symbols, start=1):
        rows.extend(asdict(trade) for trade in build_trades(symbol))
        if count % 250 == 0:
            print(f"progress {count}/{len(symbols)}", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv("target_100_characteristics_trades.csv", index=False)
    print(f"symbols={len(symbols)} trades={len(frame)} elapsed_sec={time.perf_counter() - started:.1f}")
    print(
        f"target_pct={TARGET_PCT} target_hits={int(frame['hit_target'].sum())} "
        f"target_rate={frame['hit_target'].mean() * 100:.2f} avg_return={frame['return_pct'].mean():.2f}"
    )

    print("\nEXIT REASONS")
    print(frame["exit_reason"].value_counts().to_string())
    summarize_groups(frame)

    single = evaluate_filters(frame).sort_values(["target_rate", "avg_return"], ascending=False)
    single.to_csv("target_100_single_filters.csv", index=False)
    print("\nTOP SINGLE FILTERS BY TARGET RATE")
    print(single.head(35).to_string(index=False, formatters={
        "target_rate": "{:.2f}".format,
        "target_rate_lift": "{:.2f}".format,
        "avg_return": "{:.2f}".format,
        "avg_return_lift": "{:.2f}".format,
        "kept_pct": "{:.2f}".format,
    }))

    combo = evaluate_combos(frame).sort_values(["target_rate", "avg_return"], ascending=False)
    combo.to_csv("target_100_combo_filters.csv", index=False)
    print("\nTOP COMBO FILTERS BY TARGET RATE")
    print(combo.head(35).to_string(index=False, formatters={
        "target_rate": "{:.2f}".format,
        "avg_return": "{:.2f}".format,
        "kept_pct": "{:.2f}".format,
    }))

    balanced = single[(single["kept_pct"] >= 30) & (single["avg_return"] > frame["return_pct"].mean())]
    balanced = balanced.sort_values(["target_rate_lift", "avg_return_lift"], ascending=False)
    print("\nBALANCED SINGLE FILTERS, KEEPING >=30% TRADES")
    print(balanced.head(20).to_string(index=False, formatters={
        "target_rate": "{:.2f}".format,
        "target_rate_lift": "{:.2f}".format,
        "avg_return": "{:.2f}".format,
        "avg_return_lift": "{:.2f}".format,
        "kept_pct": "{:.2f}".format,
    }))


if __name__ == "__main__":
    main()
