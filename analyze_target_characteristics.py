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
    discover_symbols,
    find_exit,
    find_last_confirmed_swing_low,
    keep_completed_monthly_candles,
    latest_file_datetime,
    load_ohlcv,
)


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
    signal_return_pct: float
    signal_body_pct: float
    signal_range_pct: float
    signal_close_position: float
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
    avg_daily_turnover_20d: float
    entry_price: float


def safe_pct(numerator: float, denominator: float) -> float:
    if denominator == 0 or not math.isfinite(denominator):
        return np.nan
    return (numerator / denominator) * 100


def finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except Exception:
        return False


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


def avg_turnover_before(daily: pd.DataFrame, before_datetime: pd.Timestamp, days: int = 20) -> float:
    prior = daily[daily["datetime"] < before_datetime].tail(days)
    if prior.empty:
        return np.nan
    return float((prior["close"] * prior.get("volume", 0)).mean()) if "volume" in prior else np.nan


def load_daily_with_volume(symbol: str) -> pd.DataFrame:
    path = load_ohlcv(symbol, "daily")
    return path


def build_feature_trades(
    symbol: str,
    swing_window: int = 2,
    swing_buffer_pct: float = 0.5,
    target_pct: float = 20.0,
) -> list[FeatureTrade]:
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

        entry_index = index + 1
        entry = monthly.iloc[entry_index]
        entry_price = float(entry["open"])
        if entry_price <= 0 or not math.isfinite(entry_price):
            index += 1
            continue

        swing = find_last_confirmed_swing_low(daily, entry["datetime"], swing_window)
        if swing is None:
            index += 1
            continue

        swing_low = float(swing["low"])
        stop_price = swing_low * (1 - swing_buffer_pct / 100)
        if stop_price <= 0 or stop_price >= entry_price:
            index += 1
            continue

        target_price = entry_price * (1 + target_pct / 100)
        exit_info = find_exit(
            monthly=monthly,
            daily=daily,
            start_index=entry_index,
            stop_price=stop_price,
            target_price=target_price,
        )

        exit_price = float(exit_info["exit_price"])
        return_pct = ((exit_price - entry_price) / entry_price) * 100

        signal_open = float(signal["open"])
        signal_high = float(signal["high"])
        signal_low = float(signal["low"])
        signal_close = float(signal["close"])
        signal_range = signal_high - signal_low
        swing_age_days = int((entry["datetime"] - swing["datetime"]).days)

        trades.append(
            FeatureTrade(
                symbol=symbol,
                signal_month=signal["datetime"].strftime("%Y-%m"),
                entry_date=entry["datetime"].strftime("%Y-%m-%d"),
                exit_reason=exit_info["reason"],
                hit_target=exit_info["reason"] in TARGET_REASONS,
                return_pct=return_pct,
                signal_rsi=float(signal_rsi),
                signal_return_pct=safe_pct(signal_close - signal_open, signal_open),
                signal_body_pct=abs(safe_pct(signal_close - signal_open, signal_open)),
                signal_range_pct=safe_pct(signal_high - signal_low, signal_open),
                signal_close_position=safe_pct(signal_close - signal_low, signal_range),
                entry_gap_pct=safe_pct(entry_price - signal_close, signal_close),
                stop_distance_pct=safe_pct(entry_price - stop_price, entry_price),
                swing_age_days=swing_age_days,
                months_above_rsi70=months_above_rsi70(monthly, index),
                close_above_sma6_pct=safe_pct(signal_close - float(signal["sma6"]), float(signal["sma6"]))
                if finite(signal["sma6"])
                else np.nan,
                close_above_sma12_pct=safe_pct(signal_close - float(signal["sma12"]), float(signal["sma12"]))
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
                avg_daily_turnover_20d=np.nan,
                entry_price=entry_price,
            )
        )

        index = max(index + 1, int(exit_info["exit_index"]))

    return trades


def describe_groups(frame: pd.DataFrame) -> None:
    numeric_columns = [
        "signal_rsi",
        "signal_return_pct",
        "signal_body_pct",
        "signal_range_pct",
        "signal_close_position",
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
    print("\nGROUP MEDIANS")
    print("feature,target_median,non_target_median,target_mean,non_target_mean")
    for column in numeric_columns:
        target = frame.loc[frame["hit_target"], column].dropna()
        other = frame.loc[~frame["hit_target"], column].dropna()
        if target.empty or other.empty:
            continue
        print(
            f"{column},{target.median():.2f},{other.median():.2f},"
            f"{target.mean():.2f},{other.mean():.2f}"
        )


def evaluate_filters(frame: pd.DataFrame) -> pd.DataFrame:
    candidates: list[dict[str, Any]] = []
    feature_specs = [
        ("signal_rsi", ">=", [70, 72, 75, 78, 80, 85]),
        ("signal_rsi", "<=", [75, 80, 85, 90]),
        ("signal_return_pct", ">=", [5, 10, 15, 20, 30, 40]),
        ("signal_close_position", ">=", [50, 60, 70, 80, 90]),
        ("entry_gap_pct", "<=", [0, 2, 5, 8, 10]),
        ("entry_gap_pct", ">=", [-10, -5, 0, 2, 5]),
        ("stop_distance_pct", "<=", [5, 8, 10, 12, 15, 20, 25]),
        ("stop_distance_pct", ">=", [5, 8, 10, 12, 15]),
        ("swing_age_days", "<=", [5, 10, 15, 20, 30, 45]),
        ("months_above_rsi70", "==", [1, 2, 3, 4]),
        ("months_above_rsi70", "<=", [1, 2, 3]),
        ("close_above_sma6_pct", ">=", [0, 5, 10, 15, 20, 30]),
        ("close_above_sma12_pct", ">=", [0, 10, 20, 30, 40, 60]),
        ("roc3_pct", ">=", [0, 10, 20, 30, 50, 75]),
        ("roc3_pct", "<=", [30, 50, 75, 100, 150]),
        ("roc6_pct", ">=", [0, 20, 40, 60, 100, 150]),
        ("prior_month_return_pct", ">=", [-10, 0, 5, 10, 20]),
        ("entry_price", ">=", [20, 50, 100, 200, 500]),
    ]

    baseline_target_rate = frame["hit_target"].mean() * 100
    baseline_return = frame["return_pct"].mean()

    for feature, operator, thresholds in feature_specs:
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

            if len(subset) < 300:
                continue

            candidates.append(
                {
                    "filter": label,
                    "trades": len(subset),
                    "target_rate": subset["hit_target"].mean() * 100,
                    "target_rate_lift": (subset["hit_target"].mean() * 100) - baseline_target_rate,
                    "avg_return": subset["return_pct"].mean(),
                    "avg_return_lift": subset["return_pct"].mean() - baseline_return,
                    "kept_pct": (len(subset) / len(frame)) * 100,
                }
            )

    return pd.DataFrame(candidates)


def evaluate_combo_filters(frame: pd.DataFrame) -> pd.DataFrame:
    filters = {
        "close_pos>=70": frame["signal_close_position"] >= 70,
        "close_pos>=80": frame["signal_close_position"] >= 80,
        "entry_gap<=5": frame["entry_gap_pct"] <= 5,
        "entry_gap<=2": frame["entry_gap_pct"] <= 2,
        "stop_dist<=15": frame["stop_distance_pct"] <= 15,
        "stop_dist<=20": frame["stop_distance_pct"] <= 20,
        "swing_age<=20": frame["swing_age_days"] <= 20,
        "first_rsi70": frame["months_above_rsi70"] == 1,
        "signal_ret>=10": frame["signal_return_pct"] >= 10,
        "roc3<=75": frame["roc3_pct"] <= 75,
        "above_sma6>=5": frame["close_above_sma6_pct"] >= 5,
    }
    rows = []
    names = list(filters)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            subset = frame[filters[first] & filters[second]]
            if len(subset) < 300:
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
    symbols = discover_symbols()
    trades: list[FeatureTrade] = []
    for count, symbol in enumerate(symbols, start=1):
        trades.extend(build_feature_trades(symbol))
        if count % 250 == 0:
            print(f"progress {count}/{len(symbols)}", flush=True)

    rows = [asdict(trade) for trade in trades]
    frame = pd.DataFrame(rows)
    frame.to_csv("target_characteristics_trades.csv", index=False)

    target_rate = frame["hit_target"].mean() * 100
    print(f"symbols={len(symbols)} trades={len(frame)} elapsed_sec={time.perf_counter() - started:.1f}")
    print(
        f"target_hits={int(frame['hit_target'].sum())} target_rate={target_rate:.2f} "
        f"avg_return={frame['return_pct'].mean():.2f}"
    )

    print("\nEXIT REASONS")
    print(frame["exit_reason"].value_counts().to_string())

    describe_groups(frame)

    single = evaluate_filters(frame)
    single = single.sort_values(["target_rate", "avg_return"], ascending=False)
    single.to_csv("target_characteristics_single_filters.csv", index=False)
    print("\nTOP SINGLE FILTERS BY TARGET RATE")
    print(single.head(30).to_string(index=False, formatters={
        "target_rate": "{:.2f}".format,
        "target_rate_lift": "{:.2f}".format,
        "avg_return": "{:.2f}".format,
        "avg_return_lift": "{:.2f}".format,
        "kept_pct": "{:.2f}".format,
    }))

    combo = evaluate_combo_filters(frame)
    combo = combo.sort_values(["target_rate", "avg_return"], ascending=False)
    combo.to_csv("target_characteristics_combo_filters.csv", index=False)
    print("\nTOP COMBO FILTERS BY TARGET RATE")
    print(combo.head(30).to_string(index=False, formatters={
        "target_rate": "{:.2f}".format,
        "avg_return": "{:.2f}".format,
        "kept_pct": "{:.2f}".format,
    }))

    balanced = single[(single["kept_pct"] >= 40) & (single["avg_return"] > frame["return_pct"].mean())]
    balanced = balanced.sort_values(["target_rate_lift", "avg_return_lift"], ascending=False)
    print("\nBALANCED SINGLE FILTERS, KEEPING >=40% TRADES")
    print(balanced.head(15).to_string(index=False, formatters={
        "target_rate": "{:.2f}".format,
        "target_rate_lift": "{:.2f}".format,
        "avg_return": "{:.2f}".format,
        "avg_return_lift": "{:.2f}".format,
        "kept_pct": "{:.2f}".format,
    }))


if __name__ == "__main__":
    main()
