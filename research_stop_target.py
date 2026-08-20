from __future__ import annotations

import time

from research_variants import (
    Variant,
    prepare_monthly,
    run_custom_variant,
    summarize,
)
from main import RSI_PERIOD, discover_symbols, load_ohlcv


def main() -> None:
    started = time.perf_counter()
    variants = [
        Variant("sl8_t20", stop=8, target=20),
        Variant("sl10_t20_baseline", stop=10, target=20),
        Variant("sl12_t20", stop=12, target=20),
        Variant("sl15_t20", stop=15, target=20),
        Variant("sl20_t20", stop=20, target=20),
        Variant("sl8_t15", stop=8, target=15),
        Variant("sl10_t15", stop=10, target=15),
        Variant("sl12_t15", stop=12, target=15),
        Variant("sl15_t15", stop=15, target=15),
        Variant("sl8_t12", stop=8, target=12),
        Variant("sl10_t12", stop=10, target=12),
        Variant("sl12_t12", stop=12, target=12),
        Variant("sl8_t10", stop=8, target=10),
        Variant("sl10_t10", stop=10, target=10),
        Variant("sl12_t10", stop=12, target=10),
    ]

    symbols = discover_symbols()
    results = {variant.name: [] for variant in variants}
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
