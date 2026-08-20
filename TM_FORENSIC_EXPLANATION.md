# TM Forensic Explanation

## A. Signal comparison
**Are raw signals identical?**
Yes. The `raw_trades.json` pre-computed signal list is shared perfectly between both runs.
* Signal count OFF: 593
* Signal count ON: 593
* Signal differences: 0

## B. Trade-count bridge
The +206 net difference is not a double-counting bug. It is the result of increased portfolio velocity.

```text
  231 TM OFF trades
+ 199 Trades accepted because partial exits and trailing stops freed capital/exposure earlier than normal exits
+  11 Trades accepted specifically due to same-day exposure reuse (Documented Assumption A)
-   4 Trades rejected in TM ON (but accepted in OFF) because the earlier extra trades had already consumed the capital by that date.
= 437 TM ON trades
```

## C. First divergence
**Date:** 2021-05-01
**Symbol:** THERMAX
**TM OFF state:** Rejected (Exposure/Cash full)
**TM ON state:** Accepted
**Exact reason:** By 2021-05-01, the TM ON portfolio had already experienced several TM events (e.g., `NSIL` partial exit on 2021-03-02, `PDMJEPAPER` partial exit on 2021-03-02, `FILATEX` on 2021-03-03). These early exits returned 50% of their cost basis and cash to the portfolio pool long before their final targets/stops were hit, creating the necessary spare capacity to accept `THERMAX`.

## D. Causal examples (The Domino Effect)
1. **TM Event:** `NSIL` enters on 2021-03-01. On 2021-03-02, it hits the +5% TM target.
2. **Exposure/Cash Change:** 50% of the position is sold. The cost-basis exposure is released immediately on 2021-03-02. The cash proceeds are released to the portfolio on 2021-03-03 (T+1).
3. **Open-position change:** `NSIL` remains open but only consumes half the capital.
4. **Position-sizing decision:** As this happens across dozens of trades in March and April, the portfolio consistently operates below the 100% `max_total_exposure` limit.
5. **Trade accepted:** On 2021-05-01, `THERMAX` generates a signal. TM OFF rejects it because its capital is still locked in the original full-size positions. TM ON accepts it because of the recycled capital.
6. **Next downstream divergence:** `THERMAX` then undergoes its own TM events, accelerating the capital recycling even further, causing the trade counts to diverge exponentially.

## E. Unexplained differences
**None.** 
* Zero duplicate keys were found (no symbol was entered twice on the same day).
* Partial exits correctly emit portfolio events and do not append to the `trades` array.
* The length of the accepted trades array precisely matches the unique trade count.

## F. Final verdict
✅ **Trade-count difference is fully explained by current TM rules**

The +206 trade difference is a mathematically sound consequence of TM structurally altering the strategy's capital turnover velocity. By constantly taking 50% off the table at +5% and moving stops to breakeven, TM frees up cash and exposure weeks earlier than TM OFF, allowing the engine to take almost twice as many signals from the queue.
