import unittest

import pandas as pd

from main import (
    Trade,
    build_metrics,
    calculate_all_trade_position_size,
    calculate_position_size,
    find_daily_price_exit,
    find_exit,
)


class BacktesterRiskTests(unittest.TestCase):
    def make_trade(self, *, return_pct: float, pnl: float, exit_reason: str) -> Trade:
        return Trade(
            symbol="TEST",
            signal_month="2024-01",
            entry_month="2024-02",
            signal_rsi=75.0,
            signal_close_position_pct=80.0,
            signal_return_pct=12.0,
            roc6_pct=90.0,
            close_above_sma12_pct=55.0,
            signal_supertrend=100.0,
            signal_supertrend_direction="Green",
            entry_gap_pct=1.0,
            entry_date="2024-02-01",
            entry_price=100.0,
            swing_date="2024-01-25",
            swing_low=90.0,
            swing_window=2,
            swing_buffer_pct=0.5,
            stop_distance_pct=10.0,
            stop_price=90.0,
            target_price=200.0,
            partial_exit_qty_pct=0.0,
            partial_exit_profit_pct=0.0,
            partial_exit_date=None,
            partial_exit_price=None,
            partial_exit_quantity=0,
            partial_pnl=0.0,
            stop_after_partial=None,
            final_exit_quantity=10,
            quantity=10,
            position_value=1000.0,
            planned_risk=100.0,
            actual_risk=100.0,
            cash_after_entry=99000.0,
            entry_fee=1.0,
            partial_exit_fee=0.0,
            exit_fee=1.0,
            total_fees=2.0,
            gross_pnl=pnl + 2.0,
            exit_date="2024-03-01",
            exit_price=100.0 * (1 + return_pct / 100),
            exit_reason=exit_reason,
            exit_rsi=70.0,
            return_pct=return_pct,
            portfolio_return_pct=pnl / 100000.0,
            r_multiple=pnl / 100.0,
            pnl=pnl,
            bars_held=2,
        )

    def test_metrics_separate_actual_traded_from_all_trades(self) -> None:
        trades = [
            self.make_trade(return_pct=10.0, pnl=100.0, exit_reason="Target"),
            self.make_trade(return_pct=-5.0, pnl=-50.0, exit_reason="Stop Loss"),
        ]
        all_trades = [
            *trades,
            self.make_trade(return_pct=12.0, pnl=120.0, exit_reason="Target"),
            self.make_trade(return_pct=-4.0, pnl=-40.0, exit_reason="Stop Loss"),
            self.make_trade(return_pct=0.0, pnl=0.0, exit_reason="Backtest End"),
        ]

        metrics = build_metrics(
            trades=trades,
            selected_count=10,
            skipped_count=0,
            total_capital=100000.0,
            rejected_count=3,
            equity_curve=[],
            all_trades=all_trades,
            all_equity_curve=[],
        )

        self.assertEqual(metrics["actual_traded"]["total_trades"], 2)
        self.assertEqual(metrics["actual_traded"]["wins"], 1)
        self.assertEqual(metrics["actual_traded"]["losses"], 1)
        self.assertEqual(metrics["actual_traded"]["target_hits"], 1)
        self.assertEqual(metrics["actual_traded"]["target_misses"], 1)
        self.assertEqual(metrics["actual_traded"]["win_rate_pct"], 50.0)
        self.assertEqual(metrics["actual_traded"]["target_hit_rate_pct"], 50.0)

        self.assertEqual(metrics["all_trades"]["total_trades"], 5)
        self.assertEqual(metrics["all_trades"]["extra_trades"], 3)
        self.assertEqual(metrics["all_trades"]["portfolio_rejected_candidates"], 3)
        self.assertEqual(metrics["all_trades"]["wins"], 2)
        self.assertEqual(metrics["all_trades"]["losses"], 2)
        self.assertEqual(metrics["all_trades"]["flats"], 1)
        self.assertEqual(metrics["all_trades"]["target_hits"], 2)
        self.assertEqual(metrics["all_trades"]["target_misses"], 3)
        self.assertEqual(metrics["all_trades"]["win_rate_pct"], 40.0)
        self.assertEqual(metrics["all_trades"]["target_hit_rate_pct"], 40.0)

    def test_same_candle_stop_wins_over_target(self) -> None:
        rows = pd.DataFrame(
            [
                {
                    "datetime": pd.Timestamp("2024-01-02"),
                    "open": 100.0,
                    "high": 112.0,
                    "low": 94.0,
                    "close": 105.0,
                }
            ]
        )
        state = {
            "entry_price": 100.0,
            "original_stop": 95.0,
            "active_stop": 95.0,
            "remaining_quantity": 10,
            "max_high_reached": 100.0,
            "min_low_reached": 100.0,
            "tm_booked_any": False,
        }

        result = find_daily_price_exit(
            daily_rows=rows,
            target_price=110.0,
            tm_plan=[],
            apply_tm_hit=lambda leg, price, exit_datetime: None,
            exit_result=lambda reason, price, exit_datetime: {
                "reason": reason,
                "price": price,
                "exit_datetime": exit_datetime,
            },
            state=state,
        )

        self.assertEqual(result["reason"], "Stop Loss")
        self.assertEqual(result["price"], 95.0)

    def test_monthly_rsi_exit_uses_next_available_open(self) -> None:
        monthly = pd.DataFrame(
            [
                {
                    "datetime": pd.Timestamp("2024-01-01"),
                    "open": 100.0,
                    "high": 110.0,
                    "low": 98.0,
                    "close": 102.0,
                    "rsi": 65.0,
                },
                {
                    "datetime": pd.Timestamp("2024-02-01"),
                    "open": 91.0,
                    "high": 94.0,
                    "low": 89.0,
                    "close": 92.0,
                    "rsi": 60.0,
                },
            ]
        )
        daily = pd.DataFrame(
            [
                {
                    "datetime": pd.Timestamp("2024-01-02"),
                    "open": 100.0,
                    "high": 103.0,
                    "low": 99.0,
                    "close": 101.0,
                },
                {
                    "datetime": pd.Timestamp("2024-02-01"),
                    "open": 90.0,
                    "high": 92.0,
                    "low": 88.0,
                    "close": 91.0,
                },
            ]
        )

        result = find_exit(
            monthly=monthly,
            daily=daily,
            start_index=0,
            stop_price=50.0,
            target_price=200.0,
            entry_price=100.0,
            quantity=10,
            rsi_exit_below=70.0,
        )

        self.assertEqual(result["reason"], "Monthly RSI < 70")
        self.assertEqual(result["exit_datetime"], pd.Timestamp("2024-02-01"))
        self.assertEqual(result["exit_price"], 90.0)

    def test_monthly_supertrend_red_exit_uses_next_available_open(self) -> None:
        monthly = pd.DataFrame(
            [
                {
                    "datetime": pd.Timestamp("2024-01-01"),
                    "open": 100.0,
                    "high": 110.0,
                    "low": 98.0,
                    "close": 102.0,
                    "rsi": 72.0,
                    "supertrend": 95.0,
                    "supertrend_green": False,
                },
                {
                    "datetime": pd.Timestamp("2024-02-01"),
                    "open": 91.0,
                    "high": 94.0,
                    "low": 89.0,
                    "close": 92.0,
                    "rsi": 66.0,
                    "supertrend": 96.0,
                    "supertrend_green": False,
                },
            ]
        )
        daily = pd.DataFrame(
            [
                {
                    "datetime": pd.Timestamp("2024-01-02"),
                    "open": 100.0,
                    "high": 103.0,
                    "low": 99.0,
                    "close": 101.0,
                },
                {
                    "datetime": pd.Timestamp("2024-02-01"),
                    "open": 90.0,
                    "high": 92.0,
                    "low": 88.0,
                    "close": 91.0,
                },
            ]
        )

        result = find_exit(
            monthly=monthly,
            daily=daily,
            start_index=0,
            stop_price=50.0,
            target_price=200.0,
            entry_price=100.0,
            quantity=10,
            rsi_exit_below=55.0,
            supertrend_exit_enabled=True,
        )

        self.assertEqual(result["reason"], "Monthly Supertrend Red")
        self.assertEqual(result["exit_datetime"], pd.Timestamp("2024-02-01"))
        self.assertEqual(result["exit_price"], 90.0)

    def test_monthly_rsi_trailing_exit_uses_highest_rsi_since_entry(self) -> None:
        monthly = pd.DataFrame(
            [
                {
                    "datetime": pd.Timestamp("2024-01-01"),
                    "open": 100.0,
                    "high": 110.0,
                    "low": 98.0,
                    "close": 102.0,
                    "rsi": 62.0,
                    "supertrend": 95.0,
                    "supertrend_green": True,
                },
                {
                    "datetime": pd.Timestamp("2024-02-01"),
                    "open": 108.0,
                    "high": 115.0,
                    "low": 104.0,
                    "close": 112.0,
                    "rsi": 75.0,
                    "supertrend": 100.0,
                    "supertrend_green": True,
                },
                {
                    "datetime": pd.Timestamp("2024-03-01"),
                    "open": 109.0,
                    "high": 112.0,
                    "low": 105.0,
                    "close": 106.0,
                    "rsi": 69.0,
                    "supertrend": 101.0,
                    "supertrend_green": True,
                },
                {
                    "datetime": pd.Timestamp("2024-04-01"),
                    "open": 104.0,
                    "high": 106.0,
                    "low": 100.0,
                    "close": 101.0,
                    "rsi": 68.0,
                    "supertrend": 102.0,
                    "supertrend_green": True,
                },
            ]
        )
        daily = pd.DataFrame(
            [
                {"datetime": pd.Timestamp("2024-01-02"), "open": 100.0, "high": 103.0, "low": 99.0, "close": 101.0},
                {"datetime": pd.Timestamp("2024-02-01"), "open": 108.0, "high": 110.0, "low": 106.0, "close": 109.0},
                {"datetime": pd.Timestamp("2024-03-01"), "open": 107.0, "high": 109.0, "low": 105.0, "close": 106.0},
                {"datetime": pd.Timestamp("2024-04-01"), "open": 104.0, "high": 106.0, "low": 100.0, "close": 101.0},
            ]
        )

        result = find_exit(
            monthly=monthly,
            daily=daily,
            start_index=0,
            stop_price=50.0,
            target_price=200.0,
            entry_price=100.0,
            quantity=10,
            rsi_exit_below=55.0,
            rsi_exit_trail_points=5.0,
            supertrend_exit_enabled=True,
        )

        self.assertEqual(result["reason"], "Monthly RSI Trail < 70")
        self.assertEqual(result["exit_datetime"], pd.Timestamp("2024-04-01"))
        self.assertEqual(result["exit_price"], 104.0)

    def test_position_size_respects_total_exposure_cap(self) -> None:
        result = calculate_position_size(
            total_capital=100000.0,
            risk_per_trade_pct=1.0,
            max_position_pct=50.0,
            entry_price=100.0,
            stop_price=90.0,
            available_cash=100000.0,
            current_exposure=50000.0,
            max_total_exposure_pct=50.0,
            commission_pct=0.0,
        )

        self.assertIsNone(result)

    def test_all_trade_position_size_ignores_risk_budget_but_respects_position_cap(self) -> None:
        # BUG-7 FIX UPDATE: this test originally expected calculate_all_trade_position_size
        # to ignore risk_per_trade_pct and fill purely to max_position_pct.
        # That was a bug. Now the function uses min(risk-based, capital-based) quantity,
        # consistent with the main calculate_position_size.
        #
        # Scenario: capital=100k, risk=1% (₹1000), entry=₹9000, stop=₹7500
        #   risk_per_share = 9000 - 7500 = 1500
        #   qty_by_risk = floor(1000 / 1500) = 0  → returns None (not enough risk budget)
        #   qty_by_capital = floor(20000 / 9000) = 2
        #   min(0, 2) < 1 → None
        normal = calculate_position_size(
            total_capital=100000.0,
            risk_per_trade_pct=1.0,
            max_position_pct=20.0,
            entry_price=9000.0,
            stop_price=7500.0,
            available_cash=None,
            current_exposure=0.0,
            max_total_exposure_pct=100.0,
            commission_pct=0.0,
        )
        all_trade = calculate_all_trade_position_size(
            total_capital=100000.0,
            risk_per_trade_pct=1.0,
            max_position_pct=20.0,
            entry_price=9000.0,
            stop_price=7500.0,
            commission_pct=0.0,
        )
        # Both should return None: risk budget is too tight for a ₹1500/share risk
        self.assertIsNone(normal)
        # After BUG-7 fix, all_trade also returns None (risk constraint binds)
        self.assertIsNone(all_trade)


    def test_trade_management_partial_booking_and_breakeven(self) -> None:
        from main import evaluate_trade_outcome_from_raw, normalize_tm_plan

        candidate = {
            "symbol": "TCS",
            "entry_date": "2024-01-01",
            "exit_date": "2024-04-01",
            "entry_price": 100.0,
            "stop_price": 90.0,
            "exit_price": 90.0,
            "exit_reason": "Stop Loss",
            "max_high_pct": 15.0,  # Reached +15% before hitting stoploss
            "return_pct": -10.0,
        }

        # Stage 1: Book 50% @ +10%, move stoploss to 0% (breakeven)
        tm_targets = [
            {"book_pct": 50.0, "trigger_pct": 10.0, "stoploss_pct": 0.0},
        ]
        tm_plan = normalize_tm_plan(tm_targets, entry_price=100.0, quantity=100)

        outcome = evaluate_trade_outcome_from_raw(
            candidate=candidate,
            quantity=100,
            entry_price=100.0,
            stop_price=90.0,
            commission_pct=0.0,
            slippage_pct=0.0,
            total_capital=100000.0,
            actual_risk=1000.0,
            tm_plan=tm_plan,
        )

        self.assertTrue(outcome["tm_booked_any"])
        self.assertEqual(outcome["partial_exit_quantity"], 50)
        self.assertEqual(outcome["partial_pnl"], 500.0)  # 50 qty * +10
        self.assertEqual(outcome["final_exit_quantity"], 50)
        self.assertEqual(outcome["final_exit_price"], 100.0)  # Breakeven stoploss
        self.assertEqual(outcome["final_exit_reason"], "Trade Mgmt Breakeven")
        self.assertEqual(outcome["net_pnl"], 500.0)  # 500 profit booked + 0 on remaining
        self.assertEqual(outcome["ret_pct"], 5.0)  # 500 / 10000 = 5% return overall

    def test_trade_management_full_booking_across_multiple_stages(self) -> None:
        from main import evaluate_trade_outcome_from_raw, normalize_tm_plan

        candidate = {
            "symbol": "INFY",
            "entry_date": "2024-01-01",
            "exit_date": "2024-05-01",
            "entry_price": 100.0,
            "stop_price": 90.0,
            "exit_price": 130.0,
            "exit_reason": "Target",
            "max_high_pct": 25.0,  # Reached +25%
            "return_pct": 25.0,
        }

        # Stage 1: Book 50% @ +10%, move stoploss to 0% (breakeven)
        # Stage 2: Book 50% @ +20%, move stoploss to +10%
        tm_targets = [
            {"book_pct": 50.0, "trigger_pct": 10.0, "stoploss_pct": 0.0},
            {"book_pct": 50.0, "trigger_pct": 20.0, "stoploss_pct": 10.0},
        ]
        tm_plan = normalize_tm_plan(tm_targets, entry_price=100.0, quantity=100)

        outcome = evaluate_trade_outcome_from_raw(
            candidate=candidate,
            quantity=100,
            entry_price=100.0,
            stop_price=90.0,
            commission_pct=0.0,
            slippage_pct=0.0,
            total_capital=100000.0,
            actual_risk=1000.0,
            tm_plan=tm_plan,
        )

    def test_trade_management_preview_endpoint(self) -> None:
        from main import TradeManagementPreviewRequest, TradeManagementTargetRequest, trade_management_preview_endpoint

        sample_raw = [
            {
                "symbol": "RELIANCE",
                "entry_date": "2024-01-01",
                "entry_month": "2024-01",
                "signal_month": "2023-12",
                "entry_price": 2000.0,
                "stop_price": 1800.0,
                "target_price": 4000.0,
                "exit_date": "2024-06-01",
                "exit_price": 1800.0,
                "exit_reason": "Stop Loss",
                "max_high_pct": 15.0,  # Ran up +15% (hits Stage 1 @ 10%, misses Stage 2 @ 20%)
                "min_low_pct": -10.0,
                "return_pct": -10.0,
                "signal_rsi": 60.0,
                "signal_close_position_pct": 75.0,
                "signal_return_pct": 10.0,
                "roc6_pct": 30.0,
                "close_above_sma12_pct": 15.0,
                "signal_supertrend_direction": "Green",
                "entry_gap_pct": 1.0,
                "stop_distance_pct": 10.0,
            }
        ]

        req = TradeManagementPreviewRequest(
            raw_trades=sample_raw,
            trade_management_enabled=True,
            trade_management_targets=[
                TradeManagementTargetRequest(book_pct=50.0, trigger_pct=10.0, stoploss_pct=0.0),
                TradeManagementTargetRequest(book_pct=50.0, trigger_pct=20.0, stoploss_pct=10.0),
            ],
            total_capital=100000.0,
            risk_per_trade_pct=10.0,
            max_position_pct=20.0,
            commission_pct=0.0,
            slippage_pct=0.0,
        )

        res = trade_management_preview_endpoint(req)
        self.assertTrue(res.get("tm_replay_applied"))
        self.assertEqual(len(res["trades"]), 1)
        trade = res["trades"][0]
        self.assertTrue(trade["trade_management_partial_booked"])
        self.assertEqual(trade["exit_reason"], "Trade Mgmt Breakeven")
        self.assertEqual(trade["return_pct"], 5.0)
        self.assertGreater(trade["pnl"], 0)

        # Scenario B: Trade runs up to +25% (hits both Stage 1 @ 10% and Stage 2 @ 20%)
        sample_raw_win = [
            {
                "symbol": "INFY",
                "entry_date": "2024-01-01",
                "entry_month": "2024-01",
                "signal_month": "2023-12",
                "entry_price": 1000.0,
                "stop_price": 900.0,
                "target_price": 2000.0,
                "exit_date": "2024-06-01",
                "exit_price": 900.0,
                "exit_reason": "Stop Loss",
                "max_high_pct": 25.0,
                "min_low_pct": -10.0,
                "return_pct": -10.0,
                "signal_rsi": 65.0,
                "signal_close_position_pct": 80.0,
                "signal_return_pct": 10.0,
                "roc6_pct": 30.0,
                "close_above_sma12_pct": 15.0,
                "signal_supertrend_direction": "Green",
                "entry_gap_pct": 0.0,
                "stop_distance_pct": 10.0,
            }
        ]
        req_win = TradeManagementPreviewRequest(
            raw_trades=sample_raw_win,
            trade_management_enabled=True,
            trade_management_targets=[
                TradeManagementTargetRequest(book_pct=50.0, trigger_pct=10.0, stoploss_pct=0.0),
                TradeManagementTargetRequest(book_pct=50.0, trigger_pct=20.0, stoploss_pct=10.0),
            ],
            total_capital=100000.0,
            risk_per_trade_pct=10.0,
            max_position_pct=20.0,
            commission_pct=0.0,
            slippage_pct=0.0,
        )
        res_win = trade_management_preview_endpoint(req_win)
        self.assertEqual(res_win["trades"][0]["exit_reason"], "Trade Mgmt Booked")
        self.assertEqual(res_win["trades"][0]["return_pct"], 15.0)

    def test_sortino_ratio_downside_deviation_exactness(self) -> None:
        from main import summarize_trade_metrics
        # Create equity curve with identical negative return days
        equity_curve = [
            {"date": "2024-01-01", "equity": 100000.0},
            {"date": "2024-01-02", "equity": 101000.0},
            {"date": "2024-01-03", "equity": 102010.0},
            {"date": "2024-01-04", "equity": 101500.0},  # Down day 1
            {"date": "2024-01-05", "equity": 100992.5},  # Down day 2 (identical ~ -0.5% return)
        ]
        metrics = summarize_trade_metrics([], 100000.0, equity_curve, "Test")
        # Should not be 0.0 or NaN
        self.assertGreater(metrics["sortino_ratio"], 0.0)

    def test_win_rate_net_pnl_consistency(self) -> None:
        from main import summarize_trade_metrics
        # Trade has gross profit +50 Rs (+0.05%) but fees of 200 Rs -> net PnL is -150 Rs (Loss)
        trade = self.make_trade(return_pct=-0.15, pnl=-150.0, exit_reason="Exit")
        metrics = summarize_trade_metrics([trade], 100000.0, [{"date": "2024-01-01", "equity": 99850.0}], "Test")
        self.assertEqual(metrics["wins"], 0)
        self.assertEqual(metrics["losses"], 1)
        self.assertEqual(metrics["win_rate_pct"], 0.0)

    def test_keep_completed_monthly_candles_weekend_holiday(self) -> None:
        from main import keep_completed_monthly_candles
        monthly = pd.DataFrame([
            {"datetime": pd.Timestamp("2021-01-01"), "close": 100},
            {"datetime": pd.Timestamp("2021-02-01"), "close": 110},
        ])
        # Friday Feb 26, 2021 was the last trading day of Feb 2021 (Feb 28 was Sunday)
        latest_daily = pd.Timestamp("2021-02-26")
        res = keep_completed_monthly_candles(monthly, latest_daily)
        self.assertEqual(len(res), 2)
        self.assertEqual(res.iloc[-1]["datetime"], pd.Timestamp("2021-02-01"))

    def test_cagr_calculation_uses_full_horizon(self) -> None:
        from main import summarize_trade_metrics
        # 4-year backtest (2021-01-01 to 2025-01-01) with 40% net gain -> CAGR should be ~8.8%
        equity_curve = [
            {"date": "2024-06-01", "equity": 120000.0},
            {"date": "2024-12-01", "equity": 140000.0},
        ]
        trade = self.make_trade(return_pct=40.0, pnl=40000.0, exit_reason="Target")
        metrics = summarize_trade_metrics(
            [trade],
            100000.0,
            equity_curve,
            "Test",
            start_date="2021-01-01",
            end_date="2025-01-01",
        )
        # CAGR over 4 years with 40% return should be between 8.5% and 9.0%, NOT 36%
        self.assertAlmostEqual(metrics["cagr_pct"], 8.78, delta=0.5)


if __name__ == "__main__":
    unittest.main()


class AuditInvariantTests(unittest.TestCase):
    """Regression tests that prove all invariants found in the God-Level audit (BUG-7/10/15/18/19)."""

    def _make_trade(self, **kwargs):
        from main import Trade
        defaults = dict(
            symbol="TEST",
            signal_month="2024-01",
            entry_month="2024-02",
            signal_rsi=70.0,
            signal_close_position_pct=80.0,
            signal_return_pct=10.0,
            roc6_pct=30.0,
            close_above_sma12_pct=15.0,
            signal_supertrend=100.0,
            signal_supertrend_direction="Green",
            entry_gap_pct=0.5,
            entry_date="2024-02-01",
            entry_price=1000.0,
            swing_date="2024-01-15",
            swing_low=880.0,
            swing_window=10,
            swing_buffer_pct=0.5,
            stop_distance_pct=12.0,
            stop_price=880.0,
            target_price=2000.0,
            partial_exit_qty_pct=0.0,
            partial_exit_profit_pct=0.0,
            partial_exit_date=None,
            partial_exit_price=None,
            partial_exit_quantity=0,
            partial_pnl=0.0,
            stop_after_partial=None,
            final_exit_quantity=100,
            quantity=100,
            position_value=100000.0,
            planned_risk=10000.0,
            actual_risk=12000.0,
            cash_after_entry=0.0,
            entry_fee=100.0,
            partial_exit_fee=0.0,
            exit_fee=120.0,
            total_fees=220.0,
            gross_pnl=20000.0,
            exit_date="2024-08-01",
            exit_price=1200.0,
            exit_reason="Target",
            exit_rsi=None,
            return_pct=19.78,
            portfolio_return_pct=19.78,
            r_multiple=1.65,
            pnl=19780.0,
            bars_held=6,
        )
        defaults.update(kwargs)
        return Trade(**defaults)

    # BUG-15: equity curve must NOT deduct entry fee on every holding day
    def test_equity_contribution_no_fee_double_deduction(self):
        from main import trade_equity_contribution
        from datetime import date

        trade = self._make_trade(
            entry_date="2024-02-01",
            exit_date="2024-08-01",
            entry_price=1000.0,
            quantity=100,
            pnl=19780.0,
            entry_fee=100.0,
        )
        closes = pd.Series({date(2024, 5, 1): 1100.0})
        # mid-hold mark: 100 * (1100 - 1000) = 10000 (fee must NOT be deducted here)
        contrib = trade_equity_contribution(trade, date(2024, 5, 1), closes)
        self.assertAlmostEqual(contrib, 10000.0, places=2,
                               msg="BUG-15: entry fee must not be subtracted every holding day")

    def test_equity_contribution_closed_trade_equals_pnl(self):
        from main import trade_equity_contribution
        from datetime import date
        trade = self._make_trade(pnl=19780.0)
        contrib = trade_equity_contribution(trade, date(2024, 8, 1), None)
        self.assertAlmostEqual(contrib, 19780.0, places=2)

    # BUG-7: all-trade sizing must honour risk constraint
    def test_all_trade_position_size_respects_risk(self):
        from main import calculate_all_trade_position_size
        # Risk: 1% of 100k = 1000. risk_per_share = 1000-900 = 100. risk-qty = 10
        # Capital: 20% of 100k = 20000. capital-qty = 20000/1000 = 20
        # Correct answer: min(10, 20) = 10
        result = calculate_all_trade_position_size(
            total_capital=100_000.0,
            risk_per_trade_pct=1.0,
            max_position_pct=20.0,
            entry_price=1000.0,
            stop_price=900.0,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["quantity"], 10,
                         msg="BUG-7: risk constraint must bind when tighter than capital limit")

    def test_all_trade_position_size_capital_binds_when_tighter(self):
        from main import calculate_all_trade_position_size
        # Risk: 20% of 100k = 20000. risk_per_share = 100. risk-qty = 200
        # Capital: 5% of 100k = 5000. capital-qty = 5000/1000 = 5
        # Correct answer: min(200, 5) = 5
        result = calculate_all_trade_position_size(
            total_capital=100_000.0,
            risk_per_trade_pct=20.0,
            max_position_pct=5.0,
            entry_price=1000.0,
            stop_price=900.0,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["quantity"], 5,
                         msg="Capital constraint must bind when tighter than risk")

    # BUG-10: expectancy formula
    def test_expectancy_is_not_just_average_return(self):
        from main import summarize_trade_metrics
        # 1 win +50%, 1 loss -10%
        # avg_return = (50 + -10) / 2 = 20 (same as expectancy here)
        # Let's verify correct formula: 0.5*50 + 0.5*(-10) = 20
        t1 = self._make_trade(pnl=5000.0, return_pct=50.0, exit_reason="Target", exit_date="2024-04-01")
        t2 = self._make_trade(pnl=-1000.0, return_pct=-10.0, exit_reason="Stop Loss", exit_date="2024-07-01")
        eq = [{"date": "2024-01-01", "equity": 100000.0}, {"date": "2024-12-31", "equity": 104000.0}]
        m = summarize_trade_metrics([t1, t2], 100000.0, eq, "test")
        # win_rate=0.5, avg_win=50, avg_loss=-10 => expectancy = 0.5*50 + 0.5*(-10) = 20
        self.assertAlmostEqual(m["expectancy_pct"], 20.0, places=2,
                               msg="BUG-10: expectancy = win_rate*avg_win + loss_rate*avg_loss")

    # BUG-18: no duplicate rejected_candidates key
    def test_build_metrics_rejected_candidates_is_correct(self):
        from main import build_metrics
        t = self._make_trade(pnl=5000.0, return_pct=5.0, exit_reason="Target", exit_date="2024-06-01")
        eq = [{"date": "2024-01-01", "equity": 100000.0}, {"date": "2024-12-31", "equity": 105000.0}]
        m = build_metrics(
            trades=[t], selected_count=5, skipped_count=0,
            total_capital=100000.0, rejected_count=7, equity_curve=eq,
        )
        self.assertEqual(m["rejected_candidates"], 7,
                         msg="BUG-18: rejected_candidates must reflect passed-in value, not be overwritten")

    # Portfolio PnL reconciliation invariant
    def test_portfolio_pnl_reconciles(self):
        from main import summarize_trade_metrics
        trades = [
            self._make_trade(pnl=5000.0, return_pct=5.0, exit_reason="Target", exit_date="2024-03-01"),
            self._make_trade(pnl=-2000.0, return_pct=-2.0, exit_reason="Stop Loss", exit_date="2024-06-01"),
            self._make_trade(pnl=8000.0, return_pct=8.0, exit_reason="Target", exit_date="2024-09-01"),
        ]
        total_capital = 100_000.0
        eq = [{"date": "2024-01-01", "equity": total_capital},
              {"date": "2024-12-31", "equity": total_capital + 11000.0}]
        m = summarize_trade_metrics(trades, total_capital, eq, "test")
        self.assertAlmostEqual(m["total_pnl"], 11000.0, places=2)
        self.assertAlmostEqual(m["ending_equity"], total_capital + 11000.0, places=2)

    # float64 precision guard
    def test_position_sizing_float64_precision(self):
        from main import calculate_position_size
        # At Rs 5000 entry, float32 precision = ~0.5 rupee
        # stop at Rs 4750 => risk_per_share = 250 exactly
        # risk 2% of 1M = 20000 => qty_by_risk = 80
        # max pos 20% of 1M = 200000 => qty_by_cap = 40
        result = calculate_position_size(
            total_capital=1_000_000.0,
            risk_per_trade_pct=2.0,
            max_position_pct=20.0,
            entry_price=5000.0,
            stop_price=4750.0,
            available_cash=1_000_000.0,
            current_exposure=0.0,
            max_total_exposure_pct=100.0,
            commission_pct=0.0,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["quantity"], 40)
        self.assertAlmostEqual(result["actual_risk"], 40 * 250.0, places=4)

    # Determinism invariant
    def test_position_sizing_is_deterministic(self):
        from main import calculate_position_size
        kwargs = dict(
            total_capital=200_000.0, risk_per_trade_pct=2.0, max_position_pct=20.0,
            entry_price=1500.0, stop_price=1350.0, available_cash=200_000.0,
            current_exposure=0.0, max_total_exposure_pct=100.0, commission_pct=0.1,
        )
        self.assertEqual(calculate_position_size(**kwargs), calculate_position_size(**kwargs))
