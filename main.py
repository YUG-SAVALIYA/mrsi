from __future__ import annotations

import csv
import heapq
import io
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import date, datetime, time as datetime_time
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator, model_validator

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

try:
    import talib
    HAS_TALIB = True
except ImportError:
    HAS_TALIB = False


if HAS_NUMBA:
    @njit(fastmath=True)
    def _compute_rma_numba(values: np.ndarray, period: int) -> np.ndarray:
        n = len(values)
        out = np.full(n, np.nan, dtype=np.float64)
        if n < period:
            return out
        first_sum = 0.0
        for i in range(period):
            first_sum += values[i]
        out[period - 1] = first_sum / period
        for i in range(period, n):
            out[i] = (out[i - 1] * (period - 1) + values[i]) / period
        return out

    @njit(fastmath=True)
    def _compute_wilder_rsi_numba(close: np.ndarray, period: int) -> np.ndarray:
        n = len(close)
        rsi = np.full(n, np.nan, dtype=np.float64)
        if n <= period:
            return rsi
        gains = np.zeros(n - 1, dtype=np.float64)
        losses = np.zeros(n - 1, dtype=np.float64)
        for i in range(n - 1):
            diff = close[i + 1] - close[i]
            if diff > 0:
                gains[i] = diff
            elif diff < 0:
                losses[i] = -diff
        avg_gain = 0.0
        avg_loss = 0.0
        for i in range(period):
            avg_gain += gains[i]
            avg_loss += losses[i]
        avg_gain /= period
        avg_loss /= period
        if avg_loss == 0:
            rsi[period] = 100.0 if avg_gain > 0 else 50.0
        else:
            rs = avg_gain / avg_loss
            rsi[period] = 100.0 - (100.0 / (1.0 + rs))
        for pos in range(period + 1, n):
            gain = gains[pos - 1]
            loss = losses[pos - 1]
            avg_gain = ((avg_gain * (period - 1)) + gain) / period
            avg_loss = ((avg_loss * (period - 1)) + loss) / period
            if avg_loss == 0:
                rsi[pos] = 100.0 if avg_gain > 0 else 50.0
            else:
                rs = avg_gain / avg_loss
                rsi[pos] = 100.0 - (100.0 / (1.0 + rs))
        return rsi

    @njit(fastmath=True)
    def _compute_supertrend_numba(
        high: np.ndarray,
        low: np.ndarray,
        close: np.ndarray,
        period: int,
        multiplier: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        n = len(close)
        supertrend = np.full(n, np.nan, dtype=np.float64)
        is_green = np.zeros(n, dtype=np.bool_)
        if n < period:
            return supertrend, is_green

        tr = np.zeros(n, dtype=np.float64)
        tr[0] = high[0] - low[0]
        for i in range(1, n):
            hl = high[i] - low[i]
            hpc = abs(high[i] - close[i - 1])
            lpc = abs(low[i] - close[i - 1])
            m = hl
            if hpc > m:
                m = hpc
            if lpc > m:
                m = lpc
            tr[i] = m

        atr = _compute_rma_numba(tr, period)
        final_upper = np.full(n, np.nan, dtype=np.float64)
        final_lower = np.full(n, np.nan, dtype=np.float64)

        first_valid = -1
        for pos in range(n):
            if pos < period - 1:
                continue
            midpoint = (high[pos] + low[pos]) * 0.5
            basic_upper = midpoint + (multiplier * atr[pos])
            basic_lower = midpoint - (multiplier * atr[pos])

            if first_valid == -1:
                first_valid = pos
                final_upper[pos] = basic_upper
                final_lower[pos] = basic_lower
                is_green[pos] = close[pos] >= midpoint
            else:
                prev_upper = final_upper[pos - 1]
                prev_lower = final_lower[pos - 1]
                prev_close = close[pos - 1]

                if basic_upper < prev_upper or prev_close > prev_upper:
                    final_upper[pos] = basic_upper
                else:
                    final_upper[pos] = prev_upper

                if basic_lower > prev_lower or prev_close < prev_lower:
                    final_lower[pos] = basic_lower
                else:
                    final_lower[pos] = prev_lower

                if close[pos] > final_upper[pos - 1]:
                    is_green[pos] = True
                elif close[pos] < final_lower[pos - 1]:
                    is_green[pos] = False
                else:
                    is_green[pos] = is_green[pos - 1]

            if is_green[pos]:
                supertrend[pos] = final_lower[pos]
            else:
                supertrend[pos] = final_upper[pos]

        return supertrend, is_green

    @njit(fastmath=True)
    def _fast_swing_low_search(lows: np.ndarray, cutoff_idx: int, window: int) -> tuple[int, float]:
        if cutoff_idx < (window * 2) + 1:
            return -1, 0.0
        last_candidate_index = cutoff_idx - window - 1
        for index in range(last_candidate_index, window - 1, -1):
            swing_low = lows[index]
            left_min = lows[index - window]
            for j in range(index - window + 1, index):
                if lows[j] < left_min:
                    left_min = lows[j]
            right_min = lows[index + 1]
            for j in range(index + 2, index + 1 + window):
                if lows[j] < right_min:
                    right_min = lows[j]
            if swing_low <= left_min and swing_low <= right_min:
                return index, swing_low
        return -1, 0.0

    @njit(fastmath=True)
    def _fast_daily_price_slice_numba(
        start_pos: int,
        end_pos: int,
        opens: np.ndarray,
        highs: np.ndarray,
        lows: np.ndarray,
        target_price: float,
        active_stop: float,
        remaining_qty: int,
        max_high: float,
        min_low: float,
        tm_triggers: np.ndarray,
        tm_stops: np.ndarray,
        tm_planned_qtys: np.ndarray,
        tm_hits: np.ndarray,
        entry_price: float,
    ) -> tuple[int, int, float, float, float, float, int, float]:
        # returns: (exit_pos, exit_code, exit_price, active_stop, max_high, min_low, remaining_qty, total_partial_pnl)
        # exit_code: 0: None, 1: Gap SL, 2: Gap Target, 3: SL, 4: Target, 5: TM Booked Open, 6: TM Booked High
        total_pnl = 0.0
        num_legs = len(tm_triggers)

        for pos in range(start_pos, end_pos):
            op = opens[pos]
            hi = highs[pos]
            lo = lows[pos]

            if hi > max_high:
                max_high = hi
            if lo < min_low:
                min_low = lo

            # 1. Gap Stop Loss
            if op <= active_stop:
                return pos, 1, op, active_stop, max_high, min_low, remaining_qty, total_pnl

            # 2. TM triggers at open
            for leg_i in range(num_legs):
                if not tm_hits[leg_i] and op >= tm_triggers[leg_i]:
                    tm_hits[leg_i] = True
                    p_qty = tm_planned_qtys[leg_i]
                    if p_qty > 0 and remaining_qty > 0:
                        closed_qty = min(p_qty, remaining_qty)
                        remaining_qty -= closed_qty
                        total_pnl += closed_qty * (op - entry_price)
                    if tm_stops[leg_i] > active_stop:
                        active_stop = tm_stops[leg_i]
                    if remaining_qty <= 0:
                        return pos, 5, op, active_stop, max_high, min_low, remaining_qty, total_pnl

            # 3. Gap Target
            if op >= target_price:
                return pos, 2, op, active_stop, max_high, min_low, remaining_qty, total_pnl

            # 4. TM triggers during day
            for leg_i in range(num_legs):
                if not tm_hits[leg_i] and hi >= tm_triggers[leg_i]:
                    tm_hits[leg_i] = True
                    p_qty = tm_planned_qtys[leg_i]
                    trig_p = tm_triggers[leg_i]
                    if p_qty > 0 and remaining_qty > 0:
                        closed_qty = min(p_qty, remaining_qty)
                        remaining_qty -= closed_qty
                        total_pnl += closed_qty * (trig_p - entry_price)
                    if tm_stops[leg_i] > active_stop:
                        active_stop = tm_stops[leg_i]
                    if remaining_qty <= 0:
                        return pos, 6, trig_p, active_stop, max_high, min_low, remaining_qty, total_pnl

            # 5. Stop Loss during day
            if lo <= active_stop:
                return pos, 3, active_stop, active_stop, max_high, min_low, remaining_qty, total_pnl

            # 6. Target during day
            if hi >= target_price:
                return pos, 4, target_price, active_stop, max_high, min_low, remaining_qty, total_pnl

        return -1, 0, 0.0, active_stop, max_high, min_low, remaining_qty, total_pnl

    # Pre-warm JIT compiler at import time
    try:
        _d_f = np.zeros(20, dtype=np.float64)
        _d_i = np.zeros(20, dtype=np.int64)
        _d_b = np.zeros(2, dtype=np.bool_)
        _compute_rma_numba(_d_f, 10)
        _compute_wilder_rsi_numba(_d_f, 14)
        _compute_supertrend_numba(_d_f, _d_f, _d_f, 10, 3.0)
        _fast_swing_low_search(_d_f, 10, 2)
        _fast_daily_price_slice_numba(0, 1, _d_f, _d_f, _d_f, 200.0, 90.0, 10, 100.0, 100.0, _d_f[:2], _d_f[:2], _d_i[:2], _d_b, 100.0)
    except Exception:
        pass


DEFAULT_DATA_DIR = r"C:\Users\Yug\Desktop\Data"
DATA_DIR = Path(os.getenv("MARKET_DATA_DIR", DEFAULT_DATA_DIR))
UNIVERSE_CACHE_DIR = Path("universe_cache")
UNIVERSE_URLS = {
    "nifty50": "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
    "nifty100": "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv",
    "nifty200": "https://www.niftyindices.com/IndexConstituent/ind_nifty200list.csv",
    "nifty500": "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
}
UNIVERSE_LABELS = {
    "all": "All symbols",
    "custom": "Custom symbols",
    "nifty50": "Nifty 50",
    "nifty100": "Nifty 100",
    "nifty200": "Nifty 200",
    "nifty500": "Nifty 500",
}
RSI_PERIOD = 14
MIN_RSI = 55.0
MAX_RSI = 70.0
RSI_EXIT_BELOW = 55.0
RSI_EXIT_TRAIL_POINTS = 5.0
SWING_WINDOW = 10
SWING_BUFFER_PCT = 0.5
MIN_SIGNAL_CLOSE_POSITION_PCT = 70.0
MIN_SIGNAL_RETURN_PCT = 10.0
MAX_ENTRY_GAP_PCT = 5.0
MIN_STOP_DISTANCE_PCT = 10.0
MAX_STOP_DISTANCE_PCT = 25.0
MIN_ROC6_PCT = 25.0
MIN_CLOSE_ABOVE_SMA12_PCT = 10.0
SUPERTREND_PERIOD = 10
SUPERTREND_MULTIPLIER = 3.0
COMMISSION_PCT = 0.1
SLIPPAGE_PCT = 0.8
MAX_TOTAL_EXPOSURE_PCT = 100.0
PARTIAL_EXIT_QTY_PCT = 0.0
PARTIAL_EXIT_PROFIT_PCT = 10.0
PARTIAL_STOP_PROFIT_PCT = 0.0
SUPERTREND_EXIT_ENABLED = True


class TradeManagementTargetRequest(BaseModel):
    book_pct: float = Field(0.0, ge=0, le=100)
    trigger_pct: float = Field(0.0, ge=0, le=10000)
    stoploss_pct: float | None = Field(0.0, ge=-100, le=10000)


class BacktestRequest(BaseModel):
    symbols: list[str] | None = None
    all_symbols: bool = True
    universe: str = Field("nifty200")
    start_date: date | None = Field(default=date(2021, 1, 1))
    end_date: date | None = Field(default=date(2025, 12, 31))
    completed_months_only: bool = True
    min_rsi: float = Field(MIN_RSI, ge=0, le=100)
    max_rsi: float = Field(MAX_RSI, ge=0, le=100)
    rsi_exit_below: float = Field(RSI_EXIT_BELOW, ge=0, le=100)
    rsi_exit_trail_points: float = Field(RSI_EXIT_TRAIL_POINTS, ge=0, le=100)
    supertrend_exit_enabled: bool = SUPERTREND_EXIT_ENABLED
    swing_window: int = Field(SWING_WINDOW, gt=0, le=20)
    swing_buffer_pct: float = Field(SWING_BUFFER_PCT, ge=0, le=10)
    min_signal_close_position_pct: float = Field(MIN_SIGNAL_CLOSE_POSITION_PCT, ge=0, le=100)
    min_signal_return_pct: float = Field(MIN_SIGNAL_RETURN_PCT, ge=-100, le=1000)
    max_entry_gap_pct: float = Field(MAX_ENTRY_GAP_PCT, ge=-100, le=1000)
    min_stop_distance_pct: float = Field(MIN_STOP_DISTANCE_PCT, ge=0, le=1000)
    max_stop_distance_pct: float = Field(MAX_STOP_DISTANCE_PCT, ge=0, le=1000)
    min_roc6_pct: float = Field(MIN_ROC6_PCT, ge=-100, le=10000)
    min_close_above_sma12_pct: float = Field(MIN_CLOSE_ABOVE_SMA12_PCT, ge=-100, le=10000)
    supertrend_period: int = Field(SUPERTREND_PERIOD, gt=0, le=250)
    supertrend_multiplier: float = Field(SUPERTREND_MULTIPLIER, gt=0, le=100)
    partial_exit_qty_pct: float = Field(PARTIAL_EXIT_QTY_PCT, ge=0, le=100)
    partial_exit_profit_pct: float = Field(PARTIAL_EXIT_PROFIT_PCT, ge=0, le=1000)
    partial_stop_profit_pct: float = Field(PARTIAL_STOP_PROFIT_PCT, ge=-99, le=1000)
    trade_management_enabled: bool = False
    trade_management_targets: list[TradeManagementTargetRequest] = Field(default_factory=list)
    target_pct: float = Field(100.0, gt=0, le=1000)
    total_capital: float = Field(100001.0, gt=0)
    risk_per_trade_pct: float = Field(10.01, gt=0, le=100)
    max_position_pct: float = Field(20.0, gt=0, le=100)
    max_total_exposure_pct: float = Field(MAX_TOTAL_EXPOSURE_PCT, gt=0, le=1000)
    commission_pct: float = Field(COMMISSION_PCT, ge=0, le=10)
    slippage_pct: float = Field(SLIPPAGE_PCT, ge=0, le=10)
    max_symbols: int | None = Field(None, gt=0)

    @field_validator("symbols")
    @classmethod
    def clean_symbols(cls, symbols: list[str] | None) -> list[str] | None:
        if symbols is None:
            return None
        cleaned = [symbol.strip().upper() for symbol in symbols if symbol.strip()]
        return list(dict.fromkeys(cleaned))

    @model_validator(mode="after")
    def validate_dates(self) -> "BacktestRequest":
        self.universe = self.universe.strip().lower()
        if self.universe not in UNIVERSE_LABELS:
            raise ValueError(f"universe must be one of: {', '.join(UNIVERSE_LABELS)}")
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("start_date must be before or equal to end_date")
        if self.min_rsi > self.max_rsi:
            raise ValueError("min_rsi must be less than or equal to max_rsi")
        if self.min_stop_distance_pct > self.max_stop_distance_pct:
            raise ValueError("min_stop_distance_pct must be less than or equal to max_stop_distance_pct")
        if self.max_position_pct > self.max_total_exposure_pct:
            raise ValueError("max_position_pct must be less than or equal to max_total_exposure_pct")
        if self.partial_exit_qty_pct > 0:
            if self.partial_exit_profit_pct <= 0:
                raise ValueError("partial_exit_profit_pct must be greater than 0 when partial exit quantity is set")
            if self.partial_stop_profit_pct >= self.partial_exit_profit_pct:
                raise ValueError("partial_stop_profit_pct must be less than partial_exit_profit_pct")
            if self.partial_exit_profit_pct > self.target_pct:
                raise ValueError("partial_exit_profit_pct must be less than or equal to target_pct")
        return self


class RawTradesSimulateRequest(BaseModel):
    raw_trades: list[dict[str, Any]] | None = None
    filename: str | None = None
    universe: str = Field("all")
    all_symbols: bool = True
    symbols: list[str] | None = None
    start_date: date | None = None
    end_date: date | None = None
    min_rsi: float = Field(MIN_RSI, ge=0, le=100)
    max_rsi: float = Field(MAX_RSI, ge=0, le=100)
    min_signal_close_position_pct: float = Field(MIN_SIGNAL_CLOSE_POSITION_PCT, ge=0, le=100)
    min_signal_return_pct: float = Field(MIN_SIGNAL_RETURN_PCT, ge=-100, le=1000)
    min_roc6_pct: float = Field(MIN_ROC6_PCT, ge=-100, le=10000)
    min_close_above_sma12_pct: float = Field(MIN_CLOSE_ABOVE_SMA12_PCT, ge=-100, le=10000)
    max_entry_gap_pct: float = Field(MAX_ENTRY_GAP_PCT, ge=-100, le=1000)
    min_stop_distance_pct: float = Field(MIN_STOP_DISTANCE_PCT, ge=0, le=1000)
    max_stop_distance_pct: float = Field(MAX_STOP_DISTANCE_PCT, ge=0, le=1000)
    supertrend_direction: str = Field("Green")
    trade_management_enabled: bool = False
    trade_management_targets: list[TradeManagementTargetRequest] = Field(default_factory=list)
    total_capital: float = Field(100001.0, gt=0)
    risk_per_trade_pct: float = Field(10.01, gt=0, le=100)
    max_position_pct: float = Field(20.0, gt=0, le=100)
    max_total_exposure_pct: float = Field(MAX_TOTAL_EXPOSURE_PCT, gt=0, le=1000)
    commission_pct: float = Field(COMMISSION_PCT, ge=0, le=10)
    slippage_pct: float = Field(SLIPPAGE_PCT, ge=0, le=10)


class RawTradesGenerateRequest(BaseModel):
    universe: str = Field("all")
    all_symbols: bool = True
    symbols: list[str] | None = None
    start_date: date | None = None
    end_date: date | None = None
    swing_window: int = Field(SWING_WINDOW, gt=0, le=20)
    swing_buffer_pct: float = Field(SWING_BUFFER_PCT, ge=0, le=10)
    min_rsi: float = Field(45.0, ge=0, le=100)
    max_rsi: float = Field(95.0, ge=0, le=100)
    min_signal_close_position_pct: float = Field(30.0, ge=0, le=100)
    min_signal_return_pct: float = Field(-15.0, ge=-1000, le=1000)
    max_entry_gap_pct: float = Field(35.0, ge=-100, le=1000)
    min_stop_distance_pct: float = Field(1.0, ge=0, le=1000)
    max_stop_distance_pct: float = Field(60.0, ge=0, le=1000)
    min_roc6_pct: float = Field(-20.0, ge=-10000, le=10000)
    min_close_above_sma12_pct: float = Field(-20.0, ge=-10000, le=10000)
    supertrend_period: int = Field(SUPERTREND_PERIOD, gt=0, le=250)
    supertrend_multiplier: float = Field(SUPERTREND_MULTIPLIER, gt=0, le=100)
    trade_management_enabled: bool = False
    trade_management_targets: list[TradeManagementTargetRequest] = Field(default_factory=list)
    target_pct: float = Field(100.0, gt=0, le=1000)
    rsi_exit_below: float = Field(RSI_EXIT_BELOW, ge=0, le=100)
    rsi_exit_trail_points: float = Field(RSI_EXIT_TRAIL_POINTS, ge=0, le=100)
    supertrend_exit_enabled: bool = True
    completed_months_only: bool = True
    slippage_pct: float = Field(SLIPPAGE_PCT, ge=0, le=10)
    filename: str = "raw_trades.json"
    max_symbols: int | None = None


class RawTradesSaveRequest(BaseModel):
    raw_trades: list[dict[str, Any]]
    filename: str = "raw_trades.json"
    metadata: dict[str, Any] | None = None


@dataclass
class Trade:
    symbol: str
    signal_month: str
    entry_month: str
    signal_rsi: float
    signal_close_position_pct: float
    signal_return_pct: float
    roc6_pct: float
    close_above_sma12_pct: float
    signal_supertrend: float
    signal_supertrend_direction: str
    entry_gap_pct: float
    entry_date: str
    entry_price: float
    swing_date: str
    swing_low: float
    swing_window: int
    swing_buffer_pct: float
    stop_distance_pct: float
    stop_price: float
    target_price: float
    partial_exit_qty_pct: float
    partial_exit_profit_pct: float
    partial_exit_date: str | None
    partial_exit_price: float | None
    partial_exit_quantity: int
    partial_pnl: float
    stop_after_partial: float | None
    final_exit_quantity: int
    quantity: int
    position_value: float
    planned_risk: float
    actual_risk: float
    cash_after_entry: float
    entry_fee: float
    partial_exit_fee: float
    exit_fee: float
    total_fees: float
    gross_pnl: float
    exit_date: str
    exit_price: float
    exit_reason: str
    exit_rsi: float | None
    return_pct: float
    portfolio_return_pct: float
    r_multiple: float
    pnl: float
    bars_held: int
    trade_management_enabled: bool = False
    trade_management_targets: list[dict[str, Any]] | None = None
    trade_management_summary: str | None = None
    trade_management_partial_booked: bool = False
    trade_management_booked_qty_pct: float | None = None
    trade_management_remaining_qty_pct: float | None = None
    trade_management_weighted_return_pct: float | None = None
    max_high_reached: float | None = None
    max_high_pct: float | None = None
    min_low_reached: float | None = None
    min_low_pct: float | None = None


@dataclass
class TradeCandidate:
    symbol: str
    signal_index: int
    entry_index: int
    signal_datetime: pd.Timestamp
    entry_datetime: pd.Timestamp
    signal_rsi: float
    signal_close_position_pct: float
    signal_return_pct: float
    roc6_pct: float
    close_above_sma12_pct: float
    signal_supertrend: float
    signal_supertrend_direction: str
    entry_gap_pct: float
    entry_price: float
    swing_datetime: pd.Timestamp
    swing_low: float
    swing_window: int
    swing_buffer_pct: float
    stop_distance_pct: float
    stop_price: float
    target_price: float
    monthly: Any
    daily: Any


app = FastAPI(title="Monthly RSI Backtester")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse("static/index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "ok": DATA_DIR.exists(),
        "data_dir": str(DATA_DIR),
        "rsi_period": RSI_PERIOD,
    }


@app.get("/api/symbols")
def symbols() -> dict[str, Any]:
    available = discover_symbols()
    universe_summaries = build_universe_summaries(set(available))
    return {
        "count": len(available),
        "symbols": available,
        "data_dir": str(DATA_DIR),
        "universes": universe_summaries,
    }


@app.get("/api/raw-trades/list")
def list_raw_trades() -> dict[str, Any]:
    return {"files": list_saved_trade_files()}


@app.get("/api/raw-trades/load")
def load_raw_trades_default(filename: str = "raw_trades.json") -> dict[str, Any]:
    try:
        return load_raw_trades_file(filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/raw-trades/load/{filename}")
def load_raw_trades_by_name(filename: str) -> dict[str, Any]:
    try:
        return load_raw_trades_file(filename)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/raw-trades/save")
def save_raw_trades_endpoint(request: RawTradesSaveRequest) -> dict[str, Any]:
    target = save_raw_trades_file(
        raw_trades=request.raw_trades,
        filename=request.filename,
        metadata=request.metadata,
    )
    return {
        "ok": True,
        "filename": target.name,
        "path": str(target),
        "count": len(request.raw_trades),
    }


_LAST_RAW_TRADES_CACHE: list[dict[str, Any]] = []
_LAST_RAW_TRADES_METADATA: dict[str, Any] = {}


class TradeManagementPreviewRequest(BaseModel):
    raw_trades: list[dict[str, Any]] | None = None
    filename: str | None = None
    trade_management_enabled: bool = False
    trade_management_targets: list[TradeManagementTargetRequest] = Field(default_factory=list)
    total_capital: float = Field(100001.0, gt=0)
    risk_per_trade_pct: float = Field(10.01, gt=0, le=100)
    max_position_pct: float = Field(20.0, gt=0, le=100)
    max_total_exposure_pct: float = Field(MAX_TOTAL_EXPOSURE_PCT, gt=0, le=1000)
    commission_pct: float = Field(COMMISSION_PCT, ge=0, le=10)
    slippage_pct: float = Field(SLIPPAGE_PCT, ge=0, le=10)
    universe: str = Field("all")
    all_symbols: bool = True
    symbols: list[str] | None = None
    start_date: date | None = None
    end_date: date | None = None
    min_rsi: float = Field(MIN_RSI, ge=0, le=100)
    max_rsi: float = Field(MAX_RSI, ge=0, le=100)
    min_signal_close_position_pct: float = Field(MIN_SIGNAL_CLOSE_POSITION_PCT, ge=0, le=100)
    min_signal_return_pct: float = Field(MIN_SIGNAL_RETURN_PCT, ge=-100, le=1000)
    min_roc6_pct: float = Field(MIN_ROC6_PCT, ge=-100, le=10000)
    min_close_above_sma12_pct: float = Field(MIN_CLOSE_ABOVE_SMA12_PCT, ge=-100, le=10000)
    max_entry_gap_pct: float = Field(MAX_ENTRY_GAP_PCT, ge=-100, le=1000)
    min_stop_distance_pct: float = Field(MIN_STOP_DISTANCE_PCT, ge=0, le=1000)
    max_stop_distance_pct: float = Field(MAX_STOP_DISTANCE_PCT, ge=0, le=1000)
    supertrend_direction: str = Field("Green")


@app.post("/api/raw-trades/simulate")
def simulate_raw_trades_endpoint(request: RawTradesSimulateRequest) -> dict[str, Any]:
    global _LAST_RAW_TRADES_CACHE
    universe_info: dict[str, Any] = {
        "key": request.universe,
        "label": UNIVERSE_LABELS.get(request.universe, request.universe),
        "source": "raw_trades_json",
        "requested_count": len(request.symbols or []),
        "matched_count": 0,
        "missing_count": 0,
    }

    raw_items: list[dict[str, Any]] = []
    if request.raw_trades and len(request.raw_trades) > 0:
        raw_items = [normalize_raw_trade(item) for item in request.raw_trades]
    elif _LAST_RAW_TRADES_CACHE and len(_LAST_RAW_TRADES_CACHE) > 0:
        raw_items = _LAST_RAW_TRADES_CACHE
    else:
        fn = request.filename or "raw_trades.json"
        try:
            loaded = load_raw_trades_file(fn)
            raw_items = loaded["raw_trades"]
            _LAST_RAW_TRADES_CACHE = raw_items
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"No raw trades provided and file not found: {fn}")

    allowed_symbols: set[str] | None = None
    if request.universe != "all" and not (request.all_symbols and request.universe == "all"):
        if request.universe == "custom":
            allowed_symbols = set(request.symbols or [])
        else:
            constituents, _ = load_index_constituents(request.universe)
            allowed_symbols = set(constituents)

    filtered_trades = filter_raw_trades(
        raw_trades=raw_items,
        universe=request.universe,
        symbols=request.symbols,
        all_symbols=request.all_symbols,
        start_date=request.start_date,
        end_date=request.end_date,
        min_rsi=request.min_rsi,
        max_rsi=request.max_rsi,
        min_signal_close_position_pct=request.min_signal_close_position_pct,
        min_signal_return_pct=request.min_signal_return_pct,
        min_roc6_pct=request.min_roc6_pct,
        min_close_above_sma12_pct=request.min_close_above_sma12_pct,
        max_entry_gap_pct=request.max_entry_gap_pct,
        min_stop_distance_pct=request.min_stop_distance_pct,
        max_stop_distance_pct=request.max_stop_distance_pct,
        supertrend_direction=request.supertrend_direction,
        allowed_symbols=allowed_symbols,
    )

    syms_in_filtered = {item["symbol"] for item in filtered_trades}
    universe_info["matched_count"] = len(syms_in_filtered)

    settings = {
        "rsi_period": RSI_PERIOD,
        "min_rsi": request.min_rsi,
        "max_rsi": request.max_rsi,
        "min_signal_close_position_pct": request.min_signal_close_position_pct,
        "min_signal_return_pct": request.min_signal_return_pct,
        "max_entry_gap_pct": request.max_entry_gap_pct,
        "min_stop_distance_pct": request.min_stop_distance_pct,
        "max_stop_distance_pct": request.max_stop_distance_pct,
        "min_roc6_pct": request.min_roc6_pct,
        "min_close_above_sma12_pct": request.min_close_above_sma12_pct,
        "total_capital": request.total_capital,
        "risk_per_trade_pct": request.risk_per_trade_pct,
        "max_position_pct": request.max_position_pct,
        "max_total_exposure_pct": request.max_total_exposure_pct,
        "commission_pct": request.commission_pct,
        "slippage_pct": request.slippage_pct,
        "universe": request.universe,
        "start_date": request.start_date.isoformat() if request.start_date else None,
        "end_date": request.end_date.isoformat() if request.end_date else None,
        "trade_management_enabled": request.trade_management_enabled,
        "trade_management_targets": [t.model_dump() if hasattr(t, "model_dump") else (t.dict() if hasattr(t, "dict") else t) for t in request.trade_management_targets],
        "source": "fast_json_filter",
    }

    result = simulate_portfolio_from_raw_trades(
        raw_trades=filtered_trades,
        total_capital=request.total_capital,
        risk_per_trade_pct=request.risk_per_trade_pct,
        max_position_pct=request.max_position_pct,
        max_total_exposure_pct=request.max_total_exposure_pct,
        commission_pct=request.commission_pct,
        slippage_pct=request.slippage_pct,
        selected_symbols_count=len(syms_in_filtered),
        skipped_count=0,
        universe_info=universe_info,
        settings=settings,
        trade_management_enabled=request.trade_management_enabled,
        trade_management_targets=[t.model_dump() if hasattr(t, "model_dump") else (t.dict() if hasattr(t, "dict") else t) for t in request.trade_management_targets],
    )
    return result


@app.post("/api/backtest/trade-management-preview")
def trade_management_preview_endpoint(request: TradeManagementPreviewRequest) -> dict[str, Any]:
    """Dedicated fast Trade Management replay endpoint running in sub-second speed."""
    global _LAST_RAW_TRADES_CACHE
    universe_info: dict[str, Any] = {
        "key": request.universe,
        "label": UNIVERSE_LABELS.get(request.universe, request.universe),
        "source": "memory_cache" if _LAST_RAW_TRADES_CACHE else "raw_trades_json",
        "requested_count": len(request.symbols or []),
        "matched_count": 0,
        "missing_count": 0,
    }

    raw_items: list[dict[str, Any]] = []
    if request.raw_trades and len(request.raw_trades) > 0:
        raw_items = [normalize_raw_trade(item) for item in request.raw_trades]
    elif _LAST_RAW_TRADES_CACHE and len(_LAST_RAW_TRADES_CACHE) > 0:
        raw_items = _LAST_RAW_TRADES_CACHE
    else:
        fn = request.filename or "raw_trades.json"
        try:
            loaded = load_raw_trades_file(fn)
            raw_items = loaded["raw_trades"]
            _LAST_RAW_TRADES_CACHE = raw_items
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=f"No raw trades available for TM replay: {fn}")

    allowed_symbols: set[str] | None = None
    if request.universe != "all" and not (request.all_symbols and request.universe == "all"):
        if request.universe == "custom":
            allowed_symbols = set(request.symbols or [])
        else:
            constituents, _ = load_index_constituents(request.universe)
            allowed_symbols = set(constituents)

    filtered_trades = filter_raw_trades(
        raw_trades=raw_items,
        universe=request.universe,
        symbols=request.symbols,
        all_symbols=request.all_symbols,
        start_date=request.start_date,
        end_date=request.end_date,
        min_rsi=request.min_rsi,
        max_rsi=request.max_rsi,
        min_signal_close_position_pct=request.min_signal_close_position_pct,
        min_signal_return_pct=request.min_signal_return_pct,
        min_roc6_pct=request.min_roc6_pct,
        min_close_above_sma12_pct=request.min_close_above_sma12_pct,
        max_entry_gap_pct=request.max_entry_gap_pct,
        min_stop_distance_pct=request.min_stop_distance_pct,
        max_stop_distance_pct=request.max_stop_distance_pct,
        supertrend_direction=request.supertrend_direction,
        allowed_symbols=allowed_symbols,
    )

    syms_in_filtered = {item["symbol"] for item in filtered_trades}
    universe_info["matched_count"] = len(syms_in_filtered)

    settings = {
        "rsi_period": RSI_PERIOD,
        "min_rsi": request.min_rsi,
        "max_rsi": request.max_rsi,
        "min_signal_close_position_pct": request.min_signal_close_position_pct,
        "min_signal_return_pct": request.min_signal_return_pct,
        "max_entry_gap_pct": request.max_entry_gap_pct,
        "min_stop_distance_pct": request.min_stop_distance_pct,
        "max_stop_distance_pct": request.max_stop_distance_pct,
        "min_roc6_pct": request.min_roc6_pct,
        "min_close_above_sma12_pct": request.min_close_above_sma12_pct,
        "total_capital": request.total_capital,
        "risk_per_trade_pct": request.risk_per_trade_pct,
        "max_position_pct": request.max_position_pct,
        "max_total_exposure_pct": request.max_total_exposure_pct,
        "commission_pct": request.commission_pct,
        "slippage_pct": request.slippage_pct,
        "universe": request.universe,
        "start_date": request.start_date.isoformat() if request.start_date else None,
        "end_date": request.end_date.isoformat() if request.end_date else None,
        "trade_management_enabled": request.trade_management_enabled,
        "trade_management_targets": [t.model_dump() if hasattr(t, "model_dump") else (t.dict() if hasattr(t, "dict") else t) for t in request.trade_management_targets],
        "source": "tm_replay_preview",
    }

    result = simulate_portfolio_from_raw_trades(
        raw_trades=filtered_trades,
        total_capital=request.total_capital,
        risk_per_trade_pct=request.risk_per_trade_pct,
        max_position_pct=request.max_position_pct,
        max_total_exposure_pct=request.max_total_exposure_pct,
        commission_pct=request.commission_pct,
        slippage_pct=request.slippage_pct,
        selected_symbols_count=len(syms_in_filtered),
        skipped_count=0,
        universe_info=universe_info,
        settings=settings,
        trade_management_enabled=request.trade_management_enabled,
        trade_management_targets=[t.model_dump() if hasattr(t, "model_dump") else (t.dict() if hasattr(t, "dict") else t) for t in request.trade_management_targets],
    )
    result["tm_replay_applied"] = True
    return result


@app.post("/api/raw-trades/generate")
def generate_raw_trades_endpoint(request: RawTradesGenerateRequest) -> dict[str, Any]:
    if not DATA_DIR.exists():
        raise HTTPException(status_code=400, detail=f"Data directory not found: {DATA_DIR}")

    started = time.perf_counter()
    available = set(discover_symbols())
    
    selected = sorted(available)
    if request.universe != "all":
        if request.universe == "custom":
            selected = [s for s in (request.symbols or []) if s in available]
        else:
            constituents, _ = load_index_constituents(request.universe)
            selected = [s for s in constituents if s in available]

    if request.max_symbols:
        selected = selected[: request.max_symbols]

    if not selected:
        raise HTTPException(status_code=400, detail="No symbols found for raw trades generation.")

    candidates: list[TradeCandidate] = []
    start_datetime = date_to_timestamp(request.start_date, end_of_day=False)
    end_datetime = date_to_timestamp(request.end_date, end_of_day=True)

    def process_generate_symbol(sym: str) -> list[dict[str, Any]]:
        try:
            cands = generate_trade_candidates(
                symbol=sym,
                start_datetime=start_datetime,
                end_datetime=end_datetime,
                swing_window=request.swing_window,
                swing_buffer_pct=request.swing_buffer_pct,
                min_rsi=request.min_rsi,
                max_rsi=request.max_rsi,
                rsi_exit_below=request.rsi_exit_below,
                min_signal_close_position_pct=request.min_signal_close_position_pct,
                min_signal_return_pct=request.min_signal_return_pct,
                max_entry_gap_pct=request.max_entry_gap_pct,
                min_stop_distance_pct=request.min_stop_distance_pct,
                max_stop_distance_pct=request.max_stop_distance_pct,
                min_roc6_pct=request.min_roc6_pct,
                min_close_above_sma12_pct=request.min_close_above_sma12_pct,
                supertrend_period=request.supertrend_period,
                supertrend_multiplier=request.supertrend_multiplier,
                target_pct=request.target_pct,
                slippage_pct=request.slippage_pct,
                completed_months_only=request.completed_months_only,
            )
            res = []
            for cand in cands:
                res.append(
                    candidate_to_raw_trade_dict(
                        candidate=cand,
                        slippage_pct=request.slippage_pct,
                        target_pct=request.target_pct,
                        rsi_exit_below=request.rsi_exit_below,
                        rsi_exit_trail_points=request.rsi_exit_trail_points,
                        supertrend_exit_enabled=request.supertrend_exit_enabled,
                        end_datetime=end_datetime,
                    )
                )
            return res
        except Exception:
            return []

    raw_dicts: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=32) as executor:
        for res_list in executor.map(process_generate_symbol, selected):
            raw_dicts.extend(res_list)

    target_path = save_raw_trades_file(
        raw_trades=raw_dicts,
        filename=request.filename,
        metadata={
            "universe": request.universe,
            "symbols_count": len(selected),
            "start_date": request.start_date.isoformat() if request.start_date else None,
            "end_date": request.end_date.isoformat() if request.end_date else None,
        },
    )
    duration_s = round(time.perf_counter() - started, 2)

    return {
        "ok": True,
        "count": len(raw_dicts),
        "symbols_processed": len(selected),
        "filename": target_path.name,
        "path": str(target_path),
        "duration_seconds": duration_s,
        "sample": raw_dicts[:10],
    }


@app.post("/api/backtest")
def run_backtest(request: BacktestRequest) -> dict[str, Any]:
    if not DATA_DIR.exists():
        raise HTTPException(status_code=400, detail=f"Data directory not found: {DATA_DIR}")

    started = time.perf_counter()
    available = set(discover_symbols())
    selected, universe_info = resolve_universe(request, available)

    if request.max_symbols:
        selected = selected[: request.max_symbols]

    if not selected:
        raise HTTPException(status_code=400, detail="No symbols selected.")

    unknown = [symbol for symbol in selected if symbol not in available]
    selected = [symbol for symbol in selected if symbol in available]
    if not selected:
        raise HTTPException(
            status_code=400,
            detail=f"None of the requested symbols were found. Unknown: {', '.join(unknown[:10])}",
        )

    candidates: list[TradeCandidate] = []
    skipped: list[dict[str, str]] = [{"symbol": symbol, "reason": "Symbol file not found"} for symbol in unknown]
    start_datetime = date_to_timestamp(request.start_date, end_of_day=False)
    end_datetime = date_to_timestamp(request.end_date, end_of_day=True)

    def process_backtest_symbol(sym: str) -> tuple[list[TradeCandidate], dict[str, str] | None]:
        try:
            cands = generate_trade_candidates(
                symbol=sym,
                start_datetime=start_datetime,
                end_datetime=end_datetime,
                swing_window=request.swing_window,
                swing_buffer_pct=request.swing_buffer_pct,
                min_rsi=request.min_rsi,
                max_rsi=request.max_rsi,
                rsi_exit_below=request.rsi_exit_below,
                min_signal_close_position_pct=request.min_signal_close_position_pct,
                min_signal_return_pct=request.min_signal_return_pct,
                max_entry_gap_pct=request.max_entry_gap_pct,
                min_stop_distance_pct=request.min_stop_distance_pct,
                max_stop_distance_pct=request.max_stop_distance_pct,
                min_roc6_pct=request.min_roc6_pct,
                min_close_above_sma12_pct=request.min_close_above_sma12_pct,
                supertrend_period=request.supertrend_period,
                supertrend_multiplier=request.supertrend_multiplier,
                target_pct=request.target_pct,
                slippage_pct=request.slippage_pct,
                completed_months_only=request.completed_months_only,
            )
            return cands, None
        except (FileNotFoundError, ValueError, pd.errors.EmptyDataError) as exc:
            return [], {"symbol": sym, "reason": str(exc)}
        except Exception as exc:
            return [], {"symbol": sym, "reason": str(exc)}

    with ThreadPoolExecutor(max_workers=32) as executor:
        for cands, skip_info in executor.map(process_backtest_symbol, selected):
            if cands:
                candidates.extend(cands)
            if skip_info:
                skipped.append(skip_info)

    tm_targets_list = [t.model_dump() if hasattr(t, "model_dump") else (t.dict() if hasattr(t, "dict") else t) for t in request.trade_management_targets]
    trades, portfolio_events, rejected_candidates = simulate_portfolio(
        candidates=candidates,
        total_capital=request.total_capital,
        risk_per_trade_pct=request.risk_per_trade_pct,
        max_position_pct=request.max_position_pct,
        max_total_exposure_pct=request.max_total_exposure_pct,
        commission_pct=request.commission_pct,
        slippage_pct=request.slippage_pct,
        partial_exit_qty_pct=request.partial_exit_qty_pct,
        partial_exit_profit_pct=request.partial_exit_profit_pct,
        partial_stop_profit_pct=request.partial_stop_profit_pct,
        trade_management_enabled=request.trade_management_enabled,
        trade_management_targets=tm_targets_list,
        rsi_exit_below=request.rsi_exit_below,
        rsi_exit_trail_points=request.rsi_exit_trail_points,
        supertrend_exit_enabled=request.supertrend_exit_enabled,
        end_datetime=end_datetime,
    )

    trades.sort(key=lambda trade: (trade.exit_date, trade.symbol))
    all_candidate_trades = simulate_all_candidate_trades(
        candidates=candidates,
        total_capital=request.total_capital,
        risk_per_trade_pct=request.risk_per_trade_pct,
        max_position_pct=request.max_position_pct,
        commission_pct=request.commission_pct,
        slippage_pct=request.slippage_pct,
        partial_exit_qty_pct=request.partial_exit_qty_pct,
        partial_exit_profit_pct=request.partial_exit_profit_pct,
        partial_stop_profit_pct=request.partial_stop_profit_pct,
        trade_management_enabled=request.trade_management_enabled,
        trade_management_targets=tm_targets_list,
        rsi_exit_below=request.rsi_exit_below,
        rsi_exit_trail_points=request.rsi_exit_trail_points,
        supertrend_exit_enabled=request.supertrend_exit_enabled,
        end_datetime=end_datetime,
    )
    all_candidate_trades.sort(key=lambda trade: (trade.exit_date, trade.symbol))
    rows = [asdict(trade) for trade in trades]

    # Save in-memory cache and disk cache for fast post-run re-filtering & TM replay
    global _LAST_RAW_TRADES_CACHE, _LAST_RAW_TRADES_METADATA
    raw_trade_dicts = [asdict(t) for t in all_candidate_trades]
    _LAST_RAW_TRADES_CACHE = raw_trade_dicts
    _LAST_RAW_TRADES_METADATA = {
        "universe": request.universe,
        "symbols_count": len(selected),
        "start_date": request.start_date.isoformat() if request.start_date else None,
        "end_date": request.end_date.isoformat() if request.end_date else None,
        "settings": request.model_dump(mode="json"),
    }
    try:
        save_raw_trades_file(
            raw_trades=raw_trade_dicts,
            filename="raw_trades.json",
            metadata=_LAST_RAW_TRADES_METADATA,
        )
    except Exception:
        pass

    start_date_val = request.start_date
    end_date_val = request.end_date
    start_date_str = start_date_val.isoformat() if start_date_val else None
    end_date_str = end_date_val.isoformat() if end_date_val else None

    equity_curve = build_equity_curve(trades, request.total_capital, start_date_override=start_date_val, end_date_override=end_date_val)
    all_equity_curve = build_equity_curve(all_candidate_trades, request.total_capital, start_date_override=start_date_val, end_date_override=end_date_val)
    daybook = build_account_daybook(
        candidates=candidates,
        trades=trades,
        rejected=rejected_candidates,
        portfolio_events=portfolio_events,
        total_capital=request.total_capital,
    )

    metrics = build_metrics(
        trades=trades,
        selected_count=len(selected),
        skipped_count=len(skipped),
        total_capital=request.total_capital,
        rejected_count=len(rejected_candidates),
        equity_curve=equity_curve,
        all_trades=all_candidate_trades,
        all_equity_curve=all_equity_curve,
        start_date=start_date_str,
        end_date=end_date_str,
    )
    monthly_analysis = build_period_analysis(trades, "M")
    yearly_analysis = build_period_analysis(trades, "Y")
    duration_ms = round((time.perf_counter() - started) * 1000)

    return {
        "settings": {
            "rsi_period": RSI_PERIOD,
            "min_rsi": request.min_rsi,
            "max_rsi": request.max_rsi,
            "rsi_exit_below": request.rsi_exit_below,
            "rsi_exit_trail_points": request.rsi_exit_trail_points,
            "supertrend_exit_enabled": request.supertrend_exit_enabled,
            "start_date": request.start_date.isoformat() if request.start_date else None,
            "end_date": request.end_date.isoformat() if request.end_date else None,
            "swing_window": request.swing_window,
            "swing_buffer_pct": request.swing_buffer_pct,
            "min_signal_close_position_pct": request.min_signal_close_position_pct,
            "min_signal_return_pct": request.min_signal_return_pct,
            "max_entry_gap_pct": request.max_entry_gap_pct,
            "min_stop_distance_pct": request.min_stop_distance_pct,
            "max_stop_distance_pct": request.max_stop_distance_pct,
            "min_roc6_pct": request.min_roc6_pct,
            "min_close_above_sma12_pct": request.min_close_above_sma12_pct,
            "supertrend_period": request.supertrend_period,
            "supertrend_multiplier": request.supertrend_multiplier,
            "partial_exit_qty_pct": request.partial_exit_qty_pct,
            "partial_exit_profit_pct": request.partial_exit_profit_pct,
            "partial_stop_profit_pct": request.partial_stop_profit_pct,
            "target_pct": request.target_pct,
            "total_capital": request.total_capital,
            "risk_per_trade_pct": request.risk_per_trade_pct,
            "max_position_pct": request.max_position_pct,
            "max_total_exposure_pct": request.max_total_exposure_pct,
            "commission_pct": request.commission_pct,
            "slippage_pct": request.slippage_pct,
            "all_symbols": request.all_symbols,
            "universe": request.universe,
            "universe_label": UNIVERSE_LABELS[request.universe],
            "universe_source": universe_info["source"],
            "max_symbols": request.max_symbols,
            "completed_months_only": request.completed_months_only,
        },
        "metrics": metrics,
        "trades": rows,
        "raw_trades": raw_trade_dicts,
        "raw_trades_count": len(raw_trade_dicts),
        "raw_trades_file": "raw_trades.json",
        "equity_curve": equity_curve,
        "daybook": daybook,
        "account_events": prepare_account_events(portfolio_events),
        "monthly_analysis": monthly_analysis,
        "yearly_analysis": yearly_analysis,
        "rejected": rejected_candidates[:500],
        "rejected_count": len(rejected_candidates),
        "universe": universe_info,
        "skipped": skipped[:500],
        "skipped_count": len(skipped),
        "duration_ms": duration_ms,
    }


def discover_symbols() -> list[str]:
    if not DATA_DIR.exists():
        return []

    monthly_symbols = {
        file.name[: -len("_monthly.csv")].upper()
        for file in DATA_DIR.glob("*_monthly.csv")
        if file.is_file()
    }
    daily_symbols = {
        file.name[: -len("_daily.csv")].upper()
        for file in DATA_DIR.glob("*_daily.csv")
        if file.is_file()
    }
    return sorted(monthly_symbols & daily_symbols)


def resolve_universe(request: BacktestRequest, available: set[str]) -> tuple[list[str], dict[str, Any]]:
    universe = request.universe
    if universe == "custom" or (not request.all_symbols and request.symbols):
        requested = request.symbols or []
        return requested, {
            "key": "custom",
            "label": UNIVERSE_LABELS["custom"],
            "source": "user_input",
            "requested_count": len(requested),
            "matched_count": len([symbol for symbol in requested if symbol in available]),
            "missing_count": len([symbol for symbol in requested if symbol not in available]),
        }

    if universe == "all":
        selected = sorted(available)
        return selected, {
            "key": "all",
            "label": UNIVERSE_LABELS["all"],
            "source": "local_ohlc",
            "requested_count": len(selected),
            "matched_count": len(selected),
            "missing_count": 0,
        }

    constituents, source = load_index_constituents(universe)
    matched = [symbol for symbol in constituents if symbol in available]
    missing = [symbol for symbol in constituents if symbol not in available]
    if not matched:
        raise HTTPException(
            status_code=400,
            detail=(
                f"{UNIVERSE_LABELS[universe]} constituents were loaded from {source}, "
                "but none matched the local OHLC dataset."
            ),
        )
    return matched, {
        "key": universe,
        "label": UNIVERSE_LABELS[universe],
        "source": source,
        "requested_count": len(constituents),
        "matched_count": len(matched),
        "missing_count": len(missing),
        "missing_symbols": missing[:100],
        "warning": "SURVIVORSHIP BIAS: This universe uses the current index constituents. Backtesting historical periods using the current index list inflates returns because it excludes companies that were dropped from the index.",
    }


def build_universe_summaries(available: set[str]) -> list[dict[str, Any]]:
    summaries = [
        {
            "key": "all",
            "label": UNIVERSE_LABELS["all"],
            "source": "local_ohlc",
            "requested_count": len(available),
            "matched_count": len(available),
            "missing_count": 0,
            "available": True,
        },
        {
            "key": "custom",
            "label": UNIVERSE_LABELS["custom"],
            "source": "user_input",
            "requested_count": 0,
            "matched_count": 0,
            "missing_count": 0,
            "available": True,
        },
    ]
    for key in ("nifty50", "nifty100", "nifty200", "nifty500"):
        try:
            constituents, source = load_index_constituents(key, allow_network=False)
            matched = [symbol for symbol in constituents if symbol in available]
            summaries.append(
                {
                    "key": key,
                    "label": UNIVERSE_LABELS[key],
                    "source": source,
                    "requested_count": len(constituents),
                    "matched_count": len(matched),
                    "missing_count": len(constituents) - len(matched),
                    "available": True,
                }
            )
        except ValueError:
            summaries.append(
                {
                    "key": key,
                    "label": UNIVERSE_LABELS[key],
                    "source": "official_csv_on_run",
                    "requested_count": None,
                    "matched_count": None,
                    "missing_count": None,
                    "available": False,
                }
            )
    return summaries


def load_index_constituents(universe: str, allow_network: bool = True) -> tuple[list[str], str]:
    cache_path = UNIVERSE_CACHE_DIR / f"{universe}.csv"
    if cache_path.exists():
        return parse_constituent_csv(cache_path.read_text(encoding="utf-8")), "cache"

    if not allow_network:
        raise ValueError(f"No cached constituents for {universe}")

    url = UNIVERSE_URLS.get(universe)
    if not url:
        raise ValueError(f"Unknown universe: {universe}")

    try:
        request = Request(
            url,
            headers={
                "User-Agent": "Mozilla/5.0",
                "Accept": "text/csv,application/csv,text/plain,*/*",
                "Referer": "https://www.niftyindices.com/",
            },
        )
        with urlopen(request, timeout=20) as response:
            content = response.read().decode("utf-8-sig")
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Could not load official {UNIVERSE_LABELS[universe]} constituents. "
                f"Try All symbols, Custom symbols, or run again when Nifty Indices is reachable. Detail: {exc}"
            ),
        ) from exc

    constituents = parse_constituent_csv(content)
    if not constituents:
        raise HTTPException(status_code=400, detail=f"No symbols found in official {UNIVERSE_LABELS[universe]} list.")

    UNIVERSE_CACHE_DIR.mkdir(exist_ok=True)
    cache_path.write_text(content, encoding="utf-8")
    return constituents, "official_csv"


def parse_constituent_csv(content: str) -> list[str]:
    reader = csv.DictReader(io.StringIO(content))
    symbols: list[str] = []
    for row in reader:
        series = (row.get("Series") or row.get("series") or row.get("SERIES") or "EQ").strip().upper()
        if series != "EQ":
            continue
        raw = row.get("Symbol") or row.get("symbol") or row.get("SYMBOL")
        if raw:
            symbols.append(normalize_symbol(raw))
    return list(dict.fromkeys(symbol for symbol in symbols if symbol))


def normalize_symbol(symbol: str) -> str:
    return symbol.strip().upper().replace(".NS", "")


def backtest_symbol(
    symbol: str,
    start_datetime: pd.Timestamp | None,
    end_datetime: pd.Timestamp | None,
    swing_window: int,
    swing_buffer_pct: float,
    min_rsi: float,
    max_rsi: float,
    rsi_exit_below: float,
    rsi_exit_trail_points: float,
    supertrend_exit_enabled: bool,
    min_signal_close_position_pct: float,
    min_signal_return_pct: float,
    max_entry_gap_pct: float,
    min_stop_distance_pct: float,
    max_stop_distance_pct: float,
    min_roc6_pct: float,
    min_close_above_sma12_pct: float,
    supertrend_period: int,
    supertrend_multiplier: float,
    partial_exit_qty_pct: float = PARTIAL_EXIT_QTY_PCT,
    partial_exit_profit_pct: float = PARTIAL_EXIT_PROFIT_PCT,
    partial_stop_profit_pct: float = PARTIAL_STOP_PROFIT_PCT,
    trade_management_enabled: bool = False,
    trade_management_targets: list[dict[str, Any]] | None = None,
    target_pct: float = 100.0,
    total_capital: float = 100001.0,
    risk_per_trade_pct: float = 10.01,
    max_position_pct: float = 20.0,
    max_total_exposure_pct: float = MAX_TOTAL_EXPOSURE_PCT,
    commission_pct: float = COMMISSION_PCT,
    slippage_pct: float = SLIPPAGE_PCT,
    completed_months_only: bool = True,
) -> list[Trade]:
    candidates = generate_trade_candidates(
        symbol=symbol,
        start_datetime=start_datetime,
        end_datetime=end_datetime,
        swing_window=swing_window,
        swing_buffer_pct=swing_buffer_pct,
        min_rsi=min_rsi,
        max_rsi=max_rsi,
        rsi_exit_below=rsi_exit_below,
        min_signal_close_position_pct=min_signal_close_position_pct,
        min_signal_return_pct=min_signal_return_pct,
        max_entry_gap_pct=max_entry_gap_pct,
        min_stop_distance_pct=min_stop_distance_pct,
        max_stop_distance_pct=max_stop_distance_pct,
        min_roc6_pct=min_roc6_pct,
        min_close_above_sma12_pct=min_close_above_sma12_pct,
        supertrend_period=supertrend_period,
        supertrend_multiplier=supertrend_multiplier,
        target_pct=target_pct,
        slippage_pct=slippage_pct,
        completed_months_only=completed_months_only,
    )
    trades, _, _ = simulate_portfolio(
        candidates=candidates,
        total_capital=total_capital,
        risk_per_trade_pct=risk_per_trade_pct,
        max_position_pct=max_position_pct,
        max_total_exposure_pct=max_total_exposure_pct,
        commission_pct=commission_pct,
        slippage_pct=slippage_pct,
        partial_exit_qty_pct=partial_exit_qty_pct,
        partial_exit_profit_pct=partial_exit_profit_pct,
        partial_stop_profit_pct=partial_stop_profit_pct,
        trade_management_enabled=trade_management_enabled,
        trade_management_targets=trade_management_targets,
        rsi_exit_below=rsi_exit_below,
        rsi_exit_trail_points=rsi_exit_trail_points,
        supertrend_exit_enabled=supertrend_exit_enabled,
        end_datetime=end_datetime,
    )
    return trades


def generate_trade_candidates(
    symbol: str,
    start_datetime: pd.Timestamp | None,
    end_datetime: pd.Timestamp | None,
    swing_window: int,
    swing_buffer_pct: float,
    min_rsi: float,
    max_rsi: float,
    rsi_exit_below: float,
    min_signal_close_position_pct: float,
    min_signal_return_pct: float,
    max_entry_gap_pct: float,
    min_stop_distance_pct: float,
    max_stop_distance_pct: float,
    min_roc6_pct: float,
    min_close_above_sma12_pct: float,
    supertrend_period: int,
    supertrend_multiplier: float,
    target_pct: float,
    slippage_pct: float,
    completed_months_only: bool = True,
) -> list[TradeCandidate]:
    monthly = load_ohlcv(symbol, "monthly")
    if completed_months_only:
        monthly = keep_completed_monthly_candles(
            monthly=monthly,
            latest_daily_datetime=latest_file_datetime(symbol, "daily"),
        )

    n_monthly = len(monthly)
    if n_monthly <= max(RSI_PERIOD, supertrend_period):
        return []

    monthly = monthly.copy()
    monthly["rsi"] = calculate_wilder_rsi(monthly["close"], RSI_PERIOD)
    monthly["sma12"] = monthly["close"].rolling(12).mean()
    monthly["roc6"] = (monthly["close"] / monthly["close"].shift(6) - 1) * 100
    monthly["supertrend"], monthly["supertrend_green"] = calculate_supertrend(
        monthly,
        period=supertrend_period,
        multiplier=supertrend_multiplier,
    )

    rsi_vals = monthly["rsi"].to_numpy(dtype=np.float64)
    in_range = False
    for i in range(n_monthly - 1):
        r = rsi_vals[i]
        if min_rsi <= r <= max_rsi:
            in_range = True
            break
    if not in_range:
        return []

    daily = load_ohlcv(symbol, "daily")
    if "datetime_ns" not in daily:
        daily["datetime_ns"] = daily["datetime"].to_numpy(dtype="datetime64[ns]").view(np.int64)

    m_open = monthly["open"].to_numpy(dtype=np.float64)
    m_high = monthly["high"].to_numpy(dtype=np.float64)
    m_low = monthly["low"].to_numpy(dtype=np.float64)
    m_close = monthly["close"].to_numpy(dtype=np.float64)
    m_rsi = rsi_vals
    m_sma12 = monthly["sma12"].to_numpy(dtype=np.float64)
    m_roc6 = monthly["roc6"].to_numpy(dtype=np.float64)
    m_st = monthly["supertrend"].to_numpy(dtype=np.float64)
    m_st_green = monthly["supertrend_green"].to_numpy(dtype=np.bool_)
    m_dt = monthly["datetime"].to_numpy()

    daily_lows = daily["low"].to_numpy(dtype=np.float64)
    daily_times_ns = daily["datetime_ns"].to_numpy()

    candidates: list[TradeCandidate] = []
    index = 0

    while index < n_monthly - 1:
        signal_rsi = m_rsi[index]
        signal_st = m_st[index]
        signal_st_green = m_st_green[index]

        if (
            not np.isfinite(signal_rsi)
            or signal_rsi < min_rsi
            or signal_rsi > max_rsi
            or not np.isfinite(signal_st)
            or not signal_st_green
        ):
            index += 1
            continue

        s_high = m_high[index]
        s_low = m_low[index]
        s_close = m_close[index]
        s_open = m_open[index]
        c_range = s_high - s_low
        if c_range <= 0 or not np.isfinite(c_range):
            index += 1
            continue
        signal_close_position_pct = ((s_close - s_low) / c_range) * 100.0

        if s_open == 0 or not np.isfinite(s_open):
            index += 1
            continue
        signal_return_pct = ((s_close - s_open) / s_open) * 100.0

        roc6_pct = m_roc6[index]
        s_sma12 = m_sma12[index]
        close_above_sma12_pct = ((s_close - s_sma12) / s_sma12) * 100.0 if np.isfinite(s_sma12) and s_sma12 > 0 else None

        if (
            not np.isfinite(roc6_pct)
            or close_above_sma12_pct is None
            or signal_close_position_pct < min_signal_close_position_pct
            or signal_return_pct < min_signal_return_pct
            or roc6_pct < min_roc6_pct
            or close_above_sma12_pct < min_close_above_sma12_pct
        ):
            index += 1
            continue

        entry_index = index + 1
        entry_dt = pd.Timestamp(m_dt[entry_index])
        if start_datetime is not None and entry_dt < start_datetime:
            index += 1
            continue
        if end_datetime is not None and entry_dt > end_datetime:
            break

        entry_open_price = m_open[entry_index]
        if entry_open_price <= 0 or not np.isfinite(entry_open_price):
            index += 1
            continue

        entry_gap_pct = ((entry_open_price - s_close) / s_close) * 100.0 if s_close > 0 else None
        if entry_gap_pct is None or entry_gap_pct > max_entry_gap_pct:
            index += 1
            continue

        entry_ns = entry_dt.tz_localize(None).value if entry_dt.tzinfo else entry_dt.value
        cutoff_idx = int(np.searchsorted(daily_times_ns, entry_ns))
        idx, swing_low = _fast_swing_low_search(daily_lows, cutoff_idx, swing_window) if HAS_NUMBA else (-1, 0.0)
        if idx < 0:
            if not HAS_NUMBA:
                swing = find_last_confirmed_swing_low(daily, entry_dt, swing_window)
                if swing is None:
                    index += 1
                    continue
                swing_low = float(swing["low"])
                swing_dt = swing["datetime"]
            else:
                index += 1
                continue
        else:
            swing_dt = daily.at[idx, "datetime"]

        stop_price = swing_low * (1.0 - swing_buffer_pct / 100.0)
        entry_price = apply_buy_slippage(entry_open_price, slippage_pct)
        if stop_price <= 0 or stop_price >= entry_price:
            index += 1
            continue

        stop_distance_pct = ((entry_price - stop_price) / entry_price) * 100.0
        if stop_distance_pct < min_stop_distance_pct or stop_distance_pct > max_stop_distance_pct:
            index += 1
            continue

        target_price = entry_price * (1.0 + target_pct / 100.0)
        candidates.append(
            TradeCandidate(
                symbol=symbol,
                signal_index=index,
                entry_index=entry_index,
                signal_datetime=pd.Timestamp(m_dt[index]),
                entry_datetime=entry_dt,
                signal_rsi=round(float(signal_rsi), 2),
                signal_close_position_pct=round(signal_close_position_pct, 2),
                signal_return_pct=round(signal_return_pct, 2),
                roc6_pct=round(roc6_pct, 2),
                close_above_sma12_pct=round(close_above_sma12_pct, 2),
                signal_supertrend=round(float(signal_st), 4),
                signal_supertrend_direction="Green",
                entry_gap_pct=round(entry_gap_pct, 2),
                entry_price=round(entry_price, 4),
                swing_datetime=swing_dt,
                swing_low=round(swing_low, 4),
                swing_window=swing_window,
                swing_buffer_pct=round(swing_buffer_pct, 4),
                stop_distance_pct=round(stop_distance_pct, 2),
                stop_price=round(stop_price, 4),
                target_price=round(target_price, 4),
                monthly=monthly,
                daily=daily,
            )
        )
        index += 1

    return candidates


def simulate_portfolio(
    candidates: list[TradeCandidate],
    total_capital: float,
    risk_per_trade_pct: float,
    max_position_pct: float,
    max_total_exposure_pct: float,
    commission_pct: float,
    slippage_pct: float,
    partial_exit_qty_pct: float = PARTIAL_EXIT_QTY_PCT,
    partial_exit_profit_pct: float = PARTIAL_EXIT_PROFIT_PCT,
    partial_stop_profit_pct: float = PARTIAL_STOP_PROFIT_PCT,
    trade_management_enabled: bool = False,
    trade_management_targets: list[dict[str, Any]] | None = None,
    rsi_exit_below: float = RSI_EXIT_BELOW,
    rsi_exit_trail_points: float = RSI_EXIT_TRAIL_POINTS,
    supertrend_exit_enabled: bool = SUPERTREND_EXIT_ENABLED,
    end_datetime: pd.Timestamp | None = None,
) -> tuple[list[Trade], list[dict[str, Any]], list[dict[str, str]]]:
    cash = float(total_capital)
    exposure = 0.0
    event_queue: list[tuple[int, int, dict[str, Any]]] = []
    event_sequence = 0
    open_symbols: set[str] = set()
    trades: list[Trade] = []
    portfolio_events: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []

    def record_event(event: dict[str, Any]) -> None:
        portfolio_events.append(
            {
                "datetime": event["datetime"],
                "date": format_dt(event["datetime"]),
                "symbol": event.get("symbol"),
                "type": event["type"],
                "cash": round(cash, 2),
                "exposure": round(exposure, 2),
                "equity": round(cash + exposure, 2),
                "cumulative_pnl": round((cash + exposure) - total_capital, 2),
            }
        )

    def schedule_event(event: dict[str, Any]) -> None:
        nonlocal event_sequence
        event_sequence += 1
        heapq.heappush(event_queue, (timestamp_key(event["datetime"]), event_sequence, event))

    def process_events(until: pd.Timestamp | None = None) -> None:
        nonlocal cash, exposure
        limit = timestamp_key(until) if until is not None else math.inf
        while event_queue and event_queue[0][0] <= limit:
            _, _, event = heapq.heappop(event_queue)
            cash += float(event.get("cash_delta", 0.0))
            exposure += float(event.get("exposure_delta", 0.0))
            exposure = max(0.0, exposure)
            if event["type"] == "final_exit":
                open_symbols.discard(str(event["symbol"]))
            record_event(event)

    for candidate in sorted(candidates, key=lambda item: (timestamp_key(item.entry_datetime), -float(item.signal_rsi), item.symbol)):
        process_events(candidate.entry_datetime)

        if candidate.symbol in open_symbols:
            rejected.append(
                {
                    "symbol": candidate.symbol,
                    "entry_date": format_dt(candidate.entry_datetime),
                    "reason": "Symbol already has an open position",
                }
            )
            continue

        equity = cash + exposure
        sizing = calculate_position_size(
            total_capital=equity,
            risk_per_trade_pct=risk_per_trade_pct,
            max_position_pct=max_position_pct,
            entry_price=candidate.entry_price,
            stop_price=apply_sell_slippage(candidate.stop_price, slippage_pct),
            available_cash=cash,
            current_exposure=exposure,
            max_total_exposure_pct=max_total_exposure_pct,
            commission_pct=commission_pct,
        )
        if sizing is None:
            rejected.append(
                {
                    "symbol": candidate.symbol,
                    "entry_date": format_dt(candidate.entry_datetime),
                    "reason": "Insufficient cash, exposure capacity, or risk budget",
                }
            )
            continue

        trade, execution = create_trade_from_candidate(
            candidate=candidate,
            sizing=sizing,
            total_capital=total_capital,
            commission_pct=commission_pct,
            slippage_pct=slippage_pct,
            partial_exit_qty_pct=partial_exit_qty_pct,
            partial_exit_profit_pct=partial_exit_profit_pct,
            partial_stop_profit_pct=partial_stop_profit_pct,
            trade_management_enabled=trade_management_enabled,
            trade_management_targets=trade_management_targets,
            rsi_exit_below=rsi_exit_below,
            rsi_exit_trail_points=rsi_exit_trail_points,
            supertrend_exit_enabled=supertrend_exit_enabled,
            end_datetime=end_datetime,
            starting_cash=cash,
        )
        entry_value = execution["entry_value"]
        entry_fee = execution["entry_fee"]
        cash -= entry_value + entry_fee
        exposure += entry_value
        open_symbols.add(candidate.symbol)

        trades.append(trade)

        record_event(
            {
                "datetime": candidate.entry_datetime,
                "symbol": candidate.symbol,
                "type": "entry",
            }
        )

        for p_ev in execution["exit_info"].get("partial_exit_events", []):
            p_val = p_ev["quantity"] * p_ev["price"]
            p_fee = calculate_fee(p_val, commission_pct)
            p_cost = p_ev["quantity"] * candidate.entry_price
            schedule_event(
                {
                    "datetime": p_ev["datetime"],
                    "symbol": candidate.symbol,
                    "type": "partial_exit",
                    "cash_delta": p_val - p_fee,
                    "exposure_delta": -p_cost,
                }
            )

        final_cost = execution["final_exit_quantity"] * candidate.entry_price
        schedule_event(
            {
                "datetime": execution["exit_info"]["exit_datetime"],
                "symbol": candidate.symbol,
                "type": "final_exit",
                "cash_delta": execution["final_value"] - execution["exit_fee"],
                "exposure_delta": -final_cost,
            }
        )
        process_events(candidate.entry_datetime)

    process_events()
    return trades, portfolio_events, rejected


def simulate_all_candidate_trades(
    candidates: list[TradeCandidate],
    total_capital: float,
    risk_per_trade_pct: float,
    max_position_pct: float,
    commission_pct: float,
    slippage_pct: float,
    partial_exit_qty_pct: float = PARTIAL_EXIT_QTY_PCT,
    partial_exit_profit_pct: float = PARTIAL_EXIT_PROFIT_PCT,
    partial_stop_profit_pct: float = PARTIAL_STOP_PROFIT_PCT,
    trade_management_enabled: bool = False,
    trade_management_targets: list[dict[str, Any]] | None = None,
    rsi_exit_below: float = RSI_EXIT_BELOW,
    rsi_exit_trail_points: float = RSI_EXIT_TRAIL_POINTS,
    supertrend_exit_enabled: bool = SUPERTREND_EXIT_ENABLED,
    end_datetime: pd.Timestamp | None = None,
) -> list[Trade]:
    trades: list[Trade] = []
    open_until_by_symbol: dict[str, pd.Timestamp] = {}
    for candidate in sorted(candidates, key=lambda item: (timestamp_key(item.entry_datetime), -float(item.signal_rsi), item.symbol)):
        open_until = open_until_by_symbol.get(candidate.symbol)
        if open_until is not None and timestamp_key(open_until) > timestamp_key(candidate.entry_datetime):
            continue

        sizing = calculate_position_size(
            total_capital=total_capital,
            risk_per_trade_pct=risk_per_trade_pct,
            max_position_pct=max_position_pct,
            entry_price=candidate.entry_price,
            stop_price=apply_sell_slippage(candidate.stop_price, slippage_pct),
            available_cash=None,
            current_exposure=0.0,
            max_total_exposure_pct=100.0,
            commission_pct=commission_pct,
        )
        if sizing is None:
            sizing = calculate_all_trade_position_size(
                total_capital=total_capital,
                risk_per_trade_pct=risk_per_trade_pct,
                max_position_pct=max_position_pct,
                entry_price=candidate.entry_price,
                stop_price=apply_sell_slippage(candidate.stop_price, slippage_pct),
                commission_pct=commission_pct,
            )
        if sizing is None:
            continue

        trade, execution = create_trade_from_candidate(
            candidate=candidate,
            sizing=sizing,
            total_capital=total_capital,
            commission_pct=commission_pct,
            slippage_pct=slippage_pct,
            partial_exit_qty_pct=partial_exit_qty_pct,
            partial_exit_profit_pct=partial_exit_profit_pct,
            partial_stop_profit_pct=partial_stop_profit_pct,
            trade_management_enabled=trade_management_enabled,
            trade_management_targets=trade_management_targets,
            rsi_exit_below=rsi_exit_below,
            rsi_exit_trail_points=rsi_exit_trail_points,
            supertrend_exit_enabled=supertrend_exit_enabled,
            end_datetime=end_datetime,
            starting_cash=total_capital,
        )
        trades.append(trade)
        open_until_by_symbol[candidate.symbol] = execution["exit_info"]["exit_datetime"]

    return trades


def create_trade_from_candidate(
    candidate: TradeCandidate,
    sizing: dict[str, float],
    total_capital: float,
    commission_pct: float,
    slippage_pct: float,
    partial_exit_qty_pct: float = PARTIAL_EXIT_QTY_PCT,
    partial_exit_profit_pct: float = PARTIAL_EXIT_PROFIT_PCT,
    partial_stop_profit_pct: float = PARTIAL_STOP_PROFIT_PCT,
    trade_management_enabled: bool = False,
    trade_management_targets: list[dict[str, Any]] | None = None,
    rsi_exit_below: float = RSI_EXIT_BELOW,
    rsi_exit_trail_points: float = RSI_EXIT_TRAIL_POINTS,
    supertrend_exit_enabled: bool = SUPERTREND_EXIT_ENABLED,
    end_datetime: pd.Timestamp | None = None,
    starting_cash: float | None = None,
) -> tuple[Trade, dict[str, Any]]:
    quantity = int(sizing["quantity"])
    exit_info = find_exit(
        monthly=candidate.monthly,
        daily=candidate.daily,
        start_index=candidate.entry_index,
        stop_price=candidate.stop_price,
        target_price=candidate.target_price,
        entry_price=candidate.entry_price,
        quantity=quantity,
        partial_exit_qty_pct=partial_exit_qty_pct,
        partial_exit_profit_pct=partial_exit_profit_pct,
        partial_stop_profit_pct=partial_stop_profit_pct,
        trade_management_enabled=trade_management_enabled,
        trade_management_targets=trade_management_targets,
        rsi_exit_below=rsi_exit_below,
        rsi_exit_trail_points=rsi_exit_trail_points,
        supertrend_exit_enabled=supertrend_exit_enabled,
        end_datetime=end_datetime,
        slippage_pct=slippage_pct,
    )

    entry_value = quantity * candidate.entry_price
    entry_fee = calculate_fee(entry_value, commission_pct)
    cash_basis = total_capital if starting_cash is None else starting_cash
    cash_after_entry = cash_basis - entry_value - entry_fee

    partial_exit_price = round_float(exit_info.get("partial_exit_price"))
    partial_exit_quantity = int(exit_info.get("partial_exit_quantity") or 0)
    final_exit_quantity = int(exit_info.get("final_exit_quantity", quantity))
    exit_price = float(exit_info["exit_price"])

    partial_events = exit_info.get("partial_exit_events", [])
    total_partial_fees = sum(calculate_fee(ev["quantity"] * ev["price"], commission_pct) for ev in partial_events)
    final_value = final_exit_quantity * exit_price
    exit_fee = calculate_fee(final_value, commission_pct) if final_exit_quantity > 0 else 0.0

    total_partial_pnl = float(exit_info.get("partial_pnl", 0.0))
    final_gross_pnl = final_exit_quantity * (exit_price - candidate.entry_price)
    gross_pnl = total_partial_pnl + final_gross_pnl
    total_fees = entry_fee + total_partial_fees + exit_fee
    pnl = gross_pnl - total_fees
    return_pct = (pnl / entry_value) * 100 if entry_value else 0.0
    portfolio_return_pct = (pnl / total_capital) * 100 if total_capital else 0.0
    r_multiple = pnl / sizing["actual_risk"] if sizing["actual_risk"] > 0 else 0.0

    trade = Trade(
        symbol=candidate.symbol,
        signal_month=month_label(candidate.signal_datetime),
        entry_month=month_label(candidate.entry_datetime),
        signal_rsi=candidate.signal_rsi,
        signal_close_position_pct=candidate.signal_close_position_pct,
        signal_return_pct=candidate.signal_return_pct,
        roc6_pct=candidate.roc6_pct,
        close_above_sma12_pct=candidate.close_above_sma12_pct,
        signal_supertrend=candidate.signal_supertrend,
        signal_supertrend_direction=candidate.signal_supertrend_direction,
        entry_gap_pct=candidate.entry_gap_pct,
        entry_date=format_dt(candidate.entry_datetime),
        entry_price=round(candidate.entry_price, 4),
        swing_date=format_dt(candidate.swing_datetime),
        swing_low=candidate.swing_low,
        swing_window=candidate.swing_window,
        swing_buffer_pct=candidate.swing_buffer_pct,
        stop_distance_pct=candidate.stop_distance_pct,
        stop_price=candidate.stop_price,
        target_price=round(candidate.target_price, 4),
        partial_exit_qty_pct=round(partial_exit_qty_pct, 4),
        partial_exit_profit_pct=round(partial_exit_profit_pct, 4),
        partial_exit_date=format_optional_dt(exit_info.get("partial_exit_datetime")),
        partial_exit_price=partial_exit_price,
        partial_exit_quantity=partial_exit_quantity,
        partial_pnl=round(total_partial_pnl - total_partial_fees, 2),
        stop_after_partial=round_float(exit_info.get("stop_after_partial")),
        final_exit_quantity=final_exit_quantity,
        quantity=quantity,
        position_value=round(entry_value, 2),
        planned_risk=round(sizing["planned_risk"], 2),
        actual_risk=round(sizing["actual_risk"], 2),
        cash_after_entry=round(cash_after_entry, 2),
        entry_fee=round(entry_fee, 2),
        partial_exit_fee=round(total_partial_fees, 2),
        exit_fee=round(exit_fee, 2),
        total_fees=round(total_fees, 2),
        gross_pnl=round(gross_pnl, 2),
        exit_date=format_dt(exit_info["exit_datetime"]),
        exit_price=round(exit_price, 4),
        exit_reason=exit_info["reason"],
        exit_rsi=round_float(exit_info.get("exit_rsi")),
        return_pct=round(return_pct, 2),
        portfolio_return_pct=round(portfolio_return_pct, 4),
        r_multiple=round(r_multiple, 2),
        pnl=round(pnl, 2),
        bars_held=int(exit_info["exit_index"] - candidate.entry_index + 1),
        trade_management_enabled=bool(trade_management_enabled and exit_info.get("tm_plan")),
        trade_management_targets=exit_info.get("tm_plan"),
        trade_management_summary=exit_info.get("trade_management_summary"),
        trade_management_partial_booked=bool(partial_exit_quantity > 0),
        trade_management_booked_qty_pct=round((partial_exit_quantity / quantity) * 100, 2) if quantity > 0 else 0.0,
        trade_management_remaining_qty_pct=round((final_exit_quantity / quantity) * 100, 2) if quantity > 0 else 0.0,
        trade_management_weighted_return_pct=round(return_pct, 2),
        max_high_reached=exit_info.get("max_high_reached"),
        max_high_pct=exit_info.get("max_high_pct"),
        min_low_reached=exit_info.get("min_low_reached"),
        min_low_pct=exit_info.get("min_low_pct"),
    )
    execution = {
        "entry_value": entry_value,
        "entry_fee": entry_fee,
        "partial_exit_quantity": partial_exit_quantity,
        "partial_exit_fee": total_partial_fees,
        "final_exit_quantity": final_exit_quantity,
        "final_value": final_value,
        "exit_fee": exit_fee,
        "exit_info": exit_info,
    }
    return trade, execution


def candidate_to_raw_trade_dict(
    candidate: TradeCandidate,
    slippage_pct: float = SLIPPAGE_PCT,
    target_pct: float = 100.0,
    rsi_exit_below: float = RSI_EXIT_BELOW,
    rsi_exit_trail_points: float = RSI_EXIT_TRAIL_POINTS,
    supertrend_exit_enabled: bool = SUPERTREND_EXIT_ENABLED,
    end_datetime: pd.Timestamp | None = None,
) -> dict[str, Any]:
    exit_info = find_exit(
        monthly=candidate.monthly,
        daily=candidate.daily,
        start_index=candidate.entry_index,
        stop_price=candidate.stop_price,
        target_price=candidate.target_price,
        entry_price=candidate.entry_price,
        quantity=1,
        partial_exit_qty_pct=0.0,
        partial_exit_profit_pct=0.0,
        partial_stop_profit_pct=0.0,
        rsi_exit_below=rsi_exit_below,
        rsi_exit_trail_points=rsi_exit_trail_points,
        supertrend_exit_enabled=supertrend_exit_enabled,
        end_datetime=end_datetime,
        slippage_pct=slippage_pct,
    )
    exit_price = float(exit_info["exit_price"])
    return_pct = percent_change(exit_price, candidate.entry_price) or 0.0
    risk_delta = candidate.entry_price - candidate.stop_price
    r_mult = round((exit_price - candidate.entry_price) / risk_delta, 2) if risk_delta > 0 else 0.0
    entry_dt = candidate.entry_datetime
    exit_dt = exit_info["exit_datetime"]
    bars_held = 0
    if isinstance(entry_dt, (pd.Timestamp, datetime)) and isinstance(exit_dt, (pd.Timestamp, datetime)):
        bars_held = max(0, (pd.Timestamp(exit_dt) - pd.Timestamp(entry_dt)).days)

    return {
        "symbol": candidate.symbol,
        "signal_month": month_label(candidate.signal_datetime),
        "signal_date": format_dt(candidate.signal_datetime),
        "signal_datetime": candidate.signal_datetime.isoformat(),
        "entry_month": month_label(candidate.entry_datetime),
        "entry_date": format_dt(candidate.entry_datetime),
        "entry_datetime": candidate.entry_datetime.isoformat(),
        "signal_rsi": round_float(candidate.signal_rsi),
        "signal_close_position_pct": round_float(candidate.signal_close_position_pct),
        "signal_return_pct": round_float(candidate.signal_return_pct),
        "roc6_pct": round_float(candidate.roc6_pct),
        "close_above_sma12_pct": round_float(candidate.close_above_sma12_pct),
        "signal_supertrend": round_float(candidate.signal_supertrend),
        "signal_supertrend_direction": candidate.signal_supertrend_direction,
        "entry_gap_pct": round_float(candidate.entry_gap_pct),
        "entry_price": round_float(candidate.entry_price),
        "swing_date": format_dt(candidate.swing_datetime),
        "swing_low": round_float(candidate.swing_low),
        "swing_window": candidate.swing_window,
        "swing_buffer_pct": round_float(candidate.swing_buffer_pct),
        "stop_distance_pct": round_float(candidate.stop_distance_pct),
        "stop_price": round_float(candidate.stop_price),
        "target_price": round_float(candidate.target_price),
        "target_pct": round_float(target_pct),
        "exit_date": format_dt(exit_info["exit_datetime"]),
        "exit_datetime": exit_info["exit_datetime"].isoformat(),
        "exit_price": round_float(exit_price),
        "exit_reason": exit_info["reason"],
        "exit_rsi": round_float(exit_info.get("exit_rsi")),
        "return_pct": round_float(return_pct),
        "r_multiple": r_mult,
        "bars_held": bars_held,
        "max_high_reached": exit_info.get("max_high_reached"),
        "max_high_pct": exit_info.get("max_high_pct"),
        "min_low_reached": exit_info.get("min_low_reached"),
        "min_low_pct": exit_info.get("min_low_pct"),
        "trade_management_summary": exit_info.get("trade_management_summary"),
    }


def normalize_raw_trade(raw: dict[str, Any]) -> dict[str, Any]:
    symbol = str(raw.get("symbol") or raw.get("company") or raw.get("ticker") or raw.get("tradingsymbol") or "").strip().upper()
    entry_date_str = str(raw.get("entry_date") or raw.get("entry_datetime") or raw.get("entry_time") or raw.get("date") or "")
    if len(entry_date_str) >= 10:
        entry_date_clean = entry_date_str[:10]
    else:
        entry_date_clean = entry_date_str

    signal_date_str = str(raw.get("signal_date") or raw.get("signal_datetime") or raw.get("signal_month") or entry_date_clean)
    if len(signal_date_str) >= 10:
        signal_date_clean = signal_date_str[:10]
    else:
        signal_date_clean = signal_date_str

    entry_price = float(raw.get("entry_price") or raw.get("entry") or raw.get("entry_open") or raw.get("buy_price") or raw.get("price") or 0.0)
    stop_price = float(raw.get("stop_price") or raw.get("Stoploss") or raw.get("stop") or raw.get("sl") or (entry_price * 0.9 if entry_price > 0 else 0.0))
    target_price = float(raw.get("target_price") or raw.get("Target") or raw.get("target") or raw.get("tp") or (entry_price * 2.0 if entry_price > 0 else 0.0))

    stop_distance_pct = raw.get("stop_distance_pct") or raw.get("stop_pct") or raw.get("stop_distance")
    if stop_distance_pct is None and entry_price > 0 and stop_price > 0:
        stop_distance_pct = ((entry_price - stop_price) / entry_price) * 100
    stop_distance_pct = float(stop_distance_pct or 10.0)

    exit_date_str = str(raw.get("exit_date") or raw.get("exit_datetime") or raw.get("exit_time") or entry_date_clean)
    if len(exit_date_str) >= 10:
        exit_date_clean = exit_date_str[:10]
    else:
        exit_date_clean = exit_date_str

    exit_price = float(raw.get("exit_price") or raw.get("exit") or raw.get("sell_price") or entry_price)
    exit_reason = str(raw.get("exit_reason") or raw.get("reason") or ("Target" if raw.get("target_hit") else ("Stop Loss" if raw.get("stoploss_hit") else "Exit")))

    ret_pct = raw.get("return_pct") or raw.get("pnl_pct")
    if ret_pct is None and entry_price > 0:
        ret_pct = ((exit_price - entry_price) / entry_price) * 100
    ret_pct = float(ret_pct or 0.0)

    r_mult = raw.get("r_multiple")
    if r_mult is None and entry_price > stop_price and stop_price > 0:
        r_mult = round((exit_price - entry_price) / (entry_price - stop_price), 2)
    r_mult = float(r_mult or 0.0)

    rsi_val = raw.get("signal_rsi") if raw.get("signal_rsi") is not None else (raw.get("rsi") or raw.get("RSI") or 60.0)
    close_pos_val = raw.get("signal_close_position_pct") if raw.get("signal_close_position_pct") is not None else (raw.get("close_pos") or raw.get("close_position_pct") or 80.0)
    sig_ret_val = raw.get("signal_return_pct") if raw.get("signal_return_pct") is not None else (raw.get("signal_return") or raw.get("candle_return_pct") or 5.0)
    roc6_val = raw.get("roc6_pct") if raw.get("roc6_pct") is not None else (raw.get("roc6") or raw.get("roc_6") or 15.0)
    sma12_val = raw.get("close_above_sma12_pct") if raw.get("close_above_sma12_pct") is not None else (raw.get("above_sma12") or raw.get("sma12_pct") or 10.0)

    max_high = raw.get("max_high_reached") or raw.get("max_high")
    if max_high is None:
        max_high = max(entry_price, exit_price) if ret_pct > 0 else entry_price
    max_high = float(max_high)

    max_high_pct = raw.get("max_high_pct")
    if max_high_pct is None and entry_price > 0:
        max_high_pct = ((max_high - entry_price) / entry_price) * 100
    max_high_pct = float(max_high_pct or max(0.0, ret_pct))

    min_low = raw.get("min_low_reached") or raw.get("min_low")
    if min_low is None:
        min_low = min(entry_price, exit_price) if ret_pct < 0 else entry_price
    min_low = float(min_low)

    min_low_pct = raw.get("min_low_pct")
    if min_low_pct is None and entry_price > 0:
        min_low_pct = ((min_low - entry_price) / entry_price) * 100
    min_low_pct = float(min_low_pct or min(0.0, ret_pct))

    return {
        "symbol": symbol,
        "signal_month": str(raw.get("signal_month") or signal_date_clean[:7]),
        "signal_date": signal_date_clean,
        "entry_month": str(raw.get("entry_month") or entry_date_clean[:7]),
        "entry_date": entry_date_clean,
        "signal_rsi": float(rsi_val),
        "signal_close_position_pct": float(close_pos_val),
        "signal_return_pct": float(sig_ret_val),
        "roc6_pct": float(roc6_val),
        "close_above_sma12_pct": float(sma12_val),
        "signal_supertrend": float(raw.get("signal_supertrend") or raw.get("supertrend") or 0.0),
        "signal_supertrend_direction": str(raw.get("signal_supertrend_direction") or raw.get("trend") or "Green"),
        "entry_gap_pct": float(raw.get("entry_gap_pct") or raw.get("entry_gap") or 0.0),
        "entry_price": entry_price,
        "swing_date": str(raw.get("swing_date") or raw.get("swing_time") or signal_date_clean),
        "swing_low": float(raw.get("swing_low") or raw.get("swing") or stop_price),
        "swing_window": int(raw.get("swing_window") or 10),
        "swing_buffer_pct": float(raw.get("swing_buffer_pct") or 0.5),
        "stop_distance_pct": round(stop_distance_pct, 2),
        "stop_price": stop_price,
        "target_price": target_price,
        "exit_date": exit_date_clean,
        "exit_price": exit_price,
        "exit_reason": exit_reason,
        "exit_rsi": round_float(raw.get("exit_rsi")),
        "return_pct": round(ret_pct, 2),
        "r_multiple": round(r_mult, 2),
        "bars_held": int(raw.get("bars_held") or raw.get("days_held") or 0),
        "partial_exit_date": raw.get("partial_exit_date"),
        "partial_exit_price": round_float(raw.get("partial_exit_price")),
        "partial_exit_quantity": int(raw.get("partial_exit_quantity") or 0),
        "final_exit_quantity": int(raw.get("final_exit_quantity") or 0),
        "max_high_reached": max_high,
        "max_high_pct": round(max_high_pct, 2),
        "min_low_reached": min_low,
        "min_low_pct": round(min_low_pct, 2),
        "trade_management_summary": raw.get("trade_management_summary"),
        "trade_management_targets": raw.get("trade_management_targets"),
    }


def save_raw_trades_file(
    raw_trades: list[dict[str, Any]],
    filename: str = "raw_trades.json",
    metadata: dict[str, Any] | None = None,
) -> Path:
    out_dir = Path("saved_trades")
    out_dir.mkdir(exist_ok=True)
    if not filename.endswith(".json"):
        filename += ".json"
    target = out_dir / filename
    payload = {
        "raw_trades": raw_trades,
        "count": len(raw_trades),
        "exported_at": datetime.now().isoformat(),
        "metadata": metadata or {},
    }
    with open(target, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    if filename == "raw_trades.json":
        with open("raw_trades.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    return target


def load_raw_trades_file(filename: str = "raw_trades.json") -> dict[str, Any]:
    candidates_paths = [
        Path(filename),
        Path("saved_trades") / filename,
        Path("saved_trades") / f"{filename}.json",
    ]
    target_path = None
    for p in candidates_paths:
        if p.exists() and p.is_file():
            target_path = p
            break

    if not target_path:
        raise FileNotFoundError(f"Saved trades file not found: {filename}")

    with open(target_path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)

    raw_items = []
    if isinstance(data, list):
        raw_items = data
    elif isinstance(data, dict):
        raw_items = data.get("raw_trades") or data.get("signals") or data.get("trades") or []

    normalized = [normalize_raw_trade(item) for item in raw_items]
    return {
        "filename": target_path.name,
        "count": len(normalized),
        "raw_trades": normalized,
        "metadata": data.get("metadata") or data.get("settings") if isinstance(data, dict) else {},
    }


def list_saved_trade_files() -> list[dict[str, Any]]:
    files = []
    seen = set()
    scan_paths = [Path("."), Path("saved_trades")]
    for d in scan_paths:
        if d.exists() and d.is_dir():
            for p in d.glob("*.json"):
                if p.is_file() and p.name not in seen and not p.name.startswith("package"):
                    seen.add(p.name)
                    stat = p.stat()
                    files.append({
                        "filename": p.name,
                        "size_kb": round(stat.st_size / 1024, 1),
                        "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                        "path": str(p),
                    })
    files.sort(key=lambda x: x["modified"], reverse=True)
    return files


def filter_raw_trades(
    raw_trades: list[dict[str, Any]],
    universe: str = "all",
    symbols: list[str] | None = None,
    all_symbols: bool = True,
    start_date: date | None = None,
    end_date: date | None = None,
    min_rsi: float = 0.0,
    max_rsi: float = 100.0,
    min_signal_close_position_pct: float = 0.0,
    min_signal_return_pct: float = -1000.0,
    min_roc6_pct: float = -10000.0,
    min_close_above_sma12_pct: float = -10000.0,
    max_entry_gap_pct: float = 1000.0,
    min_stop_distance_pct: float = 0.0,
    max_stop_distance_pct: float = 1000.0,
    supertrend_direction: str = "Green",
    allowed_symbols: set[str] | None = None,
) -> list[dict[str, Any]]:
    filtered: list[dict[str, Any]] = []

    start_str = start_date.isoformat() if start_date else None
    end_str = end_date.isoformat() if end_date else None
    symbols_set = set(symbols) if (symbols and (universe == "custom" or not all_symbols)) else None

    for item in raw_trades:
        sym = item.get("symbol", "")
        if universe != "all" and not all_symbols:
            if allowed_symbols is not None and sym not in allowed_symbols:
                continue
            if symbols_set is not None and sym not in symbols_set:
                continue

        entry_date_str = item.get("entry_date", "")[:10]
        if start_str and entry_date_str and entry_date_str < start_str:
            continue
        if end_str and entry_date_str and entry_date_str > end_str:
            continue

        rsi = float(item.get("signal_rsi") or 0.0)
        if rsi < min_rsi or rsi > max_rsi:
            continue

        close_pos = float(item.get("signal_close_position_pct") or 0.0)
        if close_pos < min_signal_close_position_pct:
            continue

        sig_ret = float(item.get("signal_return_pct") or 0.0)
        if sig_ret < min_signal_return_pct:
            continue

        roc6 = float(item.get("roc6_pct") or 0.0)
        if roc6 < min_roc6_pct:
            continue

        above_sma12 = float(item.get("close_above_sma12_pct") or 0.0)
        if above_sma12 < min_close_above_sma12_pct:
            continue

        gap = float(item.get("entry_gap_pct") or 0.0)
        if gap > max_entry_gap_pct:
            continue

        stop_dist = float(item.get("stop_distance_pct") or 0.0)
        if stop_dist < min_stop_distance_pct or stop_dist > max_stop_distance_pct:
            continue

        if supertrend_direction and supertrend_direction.lower() != "all":
            trend = str(item.get("signal_supertrend_direction") or "Green").lower()
            if trend != supertrend_direction.lower():
                continue

        filtered.append(item)

    return filtered


def evaluate_trade_outcome_from_raw(
    candidate: dict[str, Any],
    quantity: int,
    entry_price: float,
    stop_price: float,
    commission_pct: float,
    slippage_pct: float,
    total_capital: float,
    actual_risk: float,
    tm_plan: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    entry_date_str = str(candidate.get("entry_date", ""))
    exit_date_str = str(candidate.get("exit_date") or entry_date_str)
    raw_exit_price = float(candidate.get("exit_price") or entry_price)
    raw_exit_reason = str(candidate.get("exit_reason") or "Exit")
    max_high_pct = float(candidate.get("max_high_pct") if candidate.get("max_high_pct") is not None else max(0.0, float(candidate.get("return_pct") or 0.0)))

    entry_val = quantity * entry_price
    entry_fee = calculate_fee(entry_val, commission_pct)

    if not tm_plan:
        final_val = quantity * raw_exit_price
        exit_fee = calculate_fee(final_val, commission_pct)
        gross_pnl = quantity * (raw_exit_price - entry_price)
        total_fees = entry_fee + exit_fee
        net_pnl = gross_pnl - total_fees
        ret_pct = (net_pnl / entry_val) * 100 if entry_val > 0 else 0.0
        port_ret_pct = (net_pnl / total_capital) * 100 if total_capital > 0 else 0.0
        r_mult = round(net_pnl / actual_risk, 2) if actual_risk > 0 else 0.0

        return {
            "entry_val": entry_val,
            "entry_fee": entry_fee,
            "final_exit_quantity": quantity,
            "final_exit_price": raw_exit_price,
            "final_exit_date": exit_date_str,
            "final_exit_reason": raw_exit_reason,
            "exit_fee": exit_fee,
            "partial_exit_fee": 0.0,
            "partial_exit_events": [],
            "partial_exit_quantity": 0,
            "partial_exit_price": None,
            "partial_exit_date": None,
            "partial_pnl": 0.0,
            "stop_after_partial": None,
            "gross_pnl": gross_pnl,
            "total_fees": total_fees,
            "net_pnl": net_pnl,
            "ret_pct": ret_pct,
            "port_ret_pct": port_ret_pct,
            "r_mult": r_mult,
            "tm_summary": None,
            "tm_targets": None,
            "tm_booked_any": False,
        }

    remaining_qty = quantity
    active_stop = stop_price
    partial_events: list[dict[str, Any]] = []
    total_booked_pnl = 0.0
    total_partial_fees = 0.0
    tm_booked_any = False

    legs_copy = [dict(leg) for leg in tm_plan]
    
    symbol = candidate.get("symbol")
    is_trailed_stop_hit = False
    final_exit_date_str = exit_date_str
    final_exit_price = raw_exit_price
    final_exit_reason = raw_exit_reason
    final_exit_qty = remaining_qty

    if symbol:
        try:
            # Bug fix: Use actual daily chronological data instead of max_high_pct lookahead
            daily_df = _load_ohlcv_cached(symbol, "daily")
            entry_ts = pd.Timestamp(entry_date_str)
            
            # Fast-path exit date might be a string, convert to timestamp
            exit_ts = pd.Timestamp(exit_date_str)

            # Filter data strictly for trade duration
            # Ensure timezone naive for consistent comparison
            entry_ns = entry_ts.tz_localize(None).value if entry_ts.tzinfo else entry_ts.value
            exit_ns = exit_ts.tz_localize(None).value if exit_ts.tzinfo else exit_ts.value
            
            dt_ns = daily_df["datetime_ns"].to_numpy() if "datetime_ns" in daily_df else daily_df["datetime"].to_numpy(dtype="datetime64[ns]").view(np.int64)
            start_pos = int(np.searchsorted(dt_ns, entry_ns))
            end_pos = int(np.searchsorted(dt_ns, exit_ns, side="right"))
            
            trade_daily = daily_df.iloc[start_pos:end_pos]

            for row in trade_daily.itertuples(index=False):
                day_high = float(row.high)
                day_low = float(row.low)
                dt_str = row.datetime.strftime("%Y-%m-%d")

                lowest_target = min((leg["trigger_price"] for leg in legs_copy if not leg.get("hit")), default=float("inf"))
                highest_possible_stop = max((leg["stoploss_price"] for leg in legs_copy if day_high >= leg["trigger_price"]), default=active_stop)
                
                collision_handled = False
                if day_high >= lowest_target and day_low <= highest_possible_stop:
                    intraday_df = _load_intraday_cached(symbol)
                    if intraday_df is not None:
                        start_dt = pd.Timestamp(dt_str)
                        if intraday_df["datetime"].dt.tz is not None:
                            start_dt = start_dt.tz_localize(intraday_df["datetime"].dt.tz)
                        end_dt = start_dt + pd.Timedelta(days=1)
                        day_intraday = intraday_df[(intraday_df["datetime"] >= start_dt) & (intraday_df["datetime"] < end_dt)]
                        if not day_intraday.empty:
                            collision_handled = True
                            for i, i_row in enumerate(day_intraday.itertuples(index=False)):
                                i_high = float(i_row.high)
                                i_low = float(i_row.low)
                                
                                for leg in legs_copy:
                                    if not leg.get("hit") and i_high >= leg["trigger_price"]:
                                        leg["hit"] = True
                                        leg_qty = min(remaining_qty, leg["planned_qty"])
                                        if leg_qty > 0:
                                            leg_price = leg["trigger_price"]
                                            leg_val = leg_qty * leg_price
                                            leg_fee = calculate_fee(leg_val, commission_pct)
                                            leg_pnl = leg_qty * (leg_price - entry_price)
                                            remaining_qty -= leg_qty
                                            total_booked_pnl += leg_pnl
                                            total_partial_fees += leg_fee
                                            tm_booked_any = True
                                            partial_events.append(
                                                {
                                                    "date": dt_str,
                                                    "quantity": leg_qty,
                                                    "price": leg_price,
                                                    "fee": leg_fee,
                                                    "val": leg_val,
                                                    "cost": leg_qty * entry_price,
                                                    "pnl": leg_pnl,
                                                }
                                            )
                                        if leg["stoploss_price"] > active_stop:
                                            active_stop = leg["stoploss_price"]
                                            
                                if i_low <= active_stop:
                                    is_trailed_stop_hit = True
                                    final_exit_date_str = dt_str
                                    final_exit_price = active_stop
                                    if tm_booked_any or active_stop > stop_price:
                                        final_exit_reason = "Trade Mgmt Breakeven" if abs(active_stop - entry_price) / entry_price < 0.002 else "Trade Mgmt Stoploss"
                                    else:
                                        final_exit_reason = "Stop Loss"
                                    break
                            
                            if is_trailed_stop_hit or remaining_qty <= 0:
                                break # Breaks out of the daily loop too!
                                
                if not collision_handled:
                    # 1. Check TM triggers (evaluating high first, preserving Phase 4 behavior)
                    for leg in legs_copy:
                        if not leg.get("hit") and day_high >= leg["trigger_price"]:
                            leg["hit"] = True
                            leg_qty = min(remaining_qty, leg["planned_qty"])
                            if leg_qty > 0:
                                leg_price = leg["trigger_price"]
                                leg_val = leg_qty * leg_price
                                leg_fee = calculate_fee(leg_val, commission_pct)
                                leg_pnl = leg_qty * (leg_price - entry_price)
                                remaining_qty -= leg_qty
                                total_booked_pnl += leg_pnl
                                total_partial_fees += leg_fee
                                tm_booked_any = True
                                partial_events.append(
                                    {
                                        "date": dt_str,
                                        "quantity": leg_qty,
                                        "price": leg_price,
                                        "fee": leg_fee,
                                        "val": leg_val,
                                        "cost": leg_qty * entry_price,
                                        "pnl": leg_pnl,
                                    }
                                )
                            if leg["stoploss_price"] > active_stop:
                                active_stop = leg["stoploss_price"]
                    
                    # 2. Check active stop
                    if day_low <= active_stop:
                        is_trailed_stop_hit = True
                        final_exit_date_str = dt_str
                        final_exit_price = active_stop
                        if tm_booked_any or active_stop > stop_price:
                            final_exit_reason = "Trade Mgmt Breakeven" if abs(active_stop - entry_price) / entry_price < 0.002 else "Trade Mgmt Stoploss"
                        else:
                            final_exit_reason = "Stop Loss"
                        break

            if remaining_qty <= 0 and tm_booked_any:
                final_exit_qty = 0
                final_exit_date_str = partial_events[-1]["date"]
                final_exit_reason = "Trade Mgmt Booked"
                final_exit_price = legs_copy[-1]["trigger_price"]
            elif is_trailed_stop_hit:
                final_exit_qty = remaining_qty
                # final_exit_date_str is already set to the trigger day
            else:
                final_exit_qty = remaining_qty
                # Fallback to original exit if stop wasn't hit
                final_exit_date_str = exit_date_str
                final_exit_price = raw_exit_price
                final_exit_reason = raw_exit_reason

        except (FileNotFoundError, ValueError):
            # Fallback if data is missing, we just don't apply TM to be safe,
            # or we could apply the old buggy logic, but better to skip TM
            # to preserve chronological safety.
            final_exit_qty = remaining_qty

    first_p = partial_events[0] if partial_events else {}
    final_val = final_exit_qty * final_exit_price
    final_fee = calculate_fee(final_val, commission_pct) if final_exit_qty > 0 else 0.0
    final_pnl = final_exit_qty * (final_exit_price - entry_price)
    gross_pnl = total_booked_pnl + final_pnl
    total_fees = entry_fee + total_partial_fees + final_fee
    net_pnl = gross_pnl - total_fees
    ret_pct = (net_pnl / entry_val) * 100 if entry_val > 0 else 0.0
    port_ret_pct = (net_pnl / total_capital) * 100 if total_capital > 0 else 0.0
    r_mult = round(net_pnl / actual_risk, 2) if actual_risk > 0 else 0.0

    return {
        "entry_val": entry_val,
        "entry_fee": entry_fee,
        "final_exit_quantity": final_exit_qty,
        "final_exit_price": final_exit_price,
        "final_exit_date": final_exit_date_str,
        "final_exit_reason": final_exit_reason,
        "exit_fee": final_fee,
        "partial_exit_fee": round(total_partial_fees, 2),
        "partial_exit_events": partial_events,
        "partial_exit_quantity": sum(e["quantity"] for e in partial_events),
        "partial_exit_price": first_p.get("price"),
        "partial_exit_date": first_p.get("date"),
        "partial_pnl": round(total_booked_pnl - total_partial_fees, 2),
        "stop_after_partial": active_stop if (tm_booked_any or active_stop > stop_price) else None,
        "gross_pnl": round(gross_pnl, 2),
        "total_fees": round(total_fees, 2),
        "net_pnl": round(net_pnl, 2),
        "ret_pct": round(ret_pct, 2),
        "port_ret_pct": round(port_ret_pct, 4),
        "r_mult": r_mult,
        "tm_summary": build_tm_summary(legs_copy),
        "tm_targets": legs_copy,
        "tm_booked_any": tm_booked_any,
    }


def simulate_portfolio_from_raw_trades(
    raw_trades: list[dict[str, Any]],
    total_capital: float,
    risk_per_trade_pct: float,
    max_position_pct: float,
    max_total_exposure_pct: float,
    commission_pct: float,
    slippage_pct: float,
    selected_symbols_count: int,
    skipped_count: int,
    universe_info: dict[str, Any],
    settings: dict[str, Any],
    trade_management_enabled: bool = False,
    trade_management_targets: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()

    cash = float(total_capital)
    exposure = 0.0
    pending_cash_by_date: dict[int, float] = {}
    event_queue: list[tuple[int, int, dict[str, Any]]] = []
    event_sequence = 0
    open_symbols: set[str] = set()
    trades: list[Trade] = []
    portfolio_events: list[dict[str, Any]] = []
    rejected_candidates: list[dict[str, str]] = []

    def record_event(event: dict[str, Any]) -> None:
        total_pending = sum(pending_cash_by_date.values())
        portfolio_events.append(
            {
                "datetime": None,
                "date": event["date"],
                "symbol": event.get("symbol"),
                "type": event["type"],
                "cash": round(cash, 2),
                "exposure": round(exposure, 2),
                "equity": round(cash + total_pending + exposure, 2),
                "cumulative_pnl": round((cash + total_pending + exposure) - total_capital, 2),
            }
        )

    def schedule_event(event: dict[str, Any], dt_str: str) -> None:
        nonlocal event_sequence
        event_sequence += 1
        dt_clean = dt_str[:10].replace("-", "")
        ts_val = int(dt_clean) if dt_clean.isdigit() else 0
        heapq.heappush(event_queue, (ts_val, event_sequence, event))

    def process_events(until_dt_str: str | None = None) -> None:
        nonlocal cash, exposure
        until_val = (
            int(until_dt_str[:10].replace("-", ""))
            if (until_dt_str and until_dt_str[:10].replace("-", "").isdigit())
            else None
        )
        
        # Flush pending cash from strictly previous days
        for d_val in list(pending_cash_by_date.keys()):
            if until_val is None or d_val < until_val:
                cash += pending_cash_by_date[d_val]
                del pending_cash_by_date[d_val]

        while event_queue:
            if until_val is not None and event_queue[0][0] > until_val:
                break
            ev_date_val, _, ev = heapq.heappop(event_queue)
            ev_type = ev["type"]
            ev_symbol = ev.get("symbol")
            if ev_type in ("partial_exit", "final_exit"):
                if until_val is not None and ev_date_val == until_val:
                    # Released cash on the same day goes to pending
                    pending_cash_by_date[ev_date_val] = pending_cash_by_date.get(ev_date_val, 0.0) + ev["cash_delta"]
                else:
                    cash += ev["cash_delta"]
                    
                exposure += ev["exposure_delta"]
                if ev_type == "final_exit" and ev_symbol in open_symbols:
                    open_symbols.remove(ev_symbol)
                record_event(ev)

    sorted_trades = sorted(raw_trades, key=lambda item: (item.get("entry_date", ""), -float(item.get("signal_rsi") or 0.0), item.get("symbol", "")))

    for candidate in sorted_trades:
        entry_date_str = str(candidate.get("entry_date", ""))
        process_events(entry_date_str)

        symbol = candidate["symbol"]
        if symbol in open_symbols:
            rejected_candidates.append(
                {
                    "symbol": symbol,
                    "entry_date": entry_date_str,
                    "reason": "Symbol already has an open position",
                }
            )
            continue

        total_pending = sum(pending_cash_by_date.values())
        equity = cash + total_pending + exposure
        entry_price = float(candidate.get("entry_price") or 0.0)
        stop_price = float(candidate.get("stop_price") or 0.0)
        exit_rsi = candidate.get("exit_rsi")

        if entry_price <= 0:
            continue

        effective_stop = apply_sell_slippage(stop_price, slippage_pct)
        sizing = calculate_position_size(
            total_capital=equity,
            risk_per_trade_pct=risk_per_trade_pct,
            max_position_pct=max_position_pct,
            entry_price=entry_price,
            stop_price=effective_stop,
            available_cash=cash,
            current_exposure=exposure,
            max_total_exposure_pct=max_total_exposure_pct,
            commission_pct=commission_pct,
        )

        if sizing is None:
            rejected_candidates.append(
                {
                    "symbol": symbol,
                    "entry_date": entry_date_str,
                    "reason": "Insufficient cash, exposure capacity, or risk budget",
                }
            )
            continue

        quantity = int(sizing["quantity"])
        tm_plan = (
            normalize_tm_plan(trade_management_targets, entry_price, quantity)
            if (trade_management_enabled and trade_management_targets)
            else None
        )

        outcome = evaluate_trade_outcome_from_raw(
            candidate=candidate,
            quantity=quantity,
            entry_price=entry_price,
            stop_price=stop_price,
            commission_pct=commission_pct,
            slippage_pct=slippage_pct,
            total_capital=total_capital,
            actual_risk=float(sizing["actual_risk"]),
            tm_plan=tm_plan,
        )

        entry_val = outcome["entry_val"]
        entry_fee = outcome["entry_fee"]
        cash_after_entry = cash - entry_val - entry_fee

        trade = Trade(
            symbol=symbol,
            signal_month=str(candidate.get("signal_month") or entry_date_str[:7]),
            entry_month=str(candidate.get("entry_month") or entry_date_str[:7]),
            signal_rsi=float(candidate.get("signal_rsi") or 0.0),
            signal_close_position_pct=float(candidate.get("signal_close_position_pct") or 100.0),
            signal_return_pct=float(candidate.get("signal_return_pct") or 0.0),
            roc6_pct=float(candidate.get("roc6_pct") or 0.0),
            close_above_sma12_pct=float(candidate.get("close_above_sma12_pct") or 0.0),
            signal_supertrend=float(candidate.get("signal_supertrend") or 0.0),
            signal_supertrend_direction=str(candidate.get("signal_supertrend_direction") or "Green"),
            entry_gap_pct=float(candidate.get("entry_gap_pct") or 0.0),
            entry_date=entry_date_str,
            entry_price=round(entry_price, 4),
            swing_date=str(candidate.get("swing_date") or entry_date_str),
            swing_low=float(candidate.get("swing_low") or stop_price),
            swing_window=int(candidate.get("swing_window") or 10),
            swing_buffer_pct=float(candidate.get("swing_buffer_pct") or 0.5),
            stop_distance_pct=float(candidate.get("stop_distance_pct") or 0.0),
            stop_price=round(stop_price, 4),
            target_price=round(float(candidate.get("target_price") or entry_price * 2), 4),
            partial_exit_qty_pct=0.0,
            partial_exit_profit_pct=0.0,
            partial_exit_date=outcome["partial_exit_date"],
            partial_exit_price=round_float(outcome["partial_exit_price"]),
            partial_exit_quantity=outcome["partial_exit_quantity"],
            partial_pnl=round(outcome["partial_pnl"], 2),
            stop_after_partial=round_float(outcome["stop_after_partial"]),
            final_exit_quantity=outcome["final_exit_quantity"],
            quantity=quantity,
            position_value=round(entry_val, 2),
            planned_risk=round(sizing["planned_risk"], 2),
            actual_risk=round(sizing["actual_risk"], 2),
            cash_after_entry=round(cash_after_entry, 2),
            entry_fee=round(entry_fee, 2),
            partial_exit_fee=round(outcome["partial_exit_fee"], 2),
            exit_fee=round(outcome["exit_fee"], 2),
            total_fees=round(outcome["total_fees"], 2),
            gross_pnl=round(outcome["gross_pnl"], 2),
            exit_date=outcome["final_exit_date"],
            exit_price=round(outcome["final_exit_price"], 4),
            exit_reason=outcome["final_exit_reason"],
            exit_rsi=round_float(exit_rsi),
            return_pct=round(outcome["ret_pct"], 2),
            portfolio_return_pct=round(outcome["port_ret_pct"], 4),
            r_multiple=round(outcome["r_mult"], 2),
            pnl=round(outcome["net_pnl"], 2),
            bars_held=int(candidate.get("bars_held") or 0),
            trade_management_enabled=bool(trade_management_enabled and tm_plan),
            trade_management_targets=outcome["tm_targets"],
            trade_management_summary=outcome["tm_summary"],
            trade_management_partial_booked=outcome["tm_booked_any"],
            trade_management_booked_qty_pct=round((outcome["partial_exit_quantity"] / quantity) * 100, 2) if quantity > 0 else 0.0,
            trade_management_remaining_qty_pct=round((outcome["final_exit_quantity"] / quantity) * 100, 2) if quantity > 0 else 0.0,
            trade_management_weighted_return_pct=round(outcome["ret_pct"], 2),
            max_high_reached=round_float(candidate.get("max_high_reached")),
            max_high_pct=round_float(candidate.get("max_high_pct")),
            min_low_reached=round_float(candidate.get("min_low_reached")),
            min_low_pct=round_float(candidate.get("min_low_pct")),
        )

        cash -= entry_val + entry_fee
        exposure += entry_val
        open_symbols.add(symbol)
        trades.append(trade)

        record_event(
            {
                "datetime": None,
                "date": entry_date_str,
                "symbol": symbol,
                "type": "entry",
            }
        )

        for p_ev in outcome["partial_exit_events"]:
            schedule_event(
                {
                    "datetime": None,
                    "date": p_ev["date"],
                    "symbol": symbol,
                    "type": "partial_exit",
                    "cash_delta": p_ev["val"] - p_ev["fee"],
                    "exposure_delta": -p_ev["cost"],
                },
                p_ev["date"],
            )

        final_cost = outcome["final_exit_quantity"] * entry_price
        final_val = outcome["final_exit_quantity"] * outcome["final_exit_price"]
        schedule_event(
            {
                "datetime": None,
                "date": outcome["final_exit_date"],
                "symbol": symbol,
                "type": "final_exit",
                "cash_delta": final_val - outcome["exit_fee"],
                "exposure_delta": -final_cost,
            },
            outcome["final_exit_date"],
        )
        process_events(entry_date_str)

    process_events()

    # Unconstrained simulation
    all_candidate_trades: list[Trade] = []
    open_until_by_sym: dict[str, str] = {}
    for candidate in sorted_trades:
        sym = candidate["symbol"]
        entry_date_str = str(candidate.get("entry_date", ""))
        open_until = open_until_by_sym.get(sym)
        if open_until is not None and open_until > entry_date_str:
            continue

        entry_price = float(candidate.get("entry_price") or 0.0)
        stop_price = float(candidate.get("stop_price") or 0.0)
        exit_rsi = candidate.get("exit_rsi")

        if entry_price <= 0:
            continue

        effective_stop = apply_sell_slippage(stop_price, slippage_pct)
        sizing = calculate_all_trade_position_size(
            total_capital=total_capital,
            risk_per_trade_pct=risk_per_trade_pct,
            max_position_pct=max_position_pct,
            entry_price=entry_price,
            stop_price=effective_stop,
            commission_pct=commission_pct,
        )
        if sizing is None:
            continue

        quantity = int(sizing["quantity"])
        tm_plan = (
            normalize_tm_plan(trade_management_targets, entry_price, quantity)
            if (trade_management_enabled and trade_management_targets)
            else None
        )

        outcome = evaluate_trade_outcome_from_raw(
            candidate=candidate,
            quantity=quantity,
            entry_price=entry_price,
            stop_price=stop_price,
            commission_pct=commission_pct,
            slippage_pct=slippage_pct,
            total_capital=total_capital,
            actual_risk=float(sizing["actual_risk"]),
            tm_plan=tm_plan,
        )

        all_candidate_trades.append(
            Trade(
                symbol=sym,
                signal_month=str(candidate.get("signal_month") or entry_date_str[:7]),
                entry_month=str(candidate.get("entry_month") or entry_date_str[:7]),
                signal_rsi=float(candidate.get("signal_rsi") or 0.0),
                signal_close_position_pct=float(candidate.get("signal_close_position_pct") or 100.0),
                signal_return_pct=float(candidate.get("signal_return_pct") or 0.0),
                roc6_pct=float(candidate.get("roc6_pct") or 0.0),
                close_above_sma12_pct=float(candidate.get("close_above_sma12_pct") or 0.0),
                signal_supertrend=float(candidate.get("signal_supertrend") or 0.0),
                signal_supertrend_direction=str(candidate.get("signal_supertrend_direction") or "Green"),
                entry_gap_pct=float(candidate.get("entry_gap_pct") or 0.0),
                entry_date=entry_date_str,
                entry_price=round(entry_price, 4),
                swing_date=str(candidate.get("swing_date") or entry_date_str),
                swing_low=float(candidate.get("swing_low") or stop_price),
                swing_window=int(candidate.get("swing_window") or 10),
                swing_buffer_pct=float(candidate.get("swing_buffer_pct") or 0.5),
                stop_distance_pct=float(candidate.get("stop_distance_pct") or 0.0),
                stop_price=round(stop_price, 4),
                target_price=round(float(candidate.get("target_price") or entry_price * 2), 4),
                partial_exit_qty_pct=0.0,
                partial_exit_profit_pct=0.0,
                partial_exit_date=outcome["partial_exit_date"],
                partial_exit_price=round_float(outcome["partial_exit_price"]),
                partial_exit_quantity=outcome["partial_exit_quantity"],
                partial_pnl=round(outcome["partial_pnl"], 2),
                stop_after_partial=round_float(outcome["stop_after_partial"]),
                final_exit_quantity=outcome["final_exit_quantity"],
                quantity=quantity,
                position_value=round(outcome["entry_val"], 2),
                planned_risk=round(sizing["planned_risk"], 2),
                actual_risk=round(sizing["actual_risk"], 2),
                cash_after_entry=round(total_capital - outcome["entry_val"] - outcome["entry_fee"], 2),
                entry_fee=round(outcome["entry_fee"], 2),
                partial_exit_fee=round(outcome["partial_exit_fee"], 2),
                exit_fee=round(outcome["exit_fee"], 2),
                total_fees=round(outcome["total_fees"], 2),
                gross_pnl=round(outcome["gross_pnl"], 2),
                exit_date=outcome["final_exit_date"],
                exit_price=round(outcome["final_exit_price"], 4),
                exit_reason=outcome["final_exit_reason"],
                exit_rsi=round_float(exit_rsi),
                return_pct=round(outcome["ret_pct"], 2),
                portfolio_return_pct=round(outcome["port_ret_pct"], 4),
                r_multiple=round(outcome["r_mult"], 2),
                pnl=round(outcome["net_pnl"], 2),
                bars_held=int(candidate.get("bars_held") or 0),
                trade_management_enabled=bool(trade_management_enabled and tm_plan),
                trade_management_targets=outcome["tm_targets"],
                trade_management_summary=outcome["tm_summary"],
                trade_management_partial_booked=outcome["tm_booked_any"],
                trade_management_booked_qty_pct=round((outcome["partial_exit_quantity"] / quantity) * 100, 2) if quantity > 0 else 0.0,
                trade_management_remaining_qty_pct=round((outcome["final_exit_quantity"] / quantity) * 100, 2) if quantity > 0 else 0.0,
                trade_management_weighted_return_pct=round(outcome["ret_pct"], 2),
                max_high_reached=round_float(candidate.get("max_high_reached")),
                max_high_pct=round_float(candidate.get("max_high_pct")),
                min_low_reached=round_float(candidate.get("min_low_reached")),
                min_low_pct=round_float(candidate.get("min_low_pct")),
            )
        )
        open_until_by_sym[sym] = outcome["final_exit_date"]

    trades.sort(key=lambda t: (t.exit_date, t.symbol))
    all_candidate_trades.sort(key=lambda t: (t.exit_date, t.symbol))
    rows = [asdict(t) for t in trades]

    # Simple daybook aggregation from raw trades
    daybook_map: dict[str, dict[str, Any]] = {}
    for c in sorted_trades:
        d = c.get("entry_date", "")[:10]
        if d not in daybook_map:
            daybook_map[d] = {
                "date": d,
                "available": 0,
                "taken": 0,
                "rejected": 0,
                "exits": 0,
                "net_pnl": 0.0,
                "fees": 0.0,
                "symbols": [],
            }
        daybook_map[d]["available"] += 1
        daybook_map[d]["symbols"].append(c["symbol"])

    for t in trades:
        d = t.entry_date[:10]
        if d in daybook_map:
            daybook_map[d]["taken"] += 1
        ex_d = t.exit_date[:10]
        if ex_d not in daybook_map:
            daybook_map[ex_d] = {
                "date": ex_d,
                "available": 0,
                "taken": 0,
                "rejected": 0,
                "exits": 0,
                "net_pnl": 0.0,
                "fees": 0.0,
                "symbols": [],
            }
        daybook_map[ex_d]["exits"] += 1
        daybook_map[ex_d]["net_pnl"] += t.pnl
        daybook_map[ex_d]["fees"] += t.total_fees

    for r in rejected_candidates:
        d = r.get("entry_date", "")[:10]
        if d in daybook_map:
            daybook_map[d]["rejected"] += 1

    daybook = []
    running_equity = total_capital
    # BUG-19 FIX: track running exposure via trade entries / exits so the column
    # is not always 0. running_cash tracks cash available; running_exp tracks
    # book value of open positions at end of each daybook date.
    running_cash = float(total_capital)
    running_exp = 0.0
    open_positions_by_date: dict[str, float] = {}  # symbol → position_value
    # Pre-compute entry and exit values per date for exposure tracking
    entry_val_by_date: dict[str, float] = {}
    exit_val_by_date: dict[str, float] = {}
    for t in trades:
        d_en = t.entry_date[:10]
        d_ex = t.exit_date[:10]
        entry_val_by_date[d_en] = entry_val_by_date.get(d_en, 0.0) + t.position_value + t.entry_fee
        exit_val_by_date[d_ex] = exit_val_by_date.get(d_ex, 0.0) + t.position_value  # return book value

    for d in sorted(daybook_map.keys()):
        item = daybook_map[d]
        # Update cash: subtract entries, add back book-value of exits
        running_cash -= entry_val_by_date.get(d, 0.0)
        running_cash += exit_val_by_date.get(d, 0.0)
        # Update exposure: add entries, subtract exits
        running_exp += entry_val_by_date.get(d, 0.0) - exit_val_by_date.get(d, 0.0)
        running_exp = max(0.0, running_exp)
        running_equity += item["net_pnl"]
        daybook.append(
            {
                "date": d,
                "available": item["available"],
                "taken": item["taken"],
                "rejected": item["rejected"],
                "exits": item["exits"],
                "net_pnl": round(item["net_pnl"], 2),
                "fees": round(item["fees"], 2),
                "cash": round(running_cash, 2),
                "exposure": round(running_exp, 2),
                "equity": round(running_equity, 2),
                "symbols": item["symbols"][:5],
            }
        )


    # Simplified equity curve from trade exits for ultra-fast response
    trade_pnl_by_date: dict[str, float] = {}
    for t in trades:
        trade_pnl_by_date[t.exit_date] = trade_pnl_by_date.get(t.exit_date, 0.0) + t.pnl
    all_trade_pnl_by_date: dict[str, float] = {}
    for t in all_candidate_trades:
        all_trade_pnl_by_date[t.exit_date] = all_trade_pnl_by_date.get(t.exit_date, 0.0) + t.pnl

    sorted_exit_dates = sorted(trade_pnl_by_date.keys())
    first_date = settings.get("start_date") or (sorted_trades[0].get("entry_date", "")[:10] if sorted_trades else None)
    
    equity_curve = []
    if first_date and (not sorted_exit_dates or first_date < sorted_exit_dates[0]):
        equity_curve.append({"date": first_date, "equity": round(total_capital, 2), "pnl": 0.0})

    eq_val = total_capital
    for d in sorted_exit_dates:
        eq_val += trade_pnl_by_date[d]
        equity_curve.append({"date": d, "equity": round(eq_val, 2), "pnl": round(trade_pnl_by_date[d], 2)})

    all_sorted_exit_dates = sorted(all_trade_pnl_by_date.keys())
    all_equity_curve = []
    if first_date and (not all_sorted_exit_dates or first_date < all_sorted_exit_dates[0]):
        all_equity_curve.append({"date": first_date, "equity": round(total_capital, 2), "pnl": 0.0})

    all_eq_val = total_capital
    for d in all_sorted_exit_dates:
        all_eq_val += all_trade_pnl_by_date[d]
        all_equity_curve.append({"date": d, "equity": round(all_eq_val, 2), "pnl": round(all_trade_pnl_by_date[d], 2)})

    metrics = build_metrics(
        trades=trades,
        selected_count=selected_symbols_count,
        skipped_count=skipped_count,
        total_capital=total_capital,
        rejected_count=len(rejected_candidates),
        equity_curve=equity_curve,
        all_trades=all_candidate_trades,
        all_equity_curve=all_equity_curve,
        start_date=settings.get("start_date"),
        end_date=settings.get("end_date"),
    )
    monthly_analysis = build_period_analysis(trades, "M")
    yearly_analysis = build_period_analysis(trades, "Y")
    duration_ms = round((time.perf_counter() - started) * 1000)

    return {
        "settings": settings,
        "metrics": metrics,
        "trades": rows,
        "equity_curve": equity_curve,
        "daybook": daybook,
        "account_events": portfolio_events,
        "monthly_analysis": monthly_analysis,
        "yearly_analysis": yearly_analysis,
        "rejected": rejected_candidates[:500],
        "rejected_count": len(rejected_candidates),
        "universe": universe_info,
        "skipped": [],
        "skipped_count": skipped_count,
        "duration_ms": duration_ms,
        "raw_trades_count": len(raw_trades),
    }


def build_equity_curve(
    trades: list[Trade],
    total_capital: float,
    start_date_override: date | None = None,
    end_date_override: date | None = None,
) -> list[dict[str, Any]]:
    if not trades:
        if start_date_override:
            return [{"event": 1, "date": start_date_override.isoformat(), "symbol": None, "type": "initial", "equity": round(total_capital, 2), "cumulative_pnl": 0.0}]
        return []

    min_trade_start = min(pd.Timestamp(trade.entry_date).date() for trade in trades)
    max_trade_end = max(pd.Timestamp(trade.exit_date).date() for trade in trades)
    start_date = start_date_override if start_date_override is not None else min_trade_start
    end_date = end_date_override if end_date_override is not None else max_trade_end
    start_date = min(start_date, min_trade_start)
    end_date = max(end_date, max_trade_end)
    unique_symbols = list({trade.symbol for trade in trades})

    def load_symbol_series(sym: str) -> tuple[str, pd.Series | None]:
        try:
            daily = load_ohlcv(sym, "daily")
            d_dates = daily["datetime"].dt.date
            mask = (d_dates >= start_date) & (d_dates <= end_date)
            sub = daily.loc[mask]
            if sub.empty:
                return sym, None
            series = sub.drop_duplicates("datetime", keep="last").set_index(d_dates[mask])["close"].astype(float)
            return sym, series
        except Exception:
            return sym, None

    close_by_symbol: dict[str, pd.Series] = {}
    all_dates: set[date] = {start_date}

    with ThreadPoolExecutor(max_workers=32) as executor:
        for sym, series in executor.map(load_symbol_series, unique_symbols):
            if series is not None and not series.empty:
                close_by_symbol[sym] = series
                all_dates.update(series.index)

    if not all_dates:
        return []

    sorted_dates = sorted(all_dates)
    full_index = pd.Index(sorted_dates)
    close_by_symbol = {
        symbol: series.reindex(full_index).ffill()
        for symbol, series in close_by_symbol.items()
    }

    curve: list[dict[str, Any]] = []
    for index, current_date in enumerate(sorted_dates, start=1):
        contribution = 0.0
        for trade in trades:
            contribution += trade_equity_contribution(trade, current_date, close_by_symbol.get(trade.symbol))
        equity = total_capital + contribution
        curve.append(
            {
                "event": index,
                "date": current_date.isoformat(),
                "symbol": None,
                "type": "mark_to_market",
                "equity": round(equity, 2),
                "cumulative_pnl": round(contribution, 2),
            }
        )

    return curve


def build_account_daybook(
    candidates: list[TradeCandidate],
    trades: list[Trade],
    rejected: list[dict[str, str]],
    portfolio_events: list[dict[str, Any]],
    total_capital: float,
) -> list[dict[str, Any]]:
    dates: set[str] = set()
    candidates_by_date: dict[str, list[TradeCandidate]] = {}
    trades_by_entry_date: dict[str, list[Trade]] = {}
    trades_by_exit_date: dict[str, list[Trade]] = {}
    rejected_by_date: dict[str, list[dict[str, str]]] = {}
    events_by_date: dict[str, list[dict[str, Any]]] = {}

    for candidate in candidates:
        key = format_dt(candidate.entry_datetime)
        dates.add(key)
        candidates_by_date.setdefault(key, []).append(candidate)

    for trade in trades:
        dates.add(trade.entry_date)
        dates.add(trade.exit_date)
        trades_by_entry_date.setdefault(trade.entry_date, []).append(trade)
        trades_by_exit_date.setdefault(trade.exit_date, []).append(trade)

    for item in rejected:
        key = item.get("entry_date", "")
        if key:
            dates.add(key)
            rejected_by_date.setdefault(key, []).append(item)

    for event in portfolio_events:
        key = event["date"]
        dates.add(key)
        events_by_date.setdefault(key, []).append(event)

    cash = total_capital
    exposure = 0.0
    equity = total_capital
    rows: list[dict[str, Any]] = []
    for key in sorted(dates):
        day_events = sorted(events_by_date.get(key, []), key=lambda item: timestamp_key(item["datetime"]))
        if day_events:
            cash = float(day_events[-1]["cash"])
            exposure = float(day_events[-1]["exposure"])
            equity = float(day_events[-1]["equity"])

        day_trades = trades_by_entry_date.get(key, [])
        day_exits = trades_by_exit_date.get(key, [])
        day_rejected = rejected_by_date.get(key, [])
        day_candidates = candidates_by_date.get(key, [])
        net_pnl = sum(float(trade.pnl) for trade in day_exits)
        fees = (
            sum(float(trade.entry_fee) for trade in day_trades)
            + sum(float(trade.partial_exit_fee) + float(trade.exit_fee) for trade in day_exits)
        )

        rows.append(
            {
                "date": key,
                "available": len(day_candidates),
                "taken": len(day_trades),
                "rejected": len(day_rejected),
                "exits": len(day_exits),
                "cash": round(cash, 2),
                "exposure": round(exposure, 2),
                "equity": round(equity, 2),
                "net_pnl": round(net_pnl, 2),
                "fees": round(fees, 2),
                "available_symbols": [candidate.symbol for candidate in day_candidates[:20]],
                "taken_symbols": [trade.symbol for trade in day_trades[:20]],
                "rejected_symbols": [item["symbol"] for item in day_rejected[:20]],
                "exit_symbols": [trade.symbol for trade in day_exits[:20]],
                "rejection_reasons": summarize_rejection_reasons(day_rejected),
            }
        )

    return rows


def prepare_account_events(portfolio_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "date": event["date"],
            "symbol": event["symbol"],
            "type": event["type"],
            "cash": event["cash"],
            "exposure": event["exposure"],
            "equity": event["equity"],
            "cumulative_pnl": event["cumulative_pnl"],
        }
        for event in sorted(portfolio_events, key=lambda item: timestamp_key(item["datetime"]))
    ]


def summarize_rejection_reasons(items: list[dict[str, str]]) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    for item in items:
        reason = item.get("reason", "Rejected")
        counts[reason] = counts.get(reason, 0) + 1
    return [{"reason": reason, "count": count} for reason, count in sorted(counts.items())]


def trade_equity_contribution(trade: Trade, current_date: date, closes: pd.Series | None) -> float:
    entry_date = pd.Timestamp(trade.entry_date).date()
    exit_date = pd.Timestamp(trade.exit_date).date()
    if current_date < entry_date:
        return 0.0
    if current_date >= exit_date:
        return float(trade.pnl)
    if closes is None or current_date not in closes.index or not np.isfinite(closes.loc[current_date]):
        return 0.0

    mark_price = float(closes.loc[current_date])
    partial_date = pd.Timestamp(trade.partial_exit_date).date() if trade.partial_exit_date else None
    # BUG-15 FIX: entry_fee is a one-time cost captured in trade.pnl at close.
    # Do NOT subtract it on every mark-to-market day — that was deducting it
    # ~180 times for a 6-month hold, severely depressing the equity curve.
    if partial_date and current_date >= partial_date:
        return (
            float(trade.partial_pnl)
            + trade.final_exit_quantity * (mark_price - trade.entry_price)
        )
    return trade.quantity * (mark_price - trade.entry_price)


def keep_completed_monthly_candles(
    monthly: pd.DataFrame,
    latest_daily_datetime: pd.Timestamp | None,
) -> pd.DataFrame:
    if monthly.empty or latest_daily_datetime is None:
        return monthly

    latest_daily = latest_daily_datetime.tz_localize(None)
    latest_daily_period = latest_daily.to_period("M")
    periods = monthly["datetime"].dt.tz_localize(None).dt.to_period("M")

    completed = periods < latest_daily_period
    month_end = latest_daily + pd.offsets.MonthEnd(0)
    days_to_month_end = (month_end.date() - latest_daily.date()).days
    if days_to_month_end <= 3:
        completed = completed | (periods == latest_daily_period)

    return monthly.loc[completed].reset_index(drop=True)


def find_last_confirmed_swing_low(
    daily: pd.DataFrame,
    before_datetime: pd.Timestamp,
    window: int,
) -> dict[str, Any] | None:
    if "datetime_ns" in daily:
        daily_times_ns = daily["datetime_ns"].to_numpy()
    else:
        daily_times_ns = daily["datetime"].to_numpy(dtype="datetime64[ns]").view(np.int64)

    before_ts = pd.Timestamp(before_datetime)
    before_ns = before_ts.tz_localize(None).value if before_ts.tzinfo else before_ts.value
    cutoff_idx = int(np.searchsorted(daily_times_ns, before_ns))

    lows = daily["low"].to_numpy(dtype=np.float64)
    if HAS_NUMBA:
        idx, swing_low = _fast_swing_low_search(lows, cutoff_idx, window)
        if idx >= 0:
            return {"datetime": daily.at[idx, "datetime"], "low": float(swing_low)}
        return None

    if cutoff_idx < (window * 2) + 1:
        return None

    last_candidate_index = cutoff_idx - window - 1
    for index in range(last_candidate_index, window - 1, -1):
        swing_low = lows[index]
        left_min = lows[index - window : index].min()
        right_min = lows[index + 1 : index + 1 + window].min()
        if swing_low <= left_min and swing_low <= right_min:
            return {"datetime": daily.at[index, "datetime"], "low": float(swing_low)}

    return None


def candle_close_position_pct(candle: pd.Series) -> float | None:
    high = float(candle["high"])
    low = float(candle["low"])
    close = float(candle["close"])
    candle_range = high - low
    if candle_range <= 0 or not math.isfinite(candle_range):
        return None
    return ((close - low) / candle_range) * 100


def candle_return_pct(candle: pd.Series) -> float | None:
    return percent_change(float(candle["close"]), float(candle["open"]))


def percent_change(value: float, base: float) -> float | None:
    if base == 0 or not math.isfinite(value) or not math.isfinite(base):
        return None
    return ((value - base) / base) * 100


def normalize_tm_plan(
    trade_management_targets: list[dict[str, Any]] | list[Any] | None,
    entry_price: float,
    quantity: int,
) -> list[dict[str, Any]]:
    if not trade_management_targets:
        return []
    raw_legs: list[dict[str, Any]] = []
    for item in trade_management_targets:
        if isinstance(item, dict):
            b_pct = float(item.get("book_pct", 0.0) or 0.0)
            t_pct = float(item.get("trigger_pct", 0.0) or 0.0)
            sl_pct = float(item.get("stoploss_pct", 0.0) if item.get("stoploss_pct") is not None else 0.0)
        else:
            b_pct = float(getattr(item, "book_pct", 0.0) or 0.0)
            t_pct = float(getattr(item, "trigger_pct", 0.0) or 0.0)
            sl_pct = float(getattr(item, "stoploss_pct", 0.0) if getattr(item, "stoploss_pct", None) is not None else 0.0)
        if t_pct > 0:
            raw_legs.append({"book_pct": b_pct, "trigger_pct": t_pct, "stoploss_pct": sl_pct})

    raw_legs.sort(key=lambda x: x["trigger_pct"])
    normalized: list[dict[str, Any]] = []
    remaining_book = 100.0
    accum_qty = 0
    total_book_requested = sum(l["book_pct"] for l in raw_legs)

    for idx, leg in enumerate(raw_legs):
        if remaining_book <= 0 and leg["book_pct"] > 0:
            continue
        b_pct = min(max(0.0, leg["book_pct"]), remaining_book)
        t_pct = max(0.0, leg["trigger_pct"])
        sl_pct = leg["stoploss_pct"]
        trigger_price = entry_price * (1.0 + t_pct / 100.0)
        stoploss_price = entry_price * (1.0 + sl_pct / 100.0)

        if b_pct > 0 and quantity > 0:
            if idx == len(raw_legs) - 1 or remaining_book - b_pct <= 0:
                if total_book_requested >= 99.0:
                    leg_qty = max(0, quantity - accum_qty)
                else:
                    leg_qty = min(quantity - accum_qty, max(0, round(quantity * b_pct / 100.0)))
            else:
                leg_qty = min(quantity - accum_qty, max(0, round(quantity * b_pct / 100.0)))
            accum_qty += leg_qty
        else:
            leg_qty = 0

        normalized.append(
            {
                "book_pct": round(b_pct, 2),
                "trigger_pct": round(t_pct, 2),
                "stoploss_pct": round(sl_pct, 2),
                "trigger_price": trigger_price,
                "stoploss_price": stoploss_price,
                "planned_qty": leg_qty,
                "exit_qty": 0,
                "exit_price": None,
                "exit_datetime": None,
                "hit": False,
            }
        )
        remaining_book -= b_pct
    return normalized


def build_tm_summary(tm_plan: list[dict[str, Any]]) -> str:
    if not tm_plan:
        return "None"
    parts = []
    for idx, leg in enumerate(tm_plan):
        action = f"{leg['book_pct']:g}% @" if leg["book_pct"] > 0 else "SL only @"
        sl_text = f", SL {leg['stoploss_pct']:+g}%" if leg["stoploss_pct"] != 0 else ", SL 0%"
        hit_text = " (hit)" if leg.get("hit") else ""
        parts.append(f"L{idx+1}: {action} +{leg['trigger_pct']:g}%{sl_text}{hit_text}")
    return " | ".join(parts)


def find_exit(
    monthly: pd.DataFrame,
    daily: pd.DataFrame,
    start_index: int,
    stop_price: float,
    target_price: float,
    entry_price: float,
    quantity: int = 1,
    partial_exit_qty_pct: float = PARTIAL_EXIT_QTY_PCT,
    partial_exit_profit_pct: float = PARTIAL_EXIT_PROFIT_PCT,
    partial_stop_profit_pct: float = PARTIAL_STOP_PROFIT_PCT,
    trade_management_enabled: bool = False,
    trade_management_targets: list[dict[str, Any]] | None = None,
    rsi_exit_below: float = RSI_EXIT_BELOW,
    rsi_exit_trail_points: float = RSI_EXIT_TRAIL_POINTS,
    supertrend_exit_enabled: bool = SUPERTREND_EXIT_ENABLED,
    end_datetime: pd.Timestamp | None = None,
    slippage_pct: float = 0.0,
) -> dict[str, Any]:
    # Build trade management plan
    tm_plan: list[dict[str, Any]] = []
    if trade_management_enabled and trade_management_targets:
        tm_plan = normalize_tm_plan(trade_management_targets, entry_price, quantity)
    elif partial_exit_qty_pct > 0 and partial_exit_profit_pct > 0 and quantity > 0:
        tm_plan = normalize_tm_plan(
            [{"book_pct": partial_exit_qty_pct, "trigger_pct": partial_exit_profit_pct, "stoploss_pct": partial_stop_profit_pct}],
            entry_price,
            quantity,
        )

    state: dict[str, Any] = {
        "entry_price": entry_price,
        "original_stop": stop_price,
        "active_stop": stop_price,
        "remaining_quantity": quantity,
        "total_partial_pnl": 0.0,
        "partial_exit_events": [],
        "tm_booked_any": False,
        "stop_after_partial": None,
        "max_high_reached": entry_price,
        "min_low_reached": entry_price,
    }
    highest_rsi_since_entry: float | None = None

    def apply_tm_hit(leg: dict[str, Any], price: float, exit_datetime: pd.Timestamp) -> None:
        leg["hit"] = True
        leg["exit_datetime"] = exit_datetime
        leg["exit_price"] = price
        if leg["planned_qty"] > 0 and state["remaining_quantity"] > 0:
            closed_qty = min(leg["planned_qty"], state["remaining_quantity"])
            leg["exit_qty"] = closed_qty
            state["remaining_quantity"] -= closed_qty
            state["total_partial_pnl"] += closed_qty * (price - entry_price)
            state["tm_booked_any"] = True
            state["partial_exit_events"].append(
                {
                    "date": format_dt(exit_datetime),
                    "datetime": exit_datetime,
                    "price": price,
                    "quantity": closed_qty,
                    "trigger_pct": leg["trigger_pct"],
                    "book_pct": leg["book_pct"],
                    "pnl": closed_qty * (price - entry_price),
                }
            )
        state["active_stop"] = max(state["active_stop"], leg["stoploss_price"])
        state["stop_after_partial"] = state["active_stop"]

    def exit_result(
        reason: str,
        price: float,
        exit_datetime: pd.Timestamp,
        exit_index: int,
        exit_rsi: float | None = None,
    ) -> dict[str, Any]:
        first_partial = state["partial_exit_events"][0] if state["partial_exit_events"] else {}
        max_high = state["max_high_reached"]
        min_low = state["min_low_reached"]
        max_high_pct = ((max_high - entry_price) / entry_price) * 100 if entry_price > 0 else 0.0
        min_low_pct = ((min_low - entry_price) / entry_price) * 100 if entry_price > 0 else 0.0
        return {
            "reason": reason,
            "exit_price": price,
            "exit_datetime": exit_datetime,
            "exit_index": exit_index,
            "exit_rsi": exit_rsi,
            "final_exit_quantity": int(state["remaining_quantity"]),
            "partial_exit_datetime": first_partial.get("datetime"),
            "partial_exit_price": first_partial.get("price"),
            "partial_exit_quantity": sum(e["quantity"] for e in state["partial_exit_events"]),
            "partial_pnl": float(state["total_partial_pnl"]),
            "partial_exit_events": state["partial_exit_events"],
            "stop_after_partial": state["stop_after_partial"],
            "tm_plan": tm_plan,
            "trade_management_summary": build_tm_summary(tm_plan) if tm_plan else None,
            "max_high_reached": max_high,
            "max_high_pct": round(max_high_pct, 2),
            "min_low_reached": min_low,
            "min_low_pct": round(min_low_pct, 2),
        }

    daily_times_ns = daily["datetime_ns"].to_numpy() if "datetime_ns" in daily else daily["datetime"].to_numpy(dtype="datetime64[ns]").view(np.int64)
    end_ns = end_datetime.tz_localize(None).value if (end_datetime is not None and (end_datetime.tzinfo or True)) else (end_datetime.value if end_datetime is not None else None)

    for month_index in range(start_index, len(monthly)):
        month = monthly.iloc[month_index]
        month_start = month["datetime"]
        if end_datetime is not None and month_start > end_datetime:
            break

        next_month_start = (
            monthly.iloc[month_index + 1]["datetime"]
            if month_index + 1 < len(monthly)
            else month_start + pd.DateOffset(months=1)
        )

        month_start_ts = pd.Timestamp(month_start)
        month_start_ns = month_start_ts.tz_localize(None).value if month_start_ts.tzinfo else month_start_ts.value
        next_month_ts = pd.Timestamp(next_month_start)
        next_month_ns = next_month_ts.tz_localize(None).value if next_month_ts.tzinfo else next_month_ts.value

        start_pos = int(np.searchsorted(daily_times_ns, month_start_ns))
        end_pos = int(np.searchsorted(daily_times_ns, next_month_ns))
        if end_datetime is not None:
            capped_end = int(np.searchsorted(daily_times_ns, end_ns, side="right"))
            end_pos = min(end_pos, capped_end)

        if start_pos < end_pos:
            month_daily = daily.iloc[start_pos:end_pos]
            daily_exit = find_daily_price_exit(
                daily_rows=month_daily,
                target_price=target_price,
                tm_plan=tm_plan,
                apply_tm_hit=apply_tm_hit,
                exit_result=lambda reason, price, exit_datetime: exit_result(
                    reason,
                    apply_sell_slippage(price, slippage_pct),
                    exit_datetime,
                    month_index,
                    None,
                ),
                state=state,
            )
            if daily_exit is not None:
                return daily_exit
        else:
            month_daily = pd.DataFrame()

        month_rsi = month["rsi"]
        can_use_monthly_exit = (
            end_datetime is None
            or month_start.tz_localize(None).to_period("M")
            < end_datetime.tz_localize(None).to_period("M")
        ) and not month_daily.empty

        if (
            supertrend_exit_enabled
            and can_use_monthly_exit
            and month.get("supertrend_green") is not None
            and not bool(month.get("supertrend_green"))
            and np.isfinite(month.get("supertrend", np.nan))
        ):
            next_open = next_available_daily_open(daily, next_month_start, end_datetime)
            if next_open is None:
                break
            return exit_result(
                reason="Monthly Supertrend Red",
                price=apply_sell_slippage(float(next_open["open"]), slippage_pct),
                exit_datetime=next_open["datetime"],
                exit_index=min(month_index + 1, len(monthly) - 1),
                exit_rsi=round_float(month_rsi),
            )

        if np.isfinite(month_rsi) and can_use_monthly_exit:
            highest_rsi_since_entry = (
                float(month_rsi)
                if highest_rsi_since_entry is None
                else max(highest_rsi_since_entry, float(month_rsi))
            )
            rsi_exit_level = max(
                float(rsi_exit_below),
                highest_rsi_since_entry - float(rsi_exit_trail_points),
            )
            if month_rsi >= rsi_exit_level:
                continue
            next_open = next_available_daily_open(daily, next_month_start, end_datetime)
            if next_open is None:
                break
            reason = (
                f"Monthly RSI < {rsi_exit_below:g}"
                if math.isclose(rsi_exit_level, float(rsi_exit_below))
                else f"Monthly RSI Trail < {rsi_exit_level:g}"
            )
            return exit_result(
                reason=reason,
                price=apply_sell_slippage(float(next_open["open"]), slippage_pct),
                exit_datetime=next_open["datetime"],
                exit_index=min(month_index + 1, len(monthly) - 1),
                exit_rsi=float(month_rsi),
            )

    if end_datetime is not None:
        start_dt_ts = pd.Timestamp(monthly.iloc[start_index]["datetime"])
        start_ns = start_dt_ts.tz_localize(None).value if start_dt_ts.tzinfo else start_dt_ts.value
        s_pos = int(np.searchsorted(daily_times_ns, start_ns))
        e_pos = int(np.searchsorted(daily_times_ns, end_ns, side="right"))
        if s_pos < e_pos:
            last_daily = daily.iloc[e_pos - 1]
            exit_index = monthly[monthly["datetime"] <= last_daily["datetime"]].index.max()
            if pd.isna(exit_index):
                exit_index = start_index
            return exit_result(
                reason="Backtest End",
                price=apply_sell_slippage(float(last_daily["close"]), slippage_pct),
                exit_datetime=last_daily["datetime"],
                exit_index=int(exit_index),
                exit_rsi=None,
            )

    last = monthly.iloc[-1]
    last_daily = daily[daily["datetime"] >= last["datetime"]]
    return exit_result(
        reason="Data End",
        price=apply_sell_slippage(float(last["close"]), slippage_pct),
        exit_datetime=month_close_datetime(last["datetime"], last_daily),
        exit_index=len(monthly) - 1,
        exit_rsi=round_float(last.get("rsi")),
    )


def find_daily_price_exit(
    daily_rows: pd.DataFrame,
    target_price: float,
    tm_plan: list[dict[str, Any]],
    apply_tm_hit: Any,
    exit_result: Any,
    state: dict[str, Any],
) -> dict[str, Any] | None:
    entry_price = float(state["entry_price"])
    original_stop = float(state["original_stop"])

    for row in daily_rows.itertuples(index=False):
        day_open = float(row.open)
        day_high = float(row.high)
        day_low = float(row.low)
        active_stop = float(state["active_stop"])
        dt_str = row.datetime.strftime("%Y-%m-%d")

        if day_high > state["max_high_reached"]:
            state["max_high_reached"] = day_high
        if day_low < state["min_low_reached"]:
            state["min_low_reached"] = day_low

        lowest_target = min((leg["trigger_price"] for leg in tm_plan if not leg["hit"]), default=float("inf"))
        highest_possible_stop = max((leg["stoploss_price"] for leg in tm_plan if day_high >= leg["trigger_price"]), default=active_stop)

        collision_handled = False
        if day_high >= lowest_target and day_low <= highest_possible_stop:
            intraday_df = _load_intraday_cached(state["symbol"])
            if intraday_df is not None:
                start_dt = pd.Timestamp(dt_str)
                if intraday_df["datetime"].dt.tz is not None:
                    start_dt = start_dt.tz_localize(intraday_df["datetime"].dt.tz)
                end_dt = start_dt + pd.Timedelta(days=1)
                day_intraday = intraday_df[(intraday_df["datetime"] >= start_dt) & (intraday_df["datetime"] < end_dt)]
                if not day_intraday.empty:
                    collision_handled = True
                    for i, i_row in enumerate(day_intraday.itertuples(index=False)):
                        i_open = float(i_row.open)
                        i_high = float(i_row.high)
                        i_low = float(i_row.low)
                        
                        if i == 0:
                            if i_open <= active_stop:
                                reason = "Gap Stop Loss"
                                if state["tm_booked_any"] or active_stop > original_stop:
                                    reason = "Trade Mgmt Breakeven" if abs(active_stop - entry_price) / entry_price < 0.002 else "Trade Mgmt Stoploss"
                                return exit_result(reason, i_open, i_row.datetime)
                                
                            for leg in tm_plan:
                                if not leg["hit"] and i_open >= leg["trigger_price"]:
                                    apply_tm_hit(leg, i_open, i_row.datetime)
                                    if state["remaining_quantity"] <= 0:
                                        return exit_result("Trade Mgmt Booked", i_open, i_row.datetime)
                                        
                            if i_open >= target_price:
                                return exit_result("Gap Target", i_open, i_row.datetime)
                        
                        for leg in tm_plan:
                            if not leg["hit"] and i_high >= leg["trigger_price"]:
                                apply_tm_hit(leg, leg["trigger_price"], i_row.datetime)
                                if state["remaining_quantity"] <= 0:
                                    return exit_result("Trade Mgmt Booked", leg["trigger_price"], i_row.datetime)
                        
                        active_stop = float(state["active_stop"])
                        
                        if i_low <= active_stop:
                            reason = "Stop Loss"
                            if state["tm_booked_any"] or active_stop > original_stop:
                                reason = "Trade Mgmt Breakeven" if abs(active_stop - entry_price) / entry_price < 0.002 else "Trade Mgmt Stoploss"
                            return exit_result(reason, active_stop, i_row.datetime)
                            
                        if i_high >= target_price:
                            return exit_result("Target", target_price, i_row.datetime)

        if not collision_handled:
            # 1. Gap Stop Loss
            if day_open <= active_stop:
                reason = "Gap Stop Loss"
                if state["tm_booked_any"] or active_stop > original_stop:
                    reason = "Trade Mgmt Breakeven" if abs(active_stop - entry_price) / entry_price < 0.002 else "Trade Mgmt Stoploss"
                return exit_result(reason, day_open, row.datetime)

            # 2. Check TM triggers at open (Gap Up into TM trigger)
            for leg in tm_plan:
                if not leg["hit"] and day_open >= leg["trigger_price"]:
                    apply_tm_hit(leg, day_open, row.datetime)
                    if state["remaining_quantity"] <= 0:
                        return exit_result("Trade Mgmt Booked", day_open, row.datetime)

            # 3. Gap Target
            if day_open >= target_price:
                return exit_result("Gap Target", day_open, row.datetime)

            # 4. Check TM triggers during the day (day_high >= trigger_price)
            for leg in tm_plan:
                if not leg["hit"] and day_high >= leg["trigger_price"]:
                    apply_tm_hit(leg, leg["trigger_price"], row.datetime)
                    if state["remaining_quantity"] <= 0:
                        return exit_result("Trade Mgmt Booked", leg["trigger_price"], row.datetime)

            active_stop = float(state["active_stop"])

            # 5. Stop Loss during day
            if day_low <= active_stop:
                reason = "Stop Loss"
                if state["tm_booked_any"] or active_stop > original_stop:
                    reason = "Trade Mgmt Breakeven" if abs(active_stop - entry_price) / entry_price < 0.002 else "Trade Mgmt Stoploss"
                return exit_result(reason, active_stop, row.datetime)

            # 6. Target during day
            if day_high >= target_price:
                return exit_result("Target", target_price, row.datetime)

    return None


@lru_cache(maxsize=4096)
def _load_intraday_cached(symbol: str) -> pd.DataFrame | None:
    """Internal cached loader for intraday parquet files. Attempts 5min, then 15min."""
    path_5m = DATA_DIR / f"{symbol}_5min.parquet"
    path_15m = DATA_DIR / f"{symbol}_15min.parquet"
    
    path_to_load = None
    if path_5m.exists():
        path_to_load = path_5m
    elif path_15m.exists():
        path_to_load = path_15m
        
    if not path_to_load:
        return None
        
    try:
        frame = pd.read_parquet(
            path_to_load,
            columns=["datetime", "open", "high", "low", "close"]
        )
        frame = frame.dropna()
        frame = frame.sort_values("datetime").drop_duplicates("datetime", keep="last")
        frame = frame.reset_index(drop=True)
        return frame
    except Exception:
        return None


@lru_cache(maxsize=4096)
def _load_ohlcv_cached(symbol: str, timeframe: str) -> pd.DataFrame:
    """Internal cached loader — callers must NOT mutate the returned frame."""
    path = DATA_DIR / f"{symbol}_{timeframe}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {timeframe} data for {symbol}")

    frame = pd.read_csv(
        path,
        usecols=["datetime", "open", "high", "low", "close"],
        # BUG-1 FIX: use float64 — float32 causes ±0.5 rupee precision loss on
        # ₹5000+ stocks, corrupting stop prices, indicator seeding, and R-multiples.
        dtype={"open": "float64", "high": "float64", "low": "float64", "close": "float64"},
        parse_dates=["datetime"],
    )
    frame = frame.dropna()
    frame = frame.sort_values("datetime").drop_duplicates("datetime", keep="last")
    frame = frame.reset_index(drop=True)
    if frame.empty:
        raise ValueError(f"No valid {timeframe} rows for {symbol}")
    return frame


def load_ohlcv(symbol: str, timeframe: str) -> pd.DataFrame:
    """Public loader — returns a copy so callers can freely add columns.
    BUG-2 FIX: the lru_cache stores the canonical frame; returning a copy prevents
    any caller from mutating the cached object and corrupting future reads.
    """
    return _load_ohlcv_cached(symbol, timeframe).copy()


@lru_cache(maxsize=4096)
def latest_file_datetime(symbol: str, timeframe: str) -> pd.Timestamp | None:
    path = DATA_DIR / f"{symbol}_{timeframe}.csv"
    if not path.exists():
        return None

    with path.open("rb") as f:
        try:
            f.seek(-500, os.SEEK_END)
        except OSError:
            f.seek(0)
        lines = f.read().decode("utf-8", errors="ignore").strip().splitlines()
        if len(lines) >= 2:
            last_line = lines[-1]
            dt_str = last_line.split(",")[0]
            parsed = pd.to_datetime(dt_str, errors="coerce")
            if not pd.isna(parsed):
                return parsed
    return None


def calculate_wilder_rsi(close: pd.Series, period: int) -> pd.Series:
    values = close.to_numpy(dtype=np.float64)
    if HAS_NUMBA:
        rsi = _compute_wilder_rsi_numba(values, period)
        return pd.Series(rsi, index=close.index)

    rsi = np.full(len(values), np.nan)
    if len(values) <= period:
        return pd.Series(rsi, index=close.index)

    deltas = np.diff(values)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = gains[:period].mean()
    avg_loss = losses[:period].mean()
    rsi[period] = rsi_from_averages(avg_gain, avg_loss)

    for position in range(period + 1, len(values)):
        gain = gains[position - 1]
        loss = losses[position - 1]
        avg_gain = ((avg_gain * (period - 1)) + gain) / period
        avg_loss = ((avg_loss * (period - 1)) + loss) / period
        rsi[position] = rsi_from_averages(avg_gain, avg_loss)

    return pd.Series(rsi, index=close.index)


def calculate_supertrend(frame: pd.DataFrame, period: int, multiplier: float) -> tuple[pd.Series, pd.Series]:
    high = frame["high"].to_numpy(dtype=np.float64)
    low = frame["low"].to_numpy(dtype=np.float64)
    close = frame["close"].to_numpy(dtype=np.float64)

    if HAS_NUMBA:
        supertrend, is_green = _compute_supertrend_numba(high, low, close, period, multiplier)
        return (
            pd.Series(supertrend, index=frame.index),
            pd.Series(is_green, index=frame.index),
        )

    previous_close = frame["close"].shift(1)
    true_range = pd.concat(
        [
            frame["high"] - frame["low"],
            (frame["high"] - previous_close).abs(),
            (frame["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = calculate_wilder_average(true_range, period)

    midpoint = (frame["high"] + frame["low"]) / 2
    basic_upper = midpoint + (multiplier * atr)
    basic_lower = midpoint - (multiplier * atr)
    final_upper = np.full(len(frame), np.nan)
    final_lower = np.full(len(frame), np.nan)
    supertrend = np.full(len(frame), np.nan)
    is_green = np.full(len(frame), False)

    for position in range(len(frame)):
        if not np.isfinite(atr.iloc[position]):
            continue

        if position == 0 or not np.isfinite(supertrend[position - 1]):
            final_upper[position] = basic_upper.iloc[position]
            final_lower[position] = basic_lower.iloc[position]
            is_green[position] = close[position] >= midpoint.iloc[position]
        else:
            prev_upper = final_upper[position - 1]
            prev_lower = final_lower[position - 1]
            previous_close_value = close[position - 1]

            final_upper[position] = (
                basic_upper.iloc[position]
                if basic_upper.iloc[position] < prev_upper or previous_close_value > prev_upper
                else prev_upper
            )
            final_lower[position] = (
                basic_lower.iloc[position]
                if basic_lower.iloc[position] > prev_lower or previous_close_value < prev_lower
                else prev_lower
            )

            if close[position] > final_upper[position - 1]:
                is_green[position] = True
            elif close[position] < final_lower[position - 1]:
                is_green[position] = False
            else:
                is_green[position] = bool(is_green[position - 1])

        supertrend[position] = final_lower[position] if is_green[position] else final_upper[position]

    return (
        pd.Series(supertrend, index=frame.index),
        pd.Series(is_green, index=frame.index),
    )


def calculate_wilder_average(values: pd.Series, period: int) -> pd.Series:
    source = values.to_numpy(dtype=np.float64)
    if HAS_NUMBA:
        average = _compute_rma_numba(source, period)
        return pd.Series(average, index=values.index)

    average = np.full(len(source), np.nan)
    if len(source) < period:
        return pd.Series(average, index=values.index)

    current = float(np.nanmean(source[:period]))
    average[period - 1] = current
    for position in range(period, len(source)):
        current = ((current * (period - 1)) + source[position]) / period
        average[position] = current

    return pd.Series(average, index=values.index)


def rsi_from_averages(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0:
        if avg_gain == 0:
            return 50.0
        return 100.0
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def build_metrics(
    trades: list[Trade],
    selected_count: int,
    skipped_count: int,
    total_capital: float,
    rejected_count: int = 0,
    equity_curve: list[dict[str, Any]] | None = None,
    all_trades: list[Trade] | None = None,
    all_equity_curve: list[dict[str, Any]] | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    actual_summary = summarize_trade_metrics(
        trades=trades,
        total_capital=total_capital,
        equity_curve=equity_curve or [],
        label="Actual traded",
        start_date=start_date,
        end_date=end_date,
    )
    all_trade_list = all_trades if all_trades is not None else trades
    all_summary = summarize_trade_metrics(
        trades=all_trade_list,
        total_capital=total_capital,
        equity_curve=all_equity_curve if all_equity_curve is not None else equity_curve or [],
        label="All trades",
        start_date=start_date,
        end_date=end_date,
    )
    all_summary["actual_trades"] = len(trades)
    all_summary["extra_trades"] = max(0, len(all_trade_list) - len(trades))
    all_summary["portfolio_rejected_candidates"] = rejected_count

    symbols_with_trades = len({trade.symbol for trade in trades})

    return {
        "symbols_tested": selected_count,
        "symbols_with_trades": symbols_with_trades,
        "skipped_symbols": skipped_count,
        # BUG-18 FIX: **actual_summary also has rejected_candidates:0 which would
        # overwrite. Spread first, then override with the real value.
        **actual_summary,
        "rejected_candidates": rejected_count,
        "actual_traded": actual_summary,
        "all_trades": all_summary,
        "all_signals": all_summary,
    }


def summarize_trade_metrics(
    trades: list[Trade],
    total_capital: float,
    equity_curve: list[dict[str, Any]],
    label: str,
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, Any]:
    total = len(trades)
    wins = sum(1 for trade in trades if trade.pnl > 0)
    losses = sum(1 for trade in trades if trade.pnl < 0)
    flats = total - wins - losses
    target_hits = sum(1 for trade in trades if trade.exit_reason in {"Target", "Gap Target"})
    pnl = sum(trade.pnl for trade in trades)
    returns = [trade.return_pct for trade in trades]
    r_values = [trade.r_multiple for trade in trades]
    symbols_with_trades = len({trade.symbol for trade in trades})
    gross_profit = sum(trade.pnl for trade in trades if trade.pnl > 0)
    gross_loss = abs(sum(trade.pnl for trade in trades if trade.pnl < 0))
    total_fees = sum(trade.total_fees for trade in trades)
    max_drawdown = calculate_max_drawdown(equity_curve or [], total_capital)
    winning_returns = [trade.return_pct for trade in trades if trade.pnl > 0]
    losing_returns = [trade.return_pct for trade in trades if trade.pnl < 0]
    actual_target_misses = total - target_hits

    if len(equity_curve) > 1:
        equity_series = pd.Series([point.get("equity", total_capital) for point in equity_curve])
        daily_returns = equity_series.pct_change().dropna()
        if len(daily_returns) > 0:
            mean_return = daily_returns.mean()
            std_return = daily_returns.std()
            sharpe = float((mean_return / std_return) * np.sqrt(252)) if std_return > 0 else 0.0

            downside_diff = np.minimum(daily_returns, 0.0)
            downside_dev = float(np.sqrt(np.mean(downside_diff ** 2)))
            sortino = float((mean_return / downside_dev) * np.sqrt(252)) if downside_dev > 0 else 0.0

            try:
                curve_start_dt = pd.to_datetime(start_date) if start_date else pd.to_datetime(equity_curve[0]["date"])
                curve_end_dt = pd.to_datetime(end_date) if end_date else pd.to_datetime(equity_curve[-1]["date"])
                days = (curve_end_dt - curve_start_dt).days
                ending_eq = total_capital + pnl
                cagr = float(((ending_eq / total_capital) ** (365.25 / days) - 1) * 100) if (days > 0 and total_capital > 0 and ending_eq > 0) else 0.0
            except Exception:
                cagr = 0.0
        else:
            sharpe, sortino, cagr = 0.0, 0.0, 0.0
    else:
        sharpe, sortino, cagr = 0.0, 0.0, 0.0

    # BUG-10 FIX: true expectancy = win_rate × avg_win + loss_rate × avg_loss.
    # Previous code was identical to average_return_pct (wrong formula).
    win_r = wins / total if total else 0.0
    loss_r = losses / total if total else 0.0
    expectancy = (
        win_r * float(np.mean(winning_returns)) + loss_r * float(np.mean(losing_returns))
        if (winning_returns or losing_returns)
        else 0.0
    )

    return {
        "label": label,
        "total_trades": total,
        "rejected_candidates": 0,
        "target_hits": target_hits,
        "target_misses": actual_target_misses,
        "target_hit_rate_pct": round((target_hits / total) * 100, 2) if total else 0.0,
        "wins": wins,
        "losses": losses,
        "flats": flats,
        "non_wins": total - wins,
        "win_rate_pct": round((wins / total) * 100, 2) if total else 0.0,
        "total_pnl": round(pnl, 2),
        "total_fees": round(total_fees, 2),
        "total_capital": round(total_capital, 2),
        "ending_equity": round(total_capital + pnl, 2),
        "return_on_capital_pct": round((pnl / total_capital) * 100, 2) if total_capital else 0.0,
        "cagr_pct": round(cagr, 2),
        "max_drawdown_pct": round(max_drawdown, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "profit_factor": round(gross_profit / gross_loss, 2) if gross_loss else None,
        "average_return_pct": round(float(np.mean(returns)), 2) if returns else 0.0,
        "average_win_pct": round(float(np.mean(winning_returns)), 2) if winning_returns else 0.0,
        "average_loss_pct": round(float(np.mean(losing_returns)), 2) if losing_returns else 0.0,
        "expectancy_pct": round(expectancy, 2),
        "average_r": round(float(np.mean(r_values)), 2) if r_values else 0.0,
        "sum_return_pct": round(sum(returns), 2),
        "best_trade_pct": round(max(returns), 2) if returns else 0.0,
        "worst_trade_pct": round(min(returns), 2) if returns else 0.0,
        "average_bars_held": round(float(np.mean([trade.bars_held for trade in trades])), 2)
        if trades
        else 0.0,
    }


def calculate_max_drawdown(equity_curve: list[dict[str, Any]], starting_capital: float) -> float:
    peak = starting_capital
    max_drawdown = 0.0
    for point in equity_curve:
        equity = float(point.get("equity", starting_capital))
        peak = max(peak, equity)
        if peak > 0:
            max_drawdown = max(max_drawdown, ((peak - equity) / peak) * 100)
    return max_drawdown


def build_period_analysis(trades: list[Trade], period: str) -> list[dict[str, Any]]:
    if not trades:
        return []

    rows = []
    frame = pd.DataFrame([asdict(trade) for trade in trades])
    frame["exit_period"] = pd.to_datetime(frame["exit_date"]).dt.to_period(period).astype(str)
    for period_label, group in frame.groupby("exit_period", sort=True):
        trade_count = len(group)
        wins = int((group["pnl"] > 0).sum())
        losses = int((group["pnl"] < 0).sum())
        target_hits = int(group["exit_reason"].isin(["Target", "Gap Target"]).sum())
        pnl = float(group["pnl"].sum())
        gross_profit = float(group.loc[group["pnl"] > 0, "pnl"].sum())
        gross_loss = abs(float(group.loc[group["pnl"] < 0, "pnl"].sum()))
        rows.append(
            {
                "period": period_label,
                "trades": trade_count,
                "target_hits": target_hits,
                "target_hit_rate_pct": round((target_hits / trade_count) * 100, 2) if trade_count else 0.0,
                "wins": wins,
                "losses": losses,
                "win_rate_pct": round((wins / trade_count) * 100, 2) if trade_count else 0.0,
                "total_pnl": round(pnl, 2),
                "average_return_pct": round(float(group["return_pct"].mean()), 2),
                "average_r": round(float(group["r_multiple"].mean()), 2),
                "profit_factor": round(gross_profit / gross_loss, 2) if gross_loss else None,
            }
        )
    return rows


def calculate_position_size(
    total_capital: float,
    risk_per_trade_pct: float,
    max_position_pct: float,
    entry_price: float,
    stop_price: float,
    available_cash: float | None = None,
    current_exposure: float = 0.0,
    max_total_exposure_pct: float = MAX_TOTAL_EXPOSURE_PCT,
    commission_pct: float = 0.0,
) -> dict[str, float] | None:
    risk_per_share = entry_price - stop_price
    if risk_per_share <= 0 or entry_price <= 0:
        return None

    planned_risk = total_capital * (risk_per_trade_pct / 100)
    max_position_value = total_capital * (max_position_pct / 100)
    max_total_exposure_value = total_capital * (max_total_exposure_pct / 100)
    available_exposure_value = max(0.0, max_total_exposure_value - current_exposure)
    cash_for_position = available_cash if available_cash is not None else max_position_value
    entry_cost_per_share = entry_price * (1 + commission_pct / 100)
    quantity_by_risk = math.floor(planned_risk / risk_per_share)
    quantity_by_capital = math.floor(max_position_value / entry_price)
    quantity_by_cash = math.floor(cash_for_position / entry_cost_per_share)
    quantity_by_exposure = math.floor(available_exposure_value / entry_price)
    quantity = min(quantity_by_risk, quantity_by_capital, quantity_by_cash, quantity_by_exposure)
    if quantity < 1:
        return None

    return {
        "quantity": quantity,
        "position_value": quantity * entry_price,
        "planned_risk": planned_risk,
        "actual_risk": quantity * risk_per_share,
    }


def calculate_all_trade_position_size(
    total_capital: float,
    risk_per_trade_pct: float,
    max_position_pct: float,
    entry_price: float,
    stop_price: float,
    commission_pct: float = 0.0,
) -> dict[str, float] | None:
    risk_per_share = entry_price - stop_price
    if risk_per_share <= 0 or entry_price <= 0:
        return None

    planned_risk = total_capital * (risk_per_trade_pct / 100)
    max_position_value = total_capital * (max_position_pct / 100)
    entry_cost_per_share = entry_price * (1 + commission_pct / 100)

    # BUG-7 FIX: previously only capped by max_position_pct, ignoring risk_per_trade_pct.
    # Now take the minimum of risk-based and capital-based quantity, same as the main
    # calculate_position_size, so All-Trades sizing is consistent with portfolio sizing.
    quantity_by_risk = math.floor(planned_risk / risk_per_share)
    quantity_by_capital = math.floor(max_position_value / entry_cost_per_share)
    quantity = min(quantity_by_risk, quantity_by_capital)
    if quantity < 1:
        return None

    return {
        "quantity": quantity,
        "position_value": quantity * entry_price,
        "planned_risk": planned_risk,
        "actual_risk": quantity * risk_per_share,
    }


def apply_buy_slippage(price: float, slippage_pct: float) -> float:
    return float(price) * (1 + slippage_pct / 100)


def apply_sell_slippage(price: float, slippage_pct: float) -> float:
    return float(price) * (1 - slippage_pct / 100)


def calculate_fee(value: float, commission_pct: float) -> float:
    return max(0.0, float(value)) * (commission_pct / 100)


def timestamp_key(value: Any) -> int:
    if value is None:
        return 0
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)
    return int(timestamp.value)


def next_available_daily_open(
    daily: pd.DataFrame,
    earliest_datetime: pd.Timestamp,
    end_datetime: pd.Timestamp | None,
) -> dict[str, Any] | None:
    daily_times_ns = daily["datetime_ns"].to_numpy() if "datetime_ns" in daily else daily["datetime"].to_numpy(dtype="datetime64[ns]").view(np.int64)
    start_ts = pd.Timestamp(earliest_datetime)
    start_ns = start_ts.tz_localize(None).value if start_ts.tzinfo else start_ts.value
    idx = int(np.searchsorted(daily_times_ns, start_ns))
    if idx >= len(daily_times_ns):
        return None
    if end_datetime is not None:
        end_ts = pd.Timestamp(end_datetime)
        end_ns = end_ts.tz_localize(None).value if end_ts.tzinfo else end_ts.value
        if daily_times_ns[idx] > end_ns:
            return None
    return {"datetime": daily.at[idx, "datetime"], "open": float(daily.at[idx, "open"])}


def date_to_timestamp(value: date | None, end_of_day: bool) -> pd.Timestamp | None:
    if value is None:
        return None
    time_value = datetime_time.max if end_of_day else datetime_time.min
    return pd.Timestamp(datetime.combine(value, time_value)).tz_localize("Asia/Kolkata")


def month_close_datetime(month_start: pd.Timestamp, daily_rows: pd.DataFrame) -> pd.Timestamp:
    if not daily_rows.empty:
        return daily_rows.iloc[-1]["datetime"]
    return month_start + pd.offsets.MonthEnd(0)


def month_label(value: pd.Timestamp) -> str:
    return value.strftime("%Y-%m")


def format_dt(value: pd.Timestamp | datetime) -> str:
    return value.strftime("%Y-%m-%d")


def format_optional_dt(value: Any) -> str | None:
    if value is None:
        return None
    return format_dt(value)


def round_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    return round(numeric, 2)


@app.get("/api/export.csv")
def export_hint() -> dict[str, str]:
    return {"message": "Use the Download CSV button after running a backtest."}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)

