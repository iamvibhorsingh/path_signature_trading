import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Tuple

from .levy import rolling_levy_area

@dataclass
class BacktestResult:
    name: str
    returns: np.ndarray
    positions: np.ndarray
    dates: np.ndarray
    trades: int = 0
    sharpe: float = 0.0
    total_return: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    avg_trade_return: float = 0.0
    trade_returns: list = field(default_factory=list)


def compute_spread(prices_a: np.ndarray, prices_b: np.ndarray,
                   window: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rolling z-score of log price ratio."""
    ratio = np.log(prices_a / prices_b)
    roll_mean = pd.Series(ratio).rolling(window).mean().values
    roll_std = pd.Series(ratio).rolling(window).std().values
    z = (ratio - roll_mean) / (roll_std + 1e-12)
    return ratio, roll_mean, z


def strategy_zscore(prices_a: np.ndarray, prices_b: np.ndarray,
                    dates: np.ndarray, window: int,
                    entry_z: float = 2.0, exit_z: float = 0.5) -> BacktestResult:
    """Traditional pairs trade: enter on z-score breach, exit on mean reversion."""
    ratio, _, z = compute_spread(prices_a, prices_b, window)
    ret_a = np.diff(np.log(prices_a))
    ret_b = np.diff(np.log(prices_b))
    spread_ret = ret_a - ret_b  # long A short B return

    n = len(prices_a)
    pos = np.zeros(n)
    trade_rets = []
    current_entry_idx = None

    for i in range(window, n):
        if pos[i - 1] == 0:
            if z[i] < -entry_z:
                pos[i] = 1  # long spread (long A, short B)
                current_entry_idx = i
            elif z[i] > entry_z:
                pos[i] = -1  # short spread
                current_entry_idx = i
        else:
            if abs(z[i]) < exit_z:
                # Closing trade — record return
                if current_entry_idx is not None:
                    trade_ret = pos[i - 1] * np.sum(spread_ret[current_entry_idx:i])
                    trade_rets.append(trade_ret)
                    current_entry_idx = None
                pos[i] = 0
            else:
                pos[i] = pos[i - 1]

    # Bar-by-bar strategy returns (position from previous bar * today's spread return)
    daily_ret = pos[:-1] * spread_ret
    daily_ret[:window] = 0

    result = BacktestResult(
        name="Z-Score Only",
        returns=daily_ret,
        positions=pos,
        dates=dates,
        trades=len(trade_rets),
        trade_returns=trade_rets,
    )
    _fill_metrics(result)
    return result


def strategy_signature(prices_a: np.ndarray, prices_b: np.ndarray,
                       dates: np.ndarray, spread_window: int, area_window: int,
                       entry_z: float = 2.0, exit_z: float = 0.5,
                       area_threshold: float = 0.0) -> BacktestResult:
    """
    Path-signature-augmented pairs trade.

    Entry requires BOTH:
      1. z-score breach
      2. |Lévy area| above threshold (to confirm lead-lag structure exists)

    Logic: large area means one asset is genuinely leading the other,
    so the spread widening is path-dependent and likely to revert.
    Small area means no lead-lag — spread could be structural divergence.
    Z-score handles direction; area handles confidence.
    """
    ratio, _, z = compute_spread(prices_a, prices_b, spread_window)
    areas = rolling_levy_area(prices_a, prices_b, area_window)

    ret_a = np.diff(np.log(prices_a))
    ret_b = np.diff(np.log(prices_b))
    spread_ret = ret_a - ret_b

    n = len(prices_a)
    pos = np.zeros(n)
    trade_rets = []
    current_entry_idx = None
    start = max(spread_window, area_window)

    for i in range(start, n):
        if pos[i - 1] == 0:
            area_val = areas[i]
            if np.isnan(area_val):
                continue

            # Only enter when lead-lag structure is strong
            has_structure = np.abs(area_val) > area_threshold

            if z[i] < -entry_z and has_structure:
                pos[i] = 1  # long spread
                current_entry_idx = i
            elif z[i] > entry_z and has_structure:
                pos[i] = -1  # short spread
                current_entry_idx = i
        else:
            if abs(z[i]) < exit_z:
                if current_entry_idx is not None:
                    trade_ret = pos[i - 1] * np.sum(spread_ret[current_entry_idx:i])
                    trade_rets.append(trade_ret)
                    current_entry_idx = None
                pos[i] = 0
            else:
                pos[i] = pos[i - 1]

    daily_ret = pos[:-1] * spread_ret
    daily_ret[:start] = 0

    result = BacktestResult(
        name="Path Signature",
        returns=daily_ret,
        positions=pos,
        dates=dates,
        trades=len(trade_rets),
        trade_returns=trade_rets,
    )
    _fill_metrics(result)
    return result


def _fill_metrics(r: BacktestResult):
    """Compute performance metrics."""
    rets = r.returns[r.returns != 0] if np.any(r.returns != 0) else r.returns
    r.sharpe = np.sqrt(252) * np.mean(r.returns) / (np.std(r.returns) + 1e-12)
    r.total_return = np.sum(r.returns)

    # Max drawdown
    cum = np.cumsum(r.returns)
    running_max = np.maximum.accumulate(cum)
    drawdowns = cum - running_max
    r.max_drawdown = np.min(drawdowns)

    if r.trade_returns:
        tr = np.array(r.trade_returns)
        r.win_rate = np.mean(tr > 0)
        r.avg_trade_return = np.mean(tr)
