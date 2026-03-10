import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional
import warnings
import sys

from path_signature_trading.levy import rolling_levy_area
from path_signature_trading.stieltjes import levy_density_stieltjes
from path_signature_trading.strategies import strategy_zscore, strategy_signature
from path_signature_trading.diagnostics import shuffle_test
from path_signature_trading.visualization import plot_results

warnings.filterwarnings("ignore")


def download_pair(ticker_a: str, ticker_b: str,
                  start: Optional[str] = None, end: Optional[str] = None,
                  interval: str = "1m") -> pd.DataFrame:
    """Download adjusted close prices for a pair.

    Defaults to the last 7 days at 1m resolution (within yfinance's limit).
    """
    if end is None:
        end = datetime.today().strftime("%Y-%m-%d")
    if start is None:
        start = (datetime.today() - timedelta(days=6)).strftime("%Y-%m-%d")

    data = yf.download([ticker_a, ticker_b], start=start, end=end, interval=interval, auto_adjust=True)["Close"]
    data.columns = [ticker_a, ticker_b]
    data.dropna(inplace=True)
    print(f"Downloaded {len(data)} bars ({interval}) for {ticker_a}/{ticker_b} [{start} → {end}]")
    return data


def generate_synthetic_pair(name_a: str = "Asset_A", name_b: str = "Asset_B",
                            n_days: int = 4000, lead_lag_strength: float = 0.3,
                            seed: int = 42) -> pd.DataFrame:
    """
    Generate a cointegrated pair with known lead-lag structure.
    Asset A leads Asset B by 1 period with controllable strength.
    This means the signature area should be nonzero and detectable.

    lead_lag_strength=0 → no lead-lag, area ≈ 0 (null case)
    lead_lag_strength=0.3 → moderate lead-lag, area should be significant
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start="2005-01-01", periods=n_days)

    # Common factor (shared trend)
    common_shocks = rng.normal(0, 0.01, n_days)
    common = 100 * np.exp(np.cumsum(common_shocks + 0.0001))

    # Idiosyncratic shocks
    eps_a = rng.normal(0, 0.008, n_days)
    eps_b = rng.normal(0, 0.008, n_days)

    # Lead-lag: A's shock at t feeds into B at t+1
    lead_component = np.zeros(n_days)
    lead_component[1:] = lead_lag_strength * eps_a[:-1]

    price_a = common * np.exp(np.cumsum(eps_a))
    price_b = common * np.exp(np.cumsum(eps_b + lead_component))

    data = pd.DataFrame({name_a: price_a, name_b: price_b}, index=dates[:n_days])
    print(f"Generated {n_days} synthetic bars for {name_a}/{name_b} (lead-lag={lead_lag_strength})")
    return data


def run_backtest(ticker_a: str = "XOM", ticker_b: str = "CVX",
                 start: Optional[str] = None, end: Optional[str] = None,
                 train_end: Optional[str] = None, interval: str = "1m",
                 spread_window: int = 60, area_window: int = 40,
                 entry_z: float = 2.0, exit_z: float = 0.5):
    """Run full path signature dimension backtest pipeline."""

    print("=" * 70)
    print("PATH SIGNATURE BACKTEST")
    print("=" * 70)

    # --- Data ---
    data = download_pair(ticker_a, ticker_b, start, end, interval=interval)
    prices_a = data[ticker_a].values
    prices_b = data[ticker_b].values
    dates = data.index.values

    # --- Split ---
    if train_end is not None:
        split_timestamp = pd.Timestamp(train_end)
        if data.index.tz is not None and split_timestamp.tz is None:
            split_timestamp = split_timestamp.tz_localize(data.index.tz)
        split_idx = data.index.searchsorted(split_timestamp)
    else:
        split_idx = int(len(data) * 0.6)  # default: 60% train
    # Guard against edge cases (e.g. train_end outside data range)
    split_idx = max(area_window + 1, min(split_idx, len(data) - area_window - 1))
    print(f"Train: {data.index[0]} to {data.index[split_idx-1]} ({split_idx} bars)")
    print(f"Test:  {data.index[split_idx]} to {data.index[-1]} ({len(data)-split_idx} bars)")

    # --- Compute areas on full series ---
    areas = rolling_levy_area(prices_a, prices_b, area_window)

    # --- Shuffle test on training data ---
    print("\nRunning shuffle test on training data...")
    shuffle_info = shuffle_test(prices_a[:split_idx], prices_b[:split_idx],
                                area_window, n_shuffles=500)
    print(f"  Real mean |area|:    {shuffle_info['real_mean_signed_area']:.6f}")
    print(f"  Shuffle mean |area|: {shuffle_info['shuffle_mean_signed_area']:.6f}")
    print(f"  p-value (direction): {shuffle_info['p_value_direction']:.4f}")
    print(f"  p-value (autocorr):  {shuffle_info['p_value_autocorr']:.4f}")
    sig = shuffle_info['significant']
    if sig:
        drivers = []
        if shuffle_info['p_value_direction'] < 0.05:
            drivers.append("direction")
        if shuffle_info['p_value_autocorr'] < 0.05:
            drivers.append("autocorr")
        print(f"  Significant:         YES ✓  (driven by: {', '.join(drivers)})")
    else:
        print(f"  Significant:         NO ✗")

    if not shuffle_info["significant"]:
        print("\n  ⚠ WARNING: Area is NOT significantly different from shuffled null.")
        print("    This pair may not have exploitable path structure at this frequency.")
        print("    Proceeding anyway for comparison.\n")

    # --- Calibrate area threshold on training data ---
    train_areas = areas[:split_idx]
    train_areas_clean = train_areas[~np.isnan(train_areas)]
    # Use median absolute area as threshold — adaptive, not overfit to specific value
    area_threshold = np.percentile(np.abs(train_areas_clean), 25)
    print(f"Area threshold (train p25 |area|): {area_threshold:.6f}")

    # --- area density on training data ---
    grid, density = levy_density_stieltjes(train_areas_clean)

    # --- Run strategies on TEST data only ---
    print("\nRunning strategies on out-of-sample test data...")
    test_a = prices_a[split_idx:]
    test_b = prices_b[split_idx:]
    test_dates = dates[split_idx:]

    z_result = strategy_zscore(test_a, test_b, test_dates, spread_window,
                               entry_z, exit_z)
    signature_result = strategy_signature(test_a, test_b, test_dates, spread_window,
                                          area_window, entry_z, exit_z, area_threshold)

    # --- Report ---
    print("\n" + "=" * 70)
    print("OUT-OF-SAMPLE RESULTS")
    print("=" * 70)
    for r in [z_result, signature_result]:
        print(f"\n  {r.name}:")
        print(f"    Sharpe:         {r.sharpe:.3f}")
        print(f"    Total Return:   {r.total_return:.3%}")
        print(f"    Max Drawdown:   {r.max_drawdown:.3%}")
        print(f"    Trades:         {r.trades}")
        print(f"    Win Rate:       {r.win_rate:.1%}")
        print(f"    Avg Trade Ret:  {r.avg_trade_return:.4f}")

    # --- Interpretation ---
    print("\n" + "=" * 70)
    print("INTERPRETATION")
    print("=" * 70)
    sharpe_diff = signature_result.sharpe - z_result.sharpe
    trade_diff = z_result.trades - signature_result.trades
    print(f"  Sharpe difference (Signature - ZScore): {sharpe_diff:+.3f}")
    print(f"  Trade reduction (Signature filters out): {trade_diff} trades")

    if signature_result.trades < z_result.trades and signature_result.win_rate > z_result.win_rate:
        print("  → Path Signature area is filtering out bad trades (fewer trades, higher win rate)")
    elif signature_result.sharpe > z_result.sharpe:
        print("  → Path Signature area improves risk-adjusted returns")
    elif signature_result.sharpe < z_result.sharpe:
        print("  → Path Signature area did NOT improve this pair at this frequency")
        print("    This doesn't invalidate the concept — this frequency may not have enough path info")
    else:
        print("  → Results are similar — path signature area is neutral for this pair/frequency")

    # --- Plot (using full series for visual context, but metrics are OOS only) ---
    full_areas = rolling_levy_area(prices_a, prices_b, area_window)
    z_full = strategy_zscore(prices_a, prices_b, dates, spread_window, entry_z, exit_z)
    signature_full = strategy_signature(prices_a, prices_b, dates, spread_window,
                                        area_window, entry_z, exit_z, area_threshold)

    plot_results(data, z_full, signature_full, full_areas, shuffle_info,
                 grid, density, ticker_a, ticker_b)

    return {
        "z_result": z_result,
        "signature_result": signature_result,
        "shuffle_info": shuffle_info,
        "area_threshold": area_threshold,
    }

if __name__ == "__main__":
    USE_REAL_DATA = "--real" in sys.argv

    if USE_REAL_DATA:
        pairs = [
            ("XOM", "SLB"),      # Energy majors
            ("SPY", "QQQ"),       # Index / futures proxy
            ("KO", "PEP"),       # Consumer staples
            ("BTC-USD", "ETH-USD"),  # Crypto
        ]
        all_results = {}
        for ta, tb in pairs:
            print(f"\n{'#' * 70}")
            print(f"# PAIR: {ta} / {tb}")
            print(f"{'#' * 70}")
            try:
                results = run_backtest(ticker_a=ta, ticker_b=tb)
                all_results[(ta, tb)] = results
            except Exception as e:
                print(f"  ERROR: {e}")
                continue

    else:
        # Synthetic mode: test with known lead-lag structure
        print("=" * 70)
        print("RUNNING WITH SYNTHETIC DATA (use --real for Yahoo Finance)")
        print("=" * 70)

        all_results = {}
        configs = [
            ("Lead_A", "Lag_B", 0.3, 42, "Moderate lead-lag"),
            ("Sync_A", "Sync_B", 0.0, 99, "No lead-lag (null case)"),
            ("Strong_A", "Strong_B", 0.6, 17, "Strong lead-lag"),
        ]

        for name_a, name_b, strength, seed, desc in configs:
            print(f"\n{'#' * 70}")
            print(f"# {desc}: {name_a} / {name_b} (lead_lag={strength})")
            print(f"{'#' * 70}")

            data = generate_synthetic_pair(name_a, name_b,
                                           n_days=4000,
                                           lead_lag_strength=strength,
                                           seed=seed)
            prices_a = data[name_a].values
            prices_b = data[name_b].values
            dates = data.index.values

            spread_window = 120
            area_window = 80
            entry_z = 1.5
            exit_z = 0.3

            split_idx = int(len(data) * 0.6)
            print(f"Train: {data.index[0]} to {data.index[split_idx-1]}")
            print(f"Test:  {data.index[split_idx]} to {data.index[-1]}")

            areas = rolling_levy_area(prices_a, prices_b, area_window)

            print("\nShuffle test on training data...")
            shuffle_info = shuffle_test(prices_a[:split_idx], prices_b[:split_idx],
                                        area_window, n_shuffles=500)
            print(f"  Real mean |area|:    {shuffle_info['real_mean_signed_area']:.6f}")
            print(f"  Shuffle mean |area|: {shuffle_info['shuffle_mean_signed_area']:.6f}")
            print(f"  p-value (direction): {shuffle_info['p_value_direction']:.4f}")
            print(f"  p-value (autocorr):  {shuffle_info['p_value_autocorr']:.4f}")
            if shuffle_info['significant']:
                drivers = []
                if shuffle_info['p_value_direction'] < 0.05:
                    drivers.append("direction")
                if shuffle_info['p_value_autocorr'] < 0.05:
                    drivers.append("autocorr")
                print(f"  Significant:         YES  (driven by: {', '.join(drivers)})")
            else:
                print(f"  Significant:         NO")

            train_areas = areas[:split_idx]
            train_areas_clean = train_areas[~np.isnan(train_areas)]
            area_threshold = np.percentile(np.abs(train_areas_clean), 25)

            grid, density = levy_density_stieltjes(train_areas_clean)

            test_a = prices_a[split_idx:]
            test_b = prices_b[split_idx:]
            test_dates = dates[split_idx:]

            z_result = strategy_zscore(test_a, test_b, test_dates, spread_window, entry_z, exit_z)
            signature_result = strategy_signature(test_a, test_b, test_dates, spread_window,
                                                  area_window, entry_z, exit_z, area_threshold)

            print(f"\n  Z-Score:  Sharpe={z_result.sharpe:.3f}  Trades={z_result.trades}  WinRate={z_result.win_rate:.1%}")
            print(f"  Signature:    Sharpe={signature_result.sharpe:.3f}  Trades={signature_result.trades}  WinRate={signature_result.win_rate:.1%}")

            all_results[(name_a, name_b)] = {
                "z_result": z_result, "signature_result": signature_result,
                "shuffle_info": shuffle_info, "area_threshold": area_threshold,
                "desc": desc,
            }

            # Plot for each synthetic pair
            full_z = strategy_zscore(prices_a, prices_b, dates, spread_window, entry_z, exit_z)
            full_g = strategy_signature(prices_a, prices_b, dates, spread_window,
                                        area_window, entry_z, exit_z, area_threshold)
            plot_results(data, full_z, full_g, areas, shuffle_info,
                         grid, density, name_a, name_b)

    # Summary
    print(f"\n\n{'=' * 70}")
    print("CROSS-PAIR SUMMARY")
    print(f"{'=' * 70}")
    print(f"{'Pair':<18} {'Z Sharpe':>10} {'Sig Sharpe':>10} {'Z Trades':>10} {'Sig Trades':>10} {'Shuffle p':>10} {'Signature Helps?':>14}")
    print("-" * 80)
    for (ta, tb), res in all_results.items():
        z = res["z_result"]
        g = res["signature_result"]
        s = res["shuffle_info"]
        helps = "YES" if g.sharpe > z.sharpe else "NO"
        print(f"{ta}/{tb:<14} {z.sharpe:>10.3f} {g.sharpe:>10.3f} {z.trades:>10} {g.trades:>10} {s['p_value_direction']:>10.3f} {helps:>14}")
