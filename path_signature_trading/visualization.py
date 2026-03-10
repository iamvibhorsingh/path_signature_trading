import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .strategies import BacktestResult

def plot_results(data: pd.DataFrame, z_result: BacktestResult,
                 signature_result: BacktestResult, areas: np.ndarray,
                 shuffle_info: dict, grid: np.ndarray, density: np.ndarray,
                 ticker_a: str, ticker_b: str):
    """Full diagnostic plot suite."""
    fig = plt.figure(figsize=(18, 22))
    gs = fig.add_gridspec(5, 2, hspace=0.35, wspace=0.3)

    dates = data.index

    # 1. Price paths
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(dates, data[ticker_a] / data[ticker_a].iloc[0], label=ticker_a, linewidth=0.8)
    ax1.plot(dates, data[ticker_b] / data[ticker_b].iloc[0], label=ticker_b, linewidth=0.8)
    ax1.set_title(f"Normalized Prices: {ticker_a} vs {ticker_b}", fontsize=12, fontweight="bold")
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 2. Rolling Lévy area
    ax2 = fig.add_subplot(gs[1, :])
    ax2.fill_between(dates, areas, 0, where=areas > 0, alpha=0.4, color="green", label="Area > 0 (A leads)")
    ax2.fill_between(dates, areas, 0, where=areas < 0, alpha=0.4, color="red", label="Area < 0 (B leads)")
    ax2.axhline(0, color="black", linewidth=0.5)
    ax2.set_title("Rolling Lévy Area (Depth-2 Path Signature)", fontsize=12, fontweight="bold")
    ax2.legend()
    ax2.grid(alpha=0.3)

    # 3. Cumulative returns comparison
    ax3 = fig.add_subplot(gs[2, :])
    ax3.plot(dates[1:], np.cumsum(z_result.returns), label=f"Z-Score (Sharpe: {z_result.sharpe:.2f})", linewidth=1)
    ax3.plot(dates[1:], np.cumsum(signature_result.returns), label=f"Path Signature (Sharpe: {signature_result.sharpe:.2f})", linewidth=1)
    ax3.set_title("Cumulative Strategy Returns", fontsize=12, fontweight="bold")
    ax3.legend()
    ax3.grid(alpha=0.3)

    # 4. Density via Stieltjes
    ax4 = fig.add_subplot(gs[3, 0])
    ax4.plot(grid, density, color="purple", linewidth=1.5)
    ax4.fill_between(grid, density, alpha=0.2, color="purple")
    ax4.set_title("Lévy Area Density (Stieltjes Inversion)", fontsize=11, fontweight="bold")
    ax4.set_xlabel("Lévy Area")
    ax4.set_ylabel("Density")
    ax4.grid(alpha=0.3)

    # 5. Shuffle test
    ax5 = fig.add_subplot(gs[3, 1])
    areas_clean = areas[~np.isnan(areas)]
    ax5.hist(np.abs(areas_clean), bins=50, alpha=0.5, label="Real |Area|", density=True)
    ax5.axvline(shuffle_info["real_mean_signed_area"], color="blue", linestyle="--",
                label=f"Real mean: {shuffle_info['real_mean_signed_area']:.4f}")
    ax5.axvline(shuffle_info["shuffle_mean_signed_area"], color="red", linestyle="--",
                label=f"Shuffle mean: {shuffle_info['shuffle_mean_signed_area']:.4f}")
    ax5.set_title(f"Shuffle Test (p={shuffle_info['p_value_direction']:.3f})", fontsize=11, fontweight="bold")
    ax5.legend(fontsize=8)
    ax5.grid(alpha=0.3)

    # 6. Trade return distributions
    ax6 = fig.add_subplot(gs[4, 0])
    if z_result.trade_returns:
        ax6.hist(z_result.trade_returns, bins=30, alpha=0.5, label="Z-Score", density=True)
    if signature_result.trade_returns:
        ax6.hist(signature_result.trade_returns, bins=30, alpha=0.5, label="Path Signature", density=True)
    ax6.set_title("Trade Return Distributions", fontsize=11, fontweight="bold")
    ax6.legend()
    ax6.grid(alpha=0.3)

    # 7. Metrics table
    ax7 = fig.add_subplot(gs[4, 1])
    ax7.axis("off")
    metrics = [
        ["Metric", "Z-Score", "Signature"],
        ["Sharpe", f"{z_result.sharpe:.3f}", f"{signature_result.sharpe:.3f}"],
        ["Total Return", f"{z_result.total_return:.3%}", f"{signature_result.total_return:.3%}"],
        ["Max Drawdown", f"{z_result.max_drawdown:.3%}", f"{signature_result.max_drawdown:.3%}"],
        ["Trades", f"{z_result.trades}", f"{signature_result.trades}"],
        ["Win Rate", f"{z_result.win_rate:.1%}", f"{signature_result.win_rate:.1%}"],
        ["Avg Trade Ret", f"{z_result.avg_trade_return:.4f}", f"{signature_result.avg_trade_return:.4f}"],
    ]
    table = ax7.table(cellText=metrics[1:], colLabels=metrics[0], loc="center",
                      cellLoc="center", colWidths=[0.35, 0.3, 0.3])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)

    # Color the better metric
    for row_idx in range(1, len(metrics)):
        try:
            z_val = float(metrics[row_idx][1].strip("%"))
            g_val = float(metrics[row_idx][2].strip("%"))
            # For drawdown, less negative is better
            if "Drawdown" in metrics[row_idx][0]:
                better = 2 if g_val > z_val else 1
            else:
                better = 2 if g_val > z_val else 1
            table[row_idx, better].set_facecolor("#d4edda")
        except (ValueError, IndexError):
            pass

    ax7.set_title("Performance Comparison", fontsize=11, fontweight="bold", pad=20)

    output_filename = f"path_signature_backtest_{ticker_a}_{ticker_b}.png"
    import os
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    plt.savefig(os.path.join(results_dir, output_filename), dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to '{results_dir}/{output_filename}'")
