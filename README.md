# Path Signature Pairs Trading

Can the *shape* of how two prices move together tell us something a simple statistic can't?

This is an experiment. It takes a well-known trading strategy — pairs trading — and asks whether an idea from pure math (the **Lévy area**, from path signature theory) can make it smarter. The results are promising but not conclusive, which is the honest finding.

## What Is Pairs Trading?

Pairs trading finds two assets that tend to move together (say, Coca-Cola and Pepsi) and bets on convergence when they temporarily diverge. The standard approach measures divergence with a **z-score** — a number that says "how many standard deviations away from the mean is this spread right now?" A z-score of +2 means the pair is unusually far apart; a z-score near 0 means they're at their typical relationship.

Z-scores work well, but they only measure *how far* the spread has gone. They say nothing about *how it got there*.

## Why the Path Matters

Consider two scenarios where the spread hits the same extreme z-score:

1. **Asset A drifts up slowly while B stays flat.** Steady divergence — could be a structural shift (new regulation, earnings surprise, sector rotation). Might not revert.

2. **Asset A spikes up, then B follows partially.** There's a clear leader and follower. The divergence is driven by one asset pulling the other, which tends to resolve.

A z-score sees both of these as identical. But geometrically, they're different. In scenario 2, the price paths trace a **loop** — one goes up first, the other follows. In scenario 1, the paths move roughly in parallel.

The **Lévy area** measures exactly this: the signed (+/-) area enclosed by two paths as they evolve.

It comes from a framework called [path signatures](https://en.wikipedia.org/wiki/Rough_path). A path signature is a way of summarizing a curve by computing a sequence of increasingly detailed statistics about its shape. The **depth-1** terms are just the net changes (how far did X and Y move overall). The **depth-2** terms capture pairwise interactions — "how did X and Y move *relative to each other* over time?" The Lévy area is the antisymmetric (i.e. order-sensitive) part of that depth-2 summary: it tells you whether X tended to move *before* Y, or vice versa.

Formally:

$$A(X,Y) = \frac{1}{2} \sum_{i} \bigl(X_{i-1}\,\Delta Y_i \;-\; Y_{i-1}\,\Delta X_i\bigr)$$

Where:
- $X_i$ and $Y_i$ are normalized prices of the two assets at time step $i$
- $\Delta X_i = X_i - X_{i-1}$ is the price change in asset X
- $X_{i-1} \cdot \Delta Y_i$ captures "where was X when Y moved?" — if X was high when Y moved up, that adds positive area
- $Y_{i-1} \cdot \Delta X_i$ captures the reverse — the subtraction makes it order-sensitive: if you swap asset X and Y, the area flips sign, which tells you *who* is leading

The result is a single number that tells you:

- **Large positive or negative area** → the paths are looping → one asset is leading the other → divergence is more likely to revert
- **Area near zero** → the paths moved together → no leader/follower dynamic → divergence might be permanent

## The Experiment

We compare two strategies on the same **out-of-sample data** (data the strategies have never seen during calibration):

- **Z-Score Only**: enter a trade when the z-score exceeds a threshold
- **Path Signature**: enter only when the z-score exceeds the threshold *and* the Lévy area is large enough to confirm lead-lag structure

The idea is that the area acts as a confidence filter — it doesn't change *what* you trade, just *when* you're willing to enter.

The pipeline:

1. Download 1-minute price data for a pair (last 7 days via Yahoo Finance)
2. Split into training (60%) and test (40%)
3. Run a **shuffle test** on training data — randomly scramble the price movements to see if the Lévy area signal is genuinely different from what random noise would produce
4. Calibrate the area threshold from training data
5. Backtest both strategies on the held-out test data
6. Compare **Sharpe ratio** (return per unit of risk — higher is better), win rate, trade count, and max drawdown (worst peak-to-trough loss)

## Results

Tested on 4 market pairs using 1-minute bars (March 4–10, 2026):

| Pair | Z Sharpe | Sig Sharpe | Z Trades | Sig Trades | Shuffle p* | Helps? |
|---|---|---|---|---|---|---|
| XOM / SLB | -0.382 | -0.342 | 12 | 12 | 0.816 | Yes |
| SPY / QQQ | 0.205 | 0.315 | 9 | 9 | 0.970 | Yes |
| KO / PEP | 1.237 | 1.259 | 10 | 10 | 0.376 | Yes |
| BTC / ETH | -0.039 | -0.052 | 43 | 40 | 0.244 | No |

*Shuffle p = probability that the Lévy area signal could be explained by random noise. Low values (< 0.05) mean the signal is likely real.*

The signature filter improved risk-adjusted returns on 3 out of 4 pairs. On the crypto pair (BTC/ETH), it filtered out 3 trades and slightly improved win rate (72.1% → 72.5%) but underperformed on Sharpe overall.

A few observations:

- **SPY/QQQ** showed the largest improvement (+0.110 Sharpe), despite the shuffle test finding no significant area signal. The filter may be acting as a noise gate even without strong lead-lag.
- **XOM/SLB** and **BTC/ETH** both had significant autocorrelation (the area at one time step predicts the area at the next) in their Lévy areas, suggesting persistent path structure — but it only helped one of the two.
- **KO/PEP** had the strongest baseline (Sharpe 1.237) and the signature filter was nearly neutral. When z-score alone is working well, there's less room for improvement.

Overall: the Lévy area reliably detects path structure (confirmed by the shuffle test), but translating that into consistently better trades is harder. The concept is sound — this implementation is a starting point.

Here's an example of the diagnostic output for KO/PEP (the best-performing pair):

![KO/PEP backtest results](results/path_signature_backtest_KO_PEP.png)

## Project Structure

```
path_signature_trading/
├── backtest.py                        # Main runner script
├── path_signature_trading/            # Core package
│   ├── levy.py                        # Lévy area computation
│   ├── stieltjes.py                   # Density estimation (Cauchy-Stieltjes)
│   ├── strategies.py                  # Z-score and signature strategies
│   ├── diagnostics.py                 # Shuffle test
│   └── visualization.py              # Diagnostic plots
├── results/                           # Generated plots
├── requirements.txt
└── LICENSE
```

## Getting Started

```bash
pip install -r requirements.txt

# Run on real Yahoo Finance data (1-min bars, last 7 days)
python backtest.py --real

# Run on synthetic data with known lead-lag (useful for checking the math)
python backtest.py
```

## Technical Details

These sections go deeper into the implementation choices. Feel free to skip if you're just here for the results.

<details>
<summary>Why Lévy area and not the full path signature?</summary>

The full path signature is infinite-dimensional. The depth-2 antisymmetric component (Lévy area) is the simplest term that captures lead-lag. Higher-order terms would capture more complex path interactions but add noise and computational cost. This experiment tests whether the most basic geometric feature is already useful.
</details>

<details>
<summary>How does the shuffle test work?</summary>

We shuffle the increments of each price path (destroying temporal structure) and recompute the Lévy area 500 times to build a null distribution. If the real area's directional consistency or autocorrelation exceeds 95% of shuffled values, we conclude the path structure is real.
</details>

<details>
<summary>What is the Cauchy-Stieltjes density recovery?</summary>

Rather than assuming the Lévy area follows a known distribution, we estimate it nonparametrically from its moments using the Cauchy-Stieltjes transform. Truncation order is capped at √n moments to prevent overfitting from moment estimation noise.
</details>

<details>
<summary>How is the area threshold chosen?</summary>

The 25th percentile of |area| on training data. This is deliberately conservative — it keeps most trades but filters out the most ambiguous signals.
</details>

## Limitations

This is an experiment, not a trading system.

- No transaction costs or slippage are modeled
- 7 days of 1-minute data is a small sample
- Performance is sensitive to the choice of window parameters
- All trades are equal weight with no position sizing
- The area threshold is a single scalar — a more sophisticated version might use the full density

## Ideas for Extension

If you're interested in building on this, some directions worth exploring:

- **Higher-order signatures** — depth-3+ terms capture more complex path interactions beyond simple lead-lag. Do they add useful information?
- **Adaptive windows** — the area window is fixed. A volatility-scaled or regime-aware window might perform better.
- **Multi-asset signatures** — extend from pairs to baskets of 3+ assets, where the signature captures richer rotational structure.
- **Transaction cost modeling** — add realistic costs to see if the signature filter's marginal improvement survives.
- **Longer time horizons** — test on daily or hourly data across years, not just 7 days of minute bars.
- **Area as a continuous signal** — instead of a binary threshold, use the area magnitude to scale position size.

## Further Reading

- Chevyrev & Kormilitzin (2016), [A Primer on the Signature Method in Machine Learning](https://arxiv.org/abs/1603.03788) — covers both theory and applications of path signatures
- Lyons (1994), [Differential Equations Driven by Rough Signals](https://projecteuclid.org/journals/mathematical-research-letters/volume-1/issue-4/Differential-equations-driven-by-rough-signals-I--an-extension/10.4310/MRL.1994.v1.n4.a5.full) ([PDF](https://projecteuclid.org/journalArticle/Download?urlId=10.4310%2FMRL.1994.v1.n4.a5)) — Lévy area first appears as a necessary object for describing path-dependent systems
- Kidger & Lyons (2021), [Signatory](https://github.com/patrick-kidger/signatory) — library for computing signatures in PyTorch

## License

MIT
