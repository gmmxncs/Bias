# Training report

Generated 2026-12-19T16:18:29+00:00 UTC. Data: 815040 one-minute candles of BTCUSDT futures (2025-06-01 to 2026-12-18), turned into 5m, 1m, 3m, 15m, 30m, 1h, 4h and 1d candles.

## Does adding other timeframes help?

| Feature set | Features | Hit rate | Margin of error | Log loss |
|---|---|---|---|---|
| 5m indicators only | 30 | 52.31% | ±0.53% | 0.6919 |
| 5m plus other timeframes | 79 | 52.05% | ±0.53% | 0.6920 |

A coin flip scores a log loss of 0.6931. Lower is better, and a real improvement shows up as a clearly lower log loss, not just a slightly higher hit rate.
Exported to model.json: **5m indicators only**, chosen by lower out-of-sample log loss.

## Out-of-sample result for the exported set (4 walk-forward blocks, 34475 candles)

- Hit rate: **52.31%** (95% margin of error ±0.53%)
- Share of up candles in the test data: 49.58%
- Break-even hit rate for a binary option paying 85%: 54.05%

| Confidence filter | Candles | Hit rate | Avg gross, bp | Avg after fees, bp |
|---|---|---|---|---|
| All signals | 34475 | 52.31% | +0.17 | -9.83 |
| Confidence 52% or more | 13411 | 53.57% | +0.02 | -9.98 |
| Confidence 54% or more | 4356 | 54.43% | -0.07 | -10.07 |
| Confidence 56% or more | 1109 | 56.99% | +0.53 | -9.47 |
| Confidence 58% or more | 137 | 59.12% | +0.90 | -9.10 |

Fees assumed: 5 bp per side (10 bp round trip). 1 bp = 0.01%.

**Verdict:** the hit rate is above 50% by more than random noise on this test. Check the fee columns before trusting it.
After fees, no confidence level was profitable.

## Blocks

| Block start | Candles | Hit rate | Trees |
|---|---|---|---|
| 2026-08-20 | 8615 | 52.32% | 21 |
| 2026-09-19 | 8608 | 52.27% | 75 |
| 2026-10-19 | 8622 | 52.39% | 107 |
| 2026-11-18 | 8630 | 52.26% | 84 |

## Most used features (share of gain)

- rsi6: 9.1%
- cloc: 8.5%
- loww: 6.1%
- d_e7: 5.7%
- rsi14: 5.4%
- e3_e7: 4.8%
- st_dist: 4.3%
- d_e25: 4.2%
- ret5: 3.9%
- upw: 3.6%
