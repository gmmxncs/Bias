# Training report

Generated 2026-12-19T15:58:55+00:00 UTC. Data: 110304 candles of BTCUSDT 5m futures, 2025-12-01 to 2026-12-18.

## Out-of-sample result (4 walk-forward blocks, 34475 candles)

- Hit rate: **52.08%** (95% margin of error ±0.53%)
- Share of up candles in the test data: 49.58%
- Log loss: 0.6919 (a coin flip scores 0.6931; lower is better)
- Break-even hit rate for a binary option paying 85%: 54.05%

| Confidence filter | Candles | Hit rate | Avg gross, bp | Avg after fees, bp |
|---|---|---|---|---|
| All signals | 34475 | 52.08% | +0.11 | -9.89 |
| Up at 52% or more, or down at 52% or more | 15834 | 53.49% | +0.18 | -9.82 |
| Up at 54% or more, or down at 54% or more | 6331 | 53.81% | -0.09 | -10.09 |
| Up at 56% or more, or down at 56% or more | 2232 | 54.44% | +0.06 | -9.94 |
| Up at 58% or more, or down at 58% or more | 459 | 56.43% | -0.04 | -10.04 |

Fees assumed: 5 bp per side (10 bp round trip). 1 bp = 0.01%.

**Verdict:** the hit rate is above 50% by more than random noise on this test. Check the fee columns before trusting it.
After fees, no confidence level was profitable.

## Blocks

| Block start | Candles | Hit rate | Trees |
|---|---|---|---|
| 2026-08-20 | 8615 | 52.19% | 21 |
| 2026-09-19 | 8608 | 52.28% | 75 |
| 2026-10-19 | 8622 | 51.91% | 82 |
| 2026-11-18 | 8630 | 51.94% | 221 |

## Most used features (share of gain)

- rsi14: 12.9%
- cloc: 11.3%
- rsi6: 10.1%
- d_e7: 5.7%
- loww: 4.8%
- d_e25: 4.2%
- obv_dev: 4.1%
- hour: 3.7%
- atr14: 3.5%
- ret2: 3.4%
