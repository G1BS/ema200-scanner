# Replay (last bar)

| Symbol | Setups matched | Score | vs 200EMA | RSI | ADX | Vol3 | RS | 200 slope | Liquid | Cross rule fails on |
|---|---|---|---|---|---|---|---|---|---|---|
| E2E | - | 40 | +10.0% | 48 | 22 | 1.8x | 93 | +1.5% | Y | tangle<=4%, stack<=5d, 21>50<=10d, rsi50-80 rising |

## Days each setup fired inside the window
| Symbol | Date | Setups | vs 200EMA | Score | RSI | Vol3 |
|---|---|---|---|---|---|---|
| Date | vs 200EMA | Liquidity (median 20d) | locked days | 200 slope | Score | Retest fails | Approach fails |
|---|---|---|---|---|---|---|---|
| 2026-11-20 | +0.9% | ₹95.2cr/PASS | 1 | +2.4% | 32 | green candle, strong close, RSI up vs 2d | 0-3% under 200, above 21EMA, 21EMA rising, RSI 45-65, RSI rising |
| 2026-11-23 | -4.1% | ₹95.2cr/PASS | 0 | +2.2% | 29 | 5d low touched 200EMA, close 0-6% above 200, green candle, strong close, RSI up vs 2d | 0-3% under 200, above 21EMA, 21EMA rising, RSI 45-65, RSI rising |
| 2026-11-25 | -3.9% | ₹92.3cr/PASS | 0 | +1.8% | 29 | 5d low touched 200EMA, close 0-6% above 200, green candle, strong close, RSI up vs 2d | 0-3% under 200, above 21EMA, 21EMA rising, RSI 45-65, RSI rising |
| 2026-11-26 | +0.9% | ₹84.0cr/PASS | 0 | +1.6% | 33 | 5d low touched 200EMA | 0-3% under 200, above 21EMA, 21EMA rising, RSI 45-65, RSI rising |
| 2026-11-27 | +5.7% | ₹87.6cr/PASS | 0 | +1.5% | 38 | 5d low touched 200EMA | 0-3% under 200, above 21EMA, 21EMA rising, RSI 45-65 |
| 2026-11-30 | +10.9% | ₹92.3cr/PASS | 0 | +1.4% | 39 | 5d low touched 200EMA, close 0-6% above 200 | 0-3% under 200, 21EMA rising |
| 2026-12-01 | +9.3% | ₹92.3cr/PASS | 0 | +1.4% | 40 | 5d low touched 200EMA, close 0-6% above 200, green candle, strong close | 0-3% under 200, above 21EMA, 21EMA rising |
| 2026-12-02 | +10.0% | ₹92.3cr/PASS | 0 | +1.5% | 40 | 5d low touched 200EMA, close 0-6% above 200, green candle, RSI up vs 2d | 0-3% under 200, 21EMA rising |
| E2E | 2026-11-20 | why-not-Cross | +0.9% | tangle 20.4% stack -1 21>50 -1 vol 1.8 rsi 37 slope +2.5% wick 0.16 | fails: tangle<=4%, stack<=5d, 21>50<=10d, rsi50-80 rising |
| E2E | 2026-11-23 | why-not-Cross | -4.1% | tangle 19.5% stack -1 21>50 -1 vol 1.8 rsi 34 slope +2.2% wick 0.45 | fails: dist, tangle<=4%, stack<=5d, 21>50<=10d, rsi50-80 rising, wick<=.35 |
| E2E | 2026-11-25 | why-not-Cross | -3.9% | tangle 18.7% stack -1 21>50 -1 vol 1.8 rsi 34 slope +1.9% wick 0.21 | fails: dist, tangle<=4%, stack<=5d, 21>50<=10d, rsi50-80 rising |
| E2E | 2026-11-26 | why-not-Cross | +0.9% | tangle 17.9% stack -1 21>50 -1 vol 1.8 rsi 39 slope +1.7% wick 0.00 | fails: tangle<=4%, stack<=5d, 21>50<=10d, rsi50-80 rising |
| E2E | 2026-11-27 | why-not-Cross | +5.7% | tangle 17.4% stack -1 21>50 -1 vol 1.8 rsi 44 slope +1.6% wick 0.03 | fails: tangle<=4%, stack<=5d, 21>50<=10d, rsi50-80 rising |
| E2E | 2026-11-30 | why-not-Cross | +10.9% | tangle 17.0% stack -1 21>50 -1 vol 1.8 rsi 49 slope +1.5% wick 0.00 | fails: tangle<=4%, stack<=5d, 21>50<=10d, rsi50-80 rising |
| E2E | 2026-12-01 | why-not-Cross | +9.3% | tangle 16.6% stack -1 21>50 -1 vol 1.8 rsi 48 slope +1.5% wick 0.11 | fails: tangle<=4%, stack<=5d, 21>50<=10d, rsi50-80 rising |
| E2E | 2026-12-02 | why-not-Cross | +10.0% | tangle 16.2% stack -1 21>50 -1 vol 1.8 rsi 48 slope +1.5% wick 0.25 | fails: tangle<=4%, stack<=5d, 21>50<=10d, rsi50-80 rising |