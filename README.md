# NSE Early Leader Radar
Daily scan of all NSE EQ stocks (liquid only: price >= 20, 20d traded value >= INR 1 crore).

- **Breakouts**: RS >= 80 leaders within 5% of their 52-week high, breaking a 20-day high (<= 3% above it) on >= 1.5x volume out of a tight squeeze, 200 EMA rising.
- **Watch**: the same leaders still coiled within 1.5% under the 20-day high (set an alert at the level).
- Levels: stop under the 10-day low / 2x ATR (max 8% away).
- Rules live in `engine.py` and are validated by `backtest.py` (manual workflow `backtest`): 5y, full NSE universe, excess returns vs the average stock, in/out-of-sample split.

Setup: push to GitHub, add secrets TELEGRAM_TOKEN / TELEGRAM_CHAT_ID, run workflow `ema200-scan`. Runs Mon-Fri 17:00 IST.
Tunables (env): PICK_MAX, MIN_PRICE, MIN_AVG_VALUE, MAX_RISK.
