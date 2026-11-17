# NSE 200 EMA Zone Radar
Daily scan of all liquid NSE EQ stocks (price >= 20, 20d traded value >= INR 1 crore).

**Rule (engine.zone_prod):** price closes above the whole 21/50/200 EMA stack within the last 5 days, after the EMAs were tangled
(<= 4% apart), 21 EMA crossed above the 50 within 10 bars, price -3%..+12% from the 200 EMA, volume >= 1.5x (3 bars),
RSI 50-72 and rising, 200 EMA flat or rising (slope >= -0.5% per 20 bars). Stop: under the 10-day low / 2x ATR (max 8%).

Validated with `backtest.py` (manual workflow `backtest`): 5y, ~1,900 NSE stocks, excess vs the average stock:
+0.4pp over 10 days, +0.7pp over 20, in-sample and out-of-sample. `check.py` replays the rule on named stocks.
Setup: secrets TELEGRAM_TOKEN / TELEGRAM_CHAT_ID, run workflow `ema200-scan`. Schedule: Mon-Fri 17:00 IST.

**On-demand scan:** message the bot `/scan` (also `/status`, `/help`). A lightweight listener checks Telegram every 15 min
(Mon-Fri 08:30-22:00 IST, sized for a private repo's 2,000 free Actions minutes), so expect a reply within ~15 min.
