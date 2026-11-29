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

## Trade Decision Assistant

The assistant adds a Telegram card for each new or changed shortlist recommendation. It reads the live scanner's existing
grade, close, entry zone, stop, targets, and resistance room; it does not change screening or indicator calculations.
Grade A inside the proposed entry zone is **TAKE THE TRADE**; below the zone is **WAIT FOR ENTRY**. Grade B stays
**WAIT FOR ENTRY** under the scanner's current watch classification; grade C is **DO NOT TRADE**. For A/B setups, a price
beyond the proposed entry zone or at/below the proposed stop is **SETUP EXPIRED**. Existing shortlist and daily summary
alerts remain in place.

Suggested sizing defaults to ₹1,000 risk budget per setup and ₹1,00,000 maximum investment. Override with GitHub Actions
repository variables `TRADE_RISK_INR` and `TRADE_CAPITAL_INR`. Quantity is the smaller of the whole-share quantity at the
risk budget and the capital cap; maximum loss is calculated from that quantity and the proposed entry midpoint-to-stop
distance. Telegram shows the scanner's latest daily close as current price. No order is placed automatically.

Use **TAKE TRADE** or **SKIP TRADE** on an A/B setup card; **VIEW DETAILS** returns the recorded levels and rationale.
`/trades` reports accepted and skipped performance, skipped setups reaching T1 or the stop, and expired setups.
After executing a trade manually, record its fill with `/entry SYMBOL PRICE`. Skipped setups are followed hypothetically
from the original proposed entry, stop, and T1 using later daily OHLC; if one candle touches both stop and target, it is
counted as a stop. Tracking state lives in the existing GitHub Actions cache and is not committed to the repository.

Buttons and trade commands work with either the existing 15-minute poller or the Cloudflare webhook. If using the webhook,
deploy the updated `cloudflare/worker.js` and run the `telegram-webhook` workflow with `action=set` so Telegram subscribes
to callback queries as well as messages. The worker continues to use its existing `GH_TOKEN`, `WEBHOOK_SECRET`,
`TELEGRAM_CHAT_ID`, and `GH_REPO` settings. The new `trade-decision` workflow must be present on the default branch.

**Live-rule note:** on the current source branch, `scanner.py` selects from its `PROVEN`/`UNPROVEN` multi-setup functions;
`engine.zone_prod` is defined in `engine.py` but is not called by the live scanner. The assistant deliberately follows the
live shortlist and its A/B/C grade instead of evaluating a separate rule.
