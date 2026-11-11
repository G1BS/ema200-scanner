# NSE 200-EMA Scanner
Daily scan of all NSE EQ stocks; outputs names within ±5% of the 200 EMA.

## Setup
1. Create a GitHub repo, push these files.
2. (Optional alerts) Repo > Settings > Secrets: TELEGRAM_TOKEN, TELEGRAM_CHAT_ID.
3. Actions tab > ema200-scan > Run workflow (first run). Then it runs Mon-Fri 17:00 IST.

Results: Actions run page (job summary) and optional Telegram. No files are stored.
Local: pip install -r requirements.txt && python scanner.py
Tunables (env): BAND, EMA_SPAN, MIN_PRICE, MIN_AVG_VALUE (0 = include illiquid).
