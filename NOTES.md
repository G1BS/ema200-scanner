# NOTES: project memory (read this first, re-derive nothing)
Repo G1BS/ema200-scanner (private). NSE scanner on GitHub Actions + Telegram. No secrets in this file.

## Files
- `scanner.py` daily scan + alert (image + message). `engine.py` features, setups, quality score (shared by live + backtest).
- `dashboard.py` image. `listen.py` Telegram /scan /status /help listener. `discover.py` pattern-discovery engine. `backtest.py`, `check.py` research tools.
- Workflows: `scan.yml` (Mon-Fri 17:00 IST), `listen.yml` (every 15 min, 08:30-22:00 IST weekdays), `discover.yml` (Sun 15:30 IST), `backtest.yml` (manual; input `cmd`).
- State: Actions cache `state/` (shortlist.json, discoveries.json, disc_models.pkl). Never committed.

## Live setups (validated, 5y, ~1,900 NSE stocks, excess vs avg stock, 10d/20d)
- Cross (EMA-stack break near 200EMA, slope>=-0.5%/20d, upper wick<=.35): in-sample +0.3/+0.5, out-of-sample +0.5/+0.8.
- Breakout (RS>=80 leader, tight squeeze): IS +0.76/+1.41, OOS +0.88/+0.89. Pullback (RS>=80, near 50EMA): IS +0.36/+0.77, OOS +0.23/+0.53.
- NO edge: Approach (0-3% under 200EMA), Retest bounce, falling-200EMA reclaim, CUPID V-reclaim (negative). Shown only in a "watch" box.
- Quality score 0-100 (EMA 20, volume 15, momentum 20, RS 15, price action 15, risk/space 15); alert cutoff 65 (OOS +0.93/+1.02 vs +0.33/+0.60 all).
- Levels: entry zone, stop = under 10d low / 2xATR (max 8%), T1 2R, T2 3.5R, resistance cap = 40d high.
- Closer to 200EMA is NOT better (<=5% did worse than 5-12%). Pending, awaiting user OK: "no V-dip" filter (never >5% below 200EMA in last 20d): IS +0.52/+1.14, OOS +0.62/+1.26.
- All edges are small (about +0.3 to +1pp/10d). Survivorship bias flatters everything; always compare to the average-stock baseline.

## Discovery engine (discover.py)
Rows = stock-days sampled 1/5, ~90 features (+KMeans clusters, IsolationForest anomaly), target = 10d excess return vs same-day average (entry next open).
Split 50% discovery / 25% validation / 25% untouched test, 20-day embargo. Mine singles+pairs+parsimonious triples (|t|>=3.5), validate with date-block clustered t + Benjamini-Hochberg q=0.10,
final judge on test (BH again, net of 0.3% cost). Placebo (returns shuffled within date) must give ~0 survivors. Rules deduped by Jaccard>=0.6; reliability score 0-100.
Synthetic proof: finds a planted 1.2% pattern, 0 false rules on 6 null seeds; features proven causal (no look-ahead test). Weekly run saves rules; scan.yml shows live matches + avoid-pattern flags.

### First full discovery (Nov 17, 2,404 stocks, 6y): 903 candidates -> 232 validated -> 58 confirmed on test, placebo 0/0, 43 deduped rules
- Themes (~3 independent ideas): (1) laggard vs industry peers 5d (<= -2.8%) while stock RS>=75 / ADX>=33 / strong sector: +0.7 to +0.9%/10d, 4/4 test quarters; (2) sector RS>=78 persistence +0.4 to +0.6%; (3) steady leaders: tight BB width near 52w high, 21EMA rising, no dip below 200EMA in 120d.
- Not 200EMA-driven. Edges are broad tilts (hundreds of matches/wk), small after 0.3% cost. `month` atoms removed (too few independent months). Survivorship bias still flatters dip/rebound patterns.
- Live: matches ranked by number of agreeing rules, then score.

### Proximity decision (Nov 18)
- Backtest: 74% of old SET signals were >12% above 200EMA (96% of Breakouts >20%). Constraint dist -3%..+12% + score>=65: IS +0.26/+0.77, OOS +1.22/+1.44 (vs all: +0.44/+0.97, +0.95/+1.07). Scanner now enforces NEAR_MAX=12%. Discovery also runs inside the near-200EMA universe (discoveries_near.json).
- GitHub cron at :00/:15/:30/:45 was delayed up to 9h (alerts at 1-2 AM IST, listener ran 2x/day). Moved to off-peak minutes (scan 47 11, listen 7,22,37,52). If still unreliable: Cloudflare Worker webhook for instant /scan, or public repo for a long-poll listener.
- All analysis uses DAILY candles (yfinance interval=1d); "weekly" only refers to how often discovery re-learns.

## Operating (token-saving protocol)
- Read this file instead of re-explaining. Don't print big tables: use awk to keep only n / x10 / x20 columns. Poll runs with sleeps >=270s, one status call.
- Dispatch: POST /actions/workflows/<file>/dispatches {"ref":"main"}. Read research output: backtest/check workflows push `report.md` to branch `bt-results`; read via contents API, then delete the branch.
- Logs are unreachable from the sandbox: failures surface in the step name `diag ...` (rc, stage, note). rc: 0 ok, 3 telegram fail, 5 render fail, 6 photo fail, 7 follow-up msg fail.
- Gotchas: set git identity before commit; Telegram HTML needs escaped `<`; variant names containing `|` break markdown parsing; private-repo budget 2,000 min/month (listener ~1,250).
## Status / next
- Discovery first full run dispatched Nov 17; read its diag + Telegram report. Then monitor scans a few days; offer V-dip filter; optional Cloudflare Worker for instant /scan.
- User to revoke the GitHub PAT and Telegram bot token pasted in chat (revoked Telegram token breaks alerts: update repo secret).
- Gotcha: one NaN target poisons every conjunction containing the row (cand=0 on real data); build() and discover() now drop NaN y. Check diag 'stk=.. rows=.. atoms=..' to confirm data volume and start date (is yfinance period 7y valid? else use 10y).
- Nov 18 alert redesign: A-grade (score>=65) / B-grade (valid proven setup, lower score; backtest all-scores near-200EMA OOS +0.30/+0.67) / U (unproven). Message shows a funnel (scanned -> matched -> near 200EMA -> room -> A). Zero A-grade days ~1 in 3 by design. Discovery rules are now only a badge on listed stocks (SHOW_DISCOVERY=1 restores the standalone section). Near-200EMA discovery found 0 validated rules (low power).

## CORE IDEA (user's words, Nov 19): find stocks NEAR, CROSSING or BOUNCING off the 200 EMA that have good probability (studies or thesis). Example charts: CDSL, 360ONE = crossing from a tangled EMA stack; EMCURE = bounce off a rising 200 EMA.
- One list only ("200 EMA zone"): Crossing (A/B, validated), Trend breakout/pullback within 12% (A/B, validated), Bounce + Approaching (grade C = thesis only, backtest shows no edge). Discovery output is research, only a badge.
- To deploy: user pastes a fresh fine-grained GitHub token (repo ema200-scanner; Contents, Workflows, Actions = read/write; 1-day expiry), then revokes it. Telegram token lives in repo secret TELEGRAM_TOKEN (user can update it himself).
- Nov 19 replay: strict Cross missed the CDSL/360ONE circled days (21 EMA still BELOW 50, 200 slope -0.9..-1.1%). Corrected backtest (xmin=-1 = 21>50 truly optional): that family has NO reliable edge (IS x10 -0.36, OOS +0.11/+0.42). Strict Cross stays the only validated crossing (IS +0.69/+1.00, OOS +0.68/+1.12). 'Crossing (early)' is shown as grade C (thesis only) so the user's chart type is visible but labelled. (An earlier table in chat mislabelled xage=9999 as 'no 21>50 rule'; it still required 21>50 and was wrong for this claim.)
- Nov 20: liquidity gate = median 20d traded value >= INR 5 cr (+avg>=1 cr, <=1 pinned-range day). At that liquidity: Cross IS +0.49/+0.68, OOS +0.44/+0.56; Trend pullback IS -0.05/-0.15, OOS -0.02/+0.19 (no edge -> grade C); near-200EMA Breakout rare (n 3 IS / 54 OOS); A-grade (score>=65) IS +0.11/+0.26, OOS +1.15/+1.26 (mixed).
