"""Research only: pattern-library setups (P01, P05, P07, P08, P09, P10) + already-built equivalents (P02, P03, P04, P06) vs live Crossing.
Same method as watchlist_study (5y, next-open entry, cooldown 10 bars/stock, liquidity >= INR 5 cr, excess vs same-day average liquid stock)."""
import sys
import numpy as np, pandas as pd
import engine, scanner
import backtest as B
import watchlist_study as w

NEWP = dict(engine.LIB_SETUPS)
EQUIV = {"P02 RETEST_200EMA (built earlier)": engine.w_retest, "P03 Bounce rising 200 (built earlier)": engine.n_bounce,
         "P04 RECLAIM_200EMA (built earlier)": engine.w_reclaim, "P06 Trend continuation (built earlier)": engine.n_trend}
w.SETS = {**NEWP, **EQUIV}
w.REF = {"Ref: Crossing (live)": w.REF["Ref: Crossing (live)"], "Ref: zone_prod": w.REF["Ref: zone_prod"]}
engine.WATCH_SETUPS.update(NEWP)          # so today's matches are listed too (script only; scanner never imports this)


def main() -> int:
    data = B.fetch(scanner.load_universe())
    scanner.load_segments()
    t, today = w.collect(data, B.nifty(B.PERIOD))
    dates = np.sort(t["date"].unique()); cut = dates[int(len(dates) * .6)]
    H = "| Pattern | n (per wk) | excess r10 % | excess r20 % | win % 10d | win % 20d | beat-avg % 10d | beat-avg % 20d |\n|---|---|---|---|---|---|---|---|"
    out = [f"# Pattern library | {B.PERIOD} | {len(data)} stocks | IS <= {pd.Timestamp(cut).date()} < OOS | cost {w.COST*100:.1f}% | liquidity >= INR 5 cr",
           "Excess = vs same-day average liquid stock (gross). Win % = net of cost. Entry next open. Survivorship bias: compare rows only."]
    for title, g0 in (("Full period", t), ("In-sample", t[t["date"] <= cut]), ("OUT-OF-SAMPLE", t[t["date"] > cut])):
        w0 = max((g0["date"].max() - g0["date"].min()).days / 7, 1)
        out += [f"\n## {title}", H] + [w.row(k, g0[g0["setup"] == k], w0) for k in [*w.SETS, *w.REF]]
    out += ["\n## Matches on the latest daily candle (preview only, nothing sent)", "| Pattern | Symbol | Close | EMA200 | Distance % |", "|---|---|---|---|---|"]
    cnt = {}
    for name, sym, c, e, dist in sorted(today, key=lambda x: (x[0], abs(x[4]))):
        if name not in NEWP: continue
        cnt[name] = cnt.get(name, 0) + 1
        if cnt[name] <= 8:
            out.append(f"| {name} | {sym} | {c:,.1f} | {e:,.1f} | {dist:+.1f} |")
    out.append("\nTotal matches today: " + (", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) or "none"))
    open("report.md", "w").write("\n".join(out)); print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
