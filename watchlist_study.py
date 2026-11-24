"""Research only: 5 independent 200 EMA price-action setups, each backtested alone, vs existing engine setups.
Entry = next open after the signal candle (same convention as backtest.py). Excess = vs same-day average liquid stock (gross).
Win % = net of 0.3% cost. Liquidity: median 20d value >= INR 5 cr, price >= 20. Output: report.md (also lists today's matches; nothing is sent to Telegram)."""
import sys, logging
import numpy as np, pandas as pd
import engine, scanner
import backtest as B

COST, MINV = 0.003, 5e7
SETS = {**{k: v for k, v in engine.WATCH_SETUPS.items()}, "BOUNCE_200EMA + volume>20d": lambda f: engine.w_bounce(f, vol=True)}
REF = {"Ref: Crossing (live)": lambda f: engine.s1_cross(f, guard=False) & (f["upwick"] <= .35), "Ref: zone_prod": engine.zone_prod,
       "Ref: old Approaching (s2)": engine.s2_approach, "Ref: old Bounce (s3)": engine.s3_retest}


def collect(data, nf):
    closes = pd.DataFrame({s: d["Close"] for s, d in data.items()})
    rs, rs_chg = engine.rs_panel(closes)
    secp = engine.sector_panel(closes, scanner.INDUSTRY) if scanner.INDUSTRY else None
    breadth = (closes > closes.ewm(span=200, adjust=False).mean()).where(closes.notna()).mean(axis=1)
    rows, mk, today = [], [], []
    for sym, d in data.items():
        f = engine.features(d)
        f["rs"], f["rs_chg"], f["breadth"] = rs[sym].reindex(f.index), rs_chg[sym].reindex(f.index), breadth.reindex(f.index)
        f = engine.add_ctx(f, nf, secp[scanner.INDUSTRY[sym]] if secp is not None and scanner.INDUSTRY.get(sym) in getattr(secp, "columns", []) else None)
        entry = d["Open"].shift(-1)
        fw = {h: (d["Close"].shift(-h) / entry - 1).to_numpy() for h in (10, 20)}
        med = (d["Close"] * d["Volume"]).rolling(20).median()
        liq = ((med >= MINV) & (d["Close"] >= B.MIN_PRICE)).fillna(False)
        ok = (liq & pd.Series(~np.isnan(fw[20]), index=d.index) & f["below120"].notna()).to_numpy()
        mk.append(pd.DataFrame({"date": d.index[ok], "r10": fw[10][ok], "r20": fw[20][ok]}))
        for name, fn in {**SETS, **REF}.items():
            raw = fn(f).fillna(False).to_numpy()
            if liq.iloc[-1] and raw[-1] and name in engine.WATCH_SETUPS:
                today.append((name, sym, float(d["Close"].iloc[-1]), float(f["ema200"].iloc[-1]), float(f["dist"].iloc[-1] * 100)))
            for i in np.flatnonzero(B.cooldown(raw & ok)):                  # cooldown: no duplicate signal for the same stock + setup
                rows.append((name, d.index[i], fw[10][i], fw[20][i]))
    t, m = pd.DataFrame(rows, columns=["setup", "date", "r10", "r20"]), pd.concat(mk)
    t["x10"] = t["r10"] - t["date"].map(m.groupby("date")["r10"].mean())
    t["x20"] = t["r20"] - t["date"].map(m.groupby("date")["r20"].mean())
    return t.dropna(subset=["x10", "x20"]), today


def row(name, g, weeks):
    if len(g) == 0:
        return f"| {name} | 0 | - | - | - | - | - | - |"
    return (f"| {name} | {len(g)} ({len(g)/weeks:.1f}/wk) | {g.x10.mean()*100:+.2f} | {g.x20.mean()*100:+.2f} | "
            f"{((g.r10-COST)>0).mean()*100:.0f} | {((g.r20-COST)>0).mean()*100:.0f} | {(g.x10>0).mean()*100:.0f} | {(g.x20>0).mean()*100:.0f} |")


def main() -> int:
    data = B.fetch(scanner.load_universe())
    scanner.load_segments()
    t, today = collect(data, B.nifty(B.PERIOD))
    dates = np.sort(t["date"].unique()); cut = dates[int(len(dates) * .6)]
    H = "| Setup | n (per wk) | excess r10 % | excess r20 % | win % 10d | win % 20d | beat-avg % 10d | beat-avg % 20d |\n|---|---|---|---|---|---|---|---|"
    out = [f"# 200 EMA price-action setups | {B.PERIOD} | {len(data)} stocks | IS <= {pd.Timestamp(cut).date()} < OOS | cost {COST*100:.1f}% | liquidity >= INR 5 cr",
           "Excess = vs same-day average liquid stock (gross). Win % = net of cost. Beat-avg % = share of trades that beat the average stock. Entry next open. Survivorship bias: compare rows only."]
    for title, g0 in (("Full period", t), ("In-sample", t[t["date"] <= cut]), ("OUT-OF-SAMPLE", t[t["date"] > cut])):
        w0 = max((g0["date"].max() - g0["date"].min()).days / 7, 1)
        out += [f"\n## {title}", H] + [row(k, g0[g0["setup"] == k], w0) for k in [*SETS, *REF]]
    out += ["\n## Matches on the latest daily candle (preview only, not sent to Telegram)", "| Setup | Symbol | Close | EMA200 | Distance % |", "|---|---|---|---|---|"]
    cnt = {}
    for name, sym, c, e, dist in sorted(today, key=lambda x: (x[0], abs(x[4]))):
        cnt[name] = cnt.get(name, 0) + 1
        if cnt[name] <= 12:
            out.append(f"| {name}{' (WATCH)' if name in engine.WATCH_ONLY else ''} | {sym} | {c:,.1f} | {e:,.1f} | {dist:+.1f} |")
    out.append("\nTotal matches today: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt.items())) + " (first 12 per setup shown)")
    open("report.md", "w").write("\n".join(out)); print("\n".join(out))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sys.exit(main())
