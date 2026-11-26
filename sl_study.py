"""Research only: stop-loss-only exits on DAILY candles. No time exit, no profit target. Entry = next open after the signal.
Stop (as in the live alert) = max(min(10-day low, entry - 2 ATR), entry - 8%).  FIXED: stop never moves.  TRAIL: after every completed day the stop is raised to the
latest 10-day low (never lowered).  A stop is hit when a daily low touches it (gap-down exits at the open).  Trades still open at the last bar are closed at the last close and flagged."""
import sys
import numpy as np, pandas as pd
import engine, scanner
import backtest as B
import combo_study as C

COST, MINV = 0.003, 5e7


def sim_stop(i, O, L, Cl, rm10, S, trail):
    """Returns (exit bar, exit price, still_open)."""
    n, stop = len(O), S
    for j in range(i + 1, n):
        if O[j] <= stop: return j, O[j], False
        if L[j] <= stop: return j, stop, False
        if trail and rm10[j] > stop: stop = rm10[j]
    return n - 1, Cl[n - 1], True


def collect(data, idx):
    closes = pd.DataFrame({s: d["Close"] for s, d in data.items()})
    rs, rs_chg = engine.rs_panel(closes)
    secp = engine.sector_panel(closes, scanner.INDUSTRY) if scanner.INDUSTRY else None
    breadth = (closes > closes.ewm(span=200, adjust=False).mean()).where(closes.notna()).mean(axis=1)
    rng, rows = np.random.default_rng(11), []
    for sym, d in data.items():
        f = engine.features(d)
        f["rs"], f["rs_chg"], f["breadth"] = rs[sym].reindex(f.index), rs_chg[sym].reindex(f.index), breadth.reindex(f.index)
        f = engine.add_ctx(f, idx, secp[scanner.INDUSTRY[sym]] if secp is not None and scanner.INDUSTRY.get(sym) in getattr(secp, "columns", []) else None)
        e100 = d["Close"].ewm(span=100, adjust=False).mean()
        P = C.score_parts(d, f, e100, idx)
        O, L, Cl = (d[k].to_numpy(float) for k in ("Open", "Low", "Close"))
        rm10 = d["Low"].rolling(10).min().to_numpy()
        ATR = (f["atrp"] * f["close"]).to_numpy(); low10 = f["low10"].to_numpy()
        med = (d["Close"] * d["Volume"]).rolling(20).median()
        ok = ((med >= MINV) & (d["Close"] >= B.MIN_PRICE)).fillna(False).to_numpy() & f["below120"].notna().to_numpy()
        ok[-1] = False                                                                  # need a next-day entry
        base = ((f["close"] > f["ema200"]) & (f["slope200"] > 0)).fillna(False)
        sp = C.stack_pullback(f, e100)
        sets = {"Live Crossing": engine.s1_cross(f, guard=False) & (f["upwick"] <= .35),
                "Stack pullback + RelVol>=1.5": sp & base & pd.Series(P["rv_ok"], index=d.index),
                "Stack pullback (no volume filter)": sp & base}
        masks = {k: B.cooldown(v.fillna(False).to_numpy() & ok) for k, v in sets.items()}
        bl = ok & (rng.random(len(d)) < 1 / 60)                                          # random liquid stock-days = baseline for the same stop rule
        masks["Baseline: random liquid stock-day"] = bl
        for name, m in masks.items():
            for i in np.flatnonzero(m):
                e = O[i + 1]
                S = max(min(low10[i], e - 2 * ATR[i]), e * .92)
                if not (S < e) or np.isnan(S): continue
                for mode, tr in (("Fixed stop", False), ("Trailing stop", True)):
                    j, px, op = sim_stop(i + 1, O, L, Cl, rm10, S, tr)
                    rows.append((name, mode, d.index[i + 1], d.index[j], px / e - 1 - COST, (px - e) / (e - S), j - i - 1, op))
    return pd.DataFrame(rows, columns=["setup", "mode", "entry", "exit", "ret", "R", "hold", "open"])


def maxloss(g):
    run = best = 0
    for v in (g.sort_values("exit")["ret"] <= 0):
        run = run + 1 if v else 0; best = max(best, run)
    return best


def line(name, g, cut):
    if len(g) < 5: return f"| {name} | {len(g)} | - | - | - | - | - | - | - | - |"
    a, o = g[g["entry"] <= cut], g[g["entry"] > cut]
    gl = -g.ret[g.ret < 0].sum(); pf = g.ret[g.ret > 0].sum() / gl if gl > 0 else np.nan
    w = lambda x: f"{(x.ret > 0).mean()*100:.0f}" if len(x) else "-"
    r = lambda x: f"{x.R.mean():+.2f}" if len(x) else "-"
    return (f"| {name} | {len(g)} | {(g.ret>0).mean()*100:.0f} ({w(a)} / {w(o)}) | {g.R.mean():+.2f} ({r(a)} / {r(o)}) | {g.R.median():+.2f} | {g.ret.mean()*100:+.2f} | {pf:.2f} | "
            f"{g.hold.mean():.0f} | {g.open.mean()*100:.0f}% | {maxloss(g)} |")


def main() -> int:
    data = B.fetch(scanner.load_universe())
    scanner.load_segments()
    idx, tk = C.index500(B.PERIOD)
    t = collect(data, idx)
    sig = t[~t["setup"].str.startswith("Baseline")]
    dates = np.sort(sig["entry"].unique()); cut = dates[int(len(dates) * .6)]
    H = ("| Setup | trades | win % (IS / OOS) | avg R (IS / OOS) | median R | expectancy % net | profit factor | avg hold (days) | still open | longest losing streak |\n"
         "|---|---|---|---|---|---|---|---|---|---|")
    out = [f"# Stop-loss-only exits | {B.PERIOD} | {len(data)} stocks | IS entries <= {pd.Timestamp(cut).date()} < OOS | cost {COST*100:.1f}% | liquidity >= INR 5 cr",
           "No time exit and no profit target. Stop = max(min(10-day low, entry - 2 ATR), entry - 8%). Stop hit when the daily low touches it (gap-down exits at the open). R = profit / initial stop distance.",
           "Fixed = stop never moves. Trailing = stop raised to the latest completed 10-day low, never lowered. Open trades are valued at the last close (flagged). Survivorship bias applies; compare against the baseline row."]
    for mode in ("Fixed stop", "Trailing stop"):
        out += [f"\n## {mode}", H]
        for name in ["Live Crossing", "Stack pullback + RelVol>=1.5", "Stack pullback (no volume filter)", "Baseline: random liquid stock-day"]:
            out.append(line(name, t[(t["mode"] == mode) & (t["setup"] == name)], cut))
    open("report.md", "w").write("\n".join(out)); print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
