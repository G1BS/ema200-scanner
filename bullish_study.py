"""Research only: backtest the 3 new bullish setups separately and compare with the existing Crossing / zone_prod.
New setups: entry = first break above the signal candle's high within 3 sessions (gap-up fills at the open). Existing: next open (as in backtest.py).
h-day return = close h-1 bars after the entry bar (same convention as backtest.py). Liquidity: median 20d value >= INR 5 cr, price >= 20."""
import sys, logging
import numpy as np, pandas as pd
import engine, scanner
import backtest as B

COST, MINV, WAIT = 0.003, 5e7, 3
EXIST = {"Existing: Crossing (live)": lambda f: engine.s1_cross(f, guard=False) & (f["upwick"] <= .35), "Existing: zone_prod": engine.zone_prod}


def entry_for(i, O, H, new):
    """(entry bar, entry price) or None. New setups need a break above bar i's high within WAIT sessions."""
    n = len(O)
    if not new:
        return (i + 1, O[i + 1]) if i + 1 < n else None
    for j in range(i + 1, min(i + WAIT, n - 1) + 1):
        if H[j] > H[i]:
            return j, max(O[j], H[i])
    return None


def collect(data, nf):
    closes = pd.DataFrame({s: d["Close"] for s, d in data.items()})
    rs, rs_chg = engine.rs_panel(closes)
    secp = engine.sector_panel(closes, scanner.INDUSTRY) if scanner.INDUSTRY else None
    breadth = (closes > closes.ewm(span=200, adjust=False).mean()).where(closes.notna()).mean(axis=1)
    rows, mk, sigs_n = [], [], {}
    allsets = {**EXIST, **engine.NEW_SETUPS}
    for sym, d in data.items():
        f = engine.features(d)
        f["rs"], f["rs_chg"], f["breadth"] = rs[sym].reindex(f.index), rs_chg[sym].reindex(f.index), breadth.reindex(f.index)
        f = engine.add_ctx(f, nf, secp[scanner.INDUSTRY[sym]] if secp is not None and scanner.INDUSTRY.get(sym) in getattr(secp, "columns", []) else None)
        O, H, C = (d[k].to_numpy() for k in ("Open", "High", "Close"))
        n = len(d)
        entry_nx = d["Open"].shift(-1)
        fw = {h: d["Close"].shift(-h) / entry_nx - 1 for h in (10, 20)}
        med = (d["Close"] * d["Volume"]).rolling(20).median()
        ok = (med >= MINV) & (d["Close"] >= B.MIN_PRICE) & fw[20].notna() & f["below120"].notna()
        bs = ok.to_numpy()                                   # baseline = every liquid stock-day, so any entry date has a same-day average
        if bs.any():
            mk.append(pd.DataFrame({"date": d.index[bs], "r10": fw[10][bs].to_numpy(), "r20": fw[20][bs].to_numpy()}))
        for name, fn in allsets.items():
            new = name in engine.NEW_SETUPS
            for i in np.flatnonzero(B.cooldown((fn(f) & ok).fillna(False).to_numpy())):      # cooldown = no duplicate signal for the same stock+setup
                sigs_n[name] = sigs_n.get(name, 0) + 1
                en = entry_for(i, O, H, new)
                if en is None or en[0] + 19 >= n:
                    continue
                j, e = en
                rows.append({"setup": name, "date": d.index[j], "r10": C[j + 9] / e - 1, "r20": C[j + 19] / e - 1})
    t, m = pd.DataFrame(rows), pd.concat(mk)
    t["x10"] = t["r10"] - t["date"].map(m.groupby("date")["r10"].mean())
    t["x20"] = t["r20"] - t["date"].map(m.groupby("date")["r20"].mean())
    return t.dropna(subset=["x10", "x20"]), sigs_n


def stats(g):
    net = g["r10"] - COST
    gl = -net[net < 0].sum()
    pf = net[net > 0].sum() / gl if gl > 0 else np.nan
    cum = net.loc[g.sort_values("date").index].cumsum()
    dd = (cum.cummax() - cum).max() * 100 if len(cum) else np.nan
    return dict(n=len(g), x10=g.x10.mean() * 100, x20=g.x20.mean() * 100, win=(net > 0).mean() * 100, pf=pf, dd=dd)


def row(name, g, extra=""):
    if len(g) == 0:
        return f"| {name} | 0 | - | - | - | - | - | - |"
    s = stats(g)
    return f"| {name} | {s['n']}{extra} | {s['x10']:+.2f} | {s['x20']:+.2f} | {s['win']:.0f} | {s['pf']:.2f} | {s['dd']:.0f} |"


def main() -> int:
    data = B.fetch(scanner.load_universe())
    scanner.load_segments()
    t, sigs = collect(data, B.nifty(B.PERIOD))
    dates = np.sort(t["date"].unique()); cut = dates[int(len(dates) * .6)]
    weeks = max((t["date"].max() - t["date"].min()).days / 7, 1)
    H = "| Setup | n | excess r10 % | excess r20 % | win % (10d, net) | profit factor | max DD (pp) |\n|---|---|---|---|---|---|---|"
    out = [f"# New bullish setups vs existing | {B.PERIOD} | {len(data)} stocks | IS <= {pd.Timestamp(cut).date()} < OOS | cost {COST*100:.1f}% | liquidity >= INR 5 cr median",
           "Excess = vs same-day average liquid stock (gross). Win % and profit factor use 10-day returns net of cost. Max DD = peak-to-trough of cumulative trade returns in time order (pp), not a portfolio drawdown.",
           "New setups enter on a break above the signal candle high within 3 sessions; existing at next open. Survivorship bias applies: compare rows, do not read levels."]
    for title, g0 in (("Full period", t), ("In-sample", t[t["date"] <= cut]), ("OUT-OF-SAMPLE", t[t["date"] > cut])):
        out += [f"\n## {title}", H]
        for name in [*EXIST, *engine.NEW_SETUPS]:
            out.append(row(name, g0[g0["setup"] == name]))
    out.append("\n## Signals and fills")
    out.append("| Setup | signals | filled | fill % | per week (filled) |\n|---|---|---|---|---|")
    for name in [*EXIST, *engine.NEW_SETUPS]:
        k, g = sigs.get(name, 0), (t["setup"] == name).sum()
        out.append(f"| {name} | {k} | {g} | {g/k*100 if k else 0:.0f} | {g/weeks:.1f} |")
    open("report.md", "w").write("\n".join(out)); print("\n".join(out))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sys.exit(main())
