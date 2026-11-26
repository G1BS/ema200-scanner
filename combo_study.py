"""Research only: tests the '200 EMA Swing Strategy - Indicator Combination' framework (21/50/100/200 EMA, ADX, RSI, RelVol, RS vs Nifty 500, regime, 100-pt score).
Each of 3 setups (breakout / EMA-stack pullback / reclaim) is tested separately: raw -> doc baseline (200 EMA rising) -> one filter at a time -> all filters -> score cut-offs.
Entry next open, cooldown 10 bars per stock+setup, liquidity >= INR 5 cr median value, cost 0.3%. Output: report.md. Nothing touches the scanner."""
import sys
import numpy as np, pandas as pd
import engine, scanner
import backtest as B

COST, MINV = 0.003, 5e7


def index500(period):
    import yfinance as yf
    for tk in ("^CRSLDX", "^NSEI"):
        try:
            s = scanner.retry(lambda: yf.download(tk, period=period, interval="1d", auto_adjust=True, progress=False))["Close"].squeeze().dropna()
            if len(s) > 500: return s, tk
        except Exception:
            pass
    raise RuntimeError("no index data")


def stack_pullback(f, e100):                 # doc setup 2: 21>50>100>200, price dips into the 21/50 EMA zone, closes back above previous high
    touch = (f["low"] / f["ema21"] - 1).between(-.03, .01) | (f["low"] / f["ema50"] - 1).between(-.03, .01)
    return (f["ema21"] > f["ema50"]) & (f["ema50"] > e100) & (e100 > f["ema200"]) & touch & (f["close"] > f["phigh"])


def score_parts(d, f, e100, idx):
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    sl100 = e100 / e100.shift(20) - 1
    rv = v / v.rolling(20).mean().shift(1)
    cmf = (((2 * c - h - l) / (h - l).replace(0, np.nan)).fillna(0) * v).rolling(20).sum() / v.rolling(20).sum()
    ix = idx.reindex(d.index, method="ffill")
    rs = {k: (c / c.shift(k)) - (ix / ix.shift(k)) for k in (21, 63, 126)}
    ie = idx.ewm(span=200, adjust=False).mean()
    idist, islope = (idx / ie - 1).reindex(d.index, method="ffill"), (ie / ie.shift(20) - 1).reindex(d.index, method="ffill")
    reg = pd.Series(np.where((idist > .02) & (islope > 0), 2, np.where((idist < -.02) & (islope < 0), 0, 1)), index=d.index)
    b = lambda x: x.fillna(False).astype(float)
    s_ema = 5 * (b(f["close"] > f["ema200"]) + b(f["slope200"] >= -.005) + b(f["sl50"] > 0) + b(sl100 >= -.005) + b(f["close"] > f["ema21"]))
    s_adx = 5 * (b(f["adx"] >= 20) + b(f["pdi"] > f["mdi"]) + b(f["adx_up"]))
    s_rsi = 7 * b(f["rsi"] > 50) + 3 * b(f["rsi"] > f["rsi5"])
    s_rv = np.where(rv >= 1.5, 15, np.where(rv >= 1.2, 8, 0))
    s_cmf = np.where(cmf > .05, 10, np.where(cmf > 0, 5, 0))
    s_rs = 8 * b(rs[63] > 0) + 3 * b(rs[21] > 0) + 4 * b(rs[126] > 0)
    s_reg = np.array([0, 5, 10])[reg.to_numpy()]
    score = s_ema + s_adx + s_rsi + s_rv + s_cmf + s_rs + s_reg
    return dict(score=score.to_numpy(), adx_ok=(b(f["adx"] >= 20) * b(f["pdi"] > f["mdi"])).to_numpy() == 1, rsi_ok=(f["rsi"] > 50).to_numpy(),
                rv_ok=(rv >= 1.5).to_numpy(), rs_ok=(rs[63] > 0).to_numpy(), reg=reg.to_numpy())


def collect(data, idx):
    closes = pd.DataFrame({s: d["Close"] for s, d in data.items()})
    rs, rs_chg = engine.rs_panel(closes)
    secp = engine.sector_panel(closes, scanner.INDUSTRY) if scanner.INDUSTRY else None
    breadth = (closes > closes.ewm(span=200, adjust=False).mean()).where(closes.notna()).mean(axis=1)
    rows, mk = [], []
    for sym, d in data.items():
        f = engine.features(d)
        f["rs"], f["rs_chg"], f["breadth"] = rs[sym].reindex(f.index), rs_chg[sym].reindex(f.index), breadth.reindex(f.index)
        f = engine.add_ctx(f, idx, secp[scanner.INDUSTRY[sym]] if secp is not None and scanner.INDUSTRY.get(sym) in getattr(secp, "columns", []) else None)
        e100 = d["Close"].ewm(span=100, adjust=False).mean()
        P = score_parts(d, f, e100, idx)
        q = engine.quality(f).to_numpy()
        entry = d["Open"].shift(-1)
        fw = {h: (d["Close"].shift(-h) / entry - 1).to_numpy() for h in (10, 20)}
        med = (d["Close"] * d["Volume"]).rolling(20).median()
        ok = ((med >= MINV) & (d["Close"] >= B.MIN_PRICE) & d["Close"].notna()).fillna(False).to_numpy() & ~np.isnan(fw[20]) & f["below120"].notna().to_numpy()
        mk.append(pd.DataFrame({"date": d.index[ok], "r10": fw[10][ok], "r20": fw[20][ok]}))
        base = ((f["close"] > f["ema200"]) & (f["slope200"] > 0)).fillna(False).to_numpy()
        sets = {"1 Breakout above 200 EMA": engine.pl_breakout(f), "2 EMA-stack pullback (21>50>100>200)": stack_pullback(f, e100),
                "3 200 EMA reclaim": engine.w_reclaim(f), "Ref: Crossing (live)": engine.s1_cross(f, guard=False) & (f["upwick"] <= .35)}
        for name, s in sets.items():
            for i in np.flatnonzero(B.cooldown(s.fillna(False).to_numpy() & ok)):
                rows.append((name, d.index[i], fw[10][i], fw[20][i], bool(base[i]), P["score"][i], q[i], bool(P["adx_ok"][i]), bool(P["rsi_ok"][i]),
                             bool(P["rv_ok"][i]), bool(P["rs_ok"][i]), int(P["reg"][i])))
    t = pd.DataFrame(rows, columns=["setup", "date", "r10", "r20", "base", "score", "qual", "adx", "rsi", "rv", "rs", "reg"])
    m = pd.concat(mk)
    t["x10"] = t["r10"] - t["date"].map(m.groupby("date")["r10"].mean())
    t["x20"] = t["r20"] - t["date"].map(m.groupby("date")["r20"].mean())
    return t.dropna(subset=["x10", "x20"])


def stat(g):
    net = g["r10"] - COST
    gl = -net[net < 0].sum()
    cum = net.loc[g.sort_values("date").index].cumsum()
    return net.mean() * 100, (net > 0).mean() * 100, (net[net > 0].sum() / gl if gl > 0 else np.nan), ((cum.cummax() - cum).max() * 100 if len(cum) else np.nan)


def row(name, g, ref, cut, weeks):
    if len(g) < 5: return f"| {name} | {len(g)} | - | - | - | - | - | - | - |"
    a, o = g[g["date"] <= cut], g[g["date"] > cut]
    ex, wn, pf, dd = stat(g)
    return (f"| {name} | {len(g)} ({len(g)/weeks:.1f}/wk) | {len(g)/max(len(ref),1)*100:.0f}% | {ex:+.2f} | {a.x10.mean()*100:+.2f} / {(o.x10.mean()*100):+.2f} | "
            f"{(a.x20.mean()*100):+.2f} / {(o.x20.mean()*100):+.2f} | {wn:.0f} | {pf:.2f} | {dd:.0f} |")


def main() -> int:
    data = B.fetch(scanner.load_universe())
    scanner.load_segments()
    idx, tk = index500(B.PERIOD)
    t = collect(data, idx)
    dates = np.sort(t["date"].unique()); cut = dates[int(len(dates) * .6)]
    weeks = max((t["date"].max() - t["date"].min()).days / 7, 1)
    H = ("| Experiment | n (per wk) | kept vs baseline | expectancy r10 % (net) | excess r10 % IS / OOS | excess r20 % IS / OOS | win % 10d | profit factor | max DD (pp) |\n"
         "|---|---|---|---|---|---|---|---|---|")
    out = [f"# Indicator-combination study | {B.PERIOD} | {len(data)} stocks | index for RS/regime: {tk} | IS <= {pd.Timestamp(cut).date()} < OOS | cost {COST*100:.1f}% | liquidity >= INR 5 cr",
           "Excess = vs same-day average liquid stock (gross). Expectancy / win / profit factor use 10-day returns net of cost. Max DD = peak-to-trough of cumulative trade returns in time order (pp), only comparable between rows with similar n.",
           "Baseline = setup AND close > 200 EMA AND 200 EMA slope > 0 (as in the framework). Each filter is added alone on top of the baseline."]
    for name in [k for k in t["setup"].unique() if not k.startswith("Ref")]:
        s = t[t["setup"] == name]; b = s[s["base"]]
        out += [f"\n## {name}", H, row("Raw setup (no EMA-slope rule)", s, s, cut, weeks), row("BASELINE (+200 EMA rising)", b, b, cut, weeks)]
        for lab, m in [("+ ADX>=20 and +DI>-DI", b["adx"]), ("+ RSI>50", b["rsi"]), ("+ RelVol>=1.5", b["rv"]), ("+ RS vs index 3m > 0", b["rs"]), ("+ regime favourable", b["reg"] == 2),
                       ("+ regime not weak", b["reg"] >= 1), ("+ ALL five", b["adx"] & b["rsi"] & b["rv"] & b["rs"] & (b["reg"] == 2)),
                       ("+ framework score >= 60", b["score"] >= 60), ("+ framework score >= 70", b["score"] >= 70)]:
            out.append(row(lab, b[m], b, cut, weeks))
    u = t[(~t["setup"].str.startswith("Ref")) & t["base"]]
    out += ["\n## Does the score rank? (all 3 setups together, baseline events)", H]
    for lab, m in [("framework score < 50", u["score"] < 50), ("score 50-60", u["score"].between(50, 59.99)), ("score 60-70", u["score"].between(60, 69.99)), ("score >= 70", u["score"] >= 70)]:
        out.append(row(lab, u[m], u, cut, weeks))
    for lab, m in [("existing quality < 50", u["qual"] < 50), ("existing quality 50-65", u["qual"].between(50, 64.99)), ("existing quality >= 65", u["qual"] >= 65)]:
        out.append(row(lab, u[m], u, cut, weeks))
    out += ["\n## Market regime (baseline events, all 3 setups)", H]
    for lab, v in (("Favourable (index above rising 200 EMA)", 2), ("Mixed (near / crossing)", 1), ("Weak (below falling 200 EMA)", 0)):
        out.append(row(lab, u[u["reg"] == v], u, cut, weeks))
    r = t[t["setup"].str.startswith("Ref")]
    out += ["\n## Reference: existing live Crossing", H, row("Crossing (live)", r, r, cut, weeks), row("Crossing, framework score >= 60", r[r["score"] >= 60], r, cut, weeks),
            row("Crossing, existing quality >= 65", r[r["qual"] >= 65], r, cut, weeks)]
    open("report.md", "w").write("\n".join(out)); print("\n".join(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
