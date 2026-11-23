"""Research only (no live logic): regime split, exit study and single-factor ablations for Crossing and A-grade.
Entry = next open; liquidity = median 20d traded value >= INR 5 cr; cost 0.3%. Output: report.md."""
import os, sys, logging
import numpy as np, pandas as pd
import engine, scanner
import backtest as B

log = logging.getLogger("study")
MINV, COST, MAXB = float(os.getenv("ST_MIN_VALUE", 5e7)), 0.003, 120
MODES = [("Fixed 2R (20d)", "F2", None), ("Fixed 3.5R (20d)", "F35", None), ("ATR trail 2.0", "ATR", 2.0), ("ATR trail 2.5", "ATR", 2.5),
         ("ATR trail 3.0", "ATR", 3.0), ("Close<50EMA", "T50", None)]


def sim(i, O, H, L, C, E50, ATR, S, mode, k=None):
    """Exit from next-open entry at bar i+1. Stop wins ties; gaps through the stop exit at the open. Returns (exit price, bars held)."""
    e, n = O[i + 1], len(C)
    R = e - S
    if mode in ("F2", "F35"):
        tgt, last = e + (2 if mode == "F2" else 3.5) * R, min(i + 20, n - 1)
        for j in range(i + 1, last + 1):
            if O[j] <= S: return O[j], j - i
            if L[j] <= S: return S, j - i
            if H[j] >= tgt: return tgt, j - i
        return C[last], last - i
    last, stop, hh = min(i + MAXB, n - 1), S, e
    for j in range(i + 1, last + 1):
        if O[j] <= stop: return O[j], j - i
        if L[j] <= stop: return stop, j - i
        if mode == "T50" and C[j] < E50[j]: return C[j], j - i
        if mode == "ATR":
            hh = max(hh, H[j]); stop = max(stop, hh - k * ATR[j])
    return C[last], last - i


def false_start(i, O, H, L, S):
    """1 if the initial stop is hit before +1R within 20 bars."""
    e = O[i + 1]; R = e - S
    for j in range(i + 1, min(i + 20, len(O) - 1) + 1):
        if O[j] <= S or L[j] <= S: return 1
        if H[j] >= e + R: return 0
    return 0


def collect(data, nf, vix):
    closes = pd.DataFrame({s: d["Close"] for s, d in data.items()})
    rs, rs_chg = engine.rs_panel(closes)
    secp = engine.sector_panel(closes, scanner.INDUSTRY) if scanner.INDUSTRY else None
    breadth = (closes > closes.ewm(span=200, adjust=False).mean()).where(closes.notna()).mean(axis=1)
    nup = (nf > nf.ewm(span=200, adjust=False).mean()).astype(float)
    rng = np.random.default_rng(7)
    rows, base_rows, mk = [], [], []
    for sym, d in data.items():
        f = engine.features(d)
        f["rs"], f["rs_chg"], f["breadth"] = rs[sym].reindex(f.index), rs_chg[sym].reindex(f.index), breadth.reindex(f.index)
        f = engine.add_ctx(f, nf, secp[scanner.INDUSTRY[sym]] if secp is not None and scanner.INDUSTRY.get(sym) in getattr(secp, "columns", []) else None)
        q = engine.quality(f).to_numpy()
        H_, L_, O_, C_ = (d[k].to_numpy() for k in ("High", "Low", "Open", "Close"))
        E50, ATR = f["ema50"].to_numpy(), (f["atrp"] * f["close"]).to_numpy()
        entry = d["Open"].shift(-1)
        fw = {h: d["Close"].shift(-h) / entry - 1 for h in (10, 20)}
        med = (d["Close"] * d["Volume"]).rolling(20).median()
        ok = (med >= MINV) & (d["Close"] >= B.MIN_PRICE) & fw[20].notna() & f["below120"].notna()
        full = np.arange(len(d)) + MAXB + 1 < len(d)                      # full horizon so every exit mode is compared on the same trades
        bs = (pd.Series(np.arange(len(d)) % 5 == 0, index=d.index) & ok).to_numpy()
        if bs.any():
            mk.append(pd.DataFrame({"date": d.index[bs], "r10": fw[10][bs].to_numpy(), "r20": fw[20][bs].to_numpy()}))
        sigs = {"Crossing": B.cooldown((B.s1(f) & ok).fillna(False).to_numpy()),
                "A-grade (near200 set, score>=65)": B.cooldown((((B.s1(f) | B.brk(f) | B.pul(f)) & B.near(f)) & ok).fillna(False).to_numpy()) & (q >= 65)}
        bidx = np.flatnonzero(bs & full)
        bidx = bidx[rng.random(len(bidx)) < .2]
        for name, idx in [(k, np.flatnonzero(v & full)) for k, v in sigs.items()] + [("BASELINE", bidx)]:
            for i in idx:
                e = O_[i + 1]
                S = max(min(f["low10"].iat[i], e - 2 * ATR[i]), e * .92)
                if not (S < e) or np.isnan(S): continue
                rec = {"setup": name, "symbol": sym, "date": d.index[i], "r10": fw[10].iat[i], "r20": fw[20].iat[i], "R": (e - S) / e,
                       "fs": false_start(i, O_, H_, L_, S), "adx": f["adx"].iat[i], "vol3": f["vol3"].iat[i], "min20dist": f["min20dist"].iat[i],
                       "breadth": f["breadth"].iat[i]}
                for lab, m, k in MODES:
                    px, hb = sim(i, O_, H_, L_, C_, E50, ATR, S, m, k)
                    rec[lab], rec[lab + "|h"] = (px / e - 1 - COST), hb
                (base_rows if name == "BASELINE" else rows).append(rec)
    t, b, m = pd.DataFrame(rows), pd.DataFrame(base_rows), pd.concat(mk)
    m10, m20 = m.groupby("date")["r10"].mean(), m.groupby("date")["r20"].mean()
    t["x10"], t["x20"] = t["r10"] - t["date"].map(m10), t["r20"] - t["date"].map(m20)
    t["nifty_up"] = t["date"].map(nup).fillna(np.nan)
    t["vix"] = t["date"].map(vix) if vix is not None else np.nan
    return t.dropna(subset=["x10", "x20"]), b, breadth, vix


def qpos(g):
    q = g.groupby(g["date"].dt.to_period("Q"))["x10"].agg(["mean", "size"])
    q = q[q["size"] >= 5].tail(4)
    return f"{int((q['mean'] > 0).sum())}/{len(q)}"


def line(name, g, cut, n0, weeks):
    a, o = g[g["date"] <= cut], g[g["date"] > cut]
    return (f"| {name} | {len(g)} ({len(g)/n0*100:.0f}%) | {len(g)/weeks:.1f} | {g.x10.mean()*100:+.2f} | {g.x20.mean()*100:+.2f} | "
            f"{a.x10.mean()*100:+.2f} / {o.x10.mean()*100:+.2f} | {g.fs.mean()*100:.0f}% | {qpos(g)} |")


HDR = ["| Cut | n (kept) | per wk | excess r10 % | excess r20 % | r10 IS / OOS | false-start % | last 4 qtrs +ve |", "|---|---|---|---|---|---|---|---|"]


def main() -> int:
    data = B.fetch(scanner.load_universe())
    scanner.load_segments()
    nf = B.nifty(B.PERIOD)
    try:
        import yfinance as yf
        vix = scanner.retry(lambda: yf.download("^INDIAVIX", period=B.PERIOD, interval="1d", progress=False))["Close"].squeeze().dropna()
    except Exception as e:
        log.error("vix failed: %s", e); vix = None
    t, b, breadth, vix = collect(data, nf, vix)
    dates = np.sort(t["date"].unique()); cut = dates[int(len(dates) * .6)]
    weeks = max((t["date"].max() - t["date"].min()).days / 7, 1)
    out = [f"# Study | {B.PERIOD} | {len(data)} stocks | median 20d value >= INR {MINV:.0e} | cost {COST*100:.1f}% | IS <= {pd.Timestamp(cut).date()} < OOS",
           "Excess = vs same-day average liquid stock. False-start = initial stop hit before +1R in 20 bars. Survivorship bias applies; read relative differences only.",
           f"VIX {'available' if vix is not None else 'NOT available (regime cut skipped)'}. Trades limited to those with a full {MAXB}-bar horizon."]
    for setup in ("Crossing", "A-grade (near200 set, score>=65)"):
        s = t[t["setup"] == setup]
        if s.empty:
            out.append(f"\n## {setup}: no signals"); continue
        n0 = len(s)
        out += [f"\n## {setup} (n={n0}, avg stop distance {s.R.mean()*100:.1f}%)", "\n### 1. Regime split", *HDR, line("ALL", s, cut, n0, weeks)]
        cuts = [("Nifty > 200EMA", s["nifty_up"] == 1), ("Nifty < 200EMA", s["nifty_up"] == 0)]
        bq = breadth.dropna().quantile([1 / 3, 2 / 3]).to_numpy()
        cuts += [("Breadth low", s["breadth"] <= bq[0]), ("Breadth mid", s["breadth"].between(bq[0], bq[1], inclusive="right")), ("Breadth high", s["breadth"] > bq[1])]
        if vix is not None:
            vq = vix.quantile([1 / 3, 2 / 3]).to_numpy()
            cuts += [(f"VIX low (<={vq[0]:.1f})", s["vix"] <= vq[0]), ("VIX mid", s["vix"].between(vq[0], vq[1], inclusive="right")), (f"VIX high (>{vq[1]:.1f})", s["vix"] > vq[1])]
        out += [line(k, s[m.fillna(False)], cut, n0, weeks) for k, m in cuts if m.fillna(False).any()]
        out += ["\n### 2. Exit study (net of cost, per trade; baseline = random liquid stock-days, same stop rule)",
                "| Exit | avg ret % | median % | win % | avg R | avg hold d | IS / OOS avg % | base avg % | vs base pp |", "|---|---|---|---|---|---|---|---|---|"]
        for lab, m, k in MODES:
            r, bb = s[lab], b[lab] if len(b) else pd.Series([np.nan])
            a_, o_ = s[s["date"] <= cut][lab], s[s["date"] > cut][lab]
            out.append(f"| {lab} | {r.mean()*100:+.2f} | {r.median()*100:+.2f} | {(r>0).mean()*100:.0f} | {(r/s['R']).mean():+.2f} | {s[lab+'|h'].mean():.0f} | "
                       f"{a_.mean()*100:+.2f} / {o_.mean()*100:+.2f} | {bb.mean()*100:+.2f} | {(r.mean()-bb.mean())*100:+.2f} |")
    s = t[t["setup"] == "Crossing"]
    if len(s):
        n0, out = len(s), out + ["\n## Crossing: single-factor ablations (filters applied alone)", *HDR]
        for name, m in [("none (base)", s["x10"].notna()), ("no V-dip (min20dist >= -5%)", s["min20dist"] >= -.05), ("ADX >= 20", s["adx"] >= 20), ("ADX >= 25", s["adx"] >= 25),
                        ("volume >= 2.0x", s["vol3"] >= 2.0), ("volume >= 3.0x", s["vol3"] >= 3.0), ("Nifty > 200EMA", s["nifty_up"] == 1)]:
            out.append(line(name, s[m.fillna(False)], cut, n0, weeks))
        out.append("\nKeep rule: better OOS excess, >=3 of last 4 quarters positive, and >=50% of signals kept.")
    open("report.md", "w").write("\n".join(out)); print("\n".join(out))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sys.exit(main())
