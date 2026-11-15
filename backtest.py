"""Walk-forward style backtest of the early-stage rules vs the old rule and a random baseline.
Entry = next day's open after the signal; outputs report.md. Survivorship bias applies (current NSE universe)."""
import io, os, sys, time, logging
import numpy as np, pandas as pd
import engine
import scanner

log = logging.getLogger("bt")
MIN_VAL = float(os.getenv("BT_MIN_VALUE", 1e7))      # 20d avg traded value, INR (1 crore)
MIN_PRICE = float(os.getenv("BT_MIN_PRICE", 20))
PERIOD = os.getenv("BT_PERIOD", "5y")
HOLD = (5, 10, 20)

L0 = lambda f: (f["hi52"] >= .95) & (f["rs"] >= 80) & (f["vol3"] >= 1.5) & f["brk20"]
DIP = lambda f: (f["rs"] >= 70) & (f["slope200"] > 0) & ((f["close"] / f["ema50"] - 1).abs() <= .03) & f["rsi"].between(40, 55)
VARIANTS = {
    "REF: TRIGGER (200EMA reclaim)": lambda f: engine.trigger(f),
    "REF: COIL (under 200EMA)": lambda f: engine.coil(f),
    "REF: OLD strict rule": lambda f: engine.old_strict(f),
    "L0 leader: >=95% of 52w high, RS>=80, vol>=1.5x, new 20d high": L0,
    "L1 = L0 + early (<=3% above prior 20d high)": lambda f: L0(f) & (f["ext20"] <= .03),
    "L2 = L0 + prior squeeze": lambda f: L0(f) & (f["sq10"] <= .3),
    "L3 = L0 + 200EMA rising": lambda f: L0(f) & (f["slope200"] > 0),
    "L4 = L0 + RS>=90": lambda f: L0(f) & (f["rs"] >= 90),
    "L5 = L0 + vol>=2.5x": lambda f: L0(f) & (f["vol3"] >= 2.5),
    "L6 = L0 + market breadth>=50%": lambda f: L0(f) & (f["breadth"] >= .5),
    "L7 = L1 + breadth>=50% + 200EMA rising": lambda f: L0(f) & (f["ext20"] <= .03) & (f["breadth"] >= .5) & (f["slope200"] > 0),
    "L8 = L7 + prior squeeze": lambda f: L0(f) & (f["ext20"] <= .03) & (f["breadth"] >= .5) & (f["slope200"] > 0) & (f["sq10"] <= .3),
    "D0 dip in uptrend (RS>=70, 200EMA rising, near EMA50, RSI 40-55)": DIP,
    "D1 = D0 + RS>=80": lambda f: DIP(f) & (f["rs"] >= 80),
    "D2 = D0 + breadth>=50%": lambda f: DIP(f) & (f["breadth"] >= .5),
    "D3 = D1 + breadth>=50%": lambda f: DIP(f) & (f["rs"] >= 80) & (f["breadth"] >= .5),
}
STOP, TGT, MAXH = 0.05, 0.10, 20
BUCKET_FEATURES = ["dist", "vol3", "rsi", "rs", "rs_chg", "bbw_pct", "slope200", "below120", "hi52", "mom20", "mom60", "ud", "atrp", "clv"]


def payoff(i_arr, H, L, O, C):
    """Stop -5% / target +10% / 20-bar time stop from next open; stop wins if both hit the same day."""
    out = np.empty(len(i_arr))
    for n, i in enumerate(i_arr):
        e = O[i + 1]
        lo, hi = L[i + 1:i + 1 + MAXH], H[i + 1:i + 1 + MAXH]
        s, t = np.flatnonzero(lo <= e * (1 - STOP)), np.flatnonzero(hi >= e * (1 + TGT))
        s0, t0 = (s[0] if len(s) else 99), (t[0] if len(t) else 99)
        out[n] = -STOP if s0 <= t0 and s0 != 99 else TGT if t0 < s0 else C[min(i + MAXH, len(C) - 1)] / e - 1
    return out


def cooldown(sig: np.ndarray, k: int = 10) -> np.ndarray:
    out, last = np.zeros(len(sig), bool), -10**9
    for i in np.flatnonzero(sig):
        if i - last > k:
            out[i], last = True, i
    return out


def fetch(symbols):
    import yfinance as yf
    out = {}
    for i in range(0, len(symbols), scanner.CHUNK):
        part = symbols[i:i + scanner.CHUNK]
        tk = [s + ".NS" for s in part]
        try:
            raw = scanner.retry(lambda: yf.download(tk, period=PERIOD, interval="1d", auto_adjust=True,
                                                    group_by="ticker", threads=True, progress=False))
        except Exception as e:
            log.error("chunk failed: %s", e); continue
        for s, t in zip(part, tk):
            try:
                d = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close", "Open", "High", "Low"])
                if len(d) > 400:
                    out[s] = d
            except KeyError:
                pass
        log.info("downloaded %d/%d", min(i + scanner.CHUNK, len(symbols)), len(symbols))
    return out


def run(data) -> pd.DataFrame:
    closes = pd.DataFrame({s: d["Close"] for s, d in data.items()})
    rs, rs_chg = engine.rs_panel(closes)
    breadth = (closes > closes.ewm(span=200, adjust=False).mean()).where(closes.notna()).mean(axis=1)
    rows, sample = [], []
    for k, (sym, d) in enumerate(data.items()):
        f = engine.features(d)
        f["rs"], f["rs_chg"], f["breadth"] = rs[sym].reindex(f.index), rs_chg[sym].reindex(f.index), breadth.reindex(f.index)
        H_, L_, O_, C_ = (d[k].to_numpy() for k in ("High", "Low", "Open", "Close"))
        entry = d["Open"].shift(-1)
        fw = {h: d["Close"].shift(-h) / entry - 1 for h in HOLD}
        mfe = d["High"].rolling(10).max().shift(-10) / entry - 1
        mae = d["Low"].rolling(10).min().shift(-10) / entry - 1
        ok = ((d["Close"] * d["Volume"]).rolling(20).mean() >= MIN_VAL) & (d["Close"] >= MIN_PRICE) & fw[20].notna() & mfe.notna() & f["below120"].notna()
        base = pd.Series(False, index=d.index); base.iloc[::5] = True
        bs = (base & ok).to_numpy()
        if bs.any():
            sample.append(f[bs].assign(symbol=sym, r10=fw[10][bs].to_numpy(), r20=fw[20][bs].to_numpy()))
        for name, fn in {**VARIANTS, "BASELINE (any eligible stock)": lambda f_: base}.items():
            sig = cooldown((fn(f) & ok).fillna(False).to_numpy())
            if sig.any():
                g = pd.DataFrame({"variant": name, "symbol": sym, "date": d.index[sig], "r5": fw[5][sig].to_numpy(),
                                  "r10": fw[10][sig].to_numpy(), "r20": fw[20][sig].to_numpy(),
                                  "mfe": mfe[sig].to_numpy(), "mae": mae[sig].to_numpy(),
                                  "pay": payoff(np.flatnonzero(sig), H_, L_, O_, C_)})
                rows.append(g)
    return pd.concat(rows, ignore_index=True), pd.concat(sample)


def summarise(t: pd.DataFrame, label: str) -> list[str]:
    lines = [f"\n### {label}\n", "| Variant | n | per wk | r10 | excess r10 | excess r20 | beats mkt | hit +8% | hit -5% | payoff/trade (SL5 TP10 20d) | vs base |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    bp = t[t["variant"].str.startswith("BASELINE")]["pay"].mean()
    weeks = max((t["date"].max() - t["date"].min()).days / 7, 1)
    for name, g in t.groupby("variant", sort=False):
        lines.append(f"| {name} | {len(g)} | {len(g)/weeks:.1f} | {g.r10.mean()*100:+.1f}% | {g.x10.mean()*100:+.2f}% | {g.x20.mean()*100:+.2f}% | "
                     f"{(g.x10>0).mean()*100:.0f}% | {(g.mfe>=.08).mean()*100:.0f}% | {(g.mae<=-.05).mean()*100:.0f}% | {g.pay.mean()*100:+.2f}% | {(g.pay.mean()-bp)*100:+.2f}pp |")
    return lines


def buckets(s: pd.DataFrame, cut) -> list[str]:
    out = ["\n## Feature quintiles (all eligible stock-days; excess = vs same-day average stock)\n",
           "| Feature | Q1 (low) | Q2 | Q3 | Q4 | Q5 (high) | cells: excess r10 IS / OOS (n) |", "|---|---|---|---|---|---|---|"]
    for ftr in BUCKET_FEATURES:
        x = s[ftr].replace([np.inf, -np.inf], np.nan)
        try:
            q = pd.qcut(x, 5, labels=False, duplicates="drop")
        except ValueError:
            continue
        cells = []
        for k in range(5):
            m = q == k
            a, o = s[m & (s["date"] <= cut)], s[m & (s["date"] > cut)]
            cells.append(f"{a.x10.mean()*100:+.1f} / {o.x10.mean()*100:+.1f} ({m.sum()//1000}k)" if m.any() else "-")
        edges = ", ".join(f"{v:.2f}" for v in x.quantile([.2, .4, .6, .8]))
        out.append(f"| {ftr} (cuts {edges}) | " + " | ".join(cells) + " | |")
    return out


def main() -> int:
    syms = scanner.load_universe()
    data = fetch(syms)
    log.info("stocks with history: %d", len(data))
    t, s = run(data)
    s["date"] = s.index
    # excess returns vs same-day average eligible stock (removes the market regime)
    m10, m20 = s.groupby("date")["r10"].mean(), s.groupby("date")["r20"].mean()
    t["x10"], t["x20"] = t["r10"] - t["date"].map(m10), t["r20"] - t["date"].map(m20)
    s["x10"], s["x20"] = s["r10"] - s["date"].map(m10), s["r20"] - s["date"].map(m20)
    t = t.dropna(subset=["x10"])
    dates = np.sort(t["date"].unique()); cut = dates[int(len(dates) * 0.6)]
    out = [f"# Backtest {PERIOD} | {len(data)} stocks | entry=next open | liquidity>=INR {MIN_VAL:.0e} | cooldown 10 bars",
           f"In-sample = up to {pd.Timestamp(cut).date()}, out-of-sample = after. Survivorship bias flatters all rows equally; use 'excess' columns."]
    for label, part in (("ALL", t), ("IN-SAMPLE", t[t["date"] <= cut]), ("OUT-OF-SAMPLE", t[t["date"] > cut])):
        out += summarise(part, label)
    out += buckets(s, cut)
    open("report.md", "w").write("\n".join(out))
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sys.exit(main())
