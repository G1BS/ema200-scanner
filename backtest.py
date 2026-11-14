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

VARIANTS = {
    "TRIGGER (default)": lambda f: engine.trigger(f),
    "TRIGGER vol>=2x": lambda f: engine.trigger(f, dict(trig_vol=2.0)),
    "TRIGGER vol>=3x": lambda f: engine.trigger(f, dict(trig_vol=3.0)),
    "TRIGGER no volume rule": lambda f: engine.trigger(f, dict(trig_vol=0)),
    "TRIGGER ext<=3%": lambda f: engine.trigger(f, dict(trig_ext=0.03)),
    "TRIGGER age<=1": lambda f: engine.trigger(f, dict(trig_age=1)),
    "TRIGGER age<=5, ext<=8%": lambda f: engine.trigger(f, dict(trig_age=5, trig_ext=0.08)),
    "TRIGGER RSI 50-100": lambda f: engine.trigger(f, dict(trig_rsi=(50, 100))),
    "TRIGGER + RS>=60": lambda f: engine.trigger(f) & (f["rs"] >= 60),
    "TRIGGER + RS rising>=10": lambda f: engine.trigger(f) & (f["rs_chg"] >= 10),
    "COIL (default)": lambda f: engine.coil(f),
    "COIL no squeeze rule": lambda f: engine.coil(f, dict(coil_sq=1.0)),
    "COIL tighter (<=15% pct)": lambda f: engine.coil(f, dict(coil_sq=0.15)),
    "COIL + RS>=50": lambda f: engine.coil(f) & (f["rs"] >= 50),
    "OLD strict rule": lambda f: engine.old_strict(f),
}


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
    rows = []
    for k, (sym, d) in enumerate(data.items()):
        f = engine.features(d)
        f["rs"], f["rs_chg"] = rs[sym].reindex(f.index), rs_chg[sym].reindex(f.index)
        entry = d["Open"].shift(-1)
        fw = {h: d["Close"].shift(-h) / entry - 1 for h in HOLD}
        mfe = d["High"].rolling(10).max().shift(-10) / entry - 1
        mae = d["Low"].rolling(10).min().shift(-10) / entry - 1
        ok = ((d["Close"] * d["Volume"]).rolling(20).mean() >= MIN_VAL) & (d["Close"] >= MIN_PRICE) & fw[20].notna() & mfe.notna() & f["below120"].notna()
        base = pd.Series(False, index=d.index); base.iloc[::5] = True
        for name, fn in {**VARIANTS, "BASELINE (any eligible stock)": lambda f_: base}.items():
            sig = cooldown((fn(f) & ok).fillna(False).to_numpy())
            if sig.any():
                g = pd.DataFrame({"variant": name, "symbol": sym, "date": d.index[sig], "r5": fw[5][sig].to_numpy(),
                                  "r10": fw[10][sig].to_numpy(), "r20": fw[20][sig].to_numpy(),
                                  "mfe": mfe[sig].to_numpy(), "mae": mae[sig].to_numpy()})
                rows.append(g)
    return pd.concat(rows, ignore_index=True)


def summarise(t: pd.DataFrame, label: str, base10: float) -> list[str]:
    lines = [f"\n### {label}\n", "| Variant | n | per wk | r5 | r10 | median10 | r20 | win10 | hit +8% (10d) | hit -5% (10d) | edge vs base (r10) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    weeks = max((t["date"].max() - t["date"].min()).days / 7, 1)
    for name, g in t.groupby("variant", sort=False):
        lines.append(f"| {name} | {len(g)} | {len(g)/weeks:.1f} | {g.r5.mean()*100:+.1f}% | {g.r10.mean()*100:+.1f}% | {g.r10.median()*100:+.1f}% | "
                     f"{g.r20.mean()*100:+.1f}% | {(g.r10>0).mean()*100:.0f}% | {(g.mfe>=.08).mean()*100:.0f}% | {(g.mae<=-.05).mean()*100:.0f}% | "
                     f"{(g.r10.mean()-base10)*100:+.1f}pp |")
    return lines


def main() -> int:
    syms = scanner.load_universe()
    data = fetch(syms)
    log.info("stocks with history: %d", len(data))
    t = run(data)
    dates = np.sort(t["date"].unique()); cut = dates[int(len(dates) * 0.6)]
    out = [f"# Backtest {PERIOD} | {len(data)} stocks | entry=next open | liquidity>=INR {MIN_VAL:.0e} | cooldown 10 bars",
           f"In-sample = up to {pd.Timestamp(cut).date()}, out-of-sample = after. Survivorship bias: delisted stocks absent (flatters all rows, incl. baseline)."]
    for label, part in (("ALL", t), ("IN-SAMPLE", t[t["date"] <= cut]), ("OUT-OF-SAMPLE", t[t["date"] > cut])):
        b = part[part["variant"].str.startswith("BASELINE")]["r10"].mean()
        out += summarise(part, f"{label} (baseline r10 = {b*100:+.1f}%)", b)
    open("report.md", "w").write("\n".join(out))
    print("\n".join(out))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    sys.exit(main())
