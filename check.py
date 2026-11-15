"""Replay the production rule on specific stocks: python check.py SYMBOL[:START:END] ... -> report.md
Shows when the rule fired and, per bar in the window, each condition so you can see what blocked it."""
import sys
import pandas as pd
import engine, scanner

P = engine.ZP


def conds(f):
    return pd.DataFrame({
        "close": f["close"].round(1), "dist%": (f["dist"] * 100).round(1), "tangle%": (f["clust_pre"] * 100).round(1),
        "stack_age": f["astack"], "21>50_age": f["a2150"], "vol3x": f["vol3"].round(1), "rsi": f["rsi"].round(0),
        "slope200%": (f["slope200"] * 100).round(1),
        "ok_dist": f["dist"].between(P["lo"], P["hi"]), "ok_tangle": f["clust_pre"] <= P["clust"],
        "ok_stack": (f["astack"] >= 0) & (f["astack"] <= P["age"]), "ok_21>50": (f["a2150"] >= 0) & (f["a2150"] <= P["xage"]),
        "ok_vol": f["vol3"] >= P["vol"], "ok_rsi": f["rsi"].between(*P["rsi"]) & (f["rsi"] > f["rsi5"]),
        "ok_slope": f["slope200"] >= P["slope"], "SIGNAL": engine.zone_prod(f)})


def main(args):
    import yfinance as yf
    out = ["# Replay of the production rule\n"]
    for a in args:
        sym, *w = a.split(":")
        d = scanner.retry(lambda: yf.download(sym + ".NS", period="2y", interval="1d", auto_adjust=True, progress=False))
        d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
        d = d[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close", "High", "Low"])
        f = engine.features(d)
        c = conds(f)
        out.append(f"\n## {sym}: signal dates (last 500 bars)\n")
        sig = c[c["SIGNAL"]].tail(500)
        out.append(sig[["close", "dist%", "stack_age", "21>50_age", "vol3x", "rsi", "slope200%"]].to_markdown() if len(sig) else "none")
        if w:
            out.append(f"\n## {sym}: condition table {w[0]} .. {w[1]}\n")
            out.append(c.loc[w[0]:w[1]].to_markdown())
    open("report.md", "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
