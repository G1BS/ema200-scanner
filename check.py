"""Replay the scanner on named stocks: python check.py SYM [SYM...] -> report.md (setups matched, score, and why-not for the Cross rule)."""
import sys
import pandas as pd
import engine, scanner

ALL = {**scanner.PROVEN, **scanner.UNPROVEN, "Falling-reclaim": lambda f: engine.s1_falling(f)}


def why(f):
    P = engine.ZP
    r = f.iloc[-1]
    checks = {"dist": P["lo"] <= r.dist <= P["hi"], "tangle<=4%": r.clust_pre <= P["clust"], "stack<=5d": 0 <= r.astack <= P["age"],
              "21>50<=10d": 0 <= r.a2150 <= P["xage"], "vol3>=1.5": r.vol3 >= P["vol"], "rsi50-80 rising": 50 <= r.rsi <= 80 and r.rsi > r.rsi5,
              "200slope>=-.5%": r.slope200 >= P["slope"], "wick<=.35": r.upwick <= .35}
    return ", ".join(k for k, v in checks.items() if not v) or "none"


def explain(f, d, dt):
    """Per-day gates for E2E-type cases: liquidity, Retest (bounce) and Approach conditions that failed."""
    x = f.loc[dt]
    ix = f.index.get_loc(dt)
    tv = (d["Close"] * d["Volume"]).iloc[max(0, ix - 19): ix + 1]
    locked = int((((d["High"] - d["Low"]) / d["Close"]).iloc[max(0, ix - 19): ix + 1] < 0.002).sum())
    liq = float(tv.median()) / 1e7
    r2 = float(f["rsi"].iloc[ix - 2]) if ix >= 2 else x.rsi
    ret = {"was>=6% above200 (40d)": x.max40dist >= .06, "5d low touched 200EMA": -.03 <= x.lowdist5 <= .015, "close 0-6% above 200": 0 <= x.dist <= .06,
           "200 rising": x.slope200 > 0, "green candle": bool(x.bullc), "strong close": x.clv >= .6, "RSI up vs 2d": x.rsi > r2, "vol>=1x": x.vol3 >= 1.0}
    app = {"0-3% under 200": -.03 <= x.dist <= -.003, "above 21EMA": x.close > x.ema21, "21EMA rising": x.sl21 > 0, "RSI 45-65": 45 <= x.rsi <= 65,
           "RSI rising": x.rsi > x.rsi5, "200 slope ok": x.slope200 >= -.01}
    fail = lambda m: ", ".join(k for k, v in m.items() if not v) or "none"
    return (f"| {dt.date()} | {x.dist*100:+.1f}% | ₹{liq:.1f}cr/{'PASS' if liq >= scanner.MIN_MED_VALUE / 1e7 else 'FAIL'} | {locked} | {int(x.slope200*1000)/10:+.1f}% | "
            f"{engine.quality(f.loc[:dt].tail(1)).iloc[0]:.0f} | {fail(ret)} | {fail(app)} |")


def main(syms):
    data = scanner.download(scanner.load_universe())
    for s in [x.split(":")[0] for x in syms]:            # ETFs etc. outside the equity list
        if s not in data:
            data.update(scanner.download([s]))
    seg, _ = scanner.load_segments()
    nifty = scanner.nifty_series()
    closes = pd.DataFrame({s: d["Close"] for s, d in data.items() if len(d) >= scanner.MIN_BARS})
    rs, _r = engine.rs_panel(closes)
    secp = engine.sector_panel(closes, scanner.INDUSTRY) if scanner.INDUSTRY else None
    rows, days, win = [], [], {}
    for a in syms:
        n_, *w_ = a.split(":")
        win[n_] = w_ if w_ else None
    syms = list(win)
    for s in syms:
        d = data.get(s)
        if d is None or len(d) < 300:
            rows.append(f"| {s} | no data |"); continue
        f = engine.features(d)
        f["rs"] = rs[s].reindex(f.index) if s in rs.columns else float("nan")
        ind = scanner.INDUSTRY.get(s)
        f = engine.add_ctx(f, nifty, secp[ind] if secp is not None and ind in secp.columns else None)
        t = f.tail(5)
        x = t.iloc[-1]
        hit = [k for k, fn in ALL.items() if bool(fn(t).iloc[-1])]
        liq = float((d["Close"] * d["Volume"]).tail(20).mean()) >= scanner.MIN_AVG_VALUE
        if win.get(s):
            days.append("| Date | vs 200EMA | Liquidity (median 20d) | locked days | 200 slope | Score | Retest fails | Approach fails |")
            days.append("|---|---|---|---|---|---|---|---|")
            for dt_ in f.loc[win[s][0]:win[s][1]].index:
                days.append(explain(f, d, dt_))
            fl = {k: fn(f) for k, fn in ALL.items()}
            q = engine.quality(f)
            for dt_ in f.loc[win[s][0]:win[s][1]].index:
                r2 = f.loc[:dt_].tail(1)
                x_ = r2.iloc[-1]
                days.append(f"| {s} | {dt_.date()} | why-not-Cross | {x_.dist*100:+.1f}% | tangle {x_.clust_pre*100:.1f}% stack {int(x_.astack)} 21>50 {int(x_.a2150)} vol {x_.vol3:.1f} rsi {x_.rsi:.0f} slope {x_.slope200*100:+.1f}% wick {x_.upwick:.2f} | fails: {why(r2)} |")
                m = [k for k in fl if bool(fl[k].loc[dt_])]
                if m:
                    r_ = f.loc[dt_]
                    days.append(f"| {s} | {dt_.date()} | {','.join(m)} | {r_.dist*100:+.1f}% | {q.loc[dt_]:.0f} | {r_.rsi:.0f} | {r_.vol3:.1f}x |")
        rows.append(f"| {s} | {','.join(hit) or '-'} | {engine.quality(t.tail(1)).iloc[0]:.0f} | {x.dist*100:+.1f}% | {x.rsi:.0f} | {x.adx:.0f} | {x.vol3:.1f}x | "
                    f"{x.rs:.0f} | {x.slope200*100:+.1f}% | {'Y' if liq else 'N'} | {why(f) if 'Cross' not in hit else '-'} |")
    out = ["# Replay (last bar)\n", "| Symbol | Setups matched | Score | vs 200EMA | RSI | ADX | Vol3 | RS | 200 slope | Liquid | Cross rule fails on |",
           "|---|---|---|---|---|---|---|---|---|---|---|"] + rows
    out += ["", "## Days each setup fired inside the window", "| Symbol | Date | Setups | vs 200EMA | Score | RSI | Vol3 |", "|---|---|---|---|---|---|---|"] + days
    open("report.md", "w").write("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1:])
