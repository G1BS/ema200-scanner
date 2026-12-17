"""Vectorised early-stage 200-EMA engine, shared by the live scanner and the backtest.

Stages
  COIL    : tight base just under/at the 200 EMA, accumulation, 21 EMA turning up  -> alert BEFORE the break
  TRIGGER : price reclaimed the 200 EMA 0-3 bars ago on volume, RSI rising, not extended -> the first days of the move
"""
import numpy as np
import pandas as pd

P = dict(
    trig_age=3, trig_ext=0.05, trig_vol=1.5, trig_rsi=(50, 70), min_below=0.35, slope_min=-0.04, trig_clv=0.5,
    coil_lo=-0.05, coil_hi=0.01, coil_below=0.5, coil_sq=0.30, coil_ud=1.1, coil_rsi=(45, 65),
)


def rsi_series(c: pd.Series, n: int = 14) -> pd.Series:
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return (100 - 100 / (1 + up / dn)).fillna(50)          # flat (0/0) -> neutral


def _age(below: np.ndarray) -> np.ndarray:
    """Bars since the last 'below' bar. -1 while below now, 0 on the first bar above, 9999 if never below."""
    i = np.arange(len(below))
    last = np.maximum.accumulate(np.where(below, i, -1))
    return np.where(below, -1, np.where(last >= 0, i - last - 1, 9999))


def features(d: pd.DataFrame) -> pd.DataFrame:
    """d: columns Open High Low Close Volume. Returns per-bar features (index = d.index)."""
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"].fillna(0)
    e200, e21 = c.ewm(span=200, adjust=False).mean(), c.ewm(span=21, adjust=False).mean()
    avgv = v.rolling(50).mean().shift(1)
    volx = (v / avgv).replace([np.inf, -np.inf], np.nan)
    ma20 = c.rolling(20).mean()
    bbw = c.rolling(20).std() / ma20 * 4
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    chg = c.diff()
    upv, dnv = v.where(chg > 0, 0).rolling(20).sum(), v.where(chg < 0, 0).rolling(20).sum()
    rsi = rsi_series(c)
    e50 = c.ewm(span=50, adjust=False).mean()
    stack = pd.concat([e21, e50, e200], axis=1)
    top, bot = stack.max(axis=1), stack.min(axis=1)
    clust = (top - bot) / e200                                  # how tangled the 21/50/200 EMAs are
    rng = (h - l).replace(0, np.nan)
    o = d["Open"]
    e100 = c.ewm(span=100, adjust=False).mean()
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = m.ewm(span=9, adjust=False).mean()
    up_, dn_ = h.diff(), -l.diff()
    pdm, mdm = up_.where((up_ > dn_) & (up_ > 0), 0.0), dn_.where((dn_ > up_) & (dn_ > 0), 0.0)
    atr14 = tr.ewm(alpha=1 / 14, adjust=False).mean()
    pdi, mdi = 100 * pdm.ewm(alpha=1 / 14, adjust=False).mean() / atr14, 100 * mdm.ewm(alpha=1 / 14, adjust=False).mean() / atr14
    adx = (100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)).ewm(alpha=1 / 14, adjust=False).mean()
    tp = (h + l + c) / 3
    vw = lambda n: (tp * v).rolling(n).sum() / v.rolling(n).sum().replace(0, np.nan)
    return pd.DataFrame({
        "close": c, "ema200": e200, "ema21": e21, "dist": c / e200 - 1,
        "age": _age((c < e200).to_numpy()), "eage": _age((e21 < e200).to_numpy()),
        "below120": (c < e200).astype(float).rolling(120).mean(),
        "slope200": e200 / e200.shift(20) - 1,
        "volx": volx, "vol3": volx.rolling(3, min_periods=1).max(), "vol20": volx.rolling(20, min_periods=1).max(), "vol10": volx.rolling(10, min_periods=1).max(),
        "rsi": rsi, "rsi5": rsi.shift(5), "clv": ((c - l) / rng).fillna(0.5),
        "bbw_pct": bbw.rolling(120).rank(pct=True), "ud": upv / dnv.replace(0, np.nan),
        "atrp": tr.ewm(alpha=1 / 14, adjust=False).mean() / c,
        "low10": l.rolling(10).min(), "high10": h.rolling(10).max(), "e21up": e21 > e21.shift(3),
        "ema50": e50, "clust": clust, "clust_pre": clust.rolling(15, min_periods=5).min(),
        "astack": _age((c <= top).to_numpy()), "a2150": _age((e21 < e50).to_numpy()),
        "a50200": _age((e50 < e200).to_numpy()), "arsi50": _age((rsi < 50).to_numpy()),
        "min20dist": (c / e200 - 1).rolling(20, min_periods=5).min(),
        "ema100": e100, "sl21": e21 / e21.shift(5) - 1, "sl50": e50 / e50.shift(10) - 1,
        "macd_up": (m > sig) & (m - sig > (m - sig).shift(1)), "mx_age": _age((m < sig).to_numpy()),
        "adx": adx, "adx_up": adx > adx.shift(3), "pdi": pdi, "mdi": mdi, "vw20": vw(20), "vw50": vw(50),
        "res40": h.shift(3).rolling(40).max(), "gap": o / c.shift(1) - 1, "upwick": ((h - np.maximum(o, c)) / rng).fillna(0),
        "ext21": c / e21 - 1, "bullc": c > o, "rvol5": volx.rolling(5, min_periods=1).mean(),
        "max40dist": (c / e200 - 1).rolling(40, min_periods=10).max(), "lowdist5": l.rolling(5).min() / e200 - 1,
        "whips": (c > e200).astype(int).diff().abs().rolling(60).sum(),
        "hi52": c / c.rolling(252).max(),
        "brk50": c > c.shift(1).rolling(50).max(), "brk20": c > c.shift(1).rolling(20).max(),
        "mom20": c / c.shift(20) - 1, "mom60": c / c.shift(60) - 1,
        "sq10": bbw.rolling(120).rank(pct=True).rolling(10).min(),
        "ext20": c / c.shift(1).rolling(20).max() - 1,          # how far above the prior 20-day high (0 = just broke out)
        "open": o, "high": h, "low": l, "phigh": h.shift(1),      # raw candle (used by the n_* setups)
        "brk10h": c > h.shift(1).rolling(10).max(),             # close above the previous 10-day high
        "vgt20": v > v.rolling(20).mean().shift(1),             # volume above its 20-day average
    }, index=d.index)


def trigger(f: pd.DataFrame, p: dict | None = None) -> pd.Series:
    p = {**P, **(p or {})}
    return ((f["age"] >= 0) & (f["age"] <= p["trig_age"]) & (f["dist"] <= p["trig_ext"]) & (f["below120"] >= p["min_below"])
            & (f["vol3"] >= p["trig_vol"]) & f["rsi"].between(*p["trig_rsi"]) & (f["rsi"] > f["rsi5"])
            & (f["close"] > f["ema21"]) & (f["slope200"] >= p["slope_min"]) & (f["clv"] >= p["trig_clv"]))


def coil(f: pd.DataFrame, p: dict | None = None) -> pd.Series:
    p = {**P, **(p or {})}
    return (f["dist"].between(p["coil_lo"], p["coil_hi"]) & (f["below120"] >= p["coil_below"]) & (f["bbw_pct"] <= p["coil_sq"])
            & (f["close"] > f["ema21"]) & f["e21up"] & (f["ud"] >= p["coil_ud"]) & f["rsi"].between(*p["coil_rsi"])
            & (f["slope200"] >= p["slope_min"]))


def old_strict(f: pd.DataFrame) -> pd.Series:
    """The previous production rule (price cross <=20d, 21/200 cross <=10d, 2x volume, RSI 60-75, <=10% extended)."""
    return ((f["age"] >= 0) & (f["age"] <= 20) & (f["eage"] >= 0) & (f["eage"] <= 10) & (f["vol20"] >= 2)
            & f["rsi"].between(60, 75) & (f["dist"] <= 0.10))


def rs_panel(closes: pd.DataFrame):
    """closes: dates x symbols. Returns (rs 1-99, rs change over 20 bars) cross-sectional percentile ranks."""
    raw = sum(w * (closes / closes.shift(n) - 1) for n, w in ((63, .4), (126, .2), (189, .2), (252, .2)))
    rs = raw.rank(axis=1, pct=True) * 98 + 1
    return rs, rs - rs.shift(20)


# ---------------------------------------------------------------- production rules (validated in backtest.py)
BRK = dict(hi52=.95, rs=80, vol=1.5, sq=.15, ext=.03)
WCH = dict(hi52=.92, rs=80, sq=.30, ext_lo=-.015)


def breakout(f: pd.DataFrame, p: dict | None = None) -> pd.Series:
    """Leader (RS>=80, within 5% of 52w high) breaking a 20-day high on volume out of a tight squeeze, <=3% above that high."""
    p = {**BRK, **(p or {})}
    return ((f["hi52"] >= p["hi52"]) & (f["rs"] >= p["rs"]) & (f["vol3"] >= p["vol"]) & f["brk20"]
            & (f["sq10"] <= p["sq"]) & (f["ext20"] <= p["ext"]) & (f["slope200"] > 0))


def watch(f: pd.DataFrame, p: dict | None = None) -> pd.Series:
    """Same leader, still coiled just under its 20-day high (within 1.5%): the pre-breakout watch list."""
    p = {**WCH, **(p or {})}
    return ((f["hi52"] >= p["hi52"]) & (f["rs"] >= p["rs"]) & (f["bbw_pct"] <= p["sq"])
            & f["ext20"].between(p["ext_lo"], -0.0001) & (f["slope200"] > 0))


# ---------------------------------------------------------------- the user's chart pattern (EMA-stack break near the 200 EMA)
Z = dict(lo=-.03, hi=.08, clust=.04, age=3, xage=10, vol=1.5, rsi=(50, 72), slope=-.02, rs=0, breadth=0)
CP = dict(lo=-.02, hi=.02, clust=.03, vol=1.2, rsi=(45, 62), slope=-.02, rs=0)


def zone(f: pd.DataFrame, p: dict | None = None) -> pd.Series:
    """Price broke UP through the whole 21/50/200 EMA stack within `age` bars, near the 200 EMA, after the EMAs were tangled,
    21 EMA crossed above the 50 within `xage` bars, volume surge, RSI strong and rising."""
    p = {**Z, **(p or {})}
    s = ((f["dist"].between(p["lo"], p["hi"])) & (f["clust_pre"] <= p["clust"]) & (f["astack"] >= 0) & (f["astack"] <= p["age"])
         & (f["a2150"] >= p.get("xmin", 0)) & (f["a2150"] <= p["xage"]) & (f[p.get("volcol", "vol3")] >= p["vol"]) & f["rsi"].between(*p["rsi"])
         & (f["rsi"] > f["rsi5"]) & (f["slope200"] >= p["slope"]))
    if p.get("rs"):
        s &= f["rs"] >= p["rs"]
    if p.get("breadth"):
        s &= f["breadth"] >= p["breadth"]
    if p.get("x50"):
        s &= (f["a50200"] >= 0) & (f["a50200"] <= p["x50"])        # 50 EMA crossed above the 200 EMA recently
    return s


def precross(f: pd.DataFrame, p: dict | None = None) -> pd.Series:
    """One step earlier: EMAs tangled right at the 200 EMA, price above the 21 EMA, 21 EMA turning up through the 50."""
    p = {**CP, **(p or {})}
    s = (f["dist"].between(p["lo"], p["hi"]) & (f["clust"] <= p["clust"]) & (f["close"] > f["ema21"]) & f["e21up"]
         & (f["ema21"] >= f["ema50"] * 0.99) & (f["vol3"] >= p["vol"]) & f["rsi"].between(*p["rsi"]) & (f["rsi"] > f["rsi5"])
         & (f["slope200"] >= p["slope"]))
    if p.get("rs"):
        s &= f["rs"] >= p["rs"]
    return s


# ---------------------------------------------------------------- PRODUCTION rule (backtest 5y vs avg stock, 10d/20d: in-sample +0.39/+0.70pp, out-of-sample +0.42/+0.72pp)
ZP = dict(lo=-.03, hi=.12, clust=.04, age=5, xage=10, vol=1.5, rsi=(50, 72), slope=-.005, rs=0)


def zone_prod(f: pd.DataFrame, slope: float | None = None) -> pd.Series:
    return zone(f, {**ZP, **({} if slope is None else {"slope": slope})})


def vreclaim(f: pd.DataFrame, p: dict | None = None) -> pd.Series:
    """CUPID-type: sharp V from far below, first closes above the 200 EMA, big volume in the last 10 bars, strong RSI."""
    p = {**dict(age=3, hi=.08, depth=-.12, vol=3.0, rsi=55), **(p or {})}
    return ((f["age"] >= 0) & (f["age"] <= p["age"]) & (f["dist"] <= p["hi"]) & (f["min20dist"] <= p["depth"])
            & (f["vol10"] >= p["vol"]) & (f["rsi"] >= p["rsi"]))



# ================================================================ multi-setup framework (200 EMA focus)
GUARD = dict(clv=.6, wick=.35, gap=.04, ext=.10, whips=2)


def sector_panel(closes: pd.DataFrame, ind: dict) -> pd.DataFrame:
    """Equal-weight 63-day return per industry, ranked 1-99 across industries each day (dates x industries)."""
    r = closes.pct_change(63)
    cols = [c for c in closes.columns if ind.get(c)]
    g = r[cols].T.groupby([ind[c] for c in cols]).agg(["mean", "count"]) if False else None
    by = r[cols].T.groupby([ind[c] for c in cols])
    mean, cnt = by.mean().T, by.count().T
    mean = mean.where(cnt >= 5)
    return mean.rank(axis=1, pct=True) * 98 + 1


def add_ctx(f: pd.DataFrame, nifty=None, sec=None) -> pd.DataFrame:
    """Benchmark + sector context. nifty: Series of index closes; sec: Series (this stock's sector percentile by date)."""
    if nifty is not None:
        n = nifty.reindex(f.index).ffill()
        rl = f["close"] / n
        f["bm63"] = f["close"] / f["close"].shift(63) - n / n.shift(63)
        f["rsl_up"] = (rl > rl.rolling(50).mean()) & (rl > rl.shift(20))
    else:
        f["bm63"], f["rsl_up"] = np.nan, False
    f["sec_rs"] = sec.reindex(f.index) if sec is not None else np.nan
    return f


def guards(f):
    """Anti-false-breakout: strong close, small upper wick, no exhaustion gap, not stretched, not whipsawing around the 200 EMA."""
    return ((f["clv"] >= GUARD["clv"]) & (f["upwick"] <= GUARD["wick"]) & (f["gap"] <= GUARD["gap"])
            & (f["ext21"] <= GUARD["ext"]) & (f["close"] > f["ema21"]) & (f["whips"] <= GUARD["whips"]))


def s1_cross(f, guard=True):      # 1. fresh cross above the 200 EMA with volume (validated zone rule, RSI cap 80)
    s = zone(f, {**ZP, "rsi": (50, 80)})
    return s & guards(f) if guard else s


def s1_falling(f, guard=True):    # 1b. same but the 200 EMA is still falling (ITC / HDFCLIFE type)
    s = zone(f, {**ZP, "rsi": (50, 80), "slope": -.08}) & (f["slope200"] < ZP["slope"])
    return s & guards(f) if guard else s


def s2_approach(f):               # 2. 0-3% under the 200 EMA, momentum improving
    return (f["dist"].between(-.03, -.003) & (f["close"] > f["ema21"]) & (f["sl21"] > 0) & (f["ema21"] >= f["ema50"] * .99)
            & f["rsi"].between(45, 65) & (f["rsi"] > f["rsi5"]) & (f["macd_up"] | (f["mx_age"].between(0, 5)))
            & (f["ud"] >= 1.1) & (f["slope200"] >= -.01) & f["adx_up"])


def s3_retest(f):                 # 3. was well above the 200 EMA, pulled back to it, bounced
    return ((f["max40dist"] >= .06) & f["lowdist5"].between(-.03, .015) & f["dist"].between(0, .06) & (f["slope200"] > 0)
            & f["bullc"] & (f["clv"] >= .6) & (f["rsi"] > f["rsi"].shift(2)) & (f["vol3"] >= 1.0) & (f["whips"] <= GUARD["whips"]))


def s4_breakout(f):               # 4a. trend continuation: leader breakout from a squeeze
    return breakout(f)


def s4_pullback(f):               # 4b. trend continuation: dip to the 50 EMA in an uptrend
    return ((f["rs"] >= 80) & (f["slope200"] > 0) & ((f["close"] / f["ema50"] - 1).abs() <= .03) & f["rsi"].between(40, 55))


def s1_early(f):                  # 1c. CDSL/360ONE type: tangled EMAs, price breaks the stack on 2x volume, 21 EMA not yet above 50, 200 slope >= -1.2%
    s = zone(f, {**ZP, "rsi": (50, 80), "xmin": -1, "xage": 9999, "slope": -.012, "vol": 2.0}) & (f["upwick"] <= .35)
    return s & ~s1_cross(f, guard=False)


# ---------------------------------------------------------------- NEW bullish setups (research only: NOT in SETUPS / scanner until out-of-sample is reviewed)
# Entry for all three = break above the signal (confirmation) candle's high. Each stands alone: no RSI / volume / RS filter unless stated.
def n_bounce(f):                  # A. pullback bounce off a RISING 200 EMA: low within 1% of it, closes above it on a bullish candle
    return ((f["close"] > f["ema200"]) & (f["slope200"] > 0) & ((f["low"] / f["ema200"] - 1).abs() <= .01) & (f["close"] > f["open"]))


def n_trend(f):                   # B. established trend (21>50>200, 200 rising): dip into the 21/50 EMA zone, then close above previous high
    touch = (f["low"] / f["ema21"] - 1).between(-.03, .01) | (f["low"] / f["ema50"] - 1).between(-.03, .01)
    return ((f["ema21"] > f["ema50"]) & (f["ema50"] > f["ema200"]) & (f["slope200"] > 0) & touch & (f["close"] > f["phigh"]))


def n_stack_brk(f):               # C. close above 21/50/200 EMAs and the previous 10-day high, volume above 20d average, 200 EMA flat or rising
    return ((f["close"] > f["ema21"]) & (f["close"] > f["ema50"]) & (f["close"] > f["ema200"]) & f["brk10h"] & f["vgt20"] & (f["slope200"] >= -.005))


# ---------------------------------------------------------------- 200 EMA PRICE-ACTION setups (research only: NOT in SETUPS / scanner until evaluated)
# Independent of each other; no RSI, no 21/50 crossover. Approaching + Hovering are WATCHLIST only (no buy trigger); the other three need a bullish candle.
def w_approach(f):                # price ABOVE a rising/flat 200 EMA, 1-5% away, distance shrinking over 3 days
    return ((f["dist"] > .01) & (f["dist"] <= .05) & (f["slope200"] >= -.005) & (f["dist"] < f["dist"].shift(3)))


def w_hover(f):                   # consolidating on the 200 EMA: >= 8 of last 10 closes within +/-1% and today too
    within = (f["dist"].abs() <= .01).astype(float)
    return (within.rolling(10).sum() >= 8) & (within == 1)


def w_bounce(f, vol=False):       # low touches/approaches the 200 EMA (within 1%), closes above it on a bullish candle; vol=True adds volume > 20d avg
    s = ((f["low"] / f["ema200"] - 1).abs() <= .01) & (f["close"] > f["ema200"]) & (f["close"] > f["open"])
    return s & f["vgt20"] if vol else s


def w_reclaim(f):                 # was mostly below the 200 EMA (>= 5 of prior 10 closes), first close back above it, bullish candle
    below = (f["close"] < f["ema200"]).astype(float).rolling(10).mean().shift(1)
    return (f["age"] == 0) & (below >= .5) & (f["close"] > f["open"])


def w_retest(f):                  # broke above 3-60 bars ago and never closed below since; dips back to the EMA (low -1%..+2%); bullish candle
    return (f["age"].between(3, 60) & (f["low"] / f["ema200"] - 1).between(-.01, .02) & (f["close"] > f["open"]))


# ---------------------------------------------------------------- Pattern-library setups (research only; patterns 02/03/04/06 already exist as RETEST / n_bounce / RECLAIM / n_trend)
def pl_breakout(f, vol=False):        # P01: spent time below the 200 EMA (>=10 of prior 20 closes), first 1-3 closes above it, decisively (>=1% above)
    below = (f["close"] < f["ema200"]).astype(float).rolling(20).mean().shift(1)
    s = f["age"].between(0, 2) & (below >= .5) & (f["dist"] >= .01)
    return s & f["vgt20"] if vol else s


def pl_consol_breakout(f, vol=False):  # P05: held above a flat/rising 200 EMA for 20 bars, 15-day range <= 10%, close breaks above that range
    hh, ll = f["high"].shift(1).rolling(15).max(), f["low"].shift(1).rolling(15).min()
    above = (f["close"] > f["ema200"]).astype(float).rolling(20).min().shift(1) == 1
    s = ((hh - ll) / f["close"] <= .10) & above & (f["slope200"] >= -.005) & (f["close"] > hh)
    return s & f["vgt20"] if vol else s


def pl_cross50(f):                    # P07: 50 EMA crossed above the 200 EMA in the last 3 bars, price above both
    return f["a50200"].between(0, 3) & (f["close"] > f["ema50"]) & (f["close"] > f["ema200"])


def pl_multi_test(f):                 # P09: rising 200 EMA, never closed below it in 40 bars, 2nd+ touch (low within +/-1%) today on a bullish candle
    touch = ((f["low"] / f["ema200"] - 1).between(-.01, .01)) & (f["close"] > f["ema200"])
    prior = touch.astype(float).rolling(37).sum().shift(3) >= 1
    held = (f["close"] < f["ema200"]).astype(float).rolling(40).sum() == 0
    return touch & prior & held & (f["slope200"] > 0) & (f["close"] > f["open"])


def pl_vcp(f):                        # P10: three 10-day ranges each tighter than the last (last <= 8%), above a rising 200 EMA, close breaks the prior 10-day high
    rng = lambda k: (f["high"].shift(k).rolling(10).max() - f["low"].shift(k).rolling(10).min()) / f["close"]
    r1, r2, r3 = rng(21), rng(11), rng(1)
    held = (f["close"] > f["ema200"]).astype(float).rolling(30).min() == 1
    return (r1 > r2) & (r2 > r3) & (r3 <= .08) & held & (f["slope200"] > 0) & f["brk10h"]


def pl_hl_reversal(f, W=40, A=25):    # P08: low L1 -> rebound swing high SH (>=4% up) -> higher low L2 (>=1% above L1) near the 200 EMA (+/-4%) -> close breaks SH for the first time
    lo, hi, c, e = (f[k].to_numpy(float) for k in ("low", "high", "close", "ema200"))
    n, out = len(f), np.zeros(len(f), bool)
    if n >= W:
        from numpy.lib.stride_tricks import sliding_window_view as sw
        L, Hh = sw(lo, W), sw(hi, W)
        r, cols = np.arange(len(L)), np.arange(W)[None, :]
        good = ~(np.isnan(L).any(1) | np.isnan(Hh).any(1))
        i1 = np.argmin(np.where(cols < A, L, np.inf), axis=1)
        ih = np.argmax(np.where((cols > i1[:, None]) & (cols <= W - 4), Hh, -np.inf), axis=1)
        L1, SH = L[r, i1], Hh[r, ih]
        L2 = np.where(cols > ih[:, None], L, np.inf).min(1)
        cl, cp, ee = c[W - 1:], c[W - 2:-1], e[W - 1:]
        out[W - 1:] = (good & (ih > i1) & (SH >= L1 * 1.04) & (L2 >= L1 * 1.01) & (np.abs(L2 / ee - 1) <= .04) & (L1 <= ee * 1.02) & (cl > SH) & (cp <= SH))
    return pd.Series(out, index=f.index)


LIB_SETUPS = {"P01 BREAKOUT_200": pl_breakout, "P01 BREAKOUT_200 + volume": lambda f: pl_breakout(f, vol=True), "P05 CONSOL_BREAKOUT": pl_consol_breakout,
              "P05 CONSOL_BREAKOUT + volume": lambda f: pl_consol_breakout(f, vol=True), "P07 CROSS_50_200": pl_cross50, "P08 HIGHER_LOW_REVERSAL": pl_hl_reversal,
              "P09 MULTI_TEST_200": pl_multi_test, "P10 VCP_BREAKOUT": pl_vcp}


WATCH_SETUPS = {"APPROACHING_200EMA": w_approach, "HOVERING_200EMA": w_hover, "BOUNCE_200EMA": w_bounce,
                "RECLAIM_200EMA": w_reclaim, "RETEST_200EMA": w_retest}
WATCH_ONLY = {"APPROACHING_200EMA", "HOVERING_200EMA"}      # watchlist, not buy signals


NEW_SETUPS = {"A Bounce off 200 EMA": n_bounce, "B Trend continuation": n_trend, "C EMA-stack breakout": n_stack_brk}


SETUPS = {"1 Fresh cross": s1_cross, "1b Falling-200 reclaim": s1_falling, "2 Approaching": s2_approach,
          "3 Retest bounce": s3_retest, "4a Breakout continuation": s4_breakout, "4b Pullback continuation": s4_pullback}


def quality(f: pd.DataFrame) -> pd.Series:
    """0-100 setup quality: EMA structure 20, volume 15, momentum 20, relative strength 15, price action 15, risk/space 15."""
    b = lambda x: x.fillna(False).astype(float)
    ema = 5 * b(f["sl21"] > 0) + 5 * b(f["sl50"] > 0) + 4 * b(f["slope200"] >= -.005) + 2 * b(f["slope200"] > 0) + 2 * b(f["ema21"] > f["ema50"]) + 2 * b(f["close"] > f["ema100"])
    vol = 8 * (f["vol3"].fillna(0) / 3).clip(upper=1) + 4 * b(f["ud"] >= 1.2) + 3 * b(f["rvol5"] >= 1.2)
    mom = (6 * b(f["rsi"].between(55, 75)) + 3 * b(f["rsi"].between(50, 55) | f["rsi"].between(75, 80)) + 5 * b(f["macd_up"] | f["mx_age"].between(0, 5))
           + 5 * b((f["adx"] >= 20) & (f["pdi"] > f["mdi"])) + 2 * b(f["adx_up"] & (f["adx"] >= 15)))
    rs = (6 * (f["rs"].fillna(0) / 80).clip(upper=1) + 4 * b(f["bm63"] > 0) + 2 * b(f["rsl_up"])
          + np.where(f["sec_rs"].isna(), 1.5, 3 * (f["sec_rs"].fillna(0) >= 60)))
    pa = 5 * b(f["bbw_pct"] <= .3) + 4 * b(f["clv"] >= .6) + 3 * b(f["close"] > f["vw20"]) + 3 * b(f["close"] > f["vw50"])
    risk = 1 - np.minimum(f["low10"] * .995, f["close"] * (1 - 2 * f["atrp"])) / f["close"]
    space = ((f["res40"] / f["close"] - 1) >= 2 * risk) | (f["close"] > f["res40"])
    rk = 8 * b(risk <= .05) + 5 * b((risk > .05) & (risk <= .08)) + 7 * b(space)
    return (ema + vol.clip(upper=15) + mom.clip(upper=20) + rs.clip(upper=15) + pa + rk).round(1)


def s5_touch(f, dip=-.06, peak=.15, band=(-.01, .06), confirm=True, rs=0):
    """E2E-type: uptrend stock (200 EMA rising, was >= peak above it in 40d) pulls back to the 200 EMA (5d low within `dip`..+2%), then closes back near it.
    confirm = green candle with a strong close."""
    s = (f["slope200"] > 0) & (f["max40dist"] >= peak) & f["lowdist5"].between(dip, .02) & f["dist"].between(*band)
    if confirm:
        s &= f["bullc"] & (f["clv"] >= .6)
    if rs:
        s &= f["rs"] >= rs
    return s
