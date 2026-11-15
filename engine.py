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
        "hi52": c / c.rolling(252).max(),
        "brk50": c > c.shift(1).rolling(50).max(), "brk20": c > c.shift(1).rolling(20).max(),
        "mom20": c / c.shift(20) - 1, "mom60": c / c.shift(60) - 1,
        "sq10": bbw.rolling(120).rank(pct=True).rolling(10).min(),
        "ext20": c / c.shift(1).rolling(20).max() - 1,          # how far above the prior 20-day high (0 = just broke out)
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
         & (f["a2150"] >= 0) & (f["a2150"] <= p["xage"]) & (f[p.get("volcol", "vol3")] >= p["vol"]) & f["rsi"].between(*p["rsi"])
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
