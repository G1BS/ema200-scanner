"""Hypothesis-free pattern discovery for NSE stocks.
Mine conjunctions of features (+ unsupervised clusters/anomalies) on a DISCOVERY period, confirm on a VALIDATION period
(BH false-discovery control, date-block clustered errors), then judge once on an untouched TEST period. A placebo run
(returns shuffled within each date) measures how many 'discoveries' appear by luck."""
import json, math, os, sys, time, logging
import numpy as np, pandas as pd
import engine

log = logging.getLogger("disc")
SAMPLE, EMBARGO, COST, BLK = 5, 20, 0.003, 10
MIN_SUP, TOPK, BH_Q, T_DISC, PLACEBOS = 0.003, 1500, 0.10, 3.5, 2
META = {"symbol", "date", "di", "industry", "y10", "y20", "cl"}
LABEL = {"dist": "price vs 200EMA", "ext21": "price vs 21EMA", "d50": "price vs 50EMA", "d100": "price vs 100EMA", "clust": "EMA tangle", "clust_pre": "EMA tangle (15d min)",
         "age": "days above 200EMA", "eage": "days 21EMA above 200EMA", "astack": "days above EMA stack", "a2150": "days since 21>50", "a50200": "days since 50>200", "slope200": "200EMA slope", "sl21": "21EMA slope", "sl50": "50EMA slope",
         "vol3": "volume x (3d max)", "vol10": "volume x (10d max)", "ud": "up/down volume", "rvol5": "volume x (5d avg)", "rsi": "RSI", "rsi_chg": "RSI change 5d", "adx": "ADX",
         "di_diff": "+DI minus -DI", "macdh": "MACD hist", "clv": "close location", "upwick": "upper wick", "lowwick": "lower wick", "body": "candle body", "gap": "gap",
         "atrp": "ATR%", "atr_ratio": "ATR10/ATR50", "bbw_pct": "BB width pctile", "sq10": "squeeze (10d)", "hi52": "price as % of 52w high", "lo52": "vs 52w low", "dd60": "drawdown 60d",
         "mom5": "5d return", "mom20": "20d return", "mom60": "60d return", "mom120": "120d return", "mom252": "252d return", "ret1": "1d return", "dsh": "days since 52w high",
         "upstreak": "up-day streak", "vwap20d": "price vs VWAP20", "vwap50d": "price vs VWAP50", "v_trend": "volume trend 20/60", "turnover": "log turnover", "below120": "share of 120d below 200EMA",
         "max40dist": "max dist 200EMA (40d)", "lowdist5": "5d low vs 200EMA", "min20dist": "min dist 200EMA (20d)", "whips": "200EMA crosses (60d)", "rs": "RS rating", "rs_chg": "RS change 20d",
         "bm63": "vs Nifty (63d)", "sec_rs": "sector RS", "sec_chg": "sector RS change", "peer_gap5": "vs industry peers 5d", "peer_gap20": "vs industry peers 20d", "ind_ret5": "industry 5d return",
         "ind_ret20": "industry 20d return", "ind_breadth": "industry % above 200EMA", "ind_volheat": "industry volume heat", "mkt_breadth": "market % above 200EMA", "nifty_dist": "Nifty vs 200EMA",
         "nifty_mom20": "Nifty 20d return", "dow": "weekday", "month": "month", "anom": "anomaly score", "cl": "cluster", "macd_up": "MACD rising", "e21up": "21EMA rising", "adx_up": "ADX rising",
         "bullc": "green candle", "brk20": "20d breakout", "brk50": "50d breakout", "nr7": "narrow range 7", "inside": "inside day", "rsl_up": "RS line rising"}
PCT = {"dist", "ext21", "d50", "d100", "clust", "clust_pre", "slope200", "sl21", "sl50", "gap", "atrp", "hi52", "lo52", "dd60", "mom5", "mom20", "mom60", "mom120", "mom252", "ret1",
       "vwap20d", "vwap50d", "max40dist", "lowdist5", "min20dist", "bm63", "peer_gap5", "peer_gap20", "ind_ret5", "ind_ret20", "nifty_dist", "nifty_mom20", "ind_breadth", "mkt_breadth", "macdh"}


# ============================================================ panel construction
def ind_mean(panel, ind, min_n=4):
    cols = [c for c in panel.columns if ind.get(c)]
    by = panel[cols].T.groupby([ind[c] for c in cols])
    return by.mean().T.where(by.count().T >= min_n)


def stock_feats(d: pd.DataFrame) -> pd.DataFrame:
    """Per-stock features that need only that stock's OHLCV (engine.features + extras)."""
    f = engine.features(d)
    c, h, l, o, v = d["Close"], d["High"], d["Low"], d["Open"], d["Volume"].fillna(0)
    rng = (h - l).replace(0, np.nan)
    m = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["d50"], f["d100"] = c / f["ema50"] - 1, c / f["ema100"] - 1
    f["rsi_chg"], f["di_diff"] = f["rsi"] - f["rsi5"], f["pdi"] - f["mdi"]
    f["macdh"] = (m - m.ewm(span=9, adjust=False).mean()) / c
    f["lowwick"], f["body"] = ((np.minimum(o, c) - l) / rng).fillna(0), ((c - o).abs() / rng).fillna(0)
    f["atr_ratio"] = tr.ewm(alpha=.1, adjust=False).mean() / tr.ewm(alpha=.02, adjust=False).mean()
    f["lo52"], f["dd60"] = c / c.rolling(252).min() - 1, c / c.rolling(60).max() - 1
    for n in (5, 120, 252):
        f[f"mom{n}"] = c / c.shift(n) - 1
    f["ret1"] = c.pct_change()
    rm, i = c.rolling(252).max(), np.arange(len(c))
    f["dsh"] = np.where(rm.notna(), i - np.maximum.accumulate(np.where(c.to_numpy() >= rm.to_numpy(), i, -1)), np.nan)
    up = (c.diff() > 0).astype(int)
    f["upstreak"] = up.groupby((up == 0).cumsum()).cumsum()
    f["vwap20d"], f["vwap50d"] = c / f["vw20"] - 1, c / f["vw50"] - 1
    f["v_trend"] = v.rolling(20).mean() / v.rolling(60).mean().replace(0, np.nan)
    f["turnover"] = np.log10((c * v).rolling(20).mean().replace(0, np.nan))
    f["nr7"], f["inside"] = rng == rng.rolling(7).min(), (h < h.shift(1)) & (l > l.shift(1))
    f["dow"], f["month"] = d.index.dayofweek, d.index.month
    return f


def panel_ctx(data, nifty, ind, min_val=1e7, min_price=20):
    cl = pd.DataFrame({s: d["Close"] for s, d in data.items()})
    op = pd.DataFrame({s: d["Open"] for s, d in data.items()})
    vo = pd.DataFrame({s: d["Volume"] for s, d in data.items()})
    rs, rsc = engine.rs_panel(cl)
    x = {"cl": cl, "rs": rs, "rs_chg": rsc, "ind": ind}
    x["elig"] = ((cl * vo).rolling(20).mean() >= min_val) & (cl >= min_price)
    for h in (10, 20):
        fw = cl.shift(-h) / op.shift(-1) - 1
        x[f"fw{h}"] = fw
        x[f"mkt{h}"] = fw.where(x["elig"]).mean(axis=1)
    if ind:
        x["secp"] = engine.sector_panel(cl, ind)
        x["sec_chg"] = x["secp"] - x["secp"].shift(20)
        for n in (5, 20):
            x[f"R{n}"] = cl.pct_change(n)
            x[f"ir{n}"] = ind_mean(x[f"R{n}"], ind)
        x["ibr"] = ind_mean((cl > cl.ewm(span=200, adjust=False).mean()).astype(float).where(cl.notna()), ind)
        x["ivh"] = ind_mean(vo / vo.rolling(50).mean().shift(1), ind)
    x["mbr"] = (cl > cl.ewm(span=200, adjust=False).mean()).where(cl.notna()).mean(axis=1)
    if nifty is not None:
        x["nd"], x["nm"] = nifty / nifty.ewm(span=200, adjust=False).mean() - 1, nifty.pct_change(20)
    x["nifty"] = nifty
    return x


def build(data, nifty, ind, live=False, min_bars=300):
    """live=False: sampled training rows with targets. live=True: last bar of each eligible stock."""
    x = panel_ctx(data, nifty, ind)
    rows = []
    for sym, d in data.items():
        if len(d) < min_bars:
            continue
        f = stock_feats(d)
        ix = f.index
        f["rs"], f["rs_chg"] = x["rs"][sym].reindex(ix), x["rs_chg"][sym].reindex(ix)
        g = ind.get(sym)
        have = bool(ind) and g in x["secp"].columns
        f = engine.add_ctx(f, nifty, x["secp"][g] if have else None)
        f["sec_chg"] = x["sec_chg"][g].reindex(ix) if have else np.nan
        for k, (rn, im) in {"5": ("R5", "ir5"), "20": ("R20", "ir20")}.items():
            f[f"ind_ret{k}"] = x[im][g].reindex(ix) if have and g in x[im].columns else np.nan
            f[f"peer_gap{k}"] = x[rn][sym].reindex(ix) - f[f"ind_ret{k}"]
        f["ind_breadth"] = x["ibr"][g].reindex(ix) if have and g in x["ibr"].columns else np.nan
        f["ind_volheat"] = x["ivh"][g].reindex(ix) if have and g in x["ivh"].columns else np.nan
        f["mkt_breadth"] = x["mbr"].reindex(ix)
        f["nifty_dist"], f["nifty_mom20"] = (x["nd"].reindex(ix), x["nm"].reindex(ix)) if "nd" in x else (np.nan, np.nan)
        k = {"k_cross": engine.s1_cross(f, guard=False) & (f["upwick"] <= .35), "k_brk": engine.s4_breakout(f), "k_pull": engine.s4_pullback(f),
             "k_s2": engine.s2_approach(f), "k_s3": engine.s3_retest(f)}
        elig = x["elig"][sym].reindex(ix).fillna(False).to_numpy()
        ok = elig & f["below120"].notna().to_numpy() & f["rs"].notna().to_numpy()
        if live:
            pos = np.array([len(f) - 1]) if ok[-1] else np.array([], int)
        else:
            y10, y20 = (x[f"fw{h}"][sym].reindex(ix) - x[f"mkt{h}"].reindex(ix) for h in (10, 20))
            ok &= y10.notna().to_numpy() & y20.notna().to_numpy() & (np.arange(len(f)) % SAMPLE == hash(sym) % SAMPLE)
            pos = np.flatnonzero(ok)
            f["y10"], f["y20"] = y10.clip(-.4, .4), y20.clip(-.6, .6)
        if not len(pos):
            continue
        s = f.iloc[pos].copy()
        for kk, v in k.items():
            s[kk] = v.iloc[pos].astype(float).to_numpy()
        s["symbol"], s["date"], s["industry"] = sym, ix[pos], g or ""
        rows.append(s)
    P = pd.concat(rows)
    num = [c for c in P.columns if c in LABEL]
    P[num] = P[num].replace([np.inf, -np.inf], np.nan).astype("float32")
    for c in [c for c in P.columns if P[c].dtype == bool]:
        P[c] = P[c].astype("float32")
    dates = np.sort(P["date"].unique())
    P["di"] = np.searchsorted(dates, P["date"].to_numpy())
    return P.reset_index(drop=True)


# ============================================================ statistics
def cl_stats(mask, y, blk):
    n = int(mask.sum())
    if n < 20:
        return n, 0.0, 0.0
    yy = y[mask]
    mu = float(yy.mean())
    se = math.sqrt((np.bincount(blk[mask], weights=yy - mu, minlength=int(blk.max()) + 1) ** 2).sum()) / n
    return n, mu, mu / se if se > 0 else 0.0


def pval(t, sign):
    return 0.5 * math.erfc(sign * t / math.sqrt(2))


def bh(p, q=BH_Q):
    p = np.asarray(p, float)
    order = np.argsort(p)
    ok = p[order] <= q * (np.arange(1, len(p) + 1) / max(len(p), 1))
    keep = np.zeros(len(p), bool)
    if ok.any():
        keep[order[: np.flatnonzero(ok).max() + 1]] = True
    return keep


# ============================================================ atoms and mining
def feat_cols(P):
    return [c for c in P.columns if c not in META and not c.startswith("k_")]


def add_unsupervised(P, disc, k=40, seed=7, models=None):
    """Cluster + anomaly columns fitted on the DISCOVERY rows only (no look-ahead), applied to all rows."""
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.ensemble import IsolationForest
    if models is None:
        cols = [c for c in feat_cols(P) if c not in ("dow", "month", "cl", "anom")][:45]
        X = P[cols].to_numpy(np.float32)
        med = np.nanmedian(X[disc], axis=0)
        iqr = np.nanpercentile(X[disc], 75, axis=0) - np.nanpercentile(X[disc], 25, axis=0)
        iqr = np.where(iqr > 0, iqr, 1)
        Z = np.clip(np.nan_to_num((X - med) / iqr), -5, 5)
        fit = np.random.default_rng(seed).choice(np.flatnonzero(disc), size=min(60000, int(disc.sum())), replace=False)
        models = {"cols": cols, "med": med, "iqr": iqr, "km": MiniBatchKMeans(k, n_init=3, random_state=seed, batch_size=4096).fit(Z[fit]),
                  "iso": IsolationForest(n_estimators=100, max_samples=min(20000, len(fit)), random_state=seed).fit(Z[fit])}
    X = P[models["cols"]].to_numpy(np.float32)
    Z = np.clip(np.nan_to_num((X - models["med"]) / models["iqr"]), -5, 5)
    P["cl"], P["anom"] = models["km"].predict(Z).astype("float32"), (-models["iso"].score_samples(Z)).astype("float32")
    return P, models


def make_atoms(P, disc):
    atoms = []
    for c in feat_cols(P):
        col = P[c].to_numpy()
        vals = np.unique(col[disc & ~np.isnan(col)])
        if len(vals) <= 2:
            atoms.append((c, "==", 1.0)) if len(vals) == 2 else None
        elif c == "month":
            continue                                    # too few independent occurrences in a 6y sample to judge
        elif c in ("dow", "cl"):
            atoms += [(c, "==", float(v)) for v in vals]
        else:
            q = np.nanquantile(col[disc], [.10, .25, .75, .90])
            atoms += [(c, "<=", float(q[0])), (c, "<=", float(q[1])), (c, ">=", float(q[2])), (c, ">=", float(q[3]))]
    seen, out = set(), []
    for a in atoms:
        if a not in seen:
            seen.add(a), out.append(a)
    return out


def atom_matrix(P, atoms, rows):
    M = np.zeros((len(atoms), int(rows.sum())), bool)
    cache = {}
    for i, (c, op, t) in enumerate(atoms):
        col = cache.setdefault(c, P[c].to_numpy()[rows])
        M[i] = (col <= t) if op == "<=" else (col >= t) if op == ">=" else (col == t)
    return M


def mine(M, featof, y, min_n, top_pos=600, top_neg=200, n_tri=250):
    """Singles, all pairs, and parsimonious triples. Returns [(atom-index tuple, n, mean, naive t)]."""
    n_at, N = M.shape
    Mf = M.astype(np.float32)
    C, S, S2 = (np.zeros((n_at, n_at)) for _ in range(3))
    for a in range(0, N, 100000):
        Af, yv = Mf[:, a:a + 100000], y[a:a + 100000].astype(np.float32)
        C += Af @ Af.T
        S += (Af * yv) @ Af.T
        S2 += (Af * (yv * yv)) @ Af.T
    with np.errstate(all="ignore"):
        mean = S / C
        t = mean / np.sqrt(np.maximum(S2 / C - mean ** 2, 1e-12) / C)
    valid = (C >= min_n) & (featof[:, None] != featof[None, :]) | (np.eye(n_at, dtype=bool) & (C >= min_n))
    t = np.where(valid, t, np.nan)
    iu = np.triu_indices(n_at)
    flat = np.nan_to_num(t[iu], nan=0.0)
    out = {}
    for sel in (np.argsort(-flat)[:top_pos], np.argsort(flat)[:top_neg]):
        for k in sel:
            i, j = iu[0][k], iu[1][k]
            if valid[i, j] and abs(t[i, j]) >= T_DISC:
                out[tuple(sorted({int(i), int(j)}))] = (int(C[i, j]), float(mean[i, j]), float(t[i, j]))
    pairs = sorted((k for k in out if len(k) == 2), key=lambda k: -abs(out[k][2]))[:n_tri]
    yf = y.astype(np.float32)
    for (i, j) in pairs:
        P_ = (M[i] & M[j]).astype(np.float32)
        cnt, s1, s2 = Mf @ P_, Mf @ (P_ * yf), Mf @ (P_ * yf * yf)
        with np.errstate(all="ignore"):
            m3 = s1 / cnt
            t3 = m3 / np.sqrt(np.maximum(s2 / cnt - m3 ** 2, 1e-12) / cnt)
        sgn = np.sign(out[(i, j)][2])
        ok = (cnt >= min_n) & (featof != featof[i]) & (featof != featof[j]) & (sgn * t3 >= abs(out[(i, j)][2]) + 0.5)
        for k in np.flatnonzero(ok)[np.argsort(-sgn * t3[ok])[:3]]:
            out[tuple(sorted({i, j, int(k)}))] = (int(cnt[k]), float(m3[k]), float(t3[k]))
    return [(k, *v) for k, v in out.items()]


def run_pipeline(P, atoms, splits, y, label="real"):
    """One full discovery -> validation -> test pass using target column y. Returns (survivors, funnel)."""
    disc, val, test = splits
    featof = np.array([hash(a[0]) for a in atoms])
    yd, yv, yt = (P[y].to_numpy()[m].astype(np.float64) for m in (disc, val, test))
    Md, Mv, Mt = (atom_matrix(P, atoms, m) for m in (disc, val, test))
    bd, bv, bt = ((P["di"].to_numpy()[m] // BLK) for m in (disc, val, test))
    cand = mine(Md, featof, yd, max(int(MIN_SUP * disc.sum()), 300))
    cand = sorted(cand, key=lambda c: -abs(c[3]))[:TOPK]
    rv = []
    for idx, n, mu, t in cand:
        sign = 1 if mu > 0 else -1
        nv, mv, tv = cl_stats(np.logical_and.reduce(Mv[list(idx)]), yv, bv)
        good = nv >= 60 and mv * sign >= 0.3 * abs(mu) and (mv - COST > 0 if sign > 0 else mv < -0.002)
        rv.append((idx, sign, mu, mv, tv, nv, pval(tv, sign) if good else 1.0))
    keep = bh([r[6] for r in rv]) if rv else np.array([], bool)
    surv_v = [r for r, k in zip(rv, keep) if k and r[6] < 1.0]
    rt = []
    for idx, sign, mu, mv, tv, nv, _ in surv_v:
        nt, mt, tt = cl_stats(np.logical_and.reduce(Mt[list(idx)]), yt, bt)
        good = nt >= 60 and mt * sign > 0 and (mt - COST > 0 if sign > 0 else mt < 0)
        rt.append((idx, sign, mu, mv, mt, tt, nt, pval(tt, sign) if good else 1.0))
    keep2 = bh([r[7] for r in rt]) if rt else np.array([], bool)
    final = [r for r, k in zip(rt, keep2) if k and r[7] < 1.0]
    return final, {"cand": len(cand), "val": len(surv_v), "test": len(final)}, (Md, Mv, Mt)


def shuffle_within_date(P, col, rng):
    out = P[col].to_numpy().copy()
    for d, ix in P.groupby("di").indices.items():
        out[ix] = out[rng.permutation(ix)]
    return out


def split_rows(P):
    dis = np.sort(P["di"].unique())
    b1, b2 = dis[int(len(dis) * .5)], dis[int(len(dis) * .75)]
    di = P["di"].to_numpy()
    return di <= b1, (di > b1 + EMBARGO) & (di <= b2), di > b2 + EMBARGO


# ============================================================ rule description and reliability
def atom_text(a):
    c, op, t = a
    lab = LABEL.get(c, c)
    if op == "==":
        return f"{lab} = {int(t)}" if c in ("dow", "month", "cl") else f"{lab}"
    v = f"{t*100:.1f}%" if c == "hi52" else f"{t*100:+.1f}%" if c in PCT else f"{t:.2f}"
    return f"{lab} {'≤' if op == '<=' else '≥'} {v}"


def describe(idx, atoms):
    return " AND ".join(atom_text(atoms[i]) for i in idx)


def reliability(mask_t, P_t, y10, y20, di_t, base20):
    """Extra metrics on TEST rows for one rule; returns (metrics dict, 0-100 score)."""
    yy = y10[mask_t]
    n = len(yy)
    mu = float(yy.mean())
    sub = P_t[mask_t]
    q = pd.qcut(di_t[mask_t], 4, labels=False, duplicates="drop")
    quarters = float(np.mean([yy[q == k].mean() > 0 for k in np.unique(q)])) if n >= 40 else 0.0
    mon = pd.Series(yy).groupby(sub["date"].dt.to_period("M").to_numpy()).mean()
    months = float((mon > 0).mean()) if len(mon) else 0.0
    ind = sub["industry"].to_numpy()
    loso = min([yy[ind != g].mean() for g in pd.Series(ind).value_counts().index[:8]] or [mu])
    bys = pd.Series(yy).groupby(sub["symbol"].to_numpy()).sum().sort_values(ascending=False)
    conc = float(bys.head(5).sum() / bys.sum()) if bys.sum() > 0 else 1.0
    br = sub["mkt_breadth"].to_numpy()
    reg = [yy[br >= .5].mean() if (br >= .5).any() else np.nan, yy[br < .5].mean() if (br < .5).any() else np.nan]
    m = {"n": n, "x10": mu, "x20": float(y20[mask_t].mean()), "hit": float((yy > 0).mean()), "quarters_pos": quarters, "months_pos": months,
         "loso_min": float(loso), "top5_share": conc, "reg_up": reg[0], "reg_dn": reg[1],
         "tail_lift": float((y20[mask_t] >= .10).mean() / max(base20, 1e-9))}
    return m


def score_rule(m, t_test, decay, per_week):
    pos = lambda v: v == v and v > 0
    s = (30 * min(max(t_test, 0) / 4, 1) + 15 * m["quarters_pos"] + 10 * m["months_pos"] + 10 * (m["loso_min"] > 0) + 5 * (m["top5_share"] <= .25)
         + 10 * (pos(m["reg_up"]) and pos(m["reg_dn"])) + 10 * min(max(decay, 0), 1) + 5 * min(per_week / 5, 1) + 5 * min(max(m["x10"] - COST, 0) / .01, 1))
    return round(float(s), 1)


def discover(P, atoms=None, placebos=PLACEBOS, seed=7, quiet=False):
    """Full study. Returns dict(rules, funnel, placebo)."""
    P = P[P["y10"].notna() & P["y20"].notna()].reset_index(drop=True)      # a single NaN target poisons every conjunction containing it
    disc, val, test = splits = split_rows(P)
    models = None
    if "cl" not in P.columns:
        P, models = add_unsupervised(P, disc, seed=seed)
    atoms = atoms or make_atoms(P, disc)
    final, funnel, (Md, Mv, Mt) = run_pipeline(P, atoms, splits, "y10")
    Pt = P[test].reset_index(drop=True)
    y10, y20, di_t = Pt["y10"].to_numpy(), Pt["y20"].to_numpy(), Pt["di"].to_numpy()
    weeks = max((Pt["date"].max() - Pt["date"].min()).days / 7, 1)
    base20 = float((y20 >= .10).mean())
    known = Pt[[c for c in Pt.columns if c.startswith("k_")]].to_numpy().max(axis=1) > 0 if any(c.startswith("k_") for c in Pt.columns) else np.zeros(len(Pt), bool)
    rules, masks = [], []
    recent = di_t >= di_t.max() - 120
    for idx, sign, mu, mv, mt, tt, nt, p in final:
        mk = np.logical_and.reduce(Mt[list(idx)])
        m = reliability(mk, Pt, y10, y20, di_t, base20)
        decay = mt * sign / (abs(mu) + 1e-9)
        rec = float(y10[mk & recent].mean()) if (mk & recent).sum() >= 30 else float("nan")
        rules.append({"atoms": [list(atoms[i]) for i in idx], "dir": sign, "text": describe(idx, atoms), "disc_x10": mu, "val_x10": mv, "t_test": tt,
                      "per_week": round(nt * SAMPLE / weeks, 1), "novel": bool(known[mk].mean() < .3), "known_overlap": float(known[mk].mean()),
                      "recent_x10": rec, "emerging": bool(rec == rec and sign * rec > 1.5 * abs(m["x10"]) and sign > 0), "decay": decay,
                      "score": score_rule(m, tt * sign, decay, nt * SAMPLE / weeks), **m})
        masks.append(mk)
    order = np.argsort([-r["score"] for r in rules])                       # de-duplicate near-identical signal sets (Jaccard >= 0.6)
    kept = []
    for i in order:
        if all((masks[i] & masks[j]).sum() / max((masks[i] | masks[j]).sum(), 1) < .6 for j in kept):
            kept.append(i)
    rules = [rules[i] for i in kept]
    plac = []
    rng = np.random.default_rng(seed + 1)
    for k in range(placebos):                                              # same pipeline on shuffled returns = luck detector
        Q = P.copy()
        Q["y10"] = shuffle_within_date(P, "y10", rng)
        plac.append(run_pipeline(Q, atoms, splits, "y10")[1])
    return {"rules": rules, "funnel": funnel, "placebo": plac, "n_atoms": len(atoms), "rows": [int(disc.sum()), int(val.sum()), int(test.sum())],
            "test_period": [str(Pt["date"].min().date()), str(Pt["date"].max().date())]}, atoms, models


# ============================================================ persistence, live matching, report
def _state():
    from pathlib import Path
    return Path(os.getenv("STATE_DIR", "state"))


def _names(universe):
    return ("discoveries.json", "disc_models.pkl") if universe == "all" else (f"discoveries_{universe}.json", f"disc_models_{universe}.pkl")


def save(res, models, universe="all"):
    import joblib
    st, (a, b) = _state(), _names(universe)
    st.mkdir(parents=True, exist_ok=True)
    (st / a).write_text(json.dumps(dict(res, universe=universe), default=float))
    joblib.dump(models, st / b)


def load(universe="all"):
    import joblib
    a, b = _names(universe)
    try:
        return json.loads((_state() / a).read_text()), joblib.load(_state() / b)
    except Exception:
        return None, None


NEAR = (-0.03, 0.12)       # the 200-EMA agenda universe


def rule_mask(L, rule):
    m = np.ones(len(L), bool)
    for c, op, t in rule["atoms"]:
        col = L[c].to_numpy()
        m &= (col <= t) if op == "<=" else (col >= t) if op == ">=" else (col == t)
    return m


def live_matches(data, nifty, ind):
    """Evaluate stored validated rules on today's bar (market-wide rules + rules found inside the near-200EMA universe).
    Returns (long matches df, set of symbols hitting an avoid rule)."""
    loaded = [(u, *load(u)) for u in ("all", "near")]
    loaded = [(u, r, m) for u, r, m in loaded if r and r.get("rules")]
    if not loaded:
        return pd.DataFrame(), set()
    L0 = build(data, nifty, ind, live=True)
    if L0.empty:
        return pd.DataFrame(), set()
    near = L0["dist"].between(*NEAR).to_numpy()
    rows, avoid = [], set()
    for u, res, models in loaded:
        L, _ = add_unsupervised(L0.copy(), None, models=models)
        for r in res["rules"]:
            mk = rule_mask(L, r) & (near if u == "near" else True)
            for s in L["symbol"].to_numpy()[mk]:
                if r["dir"] > 0:
                    rows.append((s, r["score"], ("[near 200EMA] " if u == "near" else "") + r["text"], r["novel"]))
                else:
                    avoid.add(s)
    if not rows:
        return pd.DataFrame(), avoid
    df = pd.DataFrame(rows, columns=["symbol", "score", "text", "novel"])
    g = df.sort_values("score", ascending=False).groupby("symbol").agg(n_rules=("score", "size"), score=("score", "max"), text=("text", "first"), novel=("novel", "max"))
    return g.reset_index().sort_values(["n_rules", "score"], ascending=False).reset_index(drop=True), avoid     # confluence first


def report_html(res, asof="", universe="all"):
    from html import escape
    f, pl = res["funnel"], res["placebo"]
    out = [f"<b>🔬 Pattern Discovery · outcomes known to {asof}{' · near-200EMA stocks only' if universe == 'near' else ''}</b>",
           f"Tested {res['n_atoms']} conditions → mined {f['cand']} candidates → {f['val']} held up on validation → <b>{f['test']} confirmed on the untouched test period</b> "
           f"({res['test_period'][0]} to {res['test_period'][1]}).",
           f"Luck check (same process on shuffled returns): {', '.join(str(p['test']) for p in pl)} false confirmations."]
    longs = [r for r in res["rules"] if r["dir"] > 0][:6]
    avoid = [r for r in res["rules"] if r["dir"] < 0][:3]
    if not res["rules"]:
        out.append("\nNo pattern survived validation: no evidence of a repeatable edge beyond what chance produces.")
    for i, r in enumerate(longs, 1):
        tag = "🆕 NEW" if r["novel"] else f"known ({r['known_overlap']*100:.0f}% overlap)"
        out.append(f"\n<b>{i}. score {r['score']:g}</b> · {tag}{' · 📈 strengthening' if r['emerging'] else ''}\n{escape(r['text'])}\n"
                   f"edge {r['x10']*100:+.2f}%/10d vs avg stock (net of cost {(r['x10']-COST)*100:+.2f}%) · t {r['t_test']:.1f} · hit {r['hit']*100:.0f}% · "
                   f"{r['quarters_pos']*100:.0f}% quarters positive · {r['per_week']:g} signals/wk")
    if avoid:
        out.append("\n<b>⛔ Avoid-patterns (reliably underperform)</b>")
        for r in avoid:
            out.append(f"• {escape(r['text'])} → {r['x10']*100:+.2f}%/10d (t {r['t_test']:.1f})")
    out.append("\n<i>Edges are small and relative to the average stock; each pattern passed discovery → validation → untouched test with false-discovery control.</i>")
    return "\n".join(out)[:4000]


def main() -> int:
    import scanner
    t0 = time.time()
    period = os.getenv("DISC_PERIOD", "7y")
    data = scanner.download(scanner.load_universe(), period)
    scanner.load_segments()
    nifty = scanner.nifty_series(period)
    log.info("data: %d stocks (%.0fs)", len(data), time.time() - t0)
    P = build(data, nifty, scanner.INDUSTRY)
    universe = os.getenv("DISC_UNIVERSE", "all")
    if universe == "near":                                  # study only stocks near the 200 EMA (the original agenda)
        P = P[P["dist"].between(*NEAR)].reset_index(drop=True)
    log.info("panel: %d rows x %d cols (%.0fs)", len(P), P.shape[1], time.time() - t0)
    if len(data) < 500 or len(P) < (30000 if universe == "near" else 50000):
        raise RuntimeError(f"too little data: stocks={len(data)} rows={len(P)}")
    res, atoms, models = discover(P)
    asof = str(P["date"].max().date())
    if os.getenv("DISC_SAVE", "1") == "1":
        save(res, models, universe)
    from collections import Counter
    fc = Counter(a[0] for r in res["rules"] for a in r["atoms"])
    lines = ["# Discovery rules (test period)\n", "themes: " + ", ".join(f"{LABEL.get(k, k)}x{v}" for k, v in fc.most_common(14)), ""]
    for i, r in enumerate(res["rules"][:30], 1):
        lines.append(f"{i}. d{r['dir']:+d} s{r['score']:g} x10 {r['x10']*100:+.2f}% x20 {r['x20']*100:+.2f}% t{r['t_test']:.1f} n{r['n']} q+{r['quarters_pos']*100:.0f}% "
                     f"{'NEW' if r['novel'] else 'known'} {r['per_week']:g}/wk | {r['text'][:170]}")
    open("report.md", "w").write("\n".join(lines))
    ok = scanner.notify(report_html(res, asof, universe)) if os.getenv("DISC_NOTIFY", "0") == "1" else True
    f = res["funnel"]
    scanner.INFO[0] = (f"{universe} stk={len(data)} rows={res['rows']} atoms={res['n_atoms']} {P['date'].min().date()} cand={f['cand']} val={f['val']} "
                       f"test={f['test']} plc={[p['test'] for p in res['placebo']]} rules={len(res['rules'])} {time.time()-t0:.0f}s")
    return 0 if ok else 3


if __name__ == "__main__":
    import scanner
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    rc = 1
    try:
        rc = main()
    except Exception as e:
        scanner.INFO[0] = f"{type(e).__name__}: {str(e)[:120]}"
        log.exception("fatal")
    if os.getenv("GITHUB_OUTPUT"):
        open(os.environ["GITHUB_OUTPUT"], "a").write(f"diag=rc={rc} {scanner.INFO[0]} {scanner.NOTE[0]}\n"[:200].replace("\n", " ") + "\n")
    sys.exit(rc)
