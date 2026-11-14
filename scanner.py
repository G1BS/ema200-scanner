#!/usr/bin/env python3
"""NSE 200-EMA proximity scanner. Prints/saves names of stocks within +/-BAND of 200 EMA."""
import io, os, re, sys, time, logging, datetime as dt
from pathlib import Path
import pandas as pd
import requests

# ---- Config (override via env) ----
BAND = float(os.getenv("BAND", 0.05))            # +/-5%
EMA_SPAN = int(os.getenv("EMA_SPAN", 200))
MIN_BARS = int(os.getenv("MIN_BARS", 260))        # >=253 bars: converged EMA + 12-month RS
MIN_PRICE = float(os.getenv("MIN_PRICE", 10))     # skip penny stocks
MIN_AVG_VALUE = float(os.getenv("MIN_AVG_VALUE", 1e6))  # INR, 20d avg traded value; 0 = off
MAX_STALE_DAYS = 5                                # drop suspended/delisted tickers
CHUNK = 100
UNIVERSE_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
CACHE = Path("universe_cache.csv")
TOP_N = int(os.getenv("TOP_N", 5))
BASE = "https://nsearchives.nseindia.com/content/indices/"
SEGMENTS = [  # priority order: first match wins
    ("Nifty 50", "ind_nifty50list.csv"),
    ("Next 50", "ind_niftynext50list.csv"),
    ("Midcap 150", "ind_niftymidcap150list.csv"),
    ("Smallcap 250", "ind_niftysmallcap250list.csv"),
    ("Microcap 250", "ind_niftymicrocap250_list.csv"),
]
OTHER = "Others"
RSI_MIN = float(os.getenv("RSI_MIN", 50))
MACD_LOOKBACK = int(os.getenv("MACD_LOOKBACK", 5))      # bullish cross within N bars
PRICE_X_BARS = int(os.getenv("PRICE_X_BARS", 20))        # price crossed above 200 EMA within N bars (also volume window)
EMA_X_BARS = int(os.getenv("EMA_X_BARS", 10))           # 21 EMA crossed above 200 EMA within N bars
EARLY_GAP = float(os.getenv("EARLY_GAP", 0.03))         # early tier: 21 EMA within 3% below the 200 EMA, rising
RSI_STRONG = float(os.getenv("RSI_STRONG", 60))         # momentum floor ...
RSI_MAX = float(os.getenv("RSI_MAX", 75))               # ... and ceiling (above = overheated / chasing)
VOL_MULT = float(os.getenv("VOL_MULT", 2.0))            # peak volume in window vs prior 50-bar average
MAX_EXT = float(os.getenv("MAX_EXT", 0.10))             # ignore setups already >10% above the 200 EMA
SECTOR_MIN = int(os.getenv("SECTOR_MIN", 3))            # >=N bullish stocks => hot sector
PICK_SCORE = int(os.getenv("PICK_SCORE", 4))      # strict shortlist: all 4 criteria (cross, 21>200 cross, volume, RSI) ...
PICK_RS = int(os.getenv("PICK_RS", 0))            # optional strength-rating floor (0 = off)
PICK_MAX = int(os.getenv("PICK_MAX", 10))         # ... best 10 only
STATE = Path(os.getenv("STATE_DIR", "state")) / "shortlist.json"   # restored/saved by Actions cache, never committed
MAX_DE = float(os.getenv("MAX_DE", 100))                # yfinance debtToEquity is in % (100 = 1.0x)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ema200")


def retry(fn, tries=4, delay=3):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            log.warning("attempt %d/%d failed: %s", i + 1, tries, e)
            time.sleep(delay * (i + 1))
    raise RuntimeError("all retries failed")


def load_universe() -> list[str]:
    """All NSE EQ-series symbols. Falls back to cached copy if NSE blocks."""
    def fetch():
        s = requests.Session()
        s.headers["User-Agent"] = "Mozilla/5.0"
        s.get("https://www.nseindia.com", timeout=15)
        r = s.get(UNIVERSE_URL, timeout=30)
        r.raise_for_status()
        return r.text
    try:
        txt = retry(fetch)
        CACHE.write_text(txt)
    except Exception:
        if not CACHE.exists():
            raise
        log.warning("using cached universe")
        txt = CACHE.read_text()
    df = pd.read_csv(io.StringIO(txt))
    df.columns = [c.strip() for c in df.columns]
    df = df[df["SERIES"].str.strip() == "EQ"]
    syms = sorted(df["SYMBOL"].str.strip().unique())
    log.info("universe: %d EQ symbols", len(syms))
    return syms


def load_segments() -> tuple[dict[str, str], list[str]]:
    """symbol -> segment name; plus list of segments that failed to load."""
    seg, failed = {}, []
    sess = requests.Session()
    sess.headers["User-Agent"] = "Mozilla/5.0"
    for name, f in SEGMENTS:
        try:
            r = retry(lambda: sess.get(BASE + f, timeout=30))
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            syms = df["Symbol"].str.strip()
            if len(syms) < 10:
                raise ValueError("too few rows")
            for x in syms:
                seg.setdefault(x, name)
        except Exception as e:
            log.error("segment %s failed: %s", name, e)
            failed.append(name)
    return seg, failed


def download(symbols: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}
    for i in range(0, len(symbols), CHUNK):
        part = symbols[i:i + CHUNK]
        tickers = [s + ".NS" for s in part]
        try:
            raw = retry(lambda: yf.download(tickers, period="2y", interval="1d", auto_adjust=True,
                                            group_by="ticker", threads=True, progress=False))
        except Exception as e:
            log.error("chunk %d failed: %s", i // CHUNK, e)
            continue
        for s, t in zip(part, tickers):
            try:
                d = raw[t][["Close", "Volume"]].dropna(subset=["Close"])
                if len(d):
                    out[s] = d
            except KeyError:
                pass
        log.info("downloaded %d/%d", min(i + CHUNK, len(symbols)), len(symbols))
    return out


def rsi(close: pd.Series, n: int = 14) -> float:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    r = 100 - 100 / (1 + up / dn)
    v = float(r.iloc[-1])
    return 50.0 if v != v else v          # NaN (flat series) -> neutral


def macd_bull(close: pd.Series) -> bool:
    """MACD(12,26,9) crossed above signal within MACD_LOOKBACK bars and is still above."""
    m = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    h = m - m.ewm(span=9, adjust=False).mean()
    cross = (h > 0) & (h.shift(1) <= 0)
    return bool(cross.tail(MACD_LOOKBACK).any() and h.iloc[-1] > 0)


STATS: dict = {}
RS_WEIGHTS = ((63, 0.4), (126, 0.2), (189, 0.2), (252, 0.2))   # 3/6/9/12-month, IBD-style


def evaluate(data: dict[str, pd.DataFrame], seg: dict[str, str] | None = None) -> pd.DataFrame:
    seg = seg or {}
    STATS.clear(); STATS.update(n=0, above=0, raw={})
    if not data:
        return pd.DataFrame()
    latest = max(d.index[-1] for d in data.values())
    rows = []
    for sym, d in data.items():
        if len(d) < MIN_BARS or (latest - d.index[-1]).days > MAX_STALE_DAYS:
            continue
        close = d["Close"]
        last = float(close.iloc[-1])
        if last < MIN_PRICE:
            continue
        if MIN_AVG_VALUE and float((close * d["Volume"]).tail(20).mean()) < MIN_AVG_VALUE:
            continue
        ema_s = close.ewm(span=EMA_SPAN, adjust=False).mean()
        ema = float(ema_s.iloc[-1])
        dist = last / ema - 1
        STATS["n"] += 1
        STATS["above"] += int(last > ema)
        STATS["raw"][sym] = sum(w * (last / float(close.iloc[-1 - p]) - 1) for p, w in RS_WEIGHTS)
        e21 = close.ewm(span=21, adjust=False).mean()
        below_p, below_e = (close < ema_s).to_numpy(), (e21 < ema_s).to_numpy()
        age = lambda m: int(len(m) - 1 - m.nonzero()[0][-1]) if m.any() else 9999     # bars since last below the 200 EMA
        p_age, e_age = age(below_p), age(below_e)
        price_x = bool(last > ema and p_age <= PRICE_X_BARS)                          # C: price crossed above 200 EMA
        ema_x = bool(e21.iloc[-1] > ema and e_age <= EMA_X_BARS)                      # E: 21 EMA crossed above 200 EMA
        gap = float(e21.iloc[-1] / ema - 1)
        e_early = bool(price_x and -EARLY_GAP <= gap < 0 and e21.iloc[-1] > e21.iloc[-4])   # 21 EMA about to cross
        near = abs(dist) <= BAND
        if not (near or (0 < dist <= MAX_EXT and (price_x or ema_x))):
            continue
        v = d["Volume"].fillna(0)
        base = float(v.iloc[-(PRICE_X_BARS + 50):-PRICE_X_BARS].mean())
        vol_x = float(v.tail(PRICE_X_BARS).max()) / base if base > 0 else 0.0         # V: volume surge
        r = rsi(close)
        r_ok = bool(RSI_STRONG <= r <= RSI_MAX)                                       # R: strong but not overheated
        rows.append({"symbol": sym, "segment": seg.get(sym, OTHER),
                     "rsi": round(r, 1), "macd_bull": macd_bull(close),
                     "breakout": price_x, "ema_cross": ema_x, "vol_x": round(vol_x, 1),
                     "vol_ok": vol_x >= VOL_MULT, "rsi_strong": r_ok,
                     "early": e_early and vol_x >= VOL_MULT and r_ok,
                     "e_days": e_age if e_age < 9999 else -1,
                     "close": round(last, 2), "ema200": round(ema, 2),
                     "pct_from_ema": round(dist * 100, 2), "date": d.index[-1].date()})
    df = pd.DataFrame(rows)
    if len(df):
        rs = (pd.Series(STATS["raw"]).rank(pct=True) * 98 + 1).round()   # 1..99 vs whole scanned universe
        df["rs"] = df["symbol"].map(rs).astype(int)
        df = df.reindex(df["pct_from_ema"].abs().sort_values().index).reset_index(drop=True)
    return df


def fetch_info(sym: str) -> dict:
    import yfinance as yf
    try:
        i = retry(lambda: yf.Ticker(sym + ".NS").info, tries=2, delay=2)
        return {"sector": i.get("sector"), "eg": i.get("earningsGrowth"), "de": i.get("debtToEquity")}
    except Exception:
        return {}


def enrich(res: pd.DataFrame) -> pd.DataFrame:
    """Add sector, fundamentals flag, hot-sector flag and a 0-5 score; rank by score."""
    if res.empty:
        return res
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:
        info = dict(zip(res["symbol"], ex.map(fetch_info, res["symbol"])))
    res["sector"] = [info[s].get("sector") or "n/a" for s in res["symbol"]]

    def fund(s, sec):
        eg, de = info[s].get("eg"), info[s].get("de")
        if eg is None:
            return None                                   # unknown
        debt_ok = sec == "Financial Services" or de is None or de < MAX_DE   # D/E not meaningful for lenders
        return bool(eg > 0 and debt_ok)
    res["fund_ok"] = [fund(s, sec) for s, sec in zip(res["symbol"], res["sector"])]
    bull = res[(res["close"] > res["ema200"]) & (res["rsi"] > RSI_MIN) & (res["sector"] != "n/a")]
    cnt = bull["sector"].value_counts()
    res["sector_hot"] = res["sector"].map(lambda x: bool(cnt.get(x, 0) >= SECTOR_MIN))
    res["score"] = (res["breakout"].astype(int) + res["ema_cross"].astype(int)
                    + res["vol_ok"].astype(int) + res["rsi_strong"].astype(int))   # 0-4: C, E, V, R
    res["abs_pct"] = res["pct_from_ema"].abs()
    return res.sort_values(["score", "abs_pct"], ascending=[False, True]).drop(columns="abs_pct").reset_index(drop=True)


def tags(r) -> str:
    return ("C" if r.breakout else "-") + ("E" if r.ema_cross else "-") + ("V" if r.vol_ok else "-") + ("R" if r.rsi_strong else "-") + ("*" if r.early else "")


def build_message(res: pd.DataFrame, asof, failed: list[str]) -> str:
    from html import escape
    order = [n for n, _ in SEGMENTS] + [OTHER]
    out = [f"<b>NSE · within ±{BAND*100:.0f}% of 200 EMA</b>", f"{asof} · {len(res)} stocks · top {TOP_N} per segment (best-confirmed first)"]
    for name in order:
        g = res[res["segment"] == name] if len(res) else res
        if not len(g):
            continue
        rows = "\n".join(f"{r.symbol[:11]:<11}{r.close:>9,.1f} {r.pct_from_ema:+5.1f}% {r.rsi:>3.0f} {tags(r)}" for r in g.head(TOP_N).itertuples())
        out.append(f"\n<b>{escape(name)}</b> ({len(g)})\n<pre>{escape(rows)}</pre>")
    if len(res) and "sector_hot" in res:
        hot = res[res["sector_hot"]]["sector"].value_counts()
        if len(hot):
            out.append("\n🔥 Hot sectors: " + ", ".join(f"{escape(k)} ({v})" for k, v in hot.items()))
    out.append("\nCols: close · %vs EMA · RSI · tags\nC=price crossed 200 EMA  E=21 EMA crossed 200\nV=volume surge 2x+  R=RSI 60-75  *=early")
    if failed:
        out.append("\n⚠️ segment list unavailable: " + ", ".join(failed) + " (stocks shown under Others)")
    return "\n".join(out)


def notify(text: str) -> bool:
    tok, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (tok and chat):
        return True
    for attempt in range(3):
        try:
            r = requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                              json={"chat_id": chat, "text": text[:4000], "parse_mode": "HTML", "disable_web_page_preview": True}, timeout=20)
            if r.ok:
                return True
            NOTE[0] = f"telegram {r.status_code}: {r.text[:120]}"   # API body never contains the token
            if r.status_code < 500 and r.status_code != 429:
                break                                               # client error: retrying won't help
        except Exception as e:
            NOTE[0] = f"telegram {type(e).__name__}"                # no str(e): URL contains the token
        time.sleep(3 * (attempt + 1))
    log.error("telegram alert failed: %s", NOTE[0])
    return False


def notify_photos(pngs: list[bytes], caption: str) -> bool:
    tok, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (tok and chat):
        return True
    for attempt in range(3):
        try:
            r = requests.post(f"https://api.telegram.org/bot{tok}/sendPhoto",
                              data={"chat_id": chat, "caption": caption},
                              files={"photo": ("radar.png", pngs[0], "image/png")}, timeout=60)
            if r.ok:
                p = r.json()["result"]["photo"][-1]
                NOTE[0] = f"photo stored {p['width']}x{p['height']}"
                return True
            NOTE[0] = f"photo {r.status_code}: {r.text[:100]}"
            if r.status_code < 500 and r.status_code != 429:
                break
        except Exception as e:
            NOTE[0] = f"photo {type(e).__name__}"
        time.sleep(3 * (attempt + 1))
    return False


def shortlist(res: pd.DataFrame) -> list[str]:
    """Stocks passing all 4 criteria (C, E, V, R), best strength first, capped."""
    if res.empty:
        return []
    ok = res[(res["score"] >= PICK_SCORE) & (res["rs"] >= PICK_RS)].sort_values(["score", "rs"], ascending=False)
    return ok.head(PICK_MAX)["symbol"].tolist()


def early_list(res: pd.DataFrame) -> list[str]:
    """Price crossed + volume + RSI ok, 21 EMA still just below the 200 EMA and rising: the earliest entries."""
    if res.empty:
        return []
    return res[res["early"]].sort_values("rs", ascending=False).head(PICK_MAX)["symbol"].tolist()


def load_baseline(asof, picks: list[str]):
    """Return the previous shortlist (None if unknown) and persist today's for tomorrow's diff."""
    import json
    st = {}
    try:
        st = json.loads(STATE.read_text())
    except Exception:
        pass
    INFO[0] = f"state_date={st.get('date')}"
    base = st.get("prev") if st.get("date") == str(asof) else st.get("picks")   # same-day rerun keeps yesterday as baseline
    try:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps({"date": str(asof), "prev": base, "picks": picks}))
    except Exception as e:
        INFO[0] += f" state_write={type(e).__name__}"
    return base


def _tv(sym: str) -> str:
    return re.sub(r"[&-]", "_", sym)   # TradingView writes M&M as M_M, BAJAJ-AUTO as BAJAJ_AUTO


def shortlist_message(picks: list[str], base, early: list[str] | None = None) -> str:
    from html import escape
    link = lambda s: f'<a href="https://www.tradingview.com/chart/?symbol=NSE%3A{_tv(s)}">{escape(s)}</a>'
    new = [s for s in picks if base is None or s not in base]
    keep = [s for s in picks if base is not None and s in base]
    gone = [s for s in (base or []) if s not in picks]
    out = [f"<b>Setups (all 4 criteria) · {len(picks)}</b>", f"🆕 New ({len(new)}): " + (" · ".join(map(link, new)) or "none")]
    if keep:
        out.append(f"✅ Still on ({len(keep)}): " + " · ".join(map(link, keep)))
    if gone:
        out.append(f"➖ Dropped ({len(gone)}): " + ", ".join(escape(s) for s in gone))
    if early:
        out.append(f"\n<b>🔭 Early · {len(early)}</b> (21 EMA about to cross, enter before the run)\n" + " · ".join(map(link, early)))
    add = new + [s for s in (early or []) if s not in new]
    if add:
        out.append("\nAdd to TradingView (tap to copy):\n<code>" + ",".join("NSE:" + _tv(s) for s in add) + "</code>")
    if base is None:
        out.append("\n(first run – everything counts as new)")
    return "\n".join(out)


def nifty_vs_ema():
    try:
        import yfinance as yf
        d = retry(lambda: yf.download("^NSEI", period="2y", interval="1d", auto_adjust=True, progress=False))["Close"].squeeze().dropna()
        return float(d.iloc[-1] / d.ewm(span=EMA_SPAN, adjust=False).mean().iloc[-1] - 1)
    except Exception:
        return None


def spark(data, symbols) -> dict:
    out = {}
    for sym in symbols:
        c = data[sym]["Close"]
        out[sym] = (c.tail(90).to_numpy(), c.ewm(span=EMA_SPAN, adjust=False).mean().tail(90).to_numpy())
    return out


STAGE = ["init"]
NOTE = [""]
INFO = [""]


def main() -> int:
    STAGE[0] = "universe+download"
    data = download(load_universe())
    if len(data) < 500:   # sanity guard against data-source outage
        log.error("only %d symbols fetched; aborting", len(data))
        return 1
    STAGE[0] = "segments"
    seg, failed = load_segments()
    STAGE[0] = "evaluate+enrich"
    res = enrich(evaluate(data, seg))
    asof = max(d.index[-1] for d in data.values()).date()
    names = res["symbol"].tolist() if len(res) else []
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:   # full list in the Actions run page; no files stored
        with open(summary, "a") as f:
            f.write(f"### {len(names)} NSE stocks within ±{BAND*100:.0f}% of 200 EMA ({asof})\n\n")
            if len(res):
                f.write("| Symbol | Segment | Sector | Close | %EMA | RS | RSI | VolX | 21x200 days | Tags |\n|---|---|---|---|---|---|---|---|---|---|\n")
                for r in res.itertuples():
                    f.write(f"| {r.symbol} | {r.segment} | {r.sector} | {r.close} | {r.pct_from_ema} | {r.rs} | {r.rsi} | {r.vol_x} | {r.e_days} | {tags(r)} |\n")
            if failed:
                f.write("Segment lists failed: " + ", ".join(failed))
    log.info("%d stocks near 200 EMA as of %s; segments failed: %s", len(names), asof, failed)
    order = [n for n, _ in SEGMENTS] + [OTHER]
    picks, early = shortlist(res), early_list(res)
    show = res[res["symbol"].isin(picks)].set_index("symbol").loc[picks].reset_index() if picks else res.head(0)
    pngs = None
    if len(res):
        STAGE[0] = "render"
        try:
            import dashboard
            stats = {"breadth": STATS["above"] / STATS["n"] if STATS["n"] else None, "nifty": nifty_vs_ema(),
                     "cand": len(res), "setups": int((res["score"] >= PICK_SCORE).sum()), "early": len(early)}
            pngs = dashboard.render_all(show, spark(data, show["symbol"]), stats, asof, order)
        except Exception as e:
            NOTE[0] = f"render {type(e).__name__}: {str(e)[:80]}"
            log.exception("render failed")
    STAGE[0] = "notify"
    sl_msg = shortlist_message(picks, load_baseline(asof, picks), early)
    cap = f"200 EMA Radar · {asof} · {len(res)} candidates · {int((res['score'] >= 4).sum()) if len(res) else 0} full setups"
    if pngs and notify_photos(pngs, cap):
        return 7 if not notify(sl_msg) else 4 if failed else 0
    ok = [notify(build_message(res, asof, failed)), notify(sl_msg)]   # text fallback keeps the alert flowing
    if not all(ok):
        return 3
    if not len(res):
        return 4 if failed else 0
    return 5 if pngs is None else 6   # 5 = render failed, 6 = photo send failed (text sent instead)


def run() -> int:
    rc, err = 0, ""
    try:
        rc = main()
    except Exception as e:
        rc, err = 1, f"{type(e).__name__}: {e}"
        log.exception("fatal")
    for secret in (os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")):
        if secret:
            err = err.replace(secret, "***")
    out = os.getenv("GITHUB_OUTPUT")
    if out:   # surfaced in the workflow step name for quick triage
        with open(out, "a") as f:
            f.write("diag=" + f"rc={rc} stage={STAGE[0]} {err} {NOTE[0]} {INFO[0]}".replace("\n", " ")[:200] + "\n")
    return rc


if __name__ == "__main__":
    sys.exit(run())
