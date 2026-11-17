#!/usr/bin/env python3
"""NSE 200-EMA zone scanner: price + 21/50 EMAs breaking up through the tangled 21/50/200 EMA stack. Rule: engine.zone_prod (validated by backtest.py)."""
import io, os, re, sys, json, time, logging
from html import escape
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import engine

# ---- Config (override via env) ----
MIN_BARS = int(os.getenv("MIN_BARS", 300))                 # RS needs 253 bars, features 120 more
MIN_PRICE = float(os.getenv("MIN_PRICE", 20))
MIN_AVG_VALUE = float(os.getenv("MIN_AVG_VALUE", 1e7))     # 20d avg traded value in INR (1 crore): tradable names only
MAX_STALE_DAYS = 5
CHUNK = 100
PICK_MAX = int(os.getenv("PICK_MAX", 10))
MAX_RISK = float(os.getenv("MAX_RISK", 0.08))              # stop never wider than 8%
UNIVERSE_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
CACHE = Path("universe_cache.csv")
STATE = Path(os.getenv("STATE_DIR", "state")) / "shortlist.json"   # restored/saved by Actions cache, never committed
BASE = "https://nsearchives.nseindia.com/content/indices/"
SEGMENTS = [("Nifty 50", "ind_nifty50list.csv"), ("Next 50", "ind_niftynext50list.csv"),
            ("Midcap 150", "ind_niftymidcap150list.csv"), ("Smallcap 250", "ind_niftysmallcap250list.csv"),
            ("Microcap 250", "ind_niftymicrocap250_list.csv")]
OTHER = "Others"
INDUSTRY: dict = {}      # symbol -> NSE industry (from the index constituent files)
COLS = ["symbol", "segment", "close", "dist", "age", "x2150", "vol", "rsi", "rs", "tangle", "slope", "stop", "risk"]
MAX_DE = float(os.getenv("MAX_DE", 100))                   # yfinance debtToEquity is in % (100 = 1.0x)
NOTE_BT = ("Backtest (5y, ~1,900 stocks): this setup beat the average stock by ~+0.4pp over 10 days and ~+0.7pp over 20, in-sample and "
           "out-of-sample. Small edge: size small and use the stop. Reclaims from far below a falling 200 EMA tested negative and are excluded.")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("radar")
STAGE, NOTE, INFO = ["init"], [""], [""]


def retry(fn, tries=4, delay=3):
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            log.warning("attempt %d/%d failed: %s", i + 1, tries, e)
            time.sleep(delay * (i + 1))
    raise RuntimeError("all retries failed")


# ------------------------------------------------------------------ data
def load_universe() -> list[str]:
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
    syms = sorted(df[df["SERIES"].str.strip() == "EQ"]["SYMBOL"].str.strip().unique())
    log.info("universe: %d EQ symbols", len(syms))
    return syms


def load_segments() -> tuple[dict[str, str], list[str]]:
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
            for x, ind in zip(syms, df["Industry"].astype(str).str.strip() if "Industry" in df else [""] * len(syms)):
                seg.setdefault(x, name)
                if ind and ind != "nan":
                    INDUSTRY.setdefault(x, ind)
        except Exception as e:
            log.error("segment %s failed: %s", name, e)
            failed.append(name)
    return seg, failed


def download(symbols: list[str]) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}
    for i in range(0, len(symbols), CHUNK):
        part = symbols[i:i + CHUNK]
        tk = [s + ".NS" for s in part]
        try:
            raw = retry(lambda: yf.download(tk, period="2y", interval="1d", auto_adjust=True,
                                            group_by="ticker", threads=True, progress=False))
        except Exception as e:
            log.error("chunk %d failed: %s", i // CHUNK, e)
            continue
        for s, t in zip(part, tk):
            try:
                d = raw[t][["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close", "High", "Low"])
                if len(d):
                    out[s] = d
            except KeyError:
                pass
        log.info("downloaded %d/%d", min(i + CHUNK, len(symbols)), len(symbols))
    return out


def nifty_vs_ema():
    try:
        import yfinance as yf
        d = retry(lambda: yf.download("^NSEI", period="2y", interval="1d", auto_adjust=True, progress=False))["Close"].squeeze().dropna()
        return float(d.iloc[-1] / d.ewm(span=200, adjust=False).mean().iloc[-1] - 1)
    except Exception:
        return None


def fetch_info(sym: str) -> dict:
    import yfinance as yf
    try:
        i = retry(lambda: yf.Ticker(sym + ".NS").info, tries=2, delay=2)
        return {"sector": i.get("sector"), "eg": i.get("earningsGrowth"), "de": i.get("debtToEquity")}
    except Exception:
        return {}


# ------------------------------------------------------------------ scan
def scan(data: dict, seg: dict | None = None):
    """Returns (zone df, stats). Rule from engine.zone_prod; levels computed here."""
    seg = seg or {}
    if not data:
        return pd.DataFrame(columns=COLS), {}
    latest = max(d.index[-1] for d in data.values())
    ok = {s: d for s, d in data.items() if len(d) >= MIN_BARS and (latest - d.index[-1]).days <= MAX_STALE_DAYS}
    closes = pd.DataFrame({s: d["Close"] for s, d in ok.items()})
    rs, _ = engine.rs_panel(closes)
    above = (closes.iloc[-1] > closes.ewm(span=200, adjust=False).mean().iloc[-1])[closes.iloc[-1].notna()]
    rows, n = [], 0
    for sym, d in ok.items():
        c = d["Close"]
        if c.iloc[-1] < MIN_PRICE or (c * d["Volume"].fillna(0)).tail(20).mean() < MIN_AVG_VALUE:
            continue
        n += 1
        f = engine.features(d)
        f["rs"] = rs[sym].reindex(f.index)
        r = f.iloc[-1:]
        if not bool(engine.zone_prod(r).iloc[0]):
            continue
        x = r.iloc[0]
        cl = float(x["close"])
        # stop: below the 10-day low but at least 2x ATR away (daily noise), never wider than MAX_RISK
        stop = max(min(float(x["low10"]) * 0.995, cl * (1 - 2 * float(x["atrp"]))), cl * (1 - MAX_RISK))
        rows.append({"symbol": sym, "segment": seg.get(sym, OTHER), "close": round(cl, 2), "dist": round(float(x["dist"]) * 100, 1),
                     "age": int(x["astack"]), "x2150": int(x["a2150"]), "vol": round(float(x[engine.ZP.get("volcol", "vol3")]), 1),
                     "rsi": int(round(x["rsi"])), "rs": int(round(x["rs"])) if x["rs"] == x["rs"] else 0,
                     "tangle": round(float(x["clust_pre"]) * 100, 1), "slope": round(float(x["slope200"]) * 100, 2),
                     "stop": round(stop, 2), "risk": round((1 - stop / cl) * 100, 1)})
    zn = pd.DataFrame(rows, columns=COLS)
    zn = zn.sort_values(["age", "rs"], ascending=[True, False]).reset_index(drop=True)      # freshest first, then strongest
    stats = {"breadth": float(above.mean()) if len(above) else None, "scanned": n, "asof": latest.date(), "n_zone": len(zn)}
    return zn, stats


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Sector + earnings/debt check for the few shortlisted names only (cheap)."""
    if df.empty:
        return df
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as ex:
        info = dict(zip(df["symbol"], ex.map(fetch_info, df["symbol"])))
    df = df.copy()
    df["sector"] = [info[s].get("sector") or "" for s in df["symbol"]]

    def fund(s, sec):
        eg, de = info[s].get("eg"), info[s].get("de")
        if eg is None:
            return None
        return bool(eg > 0 and (sec == "Financial Services" or de is None or de < MAX_DE))
    df["fund_ok"] = [fund(s, sec) for s, sec in zip(df["symbol"], df["sector"])]
    return df


def spark(data, symbols, n=120) -> dict:
    out = {}
    for s in symbols:
        c = data[s]["Close"]
        out[s] = {"c": c.tail(n).to_numpy(), **{k: c.ewm(span=sp, adjust=False).mean().tail(n).to_numpy() for k, sp in (("e21", 21), ("e50", 50), ("e200", 200))}}
    return out


# ------------------------------------------------------------------ state / diff
def load_baseline(asof, lists: dict[str, list[str]]) -> dict:
    """Previous day's lists (None if unknown) per key; persists today's. Same-day reruns keep yesterday as baseline."""
    st = {}
    try:
        st = json.loads(STATE.read_text())
    except Exception:
        pass
    INFO[0] = f"state_date={st.get('date')}"
    same = st.get("date") == str(asof)
    base = {k: (st.get(k) or {}).get("prev" if same else "cur") for k in lists}
    try:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps({"date": str(asof), **{k: {"prev": base[k], "cur": lists[k]} for k in lists}}))
    except Exception as e:
        INFO[0] += f" state_write={type(e).__name__}"
    return base


def _tv(sym: str) -> str:
    return re.sub(r"[&-]", "_", sym)      # TradingView writes M&M as M_M, BAJAJ-AUTO as BAJAJ_AUTO


def build_alert(zn: pd.DataFrame, base: dict, failed: list[str] | None = None, total: int | None = None) -> str:
    link = lambda s: f'<a href="https://www.tradingview.com/chart/?symbol=NSE%3A{_tv(s)}">{escape(s)}</a>'
    b = base.get("zn")
    names = zn["symbol"].tolist() if len(zn) else []
    out, add = [f"<b>🎯 200 EMA zone breaks · {total if total is not None else len(names)}</b> (price + 21/50 EMAs breaking up through the 200 EMA)"], []
    for r in zn.itertuples():
        new = b is None or r.symbol not in b
        if new:
            add.append(r.symbol)
        day = "day 0" if r.age == 0 else f"day {r.age}"
        out.append(f"{'🆕' if new else '✅'} {link(r.symbol)} · {r.dist:+g}% vs 200EMA · {day} · vol {r.vol:g}× · RSI {r.rsi} · stop {r.stop:g} (−{r.risk:g}%)")
    if not names:
        out.append("none today")
    gone = [s for s in (b or []) if s not in names]
    if gone:
        out.append("➖ Dropped: " + ", ".join(escape(s) for s in gone))
    if add:
        out.append("\nAdd new to TradingView (tap to copy):\n<code>" + ",".join("NSE:" + _tv(s) for s in add) + "</code>")
    if failed:
        out.append("\n⚠️ segment list unavailable: " + ", ".join(failed))
    out.append(f"\n<i>{escape(NOTE_BT)}</i>")
    return "\n".join(out)


# ------------------------------------------------------------------ telegram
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
            NOTE[0] = f"telegram {r.status_code}: {r.text[:120]}"
            if r.status_code < 500 and r.status_code != 429:
                break
        except Exception as e:
            NOTE[0] = f"telegram {type(e).__name__}"            # no str(e): URL contains the token
        time.sleep(3 * (attempt + 1))
    log.error("telegram alert failed: %s", NOTE[0])
    return False


def notify_photo(png: bytes, caption: str) -> bool:
    tok, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (tok and chat):
        return True
    for attempt in range(3):
        try:
            r = requests.post(f"https://api.telegram.org/bot{tok}/sendPhoto", data={"chat_id": chat, "caption": caption},
                              files={"photo": ("radar.png", png, "image/png")}, timeout=60)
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


# ------------------------------------------------------------------ main
def main() -> int:
    STAGE[0] = "universe+download"
    data = download(load_universe())
    if len(data) < 500:   # sanity guard against a data-source outage
        log.error("only %d symbols fetched; aborting", len(data))
        return 1
    STAGE[0] = "segments"
    seg, failed = load_segments()
    STAGE[0] = "scan"
    zn_all, stats = scan(data, seg)
    total = len(zn_all)
    zn = enrich(zn_all.head(PICK_MAX))
    asof = stats["asof"]
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(f"### {asof}: {total} stocks breaking up through the 200 EMA zone ({stats['scanned']} scanned)\n\n"
                    "| Symbol | Segment | Sector | Close | vs 200EMA % | Day | Vol× | RSI | RS | Stop | Risk % |\n|---|---|---|---|---|---|---|---|---|---|---|\n")
            for r in zn.itertuples():
                f.write(f"| {r.symbol} | {r.segment} | {r.sector} | {r.close} | {r.dist} | {r.age} | {r.vol} | {r.rsi} | {r.rs} | {r.stop} | {r.risk} |\n")
    log.info("%d zone breaks as of %s", total, asof)

    STAGE[0] = "render"
    pngs = None
    try:
        import dashboard
        stats["nifty"] = nifty_vs_ema()
        pngs = dashboard.render_all(zn, spark(data, zn["symbol"]), stats)
    except Exception as e:
        NOTE[0] = f"render {type(e).__name__}: {str(e)[:80]}"
        log.exception("render failed")
    STAGE[0] = "notify"
    base = load_baseline(asof, {"zn": zn["symbol"].tolist()})
    msg = build_alert(zn, base, failed, total)
    cap = f"200 EMA Zone Radar · {asof} · {total} stocks"
    if pngs and notify_photo(pngs[0], cap):
        return 7 if not notify(msg) else 4 if failed else 0
    ok = notify(msg)                                  # text fallback keeps the alert flowing
    return 3 if not ok else 5 if pngs is None else 6   # 5 = render failed, 6 = photo send failed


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
