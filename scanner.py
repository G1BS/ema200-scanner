#!/usr/bin/env python3
"""NSE 200-EMA zone scanner: price + 21/50 EMAs breaking up through the tangled 21/50/200 EMA stack. Rule: engine.zone_prod (validated by backtest.py)."""
import io, os, re, sys, json, time, logging
from html import escape
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import engine
import trade_assistant

# ---- Config (override via env) ----
MIN_BARS = int(os.getenv("MIN_BARS", 300))                 # RS needs 253 bars, features 120 more
MIN_PRICE = float(os.getenv("MIN_PRICE", 20))
MIN_AVG_VALUE = float(os.getenv("MIN_AVG_VALUE", 1e7))     # 20d AVERAGE traded value (INR)
MIN_MED_VALUE = float(os.getenv("MIN_MED_VALUE", 5e7))     # 20d MEDIAN traded value: INR 5 crore/day (a median ignores one-day volume spikes)
MAX_LOCKED = int(os.getenv("MAX_LOCKED", 1))               # max days in 20 with a pinned range (circuit-locked / no trade)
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
COLS = ["symbol", "segment", "industry", "setup", "setups", "score", "close", "dist", "rsi", "adx", "vol", "rs", "entry_lo", "entry_hi", "stop", "risk", "t1", "t2", "rr_res", "note", "grade", "liq"]
MIN_SCORE = float(os.getenv("MIN_SCORE", 65))              # validated: score >= 65 ranks better out-of-sample
WATCH_SCORE = float(os.getenv("WATCH_SCORE", 45))
NEAR_MAX = float(os.getenv("NEAR_MAX", 0.12))               # stay on the agenda: within -3%..+12% of the 200 EMA (validated: edge kept, OOS better)
B_CAP = 5                                                  # B-grade: proven setup near the 200 EMA but score < MIN_SCORE (validated positive: OOS +0.30/+0.67)
MIN_RESIST = 1.0                                           # skip if resistance is < 1R above entry
PROVEN = {"Cross": lambda f: engine.s1_cross(f, guard=False) & (f["upwick"] <= .35), "Breakout": engine.s4_breakout}
UNPROVEN = {"Pullback": engine.s4_pullback, "CrossEarly": engine.s1_early, "Retest": engine.s3_retest, "Approach": engine.s2_approach}   # no edge among liquid stocks -> grade C
PRIORITY = ["Cross", "Breakout", "Pullback", "CrossEarly", "Retest", "Approach"]
MAX_DE = float(os.getenv("MAX_DE", 100))                   # yfinance debtToEquity is in % (100 = 1.0x)
NOTE_BT = ("Backtest (5y, ~1,900 stocks): Cross, Breakout and Pullback setups beat the average stock by ~+0.3 to +1pp over 10 days, "
           "score 65+ did better out-of-sample. Small edge: size small, use the stop. Approach/Retest showed no edge (watch only).")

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


def download(symbols: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
    import yfinance as yf
    out = {}
    for i in range(0, len(symbols), CHUNK):
        part = symbols[i:i + CHUNK]
        tk = [s + ".NS" for s in part]
        try:
            raw = retry(lambda: yf.download(tk, period=period, interval="1d", auto_adjust=True,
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


def nifty_series(period="2y"):
    try:
        import yfinance as yf
        return retry(lambda: yf.download("^NSEI", period=period, interval="1d", auto_adjust=True, progress=False))["Close"].squeeze().dropna()
    except Exception:
        return None


def nifty_vs_ema(n=None):
    n = nifty_series() if n is None else n
    return None if n is None or len(n) < 200 else float(n.iloc[-1] / n.ewm(span=200, adjust=False).mean().iloc[-1] - 1)


def delivery(symbols, days=22) -> dict:
    """Best effort: NSE bhavcopy delivery %. Returns {sym: (latest%, avg%)}; {} if NSE is unreachable. Informational, not scored."""
    import datetime as dt
    from concurrent.futures import ThreadPoolExecutor
    if not symbols:
        return {}
    sess = requests.Session()
    sess.headers["User-Agent"] = "Mozilla/5.0"
    try:
        sess.get("https://www.nseindia.com", timeout=15)
    except Exception:
        return {}
    ds, d = [], dt.date.today()
    while len(ds) < days:
        if d.weekday() < 5:
            ds.append(d)
        d -= dt.timedelta(days=1)

    def one(day):
        try:
            r = sess.get(f"https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{day:%d%m%Y}.csv", timeout=25)
            if r.status_code != 200:
                return None
            df = pd.read_csv(io.StringIO(r.text), skipinitialspace=True)
            df.columns = [c.strip() for c in df.columns]
            df = df[df["SERIES"].str.strip() == "EQ"]
            df = df.set_index(df["SYMBOL"].str.strip())
            return day, pd.to_numeric(df["DELIV_PER"], errors="coerce")
        except Exception:
            return None
    with ThreadPoolExecutor(6) as ex:
        got = sorted([x for x in ex.map(one, ds) if x], key=lambda t: t[0])
    if len(got) < 5:
        return {}
    panel = pd.DataFrame({day: s for day, s in got})
    out = {}
    for sym in symbols:
        if sym in panel.index and panel.loc[sym].notna().sum() >= 5:
            row = panel.loc[sym].dropna()
            out[sym] = (float(row.iloc[-1]), float(row.iloc[:-1].mean()))
    return out


def fetch_info(sym: str) -> dict:
    import yfinance as yf
    try:
        i = retry(lambda: yf.Ticker(sym + ".NS").info, tries=2, delay=2)
        return {"name": i.get("shortName") or i.get("longName"), "sector": i.get("sector"), "eg": i.get("earningsGrowth"), "de": i.get("debtToEquity")}
    except Exception:
        return {}


# ------------------------------------------------------------------ scan
def levels(x, setup: str) -> dict:
    """Entry zone, stop, targets (2R / 3.5R) and room to the nearest resistance."""
    cl, atr = float(x["close"]), float(x["atrp"]) * float(x["close"])
    if setup == "Approach":
        lo, hi = float(x["ema200"]) * 1.002, float(x["ema200"]) * 1.012
    elif setup == "Pullback":
        lo, hi = cl - .25 * atr, cl + .25 * atr
    else:
        lo, hi = cl, cl + .5 * atr
    mid = (lo + hi) / 2
    stop = max(min(float(x["low10"]) * .995, mid - 2 * atr), mid * (1 - MAX_RISK))     # under 10d low, >= 2 ATR away, max 8%
    r = mid - stop
    res = float(x["res40"]) if x["res40"] == x["res40"] else 0.0
    return {"entry_lo": lo, "entry_hi": hi, "stop": stop, "risk": (1 - stop / mid) * 100, "t1": mid + 2 * r, "t2": mid + 3.5 * r,
            "rr_res": (res - mid) / r if res > mid else 99.0}


def scan(data: dict, seg: dict | None = None, nifty=None):
    """Returns (best df, watch df, stats). Setups from engine; ranked by quality score."""
    seg = seg or {}
    empty = pd.DataFrame(columns=COLS)
    if not data:
        return empty, empty.copy(), {}
    latest = max(d.index[-1] for d in data.values())
    ok = {s: d for s, d in data.items() if len(d) >= MIN_BARS and (latest - d.index[-1]).days <= MAX_STALE_DAYS}
    closes = pd.DataFrame({s: d["Close"] for s, d in ok.items()})
    rs, _ = engine.rs_panel(closes)
    secp = engine.sector_panel(closes, INDUSTRY) if INDUSTRY else None
    above = (closes.iloc[-1] > closes.ewm(span=200, adjust=False).mean().iloc[-1])[closes.iloc[-1].notna()]
    rows, n = [], 0
    fun = {"match": 0, "near": 0, "room": 0}
    for sym, d in ok.items():
        c = d["Close"]
        tv = (c * d["Volume"].fillna(0)).tail(20)
        if c.iloc[-1] < MIN_PRICE or tv.mean() < MIN_AVG_VALUE or tv.median() < MIN_MED_VALUE:
            continue
        if int((((d["High"] - d["Low"]) / c).tail(20) < 0.002).sum()) > MAX_LOCKED:
            continue                                                     # pinned range = circuit-locked / barely trades: you could get stuck
        n += 1
        f = engine.features(d)
        f["rs"] = rs[sym].reindex(f.index)
        ind = INDUSTRY.get(sym)
        f = engine.add_ctx(f, nifty, secp[ind] if secp is not None and ind in secp.columns else None)
        t = f.tail(5)
        hit = [k for k in PRIORITY if (k in PROVEN or k in UNPROVEN) and bool({**PROVEN, **UNPROVEN}[k](t).iloc[-1])]
        if not hit:
            continue
        x = t.iloc[-1]
        setup = hit[0]
        pv = setup in PROVEN
        fun["match"] += pv
        if not -0.03 <= float(x["dist"]) <= NEAR_MAX:
            continue                                                     # not near the 200 EMA
        fun["near"] += pv
        lv = levels(x, setup)
        if pv and lv["rr_res"] < MIN_RESIST:
            continue                                                     # resistance too close: poor risk-reward
        fun["room"] += pv
        sc = float(engine.quality(t.tail(1)).iloc[0])
        rows.append({"symbol": sym, "segment": seg.get(sym, OTHER), "industry": ind or "", "setup": setup, "setups": "+".join(hit), "score": sc,
                     "close": round(float(x["close"]), 2), "dist": round(float(x["dist"]) * 100, 1), "rsi": int(round(x["rsi"])),
                     "adx": int(round(x["adx"])) if x["adx"] == x["adx"] else 0, "vol": round(float(x["vol3"]), 1),
                     "rs": int(round(x["rs"])) if x["rs"] == x["rs"] else 0, "note": "", "liq": round(float(tv.median()) / 1e7, 1), **{k: round(v, 2) for k, v in lv.items()}})
    df = pd.DataFrame(rows, columns=COLS)
    prov = df["setup"].isin(PROVEN)
    df["grade"] = np.where(~prov, "C", np.where(df["score"] >= MIN_SCORE, "A", "B"))
    best = df[df["grade"] == "A"].sort_values("score", ascending=False).reset_index(drop=True)
    b = df[df["grade"] == "B"].sort_values("score", ascending=False).head(B_CAP)
    u = df[(df["grade"] == "C") & (df["score"] >= WATCH_SCORE)].sort_values("score", ascending=False).head(5)
    watch = pd.concat([b, u]).reset_index(drop=True)
    fun.update(scanned=n, A=len(best), B=int((df["grade"] == "B").sum()))
    stats = {"breadth": float(above.mean()) if len(above) else None, "scanned": n, "asof": latest.date(), "n_best": len(best), "n_watch": len(watch), "funnel": fun}
    return best, watch, stats


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    """Sector + earnings/debt check for the few shortlisted names only (cheap)."""
    if df.empty:
        return df
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(6) as ex:
        info = dict(zip(df["symbol"], ex.map(fetch_info, df["symbol"])))
    df = df.copy()
    df["company"] = [info[s].get("name") or s for s in df["symbol"]]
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


def px(v) -> str:
    return f"{v:,.0f}" if v >= 1000 else f"{v:,.1f}"


def make_note(r, dl: dict) -> str:
    d = dl.get(r.symbol)
    liq = getattr(r, "liq", None)
    base = f"RSI {r.rsi} · ADX {r.adx} · vol {r.vol:g}×" + (f" · liquidity ₹{liq:g} cr/day (1% of it ≈ ₹{liq:g} lakh)" if liq == liq and liq else "")
    return base + (f" · Del {d[0]:.0f}%{'↑' if d[0] >= 1.2 * d[1] else ''}" if d else "")


def funnel_text(f: dict | None) -> str:
    if not f:
        return ""
    return (f"Funnel: {f['scanned']} scanned → {f['match']} matched a proven setup → {f['near']} near the 200 EMA (-3%..+{NEAR_MAX*100:.0f}%) → "
            f"{f['room']} with room to resistance → {f['A']} scored ≥{MIN_SCORE:g} (A-grade), {f['B']} B-grade")


TYPE = {"Cross": "Crossing", "CrossEarly": "Crossing (early)", "Breakout": "Trend breakout", "Pullback": "Trend pullback", "Retest": "Bounce", "Approach": "Approaching"}
ICON = {"Cross": "✅", "CrossEarly": "✅", "Breakout": "📈", "Pullback": "📈", "Retest": "🔄", "Approach": "⏳"}


def build_alert(zone: pd.DataFrame, watch=None, base: dict | None = None, failed: list[str] | None = None, total=None,
                disc: pd.DataFrame | None = None, funnel: dict | None = None) -> str:
    """One list of stocks in the 200 EMA zone (crossing / bouncing / approaching / trend above it), graded by backtest evidence."""
    link = lambda s: f'<a href="https://www.tradingview.com/chart/?symbol=NSE%3A{_tv(s)}">{escape(s)}</a>'
    base = base or {}
    b = base.get("best")
    names = zone["symbol"].tolist() if len(zone) else []
    n_a = int((zone["grade"] == "A").sum()) if len(zone) and "grade" in zone else 0
    out, add = [f"<b>🎯 200 EMA zone · {len(names)} stocks</b> · {n_a} A-grade", "<i>A/B = setup type with backtested edge · C = thesis only, no proven edge</i>"], []
    for r in zone.itertuples():
        new = b is None or r.symbol not in b
        if new:
            add.append(r.symbol)
        g = getattr(r, "grade", "A")
        out.append(f"{'🆕 ' if new else ''}{ICON.get(r.setup, '•')} {link(r.symbol)} · <b>{TYPE.get(r.setup, r.setup)}</b> · grade {g} · score {r.score:g} · {getattr(r, 'dist', 0):+.1f}% vs 200EMA\n"
                   f"   entry {px(r.entry_lo)}-{px(r.entry_hi)} · stop {px(r.stop)} (−{r.risk:.1f}%) · T1 {px(r.t1)} · T2 {px(r.t2)} · R:R 1:2 / 1:3.5"
                   + (f" · resistance caps at {r.rr_res:.1f}R" if r.rr_res < 2 else "") + f"\n   {r.note}")
    if not names:
        out.append("none today")
    gone = [s for s in (b or []) if s not in names]
    if gone:
        out.append("➖ Dropped: " + ", ".join(escape(s) for s in gone))
    if disc is not None and len(disc):
        out.append(f"\n<b>🧪 Discovery engine · {len(disc)} stocks match validated patterns</b>")
        for r in disc.head(6).itertuples():
            out.append(f"{link(r.symbol)} · score {r.score:g} · {r.n_rules} rules\n   {escape(r.text[:140])}")
    if add:
        out.append("\nAdd new to TradingView (tap to copy):\n<code>" + ",".join("NSE:" + _tv(s) for s in add) + "</code>")
    if failed:
        out.append("\n⚠️ segment list unavailable: " + ", ".join(failed))
    if funnel:
        out.append("\n" + funnel_text(funnel))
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


def notify_trade_card(record: dict) -> bool:
    """Send one deduplicated trade-assistant card with callback buttons."""
    tok, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (tok and chat):
        return True
    rec = record.get("current_recommendation", record.get("recommendation"))
    buttons = []
    if record.get("grade") in ("A", "B") and rec != "expired":
        buttons.append([
            {"text": "TAKE TRADE", "callback_data": f"trade|{record['record_id']}|take"},
            {"text": "SKIP TRADE", "callback_data": f"trade|{record['record_id']}|skip"},
        ])
    buttons.append([{"text": "VIEW DETAILS", "callback_data": f"trade|{record['record_id']}|details"}])
    try:
        response = requests.post(
            f"https://api.telegram.org/bot{tok}/sendMessage",
            json={"chat_id": chat, "text": trade_assistant.card_text(record),
                  "disable_web_page_preview": True, "reply_markup": {"inline_keyboard": buttons}}, timeout=20)
        if response.ok:
            return True
        NOTE[0] = f"trade card {response.status_code}: {response.text[:100]}"
    except Exception as e:
        NOTE[0] = f"trade card {type(e).__name__}"
    log.error("trade assistant notification failed: %s", NOTE[0])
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
    nifty = nifty_series()
    best_all, watch, stats = scan(data, seg, nifty)
    total = len(best_all)
    best = enrich(best_all.head(PICK_MAX))
    watch = enrich(watch.head(5))
    dl = delivery(list(best["symbol"]) + list(watch["symbol"]))
    disc, avoid = pd.DataFrame(), set()
    STAGE[0] = "discovery"
    try:
        import discover
        disc, avoid = discover.live_matches(data, nifty, INDUSTRY)
    except Exception as e:
        NOTE[0] = f"discovery {type(e).__name__}: {str(e)[:60]}"
        log.exception("discovery matching failed")
    nr = dict(zip(disc["symbol"], disc["n_rules"])) if len(disc) else {}
    for df in (best, watch):
        if len(df):
            df["note"] = [make_note(r, dl) + (" · ⚠️ avoid-pattern" if r.symbol in avoid else "")
                          + (f" · 🧪 {int(nr[r.symbol])} validated patterns" if r.symbol in nr else "") for r in df.itertuples()]
    stats["n_a"] = len(best)
    zone = pd.concat([best, watch]).reset_index(drop=True)          # A first, then B, then C (thesis only)
    stats["n_best"], stats["n_watch"] = len(zone), 0
    asof = stats["asof"]
    stats["nifty"] = nifty_vs_ema(nifty)
    trade_state, trade_notifications = {}, []
    try:
        trade_state, trade_notifications = trade_assistant.update_from_scan(zone.to_dict("records"), data, asof)
    except Exception as e:
        NOTE[0] = f"trade assistant tracking {type(e).__name__}"
        log.exception("trade assistant tracking failed; continuing the original scan alert")
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a") as f:
            f.write(f"### {asof}: {total} best opportunities, {len(watch)} watch ({stats['scanned']} scanned)\n\n"
                    "| Symbol | Setup | Score | Close | Entry | Stop | T1 | T2 | Note |\n|---|---|---|---|---|---|---|---|---|\n")
            for r in zone.itertuples():
                f.write(f"| {r.symbol} | {r.setups} | {r.score} | {r.close} | {r.entry_lo}-{r.entry_hi} | {r.stop} | {r.t1} | {r.t2} | {r.note} |\n")
    log.info("%d best, %d watch as of %s", total, len(watch), asof)

    STAGE[0] = "render"
    pngs = None
    try:
        import dashboard
        pngs = dashboard.render_all(zone, pd.DataFrame(columns=COLS), spark(data, list(zone["symbol"])), stats)
    except Exception as e:
        NOTE[0] = f"render {type(e).__name__}: {str(e)[:80]}"
        log.exception("render failed")
    STAGE[0] = "notify"
    base = load_baseline(asof, {"best": zone["symbol"].tolist()})
    msg = build_alert(zone, None, base, failed, total, disc if os.getenv("SHOW_DISCOVERY") == "1" else None, stats.get("funnel"))
    cap = f"200 EMA Zone Radar · {asof} · {len(zone)} stocks ({len(best)} A-grade)"
    if pngs and notify_photo(pngs[0], cap):
        rc = 7 if not notify(msg) else 4 if failed else 0
    else:
        ok = notify(msg)                              # text fallback keeps the alert flowing
        rc = 3 if not ok else 5 if pngs is None else 6   # 5 = render failed, 6 = photo send failed
    for record_id in trade_notifications:
        record = trade_state["records"].get(record_id)
        if record and notify_trade_card(record):
            try:
                trade_assistant.mark_notified(record_id)
            except Exception:
                log.exception("could not persist trade-card notification state for %s", record_id)
    return rc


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
