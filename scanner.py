#!/usr/bin/env python3
"""NSE 200-EMA proximity scanner. Prints/saves names of stocks within +/-BAND of 200 EMA."""
import io, os, sys, time, logging, datetime as dt
from pathlib import Path
import pandas as pd
import requests

# ---- Config (override via env) ----
BAND = float(os.getenv("BAND", 0.05))            # +/-5%
EMA_SPAN = int(os.getenv("EMA_SPAN", 200))
MIN_BARS = int(os.getenv("MIN_BARS", 250))        # history needed for a converged EMA
MIN_PRICE = float(os.getenv("MIN_PRICE", 10))     # skip penny stocks
MIN_AVG_VALUE = float(os.getenv("MIN_AVG_VALUE", 1e6))  # INR, 20d avg traded value; 0 = off
MAX_STALE_DAYS = 5                                # drop suspended/delisted tickers
CHUNK = 100
UNIVERSE_URL = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
CACHE = Path("universe_cache.csv")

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


def evaluate(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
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
        ema = float(close.ewm(span=EMA_SPAN, adjust=False).mean().iloc[-1])
        dist = last / ema - 1
        if abs(dist) <= BAND:
            rows.append({"symbol": sym, "close": round(last, 2), "ema200": round(ema, 2),
                         "pct_from_ema": round(dist * 100, 2), "date": d.index[-1].date()})
    df = pd.DataFrame(rows)
    if len(df):
        df = df.reindex(df["pct_from_ema"].abs().sort_values().index).reset_index(drop=True)
    return df


def notify(names: list[str], asof):
    tok, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not (tok and chat):
        return True
    text = f"NSE stocks within ±{BAND*100:.0f}% of 200 EMA ({asof}): {len(names)}\n" + ", ".join(names)
    ok = True
    for i in range(0, len(text), 4000):
        try:
            retry(lambda: requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                  json={"chat_id": chat, "text": text[i:i + 4000]}, timeout=20).raise_for_status())
        except Exception:
            log.error("telegram alert failed")   # no exception text: URL contains the bot token
            ok = False
    return ok


def main() -> int:
    data = download(load_universe())
    if len(data) < 500:   # sanity guard against data-source outage
        log.error("only %d symbols fetched; aborting", len(data))
        return 1
    res = evaluate(data)
    asof = max(d.index[-1] for d in data.values()).date()
    names = res["symbol"].tolist() if len(res) else []
    summary = os.getenv("GITHUB_STEP_SUMMARY")
    if summary:   # shown in the Actions run page; no files stored
        with open(summary, "a") as f:
            f.write(f"### {len(names)} NSE stocks within ±{BAND*100:.0f}% of 200 EMA ({asof})\n\n")
            f.write(", ".join(names) if names else "None")
    log.info("%d stocks near 200 EMA as of %s", len(names), asof)
    print("\n".join(names))
    return 0 if notify(names, asof) else 3   # non-zero -> run fails -> GitHub emails you


if __name__ == "__main__":
    sys.exit(main())
