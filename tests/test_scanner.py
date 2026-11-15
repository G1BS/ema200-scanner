import re, sys, unittest, tempfile, pathlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import engine, scanner, dashboard

N = 420
IDX = pd.bdate_range(end="2026-11-12", periods=N)


def ohlcv(close, vol=3e5):
    c = np.asarray(close, float)
    v = np.full(len(c), vol) if np.isscalar(vol) else np.asarray(vol, float)
    return pd.DataFrame({"Open": c, "High": c * 1.004, "Low": c * 0.996, "Close": c, "Volume": v}, index=IDX[-len(c):])


def leader(kind="breakout", jump=0.02, vol_mult=3.0, scale=1.0, vol=3e5, seed=1):
    """Strong uptrend -> 25 tight bars near the high -> breakout bar (or still-coiled bar for 'watch')."""
    rng = np.random.default_rng(seed)
    trend = 50 * np.exp(np.linspace(0, 1.0, N - 26)) * (1 + rng.normal(0, .004, N - 26))
    peak = trend.max()
    squeeze = peak * (0.985 + rng.normal(0, .0012, 25))
    last = squeeze.max() * (1 + jump) if kind == "breakout" else squeeze.max() * 0.992
    c = np.concatenate([trend, squeeze, [last]]) * scale
    v = np.full(N, vol); 
    if kind == "breakout":
        v[-1] = vol * vol_mult
    return ohlcv(c, v)


def universe(n_noise=80, **extra):
    rng = np.random.default_rng(7)
    data = {f"N{i}": ohlcv(100 * np.exp(np.cumsum(rng.normal(0, .015, N))), 2e5) for i in range(n_noise)}
    data.update(extra)
    return data


class T(unittest.TestCase):
    def test_signals_breakout_and_watch(self):
        data = universe(LEAD=leader(), WATCH=leader("watch", seed=2))
        bk, wt, stats = scanner.scan(data)
        self.assertIn("LEAD", bk["symbol"].tolist()); self.assertNotIn("LEAD", wt["symbol"].tolist())
        self.assertIn("WATCH", wt["symbol"].tolist()); self.assertNotIn("WATCH", bk["symbol"].tolist())
        self.assertLessEqual(len(bk) + len(wt), 6)                 # random walks are not flagged en masse
        self.assertTrue(0 <= stats["breadth"] <= 1 and stats["scanned"] >= 70)

    def test_levels(self):
        data = universe(LEAD=leader(), WATCH=leader("watch", seed=2))
        bk, wt, _ = scanner.scan(data)
        b, w = bk.set_index("symbol").loc["LEAD"], wt.set_index("symbol").loc["WATCH"]
        self.assertLess(b.stop, b.close); self.assertGreaterEqual(b.risk, 1.0); self.assertLessEqual(b.risk, scanner.MAX_RISK * 100 + 0.1); self.assertGreater(b.risk, 0)
        self.assertGreater(w.trig, w.close); self.assertGreater(w.gap, 0); self.assertLessEqual(w.gap, 1.6)
        self.assertGreaterEqual(b.rs, 80); self.assertGreater(b.vol3, 1.5); self.assertLessEqual(b.ext20, 3.0)

    def test_rejections(self):
        data = universe(GAP=leader(jump=0.06), LOWVOL=leader(vol=500), CHEAP=leader(scale=0.05, vol=3e6),
                        NOVOLX=leader(vol_mult=1.0), SHORT=leader().tail(100))
        bk, wt, _ = scanner.scan(data)
        got = set(bk["symbol"]) | set(wt["symbol"])
        self.assertTrue(got.isdisjoint({"GAP", "LOWVOL", "CHEAP", "NOVOLX", "SHORT"}), got)   # gap-up, illiquid, penny, no volume, short history

    def test_downtrend_stock_not_flagged(self):
        down = ohlcv(np.linspace(200, 60, N))
        bk, wt, _ = scanner.scan(universe(DOWN=down))
        self.assertTrue({"DOWN"}.isdisjoint(set(bk["symbol"]) | set(wt["symbol"])))

    def test_enrich(self):
        scanner.fetch_info = lambda s: {"A": {"sector": "IT", "eg": .2, "de": 30}, "B": {"sector": "IT", "eg": .2, "de": 400},
                                        "C": {"sector": "Financial Services", "eg": .1, "de": 900}, "D": {}}[s]
        df = scanner.enrich(pd.DataFrame({"symbol": list("ABCD")})).set_index("symbol")
        self.assertTrue(df.loc["A", "fund_ok"]); self.assertFalse(df.loc["B", "fund_ok"])
        self.assertTrue(df.loc["C", "fund_ok"]); self.assertIsNone(df.loc["D", "fund_ok"])
        self.assertTrue(scanner.enrich(pd.DataFrame()).empty)

    def test_state_and_alert(self):
        scanner.STATE = pathlib.Path(tempfile.mkdtemp()) / "s" / "shortlist.json"
        self.assertEqual(scanner.load_baseline("2026-11-12", {"bk": ["A", "X"], "wt": ["W"]}), {"bk": None, "wt": None})
        self.assertEqual(scanner.load_baseline("2026-11-13", {"bk": ["A", "M&M"], "wt": ["W2"]}), {"bk": ["A", "X"], "wt": ["W"]})
        base = scanner.load_baseline("2026-11-13", {"bk": ["A", "M&M"], "wt": ["W2"]})      # same-day rerun keeps baseline
        self.assertEqual(base["bk"], ["A", "X"])
        bk = pd.DataFrame({"symbol": ["A", "M&M"], "close": [100., 200.], "stop": [95., 190.], "risk": [5., 5.], "vol3": [2.5, 3.0]})
        wt = pd.DataFrame({"symbol": ["W2"], "trig": [50.], "gap": [1.1], "stop": [47.], "risk": [6.]})
        msg = scanner.build_alert(bk, wt, base)
        for part in ("Breakouts · 2", "Watch · 1", "Dropped: X", "Dropped: W", "NSE:M_M,NSE:W2", "symbol=NSE%3AM_M", "buy above 50"):
            self.assertIn(part, msg)
        self.assertEqual(msg.count("🆕"), 2); self.assertEqual(msg.count("✅"), 1)           # A still on; M&M, W2 new
        self.assertNotIn("<", re.sub(r"</?(b|a|i|code)( [^>]*)?>", "", msg))
        self.assertLess(len(msg), 4000)
        empty = scanner.build_alert(pd.DataFrame(), pd.DataFrame(), {"bk": None, "wt": None})
        self.assertIn("none today", empty)

    def test_render_png(self):
        data = universe(LEAD=leader(), WATCH=leader("watch", seed=2))
        bk, wt, stats = scanner.scan(data)
        scanner.fetch_info = lambda s: {"sector": "IT", "eg": .1, "de": 10}
        bk, wt = scanner.enrich(bk), scanner.enrich(wt)
        stats["nifty"] = 0.03
        png = dashboard.render_all(bk, wt, scanner.spark(data, list(bk["symbol"]) + list(wt["symbol"])), stats)
        self.assertTrue(len(png) == 1 and png[0][:4] == b"\x89PNG")
        self.assertEqual(dashboard.render_all(pd.DataFrame(), pd.DataFrame(), {}, {"n_bk": 0, "n_wt": 0})[0][:4], b"\x89PNG")

    def test_empty(self):
        bk, wt, st = scanner.scan({})
        self.assertTrue(bk.empty and wt.empty and st == {} and "symbol" in bk.columns)

    def test_engine_age_and_rs(self):
        self.assertEqual(engine._age(np.array([False, True, False, False])).tolist(), [9999, -1, 0, 1])
        closes = pd.DataFrame({"a": np.linspace(50, 100, N), "b": np.linspace(100, 50, N)}, index=IDX)
        rs, _ = engine.rs_panel(closes)
        self.assertGreater(rs["a"].iloc[-1], rs["b"].iloc[-1])


if __name__ == "__main__":
    unittest.main()
