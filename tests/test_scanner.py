import re, sys, unittest, tempfile, pathlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import scanner, dashboard


def mk(prices, vol=1e6, end="2026-11-12"):
    idx = pd.bdate_range(end=end, periods=len(prices))
    return pd.DataFrame({"Close": prices, "Volume": vol}, index=idx)


def rally(n=45, top=86, noise=2.0, seed=5, cut=0, spike=(14, 8)):
    """Long downtrend then a rally with a volume burst: the CUPID-style setup."""
    rng = np.random.default_rng(seed)
    px = np.concatenate([np.linspace(120, 60, 270) + rng.normal(0, .8, 270), np.linspace(60, top, n) + rng.normal(0, noise, n)])
    px = px[:len(px) - cut] if cut else px
    d = mk(px)
    if spike:
        d.iloc[-spike[0]:-spike[1], d.columns.get_loc("Volume")] = 6e6
    return d


def info(sym):
    return {"S1": {"sector": "IT", "eg": .2, "de": 10}, "S2": {"sector": "IT", "eg": .1, "de": 50},
            "S3": {"sector": "IT", "eg": .1, "de": 500}, "S4": {"sector": "Bank", "eg": .1, "de": 900},
            "S5": {"sector": "Pharma", "eg": None, "de": None}}.get(sym, {})


class T(unittest.TestCase):
    def test_band_and_filters(self):
        flat = np.full(300, 100.0)
        data = {"NEAR": mk(np.append(flat[:-1], 103.0)), "FAR": mk(np.append(flat[:-1], 112.0)),
                "SHORT": mk(np.full(100, 100.0)), "PENNY": mk(np.full(300, 5.0)), "STALE": mk(flat, end="2026-10-01")}
        res = scanner.evaluate(data)
        self.assertEqual(res["symbol"].tolist(), ["NEAR"])

    def test_indicators(self):
        up, dn = pd.Series(np.linspace(100, 130, 100)), pd.Series(np.linspace(130, 100, 100))
        self.assertGreater(scanner.rsi(up), 90); self.assertLess(scanner.rsi(dn), 10)
        self.assertEqual(scanner.rsi(pd.Series(np.full(50, 100.0))), 50.0)
        self.assertTrue(scanner.macd_bull(pd.Series(np.append(np.linspace(100, 90, 60), np.linspace(90, 93, 4)))))
        self.assertFalse(scanner.macd_bull(dn))

    def test_all_four_criteria_pass(self):
        r = scanner.evaluate({"G": rally()}).iloc[0]
        self.assertTrue(r.breakout and r.ema_cross and r.vol_ok and r.rsi_strong)
        self.assertLessEqual(r.pct_from_ema, scanner.MAX_EXT * 100)
        self.assertGreater(r.e_days, 0)

    def test_extended_stock_is_rejected(self):
        # vertical +18% run (the failure seen in production): no longer a candidate
        rng = np.random.default_rng(3)
        px = np.concatenate([np.linspace(120, 60, 260) + rng.normal(0, .8, 260), np.linspace(60, 95, 30) + rng.normal(0, .8, 30)])
        self.assertTrue(scanner.evaluate({"X": mk(px)}).empty)

    def test_missing_criteria(self):
        res = scanner.evaluate({"NOVOL": rally(spike=None), "DOWN": mk(np.linspace(120, 60, 290))}).set_index("symbol")
        self.assertFalse(res.loc["NOVOL", "vol_ok"]); self.assertNotIn("DOWN", res.index)
        hot = scanner.evaluate({"HOT": rally(noise=.3, top=88)})          # smooth run -> RSI overheated
        if len(hot):
            self.assertFalse(hot.iloc[0].rsi_strong and hot.iloc[0].rsi > scanner.RSI_MAX)

    def test_early_tier(self):
        scanner.fetch_info = lambda s: {}
        res = scanner.enrich(scanner.evaluate({"EARLY": rally(cut=7), "GOOD": rally()})).set_index("symbol")
        self.assertTrue(res.loc["EARLY", "early"] and not res.loc["EARLY", "ema_cross"])
        self.assertFalse(res.loc["GOOD", "early"])
        r = res.reset_index()
        self.assertEqual(scanner.early_list(r), ["EARLY"]); self.assertEqual(scanner.shortlist(r), ["GOOD"])

    def test_enrich_and_message(self):
        px = np.concatenate([np.full(250, 100.0), np.full(40, 96.0), [97, 99, 100, 100.5, 101, 101.5]])
        flat = np.full(300, 100.0)
        data = {"S1": mk(px), "S2": mk(np.append(flat[:-1], 101.0)), "S3": mk(np.append(flat[:-1], 101.5)),
                "S4": mk(np.append(flat[:-1], 99.0)), "S5": mk(np.append(flat[:-1], 100.5)),
                "S6": mk(np.append(flat[:-1], 100.2)), "S7": mk(np.append(flat[:-1], 100.3))}
        res = scanner.evaluate(data, {f"S{i}": "Nifty 50" for i in range(1, 7)})
        scanner.fetch_info = info
        res = scanner.enrich(res).set_index("symbol")
        self.assertTrue(res.loc["S1", "fund_ok"]); self.assertFalse(res.loc["S3", "fund_ok"]); self.assertIsNone(res.loc["S5", "fund_ok"])
        self.assertTrue(res.loc["S1", "sector_hot"]); self.assertTrue(res["score"].is_monotonic_decreasing)
        msg = scanner.build_message(res.reset_index(), "2026-11-12", [])
        self.assertNotIn("<", re.sub(r"</?(b|pre)>", "", msg))
        self.assertIn("Hot sectors: IT", msg)

    def test_shortlist_diff_and_state(self):
        res = pd.DataFrame({"symbol": ["A", "B", "M&M", "C"], "score": [4, 4, 4, 3], "rs": [90, 80, 75, 99]})
        picks = scanner.shortlist(res)
        self.assertEqual(picks, ["A", "B", "M&M"])
        self.assertEqual(scanner.shortlist(res.assign(score=3)), [])
        scanner.STATE = pathlib.Path(tempfile.mkdtemp()) / "s" / "shortlist.json"
        self.assertIsNone(scanner.load_baseline("2026-11-12", ["A", "X"]))
        self.assertEqual(scanner.load_baseline("2026-11-13", picks), ["A", "X"])
        self.assertEqual(scanner.load_baseline("2026-11-13", picks), ["A", "X"])      # same-day rerun keeps baseline
        msg = scanner.shortlist_message(picks, ["A", "X"], ["EARLY1", "B"])
        for part in ("New (2)", "Still on (1)", "Dropped (1): X", "Early · 2", "NSE:B,NSE:M_M,NSE:EARLY1", "symbol=NSE%3AM_M"):
            self.assertIn(part, msg)
        self.assertNotIn("<", re.sub(r"</?(b|a|code)( [^>]*)?>", "", msg))
        self.assertIn("first run", scanner.shortlist_message(picks, None))
        self.assertIn("none", scanner.shortlist_message([], ["A"]).split("\n")[1])

    def test_render_png(self):
        rng = np.random.default_rng(1)
        data = {f"S{i}": mk(100 * np.exp(np.cumsum(rng.normal(0, .01, 300)))) for i in range(1, 30)}
        scanner.fetch_info = lambda s: {"sector": "IT", "eg": .1, "de": 10}
        res = scanner.enrich(scanner.evaluate(data, {f"S{i}": "Nifty 50" for i in range(1, 15)}))
        order = [n for n, _ in scanner.SEGMENTS] + [scanner.OTHER]
        show = res.head(6)
        stats = {"breadth": .5, "nifty": None, "cand": len(res), "setups": 6, "early": 2}
        png = dashboard.render_all(show, scanner.spark(data, show["symbol"]), stats, "2026-11-12", order)
        self.assertTrue(len(png) == 1 and png[0][:4] == b"\x89PNG")
        self.assertEqual(dashboard.render_all(res.head(0), {}, stats, "2026-11-12", order)[0][:4], b"\x89PNG")
        self.assertTrue(res["rs"].between(1, 99).all())

    def test_empty(self):
        self.assertTrue(scanner.evaluate({}).empty)
        self.assertEqual(scanner.shortlist(pd.DataFrame()), []); self.assertEqual(scanner.early_list(pd.DataFrame()), [])


if __name__ == "__main__":
    unittest.main()
