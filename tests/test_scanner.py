import re, sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import scanner

def mk(prices, vol=1e6, end="2026-11-12"):
    idx = pd.bdate_range(end=end, periods=len(prices))
    return pd.DataFrame({"Close": prices, "Volume": vol}, index=idx)

class T(unittest.TestCase):
    def test_filter(self):
        flat = np.full(300, 100.0)
        near = np.append(flat[:-1], 103.0)     # +3% -> in
        far = np.append(flat[:-1], 112.0)      # +12% -> out
        short = np.full(100, 100.0)            # too little history
        penny = np.full(300, 5.0)
        stale = mk(flat, end="2026-10-01")
        data = {"NEAR": mk(near), "FAR": mk(far), "SHORT": mk(short),
                "PENNY": mk(penny), "STALE": stale}
        res = scanner.evaluate(data)
        self.assertEqual(res["symbol"].tolist(), ["NEAR"])
        self.assertTrue(abs(res.pct_from_ema[0]) <= 5)

    def _info(self, sym):
        return {"S1": {"sector": "IT", "eg": 0.2, "de": 10}, "S2": {"sector": "IT", "eg": 0.1, "de": 50},
                "S3": {"sector": "IT", "eg": 0.1, "de": 500}, "S4": {"sector": "Bank", "eg": 0.1, "de": 900},
                "S5": {"sector": "Pharma", "eg": None, "de": None}}.get(sym, {})

    def test_indicators(self):
        up = pd.Series(np.linspace(100, 130, 100))
        dn = pd.Series(np.linspace(130, 100, 100))
        self.assertGreater(scanner.rsi(up), 90)
        self.assertLess(scanner.rsi(dn), 10)
        self.assertEqual(scanner.rsi(pd.Series(np.full(50, 100.0))), 50.0)
        turn = pd.Series(np.append(np.linspace(100, 90, 60), np.linspace(90, 93, 4)))
        self.assertTrue(scanner.macd_bull(turn))
        self.assertFalse(scanner.macd_bull(dn))

    def test_breakout_enrich_message(self):
        px = np.concatenate([np.full(250, 100.0), np.full(40, 96.0), [97, 99, 100, 100.5, 101, 101.5]])
        flat = np.full(300, 100.0)
        data = {"S1": mk(px), "S2": mk(np.append(flat[:-1], 101.0)), "S3": mk(np.append(flat[:-1], 101.5)),
                "S4": mk(np.append(flat[:-1], 99.0)), "S5": mk(np.append(flat[:-1], 100.5)),
                "S6": mk(np.append(flat[:-1], 100.2)), "S7": mk(np.append(flat[:-1], 100.3))}
        seg = {f"S{i}": "Nifty 50" for i in range(1, 7)}
        res = scanner.evaluate(data, seg)
        self.assertTrue(res.set_index("symbol").loc["S1", "breakout"])
        self.assertFalse(res.set_index("symbol").loc["S2", "breakout"])
        scanner.fetch_info = self._info
        res = scanner.enrich(res).set_index("symbol")
        self.assertTrue(res.loc["S1", "fund_ok"])
        self.assertFalse(res.loc["S3", "fund_ok"])       # D/E 5.0x
        self.assertTrue(res.loc["S4", "fund_ok"] is not None)
        self.assertIsNone(res.loc["S5", "fund_ok"])      # unknown
        self.assertTrue(res.loc["S1", "sector_hot"])     # 3 bullish IT stocks
        self.assertFalse(res.loc["S4", "sector_hot"])
        self.assertTrue(res["score"].is_monotonic_decreasing)          # ranked by score
        self.assertTrue(res.loc["S1", "breakout"] and not res.loc["S2", "breakout"])
        msg = scanner.build_message(res.reset_index(), "2026-11-12", [])
        import re
        self.assertNotIn("<", re.sub(r"</?(b|pre)>", "", msg))   # Telegram HTML: no stray '<'
        self.assertNotRegex(re.sub(r"&(amp|lt|gt);", "", msg), r"&")
        self.assertIn("Hot sectors: IT", msg)
        self.assertIn("Nifty 50</b> (6)", msg)
        self.assertIn("Others</b> (1)", msg)

    def test_render_png(self):
        import dashboard
        rng = np.random.default_rng(1)
        data = {f"S{i}": mk(100 * np.exp(np.cumsum(rng.normal(0, .01, 300)))) for i in range(1, 30)}
        res = scanner.evaluate(data, {f"S{i}": "Nifty 50" for i in range(1, 15)})
        scanner.fetch_info = lambda s: {"sector": "IT", "eg": .1, "de": 10}
        res = scanner.enrich(res)
        order = [n for n, _ in scanner.SEGMENTS] + [scanner.OTHER]
        show = res.head(6)
        pngs = dashboard.render_all(show, scanner.spark(data, show["symbol"]), {"breadth": .5, "nifty": None, "cand": len(res), "setups": 6, "three": 2}, "2026-11-12", order)
        self.assertEqual(len(pngs), 1)
        self.assertTrue(dashboard.render_all(res.head(0), {}, {}, "2026-11-12", order)[0][:4] == b"\x89PNG")   # empty state
        picks, _ = scanner.shortlist(res)
        self.assertLessEqual(len(picks), scanner.PICK_MAX)
        self.assertTrue(all(p[:4] == b"\x89PNG" for p in pngs))
        self.assertTrue(res["rs"].between(1, 99).all())

    def test_shortlist_diff_and_state(self):
        import tempfile, pathlib, json
        res = pd.DataFrame({"symbol": ["A", "B", "M&M", "C"], "score": [4, 4, 4, 3], "rs": [90, 80, 75, 99],
                            "breakout": [True, True, True, True]})
        picks, wide = scanner.shortlist(res)
        self.assertEqual(picks, ["A", "B", "M&M"]); self.assertFalse(wide)       # C has only 3 of 4
        p2, w2 = scanner.shortlist(res.assign(score=3))
        self.assertTrue(w2 and p2 == ["C", "A", "B", "M&M"])                      # wide fallback, best RS first
        self.assertEqual(scanner.shortlist(res.assign(score=3, breakout=False))[0], [])   # price cross is mandatory
        scanner.STATE = pathlib.Path(tempfile.mkdtemp()) / "s" / "shortlist.json"
        self.assertIsNone(scanner.load_baseline("2026-11-12", ["A", "X"]))        # first run
        self.assertEqual(scanner.load_baseline("2026-11-13", picks), ["A", "X"])  # next day: yesterday's list
        self.assertEqual(scanner.load_baseline("2026-11-13", picks), ["A", "X"])  # same-day rerun keeps baseline
        msg = scanner.shortlist_message(picks, ["A", "X"], False)
        self.assertIn("New (2)", msg); self.assertIn("Still on (1)", msg); self.assertIn("Dropped (1): X", msg)
        self.assertIn("NSE:B,NSE:M_M", msg); self.assertIn("symbol=NSE%3AM_M", msg)
        self.assertNotIn("<", re.sub(r"</?(b|a|code)( [^>]*)?>", "", msg))
        self.assertIn("first run", scanner.shortlist_message(picks, None, False))
        self.assertIn("none", scanner.shortlist_message([], ["A"], False).split("\n")[1])

    def test_setup_criteria(self):
        rng = np.random.default_rng(3)
        px = np.concatenate([np.linspace(120, 60, 260) + rng.normal(0, .8, 260), np.linspace(60, 95, 30) + rng.normal(0, .8, 30)])
        vol = np.full(len(px), 1e6); vol[-22:-15] = 6e6
        good = mk(px); good["Volume"] = vol
        no_vol = mk(px)                                   # same chart, flat volume
        no_cross = mk(np.linspace(120, 60, 290))          # still in downtrend, far below EMA
        res = scanner.evaluate({"GOOD": good, "NOVOL": no_vol, "DOWN": no_cross}).set_index("symbol")
        g = res.loc["GOOD"]
        self.assertTrue(g.breakout and g.ema_cross and g.vol_ok and g.rsi_strong)
        self.assertFalse(res.loc["NOVOL", "vol_ok"])
        self.assertNotIn("DOWN", res.index)
        self.assertLessEqual(g.pct_from_ema, scanner.MAX_EXT * 100)
        res["fund_ok"] = None; res["sector"] = "IT"; res["sector_hot"] = False
        scanner.fetch_info = lambda s: {}
        full = scanner.enrich(scanner.evaluate({"GOOD": good, "NOVOL": no_vol})).set_index("symbol")
        self.assertEqual(full.loc["GOOD", "score"], 4)
        self.assertEqual(full.loc["NOVOL", "score"], 3)
        self.assertEqual(scanner.shortlist(full.reset_index())[0], ["GOOD"])

    def test_empty(self):
        self.assertTrue(scanner.evaluate({}).empty)

if __name__ == "__main__":
    unittest.main()
