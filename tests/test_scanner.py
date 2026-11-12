import sys, unittest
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
        self.assertEqual(res["score"].iloc[0], res["score"].max())   # ranked by score
        self.assertGreater(res.loc["S2", "score"], res.loc["S3", "score"])  # S3 fails fundamentals
        self.assertTrue(res["score"].is_monotonic_decreasing)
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
        pngs = dashboard.render_all(res, scanner.spark(data, res, order), {"breadth": .5, "nifty": None}, "2026-11-12", 5, order)
        self.assertEqual(len(pngs), 1)
        m = scanner.copy_lists(res)
        self.assertTrue(m and all(x.count("<code>") == 1 and len(x) < 4000 for x in m))
        self.assertEqual(scanner.copy_lists(res.assign(symbol="M&M", score=5).head(1))[0].count("NSE:M_M"), 1)
        self.assertTrue(all(p[:4] == b"\x89PNG" for p in pngs))
        self.assertTrue(res["rs"].between(1, 99).all())

    def test_empty(self):
        self.assertTrue(scanner.evaluate({}).empty)

if __name__ == "__main__":
    unittest.main()
