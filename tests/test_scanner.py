import re, sys, unittest, tempfile, pathlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import engine, scanner, dashboard

N = 420
IDX = pd.bdate_range(end="2026-11-12", periods=N)


def zone_stock(top=112, bdrift=-.02, base_n=70, rally=(.015, .015, .015), volm=5.0, vol=3e5, seed=3, noise=.004, scale=1.0, extra=()):
    """INDGN-style: long decline, flat base where 21/50/200 EMAs tangle, then a volume-backed break up through the stack."""
    rng = np.random.default_rng(seed)
    nA = N - base_n - len(rally) - len(extra)
    A = np.linspace(top, 100, nA) * (1 + rng.normal(0, .006, nA))
    B = 100 * (1 + bdrift * np.linspace(0, 1, base_n) + .012 * np.sin(np.linspace(0, 8, base_n)) + rng.normal(0, noise, base_n))
    c = [B[-1]]
    for r in list(rally) + list(extra):
        c.append(c[-1] * (1 + r))
    px = np.concatenate([A, B, c[1:]]) * scale
    v = np.full(len(px), vol); v[-(len(rally) + len(extra)):] = vol * volm
    return pd.DataFrame({"Open": px, "High": px * 1.006, "Low": px * .994, "Close": px, "Volume": v}, index=IDX[-len(px):])


def universe(n_noise=80, **extra):
    rng = np.random.default_rng(7)
    data = {}
    for i in range(n_noise):
        c = 100 * np.exp(np.cumsum(rng.normal(0, .015, N)))
        data[f"N{i}"] = pd.DataFrame({"Open": c, "High": c * 1.004, "Low": c * .996, "Close": c, "Volume": np.full(N, 2e5)}, index=IDX)
    data.update(extra)
    return data


def last(d):
    f = engine.features(d)
    return f, f.iloc[-1]


class T(unittest.TestCase):
    def test_pattern_fires_like_indgn(self):
        f, r = last(zone_stock())
        self.assertTrue(engine.zone_prod(f.tail(1)).iloc[0])
        self.assertTrue(-3 <= r.dist * 100 <= 12 and 0 <= r.astack <= 5 and r.vol3 >= 1.5 and r.slope200 >= engine.ZP["slope"])

    def test_pattern_rejections(self):
        for name, d in {"no volume": zone_stock(volm=1.0), "extended +25%": zone_stock(extra=(.02,) * 8),
                        "falling 200EMA (CUPID-type)": zone_stock(top=160), "below the stack": zone_stock(rally=(.003, .003, .003), volm=5)}.items():
            f, _ = last(d)
            self.assertFalse(engine.zone_prod(f.tail(1)).iloc[0], name)

    def test_scan_picks_it_and_levels(self):
        data = universe(INDGN=zone_stock(), BIG=zone_stock(extra=(.02,) * 8), CHEAP=zone_stock(scale=.1, vol=3e6), THIN=zone_stock(vol=300))
        zn, st = scanner.scan(data, {"INDGN": "Midcap 150"})
        self.assertIn("INDGN", zn["symbol"].tolist())
        self.assertTrue({"BIG", "CHEAP", "THIN"}.isdisjoint(zn["symbol"]))          # extended, penny, illiquid
        r = zn.set_index("symbol").loc["INDGN"]
        self.assertEqual(r.segment, "Midcap 150"); self.assertLess(r.stop, r.close)
        self.assertTrue(1.0 <= r.risk <= scanner.MAX_RISK * 100 + .1 and r.vol >= 1.5 and 50 <= r.rsi <= 72)
        self.assertTrue(0 <= st["breadth"] <= 1 and st["scanned"] >= 70 and st["n_zone"] == len(zn))

    def test_order_freshest_first(self):
        data = universe(OLD=zone_stock(rally=(.015, .015, .015), extra=(.004, .004, .004)), FRESH=zone_stock())
        zn, _ = scanner.scan(data)
        ages = zn["age"].tolist()
        self.assertEqual(ages, sorted(ages))

    def test_downtrend_not_flagged(self):
        px = np.linspace(200, 60, N)
        d = pd.DataFrame({"Open": px, "High": px * 1.004, "Low": px * .996, "Close": px, "Volume": np.full(N, 3e5)}, index=IDX)
        zn, _ = scanner.scan(universe(DOWN=d))
        self.assertNotIn("DOWN", zn["symbol"].tolist())

    def test_enrich(self):
        scanner.fetch_info = lambda s: {"A": {"sector": "IT", "eg": .2, "de": 30}, "B": {"sector": "IT", "eg": .2, "de": 400},
                                        "C": {"sector": "Financial Services", "eg": .1, "de": 900}, "D": {}}[s]
        df = scanner.enrich(pd.DataFrame({"symbol": list("ABCD")})).set_index("symbol")
        self.assertTrue(df.loc["A", "fund_ok"]); self.assertFalse(df.loc["B", "fund_ok"])
        self.assertTrue(df.loc["C", "fund_ok"]); self.assertIsNone(df.loc["D", "fund_ok"])
        self.assertTrue(scanner.enrich(pd.DataFrame()).empty)

    def test_state_and_alert(self):
        scanner.STATE = pathlib.Path(tempfile.mkdtemp()) / "s" / "shortlist.json"
        self.assertEqual(scanner.load_baseline("2026-11-12", {"zn": ["A", "X"]}), {"zn": None})
        self.assertEqual(scanner.load_baseline("2026-11-13", {"zn": ["A", "M&M"]}), {"zn": ["A", "X"]})
        base = scanner.load_baseline("2026-11-13", {"zn": ["A", "M&M"]})              # same-day rerun keeps baseline
        self.assertEqual(base["zn"], ["A", "X"])
        zn = pd.DataFrame({"symbol": ["A", "M&M"], "dist": [1.6, 0.4], "age": [2, 0], "vol": [2.5, 5.7], "rsi": [60, 55], "stop": [95., 190.], "risk": [5., 5.]})
        msg = scanner.build_alert(zn, base, total=7)
        for part in ("zone breaks · 7", "Dropped: X", "NSE:M_M", "symbol=NSE%3AM_M", "day 0", "day 2", "+1.6% vs 200EMA"):
            self.assertIn(part, msg)
        self.assertEqual(msg.count("🆕"), 1); self.assertEqual(msg.count("✅"), 1)
        self.assertNotIn("<", re.sub(r"</?(b|a|i|code)( [^>]*)?>", "", msg)); self.assertLess(len(msg), 4000)
        self.assertIn("none today", scanner.build_alert(pd.DataFrame(columns=scanner.COLS), {"zn": None}))

    def test_render_png(self):
        data = universe(INDGN=zone_stock(), B2=zone_stock(seed=4))
        zn, st = scanner.scan(data)
        scanner.fetch_info = lambda s: {"sector": "IT", "eg": .1, "de": 10}
        zn = scanner.enrich(zn); st["nifty"] = .03
        png = dashboard.render_all(zn, scanner.spark(data, zn["symbol"]), st)
        self.assertTrue(len(png) == 1 and png[0][:4] == b"\x89PNG")
        empty = dashboard.render_all(pd.DataFrame(columns=scanner.COLS), {}, {"n_zone": 0})
        self.assertEqual(empty[0][:4], b"\x89PNG")

    def test_empty_and_helpers(self):
        zn, st = scanner.scan({})
        self.assertTrue(zn.empty and st == {} and "symbol" in zn.columns)
        self.assertEqual(engine._age(np.array([False, True, False, False])).tolist(), [9999, -1, 0, 1])
        rs, _ = engine.rs_panel(pd.DataFrame({"a": np.linspace(50, 100, N), "b": np.linspace(100, 50, N)}, index=IDX))
        self.assertGreater(rs["a"].iloc[-1], rs["b"].iloc[-1])


if __name__ == "__main__":
    unittest.main()
