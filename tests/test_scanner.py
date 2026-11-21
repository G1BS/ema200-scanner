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
    return pd.DataFrame({"Open": px, "High": px * 1.002, "Low": px * .994, "Close": px, "Volume": v}, index=IDX[-len(px):])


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
    def setUp(self):
        scanner.MIN_SCORE, scanner.WATCH_SCORE, scanner.MIN_MED_VALUE = 0, 0, 1e7
        scanner.PROVEN, scanner.UNPROVEN = dict(PROVEN0), dict(UNPROVEN0)

    def test_cross_setup_fires(self):
        f = engine.features(zone_stock()).tail(5)
        self.assertTrue(scanner.PROVEN["Cross"](f).iloc[-1])

    def test_near_200ema_constraint(self):
        data = universe(INDGN=zone_stock())
        self.assertIn("INDGN", scanner.scan(data)[0]["symbol"].tolist())
        old = scanner.NEAR_MAX
        scanner.NEAR_MAX = 0.001                                           # INDGN sits ~+1.6% above its 200 EMA
        try:
            self.assertNotIn("INDGN", scanner.scan(data)[0]["symbol"].tolist())
        finally:
            scanner.NEAR_MAX = old

    def test_early_crossing_catches_what_strict_misses(self):
        f = engine.features(zone_stock()).tail(5).copy()
        self.assertTrue(engine.s1_cross(f, guard=False).iloc[-1] and not engine.s1_early(f).iloc[-1])   # strict has priority
        g = f.copy(); g["a2150"] = 99; g["slope200"] = -.009                                              # CDSL/360ONE: 21 EMA not yet above 50, gently falling 200
        self.assertFalse(engine.s1_cross(g, guard=False).iloc[-1]); self.assertTrue(engine.s1_early(g).iloc[-1])
        g["vol3"] = 1.6; self.assertFalse(engine.s1_early(g).iloc[-1])                                    # needs 2x volume

    def test_liquidity_gate_uses_median_and_skips_locked(self):
        spiky = zone_stock(vol=1000); spiky.iloc[-9:-4, spiky.columns.get_loc("Volume")] = 4e6     # 5 spike days: average looks liquid, median does not
        tv = spiky["Close"] * spiky["Volume"]
        self.assertGreater(tv.tail(20).mean(), scanner.MIN_AVG_VALUE); self.assertLess(tv.tail(20).median(), scanner.MIN_MED_VALUE)
        locked = zone_stock(); locked["High"], locked["Low"] = locked["Close"], locked["Close"]    # no intraday range = pinned
        n = lambda **k: scanner.scan(universe(**k))[2]["scanned"]
        base = n()
        self.assertEqual(n(SPIKY=spiky, LOCKED=locked), base)                                       # both rejected by the liquidity gate
        self.assertEqual(n(OK=zone_stock()), base + 1)
        self.assertGreater(scanner.scan(universe(OK=zone_stock()))[0].set_index("symbol").loc["OK", "liq"], 0)

    def test_rejections(self):
        for name, d in {"no volume": zone_stock(volm=1.0), "extended": zone_stock(extra=(.02,) * 8),
                        "falling 200EMA": zone_stock(top=160), "below the stack": zone_stock(rally=(.003,) * 3)}.items():
            self.assertFalse(scanner.PROVEN["Cross"](engine.features(d).tail(5)).iloc[-1], name)

    def test_scan_best_levels(self):
        data = universe(INDGN=zone_stock(), BIG=zone_stock(extra=(.02,) * 8), CHEAP=zone_stock(scale=.1, vol=3e6), THIN=zone_stock(vol=300))
        best, watch, st = scanner.scan(data, {"INDGN": "Midcap 150"})
        self.assertIn("INDGN", best["symbol"].tolist()); self.assertTrue({"BIG", "CHEAP", "THIN"}.isdisjoint(best["symbol"]))
        r = best.set_index("symbol").loc["INDGN"]
        self.assertEqual((r.setup, r.segment), ("Cross", "Midcap 150")); self.assertTrue(0 <= r.score <= 100)
        self.assertTrue(r.stop < r.entry_lo <= r.entry_hi < r.t1 < r.t2 and 1 <= r.risk <= scanner.MAX_RISK * 100 + .1 and r.rr_res >= 1)
        self.assertAlmostEqual(r.t1 - (r.entry_lo + r.entry_hi) / 2, 2 * ((r.entry_lo + r.entry_hi) / 2 - r.stop), delta=.05)
        self.assertTrue(0 <= st["breadth"] <= 1 and st["n_best"] == len(best))
        f = st["funnel"]
        self.assertTrue(f["match"] >= f["near"] >= f["room"] >= f["A"] >= 1 and f["scanned"] == st["scanned"])
        self.assertIn("Funnel:", scanner.build_alert(best, None, {"best": None}, funnel=f))

    def test_b_grade_fills_empty_days(self):
        data = universe(A=zone_stock())
        scanner.MIN_SCORE = 101                                            # nothing reaches A-grade
        best, watch, _ = scanner.scan(data)
        self.assertTrue(best.empty and "B" in set(watch["grade"]) and (watch["grade"] == "B").sum() <= scanner.B_CAP)

    def test_score_gate_and_ranking(self):
        data = universe(A=zone_stock(), B=zone_stock(seed=4, scale=2))
        scanner.MIN_SCORE = 101
        self.assertTrue(scanner.scan(data)[0].empty)
        scanner.MIN_SCORE = 0
        best = scanner.scan(data)[0]
        self.assertEqual(best["score"].tolist(), sorted(best["score"], reverse=True))

    def test_unproven_goes_to_watch_only(self):
        scanner.PROVEN = {}
        scanner.UNPROVEN = {"Retest": lambda f: pd.Series(True, index=f.index)}
        best, watch, _ = scanner.scan(universe(n_noise=10))
        self.assertTrue(best.empty and len(watch) > 0 and set(watch["setup"]) == {"Retest"})

    def test_levels(self):
        x = pd.Series({"close": 100., "atrp": .02, "low10": 97., "ema200": 98., "res40": 104.})
        lv = scanner.levels(x, "Breakout")
        self.assertAlmostEqual(lv["entry_lo"], 100); self.assertAlmostEqual(lv["entry_hi"], 101)
        self.assertAlmostEqual(lv["stop"], 100.5 - 2 * 2, delta=.01)            # 2 ATR below mid beats the 10d-low stop
        self.assertAlmostEqual(lv["rr_res"], (104 - 100.5) / (100.5 - lv["stop"]), places=3)
        self.assertEqual(scanner.levels(pd.concat([x, pd.Series({"res40": 90.})]).groupby(level=0).last(), "Breakout")["rr_res"], 99.0)    # open sky above
        ap = scanner.levels(x, "Approach")
        self.assertAlmostEqual(ap["entry_lo"], 98 * 1.002)

    def test_delivery(self):
        class R:
            status_code = 200
            text = "SYMBOL, SERIES, DELIV_PER\nABC, EQ, 60.5\nXYZ, EQ, -\nABC, BE, 10\n"
        class S:
            headers = {}
            def get(self, *a, **k): return R()
        orig = scanner.requests.Session
        scanner.requests.Session = S
        try:
            d = scanner.delivery(["ABC", "XYZ"])
            self.assertEqual(d["ABC"], (60.5, 60.5)); self.assertNotIn("XYZ", d)
            S.get = lambda self, *a, **k: (_ for _ in ()).throw(RuntimeError("blocked"))
            self.assertEqual(scanner.delivery(["ABC"]), {})
        finally:
            scanner.requests.Session = orig

    def test_enrich(self):
        scanner.fetch_info = lambda s: {"A": {"sector": "IT", "eg": .2, "de": 30}, "B": {"sector": "IT", "eg": .2, "de": 400},
                                        "C": {"sector": "Financial Services", "eg": .1, "de": 900}, "D": {}}[s]
        df = scanner.enrich(pd.DataFrame({"symbol": list("ABCD")})).set_index("symbol")
        self.assertTrue(df.loc["A", "fund_ok"]); self.assertFalse(df.loc["B", "fund_ok"])
        self.assertTrue(df.loc["C", "fund_ok"]); self.assertIsNone(df.loc["D", "fund_ok"])

    def _frame(self, rows):
        base = {"setup": "Cross", "grade": "A", "dist": 1.6, "score": 80., "entry_lo": 100., "entry_hi": 101., "stop": 95., "risk": 5., "t1": 110., "t2": 118., "rr_res": 99., "note": "RSI 60", "segment": "Mid"}
        return pd.DataFrame([{**base, **r} for r in rows])

    def test_state_and_alert(self):
        scanner.STATE = pathlib.Path(tempfile.mkdtemp()) / "s" / "shortlist.json"
        self.assertEqual(scanner.load_baseline("2026-11-12", {"best": ["A", "X"]}), {"best": None})
        self.assertEqual(scanner.load_baseline("2026-11-13", {"best": ["A", "M&M"]}), {"best": ["A", "X"]})
        base = scanner.load_baseline("2026-11-13", {"best": ["A", "M&M"]})
        zone = self._frame([{"symbol": "A"}, {"symbol": "M&M", "rr_res": 1.4, "t1": 1500.4}, {"symbol": "W", "setup": "Retest", "grade": "C", "score": 52.}])
        msg = scanner.build_alert(zone, None, base)
        for part in ("200 EMA zone · 3 stocks</b> · 2 A-grade", "Dropped: X", "NSE:M_M,NSE:W", "symbol=NSE%3AM_M", "caps at 1.4R", "Crossing", "Bounce", "grade C", "+1.6% vs 200EMA", "T1 1,500"):
            self.assertIn(part, msg)
        self.assertEqual(msg.count("🆕"), 2)
        self.assertNotIn("<", re.sub(r"</?(b|a|i|code)( [^>]*)?>", "", msg)); self.assertLess(len(msg), 4000)
        self.assertIn("none today", scanner.build_alert(pd.DataFrame(columns=scanner.COLS), None, {"best": None}))

    def test_render_png(self):
        data = universe(INDGN=zone_stock(), B2=zone_stock(seed=4))
        best, watch, st = scanner.scan(data)
        scanner.fetch_info = lambda s: {"sector": "IT", "eg": .1, "de": 10}
        best = scanner.enrich(best); st["nifty"] = .03
        syms = list(best["symbol"])
        png = dashboard.render_all(best, pd.DataFrame(columns=scanner.COLS), scanner.spark(data, syms), st)
        self.assertTrue(len(png) == 1 and png[0][:4] == b"\x89PNG")
        w = self._frame([{"symbol": syms[0], "setup": "Retest", "grade": "C"}])
        self.assertEqual(dashboard.render_all(w, pd.DataFrame(columns=scanner.COLS), scanner.spark(data, syms), {"n_best": 1, "n_a": 0})[0][:4], b"\x89PNG")

    def test_empty_and_helpers(self):
        b, w, st = scanner.scan({})
        self.assertTrue(b.empty and w.empty and st == {} and "symbol" in b.columns)
        self.assertEqual(engine._age(np.array([False, True, False, False])).tolist(), [9999, -1, 0, 1])
        f = engine.features(zone_stock()); f["rs"] = 50.0
        q = engine.quality(engine.add_ctx(f, None, None))
        self.assertTrue(((q >= 0) & (q <= 100)).all())


PROVEN0, UNPROVEN0 = dict(scanner.PROVEN), dict(scanner.UNPROVEN)

if __name__ == "__main__":
    unittest.main()
