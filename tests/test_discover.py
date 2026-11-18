import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import discover


def synth(n=70000, seed=3, plant=0.012, n_dates=700):
    rng = np.random.default_rng(seed)
    di = rng.integers(0, n_dates, n)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    P = pd.DataFrame({f"f{i}": rng.normal(size=n).astype("float32") for i in range(14)})
    P["f9"] = (rng.random(n) < .3).astype("float32")
    P["mkt_breadth"] = (0.5 + 0.2 * np.sin(di / 40)).astype("float32")
    P["di"], P["date"] = di, dates[di]
    P["symbol"], P["industry"] = rng.integers(0, 300, n).astype(str), rng.integers(0, 8, n).astype(str)
    eff = plant * ((P["f0"] >= 1.0) & (P["f3"] <= -0.5))
    y = rng.normal(0, .07, n) + rng.normal(0, .02, n_dates)[di] + eff
    P["y10"] = y - pd.Series(y).groupby(di).transform("mean")                 # excess vs same-day average
    P["y20"] = P["y10"] * 1.2 + rng.normal(0, .03, n)
    P["k_x"] = (rng.random(n) < .05).astype("float32")
    return P.reset_index(drop=True)


class T(unittest.TestCase):
    def test_finds_planted_pattern_and_rejects_noise(self):
        res, atoms, _ = discover.discover(synth(), placebos=2)
        feats = [{a[0] for a in r["atoms"]} for r in res["rules"]]
        self.assertTrue(any({"f0", "f3"} <= f and r["dir"] == 1 for f, r in zip(feats, res["rules"])), [r["text"] for r in res["rules"]])
        for r in res["rules"]:                                               # every survivor must involve the planted features
            self.assertTrue({"f0", "f3"} & {a[0] for a in r["atoms"]}, r["text"])
        self.assertTrue(all(p["test"] <= 1 for p in res["placebo"]), res["placebo"])        # luck detector stays quiet
        best = res["rules"][0]
        self.assertGreater(best["x10"], .004); self.assertGreater(best["score"], 40); self.assertEqual(len(res["rules"]) <= 30, True)

    def test_nan_targets_do_not_poison_mining(self):
        P = synth()
        P.loc[P.sample(40, random_state=1).index, "y10"] = np.nan          # real data has a few missing targets
        res, _, _ = discover.discover(P, placebos=0)
        self.assertGreater(res["funnel"]["cand"], 0); self.assertGreaterEqual(len(res["rules"]), 1)

    def test_no_pattern_no_rules(self):
        res, _, _ = discover.discover(synth(plant=0.0, seed=5), placebos=1)
        self.assertLessEqual(len(res["rules"]), 1)

    def test_bh_and_stats(self):
        self.assertEqual(discover.bh([.001, .2, .9], .1).tolist(), [True, False, False])
        y = np.r_[np.full(50, .02), np.zeros(50)]
        n, mu, t = discover.cl_stats(np.r_[np.ones(50, bool), np.zeros(50, bool)], y, np.arange(100) // 10)
        self.assertEqual((n, round(mu, 3)), (50, 0.02))
        self.assertAlmostEqual(discover.pval(0, 1), .5)


if __name__ == "__main__":
    unittest.main()


def ohlcv(n=700, seed=0):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0.0003, .016, n)))
    o = c * (1 + rng.normal(0, .004, n))
    return pd.DataFrame({"Open": o, "High": np.maximum(o, c) * 1.008, "Low": np.minimum(o, c) * .992, "Close": c,
                         "Volume": rng.integers(1e5, 3e6, n).astype(float)}, index=pd.bdate_range(end="2026-11-12", periods=n))


class Leak(unittest.TestCase):
    def test_features_are_causal(self):
        d = ohlcv()
        full = discover.stock_feats(d)
        for k in (400, 520, 650):
            part = discover.stock_feats(d.iloc[:k]).iloc[-1]
            both = pd.concat([part, full.iloc[k - 1]], axis=1).astype(float)
            bad = [c for c, (a, b) in both.iterrows() if not (np.isnan(a) and np.isnan(b)) and not np.isclose(a, b, rtol=1e-6, atol=1e-9)]
            self.assertEqual(bad, [], f"look-ahead in {bad} at bar {k}")

    def test_build_panel_and_live(self):
        data = {f"S{i}": ohlcv(seed=i) for i in range(40)}
        ind = {f"S{i}": f"Ind{i % 4}" for i in range(40)}
        nifty = ohlcv(seed=99)["Close"]
        P = discover.build(data, nifty, ind)
        self.assertTrue({"y10", "y20", "di", "symbol", "rs", "peer_gap20", "ind_breadth", "k_cross"} <= set(P.columns))
        self.assertTrue(P["y10"].notna().all() and P["y10"].abs().max() <= .4 and len(P) > 3000)
        self.assertLess(abs(P.groupby("di")["y10"].mean()).max(), .15)                    # excess returns are ~mean-zero per date
        L = discover.build(data, nifty, ind, live=True)
        self.assertTrue(len(L) <= 40 and "y10" not in L.columns and L["date"].nunique() == 1)

    def test_live_roundtrip(self):
        import tempfile, os
        os.environ["STATE_DIR"] = tempfile.mkdtemp()
        P = synth()
        res, atoms, models = discover.discover(P, placebos=0)
        discover.save(res, models)
        r2, m2 = discover.load()
        self.assertEqual(len(r2["rules"]), len(res["rules"]))
        mk = discover.rule_mask(P, r2["rules"][0])
        self.assertTrue(mk.sum() > 100 and P.loc[mk, "y10"].mean() > .003)               # stored rule reproduces on fresh rows
        html = discover.report_html(res, "2026-11-17")
        self.assertIn("confirmed on the untouched test", html); self.assertLess(len(html), 4000)
        empty = dict(res, rules=[])
        self.assertIn("No pattern survived", discover.report_html(empty))
