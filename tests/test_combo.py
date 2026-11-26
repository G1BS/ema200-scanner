import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import engine, combo_study as C


def synth(n=500, seed=1):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(.0005, .015, n))); idx = pd.bdate_range("2021-01-01", periods=n)
    d = pd.DataFrame({"Open": c * .998, "High": c * 1.01, "Low": c * .99, "Close": c, "Volume": rng.integers(1e5, 1e6, n) * 1.0}, index=idx)
    return d, pd.Series(100 * np.exp(np.cumsum(rng.normal(.0004, .01, n))), index=idx)


class Combo(unittest.TestCase):
    def test_score_bounds_and_parts(self):
        d, ix = synth()
        f = engine.features(d); e100 = d["Close"].ewm(span=100, adjust=False).mean()
        P = C.score_parts(d, f, e100, ix)
        self.assertTrue(((P["score"] >= 0) & (P["score"] <= 100)).all())
        self.assertEqual(set(np.unique(P["reg"])) <= {0, 1, 2}, True)

    def test_no_lookahead(self):
        d, ix = synth()
        e = lambda x: x["Close"].ewm(span=100, adjust=False).mean()
        a = C.score_parts(d, engine.features(d), e(d), ix)["score"]
        d2, ix2 = d.iloc[:400], ix.iloc[:400]
        b = C.score_parts(d2, engine.features(d2), e(d2), ix2)["score"]
        self.assertTrue(np.allclose(a[:400][~np.isnan(a[:400])], b[~np.isnan(b)]))

    def test_stack_pullback(self):
        f = pd.DataFrame(dict(ema21=[110.], ema50=[105.], ema200=[95.], low=[109.], close=[113.], phigh=[112.]))
        self.assertTrue(C.stack_pullback(f, pd.Series([100.])).iloc[0])
        self.assertFalse(C.stack_pullback(f, pd.Series([90.])).iloc[0])       # 100 EMA below 200 EMA: stack broken


if __name__ == "__main__":
    unittest.main()
