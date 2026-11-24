import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import engine, bullish_study as bs


def frame(**kw):
    base = dict(close=100., open=99., low=100.5, high=102., phigh=101., ema21=95., ema50=90., ema200=100., slope200=.02, brk10h=True, vgt20=True)
    base.update(kw)
    return pd.DataFrame([base])


class NewSetups(unittest.TestCase):
    def test_bounce(self):
        self.assertTrue(engine.n_bounce(frame(close=101., open=100.2, low=100.4)).iloc[0])
        self.assertFalse(engine.n_bounce(frame(close=101., open=100.2, low=105.)).iloc[0])          # low not within 1%
        self.assertFalse(engine.n_bounce(frame(close=101., open=100.2, low=100.4, slope200=-.01)).iloc[0])  # 200 EMA falling
        self.assertFalse(engine.n_bounce(frame(close=100.2, open=101., low=100.4)).iloc[0])         # bearish candle

    def test_trend(self):
        f = frame(ema21=110., ema50=105., ema200=100., low=109.5, close=113., phigh=112.)
        self.assertTrue(engine.n_trend(f).iloc[0])
        self.assertFalse(engine.n_trend(frame(ema21=110., ema50=105., ema200=100., low=109.5, close=111., phigh=112.)).iloc[0])   # no recovery above prev high
        self.assertFalse(engine.n_trend(frame(ema21=100., ema50=105., ema200=100., low=109.5, close=113., phigh=112.)).iloc[0])   # stack broken

    def test_stack_breakout(self):
        f = frame(close=120., ema21=110., ema50=105., ema200=100., slope200=0.)
        self.assertTrue(engine.n_stack_brk(f).iloc[0])
        self.assertFalse(engine.n_stack_brk(frame(close=120., ema21=110., ema50=105., ema200=100., slope200=-.02)).iloc[0])
        self.assertFalse(engine.n_stack_brk(frame(close=120., ema21=110., ema50=125., ema200=100.)).iloc[0])

    def test_features_no_lookahead(self):
        rng = np.random.default_rng(0); n = 400
        c = 100 * np.exp(np.cumsum(rng.normal(.0005, .02, n))); idx = pd.bdate_range("2020-01-01", periods=n)
        d = pd.DataFrame({"Open": c * .998, "High": c * 1.01, "Low": c * .99, "Close": c, "Volume": rng.integers(1e5, 1e6, n) * 1.0}, index=idx)
        a, b = engine.features(d), engine.features(d.iloc[:300])
        for col in ("brk10h", "vgt20", "phigh", "low"):
            self.assertTrue((a[col].iloc[:300].fillna(-1).to_numpy() == b[col].fillna(-1).to_numpy()).all(), col)

    def test_entry_trigger(self):
        O = np.array([10, 10, 10.2, 10.1, 11.]); H = np.array([10.5, 10.4, 10.6, 10.3, 11.5])
        self.assertEqual(bs.entry_for(0, O, H, True), (2, 10.5))        # break on bar 2, fills at signal high
        self.assertEqual(bs.entry_for(0, O, H, False), (1, 10.))        # existing: next open
        self.assertIsNone(bs.entry_for(3, O, H, True) if False else bs.entry_for(1, np.array([10, 10, 10, 10.]), np.array([10.5, 10.4, 10.4, 10.4]), True))   # never breaks high


if __name__ == "__main__":
    unittest.main()
