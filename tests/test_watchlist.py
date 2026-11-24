import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import engine


def fr(n=12, **kw):
    d = dict(close=[100.] * n, open=[99.] * n, low=[99.5] * n, ema200=[100.] * n, slope200=[0.] * n, vgt20=[True] * n, age=[10] * n)
    d.update({k: (v if isinstance(v, list) else [v] * n) for k, v in kw.items()})
    f = pd.DataFrame(d); f["dist"] = f["close"] / f["ema200"] - 1
    return f


class Watch(unittest.TestCase):
    def test_approach(self):
        c = [110, 109, 108, 107, 106, 105, 104, 103.5, 103, 102.5, 102.5, 102.5]
        f = fr(close=c)
        self.assertTrue(engine.w_approach(f).iloc[-1])
        self.assertFalse(engine.w_approach(fr(close=c, slope200=-.03)).iloc[-1])           # 200 EMA falling
        self.assertFalse(engine.w_approach(fr(close=[102.5, 102.5, 102.5, 103, 103.5, 104, 105, 106, 107, 108, 109, 110])).iloc[-1])   # moving away
        self.assertFalse(engine.w_approach(fr(close=[99] * 12)).iloc[-1])                  # below the EMA

    def test_hover(self):
        self.assertTrue(engine.w_hover(fr(close=[100.4, 99.6, 100.2, 99.8, 100.5, 99.5, 100.3, 99.7, 100.1, 99.9, 100.2, 100.0])).iloc[-1])
        self.assertFalse(engine.w_hover(fr(close=[100, 105, 100, 106, 100, 107, 100, 108, 100, 105, 100, 106.])).iloc[-1])
        self.assertFalse(engine.w_hover(fr(close=[100.]*11 + [103.])).iloc[-1])             # today outside +/-1%

    def test_bounce(self):
        self.assertTrue(engine.w_bounce(fr(close=101., open=100.2, low=100.4)).iloc[-1])
        self.assertFalse(engine.w_bounce(fr(close=100.2, open=101., low=100.4)).iloc[-1])   # bearish
        self.assertFalse(engine.w_bounce(fr(close=99.5, open=98.8, low=98.5)).iloc[-1])     # closes below
        self.assertFalse(engine.w_bounce(fr(close=101., open=100.2, low=100.4, vgt20=False), vol=True).iloc[-1])
        self.assertTrue(engine.w_bounce(fr(close=101., open=100.2, low=100.4, vgt20=False)).iloc[-1])   # volume is optional

    def test_reclaim(self):
        c = [98.] * 11 + [101.]
        age = [-1] * 11 + [0]
        self.assertTrue(engine.w_reclaim(fr(close=c, open=[98.] * 11 + [99.5], age=age)).iloc[-1])
        self.assertFalse(engine.w_reclaim(fr(close=c, open=[98.] * 11 + [102.], age=age)).iloc[-1])     # bearish candle
        self.assertFalse(engine.w_reclaim(fr(close=[101.] * 12, age=[5] * 12)).iloc[-1])                # was not below

    def test_retest(self):
        self.assertTrue(engine.w_retest(fr(close=101., open=100.3, low=100.2, age=20)).iloc[-1])
        self.assertFalse(engine.w_retest(fr(close=101., open=100.3, low=100.2, age=1)).iloc[-1])        # break too recent
        self.assertFalse(engine.w_retest(fr(close=101., open=100.3, low=104., age=20)).iloc[-1])        # no pullback to EMA
        self.assertFalse(engine.w_retest(fr(close=100.3, open=101., low=100.2, age=20)).iloc[-1])       # bearish


if __name__ == "__main__":
    unittest.main()
