import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np, pandas as pd
import engine


def fr(n=45, **kw):
    d = dict(close=100., open=99., high=101., low=99., ema200=90., ema50=95., slope200=.01, vgt20=True, age=50, a50200=50, brk10h=False)
    d.update(kw)
    f = pd.DataFrame({k: (list(v) if hasattr(v, "__len__") else [v] * n) for k, v in d.items()})
    f["dist"] = f["close"] / f["ema200"] - 1
    return f


class Lib(unittest.TestCase):
    def test_breakout(self):
        c = [95.] * 40 + [95, 95, 95, 95, 102.]
        f = fr(close=c, ema200=[100.] * 45, age=[-1] * 44 + [0])
        self.assertTrue(engine.pl_breakout(f).iloc[-1])
        f2 = fr(close=c[:-1] + [100.4], ema200=[100.] * 45, age=[-1] * 44 + [0])
        self.assertFalse(engine.pl_breakout(f2).iloc[-1])                                   # not decisive (<1%)
        self.assertFalse(engine.pl_breakout(fr(close=c, ema200=[100.] * 45, age=[-1] * 44 + [0], vgt20=False), vol=True).iloc[-1])
        self.assertFalse(engine.pl_breakout(fr(close=[105.] * 45, ema200=[100.] * 45, age=[50] * 45)).iloc[-1])   # was not below

    def test_consol_breakout(self):
        hi = [101.] * 44 + [106.]; lo = [99.] * 45; cl = [100.] * 44 + [105.]
        f = fr(close=cl, high=hi, low=lo, ema200=[90.] * 45, slope200=0.)
        self.assertTrue(engine.pl_consol_breakout(f).iloc[-1])
        self.assertFalse(engine.pl_consol_breakout(fr(close=[100.] * 45, high=[101.] * 45, low=[99.] * 45, ema200=[90.] * 45)).iloc[-1])   # no break
        self.assertFalse(engine.pl_consol_breakout(fr(close=cl, high=[110.] * 44 + [111.], low=[90.] * 45, ema200=[85.] * 45)).iloc[-1])   # range too wide

    def test_cross50(self):
        self.assertTrue(engine.pl_cross50(fr(a50200=[-1] * 44 + [1], ema50=98., ema200=95.)).iloc[-1])
        self.assertFalse(engine.pl_cross50(fr(a50200=[-1] * 45)).iloc[-1])

    def test_multi_test(self):
        low = [99.] * 45; low[30] = 90.5; low[44] = 90.4                                     # two touches of a 90 EMA
        f = fr(close=[100.] * 30 + [91.] + [100.] * 13 + [91.], open=[99.] * 44 + [90.8], low=low)
        f.loc[:, "close"] = [100.] * 30 + [91.] + [100.] * 13 + [91.]
        self.assertTrue(engine.pl_multi_test(f).iloc[-1])
        self.assertFalse(engine.pl_multi_test(fr(low=[99.] * 44 + [90.4], close=[100.] * 44 + [91.], open=[99.] * 44 + [90.8])).iloc[-1])   # first test only

    def test_vcp(self):
        hi, lo = [], []
        for k, (h, l) in enumerate([(112, 88)] * 10 + [(106, 94)] * 10 + [(102.5, 97.5)] * 10 + [(101, 99)] * 14 + [(104, 100)]):
            hi.append(h); lo.append(l)
        f = fr(high=hi, low=lo, close=[100.] * 44 + [103.5], ema200=[80.] * 45, brk10h=[False] * 44 + [True])
        self.assertTrue(engine.pl_vcp(f).iloc[-1])
        self.assertFalse(engine.pl_vcp(fr(high=[112.] * 45, low=[88.] * 45, close=[100.] * 45, ema200=[80.] * 45, brk10h=True)).iloc[-1])   # no contraction

    def test_higher_low_reversal(self):
        xp, fp = [0, 10, 22, 32, 38, 39], [110, 89, 100, 92, 99, 103]
        c = np.interp(np.arange(40), xp, fp)
        f = pd.DataFrame({"close": c, "high": c + 1, "low": c - 1, "ema200": 92.}, index=range(40))
        self.assertTrue(engine.pl_hl_reversal(f).iloc[-1])
        g = f.copy(); g.loc[39, ["close", "high"]] = [100., 101.]
        self.assertFalse(engine.pl_hl_reversal(g).iloc[-1])                                  # no break of swing high
        h = f.copy(); h.loc[32, "low"] = 85.                                                 # lower low, not higher
        self.assertFalse(engine.pl_hl_reversal(h).iloc[-1])


if __name__ == "__main__":
    unittest.main()
