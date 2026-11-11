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

    def test_empty(self):
        self.assertTrue(scanner.evaluate({}).empty)

if __name__ == "__main__":
    unittest.main()
