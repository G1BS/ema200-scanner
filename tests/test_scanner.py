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

    def test_segments_and_message(self):
        flat = np.full(300, 100.0)
        data = {f"S{i}": mk(np.append(flat[:-1], 100 + i * 0.5)) for i in range(1, 9)}
        seg = {f"S{i}": "Nifty 50" for i in range(1, 7)}   # S7, S8 -> Others
        res = scanner.evaluate(data, seg)
        msg = scanner.build_message(res, "2026-11-12", [])
        self.assertIn("Nifty 50</b> (6)", msg)
        self.assertIn("Others</b> (2)", msg)
        self.assertEqual(msg.count("S1 "), 1)
        self.assertNotIn("S6 ", msg)          # 6th of 6 is cut by top-5
        self.assertIn("S1", msg.split("Nifty 50")[1].split("Others")[0].split("S2")[0])  # closest first
        self.assertIn("unavailable", scanner.build_message(res, "d", ["Midcap 150"]))

    def test_empty(self):
        self.assertTrue(scanner.evaluate({}).empty)

if __name__ == "__main__":
    unittest.main()
