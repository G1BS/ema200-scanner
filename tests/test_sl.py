import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import sl_study as S


class Sim(unittest.TestCase):
    def arr(self, n=8):
        O = np.full(n, 100.); L = np.full(n, 99.); C = np.full(n, 100.); rm = np.full(n, 99.)
        return O, L, C, rm

    def test_fixed_stop_touch(self):
        O, L, C, rm = self.arr(); L[3] = 94.
        self.assertEqual(S.sim_stop(1, O, L, C, rm, 95., False), (3, 95., False))

    def test_gap_down_exits_at_open(self):
        O, L, C, rm = self.arr(); O[3] = 90.; L[3] = 89.
        self.assertEqual(S.sim_stop(1, O, L, C, rm, 95., False), (3, 90., False))

    def test_never_hit_is_open(self):
        O, L, C, rm = self.arr()
        self.assertEqual(S.sim_stop(1, O, L, C, rm, 95., False), (7, 100., True))

    def test_trailing_ratchets_up_never_down(self):
        O, L, C, rm = self.arr(); rm[:] = 96.; rm[2] = 98.; L[5] = 97.5               # trail goes to 98, does not fall back to 96, then 97.5 low hits it
        self.assertEqual(S.sim_stop(1, O, L, C, rm, 95., True), (5, 98., False))
        self.assertEqual(S.sim_stop(1, O, L, C, rm, 95., False)[2], True)              # fixed stop of 95 is not hit

    def test_losing_streak(self):
        import pandas as pd
        g = pd.DataFrame({"exit": pd.date_range("2024-01-01", periods=6), "ret": [.1, -.1, -.1, .1, -.1, -.1]})
        self.assertEqual(S.maxloss(g), 2)


if __name__ == "__main__":
    unittest.main()
