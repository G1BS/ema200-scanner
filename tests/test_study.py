import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import study


class SimTests(unittest.TestCase):
    def arr(self):
        O = np.array([10, 10, 10, 10, 10, 10.], float); H = O + 1; L = O - 0.5; C = O.copy()
        return O, H, L, C

    def test_target_hit(self):
        O, H, L, C = self.arr(); H[2] = 13
        self.assertEqual(study.sim(0, O, H, L, C, C, np.ones(6), 9.0, "F2"), (12.0, 2))

    def test_stop_wins_tie(self):
        O, H, L, C = self.arr(); H[1] = 13; L[1] = 8.9
        self.assertEqual(study.sim(0, O, H, L, C, C, np.ones(6), 9.0, "F2")[0], 9.0)

    def test_gap_through_stop(self):
        O, H, L, C = self.arr(); O[2] = 8.0; L[2] = 7.5
        self.assertEqual(study.sim(0, O, H, L, C, C, np.ones(6), 9.0, "F2")[0], 8.0)

    def test_false_start(self):
        O, H, L, C = self.arr(); H[1] = 11.5
        self.assertEqual(study.false_start(0, O, H, L, 9.0), 0)
        L[1] = 8.9
        self.assertEqual(study.false_start(0, O, H, L, 9.0), 1)


if __name__ == "__main__":
    unittest.main()
