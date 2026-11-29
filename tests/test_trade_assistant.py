import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import trade_assistant as ta


def row(**updates):
    return {"symbol": "ABC", "company": "ABC Limited", "setup": "Cross", "grade": "A", "score": 81,
            "close": 100, "entry_lo": 99, "entry_hi": 101, "stop": 95, "t1": 111, "t2": 119,
            "rr_res": 99, **updates}


class TradeAssistantTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "trades.json"

    def tearDown(self):
        self.tmp.cleanup()

    def test_recommendations_use_existing_grade_and_levels(self):
        self.assertEqual(ta.recommend(row())[0], "take")
        self.assertEqual(ta.recommend(row(close=98))[0], "wait")
        self.assertEqual(ta.recommend(row(grade="B"))[0], "wait")
        self.assertEqual(ta.recommend(row(grade="C"))[0], "reject")
        self.assertEqual(ta.recommend(row(close=102))[0], "expired")
        self.assertEqual(ta.recommend(row(close=95))[0], "expired")

    def test_sizing_obeys_risk_budget_and_capital(self):
        r = ta._new_record(row(), "2026-11-20", "2026-11-20T17:00:00+05:30", 1000, 2000)
        self.assertEqual(r["proposed"]["quantity"], 20)
        self.assertEqual(r["proposed"]["investment"], 2000)
        self.assertEqual(r["proposed"]["max_loss"], 100)
        self.assertIn("TAKE THE TRADE", ta.card_text(r))

    def test_repeated_scans_deduplicate_and_track_skipped_outcome(self):
        bars = {"ABC": {"date": "2026-11-20", "close": 100, "high": 101, "low": 99}}
        state, notices = ta.update_from_scan([row()], bars, "2026-11-20", 1000, 100000, self.path,
                                             "2026-11-20T17:00:00+05:30")
        record_id = "2026-11-20|ABC"
        self.assertEqual(notices, [record_id])
        ta.mark_notified(record_id, self.path)
        _, notices = ta.update_from_scan([row()], bars, "2026-11-20", 1000, 100000, self.path,
                                         "2026-11-20T17:01:00+05:30")
        self.assertEqual(notices, [])
        self.assertTrue(ta.decide(record_id, "skipped", self.path, "2026-11-20T17:05:00+05:30")[0])
        bars["ABC"] = {"date": "2026-11-23", "close": 112, "high": 113, "low": 108}
        state, _ = ta.update_from_scan([], bars, "2026-11-23", path=self.path, timestamp="2026-11-23T17:00:00+05:30")
        rec = state["records"][record_id]
        self.assertEqual(rec["status"], "target")
        self.assertEqual(rec["outcome"]["result"], "target")
        self.assertIn("Skipped reaching T1: 1", ta.stats_text(self.path))

    def test_conservative_stop_when_both_daily_levels_touch(self):
        record = ta._new_record(row(), "2026-11-20", "2026-11-20T17:00:00+05:30", 1000, 100000)
        ta.save_state({"records": {record["record_id"]: record}}, self.path)
        ta.decide(record["record_id"], "accepted", self.path, "2026-11-20T17:05:00+05:30")
        record = ta.load_state(self.path)["records"][record["record_id"]]
        snap = {"date": "2026-11-23", "low": 94, "high": 112, "close": 100}
        self.assertTrue(ta._update_outcome(record, snap))
        self.assertEqual(record["outcome"]["result"], "stop")
        self.assertTrue(record["outcome"]["both_levels_touched"])

    def test_do_not_trade_cannot_be_accepted(self):
        state, _ = ta.update_from_scan([row(grade="C")], {}, "2026-11-20", path=self.path)
        ok, message = ta.decide("2026-11-20|ABC", "accepted", self.path)
        self.assertFalse(ok)
        self.assertIn("cannot be accepted", message)


if __name__ == "__main__":
    unittest.main()
