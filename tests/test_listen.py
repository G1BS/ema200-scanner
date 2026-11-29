import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import listen

CHAT = "401131007"


class T(unittest.TestCase):
    def setUp(self):
        listen.CHAT = CHAT
        self.said, self.calls, self.runs = [], [], []
        listen.say = self.said.append
        self.tg_calls = []
        listen.tg = lambda method, **params: self.tg_calls.append((method, params)) or {}
        listen.last_runs = lambda: self.runs
        listen.gh = lambda path, method="GET", body=None: (self.calls.append((path, method, body)) or (204, {}))

    def upd(self, i, text, chat=CHAT):
        return {"update_id": i, "message": {"chat": {"id": int(chat)}, "text": text}}

    def test_scan_dispatches_once_and_acks_highest(self):
        last = listen.handle([self.upd(5, "/scan"), self.upd(6, "scan"), self.upd(7, "/scan@MyBot")])
        self.assertEqual(last, 7); self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.calls[0][:2], ("actions/workflows/scan.yml/dispatches", "POST")); self.assertIn("started", self.said[0])

    def test_stranger_is_ignored(self):
        listen.handle([self.upd(1, "/scan", chat="999")])
        self.assertEqual(self.calls, []); self.assertEqual(self.said, [])

    def test_no_double_scan_while_running(self):
        self.runs = [{"status": "in_progress", "conclusion": None, "created_at": "2026-11-17T04:00:00Z", "event": "workflow_dispatch"}]
        listen.handle([self.upd(1, "/scan")])
        self.assertEqual(self.calls, []); self.assertIn("already running", self.said[0])

    def test_status_and_help(self):
        self.runs = [{"status": "completed", "conclusion": "success", "created_at": "2026-11-17T11:30:00Z", "event": "schedule"}]
        listen.handle([self.upd(1, "/status"), self.upd(2, "hello")])
        self.assertIn("success", self.said[0]); self.assertIn("17:00 IST", self.said[0]); self.assertIn("/scan", self.said[1])

    def test_dispatch_failure_reported(self):
        listen.gh = lambda *a, **k: (403, {})
        listen.handle([self.upd(1, "/scan")])
        self.assertIn("403", self.said[0])

    def test_trade_callback_dispatches_and_acknowledges(self):
        update = {"update_id": 9, "callback_query": {"id": "cb-1", "from": {"id": int(CHAT)},
                   "message": {"chat": {"id": int(CHAT)}}, "data": "trade|2026-11-20|ABC|take"}}
        listen.handle([update])
        self.assertEqual(self.calls[0][:2], ("actions/workflows/trade.yml/dispatches", "POST"))
        self.assertEqual(self.calls[0][2]["inputs"]["record_id"], "2026-11-20|ABC")
        self.assertEqual(self.tg_calls[0][0], "answerCallbackQuery")

    def test_trades_command_requests_stats(self):
        listen.handle([self.upd(1, "/trades")])
        self.assertEqual(self.calls[0][:2], ("actions/workflows/trade.yml/dispatches", "POST"))
        self.assertIn("requested", self.said[0])

    def test_empty(self):
        self.assertIsNone(listen.handle([]))


if __name__ == "__main__":
    unittest.main()
