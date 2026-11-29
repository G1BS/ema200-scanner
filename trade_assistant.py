"""Trade-decision cards and paper tracking for existing scanner shortlists.

This module consumes scanner output only. It does not calculate indicators or
change which symbols the scanner selects.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")
LABELS = {
    "take": "🟢 TAKE THE TRADE",
    "wait": "🟡 WAIT FOR ENTRY",
    "reject": "🔴 DO NOT TRADE",
    "expired": "⚫ SETUP EXPIRED",
}


def state_file() -> Path:
    return Path(os.getenv("STATE_DIR", "state")) / "trades.json"


def now_ist() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def _num(row, key, default=None):
    value = row.get(key, default)
    try:
        value = float(value)
        return value if math.isfinite(value) else default
    except (TypeError, ValueError):
        return default


def _grade(row) -> str:
    return str(row.get("grade", "C")).upper()


def recommend(row: dict) -> tuple[str, str]:
    """Use the scanner's existing grade, close, and proposed levels."""
    grade = _grade(row)
    close, lo, hi, stop = (_num(row, k) for k in ("close", "entry_lo", "entry_hi", "stop"))
    if grade == "C":
        return "reject", "The scanner marks this as grade C/watch-only; this setup has no proven edge in the current scanner classification."
    if close is None or lo is None or hi is None or stop is None:
        return "reject", "The scanner result is missing a price or risk level, so the proposed trade cannot be sized safely."
    if close <= stop:
        return "expired", "The current price is at or below the scanner's proposed stop."
    if close > hi:
        return "expired", "The current price is above the scanner's entry zone; the original entry is no longer available without chasing."
    if grade == "B":
        return "wait", "This is a scanner grade B proven setup, kept on the watch list below the scanner's existing A-grade score threshold."
    if close < lo:
        return "wait", "The setup qualifies, but the current price has not reached the proposed entry zone."
    return "take", "YOUR SETUP QUALIFIES. TAKE THE TRADE ACCORDING TO YOUR STRATEGY. The live scanner marked this grade A and the current price is inside its proposed entry zone. Follow the proposed stop and position size."


def _levels(row: dict, risk_cash: float, capital: float) -> dict:
    lo, hi, stop = (_num(row, k, 0.0) for k in ("entry_lo", "entry_hi", "stop"))
    t1, t2 = (_num(row, k, 0.0) for k in ("t1", "t2"))
    mid = (lo + hi) / 2
    risk_per_share = max(mid - stop, 0.0)
    qty_risk = math.floor(risk_cash / risk_per_share) if risk_per_share > 0 and risk_cash > 0 else 0
    qty_cap = math.floor(capital / mid) if mid > 0 and capital > 0 else 0
    qty = max(0, min(qty_risk, qty_cap))
    investment = round(qty * mid, 2)
    max_loss = round(qty * risk_per_share, 2)
    resistance_rr = _num(row, "rr_res", 99.0)
    rr_t1 = max(0.0, (t1 - mid) / risk_per_share) if risk_per_share else 0.0
    rr_room = max(0.0, min(rr_t1, resistance_rr))
    return {
        "entry_lo": lo, "entry_hi": hi, "entry_ref": mid, "stop": stop,
        "t1": t1, "t2": t2, "risk_per_share": risk_per_share,
        "quantity": qty, "investment": investment, "max_loss": max_loss,
        "rr_t1": rr_t1, "rr_room": rr_room,
    }


def card_text(record: dict) -> str:
    p = record["proposed"]
    rec = record.get("current_recommendation", record["recommendation"])
    rr = p.get("rr_t1", 0)
    return (
        f"{record.get('company') or record['symbol']} ({record['symbol']})\n"
        f"{LABELS[rec]}\n"
        f"Reason: {record.get('reason', '')}\n\n"
        f"Current price: ₹{record.get('current_price', 0):,.2f}\n"
        f"Suggested entry: ₹{p['entry_lo']:,.2f}–₹{p['entry_hi']:,.2f}\n"
        f"Stop loss: ₹{p['stop']:,.2f}\n"
        f"Targets: ₹{p['t1']:,.2f} (T1) / ₹{p['t2']:,.2f} (T2)\n"
        f"Risk/reward to T1: 1:{rr:.2f}"
        + (f" (nearest resistance room 1:{p['rr_room']:.2f})" if p.get("rr_room", rr) < rr else "") + "\n"
        f"Suggested quantity: {p['quantity']} shares\n"
        f"Investment required: ₹{p['investment']:,.2f}\n"
        f"Maximum potential loss at suggested entry: ₹{p['max_loss']:,.2f}\n"
        f"Setup: {record['setup']} · grade {record['grade']} · score {record.get('score', 0):g}\n"
        f"Shortlisted: {record['shortlisted_at']}"
    )


def load_state(path: Path | None = None) -> dict:
    path = path or state_file()
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(state, dict) and isinstance(state.get("records"), dict):
            return state
    except (OSError, ValueError):
        pass
    return {"records": {}}


def save_state(state: dict, path: Path | None = None) -> None:
    path = path or state_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _snapshot(bar: dict, day: str) -> dict:
    return {"date": day, **{k: _num(bar, k) for k in ("close", "high", "low")}}


def _new_record(row: dict, day: str, timestamp: str, risk_cash: float, capital: float) -> dict:
    recommendation, reason = recommend(row)
    proposed = _levels(row, risk_cash, capital)
    record_id = f"{day}|{row['symbol']}"
    bar = {"close": _num(row, "close", 0), "high": _num(row, "high", _num(row, "close", 0)), "low": _num(row, "low", _num(row, "close", 0))}
    return {
        "record_id": record_id,
        "symbol": str(row["symbol"]), "company": str(row.get("company") or ""),
        "setup": str(row.get("setup", "")), "grade": _grade(row), "score": _num(row, "score", 0),
        "shortlisted_at": timestamp, "shortlist_date": day,
        "recommendation": recommendation, "current_recommendation": recommendation,
        "reason": reason, "recommendation_history": [{"at": timestamp, "recommendation": recommendation, "reason": reason}],
        "proposed": proposed, "decision": None, "decision_at": None,
        "actual_entry": None, "execution_at": None,
        "status": "expired" if recommendation == "expired" else "watch" if recommendation == "reject" else "pending",
        "expiry_reason": reason if recommendation == "expired" else None,
        "outcome": None, "price_history": [_snapshot(bar, day)],
        "current_price": bar["close"], "last_notified_recommendation": None,
    }


def _bar_for(bars: dict, symbol: str) -> dict | None:
    value = bars.get(symbol)
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    # Scanner passes an OHLC DataFrame for each NSE symbol.
    if len(value) == 0:
        return None
    row = value.iloc[-1]
    return {"close": row.get("Close"), "high": row.get("High"), "low": row.get("Low"), "date": value.index[-1]}


def _append_price(record: dict, bar: dict | None, day: str) -> bool:
    if not bar:
        return False
    date_value = bar.get("date", day)
    if hasattr(date_value, "date"):
        date_value = date_value.date()
    bar_day = str(date_value)[:10]
    if bar_day <= record["price_history"][-1]["date"]:
        return False
    snap = _snapshot(bar, bar_day)
    record["price_history"].append(snap)
    record["current_price"] = snap.get("close") or record.get("current_price")
    return True


def _update_outcome(record: dict, snap: dict) -> bool:
    if record.get("decision") not in ("accepted", "skipped") or record.get("outcome"):
        return False
    p = record["proposed"]
    low, high = snap.get("low"), snap.get("high")
    if low is None or high is None:
        return False
    hit_stop, hit_target = low <= p["stop"], high >= p["t1"]
    if not (hit_stop or hit_target):
        return False
    # If daily OHLC touches both levels, count the stop first (conservative ordering).
    outcome = "stop" if hit_stop else "target"
    entry = record.get("actual_entry") if record["decision"] == "accepted" else None
    entry = _num({"entry": entry}, "entry") or p["entry_ref"]
    pnl_per_share = p["stop"] - entry if outcome == "stop" else p["t1"] - entry
    r_value = pnl_per_share / max(entry - p["stop"], p.get("risk_per_share", 0), 1e-9)
    qty = p["quantity"]
    record["outcome"] = {"result": outcome, "date": snap["date"], "entry_used": entry,
                         "pnl": round(pnl_per_share * qty, 2), "r": round(r_value, 3),
                         "both_levels_touched": bool(hit_stop and hit_target)}
    record["status"] = outcome
    return True


def update_from_scan(rows, bars: dict, asof, risk_cash: float | None = None, capital: float | None = None,
                     path: Path | None = None, timestamp: str | None = None) -> tuple[dict, list[str]]:
    """Create/update one active setup episode per symbol and track daily OHLC."""
    day = str(asof)[:10]
    timestamp = timestamp or now_ist()
    risk_cash = float(os.getenv("TRADE_RISK_INR", "1000")) if risk_cash is None else float(risk_cash)
    capital = float(os.getenv("TRADE_CAPITAL_INR", "100000")) if capital is None else float(capital)
    state = load_state(path)
    records = state["records"]
    row_map = {str(row["symbol"]): dict(row) for row in rows}
    notifications = []

    for rec in list(records.values()):
        if rec.get("status") in ("target", "stop", "expired"):
            continue
        snap_added = rec.get("status") in ("pending", "active") and _append_price(rec, _bar_for(bars, rec["symbol"]), day)
        if snap_added:
            _update_outcome(rec, rec["price_history"][-1])
            if rec.get("status") == "pending" and rec["price_history"][-1].get("low") is not None \
                    and rec["price_history"][-1]["low"] <= rec["proposed"]["stop"]:
                rec["status"] = "expired"
                rec["current_recommendation"] = "expired"
                rec["reason"] = "The proposed stop was touched before a TAKE TRADE or SKIP TRADE decision."
                rec["expiry_reason"] = rec["reason"]
                rec["recommendation_history"].append({"at": timestamp, "recommendation": "expired", "reason": rec["reason"]})
        row = row_map.get(rec["symbol"])
        if rec.get("decision") is None and rec.get("status") in ("pending", "watch"):
            if row is None:
                rec["status"] = "expired"
                rec["current_recommendation"] = "expired"
                rec["reason"] = "The stock is no longer present in the scanner's current shortlist."
                rec["expiry_reason"] = rec["reason"]
                rec["recommendation_history"].append({"at": timestamp, "recommendation": "expired", "reason": rec["reason"]})
            else:
                new_rec, new_reason = recommend(row)
                if new_rec != rec.get("current_recommendation"):
                    rec["current_recommendation"] = new_rec
                    rec["reason"] = new_reason
                    rec["recommendation_history"].append({"at": timestamp, "recommendation": new_rec, "reason": new_reason})
                rec["grade"] = _grade(row)
                rec["score"] = _num(row, "score", rec.get("score", 0))
                rec["company"] = str(row.get("company") or rec.get("company") or "")
                if new_rec == "expired":
                    rec["status"] = "expired"
                    rec["expiry_reason"] = new_reason
        # A matching row can upgrade a new episode's recommendation only before a decision.

    for symbol, row in row_map.items():
        current = [r for r in records.values() if r["symbol"] == symbol and r.get("setup") == str(row.get("setup", ""))
                   and r.get("status") in ("pending", "watch", "active")]
        same_day_id = f"{day}|{symbol}"
        rec = records.get(same_day_id)
        if rec is None and current:
            rec = max(current, key=lambda r: r.get("shortlisted_at", ""))
        if rec is None:
            expired_today = [r for r in records.values() if r["symbol"] == symbol and r.get("setup") == str(row.get("setup", ""))
                             and r.get("status") == "expired" and r.get("price_history")
                             and r["price_history"][-1].get("date") == day]
            if expired_today:
                rec = max(expired_today, key=lambda r: r.get("shortlisted_at", ""))
        if rec is None:
            rec = _new_record(row, day, timestamp, risk_cash, capital)
            records[rec["record_id"]] = rec
        else:
            if rec.get("decision") is None and rec.get("status") != "expired":
                recommendation, reason = recommend(row)
                if recommendation != rec.get("current_recommendation"):
                    rec["current_recommendation"] = recommendation
                    rec["reason"] = reason
                    rec["recommendation_history"].append({"at": timestamp, "recommendation": recommendation, "reason": reason})
                rec["grade"] = _grade(row)
                rec["score"] = _num(row, "score", rec.get("score", 0))
                rec["company"] = str(row.get("company") or rec.get("company") or "")
                if recommendation == "expired":
                    rec["status"] = "expired"
                    rec["expiry_reason"] = reason
            # Keep initial entry/SL/target immutable; later closes remain in the price history.
        rec["current_price"] = _num(row, "close", rec.get("current_price", 0))
        if rec.get("last_notified_recommendation") != rec.get("current_recommendation"):
            notifications.append(rec["record_id"])

    notifications = list(dict.fromkeys(rid for rid, rec in records.items()
                                        if rec.get("last_notified_recommendation") != rec.get("current_recommendation")))
    state["updated_at"] = timestamp
    save_state(state, path)
    return state, notifications


def mark_notified(record_id: str, path: Path | None = None) -> None:
    state = load_state(path)
    if record_id in state["records"]:
        rec = state["records"][record_id]
        rec["last_notified_recommendation"] = rec.get("current_recommendation")
        save_state(state, path)


def decide(record_id: str, decision: str, path: Path | None = None, timestamp: str | None = None) -> tuple[bool, str]:
    state = load_state(path)
    rec = state["records"].get(record_id)
    if rec is None:
        return False, "That setup record was not found. Run /trades for current tracking statistics."
    if decision == "accepted" and rec.get("current_recommendation") in ("reject", "expired"):
        return False, "This setup is marked DO NOT TRADE or EXPIRED; it cannot be accepted."
    if decision not in ("accepted", "skipped"):
        return False, "Unknown decision."
    if rec.get("status") != "pending" or rec.get("decision") is not None:
        return False, f"No decision recorded: this setup is already {rec.get('status', 'closed')}."
    rec["decision"] = decision
    rec["decision_at"] = timestamp or now_ist()
    rec["status"] = "active"
    save_state(state, path)
    label = "accepted" if decision == "accepted" else "skipped; hypothetical tracking started"
    return True, f"{rec['symbol']}: decision recorded as {label}. No broker order was placed."


def set_actual_entry(symbol: str, price: float, path: Path | None = None, timestamp: str | None = None) -> tuple[bool, str]:
    state = load_state(path)
    options = [r for r in state["records"].values() if r["symbol"] == symbol and r.get("decision") == "accepted"
               and r.get("status") == "active"]
    if not options:
        return False, f"No active accepted setup for {symbol}. Press TAKE TRADE first."
    rec = max(options, key=lambda r: r.get("decision_at", ""))
    rec["actual_entry"] = float(price)
    rec["execution_at"] = timestamp or now_ist()
    save_state(state, path)
    return True, f"Actual entry ₹{price:,.2f} recorded for {symbol}."


def details(record_id: str, path: Path | None = None) -> str:
    rec = load_state(path)["records"].get(record_id)
    if rec is None:
        return "Setup record not found."
    return card_text(rec) + f"\nDecision: {rec.get('decision') or 'pending'} · tracking: {rec.get('status')}"


def stats_text(path: Path | None = None) -> str:
    records = list(load_state(path)["records"].values())
    qualified = [r for r in records if r.get("grade") in ("A", "B")]
    accepted = [r for r in records if r.get("decision") == "accepted"]
    skipped = [r for r in records if r.get("decision") == "skipped"]
    skipped_target = sum(r.get("outcome", {}).get("result") == "target" for r in skipped)
    skipped_stop = sum(r.get("outcome", {}).get("result") == "stop" for r in skipped)

    def perf(items):
        values = []
        for r in items:
            if r.get("outcome"):
                values.append(float(r["outcome"].get("r", 0)))
            elif r.get("status") == "active":
                entry = r.get("actual_entry") if r.get("decision") == "accepted" else None
                entry = _num({"entry": entry}, "entry") or r["proposed"]["entry_ref"]
                current = _num({"price": r.get("current_price")}, "price", entry)
                values.append((current - entry) / max(entry - r["proposed"]["stop"], r["proposed"].get("risk_per_share", 0), 1e-9))
        return f"{sum(values):+.2f}R total / {sum(values)/len(values):+.2f}R average" if values else "not yet available"

    return (
        "📊 TRADE DECISION TRACKER\n"
        f"Qualifying A/B setups: {len(qualified)}\n"
        f"Accepted: {len(accepted)} · {perf(accepted)}\n"
        f"Skipped: {len(skipped)} · {perf(skipped)}\n"
        f"Skipped reaching T1: {skipped_target}\n"
        f"Skipped hitting stop: {skipped_stop}\n"
        f"Expired before a decision: {sum(r.get('status') == 'expired' for r in qualified)}\n"
        "Accepted decisions are not broker executions. Add a fill with /entry SYMBOL PRICE. "
        "Skipped setups are tracked hypothetically from the original proposed entry, stop, and T1."
    )


def process_action(action: str, record_id: str = "", decision: str = "", symbol: str = "", price: str = "") -> str:
    if action == "stats":
        return stats_text()
    if action == "details":
        return details(record_id)
    if action in ("take", "skip"):
        ok, message = decide(record_id, "accepted" if action == "take" else "skipped")
        return message
    if action == "entry":
        try:
            value = float(price)
            if value <= 0 or not math.isfinite(value):
                raise ValueError
        except ValueError:
            return "Entry price must be a positive number."
        _, message = set_actual_entry(symbol.upper(), value)
        return message
    return "Unsupported trade action."


def telegram_send(text: str) -> bool:
    from urllib.error import HTTPError, URLError
    from urllib.request import Request, urlopen
    token, chat = os.getenv("TELEGRAM_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat:
        print(text)
        return False
    try:
        request = Request(f"https://api.telegram.org/bot{token}/sendMessage",
                          data=json.dumps({"chat_id": chat, "text": text[:4000], "disable_web_page_preview": True}).encode(),
                          headers={"Content-Type": "application/json"})
        with urlopen(request, timeout=20) as response:
            return 200 <= response.status < 300
    except (HTTPError, URLError, TimeoutError):
        return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("action")
    parser.add_argument("--record-id", default="")
    parser.add_argument("--decision", default="")
    parser.add_argument("--symbol", default="")
    parser.add_argument("--price", default="")
    args = parser.parse_args(argv)
    text = process_action(args.action, args.record_id, args.decision, args.symbol, args.price)
    return 0 if telegram_send(text) else 1


if __name__ == "__main__":
    sys.exit(main())
