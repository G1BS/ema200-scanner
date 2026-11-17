"""Telegram command listener (stdlib only, runs a few seconds). Send the bot /scan to run the scan now; /status; /help.
Only messages from TELEGRAM_CHAT_ID are obeyed. Polls getUpdates, acts, then acknowledges."""
import datetime as dt, json, os, sys, urllib.request

TOK, CHAT = os.getenv("TELEGRAM_TOKEN", ""), str(os.getenv("TELEGRAM_CHAT_ID", ""))
GH, REPO = os.getenv("GITHUB_TOKEN", ""), os.getenv("GITHUB_REPOSITORY", "")
HELP = "Commands:\n/scan - run the scan now (alert arrives in ~3 min)\n/status - last scan result\n/help - this message"
SCAN = {"/scan", "scan", "/run", "run"}


def _call(req):
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            body = r.read()
            return r.status, (json.loads(body) if body else {})
    except urllib.error.HTTPError as e:                      # e.url would leak the bot token: report the code only
        return e.code, {}


def tg(method, **params):
    req = urllib.request.Request(f"https://api.telegram.org/bot{TOK}/{method}", data=json.dumps(params).encode(),
                                 headers={"Content-Type": "application/json"})
    return _call(req)[1]


def gh(path, method="GET", body=None):
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO}/{path}", method=method,
                                 data=json.dumps(body).encode() if body else None,
                                 headers={"Authorization": f"Bearer {GH}", "Accept": "application/vnd.github+json", "User-Agent": "radar-listener"})
    return _call(req)


def say(text):
    tg("sendMessage", chat_id=CHAT, text=text)


def last_runs():
    code, d = gh("actions/workflows/scan.yml/runs?per_page=5")
    return d.get("workflow_runs", []) if code == 200 else []


def ist(iso):
    return (dt.datetime.fromisoformat(iso.replace("Z", "+00:00")) + dt.timedelta(hours=5, minutes=30)).strftime("%a %d %b %H:%M IST")


def start_scan():
    runs = last_runs()
    if any(r["status"] in ("queued", "in_progress") for r in runs):
        say("⏳ A scan is already running. The alert will arrive shortly.")
        return
    code, _ = gh("actions/workflows/scan.yml/dispatches", "POST", {"ref": "main"})
    say("🔎 Scan started. Alert in ~3 minutes." if code == 204 else f"⚠️ Could not start the scan (GitHub error {code}).")


def status():
    runs = last_runs()
    if not runs:
        say("No scan runs found yet.")
        return
    r = runs[0]
    state = r["conclusion"] or r["status"]
    say(f"Last scan: {state} · {ist(r['created_at'])} ({r['event']}).\nAutomatic scan: Mon-Fri 17:00 IST.")


def handle(updates):
    """Returns highest update_id handled. Scan requests in one batch collapse into one scan."""
    scan = False
    for u in updates:
        m = u.get("message") or {}
        if str(m.get("chat", {}).get("id")) != CHAT:         # ignore everyone but the owner
            continue
        t = (m.get("text") or "").strip().lower().split("@")[0].split(" ")[0]
        if t in SCAN:
            scan = True
        elif t == "/status":
            status()
        else:
            say(HELP)
    if scan:
        start_scan()
    return max((u["update_id"] for u in updates), default=None)


def main():
    if not (TOK and CHAT and GH and REPO):
        print("missing configuration"); return 1
    ups = tg("getUpdates", timeout=0, allowed_updates=["message"]).get("result", [])
    if ups:
        last = handle(ups)
        tg("getUpdates", offset=last + 1, timeout=0)         # acknowledge so they are not processed twice
    print(f"processed {len(ups)} update(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
