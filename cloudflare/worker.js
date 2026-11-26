// Cloudflare Worker: instant Telegram /scan (webhook -> GitHub Actions workflow_dispatch). Free tier is enough.
// Secrets/vars to set in Cloudflare: GH_TOKEN (fine-grained PAT, only this repo, Actions = read/write), WEBHOOK_SECRET (any long random string),
// TELEGRAM_CHAT_ID (your chat id), GH_REPO (G1BS/ema200-scanner). The bot token is NOT needed: replies go back in the webhook response.
const HELP = "Commands:\n/scan - run the scan now (alert arrives in ~3 min)\n/status - last scan result\n/help - this message";
const SCAN = new Set(["/scan", "scan", "/run", "run"]);

const gh = (env, path, method = "GET", body) =>
  fetch(`https://api.github.com/repos/${env.GH_REPO}/${path}`, {
    method, body: body ? JSON.stringify(body) : undefined,
    headers: { Authorization: `Bearer ${env.GH_TOKEN}`, Accept: "application/vnd.github+json", "User-Agent": "radar-worker" },
  });

const ist = (iso) => new Date(new Date(iso).getTime() + 330 * 60000).toUTCString().slice(0, 22) + " IST";

async function runs(env) {
  const r = await gh(env, "actions/workflows/scan.yml/runs?per_page=5");
  return r.ok ? (await r.json()).workflow_runs || [] : [];
}

export async function reply(text, chat) { return Response.json({ method: "sendMessage", chat_id: chat, text }); }

export async function handle(u, env) {
  const m = u.message || {};
  const chat = m.chat?.id;
  if (String(chat) !== String(env.TELEGRAM_CHAT_ID)) return new Response("ok");           // obey only the owner
  const t = (m.text || "").trim().toLowerCase().split("@")[0].split(" ")[0];
  if (SCAN.has(t)) {
    const busy = (await runs(env)).some((r) => r.status === "in_progress" || (r.status === "queued" && Date.now() - Date.parse(r.created_at) < 10 * 60000));
    if (busy) return reply("⏳ A scan is already running. The alert will arrive shortly.", chat);
    const r = await gh(env, "actions/workflows/scan.yml/dispatches", "POST", { ref: "main" });
    return reply(r.status === 204 ? "🔎 Scan started. Alert in ~3 minutes." : `⚠️ Could not start the scan (GitHub error ${r.status}).`, chat);
  }
  if (t === "/status") {
    const r = (await runs(env))[0];
    return reply(r ? `Last scan: ${r.conclusion || r.status} · ${ist(r.created_at)} (${r.event}).` : "No scan runs found yet.", chat);
  }
  return reply(HELP, chat);
}

export default {
  async fetch(req, env) {
    if (req.method !== "POST") return new Response("ok");
    if (req.headers.get("X-Telegram-Bot-Api-Secret-Token") !== env.WEBHOOK_SECRET) return new Response("forbidden", { status: 403 });
    try { return await handle(await req.json(), env); } catch (e) { return new Response("ok"); }   // never make Telegram retry-loop
  },
};
