"""Render the 200-EMA radar as ONE phone-friendly PNG: market pulse + two-column stock cards."""
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

W, DPI = 6.0, 180
BG, CARD, TXT, MUTED, DIM = "#0f1419", "#19212b", "#e8eef4", "#8794a3", "#2c3743"
UP, DOWN, WARN, BLUE, PURPLE = "#2ecc71", "#ef5350", "#f5b041", "#4aa3ff", "#b07cff"
PILLS = [("C", "breakout", BLUE, "price crossed 200"), ("E", "ema_cross", PURPLE, "21 EMA crossed 200"),
         ("V", "vol_ok", UP, "volume 2x+"), ("R", "rsi_strong", WARN, "RSI 60+")]
CARD_W, GAP, MARGIN = 2.8, 0.1, 0.15


def rs_color(v):
    return UP if v >= 80 else "#8bc34a" if v >= 60 else WARN if v >= 40 else DOWN


def _box(ax, x, y, w, h, fc=CARD, r=0.07):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec="none"))


def _pulse(ax, res, stats, asof, y):
    ax.text(0.2, y + 0.28, "200 EMA Radar", size=15, weight="bold", color=TXT, va="center")
    ax.text(W - 0.2, y + 0.22, f"NSE · {asof}", size=7.5, color=MUTED, va="center", ha="right")
    ax.text(W - 0.2, y + 0.42, "near or just above the 200 EMA", size=6, color=MUTED, va="center", ha="right")
    b, nf = stats.get("breadth"), stats.get("nifty")
    bc = MUTED if b is None else UP if b >= 0.5 else WARN if b >= 0.35 else DOWN
    nc = MUTED if nf is None else UP if nf >= 0 else DOWN
    tiles = [("BREADTH", "n/a" if b is None else f"{b*100:.0f}%", "stocks above EMA", bc),
             ("NIFTY 50", "n/a" if nf is None else f"{nf*100:+.1f}%", "vs 200 EMA", nc),
             ("CANDIDATES", f"{len(res)}", "near / just crossed", TXT),
             ("SETUPS", f"{int((res['score'] >= 4).sum())}", f"{int((res['score'] == 3).sum())} with 3 of 4", BLUE)]
    tw = (W - 0.3 - 3 * GAP) / 4
    ty = y + 0.65
    for i, (lab, big, sub, col) in enumerate(tiles):
        x = MARGIN + i * (tw + GAP)
        _box(ax, x, ty, tw, 0.9)
        ax.text(x + 0.1, ty + 0.17, lab, size=5.3, color=MUTED, va="center")
        ax.text(x + 0.1, ty + 0.46, big, size=15, weight="bold", color=col, va="center")
        ax.text(x + 0.1, ty + 0.75, sub, size=5.3, color=MUTED, va="center")

    r2 = res[res["sector"] != "n/a"].assign(above=lambda d: d["close"] > d["ema200"])
    sec = r2.groupby("sector").agg(n=("symbol", "size"), up=("above", "mean")).sort_values("n", ascending=False).head(5)
    sy = ty + 1.05
    ax.text(0.2, sy + 0.1, "Sector heat", size=9, weight="bold", color=TXT, va="center")
    ax.text(W - 0.2, sy + 0.1, "bar = candidates · colour = share above EMA", size=5.5, color=MUTED, va="center", ha="right")
    mx = max(sec["n"].max(), 1) if len(sec) else 1
    for i, (name, r) in enumerate(sec.iterrows()):
        cy = sy + 0.4 + i * 0.27
        ax.text(0.2, cy, name[:18], size=7, color=TXT, va="center")
        ln = 2.5 * r["n"] / mx
        _box(ax, 1.75, cy - 0.07, ln, 0.14, UP if r["up"] >= 0.6 else WARN if r["up"] >= 0.4 else DOWN, 0.04)
        ax.text(1.75 + ln + 0.07, cy, f"{int(r['n'])}", size=7, weight="bold", color=TXT, va="center")
        ax.text(W - 0.2, cy, f"{r['up']*100:.0f}% above", size=6, color=MUTED, va="center", ha="right")
    if not len(sec):
        ax.text(0.2, sy + 0.4, "Sector data unavailable", size=7, color=MUTED, va="center")
    return sy + 0.4 + max(len(sec), 1) * 0.27


def _card(ax, x, y, name, total, g, series, rowh, head):
    _box(ax, x, y, CARD_W, head + len(g) * rowh)
    ax.text(x + 0.12, y + head / 2, name, size=8.5, weight="bold", color=TXT, va="center")
    ax.text(x + CARD_W - 0.12, y + head / 2, f"{total} candidates", size=6, color=MUTED, va="center", ha="right")
    for i, r in enumerate(g.itertuples()):
        cy = y + head + i * rowh + rowh / 2
        ax.add_patch(Circle((x + 0.22, cy), 0.135, fc=rs_color(r.rs), ec="none"))
        ax.text(x + 0.22, cy, f"{r.rs:.0f}", size=6.3, weight="bold", color=BG, ha="center", va="center")
        ax.text(x + 0.42, cy, r.symbol[:9], size=7.6, weight="bold", color=TXT, va="center")
        c, e = series[r.symbol]
        lo, hi = min(c.min(), e.min()), max(c.max(), e.max())
        f = lambda v: cy + 0.15 - (v - lo) / (hi - lo + 1e-9) * 0.30
        xs = [x + 1.27 + 0.58 * k / (len(c) - 1) for k in range(len(c))]
        ax.plot(xs, [f(v) for v in e], color=WARN, lw=0.7, ls=(0, (3, 2)))
        ax.plot(xs, [f(v) for v in c], color=UP if r.pct_from_ema >= 0 else DOWN, lw=1.1)
        ax.text(x + 2.3, cy, f"{r.pct_from_ema:+.1f}%", size=7.2, weight="bold", ha="right", va="center",
                color=UP if r.pct_from_ema >= 0 else DOWN)
        for k, (_, col_name, colr, _) in enumerate(PILLS):
            on = getattr(r, col_name) == True  # noqa: E712  (None/NaN -> off)
            ax.add_patch(Circle((x + 2.37 + k * 0.11, cy), 0.047, fc=colr if on else DIM, ec="none"))


def _legend(ax, y):
    x = 0.2
    for lt, _, colr, label in PILLS:
        ax.add_patch(Circle((x, y), 0.05, fc=colr, ec="none"))
        ax.text(x + 0.09, y, f"{lt} {label}", size=5.8, color=MUTED, va="center")
        x += 0.35 + 0.075 * len(label)
    ax.text(0.2, y + 0.2, "Number = strength vs all NSE stocks (1-99) · dashed line = 200 EMA · % = distance from EMA",
            size=5.5, color=MUTED, va="center")


def render_all(res, series, stats, asof, top_n, order):
    rowh, head, gap = 0.4, 0.34, 0.1
    groups = [(n, len(res[res["segment"] == n]), res[res["segment"] == n].head(top_n)) for n in order if (res["segment"] == n).any()]
    rows = [groups[i:i + 2] for i in range(0, len(groups), 2)]
    pulse_h = 0.65 + 0.9 + 1.05 + 0.4 + 5 * 0.27
    h = 0.15 + pulse_h + 0.1 + sum(head + max(len(g) for _, _, g in r) * rowh + gap for r in rows) + 0.4
    fig = plt.figure(figsize=(W, h), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(h, 0); ax.axis("off")
    y = 0.15 + _pulse(ax, res, stats, asof, 0.15) - 0.15 + 0.1
    for r in rows:
        for col, (name, total, g) in enumerate(r):
            _card(ax, MARGIN + col * (CARD_W + GAP), y, name, total, g, series, rowh, head)
        y += head + max(len(g) for _, _, g in r) * rowh + gap
    _legend(ax, h - 0.35)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    return [buf.getvalue()]
