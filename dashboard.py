"""Render the 200 EMA Zone Radar as ONE phone-friendly PNG: market pulse + zone-break cards with 21/50/200 EMA charts."""
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

W, DPI, MARGIN = 6.0, 180, 0.15
BG, CARD, TXT, MUTED, DIM = "#0f1419", "#19212b", "#e8eef4", "#8794a3", "#2c3743"
UP, DOWN, WARN, BLUE = "#2ecc71", "#ef5350", "#f5b041", "#4aa3ff"
E21, E50, E200 = "#ff9f1c", "#2f9e6e", "#e5484d"          # same colours as the TradingView setup (orange / green / red)
HEAD, COLH, ROWH, GAP = 0.36, 0.2, 0.62, 0.12


def rs_color(v):
    return UP if v >= 70 else "#8bc34a" if v >= 50 else WARN if v >= 30 else DOWN


def _box(ax, x, y, w, h, fc=CARD, r=0.07):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec="none"))


def _pulse(ax, stats, y):
    ax.text(0.2, y + 0.28, "200 EMA Zone Radar", size=15, weight="bold", color=TXT, va="center")
    ax.text(W - 0.2, y + 0.22, f"NSE · {stats.get('asof', '')}", size=7.5, color=MUTED, va="center", ha="right")
    ax.text(W - 0.2, y + 0.42, "price + 21/50 EMA break up through the 200 EMA", size=6, color=MUTED, va="center", ha="right")
    b, nf = stats.get("breadth"), stats.get("nifty")
    bc = MUTED if b is None else UP if b >= 0.5 else WARN if b >= 0.35 else DOWN
    nc = MUTED if nf is None else UP if nf >= 0 else DOWN
    tiles = [("BREADTH", "n/a" if b is None else f"{b*100:.0f}%", "stocks above 200 EMA", bc),
             ("NIFTY 50", "n/a" if nf is None else f"{nf*100:+.1f}%", "vs its 200 EMA", nc),
             ("IN THE ZONE", f"{stats.get('n_zone', 0)}", "stocks today", BLUE),
             ("SCANNED", f"{stats.get('scanned', 0)}", "liquid NSE stocks", TXT)]
    tw = (W - 2 * MARGIN - 3 * 0.1) / 4
    ty = y + 0.65
    for i, (lab, big, sub, col) in enumerate(tiles):
        x = MARGIN + i * (tw + 0.1)
        _box(ax, x, ty, tw, 0.9)
        ax.text(x + 0.1, ty + 0.17, lab, size=5.3, color=MUTED, va="center")
        ax.text(x + 0.1, ty + 0.46, big, size=15, weight="bold", color=col, va="center")
        ax.text(x + 0.1, ty + 0.75, sub, size=5.3, color=MUTED, va="center")
    return ty + 0.9


def render_all(zn, series, stats):
    n = max(len(zn), 1)
    card_h = HEAD + COLH + n * ROWH
    h = 0.15 + 0.65 + 0.9 + 0.15 + card_h + 0.6
    fig = plt.figure(figsize=(W, h), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(h, 0); ax.axis("off")
    y = _pulse(ax, stats, 0.15) + 0.15
    _box(ax, MARGIN, y, W - 2 * MARGIN, card_h)
    ax.text(MARGIN + 0.15, y + HEAD / 2, "Zone breaks", size=9.5, weight="bold", color=TXT, va="center")
    ax.text(W - MARGIN - 0.15, y + HEAD / 2, "freshest first", size=5.8, color=MUTED, va="center", ha="right")
    cols = [MARGIN + 3.0, MARGIN + 3.75, MARGIN + 4.5, MARGIN + 5.2]
    for x, lab in zip(cols, ("VS 200 EMA", "DAY", "VOLUME", "RISK")):
        ax.text(x, y + HEAD + 0.08, lab, size=4.8, color=MUTED, va="center")
    if zn.empty:
        ax.text(W / 2, y + HEAD + COLH + ROWH / 2, "No stock is breaking up through the 200 EMA zone today", size=8, color=MUTED, ha="center", va="center")
    for i, r in enumerate(zn.itertuples()):
        cy = y + HEAD + COLH + i * ROWH + ROWH / 2
        x0 = MARGIN
        ax.add_patch(Circle((x0 + 0.27, cy), 0.14, fc=rs_color(r.rs), ec="none"))
        ax.text(x0 + 0.27, cy, f"{r.rs}", size=6.3, weight="bold", color=BG, ha="center", va="center")
        ax.text(x0 + 0.5, cy - 0.12, r.symbol[:10], size=8.2, weight="bold", color=TXT, va="center")
        sub = f"RSI {r.rsi} · 21>50 {'today' if r.x2150 == 0 else str(r.x2150) + 'd ago'}"
        ax.text(x0 + 0.5, cy + 0.04, sub, size=4.8, color=MUTED, va="center")
        ax.text(x0 + 0.5, cy + 0.19, f"{r.segment} · {getattr(r, 'sector', '')}"[:30] if getattr(r, "sector", "") else r.segment[:30], size=4.4, color=MUTED, va="center")
        s = series[r.symbol]
        lo, hi = min(s[k].min() for k in ("c", "e21", "e50", "e200")), max(s[k].max() for k in ("c", "e21", "e50", "e200"))
        f = lambda v: cy + 0.24 - (v - lo) / (hi - lo + 1e-9) * 0.48
        xs = [x0 + 1.55 + 1.3 * k / (len(s["c"]) - 1) for k in range(len(s["c"]))]
        for k, colr, lw in (("e200", E200, 1.0), ("e50", E50, 0.9), ("e21", E21, 0.9), ("c", TXT, 0.9)):
            ax.plot(xs, [f(v) for v in s[k]], color=colr, lw=lw)
        for x, txt, colr in zip(cols, (f"{r.dist:+g}%", f"{r.age}", f"{r.vol:g}×", f"−{r.risk:g}%"), (UP, TXT, TXT, DOWN)):
            ax.text(x, cy, txt, size=7.6, weight="bold", color=colr, va="center")
    ly = h - 0.38
    ax.text(0.2, ly, "Lines: price (white) · 21 EMA (orange) · 50 EMA (green) · 200 EMA (red).  Circle = strength vs all NSE stocks (1-99).",
            size=5.3, color=MUTED, va="center")
    ax.text(0.2, ly + 0.17, "DAY = days since price closed above all three EMAs · RISK = distance to stop (under 10-day low / 2x ATR, max 8%).",
            size=5.3, color=MUTED, va="center")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    return [buf.getvalue()]
