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
HEAD, COLH, ROWH, GAP = 0.36, 0.2, 0.66, 0.12


def rs_color(v):
    return UP if v >= 75 else "#8bc34a" if v >= 65 else WARN if v >= 55 else DOWN


def _box(ax, x, y, w, h, fc=CARD, r=0.07):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec="none"))


def _pulse(ax, stats, y):
    ax.text(0.2, y + 0.28, "200 EMA Zone Radar", size=15, weight="bold", color=TXT, va="center")
    ax.text(W - 0.2, y + 0.22, f"NSE · {stats.get('asof', '')}", size=7.5, color=MUTED, va="center", ha="right")
    ax.text(W - 0.2, y + 0.42, "near · crossing · bouncing off the 200 EMA", size=6, color=MUTED, va="center", ha="right")
    b, nf = stats.get("breadth"), stats.get("nifty")
    bc = MUTED if b is None else UP if b >= 0.5 else WARN if b >= 0.35 else DOWN
    nc = MUTED if nf is None else UP if nf >= 0 else DOWN
    tiles = [("BREADTH", "n/a" if b is None else f"{b*100:.0f}%", "stocks above 200 EMA", bc),
             ("NIFTY 50", "n/a" if nf is None else f"{nf*100:+.1f}%", "vs its 200 EMA", nc),
             ("IN THE ZONE", f"{stats.get('n_best', 0)}", f"{stats.get('n_a', 0)} A-grade", BLUE),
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


def _price(v):
    return f"{v:,.0f}" if v >= 1000 else f"{v:,.1f}"


def _card(ax, y, title, sub, df, series, stats_fun=''):
    n = max(len(df), 1)
    card_h = HEAD + COLH + n * ROWH
    _box(ax, MARGIN, y, W - 2 * MARGIN, card_h)
    ax.text(MARGIN + 0.15, y + HEAD / 2, title, size=9.5, weight="bold", color=TXT, va="center")
    ax.text(W - MARGIN - 0.15, y + HEAD / 2, sub, size=5.6, color=MUTED, va="center", ha="right")
    cols = [MARGIN + 2.75, MARGIN + 3.55, MARGIN + 4.3, MARGIN + 5.1]
    for x, lab in zip(cols, ("ENTRY ZONE", "STOP", "TARGETS T1 / T2", "R:R")):
        ax.text(x, y + HEAD + 0.08, lab, size=4.8, color=MUTED, va="center")
    if df.empty:
        ax.text(W / 2, y + HEAD + COLH + ROWH / 2 - 0.08, "none today", size=8, color=MUTED, ha="center", va="center")
        if stats_fun:
            ax.text(W / 2, y + HEAD + COLH + ROWH / 2 + 0.12, stats_fun, size=5.4, color=MUTED, ha="center", va="center")
    for i, r in enumerate(df.itertuples()):
        cy = y + HEAD + COLH + i * ROWH + ROWH / 2
        x0 = MARGIN
        ax.add_patch(Circle((x0 + 0.27, cy), 0.15, fc={"A": UP, "B": WARN}.get(getattr(r, "grade", "A"), "#6b7785"), ec="none"))
        ax.text(x0 + 0.27, cy, f"{r.score:.0f}", size=6.3, weight="bold", color=BG, ha="center", va="center")
        ax.text(x0 + 0.5, cy - 0.12, r.symbol[:10], size=8.2, weight="bold", color=TXT, va="center")
        kind = {"Cross": "Crossing", "CrossEarly": "Crossing (early)", "Breakout": "Trend breakout", "Pullback": "Trend pullback", "Retest": "Bounce", "Approach": "Approaching"}.get(r.setup, r.setup)
        ax.text(x0 + 0.5, cy + 0.04, f"{kind} · grade {getattr(r, 'grade', 'A')} · {r.dist:+.1f}% vs 200EMA", size=4.5, color=MUTED, va="center")
        ax.text(x0 + 0.5, cy + 0.19, f"{r.segment} · {getattr(r, 'sector', '')}"[:34] if getattr(r, "sector", "") else r.segment[:34], size=4.3, color=MUTED, va="center")
        s = series[r.symbol]
        lo, hi = min(s[k].min() for k in ("c", "e21", "e50", "e200")), max(s[k].max() for k in ("c", "e21", "e50", "e200"))
        f = lambda v: cy + 0.24 - (v - lo) / (hi - lo + 1e-9) * 0.48
        xs = [x0 + 1.85 + 0.85 * k / (len(s["c"]) - 1) for k in range(len(s["c"]))]
        for k, colr, lw in (("e200", E200, 1.0), ("e50", E50, 0.9), ("e21", E21, 0.9), ("c", TXT, 0.9)):
            ax.plot(xs, [f(v) for v in s[k]], color=colr, lw=lw)
        ax.text(cols[0], cy, f"{_price(r.entry_lo)}-{_price(r.entry_hi)}", size=6.8, weight="bold", color=TXT, va="center")
        ax.text(cols[1], cy - 0.05, _price(r.stop), size=6.8, weight="bold", color=DOWN, va="center")
        ax.text(cols[1], cy + 0.11, f"−{r.risk:.1f}%", size=5.2, color=DOWN, va="center")
        ax.text(cols[2], cy, f"{_price(r.t1)} / {_price(r.t2)}", size=6.8, weight="bold", color=UP, va="center")
        rr = "1:2 / 3.5" if r.rr_res >= 2 else f"cap {r.rr_res:.1f}R"
        ax.text(cols[3], cy, rr, size=6.6, weight="bold", color=TXT if r.rr_res >= 2 else WARN, va="center")
    return y + card_h + GAP


def render_all(best, watch, series, stats):
    hb, hw = HEAD + COLH + max(len(best), 1) * ROWH, HEAD + COLH + max(len(watch), 1) * ROWH
    h = 0.15 + 0.65 + 0.9 + 0.15 + hb + GAP + (hw + GAP if len(watch) else 0) + 0.6
    fig = plt.figure(figsize=(W, h), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(h, 0); ax.axis("off")
    y = _pulse(ax, stats, 0.15) + 0.15
    f = stats.get("funnel")
    fun = f"{f['match']} setups matched → {f['near']} near the 200 EMA → {f['room']} with room → {f['A']} scored ≥65" if f else ""
    y = _card(ax, y, "Stocks in the 200 EMA zone", "A/B = backtested edge · C = thesis only · circle = score", best, series, fun)
    if len(watch):
        y = _card(ax, y, "B-grade & watch", "B = valid setup, lower score · Approach/Retest = no proven edge", watch, series)
    ly = h - 0.38
    ax.text(0.2, ly, "Lines: price (white) · 21 EMA (orange) · 50 EMA (green) · 200 EMA (red).  Stop: under 10-day low / 2x ATR (max 8%).  T1 = 2R, T2 = 3.5R.",
            size=5.1, color=MUTED, va="center")
    ax.text(0.2, ly + 0.17, "Circle colour: A green, B amber, C grey (no proven edge).  R:R 'cap' = nearest resistance limits the reward.  Entry zone = do not chase above it.", size=5.1, color=MUTED, va="center")
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    return [buf.getvalue()]
