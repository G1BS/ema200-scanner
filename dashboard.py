"""Render the Early Leader Radar as ONE phone-friendly PNG: market pulse + breakouts + watch list."""
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

W, DPI, MARGIN = 6.0, 180, 0.15
BG, CARD, TXT, MUTED, DIM = "#0f1419", "#19212b", "#e8eef4", "#8794a3", "#2c3743"
UP, DOWN, WARN, BLUE = "#2ecc71", "#ef5350", "#f5b041", "#4aa3ff"
ROWH, HEAD, COLH, GAP = 0.46, 0.36, 0.2, 0.12


def rs_color(v):
    return UP if v >= 90 else "#8bc34a" if v >= 80 else WARN if v >= 60 else DOWN


def _box(ax, x, y, w, h, fc=CARD, r=0.07):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec="none"))


def _pulse(ax, stats, y):
    ax.text(0.2, y + 0.28, "Early Leader Radar", size=15, weight="bold", color=TXT, va="center")
    ax.text(W - 0.2, y + 0.22, f"NSE · {stats.get('asof', '')}", size=7.5, color=MUTED, va="center", ha="right")
    ax.text(W - 0.2, y + 0.42, "leaders at the start of a move", size=6, color=MUTED, va="center", ha="right")
    b, nf = stats.get("breadth"), stats.get("nifty")
    bc = MUTED if b is None else UP if b >= 0.5 else WARN if b >= 0.35 else DOWN
    nc = MUTED if nf is None else UP if nf >= 0 else DOWN
    tiles = [("BREADTH", "n/a" if b is None else f"{b*100:.0f}%", "stocks above 200 EMA", bc),
             ("NIFTY 50", "n/a" if nf is None else f"{nf*100:+.1f}%", "vs its 200 EMA", nc),
             ("BREAKOUTS", f"{stats.get('n_bk', 0)}", f"of {stats.get('scanned', 0)} scanned", UP),
             ("WATCH", f"{stats.get('n_wt', 0)}", "about to break", BLUE)]
    tw = (W - 2 * MARGIN - 3 * 0.1) / 4
    ty = y + 0.65
    for i, (lab, big, sub, col) in enumerate(tiles):
        x = MARGIN + i * (tw + 0.1)
        _box(ax, x, ty, tw, 0.9)
        ax.text(x + 0.1, ty + 0.17, lab, size=5.3, color=MUTED, va="center")
        ax.text(x + 0.1, ty + 0.46, big, size=15, weight="bold", color=col, va="center")
        ax.text(x + 0.1, ty + 0.75, sub, size=5.3, color=MUTED, va="center")
    return ty + 0.9


def _card_h(df):
    return HEAD + COLH + max(len(df), 1) * ROWH + GAP


def _card(ax, y, title, sub, df, series, cols, kind):
    w = W - 2 * MARGIN
    _box(ax, MARGIN, y, w, _card_h(df) - GAP)
    ax.text(MARGIN + 0.15, y + HEAD / 2, title, size=9.5, weight="bold", color=TXT, va="center")
    ax.text(W - MARGIN - 0.15, y + HEAD / 2, sub, size=5.8, color=MUTED, va="center", ha="right")
    xs_col = [MARGIN + 2.75, MARGIN + 3.6, MARGIN + 4.55]
    for x, lab in zip(xs_col, cols):
        ax.text(x, y + HEAD + 0.08, lab, size=4.8, color=MUTED, va="center")
    ax.text(MARGIN + 5.5, y + HEAD + 0.08, "F", size=4.8, color=MUTED, va="center", ha="center")
    if df.empty:
        ax.text(W / 2, y + HEAD + COLH + ROWH / 2, "none today", size=7.5, color=MUTED, ha="center", va="center")
        return y + _card_h(df)
    for i, r in enumerate(df.itertuples()):
        cy = y + HEAD + COLH + i * ROWH + ROWH / 2
        x0 = MARGIN
        ax.add_patch(Circle((x0 + 0.27, cy), 0.14, fc=rs_color(r.rs), ec="none"))
        ax.text(x0 + 0.27, cy, f"{r.rs}", size=6.3, weight="bold", color=BG, ha="center", va="center")
        ax.text(x0 + 0.5, cy - 0.05, r.symbol[:10], size=8.2, weight="bold", color=TXT, va="center")
        ax.text(x0 + 0.5, cy + 0.12, f"{r.segment} · {r.sector}"[:30] if getattr(r, "sector", "") else r.segment[:30], size=4.6, color=MUTED, va="center")
        c, e = series[r.symbol]
        lo, hi = min(c.min(), e.min()), max(c.max(), e.max())
        f = lambda v: cy + 0.15 - (v - lo) / (hi - lo + 1e-9) * 0.30
        xs = [x0 + 1.55 + 1.0 * k / (len(c) - 1) for k in range(len(c))]
        ax.plot(xs, [f(v) for v in e], color=WARN, lw=0.7, ls=(0, (3, 2)))
        ax.plot(xs, [f(v) for v in c], color=UP, lw=1.1)
        v1, v2 = ((f"{r.vol3:g}×", f"+{r.ext20:g}%") if kind == "bk" else (f"{r.trig:g}", f"+{r.gap:g}%"))
        for x, txt, colr in zip(xs_col, (v1, v2, f"−{r.risk:g}%"), (TXT, TXT, DOWN)):
            ax.text(x, cy, txt, size=7.6, weight="bold", color=colr, va="center")
        ok = getattr(r, "fund_ok", None) is True
        ax.add_patch(Circle((x0 + 5.5, cy), 0.07, fc=UP if ok else DIM, ec="none"))
    return y + _card_h(df)


def _legend(ax, y):
    ax.text(0.2, y, "Number = strength vs all NSE stocks (1-99) · dashed = 200 EMA · stop = under 10-day low / 2x ATR (max 8%)",
            size=5.4, color=MUTED, va="center")
    ax.text(0.2, y + 0.17, "F = earnings growing & debt/equity < 1 (green) · Watch: set an alert at 'buy above', not a buy yet",
            size=5.4, color=MUTED, va="center")


def render_all(bk, wt, series, stats):
    h = 0.15 + 0.65 + 0.9 + 0.15 + _card_h(bk) + _card_h(wt) + 0.5
    fig = plt.figure(figsize=(W, h), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(h, 0); ax.axis("off")
    y = _pulse(ax, stats, 0.15) + 0.15
    y = _card(ax, y, "🚀 Breakouts" if False else "Breakouts", "leader breaks 20d high out of a tight squeeze", bk, series, ("VOLUME", "ABOVE 20D HIGH", "RISK TO STOP"), "bk")
    y = _card(ax, y, "Watch", "tight, just under the 20d high", wt, series, ("BUY ABOVE", "TO GO", "RISK TO STOP"), "wt")
    _legend(ax, h - 0.35)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    return [buf.getvalue()]
