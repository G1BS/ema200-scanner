"""Render the 200-EMA radar as phone-friendly PNG cards (pulse + stock cards)."""
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch

W, DPI, PER_PAGE = 6.0, 180, 3
BG, CARD, TXT, MUTED, DIM = "#0f1419", "#19212b", "#e8eef4", "#8794a3", "#26313d"
UP, DOWN, WARN, BLUE, PURPLE = "#2ecc71", "#ef5350", "#f5b041", "#4aa3ff", "#b07cff"
PILLS = [("B", "breakout", BLUE), ("M", "macd_bull", PURPLE), ("F", "fund_ok", UP), ("S", "sector_hot", WARN)]


def rs_color(v):
    return UP if v >= 80 else "#8bc34a" if v >= 60 else WARN if v >= 40 else DOWN


def _canvas(h):
    fig = plt.figure(figsize=(W, h), dpi=DPI, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(h, 0); ax.axis("off")
    return fig, ax


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    return buf.getvalue()


def _box(ax, x, y, w, h, fc=CARD, r=0.08):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec="none"))


def _legend(ax, y):
    ax.text(0.3, y, "Circle = strength 1-99  ·  dashed = 200 EMA  ·  % = distance from EMA", size=6.3, color=MUTED, va="center")
    ax.text(0.3, y + 0.17, "B fresh breakout  M MACD cross  F earnings up, low debt  S hot sector", size=6.3, color=MUTED, va="center")


def pulse(res, stats, asof, top_n):
    r2 = res[res["sector"] != "n/a"].assign(above=lambda x: x["close"] > x["ema200"])
    sec = r2.groupby("sector").agg(n=("symbol", "size"), up=("above", "mean")).sort_values("n", ascending=False).head(8)
    h = 0.95 + 2 * 1.2 + 0.55 + 0.4 + 0.36 * max(len(sec), 1) + 0.75
    fig, ax = _canvas(h)
    ax.text(0.3, 0.42, "200 EMA Radar", size=17, weight="bold", color=TXT, va="center")
    ax.text(W - 0.3, 0.42, f"NSE · {asof}", size=8.5, color=MUTED, va="center", ha="right")
    ax.text(0.3, 0.72, f"Stocks within ±5% of the 200 EMA", size=7.5, color=MUTED, va="center")

    b, nf = stats.get("breadth"), stats.get("nifty")
    bc = MUTED if b is None else UP if b >= 0.5 else WARN if b >= 0.35 else DOWN
    nc = MUTED if nf is None else UP if nf >= 0 else DOWN
    tiles = [("MARKET BREADTH", "n/a" if b is None else f"{b*100:.0f}%", "stocks above 200 EMA", bc, b),
             ("NIFTY 50", "n/a" if nf is None else f"{nf*100:+.1f}%", "vs its 200 EMA", nc, None),
             ("NEAR THE EMA", f"{len(res)}", "stocks in the ±5% band", TXT, None),
             ("FRESH BREAKOUTS", f"{int(res['breakout'].sum())}", f"{int((res['breakout'] & res['macd_bull']).sum())} also with MACD cross", BLUE, None)]
    for i, (lab, big, sub, col, bar) in enumerate(tiles):
        x, y = 0.3 + (i % 2) * 2.75, 1.0 + (i // 2) * 1.3
        _box(ax, x, y, 2.65, 1.2)
        ax.text(x + 0.18, y + 0.24, lab, size=6.5, color=MUTED, va="center")
        ax.text(x + 0.18, y + 0.64, big, size=23, weight="bold", color=col, va="center")
        ax.text(x + 0.18, y + 0.98, sub, size=6.8, color=MUTED, va="center")
        if bar is not None:
            _box(ax, x + 1.45, y + 0.52, 1.0, 0.1, DIM, 0.05)
            _box(ax, x + 1.45, y + 0.52, max(0.05, 1.0 * bar), 0.1, col, 0.05)

    y0 = 1.0 + 2 * 1.3 + 0.15
    ax.text(0.3, y0, "Sector heat", size=11, weight="bold", color=TXT, va="center")
    ax.text(W - 0.3, y0, "bar = stocks near EMA · colour = share above EMA", size=6.3, color=MUTED, va="center", ha="right")
    mx = max(sec["n"].max(), 1) if len(sec) else 1
    for i, (name, r) in enumerate(sec.iterrows()):
        cy = y0 + 0.45 + i * 0.36
        ax.text(0.3, cy, name[:18], size=8, color=TXT, va="center")
        ln = 2.6 * r["n"] / mx
        _box(ax, 2.2, cy - 0.09, ln, 0.18, UP if r["up"] >= 0.6 else WARN if r["up"] >= 0.4 else DOWN, 0.05)
        ax.text(2.2 + ln + 0.08, cy, f"{int(r['n'])}", size=8, weight="bold", color=TXT, va="center")
        ax.text(W - 0.3, cy, f"{r['up']*100:.0f}% above", size=7, color=MUTED, va="center", ha="right")
    if not len(sec):
        ax.text(0.3, y0 + 0.45, "Sector data unavailable", size=8, color=MUTED, va="center")
    _legend(ax, h - 0.45)
    return _png(fig)


def cards(groups, series, asof, top_n):
    """groups: list of (segment name, total count, DataFrame of rows to show)."""
    rowh, head, gap = 0.52, 0.5, 0.22
    h = 0.6 + sum(head + len(g) * rowh + gap for _, _, g in groups) + 0.55
    fig, ax = _canvas(h)
    ax.text(0.3, 0.3, "200 EMA Radar", size=9, color=MUTED, va="center")
    ax.text(W - 0.3, 0.3, f"{asof} · top {top_n} per segment", size=7, color=MUTED, va="center", ha="right")
    y = 0.6
    for name, total, g in groups:
        _box(ax, 0.2, y, W - 0.4, head + len(g) * rowh)
        ax.text(0.4, y + 0.26, name, size=11, weight="bold", color=TXT, va="center")
        ax.text(W - 0.4, y + 0.26, f"{total} near EMA", size=7.5, color=MUTED, va="center", ha="right")
        for i, r in enumerate(g.itertuples()):
            cy = y + head + i * rowh + rowh / 2
            ax.add_patch(Circle((0.62, cy), 0.17, fc=rs_color(r.rs), ec="none"))
            ax.text(0.62, cy, f"{r.rs:.0f}", size=7.5, weight="bold", color=BG, ha="center", va="center")
            ax.text(0.95, cy - 0.06, r.symbol[:12], size=10, weight="bold", color=TXT, va="center")
            ax.text(0.95, cy + 0.14, str(r.sector)[:16], size=6.2, color=MUTED, va="center")
            c, e = series[r.symbol]
            lo, hi = min(c.min(), e.min()), max(c.max(), e.max())
            f = lambda v: cy + 0.19 - (v - lo) / (hi - lo + 1e-9) * 0.38
            xs = [2.25 + 1.65 * k / (len(c) - 1) for k in range(len(c))]
            ax.plot(xs, [f(v) for v in e], color=WARN, lw=0.9, ls=(0, (3, 2)))
            ax.plot(xs, [f(v) for v in c], color=UP if r.pct_from_ema >= 0 else DOWN, lw=1.3)
            ax.text(4.62, cy, f"{r.pct_from_ema:+.1f}%", size=9.5, weight="bold", ha="right", va="center",
                    color=UP if r.pct_from_ema >= 0 else DOWN)
            for k, (lt, col_name, colr) in enumerate(PILLS):
                on = getattr(r, col_name) == True  # noqa: E712  (None/NaN -> off)
                px = 4.78 + k * 0.245
                _box(ax, px, cy - 0.1, 0.21, 0.2, colr if on else DIM, 0.04)
                ax.text(px + 0.105, cy, lt, size=6.5, weight="bold", color=BG if on else MUTED, ha="center", va="center")
        y += head + len(g) * rowh + gap
    _legend(ax, h - 0.35)
    return _png(fig)


def render_all(res, series, stats, asof, top_n, order):
    pages = [pulse(res, stats, asof, top_n)]
    groups = []
    for name in order:
        g = res[res["segment"] == name]
        if len(g):
            groups.append((name, len(g), g.head(top_n)))
    for i in range(0, len(groups), PER_PAGE):
        pages.append(cards(groups[i:i + PER_PAGE], series, asof, top_n))
    return pages
