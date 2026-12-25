"""Inline SVG charts for docs/index.html, drawn from values passed in. No libraries, no scripts.

All numbers in this file are layout (pixels). The data values arrive as arguments, and the surrounding page
text says what each chart shows. Colours come from CSS classes so the charts follow light and dark mode.
"""
from html import escape

W = 420                          # chart width in SVG units; the page scales it, and caps it at a readable size


def _svg(height, title, desc, body):
    return (f'<svg class="chart" viewBox="0 0 {W} {height}" role="img" aria-labelledby="t d" focusable="false">'
            f'<title id="t">{escape(title)}</title><desc id="d">{escape(desc)}</desc>{body}</svg>')


def _nice_ticks(lo, hi, step):
    start = step * int(lo // step)
    ticks, v = [], start
    while v <= hi + 1e-9:
        if v >= lo - 1e-9:
            ticks.append(round(v, 10))
        v += step
    return ticks


# ------------------------------------------------------------------------------------------ bars from zero
def two_bars(label_a, value_a, label_b, value_b, unit, gap_text, title, desc, top=80, step=20):
    """Two bars that start at zero. Values are in `unit` (for example '%'); b is drawn in blue (the group of interest)."""
    left, right, top_pad, bottom = 46, 12, 44, 40
    height = 280
    plot_h = height - top_pad - bottom
    y = lambda v: top_pad + plot_h * (1 - v / top)
    body = []
    for t in _nice_ticks(0, top, step):
        body.append(f'<line class="grid" x1="{left}" x2="{W - right}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
                    f'<text class="tick" x="{left - 6}" y="{y(t) + 4:.1f}" text-anchor="end">{t:g}{unit}</text>')
    bar_w, centers = 96, (left + (W - left - right) * 0.27, left + (W - left - right) * 0.73)
    for cx, label, v, cls in ((centers[0], label_a, value_a, "fill-base"), (centers[1], label_b, value_b, "fill-main")):
        body.append(f'<rect class="{cls}" x="{cx - bar_w / 2:.1f}" y="{y(v):.1f}" width="{bar_w}" height="{y(0) - y(v):.1f}" rx="4"/>'
                    f'<text class="val" x="{cx:.1f}" y="{y(v) - 8:.1f}" text-anchor="middle">{v:.2f}{unit}</text>'
                    f'<text class="lbl" x="{cx:.1f}" y="{height - 14}" text-anchor="middle">{escape(label)}</text>')
    mid = sum(centers) / 2
    body.append(f'<text class="note" x="{mid:.1f}" y="22" text-anchor="middle">{escape(gap_text)}</text>')
    return _svg(height, title, desc, "".join(body))


# ------------------------------------------------------------------------------------------ interval against a line
def interval_vs_line(est, lo, hi, line, est_label, line_label, unit, title, desc, step=0.5):
    """One estimate with its 95% range as a horizontal line, and a vertical reference line."""
    height, left, right = 170, 20, 20
    d_lo = step * int((min(lo, line) - 0.35) // step)
    d_hi = step * (int((max(hi, line) + 0.35) // step) + 1)
    x = lambda v: left + (W - left - right) * (v - d_lo) / (d_hi - d_lo)
    axis_y = 128
    body = [f'<line class="axis" x1="{left}" x2="{W - right}" y1="{axis_y}" y2="{axis_y}"/>']
    for t in _nice_ticks(d_lo, d_hi, step):
        body.append(f'<line class="axis" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{axis_y}" y2="{axis_y + 5}"/>'
                    f'<text class="tick" x="{x(t):.1f}" y="{axis_y + 20}" text-anchor="middle">{t:g}</text>')
    body.append(f'<text class="tick" x="{W - right}" y="{axis_y + 36}" text-anchor="end">{escape(unit)}</text>')
    body.append(f'<line class="ref" x1="{x(line):.1f}" x2="{x(line):.1f}" y1="28" y2="{axis_y}"/>'
                f'<text class="note" x="{x(line):.1f}" y="18" text-anchor="middle">{escape(line_label)}</text>')
    yy = 84
    body.append(f'<line class="range" x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{yy}" y2="{yy}"/>'
                f'<line class="range" x1="{x(lo):.1f}" x2="{x(lo):.1f}" y1="{yy - 7}" y2="{yy + 7}"/>'
                f'<line class="range" x1="{x(hi):.1f}" x2="{x(hi):.1f}" y1="{yy - 7}" y2="{yy + 7}"/>'
                f'<circle class="dot" cx="{x(est):.1f}" cy="{yy}" r="7"/>'
                f'<text class="lbl" x="{x(est) - 6:.1f}" y="{yy - 18}" text-anchor="end">{escape(est_label)}</text>')
    return _svg(height, title, desc, "".join(body))


# ------------------------------------------------------------------------------------------ horizontal bars with ranges
def range_bars(items, unit, title, desc, step=0.5):
    """Horizontal bars from zero with 95% range lines. items: (label, value_text, value, lo, hi, css_class); lo/hi may be None."""
    row_h, left, right, top_pad = 52, 14, 14, 8
    height = top_pad + row_h * len(items) + 36
    lows = [i[3] if i[3] is not None else i[2] for i in items] + [0]
    highs = [i[4] if i[4] is not None else i[2] for i in items] + [0]
    d_lo = step * int((min(lows) - 0.05) // step)
    d_hi = step * (int((max(highs) + 0.05) // step) + 1)
    x = lambda v: left + (W - left - right) * (v - d_lo) / (d_hi - d_lo)
    body = []
    for t in _nice_ticks(d_lo, d_hi, step):
        body.append(f'<line class="grid" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top_pad}" y2="{height - 30}"/>'
                    f'<text class="tick" x="{x(t):.1f}" y="{height - 14}" text-anchor="middle">{t:g}</text>')
    body.append(f'<line class="zero" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top_pad}" y2="{height - 30}"/>'
                f'<text class="tick" x="{W - right}" y="{height - 1}" text-anchor="end">{escape(unit)}</text>')
    for i, (label, vtext, v, lo, hi, cls) in enumerate(items):
        y0 = top_pad + i * row_h
        bar_y, bar_h = y0 + 24, 16
        body.append(f'<text class="lbl" x="{left}" y="{y0 + 15}">{escape(label)}</text>'
                    f'<text class="val" x="{W - right}" y="{y0 + 15}" text-anchor="end">{escape(vtext)}</text>')
        x0, x1 = sorted((x(0), x(v)))
        if x1 - x0 > 0.5:
            body.append(f'<rect class="{cls}" x="{x0:.1f}" y="{bar_y}" width="{x1 - x0:.1f}" height="{bar_h}" rx="3"/>')
        else:
            body.append(f'<line class="axis" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{bar_y}" y2="{bar_y + bar_h}"/>')
        if lo is not None:
            mid = bar_y + bar_h / 2
            body.append(f'<line class="whisker" x1="{x(lo):.1f}" x2="{x(hi):.1f}" y1="{mid}" y2="{mid}"/>'
                        f'<line class="whisker" x1="{x(lo):.1f}" x2="{x(lo):.1f}" y1="{mid - 5}" y2="{mid + 5}"/>'
                        f'<line class="whisker" x1="{x(hi):.1f}" x2="{x(hi):.1f}" y1="{mid - 5}" y2="{mid + 5}"/>')
    return _svg(height, title, desc, "".join(body))


# ------------------------------------------------------------------------------------------ grouped bars
def grouped_bars(groups, series, unit, title, desc, step=2):
    """groups: labels. series: [(name, css_class, [(value, lo, hi) per group])]. Bars start at zero; the axis
    extends below zero when a 95% range does, so no line is drawn across the labels."""
    left, right, top_pad, bottom = 36, 8, 56, 36
    height = 310
    top = step * (int(max(hi for _, _, vals in series for _, _, hi in vals) // step) + 1)
    lowest = min(lo for _, _, vals in series for _, lo, _ in vals)
    bottom_value = step * int(min(0, lowest) // step) if lowest < 0 else 0
    if lowest < bottom_value:
        bottom_value -= step
    plot_h = height - top_pad - bottom
    y = lambda v: top_pad + plot_h * (1 - (v - bottom_value) / (top - bottom_value))
    body = []
    for t in _nice_ticks(bottom_value, top, step):
        body.append(f'<line class="grid" x1="{left}" x2="{W - right}" y1="{y(t):.1f}" y2="{y(t):.1f}"/>'
                    f'<text class="tick" x="{left - 6}" y="{y(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
    body.append(f'<line class="zero" x1="{left}" x2="{W - right}" y1="{y(0):.1f}" y2="{y(0):.1f}"/>')
    body.append(f'<text class="tick" x="4" y="{top_pad - 14}">{escape(unit)}</text>')
    group_w = (W - left - right) / len(groups)
    bar_w = group_w * 0.34
    for g, label in enumerate(groups):
        cx = left + group_w * (g + 0.5)
        body.append(f'<text class="lbl" x="{cx:.1f}" y="{height - 12}" text-anchor="middle">{escape(label)}</text>')
        for s, (_, cls, vals) in enumerate(series):
            v, lo, hi = vals[g]
            bx = cx - bar_w - 2 if s == 0 else cx + 2          # two bars side by side, centred on the group
            body.append(f'<rect class="{cls}" x="{bx:.1f}" y="{y(v):.1f}" width="{bar_w:.1f}" height="{y(0) - y(v):.1f}" rx="3"/>'
                        f'<line class="whisker" x1="{bx + bar_w / 2:.1f}" x2="{bx + bar_w / 2:.1f}" y1="{y(lo):.1f}" y2="{y(hi):.1f}"/>'
                        f'<text class="val" x="{bx + bar_w / 2:.1f}" y="{y(hi) - 6:.1f}" text-anchor="middle">{v:.2f}</text>')
    lx = left
    for name, cls, _ in series:
        body.append(f'<rect class="{cls}" x="{lx}" y="8" width="12" height="12" rx="2"/>'
                    f'<text class="lbl" x="{lx + 18}" y="19">{escape(name)}</text>')
        lx += 18 + 7.6 * len(name) + 18
    return _svg(height, title, desc, "".join(body))
