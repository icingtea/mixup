#!/usr/bin/env python3
"""Generate the deck's charts and diagrams as SVG in one consistent style.

Stdlib only. Run:  python3 presentation/figures.py
Writes to presentation/assets/fig/*.svg. All numbers are the ones shown in the
deck's tables (and in report/main.typ / bench/*/SUMMARY.md).

The deck's body font (Newsreader) is embedded in each SVG as a data URI,
because an SVG loaded through <img> cannot see the page's web fonts.
"""
from __future__ import annotations

import base64
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "assets" / "fig"
FONTS = HERE / "assets" / "fonts"

# ---- palette (matches index.html) ----
INK = "#2a2522"          # warm near-black
MUTED = "#6f655c"
GRID = "#e6dccb"
AXIS = "#c4b8a6"
PAPER = "#faf6ee"
NAVY = "#2b3a55"         # ink indigo: primary
NAVY_LIGHT = "#e4e7ee"
OX = "#8c2f2b"           # oxblood: emphasis
OX_DARK = "#6e2320"
OX_LIGHT = "#f2e0da"
OCHRE = "#b8862b"
OCHRE_LIGHT = "#f5e9cf"
SAND = "#ede4d3"
STONE = "#9a8f82"
ARROW = "#5b524a"
FONT = "Newsreader, Georgia, 'Times New Roman', serif"


def _font_face() -> str:
    faces = []
    for style in ("normal", "italic"):
        p = FONTS / f"Newsreader-{style}-latin.woff2"
        if p.exists():
            b64 = base64.b64encode(p.read_bytes()).decode()
            faces.append("@font-face{font-family:'Newsreader';font-style:%s;font-weight:300 800;"
                         "src:url(data:font/woff2;base64,%s) format('woff2');}" % (style, b64))
    return "<style>" + "".join(faces) + "</style>" if faces else ""


FONT_FACE = _font_face()
DOTTED = "1.5 4.5"
DASHED = "7 5"


# ---------------------------------------------------------------- helpers
def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg(w: int, h: int, body: list[str]) -> str:
    def marker(mid, col):
        return (f'<marker id="{mid}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" '
                f'orient="auto-start-reverse"><path d="M1,1 L9,5 L1,9 Q3,5 1,1 z" fill="{col}"/></marker>')
    defs = "<defs>" + FONT_FACE + marker("arr", ARROW) + marker("arr-o", OX) + "</defs>"
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'font-family="{FONT}">{defs}' + "".join(body) + "</svg>\n")


def text(x, y, s, size: float = 15, anchor="start", weight="normal", fill=INK, italic=False, baseline="auto"):
    st = ' font-style="italic"' if italic else ""
    bl = f' dominant-baseline="{baseline}"' if baseline != "auto" else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{fill}"{st}{bl}>{esc(s)}</text>')


def line(x1, y1, x2, y2, stroke=INK, w: float = 1.0, dash=None, marker=None, cap="round"):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" '
            f'stroke-width="{w}" stroke-linecap="{cap}"{d}{m}/>')


def path(d, stroke=ARROW, w=1.6, fill="none", dash=None, marker="arr"):
    ds = f' stroke-dasharray="{dash}"' if dash else ""
    m = f' marker-end="url(#{marker})"' if marker else ""
    return f'<path d="{d}" stroke="{stroke}" stroke-width="{w}" fill="{fill}" stroke-linejoin="round" stroke-linecap="round"{ds}{m}/>'


def rect(x, y, w, h, fill="#fff", stroke="none", sw: float = 0, rx: float = 0, dash=None):
    d = f' stroke-dasharray="{dash}" stroke-linecap="round"' if dash else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def dot(x, y, r: float = 4.5, fill=NAVY, stroke=PAPER):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'


def box(x, y, w, h, lines, fill="#fff", stroke=NAVY, dash=None, color=INK, size: float = 16, bold_first=False,
        sub_color=None, rx: float = 10, sw: float = 2):
    out = [rect(x, y, w, h, fill, stroke, sw, rx, dash)]
    n = len(lines)
    lh = size * 1.22
    y0 = y + h / 2 - (n - 1) * lh / 2
    for i, s in enumerate(lines):
        first = i == 0
        wt = "600" if (bold_first and first) else "normal"
        col = color if (first or not sub_color) else sub_color
        sz = size if first or not bold_first else size - 1.5
        out.append(text(x + w / 2, y0 + i * lh, s, sz, "middle", wt, col, italic=(not first and bold_first), baseline="middle"))
    return out


def arrow(x1, y1, x2, y2, col=ARROW, marker="arr", w: float = 1.6):
    return line(x1, y1, x2, y2, col, w, marker=marker)


def ylabel(x, y, s, col=MUTED, rot=-90):
    return f'<text transform="translate({x},{y}) rotate({rot})" font-size="14" font-style="italic" text-anchor="middle" fill="{col}">{esc(s)}</text>'


def write(name: str, content: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(content)
    print("wrote", OUT / name)


# ---------------------------------------------------------------- charts
def failover_scaling():
    W, H = 600, 380
    L, R, T, B = 60, 390, 20, 320
    cats = ["1B-A400M", "3B-A800M", "Qwen 14.3B"]
    series = [
        ("node rejoin", [15.48, 16.11, 24.29], OX, None, "normal"),
        ("kill all experts", [7.53, 16.20, 15.19], STONE, "1 6", "normal"),
        ("leader fail-over", [11.17, 11.19, 10.69], NAVY, None, "700"),
        ("expert death (GPU)", [1.88, 1.90, 4.27], OCHRE, None, "normal"),
    ]
    lo, hi = math.log10(1), math.log10(35)
    ys = lambda v: B - (math.log10(v) - lo) / (hi - lo) * (B - T)
    xs = lambda i: L + 30 + i * (R - L - 60) / 2
    b = []
    for t in [1, 2, 5, 10, 20]:
        y = ys(t)
        b.append(line(L, y, R, y, GRID, 1, dash="2 4", cap="butt"))
        b.append(text(L - 12, y, str(t), 14, "end", fill=MUTED, baseline="middle"))
    for i, c in enumerate(cats):
        b.append(text(xs(i), B + 26, c, 15, "middle", "600", INK))
    b.append(ylabel(16, (T + B) / 2, "recovery time (s, log scale)"))
    # label positions at the right end, pushed apart so they never overlap
    ends = sorted(((ys(v[-1]), k) for k, (_, v, _, _, _) in enumerate(series)))
    label_y, last = {}, -1e9
    for y, k in ends:
        y = max(y, last + 36)
        label_y[k], last = y, y
    for k, (name, vals, col, dash, wt) in enumerate(series):
        pts = " ".join(f"{xs(i):.1f},{ys(v):.1f}" for i, v in enumerate(vals))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        b.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"{d}/>')
        for i, v in enumerate(vals):
            b.append(dot(xs(i), ys(v), 5.5, col))
        y_end = label_y[k]
        b.append(text(xs(2) + 16, y_end - 7, name, 15, "start", wt, col, baseline="middle"))
        b.append(text(xs(2) + 16, y_end + 10, f"{vals[-1]:.1f} s", 13.5, "start", "normal", MUTED, italic=True, baseline="middle"))
    write("failover_scaling.svg", svg(W, H, b))


def budget_sweep():
    W, H = 600, 380
    L, R, T, B = 56, 548, 24, 312
    budgets = [300, 600, 900, 1200, 1500]
    tput = [1.10, 1.04, 0.97, 1.57, 1.71]
    resid = [18, 31, 42, 84, 96]
    xs = lambda i: L + 44 + i * (R - L - 88) / 4
    yt = lambda v: B - v / 2.0 * (B - T)
    yr = lambda p: B - p / 100 * (B - T)
    b = []
    x9, x12 = xs(2), xs(3)
    b.append(rect(x9 + 32, T - 4, x12 - x9 - 64, B - T + 4, OX_LIGHT, OX, 1.8, 8, DOTTED))
    b.append(text((x9 + x12) / 2, T + 18, "cliff", 16, "middle", "600", OX, italic=True))
    for v in [0, 0.5, 1.0, 1.5, 2.0]:
        y = yt(v)
        b.append(line(L, y, R, y, GRID, 1, dash="2 4", cap="butt"))
        b.append(text(L - 12, y, f"{v:.1f}", 14, "end", fill=NAVY, baseline="middle"))
        b.append(text(R + 10, y, f"{int(v * 50)}%", 14, "start", fill=STONE, baseline="middle"))
    bw = 48
    for i, p in enumerate(resid):
        top = yr(p)
        b.append(rect(xs(i) - bw / 2, top, bw, B - top, SAND, STONE, 1.5, 6, DASHED))
        b.append(text(xs(i), B - 12, f"{p}%", 13.5, "middle", "600", MUTED))
    pts = " ".join(f"{xs(i):.1f},{yt(v):.1f}" for i, v in enumerate(tput))
    b.append(f'<polyline points="{pts}" fill="none" stroke="{NAVY}" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>')
    for i, v in enumerate(tput):
        b.append(dot(xs(i), yt(v), 6, NAVY))
        b.append(text(xs(i), yt(v) - 14, f"{v:.2f}", 15, "middle", "700", NAVY))
    b.append(line(L, B, R, B, INK, 1.5, cap="butt"))
    for i, bud in enumerate(budgets):
        b.append(text(xs(i), B + 24, f"{bud}", 15, "middle", "600"))
    b.append(text((L + R) / 2, B + 50, "per-GPU expert budget (MB)", 14, "middle", fill=MUTED, italic=True))
    b.append(ylabel(14, (T + B) / 2, "throughput (tok/s)", NAVY))
    b.append(ylabel(W - 8, (T + B) / 2, "GPU expert residency", STONE, 90))
    write("budget_sweep.svg", svg(W, H, b))


def roundtrip():
    W, H = 600, 290
    L, R, T = 112, 506, 60
    rows = [("1B-A400M", 3.65, 3.25, 6.91), ("3B-A800M", 6.78, 4.10, 10.88), ("Qwen 14.3B", 64.51, 5.19, 69.70)]
    xs = lambda v: L + v / 75 * (R - L)
    bh, gap = 38, 24
    bottom = T + 3 * bh + 2 * gap
    b = []
    for t in [0, 15, 30, 45, 60, 75]:
        b.append(line(xs(t), T - 8, xs(t), bottom + 8, GRID, 1, dash="2 4", cap="butt"))
        b.append(text(xs(t), bottom + 26, str(t), 14, "middle", fill=MUTED))
    b.append(text((L + R) / 2, bottom + 52, "mean ms per expert request  (total = compute + network)", 14, "middle", fill=MUTED, italic=True))
    b.append(rect(L, 16, 16, 16, NAVY, rx=4)); b.append(text(L + 23, 25, "compute", 15, baseline="middle"))
    b.append(rect(L + 108, 16, 16, 16, SAND, STONE, 1.5, 4, DASHED)); b.append(text(L + 131, 25, "network", 15, baseline="middle"))
    for i, (name, comp, net, tot) in enumerate(rows):
        y = T + i * (bh + gap)
        b.append(text(L - 14, y + bh / 2, name, 15, "end", "600", INK, baseline="middle"))
        b.append(rect(xs(0), y, xs(comp + net) - xs(0), bh, SAND, STONE, 1.5, 6, DASHED))
        b.append(rect(xs(0), y, xs(comp) - xs(0), bh, NAVY, rx=6))
        if comp > 8:
            b.append(text(xs(comp) - 10, y + bh / 2, f"{comp:.1f}", 15, "end", "700", "#fff", baseline="middle"))
        b.append(text(xs(comp + net) + 10, y + bh / 2 - 7, f"{tot:.1f} ms", 16, "start", "700", INK, baseline="middle"))
        b.append(text(xs(comp + net) + 10, y + bh / 2 + 11, f"{comp / tot * 100:.0f}% compute", 13, "start", fill=MUTED, italic=True, baseline="middle"))
    write("roundtrip.svg", svg(W, H, b))


def warmup():
    W, H = 600, 290
    L, R, T = 112, 560, 72
    rows = [("1B-A400M", 22.4, 3.5), ("3B-A800M", 23.9, 6.6), ("Qwen 14.3B", 155.9, 62.7)]
    lo, hi = math.log10(2), math.log10(300)
    xs = lambda v: L + (math.log10(v) - lo) / (hi - lo) * (R - L)
    rh = 56
    bottom = T + 2 * rh
    b = []
    for t in [2, 5, 10, 20, 50, 100, 200]:
        b.append(line(xs(t), T - 24, xs(t), bottom + 16, GRID, 1, dash="2 4", cap="butt"))
        b.append(text(xs(t), bottom + 34, str(t), 14, "middle", fill=MUTED))
    b.append(text((L + R) / 2, bottom + 60, "per-expert server time (ms, log scale)", 14, "middle", fill=MUTED, italic=True))
    b.append(dot(L + 7, 22, 6.5, NAVY)); b.append(text(L + 20, 23, "steady (128+ tok)", 15, baseline="middle"))
    b.append(dot(L + 170, 22, 6.5, OX)); b.append(text(L + 183, 23, "cold (first 8 tok)", 15, baseline="middle"))
    for i, (name, cold, steady) in enumerate(rows):
        y = T + i * rh
        b.append(text(L - 14, y, name, 15, "end", "600", INK, baseline="middle"))
        b.append(line(xs(steady), y, xs(cold), y, AXIS, 2.5, dash="1 6"))
        b.append(dot(xs(steady), y, 8, NAVY))
        b.append(dot(xs(cold), y, 8, OX))
        b.append(text(xs(steady), y - 17, f"{steady:g}", 14, "middle", "600", NAVY))
        b.append(text(xs(cold), y - 17, f"{cold:g}", 14, "middle", "600", OX))
    write("warmup.svg", svg(W, H, b))


# ---------------------------------------------------------------- diagrams
def architecture():
    W, H = 600, 400
    b = []
    b.append(rect(50, 10, 500, 128, NAVY, rx=14))
    b.append(text(300, 42, "Central node (leader)", 21, "middle", "600", "#fff"))
    b.append(text(300, 67, "embeddings · self-attention · routers · layer norms · LM head", 14.5, "middle", fill="#d5dbe7", italic=True))
    b += box(165, 86, 270, 34, ["ExpertSlot(0..L−1) → dispatch"], PAPER, OCHRE, DOTTED, INK, 15, rx=8)
    nodes = [("gpu-0", True), ("gpu-1", True), ("cpu-0", False), ("cpu-1", False), ("cpu-2", False)]
    bw, gap = 102, 12
    x0 = (W - (5 * bw + 4 * gap)) / 2
    for i, (n, gpu) in enumerate(nodes):
        x = x0 + i * (bw + gap)
        cx = x + bw / 2
        b.append(path(f"M300,124 C300,210 {cx:.1f},220 {cx:.1f},292"))
        if gpu:
            b += box(x, 296, bw, 62, [n, "expert block"], NAVY_LIGHT, NAVY, None, NAVY, 16.5, True, MUTED)
        else:
            b += box(x, 296, bw, 62, [n, "expert block"], SAND, STONE, DASHED, INK, 16.5, True, MUTED)
    b.append(rect(160, 196, 280, 28, PAPER, rx=14))
    b.append(text(300, 211, "↓ hidden state + top-k    ↑ partial sums", 14.5, "middle", fill=MUTED, italic=True, baseline="middle"))
    b.append(rect(x0, 373, 13, 13, NAVY_LIGHT, NAVY, 1.5, 3)); b.append(text(x0 + 20, 381, "GPU node", 13.5, baseline="middle", fill=MUTED))
    b.append(rect(x0 + 100, 373, 13, 13, SAND, STONE, 1.5, 3, "3 2")); b.append(text(x0 + 120, 381, "CPU node", 13.5, baseline="middle", fill=MUTED))
    write("architecture.svg", svg(W, H, b))


def failover_pipeline():
    W, H = 600, 340
    b = []
    bw, bh = 156, 48
    r1 = 14
    for x, lab in zip([14, 222, 430], ["healthy", "suspect", "dead"]):
        if lab == "dead":
            b += box(x, r1, bw, bh, [lab], OX_LIGHT, OX, DOTTED, OX_DARK, 17, True, sw=2.2)
        elif lab == "suspect":
            b += box(x, r1, bw, bh, [lab], OCHRE_LIGHT, OCHRE, DASHED, INK, 17, True)
        else:
            b += box(x, r1, bw, bh, [lab], PAPER, NAVY, None, INK, 17, True)
    b.append(arrow(174, r1 + bh / 2, 218, r1 + bh / 2))
    b.append(arrow(382, r1 + bh / 2, 426, r1 + bh / 2))
    b.append(text(198, r1 + bh + 21, "ping times out", 14, "middle", fill=MUTED, italic=True))
    b.append(text(406, r1 + bh + 21, "indirect probe fails", 14, "middle", fill=MUTED, italic=True))
    r2 = 140
    b += box(14, r2, 268, 60, ["reassign experts", "promote backups"], NAVY_LIGHT, NAVY, None, NAVY, 16.5, True, INK)
    b += box(318, r2, 268, 60, ["elect new leader (GPU first)", "→ load dense model"], NAVY_LIGHT, NAVY, None, NAVY, 16.5, True, INK)
    b.append(path(f"M508,{r1 + bh + 2} L508,{r2 - 30} Q508,{r2 - 36} 502,{r2 - 36} L154,{r2 - 36} Q148,{r2 - 36} 148,{r2 - 30} L148,{r2 - 4}"))
    b.append(path(f"M452,{r2 - 36} L452,{r2 - 4}"))
    b.append(text(462, r2 - 13, "was leader", 14, "start", fill=MUTED, italic=True))
    r3 = 262
    b += box(14, r3, 268, 56, ["resume from last committed KV"], NAVY, NAVY, None, "#fff", 16.5, True)
    b += box(338, r3, 248, 56, ["re-admit rejoined node"], PAPER, STONE, DASHED, INK, 16.5)
    b.append(path(f"M148,{r2 + 62} L148,{r3 - 4}"))
    b.append(path(f"M452,{r2 + 62} L452,{r3 - 30} Q452,{r3 - 36} 446,{r3 - 36} L226,{r3 - 36} Q220,{r3 - 36} 220,{r3 - 30} L220,{r3 - 4}"))
    b.append(arrow(286, r3 + 28, 334, r3 + 28))
    write("failover_pipeline.svg", svg(W, H, b))


def swim():
    W, H = 560, 270
    b = []
    b += box(16, 74, 136, 54, ["node A"], NAVY_LIGHT, NAVY, None, NAVY, 18, True)
    b += box(408, 74, 136, 54, ["node B (failed)"], OX_LIGHT, OX, DOTTED, OX_DARK, 17, True, sw=2.2)
    b += box(212, 196, 136, 54, ["node C"], NAVY_LIGHT, NAVY, None, NAVY, 18, True)
    b.append(arrow(156, 101, 402, 101))
    b.append(text(280, 90, "① direct ping  ✗ timeout", 15, "middle"))
    b.append(path("M84,132 L84,213 Q84,223 94,223 L206,223"))
    b.append(text(94, 168, "② ask C to probe B", 15))
    b.append(path("M352,223 L466,223 Q476,223 476,213 L476,134"))
    b.append(text(466, 168, "③ indirect probe  ✗", 15, "end"))
    b.append(text(476, 24, "suspect → dead", 17, "middle", "600", OX, italic=True))
    b.append(text(476, 46, "after grace period", 14, "middle", fill=MUTED, italic=True))
    write("swim.svg", svg(W, H, b))


def lit_ladder():
    W, H = 210, 330
    b = [text(105, 18, "CoMoE · single device", 15, "middle", "600", MUTED, italic=True)]
    labs = [["GPU workspace", "experts in use"], ["GPU cache", "prefetched experts"], ["CPU memory", "backing store"]]
    for i, l in enumerate(labs):
        y = 36 + i * 100
        b += box(10, y, 190, 66, l, PAPER, STONE, None, INK, 16.5, True, MUTED)
        if i < 2:
            b.append(arrow(105, y + 70, 105, y + 95))
    write("lit_ladder.svg", svg(W, H, b))


def mixup_ladder():
    W, H = 400, 330
    b = []
    b.append(rect(200, 4, 196, 322, "none", NAVY, 1.8, 14, DOTTED))
    b.append(text(298, 26, "GPU-capable device", 15, "middle", "600", NAVY, italic=True))
    tiers = [["GPU workspace", "execution"], ["GPU cache", "prefetch"], ["CPU memory", "backing store"], ["Disk", "capacity only"]]
    for i, l in enumerate(tiers):
        y = 40 + i * 70
        if i == 3:
            b += box(214, y, 168, 50, l, OCHRE_LIGHT, OCHRE, DASHED, INK, 16, True, MUTED, rx=8)
        else:
            b += box(214, y, 168, 50, l, PAPER, NAVY, None, INK, 16, True, MUTED, rx=8)
        if i < 3:
            b.append(arrow(298, y + 52, 298, y + 66))
    b.append(rect(4, 96, 182, 176, "none", STONE, 1.8, 14, DOTTED))
    b.append(text(95, 118, "CPU-only device", 15, "middle", "600", MUTED, italic=True))
    b += box(16, 132, 158, 50, ["CPU memory", "execution"], PAPER, NAVY, None, INK, 16, True, MUTED, rx=8)
    b.append(arrow(95, 184, 95, 200))
    b += box(16, 206, 158, 50, ["Disk", "capacity only"], OCHRE_LIGHT, OCHRE, DASHED, INK, 16, True, MUTED, rx=8)
    write("mixup_ladder.svg", svg(W, H, b))


if __name__ == "__main__":
    failover_scaling(); budget_sweep(); roundtrip(); warmup()
    architecture(); failover_pipeline(); swim(); lit_ladder(); mixup_ladder()
