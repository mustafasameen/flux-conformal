"""figkit: Nature-style matplotlib figures that sit cleanly on slides.

Same conventions as the house `pub_style()` / `panel()` (LA Fire and aleatoric_rlvr repos):
sans type, TrueType embedding, top/right spines off, ticks out, frameless legends,
Okabe-Ito color, bold lowercase panel letter + regular-weight title. Differences for
slides: larger type, the deck's own font, and no background grid by default (Nature's
figure guide lists background gridlines under "avoid"; pass grid=True to match a paper
figure that has the faint house grid).

    import matplotlib.pyplot as plt
    from figkit import setup, panel, legend_below, emphasis, save
    pal = setup("nature")                             # default; or editorial / paper / uf
    fig, ax = plt.subplots(figsize=(11.2, 4.0))       # exact slide area in inches
    ax.bar(x, y, color=emphasis(len(x)))              # greys + one highlight
    panel(ax, "a", "Departures by hour")
    save(fig, "fig_a.png")                            # fixed size, 300 dpi, no tight crop
    s.figure("fig_a.png")                             # slidekit places it at natural size

Never call plotting code at import time: guard scripts with `if __name__ == "__main__":`
(an import once regenerated verified figures with default fonts).
"""
import os
import sys

import matplotlib as mpl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fonts  # noqa: E402
import styles  # noqa: E402

SIZES = {
    # base, title, label, tick, legend, panel letter
    "slide": (14, 15, 14, 12.5, 12.5, 18),
    "print": (8, 8.5, 8, 7, 7.5, 10),       # Nature print sizes: 5-7 pt text, 8 pt panel letters
    "poster": (22, 24, 22, 20, 20, 28),     # 36 x 48 in posters (slidekit Poster, k = 1.6)
}
_LW = {"slide": (1.0, 2.0), "print": (0.8, 1.2), "poster": (1.6, 3.2)}   # axes, data lines
_STATE = {"size": "slide", "pal": None}


def _hex(h):
    return "#" + h.lstrip("#")


def setup(style="nature", size="slide", grid=False):
    """Register the deck font with matplotlib and apply house rcParams. Returns the palette."""
    t = styles.get(style)
    family = _fonts.first_available(t["sans"])
    _fonts.register_matplotlib(family)
    base, title, label, tick, legend, _ = SIZES[size]
    lw, data_lw = _LW[size]
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "sans-serif",
        "font.sans-serif": [family, "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": family,
        "mathtext.it": f"{family}:italic", "mathtext.bf": f"{family}:bold",
        "font.size": base, "axes.titlesize": title, "axes.labelsize": label,
        "xtick.labelsize": tick, "ytick.labelsize": tick, "legend.fontsize": legend,
        "axes.titleweight": "normal", "axes.titlelocation": "left", "axes.labelpad": 5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": lw, "axes.edgecolor": "#333333",
        "axes.labelcolor": _hex(t["body"]), "text.color": _hex(t["ink"]),
        "xtick.color": "#333333", "ytick.color": "#333333",
        "xtick.labelcolor": _hex(t["body"]), "ytick.labelcolor": _hex(t["body"]),
        "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.width": lw, "ytick.major.width": lw,
        "lines.linewidth": data_lw,
        "legend.frameon": False,
        "axes.grid": grid, "grid.color": "#999999", "grid.alpha": 0.18, "grid.linewidth": 0.5,
        "axes.prop_cycle": mpl.cycler(color=[_hex(c) for c in t["categorical"]]),
        "figure.facecolor": _hex(t["bg"]), "axes.facecolor": _hex(t["bg"]),
        "savefig.facecolor": _hex(t["bg"]),
        "figure.constrained_layout.use": True,
    })
    pal = {k: _hex(v) for k, v in t.items() if isinstance(v, str) and len(v) == 6}
    pal["greys"] = [_hex(g) for g in t["greys"]]
    pal["categorical"] = [_hex(c) for c in t["categorical"]]
    pal["family"] = family
    _STATE.update(size=size, pal=pal)
    return pal


def emphasis(n, highlight=-1):
    """n colors: comparators light-to-dark grey, one highlight (matches slidekit charts)."""
    pal = _STATE["pal"] or setup()
    hl = highlight % n
    greys = pal["greys"]
    k = n - 1
    ramp = greys[len(greys) - k:] if 0 < k <= len(greys) else \
        [mpl.colors.to_hex(c) for c in mpl.colors.LinearSegmentedColormap.from_list(
            "g", [greys[0], greys[-1]])([i / max(k - 1, 1) for i in range(k)])]
    it = iter(ramp)
    return [pal["highlight"] if i == hl else next(it) for i in range(n)]


def panel(ax, letter, text="", size=None, dx=None):
    """Nature panel header: bold lowercase letter top-left, regular-weight title."""
    base = SIZES[_STATE["size"]]
    size = size or base[5]
    if dx is None and _STATE["size"] in ("slide", "poster"):
        dx = -30 if _STATE["size"] == "slide" else -46
    else:
        dx = dx or -22
    if text:
        ax.set_title(text, loc="left", fontweight="normal", pad=10)
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(dx, 12),
                textcoords="offset points", fontsize=size, fontweight="bold",
                va="bottom", ha="left", annotation_clip=False)


def legend_below(fig, ncol=None, **kw):
    """Legend under the axes with space reserved (constrained layout 'outside')."""
    handles, labels = [], []
    for ax in fig.axes:
        h, l = ax.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels and not ll.startswith("_"):
                handles.append(hh)
                labels.append(ll)
    return fig.legend(handles, labels, loc="outside lower center",
                      ncol=ncol or min(len(labels), 5), frameon=False, **kw)


def end_label(ax, x, y, text, color=None, dx=6):
    """Direct label at a line's end, instead of a legend."""
    pal = _STATE["pal"] or setup()
    ax.annotate(text, xy=(x, y), xytext=(dx, 0), textcoords="offset points", va="center",
                ha="left", color=color or pal["body"], annotation_clip=False)


def save(fig, path, dpi=300, pdf=False):
    """Save at the exact figure size (no tight crop, so type scale stays consistent)."""
    path = os.path.expanduser(str(path))
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    if pdf:
        fig.savefig(os.path.splitext(path)[0] + ".pdf")
    return path
