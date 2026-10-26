"""Shared matplotlib typography, physical dimensions, and manuscript figure export.

Render at the intended column width to preserve point-sized text and markers.
For plotnine, use figures.plotnine_style.
"""
from __future__ import annotations
import json
import os
import warnings
from pathlib import Path


_REPO = next((_p for _p in Path(__file__).resolve().parents
              if (_p / "data_paths.py").exists() and (_p / "colors.py").exists()), None)
if _REPO is None:
    raise RuntimeError(f"repo root not found above {Path(__file__).resolve()}")


import matplotlib
import matplotlib.pyplot as plt
from matplotlib.text import Text

# --------------------------------------------------------------------------- #
# Physical dimensions
# --------------------------------------------------------------------------- #
CM = 1.0 / 2.54  # centimeters -> inches

# Standard final figure widths (journal columns), in inches.
W_COL1 = 8.7 * CM          # one column      = 8.7 cm  = 3.425 in
W_COL15 = 11.4 * CM        # intermediate    = 11.4 cm = 4.488 in
W_COL2 = 17.8 * CM         # two column      = 17.8 cm = 7.008 in

WIDTHS = {"one_col": W_COL1, "intermediate": W_COL15, "two_col": W_COL2}

# --------------------------------------------------------------------------- #
# Typography hierarchy (points, at final placed size)
# --------------------------------------------------------------------------- #
# Body text is kept inside a 2 pt band (8-9 pt) so every figure satisfies the project rule
# "all text elements within 2 pt of the largest font used in the figure". Panel letters are
# a deck/label element (bold, added in PowerPoint) and are EXEMPT from that rule.
FS = {
    "letter":     9,   # panel letters (bold) — deck element, exempt from the 2 pt-spread rule
    "title":       9,   # figure-level title (rare) — capped at subtitle to stay within 2 pt
    "subtitle":    9,   # axis / short panel title
    "axis":        8,   # axis labels
    "cbar_label":  8,   # colorbar label
    "cell":        8,   # heatmap / confusion-matrix cell text
    "tick":        8,   # tick labels
    "legend":      8,   # legend text + title
    "cbar_tick":   8,   # colorbar tick labels
    "annot":       8,   # statistical / general annotations
}

FONT_MIN, FONT_MAX = 6, 12  # allowed absolute visible-text range at final size
MAX_SPREAD_PT = 2           # max within-figure spread among body text (excl. panel letters)

# Standardization-exploration overrides, driven by tools/render_std_explore.sh. Both are
# unset in a normal render, so the shipped figures are unaffected.
_STD_FONT_PT = float(os.environ["FIG_STD_FONT_PT"]) if os.environ.get("FIG_STD_FONT_PT") else None
if _STD_FONT_PT is not None:
    # Mutated in place, never rebound: cm_plotnine reads FS["cell"] and FS["annot"] at import
    # time, so a replacement dict would leave confusion-matrix cell text at the old size.
    FS.update(dict.fromkeys(FS, _STD_FONT_PT))


def std_size():
    """Parse FIG_STD_SIZE="WxH" (inches) into a (width, height) pair, or None when unset."""
    spec = os.environ.get("FIG_STD_SIZE")
    if not spec:
        return None
    w, _, h = spec.lower().partition("x")
    return float(w), float(h)


def std_panel():
    """Parse FIG_STD_PANEL="l,b,w,h" into a data-axes rectangle in inches measured from the
    bottom-left of the canvas, or None when unset."""
    spec = os.environ.get("FIG_STD_PANEL")
    if not spec:
        return None
    l, b, w, h = (float(v) for v in spec.split(","))
    return l, b, w, h


def place_panel(fig):
    """Put ``fig``'s single data axes on the FIG_STD_PANEL rectangle, so panels assembled
    side by side share one internal plot box. No-op, returning False, when FIG_STD_PANEL
    is unset or the figure has more than one data axes.

    A figure with several data axes (facets, subplot grids) is left alone with a warning.
    Colourbar axes are excluded from that count and never moved, so a rectangle must leave
    room for one. A locked aspect (coord_fixed, aspect_ratio) cannot honour an arbitrary
    rectangle and is dropped. Any layout engine is frozen after one draw, because
    constrained and plotnine layout both re-solve axes positions and would undo this.
    """
    rect = std_panel()
    if rect is None:
        return False
    data_axes = [a for a in fig.axes
                 if a.get_label() != "<colorbar>" and getattr(a, "_colorbar", None) is None]
    if len(data_axes) != 1:
        warnings.warn(f"FIG_STD_PANEL ignored: {len(data_axes)} data axes on this figure; "
                      "only a single-axes panel is repositioned.", stacklevel=2)
        return False
    ax = data_axes[0]
    fig.canvas.draw()                    # let the layout engine place the furniture once
    fig.set_layout_engine("none")
    ax.set_aspect("auto")
    ax.set_box_aspect(None)
    w_in, h_in = fig.get_size_inches()
    l, b, w, h = rect
    ax.set_position([l / w_in, b / h_in, w / w_in, h / h_in])
    return True


_STYLE_PATH = Path(__file__).with_name("paper.mplstyle")
_REPO_ROOT = _REPO


def std_stem(path_stem):
    """Remap an output stem into $FIG_STD_ROOT when that is set, mirroring the path relative
    to the repo root, so standardized renders never overwrite a script's own outputs."""
    root = os.environ.get("FIG_STD_ROOT")
    if not root:
        return Path(path_stem)
    p = Path(path_stem)
    try:
        rel = p.resolve().relative_to(_REPO_ROOT)
    except ValueError:
        rel = Path(p.name)
    out = Path(root)
    if not out.is_absolute():
        out = _REPO_ROOT / out
    return out / rel


def apply_style() -> None:
    """Load the shared matplotlib rcParams. Call once at the top of a plotting script."""
    plt.style.use(str(_STYLE_PATH))
    if _STD_FONT_PT is not None:
        # paper.mplstyle carries its own sizes, so text that falls through to an rc default
        # would keep the shipped size while text sized from FS moved.
        plt.rcParams.update(dict.fromkeys(
            ("font.size", "axes.titlesize", "axes.labelsize", "xtick.labelsize",
             "ytick.labelsize", "legend.fontsize", "legend.title_fontsize",
             "figure.titlesize"), _STD_FONT_PT))


# --------------------------------------------------------------------------- #
# Reusable element helpers
# --------------------------------------------------------------------------- #
def format_colorbar(cbar, label=None):
    """Apply the shared colorbar typography (label and ticks both 8 pt)."""
    if label is not None:
        cbar.set_label(label, fontsize=FS["cbar_label"])
    elif cbar.ax.get_ylabel():
        cbar.ax.yaxis.label.set_size(FS["cbar_label"])
    cbar.ax.tick_params(labelsize=FS["cbar_tick"])
    return cbar


# --------------------------------------------------------------------------- #
# Auditing
# --------------------------------------------------------------------------- #
def audit_text(fig):
    """Recursively collect every visible matplotlib Text on ``fig``.
    Returns list of dicts: {text, fontsize_pt, kind}. Empty/whitespace text skipped."""
    out = []
    for t in fig.findobj(Text):
        try:
            s = t.get_text()
        except Exception:
            continue
        if not s or not str(s).strip():
            continue
        if not t.get_visible():
            continue
        out.append({
            "text": str(s)[:40],
            "fontsize_pt": round(float(t.get_fontsize()), 2),
            "kind": type(t).__name__,
            "weight": str(t.get_fontweight()),
        })
    return out


def _is_panel_letter(e):
    """A single uppercase A-Z drawn bold = panel letter; exempt from the 2 pt-spread rule."""
    s = e["text"].strip()
    return len(s) == 1 and s.isalpha() and s.isupper() and e.get("weight") in ("bold", "heavy")


def spread_violation(entries, max_spread=MAX_SPREAD_PT):
    """Return (spread_pt, offending_entries) for body text (panel letters excluded).
    spread = max - min font size; offending = entries below max-`max_spread`."""
    body = [e for e in entries if not _is_panel_letter(e)]
    if len(body) < 2:
        return 0.0, []
    sizes = [e["fontsize_pt"] for e in body]
    spread = round(max(sizes) - min(sizes), 2)
    if spread <= max_spread:
        return spread, []
    floor = max(sizes) - max_spread
    return spread, [e for e in body if e["fontsize_pt"] < floor]


def emit_audit(fig, path_stem):
    """When env FIG_AUDIT is set, write ``<stem>.audit.json`` with every Text size on
    ``fig`` and any 6-12 pt violations. No-op otherwise. Returns the violations list."""
    if not os.environ.get("FIG_AUDIT"):
        return []
    entries = audit_text(fig)
    bad = [e for e in entries if not (FONT_MIN <= e["fontsize_pt"] <= FONT_MAX)]
    spread, spread_bad = spread_violation(entries)
    p = Path(str(path_stem) + ".audit.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(
        {"stem": str(path_stem), "size_in": [round(float(v), 3) for v in fig.get_size_inches()],
         "n_text": len(entries), "violations": bad,
         "spread_pt": spread, "max_spread_pt": MAX_SPREAD_PT, "spread_violations": spread_bad,
         "all": entries}, indent=2))
    if bad:
        warnings.warn(f"[FIG_AUDIT] {Path(path_stem).name}: {len(bad)} text outside "
                      f"[{FONT_MIN},{FONT_MAX}] pt: "
                      + ", ".join(f"{e['text']!r}={e['fontsize_pt']}" for e in bad[:6]), stacklevel=2)
    if spread_bad:
        warnings.warn(f"[FIG_AUDIT] {Path(path_stem).name}: body-text spread {spread} pt > "
                      f"{MAX_SPREAD_PT} pt; too-small: "
                      + ", ".join(f"{e['text']!r}={e['fontsize_pt']}" for e in spread_bad[:6]), stacklevel=2)
    return bad


# --------------------------------------------------------------------------- #
# Saving without silently changing physical size
# --------------------------------------------------------------------------- #
def save_figure(fig, path_stem, width_class=None, target_w_in=None,
                formats=("png",), dpi=600, tight=False):
    """Save at the requested physical width, preserving aspect ratio and point sizes.

    600-dpi PNG unless `formats` asks for more; `tight=True` crops to content and may change
    the saved dimensions. Returns the canvas (width_in, height_in), not the measured image.
    """
    std = std_size()
    if std is not None:
        # An exact width and height, rather than the width-driven proportional scale below.
        target_w_in = std[0]
        fig.set_size_inches(*std)
    else:
        if target_w_in is None and width_class is not None:
            target_w_in = WIDTHS[width_class]
        if target_w_in is not None:
            w0, h0 = fig.get_size_inches()
            scale = target_w_in / w0
            fig.set_size_inches(target_w_in, h0 * scale)

    path_stem = std_stem(path_stem)  # non-destructive redirect if FIG_STD_ROOT is set
    path_stem.parent.mkdir(parents=True, exist_ok=True)
    place_panel(fig)  # no-op unless FIG_STD_PANEL pins the data rectangle
    emit_audit(fig, path_stem)  # env-gated self-check of Text sizes at final physical size
    save_kw = {}
    if tight:
        warnings.warn(
            "save_figure(tight=True): bbox_inches='tight' may change the physical width "
            "away from the intended value; verify the reported width below.", stacklevel=2)
        save_kw["bbox_inches"] = "tight"

    for ext in formats:
        d = None if ext in ("pdf", "svg") else dpi
        fig.savefig(path_stem.with_suffix(f".{ext}"), dpi=d, **save_kw)

    final = tuple(round(float(v), 3) for v in fig.get_size_inches())
    if target_w_in is not None and not tight and abs(final[0] - target_w_in) > 0.02:
        warnings.warn(f"final width {final[0]} in != target {target_w_in:.3f} in", stacklevel=2)
    return final


# --------------------------------------------------------------------------- #
# Self-test
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    apply_style()
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot([0, 1], [0, 1])
    ax.set_xlabel("x label"); ax.set_ylabel("y label"); ax.set_title("panel title")
    ax.legend(["series"], title="legend")
    ax.text(0.5, 0.5, "annotation", fontsize=FS["annot"])
    print("audit_text ->")
    for e in audit_text(fig):
        print("  ", e)
    import tempfile, os
    stem = os.path.join(tempfile.gettempdir(), "figstyle_selftest")
    size = save_figure(fig, stem, width_class="one_col")
    print("saved one_col size (in):", size, "-> expect width ~3.425")

    # place_panel: the rectangle must land exactly even against a layout engine that
    # re-solves positions, and a multi-axes figure must be left alone.
    os.environ["FIG_STD_PANEL"] = "1.0,0.75,1.4,1.4"
    f2, a2 = plt.subplots(figsize=(3.5, 2.5), layout="constrained")
    a2.imshow([[1, 2], [3, 4]]); a2.set_aspect("equal")
    assert place_panel(f2)
    w2, h2 = f2.get_size_inches()
    got = [round(v, 4) for v in (a2.get_position().x0 * w2, a2.get_position().y0 * h2,
                                 a2.get_position().width * w2, a2.get_position().height * h2)]
    assert got == [1.0, 0.75, 1.4, 1.4], got
    f3, a3 = plt.subplots(1, 2)
    before = [a.get_position().bounds for a in a3]
    assert not place_panel(f3) and [a.get_position().bounds for a in a3] == before
    del os.environ["FIG_STD_PANEL"]
    assert not place_panel(f2)
    print("place_panel self-check OK:", got)
