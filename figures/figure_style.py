"""Shared typography + physical-dimension helpers for ToxSynFilter manuscript figures.

Design goal: every Python-generated panel is rendered at the *physical width it will be
placed at* (one of three standard column widths) with a single typography hierarchy, so
that when the user assembles panels in PowerPoint/Illustrator at ~100% scale, all text
reads consistently at 6-12 pt. Covers matplotlib/seaborn figures; plotnine figures use
``figures.plotnine_style``.

Nothing here changes data, colors, labels, limits, or ordering — only fonts, physical
size, and save behavior.
"""
from __future__ import annotations
import json
import os
import warnings
from pathlib import Path


def _find_repo_root():
    """Repo root, located by marker files rather than a fixed number of parent hops.

    Both markers are tracked at the repo root and ship in the release bundle, so this
    keeps resolving correctly if the script moves between directory levels. The old
    fixed-hop form silently retargeted every path it built, with no error.
    """
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "data_paths.py").exists() and (parent / "colors.py").exists():
            return parent
    raise RuntimeError(f"repo root not found above {here}")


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

_STYLE_PATH = Path(__file__).with_name("paper.mplstyle")
_REPO_ROOT = _find_repo_root()


def std_stem(path_stem):
    """If env FIG_STD_ROOT is set, remap an output stem into that separate directory
    tree (mirroring the path relative to the repo root), so standardized renders never
    overwrite a script's original outputs. Otherwise return the stem unchanged."""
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


# --------------------------------------------------------------------------- #
# Reusable element helpers
# --------------------------------------------------------------------------- #
def panel_label(target, letter, x=-0.18, y=1.02, **kw):
    """Add a bold panel letter. ``target`` may be an Axes (label placed in axes coords)
    or a Figure (label placed in figure coords, x/y then interpreted as figure fraction)."""
    opts = dict(fontsize=FS["letter"], fontweight="bold", va="bottom", ha="left")
    opts.update(kw)
    if isinstance(target, plt.Axes):
        return target.text(x, y, letter, transform=target.transAxes, **opts)
    # Figure
    fx = 0.01 if x < 0 else x
    fy = 0.98 if y > 1 else y
    return target.text(fx, fy, letter, transform=target.transFigure, **opts)


def format_colorbar(cbar, label=None):
    """Apply the shared colorbar typography (label and ticks both 8 pt)."""
    if label is not None:
        cbar.set_label(label, fontsize=FS["cbar_label"])
    elif cbar.ax.get_ylabel():
        cbar.ax.yaxis.label.set_size(FS["cbar_label"])
    cbar.ax.tick_params(labelsize=FS["cbar_tick"])
    return cbar


def format_heatmap_text(ax, cell_fs=None, tick_fs=None):
    """Size heatmap tick labels and any existing in-axes annotation Text (cell values).
    Does not add or remove annotations; only sets their font size."""
    cell_fs = cell_fs or FS["cell"]
    tick_fs = tick_fs or FS["tick"]
    ax.tick_params(labelsize=tick_fs)
    for t in ax.texts:  # seaborn/imshow cell annotations are Axes.texts
        t.set_fontsize(cell_fs)
    return ax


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


def check_text_sizes(fig, lo=FONT_MIN, hi=FONT_MAX, warn=True):
    """Return the subset of audit_text() entries whose fontsize is outside [lo, hi].
    Note: reports the *nominal* (rendered-at-current-figsize) point size. Render the
    figure at its final physical width before calling so this equals the placed size."""
    bad = [e for e in audit_text(fig) if not (lo <= e["fontsize_pt"] <= hi)]
    if bad and warn:
        warnings.warn(
            f"{len(bad)} text element(s) outside [{lo},{hi}] pt: "
            + ", ".join(f"{e['text']!r}={e['fontsize_pt']}pt" for e in bad[:8]),
            stacklevel=2,
        )
    return bad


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


def audit_pdf_fontsizes(pdf_path):
    """Best-effort: extract per-character font sizes from a saved PDF (points).
    Returns sorted unique sizes, or None if pdfminer.six is not installed."""
    try:
        from pdfminer.high_level import extract_pages
        from pdfminer.layout import LTChar
    except Exception:
        return None
    sizes = set()
    for page in extract_pages(str(pdf_path)):
        for el in page:
            for line in getattr(el, "_objs", []) or []:
                for ch in getattr(line, "_objs", []) or []:
                    if isinstance(ch, LTChar):
                        sizes.add(round(ch.size, 1))
    return sorted(sizes)


# --------------------------------------------------------------------------- #
# Saving without silently changing physical size
# --------------------------------------------------------------------------- #
def save_figure(fig, path_stem, width_class=None, target_w_in=None,
                formats=("png",), dpi=600, tight=False):
    """Render ``fig`` at an exact physical width and save a 600-dpi PNG.

    PNG only by default. PDF emission was removed repo-wide on request; pass
    ``formats=("pdf", "png")`` explicitly if a vector copy is needed for a one-off.

    The canvas is resized with its aspect preserved to hit ``target_w_in`` (or the
    width for ``width_class``); text and marker sizes remain in points. ``tight=False``
    preserves that canvas size. Explicit ``tight=True`` is accepted with a warning and
    uses bbox_inches='tight', which may change the saved image dimensions.

    Returns the final canvas (width_in, height_in), not measured saved-image dimensions.
    """
    if target_w_in is None and width_class is not None:
        target_w_in = WIDTHS[width_class]
    if target_w_in is not None:
        w0, h0 = fig.get_size_inches()
        scale = target_w_in / w0
        fig.set_size_inches(target_w_in, h0 * scale)

    path_stem = std_stem(path_stem)  # non-destructive redirect if FIG_STD_ROOT is set
    path_stem.parent.mkdir(parents=True, exist_ok=True)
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
    panel_label(ax, "A")
    ax.text(0.5, 0.5, "annotation", fontsize=FS["annot"])
    print("audit_text ->")
    for e in audit_text(fig):
        print("  ", e)
    bad = check_text_sizes(fig, warn=False)
    print(f"outside [6,12] pt (before width scaling): {[b['text']+'='+str(b['fontsize_pt']) for b in bad]}")
    import tempfile, os
    stem = os.path.join(tempfile.gettempdir(), "figstyle_selftest")
    size = save_figure(fig, stem, width_class="one_col")
    print("saved one_col size (in):", size, "-> expect width ~3.425")
    # audit_pdf_fontsizes needs a PDF, which save_figure no longer writes by default.
    save_figure(fig, stem, width_class="one_col", formats=("pdf",))
    print("pdf font sizes:", audit_pdf_fontsizes(stem + ".pdf"))
