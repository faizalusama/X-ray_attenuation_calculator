# Improvement backlog

The shared queue for engineering and interface work, used by the owner, Codex,
Claude Code and the weekly improvement routine. Research items (XCOM adapter,
correlated uncertainty, validation datasets) live in `ROADMAP.md`; this file is
for the application itself.

**How to use it:** take the highest unclaimed item you can finish in one pull
request. Claim it under *In progress* on your branch. When the PR is opened,
move the item to *Done* with the PR link. Add new findings at the end of the
right section, with the evidence that motivated them.

## In progress

_(agent · branch · date · item)_

## Ready

### Accessibility and readability
1. **Dark theme.** The page declares `color-scheme: light` and ~100 KB of CSS
   hard-codes colours. First move colours to CSS custom properties (no visual
   change, verified by screenshots), then add a `prefers-color-scheme: dark`
   palette that passes the interface audit. Plotly figures need matching
   template colours.
2. **Fold `static/readability.css` into the base stylesheets.** It is a
   deliberate override layer from the October audit. Move each rule to its
   source and delete it there; the audit must stay at zero.
3. **Screen-reader pass on the plots.** Each Plotly figure needs a text
   summary of what it shows at the reference energy, as the materials library
   already provides.

### Performance
4. **Render off-screen plots lazily.** All 11 plots draw at load; render a plot
   when it scrolls into view (IntersectionObserver). Measure DOMContentLoaded
   and time-to-first-plot before and after.
5. **Consider a partial Plotly bundle.** The full 4.3 MB bundle (1.3 MB gzipped)
   is loaded; only scatter and heatmap traces are used. Licence and SVG export
   must be checked before swapping.

### Usability
6. **First-run guidance.** A short, dismissible tour of the three areas (system
   editor, plots, materials library) for new users; remembered locally.
7. **Keyboard shortcuts** for frequent actions (refresh, add layer, open
   library), listed in a help dialog opened with `?`.
8. **Undo for destructive edits** (remove layer, remove component).
9. **Unit-aware inputs:** accept `2 mm`, `500 µm` or `0.2 cm` typed into a
   thickness field and convert explicitly.

### Engineering
10. **Frontend tests for `static/materials.js`.** It has no Node unit tests;
    extract pure helpers (filtering, formatting) and test them like
    `tests/test_frontend.cjs`.
11. **Single source for asset stamps in exports.** SVG exports embed the
    workbench version; confirm they also record the materials-library dataset
    and backend versions used.
12. **CI does not notice upstream releases until the next push.** CI installs
    `.[dev]` (`xraydb>=4.5.8,<5`, unpinned) only on push and pull request.
    XrayDB 4.6.0 and 4.6.1 (released 2026-11-09) broke a test on
    `interface-refresh`, whose last CI run (2026-10-26) stayed green. A weekly
    scheduled CI run, or a job that installs `requirements-lock.txt` beside the
    unpinned one, would separate "upstream moved" from "our change broke it".
    Workflow changes are the owner's decision.
13. **The documented mean transmitted energy is not bit-reproducible across
    CPUs.** `physics.py` forms the spectral means with `np.dot`, which OpenBLAS
    dispatches to a CPU-specific kernel. On an AVX-512 machine (numpy 2.5.5 and
    2.5.3, scipy-openblas 0.3.34, Python 3.13, XrayDB 4.5.8 or 4.6.2),
    `examples/borosilicate-multilayer.json` gives `mean_energy_out_keV`
    44.189562006464314 with the default kernel and with
    `OPENBLAS_CORETYPE=SkylakeX` or `Prescott`, but the documented
    44.18956200646431 with `Haswell` or `Sandybridge` (1 ulp apart).
    Transmission and target thickness scale were identical under all four.
    Replacing the three `np.dot` reductions with `math.fsum` makes the result
    hardware-independent but yields 44.189562006464314, so it would move the
    value in `docs/VALIDATION.md` and `examples/verified-example-result.json`
    by 1 ulp: a deliberate, documented physics-output change for the owner to
    decide. Until then, reproduce the reference with
    `OPENBLAS_CORETYPE=Haswell`.
14. **`tools/manifest.py` records the interface audit report and reorders on
    Linux.** `tools/ui_audit.py` writes `ui-audit-report.json` to the project
    root; it is git-ignored but not in `tools/_tree.py`'s exclusions, so after
    an audit `manifest.py verify` reports it as added and `write` records it.
    `project_files` sorts `Path` objects, which compare case-insensitively on
    Windows and case-sensitively on POSIX, so `write` on Linux moves `LICENSE`,
    `README.md` and similar lines (digests unchanged). Fix: exclude the report
    name and sort by `as_posix().lower()` (or `casefold()`), with a test.

## Done

- 2026-11-13 · Claude routine · `claude/routine-2026-11-13-xraydb-46-compat` ·
  `test_edge_brackets_cover_actual_elam_knots_for_all_supported_elements`
  failed under XrayDB 4.6.x, which stores array columns lzma-compressed; the
  test now decodes them with `XrayDB.unpack` when present (JSON on 4.5.x).
  Computed outputs for `examples/borosilicate-multilayer.json` are
  bit-identical under 4.5.8 and 4.6.1 apart from the recorded version.

- 2026-10-26 · Claude · `interface-refresh` · WCAG 2.2 AA round 1: contrast
  53→0, text under 12 px 51→0, targets under 24 px 71→0; skip link; gzip and
  versioned caching; content-hash asset stamps; CI interface audit.
- 2026-09-25 · Codex · `materials-library` · PNNL-15870 Rev. 2 import (359
  materials), responsive workspace, plot presentation.
- 2026-09-21 · Claude · `materials-library` · materials library browser and
  landscape view.
