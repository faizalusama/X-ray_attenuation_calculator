# Improvement backlog

## In progress
- Owner review of draft PR7; publishing approval remains pending.
- Claude, claude/web-version, 2026-12-10: 1.1.0 website build check and release checklist. Publishing stays with the owner.

## Queue

Unclaimed findings carried over on 11 December 2026 from pull requests #8 and
#2, which were superseded by #7 and are to be closed. Each was rechecked against
`claude/web-version` and still applies. Items 1-3 need an owner decision first.

1. **CI does not notice upstream releases until the next push** (from #8). CI
   installs `.[dev]` with `xraydb>=4.5.8,<5` unpinned, and runs only on push,
   pull request and manual dispatch. XrayDB 4.6.0 and 4.6.1 (released
   2026-11-09) broke a test on `interface-refresh` while its last CI run
   stayed green. A weekly scheduled run, or a job that installs
   `requirements-lock.txt` beside the unpinned one, would separate "upstream
   moved" from "our change broke it". Workflow changes are the owner's decision.
2. **The documented mean transmitted energy is not bit-reproducible across
   CPUs** (from #8). `physics.py` forms the spectral means with `np.dot`, which
   OpenBLAS dispatches to a CPU-specific kernel. On an AVX-512 machine (numpy
   2.5.5 and 2.5.3, scipy-openblas 0.3.34, Python 3.13, XrayDB 4.5.8 or 4.6.2),
   `examples/borosilicate-multilayer.json` gave `mean_energy_out_keV`
   44.189562006464314 with the default kernel and with
   `OPENBLAS_CORETYPE=SkylakeX` or `Prescott`, but the documented
   44.18956200646431 with `Haswell` or `Sandybridge` (1 ulp apart).
   Transmission and target thickness scale were identical under all four.
   Replacing the three `np.dot` reductions with `math.fsum` makes the result
   hardware-independent but yields 44.189562006464314, so it would move the
   value in `docs/VALIDATION.md` and `examples/verified-example-result.json`
   by 1 ulp: a deliberate, documented physics-output change for the owner to
   decide. Until then, reproduce the reference with `OPENBLAS_CORETYPE=Haswell`.
3. **`tools/manifest.py` can record audit reports and reorders on Linux**
   (from #8). `tools/ui_audit.py` and `tools/workspace_ui_audit.py` write their
   reports to the project root by default. They are git-ignored but not in
   `tools/_tree.py`'s exclusions, so after an audit `manifest.py verify`
   reports them as added and `write` records them. `project_files` sorts
   `Path` objects, which compare case-insensitively on Windows and
   case-sensitively on POSIX, so `write` on Linux moves `LICENSE`, `README.md`
   and similar lines (digests unchanged). Fix: exclude the report names and
   sort by `as_posix().lower()` (or `casefold()`), with a test.
4. **Preserve useful scroll positions between analysis views** (from #2).
   Switching from a deeply scrolled plot to a shorter tab can initially hide
   its introduction. Restore a per-view scroll position or bring the newly
   selected panel's heading into view, scoped so that it cannot hide the
   library's nested panels. Reproduce on the current workspace first.
5. **Complete manual accessibility verification** (from #2). The automated
   audits report their unmeasured gradient, transparency and SVG text
   contrast. Verify plot descriptions with a screen reader, and check which
   populated states the audits still do not cover.

## Completed
- Claude, 2026-12-10: standalone SVG export of the selected powder diffraction peak. See WORK_PLAN.md.
- Codex, 2026-12-10: structured CSV export of all calculated powder peak groups. See WORK_PLAN.md.
- Codex, 2026-12-09: keyboard selector and native-value readout for powder diffraction peaks. See WORK_PLAN.md.
- Codex, 2026-12-09: standalone SVG export of the selected PDF comparison sample and its curve legend. See WORK_PLAN.md.
- Codex, 2026-12-07: keyboard comparison of paired G(r) values and effective Qmax values. See WORK_PLAN.md.
- Codex, 2026-12-06: clear stale file import messages after edits in Guinier and both PDF tools. See WORK_PLAN.md.
- Codex, 2026-12-05: shared local CSV import for the PDF transform. See WORK_PLAN.md.
- Codex, 2026-12-03: local normalized S(Q) CSV import for the PDF Qmax comparison. See WORK_PLAN.md.
- Codex, 2026-11-27: standalone SVG downloads for the Guinier and tomography probes. See WORK_PLAN.md.
- Codex, 2026-11-25: local Guinier CSV import and direct links to technique families. See WORK_PLAN.md.
- Codex, 2026-11-24: S8 Guinier observation probe, S9 tomography view probe and G1 technique field checks. See WORK_PLAN.md.
- Codex, 2026-11-24: validated guide accessibility and S7 reference cases.
- Codex, 2026-11-21: searchable technique guide, six interactive diagrams and orthographic tomography views. See WORK_PLAN.md.
- Codex, 2026-11-19: PDF Qmax comparison, SAXS Guinier fit and parallel-beam
  tomography sampling in the unpublished PR7 workspace. See WORK_PLAN.md.
- Codex, codex/workbench-design, 2026-11-17: unified light and dark
  workbench styling, rotatable 3D detector, and clearer technique diagrams.
- Codex, 2026-11-17: D2 optics angle/depth probe and D3 PDF interval/sample
  diagram with shared keyboard controls and exports (I2).
- Codex, codex/live-technique-schematics, 2026-11-17: detector and tomography
  schematics, bidirectional keyboard sliders, exact values and SVG export.
- Codex, 2026-11-16: detector Q coverage, transmission tomography ray
  normalization and technique guide (S1–S3). See WORK_PLAN.md for the
  next PDF, SAXS and tomography tasks.
- Codex coordinator, claude/web-version, 2026-11-14: WORK_PLAN layout, compact
  dashboard, source evidence, XrayDB test compatibility and combined audit;
  repaired mode states and phone legend clipping. Unpublished; owner review open.
- Codex, claude/web-version, 2026-11-01: handoff features 1–15, separate commits,
  native/browser checks and populated light/dark interface audits. Unpublished.
