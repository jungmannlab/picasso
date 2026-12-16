# Picasso: notes for Claude

Picasso is a Python package and set of Qt GUIs (Localize, Render, Filter,
Design, Simulate, Average, SPINNA, nanoTRON) for DNA-PAINT / SMLM analysis. Read
`CONTRIBUTING.rst` before changing public code: it is the binding guide
for public names, functions on localizations, and progress reporting.
This file adds the conventions that are not written down there.

## Language and style

- American spelling everywhere: code, docstrings, GUI text, docs,
  changelog, tests (neighbor, color, center, gray, analyze, behavior,
  labeled, modeling, license). Grep touched files for British forms
  before finishing; leave untouched text alone.
- Format with Ruff (version pinned in `.pre-commit-config.yaml` and
  `.github/workflows/main.yml`; bump both together), line length 79.
  CI runs `ruff format --check .`, so format every touched Python file.
- Docstrings are numpydoc.
  - GUI code (`picasso/gui/*`, `lib_qt.py`): repair broken docstrings
    only; don't add docstrings to Qt boilerplate.
  - Overrides inherit the base docstring; trivial properties state the
    return value in the summary line; private `_helpers` need no
    Parameters/Returns sections.
  - Citing a paper means a `References` section, Nature style plus the
    DOI on its own line. Verify citations (Crossref), never from memory.
  - "Default is X" in a parameter description must match the signature
    (`tests/test_docstring_defaults.py`).
- User-facing text (docs, public docstrings, tooltips, changelog)
  describes what a method does qualitatively and cites only published
  results. Numbers from your own verification runs belong in tests.

## Public API

- The public API is each module's `__all__`, in page order (it is the
  order of the API docs). New public functions must be added to it.
  `picasso.fitting` submodules are reference-only, except
  `picasso.fitting.precision`.
- Public names follow the two-minor-release deprecation cycle via
  `picasso.deprecation`; `tests/test_stability.py` checks snapshots,
  regenerated with `python tests/regen_stability_snapshots.py`.
- Features new in 1.0 were never released: change them outright, with
  no deprecations, legacy readers or changelog "changes". The last
  0.11 baseline is commit `b710715f`; check a name with
  `git grep -F "<name>" b710715f -- picasso` before adding compat code.
- A breaking change to a name that existed in 0.11 goes into both
  `docs/migration.rst` (old -> new) and a short bullet in the
  changelog's backward-incompatible section.
- CLI options are kebab-case, named after the Python parameter. Renamed
  options stay as hidden aliases in `__main__._RENAMED_OPTIONS` until 2.0.

### Argument conventions

- Localizations and metadata: `f(locs, info, *, ...)`; processing steps
  return the complete metadata (`lib.append_metadata`,
  `lib.step_info`). See CONTRIBUTING, enforced by
  `tests/test_locs_info_api.py`.
- Progress: one `progress: lib.Progress | Literal["console"] | None = None`
  argument (`lib.tracked_progress`, `lib.start_phase`). See
  CONTRIBUTING, enforced by `tests/test_progress_api.py`.
- Spreading work over cores is always `parallel` (never `multiprocess`,
  `threaded`, `asynch`); the docstring says threads vs processes.
  `abort_callback`, where offered, must work on every code path.
- Lengths are in nm everywhere (file format 1.0, `picasso_format`
  attribute). Detector-grid quantities stay in camera pixels: box size,
  ROIs, spline knots, registration transforms, sCMOS maps, `bg`.
  Pre-1.0 files are converted by `picasso/legacy.py`.
- The size of a circular pick is the diameter in every public function
  (`pick_size` / `pick_diameter`); private helpers may use the radius.
- Identification takes `IdentificationParameters(method=NetGradient(...)
  | WaveletParameters(...), ...)`; no dicts.
- Shared logic used by both GUI and CLI is a public, documented function
  in the core module, not a `_private` helper.

### Design

- Reuse existing kernels (e.g. `splinefit._eval_spline_3d`) instead of
  writing parallel versions; write a new one only if a measurement shows
  it is needed.
- Put code in the module it belongs to, even if that means moving shared
  helpers (re-import moved names so call sites only change by name).
- Ports of published methods use the paper's algorithm and parameters as
  default; variants are opt-in and marked as such. Credit a colleague's
  ported code in the public function's docstring only.
- Analysis defaults: the physically safe, assumption-free option; state
  the assumption of the riskier one in its tooltip/docstring.

## GUI

- New Render windows and dialogs go into `picasso/gui/render.py`, not a
  new `gui/render_<feature>.py`.
- No new top-level menus; add actions to the most fitting existing menu.
- Long operations: snapshot inputs on the GUI thread, compute in
  `lib_qt.run_task` (worker thread + Cancel), never touch widgets in the
  worker.
- Render actions that change `view.locs` run inside
  `with self.undo_step("<label>")` (`picks=True` / `points=True` for
  overlays, or the `records_undo_step` decorator) and assign new columns
  instead of writing into existing arrays. AST guards in
  `tests/test_gui_render_undo.py` enforce this.
- Method selectors: descriptive names ("B-spline wavelet", not
  "Izeddin 2012"); show only the selected method's widgets; save only the
  parameters of the method actually run.
- New dialogs don't duplicate settings that Localize's Parameters dialog
  already holds (box size, min. net gradient, estimator, GPU,
  magnification factor); read them from there.
- New "ask before ..." / notification settings default to off.
- Use `lib_qt.wait_cursor()` instead of setting Qt's wait cursor directly
  (Qt's wait cursor crashes on recent macOS).

## Plugins

- Only the plugin hooks and the public Python API are stable; window
  attributes are not.
- Plugin documentation is the module docstring (no docs/*.rst page).
- Plugins should keep working on both Picasso 0.11 and 1.0 (many users
  have not updated); branch on `int(__version__.split(".")[0]) >= 1`.

## Running code and tests

- Picasso writes `~/.picasso/settings.yaml` on ordinary calls. Run ad-hoc
  scripts and CLI commands with `HOME` set to a scratch folder
  (`tests/conftest.py` does the same for tests).
- The full test suite is slow (thousands of tests, many GUI). Run only the
  test files covering what you changed, plus `tests/test_stability.py`
  when public names change; use `pytest -n <N>` (xdist) for several files.
- Tests run offscreen; `tests/conftest.py` fails any test that opens a
  modal dialog, so stub dialogs with monkeypatch.
- GPU tests skip without CUDA; `tests/test_render_gpu.py` needs `wgpu`.
- On macOS with Accelerate-backed NumPy, "encountered in matmul"
  RuntimeWarnings are spurious; ignore them when triaging warnings.
- Update `changelog.md` for user-visible changes.
