---
name: update-examples-docs
description: >-
  ALWAYS activate this skill whenever adding, modifying, or removing any feature,
  API, mobject, animation, VFX, CLI flag, bugfix, or web editor capability in
  manimlib, native/, or examples/index.html. Ensures examples/docs/
  (docs_content.js, docs_examples.js, and api_reference.json) AND the browser
  Pyodide wheels (examples/browser_wasm/dist/wheels/) stay completely up to date
  and synchronized with the codebase.
---

# Always Update `examples/docs/` and Browser Wheels

Whenever you add, change, or remove code in `manimlib/`, `native/`, or the web editor (`examples/index.html`), you **MUST** update the documentation under `examples/docs/` and rebuild the browser Pyodide wheels before finishing the task.

## Checklist

1. **Documentation Guide (`examples/docs/docs_content.js`)**
   - Update existing sections or add new sections in `DOCS_SECTIONS` describing the new ManimGL APIs, CLI flags, presets, VFX, layout/reactive/CSS systems, or web editor controls.
   - Update `QUICKSTART_STEPS` if a prominent new toolbar button, panel, or workflow was added to the web editor.
   - Update the `"whats-new"` comparison table when major engine capabilities are added.
   - Keep all user-facing text in English (matching the rest of `docs_content.js`).

2. **Interactive Examples (`examples/docs/docs_examples.js`)**
   - For every major new feature, add a runnable, self-contained example project to `DOCS_EXAMPLES` with a unique `"example:..."` ID and embed it in `docs_content.js` with `<div class="doc-example" data-example-id="example:..."></div>`.
   - Every example must be 100% pure native ManimGL Python code (the web editor transforms it automatically).

3. **API Reference (`examples/docs/api_reference.json`)**
   - Regenerate `examples/docs/api_reference.json` whenever public classes, functions, methods, or docstrings in `manimlib` change:
     ```powershell
     .venv\Scripts\python.exe examples/scripts/generate_api_reference.py
     ```
   - Verify the script succeeds cleanly and includes the newly exported symbols from `manimlib/__init__.py`.

4. **Browser Pyodide Wheels (`examples/browser_wasm/dist/wheels/`)**
   - **ALWAYS** rebuild the browser wheels whenever any Python or native code (`manimlib/`, `native/`, `setup.cfg`) is edited, so the web editor loads the updated code:
     ```bash
     bash examples/browser_wasm/build_pyodide_wheels.sh
     ```
   - This builds fresh `.dev<BUILD_ID>` wheels (`manimgl`, `wgpu`, and `manimlib_native`) into `examples/browser_wasm/dist/wheels/` and updates `examples/browser_wasm/dist/wheels/wheels.json` so `micropip` never serves a stale cached wheel.
   - If only `manimlib/` changed and `build_pyodide_wheels.sh` cannot fetch `wgpu-py` (e.g. offline/sandboxed environment or `.venv` without `pip`), rebuild the `manimgl` wheel directly with a new random `1.7.2.dev<BUILD_ID>` version into `examples/browser_wasm/dist/wheels/` using `.venv\Scripts\python.exe` with `setuptools.build_meta.build_wheel("examples/browser_wasm/dist/wheels")` (or `uv build --wheel --no-build-isolation --out-dir examples/browser_wasm/dist/wheels`), remove the previous `manimgl-*.whl`, restore `setup.cfg`, and update `"manimgl"` in `examples/browser_wasm/dist/wheels/wheels.json`.
   - Verify `setup.cfg` has no leftover dev version changes (`git diff setup.cfg` is empty) and `examples/browser_wasm/dist/wheels/wheels.json` points to existing `.whl` files.

5. **Verification**
   - Check that all `data-example-id` references in `examples/docs/docs_content.js` exist in `examples/docs/docs_examples.js`.
   - Ensure `examples/docs/docs_content.js` and `examples/docs/docs_examples.js` have valid JavaScript syntax.
   - Confirm the rebuilt wheel in `examples/browser_wasm/dist/wheels/wheels.json` exists and contains the updated files.
