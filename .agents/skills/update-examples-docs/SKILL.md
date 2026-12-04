---
name: update-examples-docs
description: >-
  ALWAYS activate this skill whenever adding, modifying, or removing any feature,
  API, mobject, animation, VFX, CLI flag, or web editor capability in manimlib or
  examples/index.html. Ensures examples/docs/ (docs_content.js, docs_examples.js,
  and api_reference.json) stays completely up to date and synchronized with the codebase.
---

# Always Update `examples/docs/`

Whenever you add, change, or remove features in `manimlib/` or the web editor (`examples/index.html`), you **MUST** update the documentation under `examples/docs/` before finishing the task.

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

4. **Verification**
   - Check that all `data-example-id` references in `examples/docs/docs_content.js` exist in `examples/docs/docs_examples.js`.
   - Ensure `examples/docs/docs_content.js` and `examples/docs/docs_examples.js` have valid JavaScript syntax.
