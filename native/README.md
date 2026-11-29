# manimlib_native

The Rust half of manimlib, a Python extension built with [PyO3](https://pyo3.rs):

- `src/svg/`: the SVG parser manimlib reads every SVG, Typst, LaTeX and text mobject
  through (see `manimlib/mobject/svg/svg_parse.py`). It computes exactly what
  svgelements' `SVG.parse` did, to the last bit, which `tests/test_svg_parse.py` checks
  against svgelements itself.
- `src/trace.rs`: tracing an SVG path into a VMobject's points.
- `src/lib.rs`: the per-frame geometry of mobjects (unit normals, subpath ranges,
  scaling, rotation and shifting, and the family members `Mobject.become` carries over),
  each checked against numpy on import (`manimlib/utils/native.py`) and left unused if it
  does not agree.
- `src/render.rs`: the order the renderer draws leaders in and the scissor rect a
  post-processing effect is clipped to, checked the same way against
  `manimlib/utils/render_geometry.py`.

Everything here reproduces manimlib's former Python and numpy results bit for bit; only
speed differs.

## Building

Desktop (needs Rust):

    uvx maturin build --release --out dist
    uv pip install dist/manimlib_native-*.whl

Browser (Pyodide; Linux or WSL, needs Rust and pyodide-build):

    pip install pyodide-build
    pyodide xbuildenv install 314.0.7
    pyodide xbuildenv install-emscripten
    bash build_pyodide.sh

`examples/browser_wasm/build_pyodide_wheels.sh` builds it along with the other browser
wheels, and the "Update browser wheels" GitHub Actions workflow runs that.
