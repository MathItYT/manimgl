# DataCut Plugin System

DataCut includes a **browser-native plugin system** that extends the editor and rendering engine with:

- **Python packages** installed directly in the browser via Pyodide & `micropip` (including pure-Python packages with `noDeps: true` and WebAssembly libraries like Rapier3D).
- **Custom Python modules** mounted under `/assets/_datacut_plugins/` and automatically added to `sys.path`, with **automatic AST async transformation** (write normal synchronous Python — classes and functions calling `Text`, `Typst`, `Table`, etc. are automatically promoted to async for the browser).
- **Custom Mobjects & Animations** automatically surfaced in **Visual Mode's Shelf** and **Monaco autocomplete**.
- **Interactive Sidebar UI Panels** (DataFrame explorers, CAS workbenches, physics/geo/signal studios) with unified dark-theme controls.
- **One-click Demo Scenes** (`Load Demo`) and persistent enable/disable state in `localStorage`.

Plugins come in two flavors: **Official Plugins** (shipped with DataCut) and **Community (Unofficial) Plugins** installable from GitHub, a URL, a local `.json` file, or pasted JSON.

---

## Contents

- [Using Plugins in the Editor](#using-plugins-in-the-editor)
- [Official Plugins](#official-plugins)
  - [1. ActualDataCut (Data Science & ML)](#1-actualdatacut-data-science--ml)
  - [2. GeoCut (Maps, OSMnx Routing & 3D Earth Globe)](#2-geocut-maps-osmnx-routing--3d-earth-globe)
  - [3. PhysicsCut (Rapier3D WASM 3D Physics & SciPy ODEs)](#3-physicscut-rapier3d-wasm-3d-physics--scipy-odes)
  - [4. SymCut (SymPy CAS & Typst Calculus)](#4-symcut-sympy-cas--typst-calculus)
  - [5. AlgoCut (NetworkX Graphs & Arrays)](#5-algocut-networkx-graphs--arrays)
  - [6. SignalCut (SciPy FFT & DSP)](#6-signalcut-scipy-fft--dsp)
- [Installing Community (Unofficial) Plugins](#installing-community-unofficial-plugins)
- [Creating a Community Plugin](#creating-a-community-plugin)
  - [Manifest Schema (`datacut-plugin.json`)](#manifest-schema-datacut-pluginjson)
  - [Writing the Python Module](#writing-the-python-module)
  - [Building a Custom Sidebar UI Panel (`PluginAPI`)](#building-a-custom-sidebar-ui-panel-pluginapi)
  - [Complete GitHub Plugin Starter Template](#complete-github-plugin-starter-template)
  - [Best Practices & Pyodide Tips](#best-practices--pyodide-tips)

---

## Using Plugins in the Editor

1. Click the **Plugins** (puzzle piece) icon in the left Activity Bar.
2. Browse **Official**, **Active**, or **Community** tabs, or filter by name, package, or Mobject in the search bar.
3. Click **Enable** on any plugin. DataCut installs its Python packages into Pyodide, writes its module into `/assets/_datacut_plugins/`, runs its UI `setup(api)`, and registers its Mobjects in Visual Mode and Monaco.
4. Once enabled:
   - Click **Open `<Panel>`** (or click the new icon in the Activity Bar) to open the plugin's interactive sidebar panel.
   - Click **Load Demo** to load and run the plugin's full example scene immediately.
   - Drag any plugin Mobject straight from **Visual Mode's Shelf** or import its module in Python.
5. Enabled plugins are remembered across page reloads via `localStorage`. Click **Disable** at any time to unload a plugin's UI panel and deactivate it.

---

## Official Plugins

All official plotting plugins support an optional **`use_typst=True`** parameter (and a **"Use Typst math labels"** checkbox in their sidebar panels) to render mathematical titles, formulas, and single-letter variables (`x`, `y`, `x_1`, `"x e y"`) with native **Typst** math typography.

### 1. ActualDataCut (Data Science & ML)

- **Plugin ID**: `actual-datacut`
- **Python Module**: `actual_datacut`
- **Packages**: `pandas`, `scikit-learn`, `scipy`, `statsmodels`
- **Sidebar Panel**: **Data Explorer** — interactive Pandas DataFrame table viewer (built-in Sample Iris dataset, project CSV/JSON files, or live DataFrames from your last run), sortable columns with dtype badges, row search filter, `df.describe()` column profiler, `use_typst=True` toggle, and one-click code insertion.

**Exported Mobjects:**

| Mobject | Description | Key Parameters |
| --- | --- | --- |
| `DataFrameTable` | Styled Pandas DataFrame table (`from_csv`, `highlight_column`, `highlight_row`) | `data`, `max_rows=6`, `max_cols=6`, `title="Dataset"` |
| `RegressionPlot` | Polynomial regression (`np.polyfit`) with connected L-axes, gridlines, numeric ticks, residuals, $R^2$, and `from_csv` | `data=None`, `x=None`, `y=None`, `degree=1`, `show_residuals=True`, `use_typst=False` |
| `ClusterScatterPlot` | Fast vectorized K-Means clustering scatter plot on any 2D array, DataFrame, or CSV (`from_csv`) | `X=None`, `x=None`, `y=None`, `n_clusters=3`, `use_typst=False` |
| `DistributionPlot` | Histogram + `scipy.stats.gaussian_kde` smooth curve + mean line | `values=None`, `bins=14`, `show_kde=True`, `title="Distribution"`, `use_typst=False` |
| `CorrelationHeatmap` | Annotated correlation matrix heatmap for numeric DataFrame/CSV columns (`from_csv`) | `data=None`, `title="Correlation Matrix"`, `use_typst=False` |
| `ConfusionMatrixPlot` | Annotated scikit-learn classification confusion matrix | `y_true=None`, `y_pred=None`, `labels=None`, `title="Confusion Matrix"`, `use_typst=False` |
| `ROCCurvePlot` | scikit-learn ROC curve with AUC score and diagonal baseline | `y_true=None`, `y_score=None`, `title="ROC Curve"`, `use_typst=False` |

```python
from datacut import *
from actual_datacut import RegressionPlot, ClusterScatterPlot

class DataScienceExample(Scene):
    def construct(self):
        reg = RegressionPlot(use_typst=True)
        self.play(FadeIn(reg))
        self.wait(1.0)
        km = ClusterScatterPlot(n_clusters=3, use_typst=True)
        self.play(FadeOut(reg), FadeIn(km))
        self.wait(1.0)
```

---

### 2. GeoCut (Maps, OSMnx Routing & 3D Earth Globe)

- **Plugin ID**: `geocut`
- **Python Module**: `geocut`
- **Packages**: `pandas`, `shapely`, `pyproj`, `packaging`, `networkx`, `geopandas` (`noDeps: true`), `osmnx` (`noDeps: true`)
- **Bundled Real Datasets** (preloaded into `/assets/_datacut_plugins/data/`):
  - `world_110m.geojson` — 176 real Natural Earth 110m countries (loaded via GeoPandas).
  - `santiago_streets.json` — 1,133 nodes & 161 real OpenStreetMap streets of Santiago Centro, Chile.
  - `earth_day.jpg` & `earth_night.jpg` — NASA equirectangular Blue Marble (day) and city lights (night) planetary textures.
- **Sidebar Panel**: **Geo Studio** — insert Natural Earth world maps, pick A\* vs Dijkstra street routing, pick Day+Night / Day / Night NASA Earth textures, or launch the full 4-act demo.

**Exported Mobjects & Helpers:**

| Symbol | Description | Key Parameters |
| --- | --- | --- |
| `WorldChoroplethMap` | 176-country Natural Earth world map rendered via GeoPandas | `highlight_countries=None`, `title="World Map (Natural Earth)"` |
| `StreetRoutingPlot` | Real OSM street network with batched chronological `explored_waves` (24 `VMobject`s for 60fps animation) and optimal `route` | `G=None`, `algorithm="astar"` (`"astar"` \| `"dijkstra"`), `show_explored=True` |
| `CityStreetMap` | Clean OpenStreetMap street network without search overlay | `G=None`, `title="Santiago, Chile · OpenStreetMap"` |
| `EarthGlobe3D` | 3D `TexturedSurface(Sphere(...))` with NASA day/night textures, 3D great-circle flight arcs, and `apply_depth_test()` enabled | `radius=2.35`, `texture="day_night"` (`"day_night"` \| `"day"` \| `"night"`), `routes=None` |
| `load_world_gdf()` | Returns the Natural Earth 110m `geopandas.GeoDataFrame` | — |
| `load_city_graph()` | Returns the Santiago Centro OpenStreetMap `networkx.Graph` | — |
| `run_street_search(G, start, end, algorithm)` | Runs real A\* (Haversine heuristic) or Dijkstra, returning `(path, explored_edges, distance_m)` | `algorithm="astar"` |

```python
from datacut import *
from geocut import StreetRoutingPlot, EarthGlobe3D

class GeoExample(Scene):
    def construct(self):
        astar = StreetRoutingPlot(algorithm="astar", show_explored=True)
        self.play(FadeIn(astar.base_group), run_time=0.4)
        self.play(LaggedStart(*(FadeIn(w, run_time=0.2) for w in astar.explored_waves), lag_ratio=0.14), run_time=1.5)
        self.play(ShowCreation(astar.route), run_time=0.85)
        self.wait(0.6)

        globe = EarthGlobe3D(radius=2.35, texture="day_night")
        self.play(FadeOut(astar.base_group), FadeOut(astar.explored_waves), FadeOut(astar.route), run_time=0.35)
        self.frame.reorient(25, 70, 0)
        self.play(FadeIn(globe), run_time=0.7)
        self.play(Rotate(globe, angle=PI / 2, axis=OUT, about_point=ORIGIN), run_time=1.8)
```

---

### 3. PhysicsCut (Rapier3D WASM 3D Physics & SciPy ODEs)

- **Plugin ID**: `physicscut`
- **Python Module**: `physicscut`
- **Packages**: `scipy`, `sympy`, plus **`@dimforge/rapier3d-compat` (Rapier3D WASM)** loaded automatically into `window.__datacutRapier3D` (with a pure-NumPy 3D fallback offline).
- **Sidebar Panel**: **Physics Lab** — insert live 3D Rapier3D rigid-body simulations or configure initial velocity (`v0`), launch angle (`°`), drag coefficient, and `use_typst=True` for SciPy ODE plots.

**Exported Classes & Mobjects:**

| Symbol | Description | Key Parameters |
| --- | --- | --- |
| `PhysicsWorld3D` | 6-DOF 3D rigid-body physics world (`+Z` up) powered by Rapier3D WASM (`add_ground`, `add_sphere`, `add_box`, `attach_mobject`, `step`, `sync_mobjects`) | `gravity=(0.0, 0.0, -9.81)` |
| `RigidBodySimulation3D` | General-purpose live 3D Rapier3D rigid-body simulation for **any** user-supplied Mobjects (`*mobjects`), with `add_body()`, `remove_body()`, `apply_impulse()`, `set_velocity()`, `start()`/`stop()`, and full timeline scrubbing support | `floor_z=-1.5`, `gravity=-9.81` |
| `ODESystemPlot` | General-purpose animated 2D ODE system solver (`scipy.integrate.solve_ivp` + SymPy) for any `dx/dt`, `dy/dt` expressions or custom `rhs(t, y)` callable, with live particle, trail, velocity vector & timeline scrubbing | `dx_expr="y"`, `dy_expr="-4.0 * x - 0.35 * y"`, `mode="phase"`, `auto_play=True`, `use_typst=False` |
| `RunODE` | `Animation` subclass that drives any `ODESystemPlot` across its integrated duration | `mobject`, `run_time=3.5` |

```python
from datacut import *
from physicscut import RigidBodySimulation3D

class PhysicsExample(Scene):
    def construct(self):
        cubes = [Cube(side_length=0.7, color=BLUE).move_to((1.2, y, -1.1)) for y in (-0.8, 0, 0.8)]
        ball = Sphere(radius=0.5, color=YELLOW).move_to((-3.0, 0, -0.2))
        sim = RigidBodySimulation3D(*cubes, floor_z=-1.5)
        sim.add_body(ball, velocity=(6.8, 0, 1.4), density=4.5)
        self.frame.reorient(26, 68, 0)
        self.add(sim)
        sim.start()
        self.play(self.frame.animate.reorient(-18, 62, 0), run_time=4.0, rate_func=smooth)
        sim.stop()
```

---

### 4. SymCut (SymPy CAS & Typst Calculus)

- **Plugin ID**: `symcut`
- **Python Module**: `symcut`
- **Packages**: `sympy`
- **Sidebar Panel**: **CAS Workbench** — type any SymPy expression in `x`, click `Diff d/dx`, `Integrate ∫`, `Factor`, `Expand`, `Taylor (5)`, or `Solve = 0`, and insert the symbolic result directly as a native **`Typst(...)`** formula (`+ Insert Result as Typst`) or a `RiemannSumPlot`.

**Exported Mobjects & Helpers:**

| Symbol | Description | Key Parameters |
| --- | --- | --- |
| `RiemannSumPlot` | Plots $f(x)$ with $n$ Riemann rectangles, midpoint approximation, exact SymPy integral, and native **Typst** math title | `expr_str="x**2"`, `a=0.0`, `b=2.0`, `n=8` |
| `TaylorApproxPlot` | Plots $f(x)$ alongside its SymPy Taylor polynomial of degree `order` around `x0` with native **Typst** title | `expr_str="sin(x)"`, `order=5`, `x0=0.0` |
| `_sympy_to_typst(expr)` | Converts any SymPy expression into clean Typst math syntax (no outer `$`) | `expr` |

---

### 5. AlgoCut (NetworkX Graphs & Arrays)

- **Plugin ID**: `algocut`
- **Python Module**: `algocut`
- **Packages**: `networkx`
- **Sidebar Panel**: **Graph & Algo** — pick a NetworkX preset (Petersen Graph, Complete Graph $K_6$, Binary Tree, 3×3 Grid), toggle `use_typst=True`, and insert `GraphMobject` or `ArrayVisualizer`.

**Exported Mobjects:**

| Mobject | Description | Key Parameters |
| --- | --- | --- |
| `GraphMobject` | Renders any NetworkX graph with spring/circular layout and highlighted shortest path | `G=None`, `layout="spring"`, `highlight_path=None`, `title="Graph"`, `use_typst=False` |
| `ArrayVisualizer` | Indexed array cells with highlighted pointer indices | `values=None`, `highlight=None`, `cell_size=0.72`, `title="Array"`, `use_typst=False` |

---

### 6. SignalCut (SciPy FFT & DSP)

- **Plugin ID**: `signalcut`
- **Python Module**: `signalcut`
- **Packages**: `scipy`
- **Sidebar Panel**: **Signal & DSP** — enter any 1D signal expression `f(t)` (or pass any NumPy array / list / callable in Python), toggle `use_typst=True`, and insert a `SignalWaveform` (with optional Butterworth filter) or `FFTSpectrum`.

**Exported Mobjects:**

| Mobject | Description | Key Parameters |
| --- | --- | --- |
| `SignalWaveform` | Time-domain 1D signal plotter for any array, callable, or `f(t)` expression, with optional real SciPy Butterworth filter (`lowpass` / `highpass`) | `signal`, `sample_rate=256.0`, `duration=1.0`, `filter_type="none"`, `cutoff_hz=6.0`, `use_typst=False` |
| `FFTSpectrum` | Real `scipy.fft.rfft` magnitude spectrum bar chart for any 1D signal (array, callable, or `f(t)` expression) | `signal`, `sample_rate=128.0`, `duration=1.0`, `max_bins=24`, `use_typst=False` |

---

## Installing Community (Unofficial) Plugins

Open the **Plugins** panel and switch to the **Community** tab. DataCut supports **4 installation methods**:

1. **GitHub Repository**: Enter `owner/repo`, `owner/repo@branch`, or a full `https://github.com/owner/repo` URL and click **Install from GitHub / URL**. DataCut fetches `datacut-plugin.json` from `raw.githubusercontent.com` (trying `main` then `master` if no branch is specified) and resolves relative `python_entry` and `ui_entry` files automatically.
2. **Direct Manifest URL**: Enter any HTTPS URL pointing to a `datacut-plugin.json` file (CORS-enabled, e.g. GitHub Pages, jsDelivr, or raw GitHub).
3. **Upload Local `.json` File**: Click **Choose file** to load a manifest JSON from your computer.
4. **Paste JSON Manifest**: Paste a manifest JSON object directly into the text area and click **Install JSON Manifest** — ideal for rapid prototyping.

> **Security note**: Community plugins run JavaScript (`ui_entry` / `uiCode`) and Python in your browser session. Only install plugins from authors and repositories you trust. You can remove any community plugin at any time with the **Remove** button.

---

## Creating a Community Plugin

A community plugin is a single **`datacut-plugin.json`** manifest (optionally referencing a `.py` file and/or a `.js` ES module in the same repository).

### Manifest Schema (`datacut-plugin.json`)

```json
{
  "id": "my-awesome-plugin",
  "name": "My Awesome Plugin",
  "version": "1.0.0",
  "author": "your-github-handle",
  "description": "Short description shown on the plugin card.",
  "category": "Visualization",
  "icon": "<svg viewBox=\"0 0 24 24\" fill=\"none\" stroke=\"currentColor\" stroke-width=\"2\"><circle cx=\"12\" cy=\"12\" r=\"9\"/></svg>",
  "pythonPackages": [
    "scipy",
    { "name": "some-pure-python-pkg", "noDeps": true }
  ],
  "python_entry": "my_plugin.py",
  "ui_entry": "panel.js",
  "mobjects": [
    {
      "name": "NeonBadge",
      "category": "My Plugin",
      "positional": ["\"Hello\""],
      "defaults": { "color": "\"#5EEAD4\"" },
      "desc": "Glowing rounded badge",
      "is_vmobject": true
    }
  ],
  "exampleScene": "from datacut import *\nfrom my_plugin import NeonBadge\n\nclass MyPluginDemo(Scene):\n    def construct(self):\n        b = NeonBadge(\"Hello Community!\")\n        self.play(FadeIn(b))\n        self.wait(1.0)\n"
}
```

**Field reference:**

| Field | Required | Description |
| --- | --- | --- |
| `id` | Yes | Unique lowercase slug (e.g. `"my-awesome-plugin"`). |
| `name` | Yes | Display name shown in the Plugins panel. |
| `version` | No | SemVer string (defaults to `"0.1.0"`). |
| `description` | No | Summary displayed on the plugin card. |
| `icon` | No | Inline **vector SVG** string (`<svg viewBox="0 0 24 24" ...>`). Defaults to the DataCut puzzle icon if omitted. |
| `pythonPackages` | No | Array of Pyodide/PyPI package names (`"networkx"`) or `{ "name": "pkg", "noDeps": true }` objects for pure-Python packages whose optional C dependencies are unavailable in Pyodide. |
| `python_entry` | No* | Relative path or URL to a `.py` file (module name derived from filename, e.g. `my_plugin.py` → `import my_plugin`). |
| `pythonModule` | No* | Inline alternative to `python_entry`: `{ "name": "my_plugin", "code": "..." }`. |
| `ui_entry` | No | Relative path or URL to a JS ES module exporting `export default function setup(api) { ... }` (or named `export function setup(api)`). |
| `uiCode` | No | Inline JS alternative to `ui_entry` (body of `async function(api) { ... }`). |
| `mobjects` | No | Array of Mobject descriptors surfaced in Visual Mode's Shelf and Monaco (`name`, `category`, `positional`, `defaults`, `desc`, `is_vmobject`, `thumbnail`). |
| `animations` | No | Array of custom `Animation` class descriptors surfaced in Visual Mode's Animations catalog (also auto-discovered from `class MyAnim(Animation)` in your Python module). |
| `vfx` | No | Array of custom `PostProcessEffect` / `VFX` descriptors surfaced in Visual Mode's VFX catalog (also auto-discovered from `PostProcessEffect` subclasses in your Python module). |
| `updaters` | No | Array of custom updater presets (`{ id, label, desc, template, params }`). |
| `exampleScene` | No | Full Python scene string loaded and run when the user clicks **Load Demo**. |

### Writing the Python Module (Visual Editor Standards)

Every plugin Mobject **must be a real class** subclassing `VGroup` (2D/vector) or `Group` (3D/mixed) — never a plain factory function — and declare full `datacut.typing` annotations so DataCut's **Visual Mode** automatically builds a complete typed Inspector (sliders, color pickers, dropdowns, toggles, inherited methods, and custom widgets):

```python
# my_plugin.py
from __future__ import annotations

__editor_category__ = "My Plugin"
__all__ = ["NeonBadge", "BadgeStyle"]

from typing import Annotated, Literal
from datacut import RoundedRectangle, Text, Typst, VGroup, WHITE
from datacut.typing import Label, ManimColor, Range, Widget, editor_method

# Custom typed parameter backed by a dedicated Visual Inspector widget
BadgeStyle = Annotated[str, Widget("badge_style"), Label("Style Preset")]


class NeonBadge(VGroup):
    """Glowing rounded badge with optional Typst typography."""

    def __init__(
        self,
        label: Annotated[str, Label("Label")] = "Hello",
        color: ManimColor = "#5EEAD4",
        width: Annotated[float, Range(2.0, 8.0, 0.2), Label("Width")] = 4.4,
        style: BadgeStyle = "neon",
        use_typst: Annotated[bool, Label("Typst Labels")] = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        bg = RoundedRectangle(
            width=width,
            height=1.2,
            corner_radius=0.22,
            fill_color="#0F172A",
            fill_opacity=0.92,
            stroke_color=color,
            stroke_width=2.5,
        )
        txt = Typst(f'bold("{label}")', font_size=36, color=WHITE) if use_typst else Text(label, font_size=26, color=WHITE, weight="BOLD")
        txt.move_to(bg)
        self.add(bg, txt)

    @editor_method(category="Style", label="Set Accent")
    def set_accent(self, color: ManimColor = "#F472B6"):
        self[0].set_stroke(color)
        return self
```

- **No manual `async`/`await` needed!** When a scene imports your module from `/assets/_datacut_plugins/`, DataCut's `browser_code_transform.py` automatically discovers every function and custom class whose `__init__` or methods call async browser primitives (`Text`, `Typst`, `Table`, etc.) and promotes them automatically (`@classmethod async def create`).
- **Every parameter must be typed** (`Annotated[..., Range(...), Label(...)]`, `ManimColor`, `Literal[...]`, `bool`, `str`, or a custom `Annotated[Any, Widget("<kind>"), Label(...)]`). Any internal/non-editable parameter should use `Annotated[Any, Hidden()]`.
- **File-based initialization (`@init_redirect`)**: For Mobjects that can also load from data files (CSV, TSV, JSON, JSONL, Parquet, etc.), follow DataCut's `Table` standard: annotate the file path with `Widget("file", accept=".csv,.tsv,.json,.jsonl,.txt")`, add `@classmethod def from_csv(cls, path, **kwargs)` (plus `from_csv_async` for browser async compatibility), and decorate the class with `@init_redirect("MyTable.from_csv", label="From a CSV / JSON file", arg_map={"data": "path"})` so Visual Mode automatically exposes a **Construction** switcher (see `DataFrameTable` in ActualDataCut).
- **Every custom type MUST register its own Visual Inspector UI** via `api.registerParamWidget("<kind>", mountFn)`!
- Note that DataCut's `Typst(...)` is **already in math mode** (do not wrap expressions in outer `$ ... $`).

### Custom Parameter Types & Visual Inspector Widgets (`api.registerParamWidget`)

Plugins can define domain-specific parameter types (such as `TabularData` for editable spreadsheets, `GraphPreset` for NetworkX graphs, `CountryList` for map highlights, etc.) and register a dedicated Visual Inspector widget for each type:

1. **Declare the type alias in Python** using `datacut.typing.Widget`:
   ```python
   from typing import Annotated, Any
   from datacut.typing import Label, Widget

   TabularData = Annotated[Any, Widget("tabular_data"), Label("Data Table")]
   ```
   DataCut's `discover_custom_classes` automatically resolves module-level `Annotated[...]` type aliases when inspecting your Mobject classes.
2. **Register the widget renderer in JS `setup(api)`**:
   ```js
   api.registerParamWidget("tabular_data", (container, { spec, value, commit }) => {
     // `container` is the DOM element inside the Visual Inspector row
     // `value` is the current Python source string for this argument
     // Call `commit(nextPythonSource)` whenever the user edits the value
     const input = document.createElement("input");
     input.className = "adc-input";
     input.value = value || "";
     input.addEventListener("change", () => commit(input.value));
     container.append(input);
   });
   ```

**Custom types & widgets shipped by Official Plugins:**

| Plugin | Python Type Alias | Widget Kind | Visual Inspector UI |
| --- | --- | --- | --- |
| **ActualDataCut** | `TabularData` | `"tabular_data"` | Interactive editable mini-spreadsheet (`+ Row`, `+ Col`, delete rows, editable headers & cells, live Python dict commit) |
| **ActualDataCut** | `NumericSeries` | `"numeric_series"` | Comma-separated numeric series editor with `Sample` preset |
| **ActualDataCut** | `StringList` | `"string_list"` | Interactive removable tag/chip list editor |
| **ActualDataCut** | `PointCloud2D` | `"point_cloud_2d"` | Interactive `(x, y)` 2D coordinate table editor (`+ Point`, `Clusters` preset) |
| **SymCut** | `SymPyExpr` | `"sympy_expr"` | Symbolic math expression input with quick-insert function presets (`x**2`, `sin(x)`, `cos(x)`, `exp(-x**2)`) |
| **AlgoCut** | `GraphPreset` | `"nx_graph"` | NetworkX graph preset dropdown (`Petersen`, `K6`, `Binary Tree`, `3×3 Grid`, `C8`) |
| **AlgoCut** | `IntList` | `"int_list"` | Interactive integer list editor (for paths, arrays, highlight indices) |
| **GeoCut** | `CountryList` | `"country_list"` | Natural Earth country picker dropdown + removable country chips |
| **GeoCut** | `GeoRoutes` | `"geo_routes"` | Interactive city-pair flight route editor (`+ Route`, delete) |

### Building a Custom Sidebar UI Panel (`PluginAPI`)

If you provide `ui_entry: "panel.js"`, export a default `setup(api)` function:

```js
// panel.js
export default async function setup(api) {
  const icon = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5"><circle cx="8" cy="8" r="5.5"/></svg>`;

  api.registerSidebarPanel({
    id: "my-plugin-panel",
    title: "Neon Studio",
    icon,
    description: "Insert glowing NeonBadge mobjects into your scene.",
    mount(body) {
      const input = document.createElement("input");
      input.className = "adc-input";
      input.value = "DataCut Rocks!";

      const btn = document.createElement("button");
      btn.className = "adc-btn primary full";
      btn.type = "button";
      btn.textContent = "+ Insert NeonBadge";
      btn.addEventListener("click", () => {
        api.insertCode(
          `from my_plugin import NeonBadge\nbadge = NeonBadge(${JSON.stringify(input.value)})\nself.play(FadeIn(badge))`
        );
        api.showToast("Inserted NeonBadge!", 2000);
      });

      body.append(input, btn);
    },
  });
}
```

**Available `PluginAPI` methods:**

| Method | Description |
| --- | --- |
| `api.registerSidebarPanel({ id, title, icon, description, mount })` | Adds an Activity Bar button and docked sidebar view. `mount(body)` receives the scrollable flex-column container. |
| `api.registerParamWidget(kind, mountFn)` | Registers a custom Visual Inspector widget for any parameter annotated with `Widget("<kind>")`. Automatically cleaned up when the plugin is disabled. |
| `api.runPython(code)` | Runs a Python snippet in Pyodide and returns its result. |
| `api.getPyodide()` | Returns the active Pyodide instance (e.g. for `py.FS.writeFile` to preload binary assets). |
| `api.insertCode(snippet)` | Inserts Python code at the cursor in the Monaco editor. |
| `api.setSceneCode(code, { run, title })` | Replaces the active scene code and optionally runs it immediately. |
| `api.listFiles()` / `api.readFileText(path)` / `api.writeFileText(path, text)` | Reads and writes files in the user's current project workspace. |
| `api.showToast(msg, ms)` / `api.setStatus(msg)` | Shows non-blocking toast notifications or updates the status bar. |
| `api.refreshCompletions()` | Refreshes Monaco Python autocomplete after dynamically creating modules. |

**Built-in CSS classes** (always available inside `mount(body)`):
- `.adc-input`, `.adc-select` — crisp 32px dark-theme inputs and selects (never vertically stretched).
- `.adc-field` + `.adc-field-label` — labeled form field wrapper.
- `.adc-grid-2`, `.adc-grid-3`, `.adc-bar`, `.adc-actions` — responsive grids and button rows.
- `.adc-btn`, `.adc-btn.primary`, `.adc-btn.full` — themed action buttons.
- `.adc-section-h` — uppercase section header with subtle top divider.
- `.adc-output` — dark monospace output box.

### Complete GitHub Plugin Starter Template

Create a public GitHub repo (e.g. `yourname/datacut-neon-plugin`) with 3 files:

```
datacut-neon-plugin/
├── datacut-plugin.json
├── my_plugin.py
└── panel.js
```

Push to `main`, and anyone can install it in DataCut by typing `yourname/datacut-neon-plugin` in **Plugins → Community → Install from GitHub / URL**.

### Best Practices & Pyodide Tips

- **Use vector SVG icons** (never emojis or raw text characters) so your plugin matches DataCut's UI.
- **Pure-Python packages with optional native deps**: If a PyPI package fails to install due to a native C wheel (e.g. GDAL/fiona), list Pyodide's built-in WASM wheels first and install the pure-Python wrapper with `{ "name": "pkg", "noDeps": true }`.
- **Batch large vector geometry**: When animating hundreds or thousands of line segments (like street maps or graphs), pack segments into batched `VMobject`s instead of thousands of individual `Line` instances for silky 60fps Pyodide playback.
- **Enable 3D depth testing**: Call `.apply_depth_test()` on 3D `Group`s / `Surface`s / `Mesh3D`s so DataCut's order-independent depth peeling blends translucent objects accurately.
- **Support `use_typst=True`**: For mathematical plots, remember DataCut's `Typst(...)` is already in math mode (no outer `$`), uses `font_size` ~1.65× larger than `Text`, and renders single-letter variables (`x`, `y`) in math italics automatically when left unquoted.
