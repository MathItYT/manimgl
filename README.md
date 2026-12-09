<p align="center">
  <img src="https://raw.githubusercontent.com/MathItYT/datacut/main/logo/logo.png" alt="DataCut" width="600">
</p>

# DataCut

DataCut is an engine and editor for precise, programmatic animated video. You describe a scene in Python, and DataCut renders it on the GPU through **WebGPU**, on your desktop or directly in the browser, with nothing to install.

**[Open the DataCut editor in your browser](https://mathityt.github.io/datacut/)**

```python
from datacut import *

class HelloDataCut(Scene):
    def construct(self):
        title = Text("Hello from DataCut")
        circle = Circle(color=BLUE).next_to(title, DOWN)
        self.play(Write(title), name="Intro")
        self.play(ShowCreation(circle))
        self.wait()
```

## Contents

- [The browser editor](#the-browser-editor)
- [Plugins](PLUGINS.md)
- [Features](#features)
- [Local installation](#local-installation)
- [Command line](#command-line)
- [Repository layout](#repository-layout)
- [Development](#development)
- [Credits](#credits)
- [License](#license)

## The browser editor

The editor runs the full engine in the browser with **Pyodide** and **WebGPU**. It needs a browser with WebGPU support (a recent Chrome or Edge, for example).

- **Plain Python, transformed for you.** Write ordinary synchronous scene code (`self.play(...)`, `self.wait(...)`). The editor reads the code's AST and turns it into browser-ready code when you press Run. The **Generated Web Code** panel shows the result.
- **Projects with their own file system.** Each project keeps its files, folders and assets (images, video, audio, fonts, 3D models) in the browser. You can import your own `.py` modules, install packages with `micropip`, and share a project as a `.zip`.
- **A Monaco code editor** with autocompletion for `import *` from any library, hover docs, signature help and linting. Hover, signature help and keyword-argument completions show what the Visual Editor knows about each DataCut parameter (label, range, example value).
- **Errors at the line.** When a run raises, the line of your code it came from gets a marker with the message, with hints for common mistakes (a misspelled name, a missing chart column or asset file).
- **Share by link.** **Share** puts the project's code into a direct compressed `#p=` link (with a **Current file only** option and a live 2,000-character Discord limit indicator), creates or converts a ~55-character Discord-friendly GitHub Gist link (`#gist=<id>`), or exports a `.zip` in one click; opening either link offers to open it as a new project.
- **Templates and brand kit.** Start a project from the `datacut new` templates, and edit its colors, fonts, logo and intro/outro in the **Brand kit** panel, which writes a `brand.py`.
- **Plain scripts.** A file with no `Scene` runs as an ordinary Python script, and its output appears in the Output panel.
- **Visual Mode.** A lossless, AST-backed visual editor that edits your code as you work:
  - a drag-and-drop shelf of objects, animations and VFX with thumbnails; you drop an animation or effect onto the object it applies to;
  - a typed live-preview inspector driven by `datacut.typing` hints, which your own classes can use too;
  - a WebGPU gizmo for moving, scaling and rotating in 3D, with deep submobject selection;
  - a pen tool (`PenPath`), graphs bound to axes, and a Typst equation morph;
  - a multi-track timeline (`self.add/remove(..., at=t)`, `play_background`) with magnets that snap the playhead and drops;
  - a keyframe animator, a cubic-Bézier `rate_func` editor, and a DevTools-style CSS panel.
- **Interactive canvas and timeline** with chapters (`name=` in `self.play`), scrubbing and range selection.
- **Export** to video or PNG directly from the browser, and a **Render Queue** that runs several exports in a row (whole scenes, chapters, custom ranges or PNG frames) and downloads them one by one or as a `.zip`.
- **Version history.** Snapshots of a project's code are taken on every Run, while you edit, and on demand with a label. You can diff any of them against the current code side by side and restore a file or the whole project (a restore can itself be undone).
- **Narration.** Record a voice-over with the microphone, through a high-pass filter, a noise gate, a compressor and a limiter; transcribe it in the browser with **Whisper on WebGPU** (the audio never leaves the browser); fix misheard words and their timestamps in a transcript editor over the waveform. In Visual Mode, a Narration track shows every word: click one to start a step when it is said. The Narration panel adds chapters, on-screen subtitles (and an `.srt`) and captions.
- **Charts from data files.** Drop a `.csv`, `.tsv` or `.json` file onto the Visual Mode canvas, pick a chart and its columns, and the editor writes `LineChart.from_data(...)` for you.
- **What's New.** When a new DataCut version is released, the editor shows its changelog (the GitHub release notes) the next time you open it; the **What's New** button shows every release.
- **Built-in documentation** with a quick tour, a guide to every editor feature, interactive examples you can **preview right inside the docs** or add as a project in one click, and a full **API Reference**.
- **Plugin System (Official & Community).** Enable browser-native plugins with Pyodide packages, custom Mobjects in Visual Mode & Monaco, and interactive sidebar UI panels — including **ActualDataCut** (Pandas/ML), **GeoCut** (GeoPandas Natural Earth maps, OSMnx A\*/Dijkstra routing, 3D NASA Earth Globe), **PhysicsCut** (live 3D Rapier3D WASM rigid-body engine), **SymCut** (SymPy + Typst CAS), **AlgoCut** (NetworkX), and **SignalCut** (SciPy FFT), plus unofficial community plugins installable from GitHub, URL, or JSON. See [PLUGINS.md](PLUGINS.md).

## Features

| Area | What DataCut offers |
| --- | --- |
| **Rendering** | A WebGPU engine (`wgpu` + WGSL) that runs on the desktop and in the browser, with a native **Rust** core (`datacut_native`) for SVG parsing and per-frame geometry |
| **VFX and post-processing** | A GPU pipeline with Glow, Gaussian Blur, Drop Shadow, Vignette, Grain, Glitch, Chromatic Aberration, Liquid Glass, masks and `CustomVFX`; cinematic grading (`ColorGrading`, `AnamorphicLensFlare`, `Halation`, `Letterbox`) |
| **Charts from data** | `BarChart` (grouped, stacked, horizontal, sorted bar-chart races), `LineChart`, `AreaChart`, `ScatterPlot`, `Histogram`, `PieChart`, `DonutChart`, `Heatmap` and `Table`, built from CSV/TSV/JSON files, pandas or polars DataFrames, or plain Python data (`from_data`, `from_csv`); automatic axes, number formats and legends; animated changes with `chart.animate.update_data(...)`, `DrawChart`, and charts bound to a reactive `State` or following a `ValueTracker` (`chart.follow(...)`, data blended between keyframes); data over time with `BarChartRace` (re-ranking bars, counting values and period, top-N) and `GrowLineChart` (a line drawn left to right with its value at the tip) |
| **Typography** | Native **Typst** (`Typst`, `TypstText`), LaTeX, Pango text (`Text`, `MarkupText`), a fast SVG parser and path caching |
| **3D** | `Mesh3D`, `PBRMaterial`, lights, shadow maps, environment maps, and direct loading of `.glb/.gltf/.obj/.ply/.stl` (`load_model`) |
| **Cinematography** | `look_at`, `follow`/`stop_following`, `CameraPath`, `KeyframePath`, `DepthOfField`, `Haze`, `RotationalBlur` |
| **Audio** | `Sound` (synthesis and DSP), `SoundClip`, an SFX library (`register_sfx`/`add_sfx`), live mixing, transcription with `faster-whisper` (`Transcript`, `wait_for_word`, `voice.at("word")`), `Subtitles` that light up the word being said (bold Inter with a soft outline, optional rounded box, dimmed upcoming or spoken words), `Caption` / `self.caption(...)` for lines of your own, and `.srt` / WebVTT `.vtt` subtitle files beside the movie (`self.enable_subtitles(format=("srt", "vtt"))`) |
| **Physics and reactivity** | Spring physics (`SpringTracker`, `SpringAnimation`, `CameraShake`) and reactive state (`State`, `Computed`, `Effect`, `ReactiveStore`) |
| **Layouts and DataCut CSS** | Declarative layouts (`HStack`, `VStack`, `ZStack`, `FlexBox`, `Grid`, `Card`) styled with CSS: selectors, `var()`, `calc()`, `@media`, the box model, transforms and filters |
| **UI motion** | CSS transitions and `@keyframes`, 40 motion presets, FLIP `LayoutTransition`, text animators by character, word or line, UI components, and GPU `ShaderFill` gradients |
| **Code** | `Code` blocks with per-line access (`get_lines`, `get_line`), `TransformCode` (highlights on changed tokens, line numbers, focus mode; kept lines and unchanged tokens move, the rest fades), and `CodeSteps` for multi-step walkthroughs |
| **Media** | Images, SVG, and `VideoMobject`, including `VideoMobject.from_scene(OtherScene)` to embed one scene inside another |
| **Production** | A navigable timeline (chapters, range export, erasing the future), interactive recording, `SceneTask`, a performance overlay, `PresentationScene`, 2D/3D picking, incremental rendering (`--cache_sections`), quality profiles, GPU video encoding, vertical presets with safe-zone guides, and publishing extras: YouTube chapter timestamps (`<Scene>.chapters.txt`), thumbnails (`self.thumbnail()`, `--thumbnail`), several aspect ratios in one render (`--variants`), and one-call vertical export (`export_vertical`, `fit_to_safe_zone`) |
| **Projects and brand kits** | `datacut new` scaffolds a project (assets, scenes, config, brand kit) from a template; a `brand.yml` sets a channel's colors, fonts, logo and CSS, with `BrandTitleCard`, `BrandIntro`, `BrandOutro` and `self.play_intro()` / `self.play_outro()` |
| **Plugin system** | Browser-native Pyodide/WASM plugins (official + community via GitHub/URL/JSON) with automatic async class promotion, Visual Mode Shelf integration, and custom sidebar UI panels — see [PLUGINS.md](PLUGINS.md) |

## Local installation

DataCut needs Python 3.10 or higher, [FFmpeg](https://ffmpeg.org/) to export video, and optionally a [LaTeX](https://www.latex-project.org) distribution for `Tex`. On Linux, [Pango](https://pango.org) and its development headers are also required.

With `pip`:

```sh
pip install datacut
```

With `uv`, inside a project:

```sh
uv add datacut
uv run datacut main.py HelloDataCut
```

With `uv`, into the active environment:

```sh
uv pip install datacut
```

DataCut's Rust core, `datacut-native`, is installed with it as a prebuilt wheel for Windows, macOS and Linux.

To work on DataCut itself, clone the repository and install it in editable mode, with the Rust core built from `native/` (this needs [Rust](https://rustup.rs)):

```sh
git clone https://github.com/MathItYT/datacut.git
cd datacut
pip install ./native
pip install -e .
datacut example_scenes.py OpeningManimExample
```

### Starting a project

```sh
datacut new my_video --template explainer
cd my_video
datacut scenes/main.py Main -w
```

This creates `assets/` (audio, img, video, fonts, models, data), `scenes/main.py`, a `custom_config.yml` that points DataCut at those folders, a brand kit (`brand.yml`, `brand.css`), a `.gitignore` and a `README.md`. Templates: `basic`, `explainer` (named chapters), `data` (a chart) and `shorts` (9:16 with safe zones). A folder that already has files is refused unless you pass `--force`, which only adds what is missing.

## Command line

```sh
datacut scene.py MyScene
```

opens the scene in an interactive WebGPU window. Common flags:

| Command | Effect |
| --- | --- |
| `datacut scene.py MyScene -w` | Render and write a video file (needs FFmpeg) |
| `datacut scene.py MyScene -w --quality youtube` | Quality profiles: `preview`, `youtube`, `master`, `alpha`, `lossless` |
| `datacut scene.py MyScene -w --encoder gpu` | Use the GPU's hardware encoder (`auto`, `gpu`, `cpu`) |
| `datacut scene.py MyScene -w --incremental` | Re-render only the segments that changed |
| `datacut scene.py MyScene -w --cache_sections` | Section cache for long scenes: redraw only from the first chapter (play or wait) whose code or inputs changed, joining the earlier ones from the last render; stricter than `--incremental` (nothing after a change is reused; edits above the current line, to globals or helpers, or to files in the scene's and asset folders redraw what follows). Kept in `.sections/<Scene>/` beside the movie; `cache_sections: True` under `file_writer:` in `custom_config.yml` does the same |
| `datacut scene.py MyScene --autoreload` | Reload the scene when you save |
| `datacut scene.py MyScene --presenter_mode` | Present the scene slide by slide |
| `datacut scene.py MyScene -t -w` | Export with a transparent background |
| `datacut scene.py MyScene -r 1920x1080 --fps 60` | Set a custom resolution and frame rate |
| `datacut scene.py MyScene --aspect 9:16 --safe_zones youtube_shorts` | Vertical presets (`9:16`, `1:1`, `4:5`, `21:9`) with preview-only safe-zone guides |
| `datacut scene.py MyScene -w --variants 16:9,9:16,1:1` | Render one movie per aspect ratio (`MyScene_9x16.mp4`, ...); DataCut CSS `@media` adapts the layout |
| `datacut scene.py MyScene -w --thumbnail 1:05` | Save a 1280x720 PNG of the frame at that time, or at the end of a named chapter (`--thumbnail "Results"`); `--thumbnail_resolution WxH` |
| `datacut scene.py MyScene -w --no_youtube_chapters` | Skip `MyScene.chapters.txt`, the YouTube timestamps of the named chapters, written by default |
| `datacut scene.py MyScene --brand kits/brand.yml` | Use that brand kit (`--brand none` for none); by default the `brand.yml` beside `custom_config.yml` |
| `datacut new my_video --template data` | Scaffold a new project (see above) |
| `datacut scene.py MyScene -s` | Skip to the end and show the final frame |
| `datacut scene.py MyScene -n 3` | Skip ahead to the third animation |

Defaults such as output folders, asset paths, style and video quality live in `datacut/default_config.yml`. To override them, put a `custom_config.yml` in the directory you run DataCut from.

Only the `datacut` command (or `python -m datacut`) reads these flags. Importing `datacut` from pytest or your own script never parses that process's arguments, so `python -m pytest -x` works; to give an imported `datacut` flags, set `DATACUT_ARGS`, e.g. `DATACUT_ARGS="-w --hd" python render.py`.

### Migration note: text sizes (0.2.0 → 0.3.0)

Since 0.2.0, `Text`'s `font_size` is proportional (`font_size=24` is half as tall as 48); before, height grew with its square. To render a scene written before 0.2.0 at its old sizes, put

```yaml
text:
  legacy_font_scaling: True
```

in `custom_config.yml`, or call `set_legacy_font_scaling(True)` at the top of the scene file. `Text`, `MarkupText` and `Code` then size as they did; DataCut's own labels (buttons, badges, subtitles, timeline) keep their look. The switch logs a deprecation warning and will be removed: the lasting fix is to change the sizes, an old size `s` being `s * s / 48` now (24 → 12, 36 → 27, 72 → 108).

## Repository layout

| Path | Contents |
| --- | --- |
| `datacut/` | The engine (Python package, imported as `datacut`) |
| `native/` | `datacut_native`, the Rust core built with PyO3 (published as `datacut-native`) |
| `editor/` | The browser editor, deployed to GitHub Pages |
| `editor/browser_wasm/` | The Pyodide build: browser wheels, Pango and font loaders |
| `editor/docs/` | Editor documentation, examples, API Reference and thumbnails |
| `editor/scripts/` | Generators for the API Reference, thumbnails and fonts |
| `logo/` | The DataCut logo, rendered with DataCut (`logo/logo.py`) |
| `tests/` | Test suite |

## Development

Serve the editor locally:

```sh
python editor/serve.py
```

The Rust module builds with `maturin` (see `native/README.md`):

```sh
cd native
uvx maturin build --release --out dist
uv pip install dist/datacut_native-*.whl
```

On every push to `main` that touches `datacut/` or `native/`, a GitHub Actions workflow rebuilds the browser wheels, regenerates the API Reference and the Visual Mode thumbnails, and deploys the editor to GitHub Pages.

The editor's changelog (**What's New**) is generated from the GitHub releases by `editor/scripts/generate_changelog.py` (Python-Markdown, sanitized with nh3) on every Pages deployment, which also runs when a release is published or edited; locally, `pip install markdown nh3` and run the script to refresh `editor/docs/changelog.json`.

Publishing a GitHub release tagged `vX.Y.Z` (the version in `setup.cfg`) builds `datacut` and the `datacut-native` wheels for every platform and uploads them to PyPI.

## Credits

DataCut is a fork of [ManimGL](https://github.com/3b1b/manim), the animation engine created by Grant Sanderson. Many thanks to [3Blue1Brown](https://www.3blue1brown.com/) for building it and sharing it with the world.

The Inter typeface (`datacut/assets/fonts`) is by The Inter Project Authors and is used under the SIL Open Font License 1.1 (`datacut/assets/fonts/OFL.txt`).

## License

DataCut is released under the MIT license. See [LICENSE.md](LICENSE.md).
