// Massively expanded, manually authored Quickstart tour & DataCut + Editor documentation.
// Every code example is backed by a dedicated multi-file project in DOCS_EXAMPLES
// with a unique reserved ID ("example:...") and an "Add as project" button.
// All code examples are 100% pure native DataCut.

export { DOCS_EXAMPLES } from "./docs_examples.js";

export const QUICKSTART_STEPS = [
  {
    id: "welcome",
    title: "Welcome to the DataCut Editor",
    target: null,
    body: `
      <p>This environment lets you write and run <strong>DataCut</strong> animations directly in the browser with <strong>WebGPU</strong> acceleration, with nothing to install.</p>
      <p>Write <strong>pure native DataCut code</strong>: the editor automatically transforms it for the browser when you run it.</p>
      <p>This quick tour walks you through every part of the editor. You can <strong>skip it at any step</strong> and reopen it whenever you like with the <strong>Quickstart</strong> button. <strong>What's New</strong>, next to it, shows what each DataCut release brought.</p>
    `,
  },
  {
    id: "activity-bar",
    title: "Tool sidebar",
    target: "#activity-bar",
    body: `
      <p>Use the left bar to switch between workspace views:</p>
      <ul>
        <li><strong>Files:</strong> the full tree of the project's files and folders.</li>
        <li><strong>Projects:</strong> create, rename or switch between multiple independent projects, and share them by exporting or importing a <code>.zip</code>.</li>
        <li><strong>Fonts:</strong> built-in font catalog.</li>
        <li><strong>Packages:</strong> install PyPI packages with <code>micropip</code>.</li>
        <li><strong>Plugins:</strong> enable official plugins (ActualDataCut, GeoCut, PhysicsCut, SymCut, AlgoCut, SignalCut) or install community plugins from GitHub, URL, or JSON.</li>
        <li><strong>History:</strong> snapshots of your code taken on every Run and while you edit, with a diff against now and one-click restore.</li>
        <li><strong>Render Queue:</strong> queue several exports (scenes, chapters, ranges, PNG frames) and render them in one go.</li>
      </ul>
      <p>Click the active icon again to collapse the panel, or drag its right edge to resize it.</p>
    `,
  },
  {
    id: "files",
    title: "File Explorer (Files)",
    target: "#assets-panel",
    body: `
      <p>Each project has its own file system, accessible directly from Python (<code>import</code>, images, videos, audio, fonts, 3D models).</p>
      <ul>
        <li><strong>Active folder:</strong> click a folder (or a file inside it) to create/upload there; click the empty space at the bottom to go back to the root <code>/</code>.</li>
        <li><strong>Drag &amp; Drop:</strong> drag files from your computer or move files/folders internally. If a file already exists, you'll be asked to confirm before replacing it.</li>
        <li><strong>Shortcuts:</strong> <code>F2</code> to rename, <code>Delete</code>/<code>Backspace</code> to delete, and <strong>right-click</strong> to open the context menu.</li>
        <li><strong>Preview:</strong> open images, fonts (with live sample text), videos, audio, PDFs and SVGs directly in the editor. Uploaded fonts are registered automatically.</li>
      </ul>
    `,
  },
  {
    id: "projects",
    title: "Persistent projects",
    target: "#project-pill-btn",
    body: `
      <p>Click the project name in the top bar to switch projects or create a new one.</p>
      <p>All your files, folders and dependencies are saved automatically in the browser (IndexedDB), isolated per project.</p>
      <p>Start one from a <strong>template</strong> (the button next to <strong>New</strong>), give it a look in the <strong>Brand kit</strong> view, and send it to someone with <strong>Share</strong>: the code travels inside the link itself.</p>
    `,
  },
  {
    id: "editor",
    title: "Smart editor powered by Monaco",
    target: "#editor-wrap",
    body: `
      <p>When you open any <code>.py</code> file you get full Python assistance:</p>
      <ul>
        <li><strong>Full autocompletion:</strong> supports <code>from ... import *</code> from any library or local module.</li>
        <li><strong>Explicit and inferred typing:</strong> completes attributes and methods whether you annotate types (<code>x: StringMobject</code>) or they are inferred (<code>x = my_function()</code>).</li>
        <li><strong>Hover and Signature Help:</strong> hover over any symbol to see its signature and docstring, and see the current parameter highlighted as you type calls. DataCut's parameters show their range, example value and label too.</li>
        <li><strong>Errors at the line:</strong> when a run fails, the line that raised gets a red marker, with a hint for common mistakes.</li>
        <li>Use <strong>Lint</strong> and <strong>Format</strong> in the top bar to check your code and format it with Black.</li>
      </ul>
    `,
  },
  {
    id: "visual-mode",
    title: "Visual Mode (Drag & Drop)",
    target: "#mode-visual-btn",
    body: `
      <p>Switch between <strong>Code</strong> and <strong>Visual</strong> in the top bar at any time with <strong>100% lossless AST sync</strong> (custom helpers, loops, comments and external libraries like <code>pandas</code> are preserved verbatim).</p>
      <ul>
        <li><strong>Drag &amp; Drop Palette:</strong> every shape, 3D mesh, light, text, <strong>Axes / NumberLine</strong>, <strong>Graph</strong>, animation and VFX has its own thumbnail, and so do your project's classes. Drop a mobject where you want it on the canvas or a timeline track.</li>
        <li><strong>Drop onto an object:</strong> an animation or VFX dropped on a mobject applies to it (hold <code>Alt</code> for the part under the pointer). For a transformation such as <code>Transform</code>, you then <strong>click the target object</strong>, and <code>Transform(sq, c)</code> is written. Press <code>Esc</code> to cancel.</li>
        <li><strong>Typed inspector:</strong> each parameter gets the right control (sliders, colors, fonts, directions, dropdowns, nested configs like <code>axis_config</code>) and previews live before you <strong>Apply</strong>. The <strong>Methods</strong> card lists every method, inherited ones included, to apply or animate.</li>
        <li><strong>Pen tool (<code>P</code>):</strong> draw Bézier paths like in Illustrator, and get a <code>PenPath</code> back in your code.</li>
        <li><strong>Direct Canvas Manipulation:</strong> hover over mobjects to highlight and click <strong>children &amp; grandchildren</strong> (<code>eq[0][2]</code>) directly; drag the gizmo to move, <code>Shift+Wheel</code> to scale, drag the rotate handle or press <code>Alt+X/Y/Z+Wheel</code> for 3D rotation, <code>Delete</code> to destroy, and <code>Ctrl+Z/Y</code> to undo/redo.</li>
        <li><strong>Multi-Track Timeline:</strong> scrub or click <strong>Play / Pause</strong> (enabled once the initial render pass finishes), toggle the <strong>Magnet</strong> for grid/angle/clip snapping, and drag declarations (<code>mob = ...</code>), <code>self.add(..., at=t)</code>, <code>self.remove(..., at=t)</code>, or <code>self.play_background(..., at=t)</code> clips horizontally to retime them.</li>
        <li><strong>Narration:</strong> the <strong>Narration</strong> track shows every word your voice-over says. Click a word to make the selected step start when it is said, and open the <strong>🎙 Narration</strong> panel to record, transcribe with Whisper on your GPU, edit the transcript, add chapters, subtitles and captions.</li>
        <li><strong>Pro Tools:</strong> live-validated <code>Text</code>/<code>MarkupText</code>/<code>Typst</code>/<code>Tex</code>/<code>Code</code> editor (with bundled <code>Consolas</code>), <strong>Axes &amp; NumberLine</strong> coordinate numbers &amp; custom labels (one row each: type <code>π</code>, <code>2π</code> or <code>1.5</code>), <strong>Typst → Typst Equation Morph</strong> (part-by-part mapping, <code>from_copy</code>, <code>path_arc</code>/<code>path_func</code>), <strong>Keyframe Animator</strong>, and an interactive <strong>Cubic-Bezier Spline Editor</strong> for custom <code>rate_func</code>s.</li>
      </ul>
    `,
  },
  {
    id: "run",
    title: "Run and select scenes",
    target: ".tb-center",
    body: `
      <p>Control execution from the center group:</p>
      <ul>
        <li><strong>Run:</strong> runs the scene, keeping the current timeline position when you re-run the same scene.</li>
        <li><strong>Plain scripts:</strong> code with no <code>Scene</code> class also runs, as an ordinary Python script; what it prints appears in the <strong>Output</strong> panel under the canvas.</li>
        <li><strong>Restart:</strong> restarts the scene from second 0.</li>
        <li><strong>Stop:</strong> stops the current playback.</li>
        <li><strong>Scene selector:</strong> if your file defines several classes that inherit from <code>Scene</code>, a dropdown menu appears automatically so you can choose which one to render.</li>
      </ul>
    `,
  },
  {
    id: "preview",
    title: "Interactive canvas and timeline",
    target: "#preview-wrap",
    body: `
      <p>The WebGPU preview is fully interactive:</p>
      <ul>
        <li>Use the <strong>mouse and scroll wheel</strong> on the canvas to zoom, pan or trigger your scene's interactive events.</li>
        <li>Navigate your scene's past with <code>p</code> (open/close timeline), <code>,</code> / <code>.</code> (frame by frame), <code>Ctrl+←</code> / <code>Ctrl+→</code> (chapters) and <code>Space</code>.</li>
        <li>Press <strong>Full Screen</strong> to expand the canvas to full screen.</li>
      </ul>
    `,
  },
  {
    id: "web-code",
    title: "Automatic transformation for the Web",
    target: "#preview-drawer",
    body: `
      <p>Your native DataCut code is translated automatically before running in the browser.</p>
      <p>You don't need to modify your Python code or learn any special web API. If you ever want to inspect the result, you can expand the <strong>Generated Web Code</strong> panel at the bottom.</p>
    `,
  },
  {
    id: "finish",
    title: "Ready to create!",
    target: null,
    isFinal: true,
    body: `
      <p>You now know all of the editor's tools.</p>
      <p>Explore the <strong>full Documentation</strong> to dive deeper into every editor feature, learn DataCut with interactive examples you can <strong>preview right inside the docs</strong> or <strong>add as a project in one click</strong>, see what's new compared to <code>3b1b/manim</code>, and browse the <strong>API Reference</strong>.</p>
    `,
  },
];

export const DOCS_SECTIONS = [
  {
    id: "intro",
    title: "Introduction",
    html: `
      <h1>DataCut Web Editor</h1>
      <p>This environment runs <strong>DataCut</strong> in real time directly in the browser using <strong>WebGPU</strong> and <strong>Pyodide</strong>, while staying fully compatible with native desktop Python code.</p>

      <div class="doc-callout">
        <strong>100% native code, automatic transformation:</strong>
        Always write pure, synchronous DataCut code (<code>Typst(...)</code>, <code>Text(...)</code>, <code>Tex(...)</code>, <code>self.play(...)</code>, <code>self.wait(...)</code>, etc.). The editor analyzes your code's AST and automatically converts it to browser-compatible code before running it. Every example you see here is pure native code, and you can open it as a project in one click.
      </div>

      <h2>Your first scene</h2>
      <p>Every animation is defined by subclassing <code>Scene</code> and implementing <code>construct(self)</code>. Use <code>name="..."</code> in <code>self.play()</code> to name chapters in the timeline:</p>
      <div class="doc-example" data-example-id="example:intro-hello-manim"></div>

      <h2><code>*</code> or qualified imports</h2>
      <p>You can use <code>from datacut import *</code> or import the module with an alias (<code>import datacut as ml</code>, <code>import datacut</code>). Both autocompletion and the automatic transformation support every import style:</p>
      <div class="doc-example" data-example-id="example:intro-qualified-imports"></div>

      <h2>Multi-file projects</h2>
      <p>Since each project has its own complete file system, you can organize utilities in subfolders and import them normally from <code>main.py</code>:</p>
      <div class="doc-example" data-example-id="example:multifile-modules"></div>
    `,
  },
  {
    id: "local-install",
    title: "Local Installation",
    html: `
      <h1>Local Installation (Desktop / OS)</h1>
      <p>To run DataCut (<a href="https://github.com/MathItYT/datacut" target="_blank" rel="noopener noreferrer">source on GitHub</a>) directly on your operating system —with maximum native performance, GPU video encoding, audio recording and hot reload— install it with <strong>pip</strong> or <strong>uv</strong>.</p>

      <h2>Option 1: With <code>pip</code></h2>
      <pre><code class="lang-bash">pip install datacut</code></pre>

      <h2>Option 2: With <code>uv</code> in a project (<code>pyproject.toml</code>)</h2>
      <p>If you work inside a project managed by <code>uv</code> (you can start one with <code>uv init</code>):</p>
      <pre><code class="lang-bash">uv add datacut</code></pre>
      <p>Run your scenes using the project's environment:</p>
      <pre><code class="lang-bash">uv run datacut main.py HelloDataCut</code></pre>

      <h2>Option 3: With <code>uv</code> without a project</h2>
      <p>If you prefer to install directly into the active virtual environment without a <code>pyproject.toml</code>:</p>
      <pre><code class="lang-bash">uv pip install datacut</code></pre>

      <p>DataCut's Rust core, <code>datacut-native</code>, is installed with it as a prebuilt wheel for Windows, macOS and Linux. You also need <a href="https://ffmpeg.org/" target="_blank" rel="noopener noreferrer">FFmpeg</a> to export video, and a LaTeX distribution only if you use <code>Tex</code>.</p>

      <h2>Working on DataCut itself</h2>
      <p>Clone the repository and install it in editable mode, with the Rust core built from <code>native/</code> (this needs <a href="https://rustup.rs" target="_blank" rel="noopener noreferrer">Rust</a>):</p>
      <pre><code class="lang-bash">git clone https://github.com/MathItYT/datacut.git
cd datacut
pip install ./native
pip install -e .</code></pre>

      <h2>Most common CLI commands and flags</h2>
      <table>
        <thead><tr><th>Command</th><th>Effect</th></tr></thead>
        <tbody>
          <tr><td><code>datacut scene.py MyScene</code></td><td>Opens the interactive WebGPU window</td></tr>
          <tr><td><code>datacut scene.py MyScene -w</code></td><td>Renders and exports to a video file (requires FFmpeg)</td></tr>
          <tr><td><code>datacut scene.py MyScene -w --quality youtube</code></td><td>Quality profiles: <code>preview</code>, <code>youtube</code>, <code>master</code>, <code>alpha</code>, <code>lossless</code></td></tr>
          <tr><td><code>datacut scene.py MyScene -w --encoder gpu</code></td><td>Uses the GPU's hardware video encoder (<code>auto</code>, <code>gpu</code>, <code>cpu</code>)</td></tr>
          <tr><td><code>datacut scene.py MyScene -w --incremental</code></td><td>Incremental rendering: reuses unchanged segments</td></tr>
          <tr><td><code>datacut scene.py MyScene -w --cache_sections</code></td><td>Section cache for long scenes: redraws only from the first chapter (play or wait) whose code or inputs changed and joins the earlier ones from the last render without re-encoding. Stricter than <code>--incremental</code>: nothing after a change is reused, and any edit above the current line of <code>construct</code>, to a global or helper, or to a file in the scene's folder or asset folders redraws everything after it. Pieces live in <code>.sections/&lt;Scene&gt;/</code> beside the movie (delete it to start over); also <code>cache_sections: True</code> under <code>file_writer:</code> in <code>custom_config.yml</code>. Not seen: files read from other folders, the network, or the wall clock read by an updater, so render those scenes whole</td></tr>
          <tr><td><code>datacut scene.py MyScene --autoreload</code></td><td>Automatically reloads the scene when you save changes</td></tr>
          <tr><td><code>datacut scene.py MyScene --presenter_mode</code></td><td>Interactive slide-by-slide presentation mode</td></tr>
          <tr><td><code>datacut scene.py MyScene -t -w</code></td><td>Exports video with a transparent background (alpha channel)</td></tr>
          <tr><td><code>datacut scene.py MyScene -r 1920x1080 --fps 60</code></td><td>Sets a custom resolution and frame rate</td></tr>
          <tr><td><code>datacut scene.py MyScene --aspect 9:16 --safe_zones youtube_shorts</code></td><td>Vertical Shorts/Reels/TikTok preset (<code>9:16</code>, <code>1:1</code>, <code>4:5</code>, <code>21:9</code>) with preview-only safe-zone guides</td></tr>
          <tr><td>Publishing</td><td>None</td><td>YouTube chapter timestamps, thumbnails, aspect variants in one command, <code>datacut new</code> project templates and brand kits (<code>brand.yml</code>, <code>BrandIntro</code>/<code>BrandOutro</code>)</td></tr>
          <tr><td><code>datacut new my_video --template explainer</code></td><td>Scaffolds a project: <code>assets/</code>, <code>scenes/main.py</code>, <code>custom_config.yml</code>, <code>brand.yml</code>, <code>brand.css</code> (templates <code>basic</code>, <code>explainer</code>, <code>data</code>, <code>shorts</code>; <code>--force</code> for a non-empty folder)</td></tr>
          <tr><td><code>datacut scene.py MyScene -w --variants 16:9,9:16,1:1</code></td><td>Renders one movie per aspect ratio (<code>MyScene_9x16.mp4</code>, ...); CSS <code>@media</code> adapts</td></tr>
          <tr><td><code>datacut scene.py MyScene -w --thumbnail 1:05</code></td><td>Saves a 1280&times;720 PNG thumbnail of the frame at that time, or of the end of a named chapter (<code>--thumbnail "Results"</code>); <code>--thumbnail_resolution 1080x1920</code></td></tr>
          <tr><td><code>datacut scene.py MyScene -w --no_youtube_chapters</code></td><td>Skips <code>MyScene.chapters.txt</code>, the YouTube timestamps of the named chapters (written by default)</td></tr>
          <tr><td><code>datacut scene.py MyScene --brand kits/brand.yml</code></td><td>Uses that brand kit (<code>--brand none</code> for none); by default <code>brand.yml</code> beside <code>custom_config.yml</code></td></tr>
        </tbody>
      </table>
      <p>Only the <code>datacut</code> command (or <code>python -m datacut</code>) reads these flags. Importing <code>datacut</code> from pytest or your own script never parses that process's arguments, so <code>python -m pytest -x</code> works; to give an imported <code>datacut</code> flags, set the <code>DATACUT_ARGS</code> environment variable, e.g. <code>DATACUT_ARGS="-w --hd" python render.py</code>.</p>
    `,
  },
  {
    id: "editor-guide",
    title: "Editor Guide",
    html: `
      <h1>Complete Web Editor Guide</h1>
      <p>The editor is designed as a full IDE right in your browser, persisting everything locally in IndexedDB.</p>

      <h2>1. File Explorer (<code>Files</code>)</h2>
      <ul>
        <li><strong>Dedicated file system per project:</strong> each project has its own independent tree of folders and files, mounted as Python's working directory so that <code>import</code>, <code>ImageMobject</code>, <code>SVGMobject</code>, <code>load_model</code> and <code>open()</code> work with clean relative paths.</li>
        <li><strong>Active folder:</strong>
          <ul>
            <li>Click a folder → that folder becomes active.</li>
            <li>Click a file → its parent folder becomes active.</li>
            <li>Click the empty space at the bottom of the explorer (or the <code>Active folder: /...</code> bar) → go back to the project root (<code>/</code>).</li>
          </ul>
        </li>
        <li><strong>Create, move, rename and delete:</strong> use the header buttons, the <strong>right-click context menu</strong>, <strong>Drag &amp; Drop</strong> (both external from your PC, with a replace prompt if the file already exists, and internal to move files/folders between folders), <code>F2</code> to rename inline and <code>Delete</code>/<code>Backspace</code> to delete.</li>
        <li><strong>Built-in preview:</strong> click images (PNG, JPG, WebP, GIF, SVG with a toggle between preview and XML code), fonts (with a live text box and a button to insert <code>font="..."</code>), videos, audio and PDFs.</li>
        <li><strong>Automatic font registration:</strong> when you upload a <code>.ttf</code>, <code>.otf</code>, <code>.woff</code> or <code>.woff2</code>, the font is registered automatically in Pango/Typst and a notification shows its family name. <strong>Important:</strong> only <strong>static fonts</strong> are supported (separate files for Regular, Bold, Italic, etc.); <strong>variable fonts cannot be loaded</strong> (<code>VariableFont</code> / axes like <code>[wght]</code>, <code>[opsz,wght]</code>).</li>
      </ul>

      <h3>Sharing projects (<code>.zip</code>)</h3>
      <ul>
        <li><strong>Export:</strong> in the <strong>Projects</strong> panel, the export button downloads the current project (every file and folder) as a <code>.zip</code>, ready to send to someone else.</li>
        <li><strong>Import:</strong> the import button opens a <code>.zip</code> and adds its contents as a <strong>new</strong> project, so none of your projects is ever overwritten. It accepts zips exported from the editor and any ordinary <code>.zip</code> of a folder (a single top-level folder is unwrapped automatically).</li>
        <li>Installed packages are not part of the <code>.zip</code>: they are shared by all projects in your browser, so install them again from the <strong>Packages</strong> panel if needed.</li>
      </ul>

      <h3>Sharing by link</h3>
      <ul>
        <li><strong>Direct link (<code>#p=...</code>):</strong> <strong>Share</strong> (top bar, or the share button in the <strong>Projects</strong> panel) compresses the project's text files (code, CSS, JSON, CSV, under 64&nbsp;KB each) and the selected scene into the URL fragment after <code>#p=</code> and copies it to the clipboard. That part never leaves the browser: nothing is uploaded to any server. Toggle <strong>Current file only</strong> to keep the link short for multi-file projects, and watch the live badge for Discord's 2,000-character limit.</li>
        <li><strong>Short link for Discord (<code>#gist=&lt;id&gt;</code>, ~55 characters):</strong> for longer scenes or multi-file projects, create a secret GitHub Gist right from the Share dialog (using a personal access token with the <code>gist</code> scope, kept only in your browser's <code>localStorage</code>) or paste any existing GitHub Gist URL/ID to turn it into a short <code>#gist=&lt;id&gt;</code> link.</li>
        <li>Images, video, audio, fonts and other binary files are not included in links; use the <strong>Export .zip</strong> button right inside the Share dialog to share a complete project with assets (you can drop a <code>.zip</code> straight into Discord).</li>
        <li><strong>Opening a link:</strong> a banner offers to open the shared project (from <code>#p=...</code> or <code>#gist=...</code>) as a <strong>new</strong> project named "… (shared)". Your current project is not changed: it is saved first, with a <em>Before import</em> snapshot in its <strong>History</strong>. <strong>Dismiss</strong> removes the link's project from the address bar without opening it.</li>
      </ul>

      <h3>New from a template</h3>
      <p>The template button next to <strong>New</strong> in the <strong>Projects</strong> panel creates a project from the templates of <code>datacut new</code>: <code>basic</code> (a title and a shape), <code>explainer</code> (named chapters), <code>data</code> (a bar chart) and <code>shorts</code> (9:16 with safe zones, which also switches the preview to 9:16). The editor reads the templates from DataCut itself, so they always match the command line. The project gets <code>main.py</code> (the scene), <code>brand.py</code> (the brand kit, see below) and <code>brand.css</code>.</p>

      <h3>Brand kit</h3>
      <p>The <strong>Brand kit</strong> view (palette icon in the left bar) edits the project's colors (primary, secondary, accent, background, text), heading and body fonts, logo (an image of the project) and the titles of the intro and outro cards, with a live preview. <strong>Apply to project</strong> writes them to <code>brand.py</code> and adds <code>from brand import *</code> to the file that runs, after its imports, if it is missing. When the code runs, <code>brand.py</code> makes the kit the run's brand: <code>self.brand</code>, <code>self.play_intro()</code>, <code>self.play_outro()</code>, <code>BrandTitleCard</code>, <code>BrandIntro</code> and <code>BrandOutro</code> use it, and the background, <code>Text</code>'s font and the default color follow it.</p>
      <ul>
        <li><code>brand.py</code> holds one <code>Brand({...})</code> call with a plain dict, the same settings as a desktop <code>brand.yml</code>. You can edit it by hand: the panel reads the dict back. If you change it so that the panel can no longer read it, the panel asks before replacing it.</li>
        <li>With no <code>brand.py</code>, the panel starts from a <code>brand.yml</code> in the project (from a desktop project you imported), or from the defaults of <code>datacut new</code>.</li>
        <li>Fonts must be available in the browser: the editor bundles Inter; load others from the <strong>Fonts</strong> view or upload them.</li>
      </ul>

      <h2>2. Smart Assistance in Monaco</h2>
      <ul>
        <li><strong>Dynamic <code>import *</code> autocompletion:</strong> works with any library (DataCut, the stdlib, packages installed with <code>micropip</code> and your own <code>.py</code> files).</li>
        <li><strong>Completion from explicit and inferred types:</strong> if you write <code>x: StringMobject</code> or <code>x = make_formula()</code>, typing <code>x.</code> gives you every method and property of the actual type (including fluent chaining such as <code>Typst("x").set_color(RED).</code> and <code>.animate.</code>).</li>
        <li><strong>Hover and Signature Help:</strong> hover over any symbol to see its signature and docstring, and see the active parameter highlighted as you type arguments.</li>
        <li><strong>Editor metadata in hover and completions:</strong> for DataCut classes and functions, the hover lists the parameters with what the Visual Editor knows about them: their label, slider range and limits, choices, example value and kind (color, font, file...). Signature help shows the same for the parameter you are typing, including keywords passed on through <code>**kwargs</code> (<code>Circle(fill_opacity=</code>). Inside a call, completions offer the keyword arguments first (<code>Circle(rad</code> → <code>radius=</code>).</li>
        <li><strong>Lint and Format:</strong> check for errors with <code>pyflakes</code> and format your code with <code>Black</code>.</li>
        <li><strong>Runtime errors point at the line:</strong> when a run raises an error, the line of your code it came from gets a red marker with the message, and the editor goes to that line. The error panel starts with a summary and a <em>file, line</em> button that opens the file at that line, including errors raised in another module of the project (the line of the open file that led there is marked too). Line numbers are those of your code, not of the code transformed for the browser. Common mistakes get a hint: a misspelled name (<em>Did you mean <code>Circle</code>?</em>), a missing chart column (the table's columns), a missing file (the project's files, and the closest name), and a missing module.</li>
      </ul>

      <h2>3. Multiple Scenes in One File</h2>
      <p>When a <code>.py</code> file defines more than one class inheriting from <code>Scene</code>, a dropdown selector appears next to <strong>Run</strong> (ignoring the library's own scenes such as <code>ThreeDScene</code>). Try adding this example:</p>
      <div class="doc-example" data-example-id="example:scenes-multiple"></div>
      <p>The other scenes of the file can also play <strong>inside</strong> the selected one, each as a <code>VideoMobject.from_scene(OtherScene)</code>. Several can play at once, and in Visual Mode the timeline rewinds and replays them with the scene that holds them (see <strong>Images, SVG and Video</strong>).</p>

      <h3>Python scripts without scenes</h3>
      <p>A file doesn't need a <code>Scene</code> to run. If it defines none, <strong>Run</strong> executes it as a plain Python script: nothing is drawn on the canvas, and everything it prints (<code>print()</code>, <code>sys.stderr</code>) appears in the <strong>Output</strong> panel below the canvas. Scripts can import your project's modules, read and write project files, and use DataCut objects (for example to measure a <code>Text</code>). <code>if __name__ == "__main__":</code> blocks run as usual, and <code>sys.exit(0)</code> ends the script cleanly.</p>
      <pre><code class="lang-python">import numpy as np

data = np.random.default_rng(0).normal(size=1000)
print(f"mean = {data.mean():.3f}, std = {data.std():.3f}")</code></pre>
      <p>The <strong>Output</strong> panel also shows what scenes print while they play; it is cleared on every run.</p>

      <h2>4. Browser Video/PNG Export, Aspect Ratios and Safe Zones</h2>
      <ul>
        <li><strong>Aspect Ratio Selector:</strong> switch the preview canvas between <code>16:9</code>, <code>9:16</code> (Shorts/Reels/TikTok), <code>1:1</code>, <code>4:5</code> and <code>21:9</code> directly from the preview header.</li>
        <li><strong>Safe Zones:</strong> overlay preview-only UI guides for <strong>YouTube Shorts</strong>, <strong>TikTok</strong>, <strong>Instagram Reels</strong> and <strong>Broadcast Safe</strong>. Guides are never included in exported images or videos.</li>
        <li><strong>PNG &amp; Video Export:</strong> click <strong>PNG</strong> to render and snapshot the current WebGPU frame at full export resolution (1080p–4K matching the active aspect ratio), or <strong>Video</strong> to record either the full scene from <code>t=0</code> or a manual interactive session at 720p/1080p/1440p/4K, 30/60 FPS, and high bitrates (25–120 Mbps) as <code>.mp4</code> / <code>.webm</code>.</li>
      </ul>

      <h2>5. What's New &amp; In-Place Example Previews</h2>
      <p>Every interactive example card in these Docs has a <strong>Preview</strong> button alongside <strong>Copy</strong> and <strong>Add as project</strong>: clicking <strong>Preview</strong> runs the example right inside the card using the editor's live WebGPU canvas without touching your project's files. Use <strong>Replay</strong> to watch it again, or <strong>Close preview</strong> (or <strong>Back to my scene</strong>) to return the canvas to your own scene.</p>
      <p>When the editor opens on a new version of DataCut, a <strong>What's New</strong> window shows the changelog of every release since the last one you saw: what was added, what changed in behavior and what was fixed. Close it with <strong>Got it</strong>, <code>Esc</code> or a click outside, and it won't open again until the next release. The <strong>What's New</strong> button in the top bar shows the full changelog at any time; a green dot on it means there is a release you haven't seen yet. On your very first visit the Quickstart greets you instead, and the changelog waits for the next release.</p>
      <p>The changelog is the release notes published on <a href="https://github.com/MathItYT/datacut/releases" target="_blank" rel="noopener noreferrer">GitHub</a>, so the editor and GitHub always say the same thing.</p>

      <h2>6. Keyboard Shortcuts</h2>
      <table>
        <thead><tr><th>Shortcut</th><th>Context</th><th>Action</th></tr></thead>
        <tbody>
          <tr><td><code>F2</code></td><td>Files panel</td><td>Rename the selected file or folder</td></tr>
          <tr><td><code>Del</code> / <code>Backspace</code></td><td>Files panel</td><td>Delete the selected file or folder</td></tr>
          <tr><td><code>p</code></td><td>Canvas</td><td>Enter or exit Timeline mode (past)</td></tr>
          <tr><td><code>,</code> / <code>.</code></td><td>Canvas</td><td>Step back or forward 1 frame</td></tr>
          <tr><td><code>Ctrl+←</code> / <code>Ctrl+→</code></td><td>Canvas</td><td>Jump to the previous or next chapter</td></tr>
          <tr><td><code>Home</code> / <code>End</code></td><td>Canvas</td><td>Go to the start or return to the present</td></tr>
          <tr><td><code>Space</code></td><td>Canvas (past)</td><td>Play / pause from the past</td></tr>
          <tr><td><code>[</code> / <code>]</code> and <code>Shift+E</code></td><td>Canvas</td><td>Mark a range and export it</td></tr>
          <tr><td><code>Shift+Delete</code></td><td>Canvas (past)</td><td>Erase the future from the current frame</td></tr>
          <tr><td><code>Shift+P</code></td><td>Canvas</td><td>Show / hide the performance overlay (FPS)</td></tr>
          <tr><td><code>Shift+G</code></td><td>Canvas</td><td>Show / hide preview-only safe-zone guides</td></tr>
          <tr><td><code>Shift+R</code> / <code>M</code> / <code>O</code></td><td>Canvas</td><td>Record interaction / play back / generate code</td></tr>
          <tr><td><code>P</code></td><td>Visual Mode canvas</td><td>Pen tool on / off</td></tr>
          <tr><td><code>Enter</code> / double-click, <code>Backspace</code></td><td>Pen tool</td><td>Finish the path open / remove its last anchor</td></tr>
          <tr><td><code>Alt</code> (hold)</td><td>Visual Mode drop or target pick</td><td>Aim at the part under the pointer (<code>eq[0][2]</code>) instead of the whole object</td></tr>
          <tr><td><code>Esc</code></td><td>Visual Mode</td><td>Cancel picking a transformation's target, or end the pen path</td></tr>
          <tr><td><code>Ctrl+Z</code> / <code>Ctrl+Y</code></td><td>Visual Mode</td><td>Undo / redo a visual edit</td></tr>
        </tbody>
      </table>
    `,
  },
  {
    id: "visual-mode-guide",
    title: "Visual Mode",
    html: `
      <h1>Visual Mode (Lossless AST Motion Editor)</h1>
      <p>Click <strong>Visual</strong> in the top bar to switch from Monaco Code Mode to a 4-dock motion graphics studio powered by the live WebGPU canvas. Every visual edit patches your Python AST surgically—preserving imports, comments, loops, helper functions, and external libraries like <code>pandas</code> or <code>numpy</code>.</p>

      <h2>1. Drag-and-Drop Shelf &amp; Axis-Bound Graphs</h2>
      <ul>
        <li><strong>Thumbnails:</strong> every mobject, animation and VFX on the shelf shows its own thumbnail: shapes in their colors, animations as frames of the motion, VFX rendered on a few shapes.</li>
        <li><strong>Objects, Animations, VFX &amp; Scripts:</strong> drag mobjects onto the canvas or any timeline track. Drop an animation or VFX <strong>onto a mobject on the canvas</strong> and it applies to that mobject; the hovered object lights up and the status bar says <em>Apply FadeIn to sq</em> before you let go. A VFX dropped on empty canvas goes to the camera (<code>self.frame</code>). Drop on a layer track instead to place it at an exact second. Clicking a chip applies it to the selected object.</li>
        <li><strong>Whole object or a part:</strong> a drop applies to the whole object. Hold <code>Alt</code> to aim at the part under the pointer (<code>eq[0][2]</code>).</li>
        <li><strong>Transformations pick their target:</strong> <code>Transform</code>, <code>ReplacementTransform</code>, <code>TransformFromCopy</code>, <code>FadeTransform</code>, <code>TransformMatchingShapes</code>/<code>Strings</code>/<code>Tex</code> and the like turn one object into another. Drop one on the source and a banner asks for the target: <strong>click the other object</strong> on the canvas (or its layer) and <code>Transform(sq, c)</code> is written. <code>Esc</code> or <em>Cancel</em> backs out. If the scene has no other object, it transforms into a shifted copy.</li>
        <li><strong>Automatic Custom Class Discovery:</strong> any subclass of <code>Mobject</code>, <code>Animation</code>, <code>CustomVFX</code>, <code>SceneTask</code>, or <code>Material</code> defined across your project's <code>.py</code> files appears automatically in the gallery, with its own thumbnail (see section 5), and auto-imports when dropped.</li>
        <li><strong>Axis-Bound Graphs:</strong> when your scene has an <code>Axes</code>, <code>ThreeDAxes</code>, <code>NumberPlane</code>, or <code>ComplexPlane</code>, use the <strong>Graph Axis Target</strong> selector (or drop directly onto an axis on the canvas/timeline) so dragging <code>FunctionGraph</code> or <code>ParametricCurve</code> generates <code>ax.get_graph(...)</code> or <code>ax.get_parametric_curve(...)</code> automatically.</li>
      </ul>

      <h2>2. Direct Canvas Selection, Submobjects &amp; 3D Gizmo</h2>
      <ul>
        <li><strong>Child &amp; Grandchild Priority Hover:</strong> moving your mouse over any mobject highlights the deepest submobject under the cursor (such as individual glyphs <code>eq[0][2]</code> inside a <code>Typst</code> equation or elements of a <code>VGroup</code>). Click to select it and use the breadcrumb bar in the right inspector to step back up to parent levels.</li>
        <li><strong>Live GPU Preview:</strong> drag the move handle to reposition (updates <code>.move_to(...)</code> in place), hold <code>Shift+Wheel</code> to scale, and drag the rotate handle (with <code>X</code>/<code>Y</code>/<code>Z</code> axis pills) or hold <code>Alt+X/Y/Z+Wheel</code> to rotate in 3D.</li>
        <li><strong>Magnet Snapping:</strong> toggle the <strong>Magnet</strong> button in the timeline bar to snap positions (0.25u grid), scale (<code>1×</code>), notable angles (<code>0°</code>, <code>±30°</code>, <code>±45°</code>, <code>±60°</code>, <code>±90°</code>, <code>±180°</code>), and timeline clip edges.</li>
        <li><strong>Undo / Redo &amp; Cascading Delete:</strong> press <code>Ctrl+Z</code> / <code>Ctrl+Y</code> to undo/redo visual edits, and <code>Delete</code> / <code>Backspace</code> to cleanly remove an object along with its animations, VFX, and tasks.</li>
        <li><strong>Pen tool:</strong> press <code>P</code> or the <strong>Pen tool</strong> button at the head of the Shapes shelf.
          <ul>
            <li>Click to place a corner; drag to pull out smooth, mirrored handles (<code>Alt</code> breaks them into a cusp, <code>Shift</code> snaps to 45°).</li>
            <li>Click the first anchor to close the path (closed paths are filled). <code>Enter</code> or a double-click ends it open, and <code>Backspace</code> removes the last anchor.</li>
            <li>The path is written as <code>PenPath([(x, y), ((x, y), handle_in, handle_out), ...], closed=True)</code>.</li>
            <li>Select a <code>PenPath</code> later to drag its anchors and handles; double-click an anchor to switch between smooth and corner.</li>
          </ul>
        </li>
      </ul>

      <h2>3. Inspector: Parameters, Construction &amp; Methods</h2>
      <ul>
        <li><strong>Parameters, one control each:</strong> the controls come from the class's own type hints (see section 5):
          <ul>
            <li>sliders for numbers and angles (bounded where a value must be positive, such as radii and widths);</li>
            <li>swatches for colors, a font picker, direction pickers for points;</li>
            <li>dropdowns for choices and rate functions;</li>
            <li>text boxes that validate <code>SVGMobject</code>/<code>ShaderMobject</code> source as you type.</li>
          </ul>
          Every edit <strong>previews live</strong> on the canvas; <strong>Apply</strong> writes it to your code, and <code>↺</code> returns a parameter to its default. Parameters that exclude each other (such as <code>width</code> or <code>height</code> or <code>scale_factor</code>) are flagged when two are set.</li>
        <li><strong>Configs are typed too:</strong> dictionaries such as <code>axis_config</code>, <code>x_axis_config</code>, <code>y_axis_config</code>, <code>tip_config</code> or <code>background_line_style</code> open as nested fields with the arguments of what they configure. For example, <code>axis_config</code> offers <code>NumberLine</code>'s, without the range and length that <code>Axes</code> sets itself. Coloring the axes red writes <code>Axes(axis_config=dict(color=RED))</code>.</li>
        <li><strong>Construction:</strong> a class built in more than one way shows a selector. For example, a <code>FunctionGraph</code> can be standalone or built with <code>ax.get_graph(...)</code>, and a <code>VideoMobject</code> from a file or with <code>VideoMobject.from_scene(...)</code>. Switching rewrites the call and keeps the arguments both ways share.</li>
        <li><strong>Methods:</strong> every method the editor offers, <strong>inherited ones included</strong> (an <code>Axes</code> lists <code>Mobject</code>'s and <code>VMobject</code>'s too), grouped by category with typed arguments. <strong>Apply</strong> adds <code>mob.method(...)</code>; <strong>Animate</strong> adds <code>self.play(mob.animate.method(...))</code>.</li>
        <li><strong>Scenes in scenes:</strong> for <code>VideoMobject.from_scene</code>, the <code>scene</code> parameter is a dropdown of the file's other scenes (the one being edited is left out, as it would play itself).</li>
      </ul>

      <h2>4. Multi-Track Continuous Timeline</h2>
      <ul>
        <li><strong>Play / Pause &amp; Scrubbing:</strong> Visual Mode automatically runs your scene so the timeline snapshots are ready. The Play/Pause button stays disabled during the initial render pass and activates as soon as the scene finishes, letting you scrub, pause, and replay freely.</li>
        <li><strong>Drag Clips &amp; Declarations in Time:</strong> drag any declaration (<code>mob = ...</code>), <code>self.add(..., at=t)</code>, <code>self.remove(..., at=t)</code>, <code>self.play(...)</code>, or <code>self.play_background(..., at=t)</code> clip horizontally to retime it, and drag the right edge of animation/wait clips to resize duration.</li>
        <li><strong>Embedded scenes follow the playhead:</strong> scrubbing back and forth also rewinds and replays every <code>VideoMobject.from_scene(...)</code>, so each one shows the frame of its own scene at that moment.</li>
      </ul>

      <h3>Narration track, chapters, subtitles and captions</h3>
      <p>A scene with a voice-over (<code>add_sound(..., voice=True)</code>) gets a <strong>Narration</strong> track showing its words: click one to make the selected step wait for it. The <strong>🎙 Narration</strong> button opens the panel to record, transcribe, edit the transcript, and add chapters, subtitles and captions. See <a href="#" data-doc-link="narration">Narration, Subtitles and Captions</a>.</p>

      <h2>5. Typography, Axes Numbers, Equation Morph, Keyframes &amp; Splines</h2>
      <ul>
        <li><strong>Live-Validated Text Editor:</strong> edit <code>Text</code>, <code>MarkupText</code>, <code>Typst</code>, <code>TypstText</code>, <code>Tex</code>, <code>TexText</code>, and <code>Code</code> (with bundled <code>Consolas</code> and the full font registry). The <strong>Apply Text</strong> button validates Pango/Typst/XML live and highlights syntax errors in red before patching your code.</li>
        <li><strong>Axes &amp; NumberLine Numbers:</strong> configure automatic coordinate numbers (<code>add_coordinate_labels</code> / <code>add_numbers</code> with custom <code>x_values</code>, <code>y_values</code>, <code>excluding</code>, <code>font_size</code>, decimals) and place <strong>custom positioned labels</strong>, one row each, with a <em>position</em> field (or <em>x</em> and <em>y</em> for a 2D point) and a <em>label</em> field. Positions take <code>π</code>, <code>2π</code>, <code>-π/2</code>, <code>τ</code>, <code>½</code> or <code>1.5</code> as you would write them. A blank label shows the position itself. <code>Enter</code> starts the next row, and <code>×</code> removes one. They are placed with <code>n2p</code> or <code>c2p</code>.</li>
        <li><strong>Two-Mobject Transform &amp; Typst → Typst Equation Morph:</strong> choose any source and target equations, inspect hoverable parts <code>[i] → [j]</code>, enable <strong>Transform from copy</strong> to keep the original equation on screen, and tune <code>path_arc</code>, <code>path_func</code>, <code>key_map</code>, <code>run_time</code>, and <code>rate_func</code>.</li>
        <li><strong>Keyframe Animator &amp; Cubic-Bezier Spline Editor:</strong> animate position, scale, rotation, color, and opacity at any playhead time, and design custom easing curves (with overshoot support and draggable <code>P1</code>/<code>P2</code> handles) that generate reusable Python <code>rate_func</code> functions.</li>
      </ul>
      <div class="doc-example" data-example-id="example:visual-mode-workflow"></div>

      <h2>6. Making Your Own Classes Editor-Aware</h2>
      <p>Your project's classes join the shelf on their own. To give them the same inspector as DataCut's, describe their parameters with the hints in <code>datacut.typing</code> (all of them are in the <strong>API Reference</strong>, category <em>Editor Typing &amp; Hints</em>). They are only annotations: the class runs exactly the same on desktop.</p>
      <table>
        <thead><tr><th>Hint</th><th>What the editor does</th></tr></thead>
        <tbody>
          <tr><td><code>ManimColor</code>, <code>Point3D</code>, <code>Angle</code>, <code>FontName</code>, <code>RateFunction</code>, <code>CompilableText</code>…</td><td>Type aliases that pick the control: swatches, direction picker, angle slider, font picker, rate-function dropdown, validated source box</td></tr>
          <tr><td><code>PositiveFloat</code>, <code>UnsignedFloat</code>, <code>PositiveInt</code>, <code>Opacity</code></td><td>Numbers with bounds, rejected live when out of range</td></tr>
          <tr><td><code>Annotated[float, Range(0, 2, 0.05)]</code></td><td>The slider's span and step (<code>strict=True</code> also forbids typing beyond it)</td></tr>
          <tr><td><code>Bounds(lower=0, exclusive=True)</code></td><td>Hard limits apart from the slider</td></tr>
          <tr><td><code>OneOf("size")</code></td><td>Parameters that cannot be set together, flagged when two are</td></tr>
          <tr><td><code>Kwargs(Target, exclude=(...))</code></td><td>A config dict shown as <code>Target</code>'s own arguments (as <code>AxisConfig</code> does for <code>NumberLine</code>)</td></tr>
          <tr><td><code>Example('"text"')</code>, <code>Label("…")</code>, <code>Hidden</code></td><td>What a required argument is filled with when dropped, the name shown, or leaving it out</td></tr>
          <tr><td><code>@editor_method(category=...)</code></td><td>Lists a method on the <strong>Methods</strong> card, to apply or animate</td></tr>
          <tr><td><code>@init_redirect("Owner.method")</code></td><td>Declares another way of building the class (as <code>ax.get_graph</code> builds a <code>FunctionGraph</code>, or <code>VideoMobject.from_scene</code> a <code>VideoMobject</code>) for the <strong>Construction</strong> selector</td></tr>
          <tr><td><code>editor_thumbnail = '&lt;svg viewBox="0 0 24 24"&gt;…&lt;/svg&gt;'</code></td><td>The class's thumbnail on the shelf (a class without one is drawn from itself the first time it is shown)</td></tr>
        </tbody>
      </table>
      <div class="doc-example" data-example-id="example:visual-mode-editor-aware"></div>
      <h2>CSS panel: styles, layout and motion</h2>
      <p>Select an object and open the <strong>CSS</strong> tab of the inspector. It reads the styles of whatever <code>apply_css(...)</code> styles, layout boxes and UI components included, and works like a browser's DevTools:</p>
      <ul>
        <li><strong>Header:</strong> the node's classes as chips (× removes one, type to add one), its id, and <code>:hover</code> <code>:active</code> <code>:focus</code> <code>:disabled</code> <code>:checked</code> buttons that preview each state on the canvas. A <strong>Tree</strong> lists every node of the styled tree, to pick one that is hard to click. Class and id changes are written to the code when the object has a name of its own (<code>css_class=</code>/<code>css_id=</code> of a layout box, else <code>set_classes(...)</code>/<code>set_id(...)</code>).</li>
        <li><strong>Rules:</strong> the rules matching the node, most specific first, with their specificity. A declaration that loses the cascade is struck through. Click a value to edit it: the canvas previews as you type, and <code>Enter</code> writes it into the stylesheet in your code. <em>New declaration</em> adds a property to any selector (the rule is created if missing; the stylesheet and its <code>apply_css</code> are created if the scene has none).</li>
        <li><strong>Computed:</strong> the final value of every property, with a filter, plus the CSS variables in scope. Editing a variable writes it into <code>:root</code>.</li>
        <li><strong>Layout:</strong> for a layout box, buttons for <code>flex-direction</code>, <code>justify-content</code>, <code>align-items</code> and <code>flex-wrap</code>, and sliders for gap, padding and radius. The <strong>box model</strong> is drawn over the canvas: border box with its size in px, padding (green), margins (orange) and each child. Drag its handles to resize (<code>width</code>/<code>height</code> written into the rule). Drag children in the list to reorder them; the arguments of the box are reordered in the code.</li>
        <li><strong>Motion:</strong>
          <ul>
            <li><em>Transition:</em> property, duration and easing, written as <code>transition</code>; <em>+ transition_class</em> adds a state change to the timeline.</li>
            <li><em>Animator:</em> split into chars, words, lines or children, a <strong>lag ratio</strong> slider, the order (forward, reverse, center, edges, random), a duration, and a <strong>curve editor</strong>: drag the two handles (overshoot above 1 and anticipation below 0 are allowed, <code>Shift</code> snaps), or start from a curve preset. The curve is shown as <code>cubic-bezier(...)</code>, used by the presets, the transition and the keyframes, and can be saved as a <code>rate_func</code> for any DataCut animation.</li>
            <li><em>UI presets:</em> hover a chip to preview it on the selected object with the animator's settings, click it to add <code>self.play(ui_animate(obj, "pop-in", by="char", lag_ratio=0.08, easing="cubic-bezier(...)"))</code> at the playhead, or drag it onto any object on the canvas.</li>
            <li><em>@keyframes timeline:</em> stops on a track (click to add one, drag to move it, edit its declarations), a scrub slider that previews on the canvas, <em>Save to stylesheet</em> and <em>+ Play on object</em>.</li>
          </ul>
        </li>
        <li><strong>Sheet:</strong> the whole stylesheet of your code, previewed live as you type, applied to the code with one click. Shared sheets like <code>UI_CSS</code> stay in front of yours. When the scene has no stylesheet yet, <em>Apply target</em> chooses where it goes:
          <ul>
            <li><em>Whole scene, including objects added later:</em> writes <code>self.set_stylesheet(CSS)</code> at the top of <code>construct()</code>. Every object the scene shows is styled, also the ones added after it, with <code>self.add</code> or an animation such as <code>Write</code> or <code>FadeIn</code>, so a <code>Text { color: … }</code> rule reaches every text of the video.</li>
            <li><em>Selected object only:</em> writes <code>apply_css(obj, CSS)</code>, for the selected object and its children.</li>
          </ul>
        </li>
      </ul>
      <p>The <strong>UI Components</strong> shelf category holds <code>Button</code>, <code>Badge</code>, <code>Toggle</code>, <code>ProgressBar</code>, <code>Toast</code> and <code>Avatar</code>; <code>TextAnimation</code>, <code>CSSAnimation</code>, <code>CSSTransition</code> and <code>LayoutTransition</code> are on the animations shelf.</p>
      <h2>Charts from data files</h2>
      <p>Drop a <code>.csv</code>, <code>.tsv</code> or <code>.json</code> file onto the canvas, either from your computer (it is added to the project) or from the Files tree. A dialog shows the file's columns, with numeric ones marked. Choose a chart (bar, line, area, scatter, histogram, pie, donut or table) and its X and Y columns; line, area and scatter charts accept several Y columns as several series. The editor inserts, for example:</p>
      <pre><code>chart = LineChart.from_data("ventas.csv", x="mes", y=["total", "costo"])
self.add(chart)</code></pre>
    `,
  },
  {
    id: "mobjects-geometry",
    title: "Mobjects and Geometry",
    html: `
      <h1>Mobjects, Geometry and Layout</h1>
      <p>Every visible element inherits from <code>Mobject</code>. Vector shapes based on Bézier curves inherit from <code>VMobject</code>, and are grouped with <code>VGroup</code> (for vector mobjects) or <code>Group</code> (to mix any kind of mobject).</p>

      <h2>Positioning and Alignment</h2>
      <ul>
        <li><code>move_to(point)</code>: centers the object at a coordinate (<code>ORIGIN</code>, <code>UP * 2</code>, or another mobject's center).</li>
        <li><code>next_to(other, direction, buff=0.25)</code>: places the object next to another with a margin.</li>
        <li><code>shift(vector)</code>: moves it relatively.</li>
        <li><code>to_edge(UP/DOWN/LEFT/RIGHT, buff=0.5)</code> and <code>to_corner(UL/UR/DL/DR)</code>: snaps the object to an edge or corner of the screen.</li>
        <li><code>align_to(other, direction)</code>: aligns an exact edge with another object.</li>
        <li><code>arrange(RIGHT/DOWN, buff=...)</code> and <code>arrange_in_grid(n_rows, n_cols, buff=...)</code>: lays out the children of a <code>VGroup</code>.</li>
      </ul>

      <h2>Vector Styles</h2>
      <ul>
        <li><code>set_color(color)</code> and <code>set_color_by_gradient(*colors)</code></li>
        <li><code>set_fill(color, opacity=...)</code> and <code>set_stroke(color, width=..., opacity=...)</code></li>
        <li><code>set_backstroke(color=BLACK, width=4)</code>: a back outline for legibility over busy backgrounds.</li>
        <li><code>save_state()</code> / <code>restore()</code>: saves and restores position, scale and style.</li>
      </ul>

      <h2>Example: Geometry, <code>VGroup</code>, <code>Brace</code> and <code>SurroundingRectangle</code></h2>
      <div class="doc-example" data-example-id="example:mobjects-layout-geometry"></div>

      <h2>Paths, Marks and Bubbles</h2>
      <ul>
        <li><code>PenPath(nodes, closed=False)</code>: a Bézier path described as a pen tool draws it. Each node is an anchor <code>(x, y)</code> for a corner, or <code>((x, y), handle_in, handle_out)</code> for a smooth point (<code>None</code> keeps a side straight). Visual Mode's pen tool writes these for you.</li>
        <li><code>Checkmark()</code> and <code>Exmark()</code>: filled vector glyphs (green and red by default), sized by <code>height</code>, with no LaTeX needed.</li>
        <li><code>SpeechBubble</code> and <code>ThoughtBubble</code>: their bodies are drawn as vector shapes, with no SVG files needed.</li>
      </ul>
      <pre><code class="lang-python">path = PenPath([(-2, -1), ((0, 1.5), (-1, 1.5), (1, 1.5)), (2, -1)], closed=True)
path.set_fill(BLUE, 0.5)
marks = VGroup(Checkmark(height=0.6), Exmark(height=0.6)).arrange(RIGHT)</code></pre>

      <h2>Boolean Operations on 2D Shapes</h2>
      <p>Combine any pair of closed <code>VMobject</code>s using <code>Union</code>, <code>Intersection</code>, <code>Difference</code> and <code>Exclusion</code>:</p>
      <div class="doc-example" data-example-id="example:mobjects-boolean-ops"></div>
    `,
  },
  {
    id: "text-typst-latex",
    title: "Text, Typst and LaTeX",
    html: `
      <h1>Text, Typst, LaTeX and Matrices</h1>

      <h2><code>Text</code> and <code>MarkupText</code> (Pango)</h2>
      <ul>
        <li><code>Text("Hello", font="Inter", font_size=48, t2c={"Hello": YELLOW}, t2w={"Hello": BOLD})</code>: supports static fonts from the catalog or <code>.ttf/.otf/.woff2</code> fonts uploaded in <strong>Files</strong>.</li>
        <li><code>font_size</code> is proportional: <code>font_size=24</code> is half as tall as 48 and <code>96</code> twice as tall, as with <code>TypstText</code>. (Earlier versions grew with its square, so text below 48 was too small and text above it too large; scenes written with sizes other than 48 now look the way those sizes promise.) <code>Code</code> defaults to 24.</li>
        <li><strong>Migration note (0.2.0 &rarr; 0.3.0):</strong> to render a scene written before 0.2.0 at its old text sizes, turn on the legacy sizing: <code>legacy_font_scaling: True</code> under <code>text:</code> in <code>custom_config.yml</code>, or <code>set_legacy_font_scaling(True)</code> at the top of the scene file (in the browser editor too). <code>Text</code>, <code>MarkupText</code> and <code>Code</code> then grow with the square of <code>font_size</code> again (<code>font_size=24</code> a quarter as tall as 48); DataCut's own labels (buttons, badges, subtitles, timeline) keep their look. It logs a deprecation warning and will be removed: the lasting fix is to change the sizes, an old size <code>s</code> being <code>s * s / 48</code> now (24 &rarr; 12, 36 &rarr; 27, 72 &rarr; 108).</li>
        <li><code>MarkupText</code>: allows Pango tags such as <code>&lt;b&gt;</code>, <code>&lt;i&gt;</code>, <code>&lt;u&gt;</code> and <code>&lt;span color='...'&gt;</code>.</li>
      </ul>
      <div class="doc-callout">
        <strong>Variable fonts are not supported:</strong> the web editor <strong>cannot load variable fonts</strong> (files with an <code>fvar</code> table, typically named like <code>Name[wght].ttf</code> or <code>*-VariableFont_*.ttf</code>), because Pango/FreeType in WebAssembly hangs when interpolating variable weights or styles (such as <code>&lt;b&gt;</code> or <code>weight=BOLD</code>). Always use <strong>static fonts</strong> (separate files for Regular, Bold, Italic and BoldItalic), like the ones included in the <strong>Fonts</strong> catalog.
      </div>

      <h2><code>Typst</code> and <code>TypstText</code></h2>
      <p><strong>Typst</strong> compiles math and text with modern syntax and instant speed, without requiring a TeX Live install:</p>
      <ul>
        <li><code>Typst("integral_0^oo e^(-x) dif x = 1")</code>: direct math mode.</li>
        <li><code>TypstText("The area is $pi r^2$")</code>: document/text mode with math between <code>$...$</code>.</li>
        <li>Use <code>TransformMatchingShapes(eq1, eq2)</code> or <code>isolate=[...]</code> to animate clean algebraic transitions.</li>
      </ul>
      <div class="doc-example" data-example-id="example:text-typst-latex"></div>

      <h2>Matrices and Dynamic Numbers</h2>
      <p><code>Matrix</code>, <code>IntegerMatrix</code> and <code>DecimalMatrix</code> build aligned matrices, while <code>DecimalNumber</code> and <code>Integer</code> can be animated with <code>ChangeDecimalToValue</code> or updated with updaters:</p>
      <div class="doc-example" data-example-id="example:matrices-and-numbers"></div>
    `,
  },
  {
    id: "coords-plots",
    title: "Graphs and Fields",
    html: `
      <h1>Coordinates, Graphs and Vector Fields</h1>

      <h2><code>Axes</code>, <code>NumberLine</code> and <code>NumberPlane</code></h2>
      <ul>
        <li><code>axes.c2p(x, y)</code> (<code>coords_to_point</code>) and <code>axes.p2c(point)</code> convert between math coordinates and screen space.</li>
        <li><code>axes.get_graph(func, x_range=..., color=...)</code> plots smooth adaptive functions.</li>
        <li><code>axes.get_area_under_graph(...)</code> and <code>axes.get_riemann_rectangles(...)</code> visualize integrals.</li>
        <li><code>axes.add_coordinate_labels()</code> adds numeric labels to the axes.</li>
        <li>Style the axes with <code>axis_config</code> (both axes), <code>x_axis_config</code> and <code>y_axis_config</code> (one each). They take <code>NumberLine</code>'s arguments (<code>color</code>, <code>stroke_width</code>, <code>include_tip</code>, <code>tick_size</code>…). Example: <code>Axes(axis_config=dict(color=GREY_B), y_axis_config=dict(include_tip=False))</code>. <code>NumberPlane</code>'s grid lines take <code>background_line_style=dict(stroke_color=..., stroke_width=...)</code>.</li>
      </ul>
      <div class="doc-example" data-example-id="example:coords-axes-graphs"></div>

      <h2><code>VectorField</code> and <code>AnimatedStreamLines</code></h2>
      <p>Visualize differential equations and vector fields with arrows colored by magnitude and animated stream lines:</p>
      <div class="doc-example" data-example-id="example:coords-vector-field"></div>
    `,
  },
  {
    id: "charts",
    title: "Charts from Data",
    html: `
      <h1>Charts from Data</h1>
      <p>DataCut draws charts straight from your data: <code>BarChart</code>, <code>LineChart</code>, <code>AreaChart</code>, <code>ScatterPlot</code>, <code>Histogram</code>, <code>PieChart</code>, <code>DonutChart</code>, <code>Heatmap</code> and <code>Table</code>. Axes scale themselves to round numbers, labels are written with <code>number_format</code>, and every chart can move to new data with <code>.animate.update_data(...)</code>.</p>

      <h2>Data from anywhere</h2>
      <p>Every chart takes its data as it comes. Name the columns with <code>x</code> and <code>y</code>; give <code>y</code> a list to draw several series, with a legend:</p>
      <ul>
        <li>a list of numbers: <code>BarChart([3, 7, 5])</code>;</li>
        <li>a dict of label &rarr; value: <code>PieChart({"A": 3, "B": 5})</code>;</li>
        <li>a list of dicts or a dict of lists: <code>LineChart(rows, x="month", y=["sales", "costs"])</code>;</li>
        <li>a pandas or polars DataFrame (no extra dependency: DataCut reads it through its own methods);</li>
        <li>the path of a <code>.csv</code>, <code>.tsv</code> or <code>.json</code> file in your project: <code>BarChart.from_csv("assets/sales.csv", x="month", y="total")</code>.</li>
      </ul>
      <p><code>Chart.from_data(data, x=..., y=...)</code> and <code>Chart.from_csv(path, x=..., y=...)</code> build any chart; in Visual Mode they are offered as <em>From data</em> and <em>From a CSV file</em> on every chart of the <strong>Charts</strong> shelf.</p>
      <div class="doc-example" data-example-id="example:charts-from-csv"></div>

      <h2>Numbers and axes</h2>
      <p><code>number_format</code> says how values are written on axes and labels:</p>
      <table>
        <tr><th>Value</th><th>Writes</th></tr>
        <tr><td><code>"auto"</code></td><td>1,234 &middot; 3.14</td></tr>
        <tr><td><code>"percent"</code></td><td>0.125 &rarr; 12.5%</td></tr>
        <tr><td><code>"currency"</code></td><td>$1,234.50</td></tr>
        <tr><td><code>"compact"</code></td><td>1.2k &middot; 3.4M</td></tr>
        <tr><td><code>",.1f"</code>, <code>"{:.0f} km"</code>, a function</td><td>a format spec, a template or your own formatting</td></tr>
      </table>
      <p>Axes cover the data with round steps by themselves; <code>min_value</code>, <code>max_value</code> and <code>n_ticks</code> fix them yourself. <code>title</code>, <code>x_label</code>, <code>y_label</code>, <code>show_grid</code>, <code>show_legend</code>, <code>font_size</code> and <code>colors</code> are shared by the charts on axes.</p>

      <h2>The charts</h2>
      <ul>
        <li><code>BarChart</code>: one series, several side by side, or <code>stacked=True</code>; <code>orientation="horizontal"</code>, <code>show_values=True</code>, <code>sort=True</code> and <code>max_bars</code>. Its bars are <code>chart.bars</code>, one per category and series; <code>chart.get_bar("Chile")</code> finds one.</li>
        <li><code>LineChart</code> and <code>AreaChart</code>: numeric x (years, measurements) or categories; <code>smooth</code>, <code>show_dots</code>, <code>stacked</code>.</li>
        <li><code>ScatterPlot</code>: <code>size</code> and <code>color_by</code> columns, and a least-squares <code>trendline</code>.</li>
        <li><code>Histogram</code>: raw values counted into <code>bins</code> (a count or the edges), optionally as a <code>density</code>.</li>
        <li><code>PieChart</code> and <code>DonutChart</code>: <code>label_mode</code> (<code>"percent"</code>, <code>"value"</code>, <code>"name"</code>, <code>"name_percent"</code>), <code>hole</code> and <code>center_text</code>.</li>
        <li><code>Heatmap</code>: a matrix, a wide table, or a long one with <code>x</code>, <code>y</code> and <code>value</code> columns; <code>colors</code> is its color scale.</li>
        <li><code>Table</code>: rows of text with a bold header and striped rows, numbers right-aligned; <code>get_cell</code>, <code>get_row</code> and <code>get_column</code> pick parts to animate.</li>
      </ul>

      <h2>Drawing and changing charts</h2>
      <p><code>DrawChart(chart)</code> draws a chart the way it suits it: axes first, then bars growing from their baseline, lines traced, slices swept out. <code>chart.animate.update_data(new_data, **options)</code> moves it to new data (and any option: <code>title</code>, <code>sort</code>, <code>y</code>...): bars keep their category, so a sorted chart re-ranks itself into a <strong>bar chart race</strong>, and labels whose text changes cross-fade.</p>
      <div class="doc-example" data-example-id="example:charts-bar-race"></div>

      <div class="doc-callout">
        <strong>Reactive charts:</strong> give a chart a <code>State</code> or <code>Computed</code> as its data and it redraws itself whenever the state changes, also while a <code>StateAnimation</code> plays. <code>chart.dispose()</code> stops following it.
      </div>

      <h2>Data that changes over time</h2>
      <p><code>BarChartRace</code> is a full <strong>bar chart race</strong> from data with a time column. Give it long data (one row per period and category) with <code>BarChartRace.from_data(rows, time="year", category="country", value="gdp")</code> or <code>BarChartRace.from_csv(...)</code>, wide data (one row per period, one column per category) with just <code>time=</code>, or a dict of period &rarr; <code>{category: value}</code>. <code>self.play(race.race(time_per_period=0.5))</code> plays it: bars grow and shrink, slide to their new rank, only the top <code>max_bars</code> are shown (the others fade in and out at the bottom), value labels count up and the period (a year counts through the years between) is written large in a corner. Each category keeps its color; <code>colors</code> may be a list or a dict of category &rarr; color. <code>race.race(start=2005, end=2015)</code> plays part of it, <code>race.set_period(2012)</code> shows any moment, and <code>number_format</code> writes the values.</p>
      <p><code>GrowLineChart(line_chart, run_time=4)</code> draws a <code>LineChart</code> (or <code>AreaChart</code>) from left to right as time goes by: the axes first, then each line traced with a dot at its tip and the value there written beside it. <code>keep_tip=False</code> removes the tip at the end, <code>draw_frame=False</code> leaves the axes as they are.</p>
      <p><code>chart.follow(source, data)</code> ties any chart to a value: a <code>ValueTracker</code>, a <code>State</code>/<code>Computed</code> or a function. <code>data</code> turns the value into the chart's data: a function, or a dict of value &rarr; data (years, say) between whose entries the numbers are blended, so animating the tracker moves the chart smoothly. A <code>BarChartRace</code> follows a tracker holding the period with just <code>race.follow(year)</code>. <code>chart.unfollow()</code> stops it.</p>
      <pre><code>year = ValueTracker(2000)
bars = BarChart({"A": 1}, show_values=True)
bars.follow(year, {2000: {"A": 3, "B": 5}, 2010: {"A": 8, "B": 6}, 2020: {"A": 4, "B": 9}})
self.add(bars)
self.play(year.animate.set_value(2020), run_time=4, rate_func=linear)</code></pre>
      <div class="doc-example" data-example-id="example:charts-over-time"></div>
    `,
  },
  {
    id: "animations-updaters",
    title: "Animations and Updaters",
    html: `
      <h1>Animations, Rate Functions and Updaters</h1>

      <h2>Main Animations</h2>
      <ul>
        <li><strong>Creation / Exit:</strong> <code>ShowCreation</code>, <code>Write</code>, <code>DrawBorderThenFill</code>, <code>FadeIn</code>, <code>FadeOut</code>, <code>GrowFromCenter</code>, <code>GrowArrow</code>, <code>SpinInFromNothing</code>.</li>
        <li><strong>Transformation:</strong> <code>Transform</code>, <code>ReplacementTransform</code>, <code>TransformFromCopy</code>, <code>TransformMatchingShapes</code>, <code>TransformMatchingTex</code>, <code>MoveToTarget</code>.</li>
        <li><strong>Emphasis:</strong> <code>Indicate</code>, <code>Flash</code>, <code>CircleIndicate</code>, <code>FocusOn</code>, <code>Wiggle</code>, <code>Circumscribe</code>, <code>ApplyWave</code>, <code>ShowPassingFlash</code>.</li>
        <li><strong>Composition:</strong> <code>AnimationGroup</code>, <code>LaggedStart</code>, <code>LaggedStartMap</code>, <code>Succession</code>.</li>
        <li><strong><code>.animate</code> syntax:</strong> chain any transformation (<code>mob.animate.shift(RIGHT).scale(1.5).set_color(RED)</code>) and set per-animation arguments with <code>.set_anim_args(rate_func=..., run_time=...)</code>.</li>
      </ul>
      <div class="doc-example" data-example-id="example:animations-composition"></div>

      <h2>Updaters, <code>ValueTracker</code> and <code>TracedPath</code></h2>
      <p>Updaters recompute properties every frame: use <code>add_updater(fn)</code>, <code>always(mob.method, ...)</code>, <code>always_redraw(lambda: ...)</code> and <code>TracedPath(point_fn)</code> to build live math simulations:</p>
      <div class="doc-example" data-example-id="example:updaters-reactive"></div>
    `,
  },
  {
    id: "media-images-video",
    title: "Images, SVG and Video",
    html: `
      <h1>Images, SVG, Video and Sprites</h1>

      <h2><code>ImageMobject</code> and <code>SVGMobject</code></h2>
      <p>Load raster images (<code>.png</code>, <code>.jpg</code>, <code>.webp</code>) with <code>ImageMobject("path")</code> and editable vector graphics with <code>SVGMobject("path.svg")</code>. This example includes its own <code>assets/logo.svg</code> and <code>assets/gradient.png</code> files inside the project:</p>
      <div class="doc-example" data-example-id="example:media-image-svg"></div>

      <h2><code>VideoMobject</code> and Nested Scenes (<code>from_scene</code>)</h2>
      <p><code>VideoMobject("clip.mp4")</code> plays videos directly in the scene with speed and audio control. In addition, <code>VideoMobject.from_scene(OtherScene)</code> lets you embed a complete DataCut scene (even an interactive one) as an object inside another scene:</p>
      <div class="doc-example" data-example-id="example:media-video-from-scene"></div>
      <h3>Several scenes at once</h3>
      <p>A file can embed as many of its other scenes as it likes, and each plays on its own clock, in step with the scene that holds them:</p>
      <ul>
        <li><code>loop=True</code> replays a scene when it ends; otherwise it holds its last frame. <code>playback_speed</code> plays it faster, slower or (with a negative value) backwards. <code>auto_play=False</code> starts it paused.</li>
        <li>On the timeline, seeking or stepping through the past rewinds each embedded scene with it, and playing on resumes them from there.</li>
        <li>In Visual Mode each one is a <code>VideoMobject</code> built with <em>Play a scene</em>, and its <code>scene</code> parameter is a dropdown of the file's other scenes.</li>
      </ul>
      <div class="doc-example" data-example-id="example:media-from-several-scenes"></div>
    `,
  },
  {
    id: "vfx-postprocess",
    title: "VFX and Post-processing",
    html: `
      <h1>GPU VFX and Post-processing</h1>
      <p>The post-processing pipeline runs shader passes directly in WebGPU per mobject, per group or over the whole camera/frame, with automatic 2D DAG ordering to batch effects without changing visual occlusion.</p>

      <h2>Built-in effects (<code>vfx_presets</code>)</h2>
      <ul>
        <li><code>set_glow(radius=30, intensity=1.5, threshold=0.0, color=None)</code>: glow / bloom.</li>
        <li><code>set_gaussian_blur(radius=12, downscale=1.0)</code>: separable Gaussian blur.</li>
        <li><code>set_drop_shadow(offset=(6, -6), radius=12, opacity=0.75, color=None)</code>: drop shadow.</li>
        <li><code>set_vignette(radius=0.5, softness=0.45, intensity=0.7)</code>: cinematic vignette.</li>
        <li><code>set_grain(intensity=0.08, speed=24.0, colored=False)</code>: animated film grain.</li>
        <li><code>set_glitch(intensity=0.6, speed=8.0, slice_height=16.0)</code>: glitch distortion.</li>
        <li><code>set_chromatic_aberration(offset=0.02)</code>: RGB chromatic aberration.</li>
        <li><code>set_liquid_glass(...)</code>: liquid-glass style refraction.</li>
        <li><code>ColorGrading(...)</code>: filmic color grading (<code>exposure</code>, <code>contrast</code>, <code>saturation</code>, <code>vibrance</code>, <code>temperature</code>, <code>tint</code>, <code>gamma</code>, <code>lift</code>, <code>gain</code>, ACES/Reinhard tone mapping, plus presets <code>ColorGrading.cinematic()</code>, <code>.teal_orange()</code>, <code>.noir()</code>, <code>.vintage()</code>).</li>
        <li><code>AnamorphicLensFlare(...)</code>: horizontal anamorphic highlight streaks.</li>
        <li><code>Halation(...)</code>: 35mm film red-orange highlight bleed.</li>
        <li><code>Letterbox(aspect=2.39, amount=1.0)</code>: animatable cinematic aspect-ratio bars.</li>
        <li><code>CameraShake(self.frame, intensity=0.25, frequency=22.0)</code>: procedural trauma-based damped camera shake animation.</li>
        <li><code>ShaderFill(...)</code> / <code>mob.set_gradient_fill(...)</code> / <code>mob.set_image_fill(...)</code>: 100% GPU WGSL multi-stop linear/radial/conic gradients and image fills with smooth GPU interpolation during <code>Transform</code>.</li>
        <li><code>set_mask(mask, invert=False, mode="intersect"|"subtract")</code>: dynamic GPU masking.</li>
        <li><code>CustomVFX(wgsl_body, ...)</code>: write your own custom WGSL effect.</li>
      </ul>

      <h2>Example: Cinematic Color Grading, Halation and GPU Shader Fills</h2>
      <div class="doc-example" data-example-id="example:vfx-cinematic-shader-fill"></div>

      <h2>Example: Glow, Drop Shadow, Vignette and Grain</h2>
      <div class="doc-example" data-example-id="example:vfx-presets"></div>

      <h2>Example: Dynamic GPU masks</h2>
      <div class="doc-example" data-example-id="example:vfx-mask-and-custom"></div>
    `,
  },
  {
    id: "3d-pbr-cinematography",
    title: "3D, PBR and Cinematography",
    html: `
      <h1>3D PBR, Lights, Models and Cinematography</h1>

      <h2>3D Models (<code>.glb</code>, <code>.gltf</code>, <code>.obj</code>, <code>.ply</code>, <code>.stl</code>) and <code>Mesh3D</code></h2>
      <p>Use <code>load_model("path.glb")</code> or <code>load_model("path.obj")</code> to load 3D meshes with physically based materials (<code>PBRMaterial</code>: <code>color</code>, <code>metallic</code>, <code>roughness</code>, <code>emissive</code>, <code>texture</code>, <code>bump</code>, <code>normal_map</code>), dynamic lighting (<code>PointLight</code>, <code>DirectionalLight</code>, <code>SpotLight</code>, <code>AmbientLight</code>), cast shadows (<code>cast_shadows=True</code>, <code>set_shadow_map_size</code>) and environment maps (<code>set_environment</code>).</p>
      <p>This example includes a real <code>assets/pyramid.obj</code> model in its file tree:</p>
      <div class="doc-example" data-example-id="example:3d-mesh-pbr-obj"></div>

      <h2>3D Parametric Surfaces</h2>
      <p>Build analytic surfaces with <code>ParametricSurface</code>, <code>Sphere</code>, <code>Cube</code>, <code>Cylinder</code>, <code>Cone</code>, <code>Torus</code> and wireframe meshes with <code>SurfaceMesh</code>:</p>
      <div class="doc-example" data-example-id="example:3d-surfaces"></div>

      <h2>3D Camera and Cinematography</h2>
      <p>DataCut includes a complete cinematic camera system (<code>datacut.camera.cinematography</code>) built directly into <code>self.frame</code> and the post-processing pipeline:</p>
      <ul>
        <li><strong>Orientation and HUD:</strong> <code>self.frame.reorient(theta, phi, gamma)</code> (in degrees), <code>increment_theta</code>, <code>increment_phi</code>, <code>increment_gamma</code>, and <code>mob.fix_in_frame()</code> to pin text or overlays to the screen.</li>
        <li><strong>Aiming (<code>look_at</code>):</strong> <code>self.frame.look_at(target, up=OUT)</code> or animated with <code>self.play(self.frame.animate.look_at(target))</code>. Rotates the camera from its current position to aim at a 3D point or a <code>Mobject</code>, keeping <code>up</code> vertical.</li>
        <li><strong>Smooth following (<code>follow</code> / <code>stop_following</code>):</strong> <code>self.frame.follow(mobject, lag=0.3, offset=(0, 0, 0))</code> keeps the camera center following the object with a smooth, FPS-independent lag (<code>lag=0</code> follows instantly; larger values give a looser follow). Stop it at any time with <code>self.frame.stop_following()</code>.</li>
        <li><strong>Keyframe paths (<code>CameraPath</code> and <code>KeyframePath</code>):</strong>
          <ul>
            <li><code>CameraPath(self.frame, [(t, center, (theta, phi, gamma), height), ...], run_time=None)</code> moves the camera smoothly through a list of keyframes using Hermite splines (no overshoot or abrupt stops) and SLERP for rotations. Orientation or height can be <code>None</code> to keep their current value.</li>
            <li><code>KeyframePath(mobject, [(t, point), ...], run_time=None)</code> moves any <code>Mobject</code> with the same smooth interpolation.</li>
          </ul>
        </li>
        <li><strong>Optics and atmosphere (Post-processing):</strong>
          <ul>
            <li><code>self.camera.add_vfx(DepthOfField(focus=object_or_distance, aperture=1.2, max_radius=14.0))</code>: depth of field based on the <em>depth buffer</em> (if <code>focus</code> is a <code>Mobject</code>, the focus tracks it automatically).</li>
            <li><code>self.camera.add_vfx(Haze(color="#c9d6e3", density=0.0012, falloff=120.0, reach=6000.0))</code>: atmospheric haze with distance and height falloff.</li>
            <li><code>self.camera.add_vfx(RotationalBlur(source, shutter=0.5))</code>: rotational motion blur.</li>
          </ul>
        </li>
      </ul>
      <div class="doc-example" data-example-id="example:cinematography-camera"></div>
    `,
  },
  {
    id: "audio-interactivity-timeline",
    title: "Audio, Interactivity and Timeline",
    html: `
      <h1>Audio, Interactivity and Navigable Timeline</h1>

      <h2>Audio, <code>Sound</code>, <code>SoundClip</code>, SFX and Whisper</h2>
      <ul>
        <li><code>self.add_sound(sound_or_path, time_offset=0, gain=0)</code> plays and mixes audio both live and on export.</li>
        <li><code>Sound</code> lets you synthesize and process procedural audio in memory: <code>Sound.tone(freq, duration)</code> (accepts frequency sweeps like <code>(300, 680)</code>), <code>Sound.noise(duration, color="pink")</code>, <code>envelope</code>, <code>fade_in</code>/<code>fade_out</code>, <code>bandpass</code>/<code>lowpass</code>/<code>highpass</code>, <code>reverb</code>, <code>echo</code>, <code>pan</code>, <code>mix</code> and <code>then</code>.</li>
        <li><strong>SFX library:</strong> register effects by name with <code>register_sfx("pop", sound)</code> or whole folders with <code>add_sfx_directory("sfx")</code>, and trigger them with <code>self.add_sfx("pop", time_offset=0, gain=0)</code>.</li>
        <li><code>SoundClip</code> represents clips on the timeline with support for transcription and per-word sync (<code>wait_for_word</code>).</li>
        <li><code>Transcript</code> + <code>wait_for_word("word")</code> (with <code>faster-whisper</code> on the desktop, Whisper on WebGPU in the editor) and <code>Subtitles</code> sync animations and subtitles word by word with your narration. See <a href="#" data-doc-link="narration">Narration, Subtitles and Captions</a>.</li>
        <li><code>self.enable_subtitles()</code> writes subtitle files of every <code>voice=True</code> sound beside the exported movie: an <code>.srt</code> by default, a WebVTT <code>.vtt</code> (for an HTML <code>&lt;track&gt;</code>) with <code>format="vtt"</code>, or both with <code>format=("srt", "vtt")</code>; <code>max_chars</code>, <code>max_duration</code> and <code>max_gap</code> group the words into cues. <code>Transcript.to_srt()</code> / <code>to_vtt()</code> give the same text.</li>
      </ul>
      <div class="doc-example" data-example-id="example:audio-sfx"></div>

      <h2>Interactivity (Mouse, Scroll and Keyboard)</h2>
      <p>Override <code>on_mouse_press</code>, <code>on_mouse_drag</code>, <code>on_mouse_release</code>, <code>on_mouse_motion</code>, <code>on_mouse_scroll</code>, <code>on_key_press</code> and <code>on_key_release</code> in your <code>Scene</code>, or use the interactive controls (<code>Button</code>, <code>Checkbox</code>, <code>LinearNumberSlider</code>, <code>ColorSliders</code>, <code>Textbox</code>, <code>ControlPanel</code>):</p>
      <div class="doc-example" data-example-id="example:interactivity-mouse-scroll"></div>

      <h2>Navigable Timeline and Chapters</h2>
      <p>Every <code>self.play(..., name="...")</code> and <code>self.wait(..., name="...")</code> registers a chapter in the interactive timeline, linked to its line of code. Press <code>p</code> on the canvas to explore the past, jump between chapters with <code>Ctrl+←/→</code>, mark ranges with <code>[</code>/<code>]</code> or record interactions with <code>Shift+R</code>:</p>
      <div class="doc-example" data-example-id="example:timeline-chapters"></div>

      <h2><code>SceneTask</code>: Background Animations and Scheduled Events</h2>
      <p><code>SceneTask</code> (<code>datacut.scene.scene_task</code>) is the deterministic concurrency mechanism driven by the scene clock (<code>scene.time</code>). All active tasks live in <code>self.tasks</code> and advance automatically on every frame of <code>play()</code>, <code>wait()</code> and during interactive pauses.</p>
      <h3>Where is <code>SceneTask</code> used in DataCut?</h3>
      <ul>
        <li><strong><code>self.play_background(*anims, run_time=..., rate_func=..., at=...)</code> → <code>BackgroundAnimation(SceneTask)</code>:</strong> plays animations in parallel without blocking <code>construct()</code>. Returns the task for direct control:
          <ul>
            <li><code>task.wait()</code>: waits in <code>construct()</code> until the background animation finishes (<code>task.end</code>).</li>
            <li><code>task.finish()</code>: jumps immediately to the animation's final state and removes it from the scene.</li>
            <li><code>task.cancel()</code>: stops it exactly where it is (keeping what has already animated).</li>
          </ul>
        </li>
        <li><strong><code>self.add(*mobjects, at=...)</code> &amp; <code>self.remove(*mobjects, at=...)</code>:</strong> add or remove mobjects at a specific instant on the scene clock without blocking <code>construct()</code> or wrapping them manually in <code>self.schedule(...)</code>.</li>
        <li><strong><code>self.schedule(time, function)</code> → <code>ScheduledCall(SceneTask)</code>:</strong> runs <code>function()</code> at exactly the instant <code>time</code> on the clock (for example <code>voice.at("word")</code> from a narration transcribed with Whisper, or <code>self.get_time() + 1.5</code>). While the callback runs, <code>scene.time</code> reads that exact instant (ideal for triggering sample-accurate <code>add_sfx</code> or custom callbacks). <em>Note:</em> don't call <code>self.play()</code> or <code>self.wait()</code> inside the callback; use <code>self.play_background()</code>.</li>
        <li><strong>Interactive recording (<code>RecordingTrack(SceneTask)</code>):</strong> in <code>datacut.scene.recording</code>, camera and mobject tracks recorded from the window are played back as <code>SceneTask</code>s synced to the clock.</li>
        <li><strong>Navigable timeline (<code>datacut.scene.timeline</code>):</strong> the timeline saves and restores the signatures and states of <code>self.tasks</code> so that when you rewind or jump chapters, active tasks return exactly to their corresponding state.</li>
        <li><strong>Custom subclasses:</strong> inherit from <code>SceneTask</code>, define <code>@property def end</code> and <code>advance(self, time)</code>, and register it with <code>self.tasks.append(my_task)</code>.</li>
      </ul>
      <div class="doc-example" data-example-id="example:scene-task-background"></div>
      <div class="doc-example" data-example-id="example:scene-task-custom"></div>
    `,
  },
  {
    id: "narration",
    title: "Narration, Subtitles and Captions",
    html: `
      <h1>Narration, Subtitles and Captions</h1>
      <p>A voice-over is a sound added with <code>voice=True</code>. DataCut knows every word it says, with its time, from a transcript: <code>NAME.transcript.json</code> beside the sound. With it, animations start on a word, subtitles light up each word as it is said, and the timeline shows the words.</p>
<pre><code>voice = self.add_sound("voz.wav", voice=True)
self.add_subtitles()                              # on-screen subtitles
self.enable_subtitles()                           # and an .srt beside the movie
self.wait_until(voice.at("matemática más densa")) # until those words are said
self.play(Write(title))
self.caption("A line of your own", duration=2)  # fades in, stays, fades out</code></pre>
      <div class="doc-example" data-example-id="example:narration-subtitles"></div>

      <h2>1. Recording with the microphone</h2>
      <p>The <strong>Record</strong> button in the top bar (or <strong>Record narration…</strong> in a sound's menu in Files, or <strong>Record</strong> in the Narration panel) opens the recorder. The browser asks once for the microphone; the sound never leaves it.</p>
      <ul>
        <li><strong>Input:</strong> pick the microphone, and turn the browser's own noise suppression, echo cancellation and automatic gain on or off.</li>
        <li><strong>Filters</strong>, heard live with <em>Monitor</em>: a <strong>high-pass</strong> filter (removes rumble and hum), a <strong>noise gate</strong> (silences what is under its threshold, drawn as a line on the level meter; set how fast it closes and by how much), a <strong>compressor</strong> (evens out loud and quiet passages) and a <strong>gain</strong>, then a limiter so nothing clips.</li>
        <li><strong>After recording:</strong> silence at the start and end is trimmed and the level is normalized to −1 dB (both optional). Listen back, then save it as a WAV in the project, optionally <strong>transcribed</strong> and <strong>added to the scene</strong> as <code>voice = self.add_sound("narration_1.wav", voice=True)</code>, starting where the timeline's playhead (the red line) is. Where that falls in the middle of a play or a wait, <code>time_offset=</code> makes it start exactly there, and the scene is lengthened to let it finish. <strong>Add to the scene</strong> in a sound's menu in Files does the same.</li>
        <li><code>Space</code> starts and stops recording. Settings are remembered.</li>
      </ul>

      <h2>2. Transcribing in the browser: Whisper on WebGPU</h2>
      <p>On the desktop, <code>python -m datacut.transcribe voice.wav</code> (or the first run of a scene that needs it) transcribes with <code>faster-whisper</code>. In the editor, Whisper runs <strong>on your GPU through WebGPU</strong> (on the CPU, more slowly, where the browser has no WebGPU) in a background worker, and writes the same <code>NAME.transcript.json</code>.</p>
      <ul>
        <li>When a scene needs the words of a sound with no transcript yet, the editor asks once, transcribes it, and runs the scene again. You can also transcribe from a sound's menu in Files (<strong>Transcribe</strong>) or from the Narration panel.</li>
        <li><strong>Models:</strong> <em>Tiny</em> (~75 MB), <em>Base</em> (~150 MB), <em>Small</em> (~300 MB, the default with WebGPU) and <em>Large v3 Turbo</em> (~1 GB, the most accurate). A model is downloaded the first time only and kept by the browser.</li>
        <li><strong>Language:</strong> always named, your browser's language unless you choose another in the transcript editor, or in code with <code>self.set_transcription(language="en")</code>. Whisper in the browser treats speech in an unnamed language as English and translates it, so there is no "detect".</li>
        <li>The audio is never uploaded: only the model is downloaded.</li>
      </ul>

      <h2>3. Editing the transcript</h2>
      <p><strong>Edit transcript…</strong> (in a sound's menu, or <strong>Edit</strong> in the Narration panel) opens the transcript over the waveform. Whisper can mishear a word or misplace it slightly; fix it here:</p>
      <ul>
        <li><strong>Words:</strong> double-click a word (or press <code>Enter</code>) to retype it. Words Whisper was unsure of are marked in yellow.</li>
        <li><strong>Timestamps:</strong> drag a word to move it, drag its edges to change its start or end, or type the times in the side panel. <strong>Start/End ← playhead</strong> set them to the moment being played.</li>
        <li><strong>Tools:</strong> split, merge, insert and delete words, shift every word by an offset, undo, zoom (<code>Ctrl+Wheel</code>) and play back with the word being said highlighted.</li>
        <li><strong>Transcribe again</strong> with another model or language. <code>Ctrl+S</code> saves.</li>
      </ul>

      <h2>4. Narration in Visual Mode</h2>
      <ul>
        <li><strong>Narration track:</strong> above the layers, each word at its time; sounds that play at the same time get a row each. Words that something waits for are green.</li>
        <li><strong>Sync to a word:</strong> select a step (a play, wait…), then click a word: <code>self.wait_until(voice.at("word"))</code> is written before it, so it starts when the word is said. Shift+click selects a phrase. <strong>Choose words…</strong> in the panel picks them from the transcript instead. Clicking a word with nothing selected moves the playhead there.</li>
        <li><strong>Chapters:</strong> pink flags on the ruler. Add one at the playhead, rename or delete them in the panel; they are written as <code>self.mark_chapter("Intro")</code>, and also come from <code>name="..."</code> on a play or wait. Chapters can be exported one by one from the Render Queue.</li>
        <li><strong>Subtitles:</strong> turn on the <code>.srt</code> and the on-screen subtitles, and set their highlight color, position, size, outline, box, how opaque the words not said yet and the words already said are, and how many characters a line holds. <strong>Apply</strong> writes <code>self.enable_subtitles()</code> / <code>self.add_subtitles(...)</code>.</li>
        <li><strong>Captions:</strong> type a line and its duration, and <strong>Add at playhead</strong> writes <code>self.caption("...", duration=...)</code> at that moment.</li>
        <li><strong>Play</strong> plays the scene back with its sound.</li>
      </ul>

      <h2>5. How subtitles look</h2>
      <p>Subtitles and captions are drawn the way video subtitles are today: <strong>bold Inter</strong> with a soft dark outline behind the letters, legible on anything, with no box. Inter ships with DataCut, so it looks the same on the desktop and in the browser. Everything can be changed:</p>
      <ul>
        <li><code>highlight_color=YELLOW</code>: the color of the word being said (its fill only; the outline stays dark). <code>None</code> for no highlight.</li>
        <li><code>upcoming_opacity=0.35</code>: words not said yet come up as they are said. <code>spoken_opacity=0.5</code>: words already said fade.</li>
        <li><code>outline_width=6</code>, <code>outline_color=BLACK</code>, <code>outline_opacity=0.75</code>: the outline, none at width 0.</li>
        <li><code>background_opacity=0.55</code>: a box with rounded ends behind each line (none by default), with <code>background_color</code> and <code>background_buff</code>.</li>
        <li><code>edge=UP</code>, <code>buff</code>, <code>max_width</code>, <code>max_chars</code>, <code>text_config=dict(font_size=40, font="...")</code>, or <code>text=</code> any class (<code>TypstText</code> say) or function making a line.</li>
      </ul>

      <h2>6. Captions of your own: <code>Caption</code> and <code>self.caption</code></h2>
      <p><code>self.caption(text, duration=2, at=None, fade=0.25, **options)</code> shows a line of your own as a subtitle, fixed in the frame, fading in and out in the background while the scene goes on. <code>at=voice.at("word")</code> shows it when a word is said. Where on-screen subtitles sit at the same edge, the caption goes just above them. <code>Caption(text, font_size=32, color=WHITE, font=None, weight="BOLD", edge=DOWN, ...)</code> is the mobject itself, in the shelf under <em>Media &amp; Shaders</em>, with the same outline and box options.</p>
      <div class="doc-example" data-example-id="example:captions"></div>
    `,
  },
  {
    id: "physics-reactive-layouts-css",
    title: "Physics, Reactive, Layouts & CSS",
    html: `
      <h1>Spring Physics, Reactive State, Layouts &amp; DataCut CSS</h1>

      <h2>Real Spring Physics &amp; Animations</h2>
      <ul>
        <li><strong>Analytical spring rate functions:</strong> <code>spring</code>, <code>bouncy_spring</code>, <code>snappy_spring</code>, <code>gentle_spring</code>, <code>stiff_spring</code>, <code>critically_damped_spring</code>, and custom <code>spring_rate_func(stiffness, damping, mass)</code>.</li>
        <li><strong>Continuous physics:</strong> <code>SpringTracker</code> (momentum-preserving <code>ValueTracker</code>), <code>SpringAnimation</code> (auto settling duration), <code>attach_spring(mob, target)</code>, <code>SpringChain(mobs)</code>, and <code>attach_gravity_bounce(...)</code>.</li>
      </ul>
      <div class="doc-example" data-example-id="example:physics-springs"></div>

      <h2>Reactive State System (<code>datacut.reactive</code>)</h2>
      <p>Fine-grained signals inspired by modern reactive UI frameworks:</p>
      <ul>
        <li><code>State(initial)</code> (alias <code>Signal</code>): reactive value with <code>.value</code>, <code>.set()</code>, <code>.update()</code>, <code>.peek()</code>, and <code>.animate_to(target)</code> to animate signals directly inside <code>self.play(...)</code>.</li>
        <li><code>Computed(fn)</code>: lazily cached derived state with automatic dependency tracking.</li>
        <li><code>Effect(fn)</code> &amp; <code>batch()</code> &amp; <code>untrack()</code>: automatic side effects with batched updates.</li>
        <li><code>ReactiveStore(...)</code>, <code>bind(mob, ...)</code> and <code>ReactiveGroup(builder)</code>.</li>
      </ul>

      <h2>Declarative Reactive Layouts &amp; DataCut CSS</h2>
      <p>Containers (<code>Box</code>, <code>HStack</code>, <code>VStack</code>, <code>ZStack</code>, <code>FlexBox</code>, <code>Grid</code>, <code>Card</code>, <code>Spacer</code>) use <code>datacut.reactive</code> underneath: pass a <code>State</code> to <code>gap</code>, <code>padding</code>, <code>width</code>, <code>background</code>, etc., and animate it live.</p>
      <p><strong>DataCut CSS</strong> (<code>StyleSheet</code>, <code>apply_css</code>) implements W3C CSS selectors (type, <code>.class</code>, <code>#id</code>, attributes, combinators <code>&gt; + ~</code>, pseudo-classes <code>:nth-child</code>, <code>:not</code>, <code>:root</code>), specificity &amp; inheritance, custom properties (<code>--var</code> / <code>var()</code>), <code>calc()</code>, <code>@media</code> queries (including <code>orientation: portrait</code>), and GPU WGSL <code>ShaderFill</code> for <code>linear-gradient</code>, <code>radial-gradient</code>, <code>conic-gradient</code> and <code>background-image: url(...)</code> — also supported natively in Rust-parsed <code>SVGMobject</code>!</p>
      <h3>A stylesheet for the whole scene</h3>
      <p><code>apply_css(root, CSS)</code> styles one object and its children. To style the whole video, give the stylesheet to the scene:</p>
      <pre><code>CSS = """
Text { color: #5EEAD4; }
Circle { stroke: #F472B6; }
"""

class Main(Scene):
    def construct(self):
        self.set_stylesheet(CSS)
        title = Text("Derivatives")
        self.add(title)
        formula = Text("f'(x) = 2x").to_edge(DOWN)
        self.play(Write(formula))
</code></pre>
      <ul>
        <li>It styles what is on screen when it is called and everything that comes in afterwards, through <code>self.add</code> or an animation. An object that enters with an animation is styled before the animation begins, so it fades or writes in already in its final look.</li>
        <li>An object with a stylesheet of its own, from <code>apply_css</code>, keeps it.</li>
        <li>Calling <code>self.set_stylesheet(new_css)</code> again swaps the sheet on every object it styles. <code>self.set_stylesheet(None)</code> stops styling what comes next, and <code>self.get_stylesheet()</code> returns the current <code>StyleSheet</code>.</li>
        <li>Like <code>apply_css</code>, the sheet stays live (pass <code>live=False</code> to style once): class and state changes restyle at once.</li>
      </ul>
      <div class="doc-example" data-example-id="example:reactive-layouts-css"></div>
    `,
  },
  {
    id: "ui-animations-css",
    title: "UI Animations & CSS Motion",
    html: `
      <h1>UI Animations with DataCut CSS</h1>
      <p>Style a layout with a stylesheet, then animate it the way a web UI animates: <strong>transitions</strong> between states, <strong><code>@keyframes</code></strong>, a library of ready-made <strong>motion presets</strong>, <strong>FLIP layout transitions</strong>, <strong>text animators</strong> with lag and custom curves, and ready-made <strong>UI components</strong>. Styling is idempotent: applying a sheet twice, or removing a class, puts everything back exactly.</p>

      <h2>1. What the engine understands</h2>
      <table>
        <thead><tr><th>Area</th><th>Properties and features</th></tr></thead>
        <tbody>
          <tr><td><strong>Cascade</strong></td><td>Selectors (<code>.class</code>, <code>#id</code>, type, attributes, <code>&gt; + ~</code>), <code>:hover</code> <code>:active</code> <code>:focus</code> <code>:disabled</code> <code>:checked</code>, <code>:nth-child</code>/<code>-of-type</code>, <code>:is</code> <code>:where</code> <code>:not</code> <code>:has</code>, specificity, inheritance, <code>!important</code>, <code>initial</code>/<code>unset</code>/<code>revert</code>, <code>var()</code> with fallbacks, <code>calc()</code>, <code>@media</code>, <code>@supports</code>/<code>@layer</code></td></tr>
          <tr><td><strong>Box model</strong></td><td><code>padding</code>, <code>margin</code>, <code>width</code>/<code>height</code> (min/max), per-corner <code>border-radius</code>, <code>border</code> (solid, <code>dashed</code>, <code>dotted</code>), multiple and <code>inset</code> <code>box-shadow</code>, <code>overflow: hidden</code> (clips children), <code>position: absolute</code> + <code>top/right/bottom/left</code>, <code>z-index</code>, <code>display: none</code>, <code>visibility</code></td></tr>
          <tr><td><strong>Flexbox &amp; grid</strong></td><td><code>flex-direction</code>, <code>justify-content</code>, <code>align-items</code>/<code>align-self</code> (including <code>stretch</code>), <code>flex-wrap</code>, <code>gap</code>, <code>flex-grow</code>/<code>-shrink</code>/<code>-basis</code>, <code>grid-template-columns</code></td></tr>
          <tr><td><strong>Paint</strong></td><td><code>color</code>, <code>background</code> (colors, <code>linear</code>/<code>radial</code>/<code>conic-gradient</code>, images), <code>opacity</code> (multiplies down the tree), <code>filter</code> (<code>blur</code>, <code>brightness</code>, <code>contrast</code>, <code>saturate</code>, <code>grayscale</code>, <code>sepia</code>, <code>hue-rotate</code>, <code>invert</code>, <code>drop-shadow</code>), <code>backdrop-filter</code> (frosted glass)</td></tr>
          <tr><td><strong>Transforms</strong></td><td><code>transform</code> (<code>translate</code>, <code>scale</code>, <code>rotate</code>, <code>skew</code>, <code>matrix</code>), <code>translate</code>/<code>rotate</code>/<code>scale</code> properties, <code>transform-origin</code>. As in CSS, a transform does not move anything else in the layout.</td></tr>
          <tr><td><strong>Typography</strong></td><td><code>font-size</code>, <code>font-weight</code>, <code>font-family</code>, <code>font-style</code>, <code>letter-spacing</code> on <code>Text</code>. A new weight, family or style builds the glyphs again; in the browser that happens in the background and frames wait for it, so the first frame already shows the bold or italic text.</td></tr>
          <tr><td><strong>Motion</strong></td><td><code>transition</code>, <code>@keyframes</code> + <code>animation</code> (delay, iterations, direction, fill mode, per-keyframe <code>animation-timing-function</code>)</td></tr>
          <tr><td><strong>Easings</strong></td><td><code>ease</code>, <code>ease-in</code>/<code>-out</code>/<code>-in-out</code>, <code>linear</code>, <code>cubic-bezier(x1, y1, x2, y2)</code> (overshoot allowed), <code>steps(n)</code>, <code>linear(0, .8, 1)</code>, <code>spring(mass, stiffness, damping)</code>, and <code>ease-out-quint</code>, <code>ease-out-expo</code>, <code>ease-out-back</code>, <code>emphasized</code>, <code>snappy</code>… plus every DataCut rate function by name</td></tr>
        </tbody>
      </table>
      <p>Lengths take <code>px</code> (100px = 1 DataCut unit), <code>u</code> (DataCut units), <code>%</code>, <code>em</code>/<code>rem</code>, <code>vw</code>/<code>vh</code>. Stylesheets stay <strong>live</strong>: <code>add_class</code>, <code>remove_class</code>, <code>toggle_class</code>, <code>set_classes</code>, <code>set_state</code>, <code>set_id</code> and <code>update_css_style</code> restyle at once (group many with <code>with css_batch():</code>).</p>

      <h2>2. Transitions between states</h2>
      <p>Declare <code>transition</code> in CSS, then change a class, state, inline style or variable through one of these helpers. Each property eases with its own duration, delay and curve, and a new change takes over a running one from where it is, as in a browser.</p>
      <ul>
        <li><code>transition_class(mob, add="active", remove=None, toggle=None)</code></li>
        <li><code>transition_state(mob, "hover", on=True)</code></li>
        <li><code>transition_style(mob, {"opacity": ".4"})</code></li>
        <li><code>transition_vars(root, {"--accent": "#f43f5e"})</code>: theme variables, live across the whole tree</li>
        <li><code>transition_stylesheet(root, new_css)</code>: blend to a whole other stylesheet</li>
        <li><code>CSSTransition(mob, change_fn, duration=.35, easing="ease")</code>: any change at all</li>
      </ul>
      <div class="doc-example" data-example-id="example:ui-css-transitions"></div>

      <h2>3. Keyframes, presets and stagger</h2>
      <p><code>CSSAnimation(mob, keyframes)</code> plays a <code>@keyframes</code> name from the sheet, a <code>Keyframes</code>, a CSS string or a dict like <code>{"from": {"opacity": 0}, "to": {"opacity": 1}}</code>. With no keyframes given it plays the node's own <code>animation</code> property, and <code>css_animations(root)</code> plays every <code>animation</code> declared in a tree. <code>ui_animate(mob, preset)</code> plays a built-in preset, with sensible duration, easing and fill mode:</p>
      <ul>
        <li><strong>Enter:</strong> <code>fade-in</code>, <code>fade-up</code>/<code>down</code>/<code>left</code>/<code>right</code>, <code>slide-in-*</code>, <code>scale-in</code>, <code>pop-in</code>, <code>zoom-in</code>, <code>blur-in</code>, <code>rotate-in</code>, <code>drop-in</code>, <code>unfold</code></li>
        <li><strong>Exit:</strong> <code>fade-out</code>, <code>fade-out-down</code>/<code>up</code>, <code>scale-out</code>, <code>slide-out-*</code>, <code>blur-out</code></li>
        <li><strong>Attention:</strong> <code>pulse</code>, <code>heartbeat</code>, <code>shake</code>, <code>wiggle</code>, <code>bounce</code>, <code>jello</code>, <code>rubber-band</code>, <code>tada</code>, <code>ping</code>, <code>glow-pulse</code>, <code>press</code>, <code>nudge-right</code></li>
        <li><strong>Loop:</strong> <code>spin</code>, <code>float</code>, <code>breathe</code>, <code>skeleton</code>, <code>blink</code>, <code>sway</code></li>
      </ul>
      <p>Stylesheets can name presets in <code>animation:</code> without defining them. <code>stagger=0.06</code> (seconds) or <code>lag_ratio=0.2</code> (of the duration) plays a preset on each child in turn, and <code>animation-delay: calc(var(--i) * 60ms)</code> together with <code>stagger_vars(parent)</code> does the same from CSS. With <code>fill-mode: forwards</code>/<code>both</code> the last frame is held, but a property whose last keyframe was left out keeps following the node's own value, so later class changes still show (call <code>clear_css_animations(root)</code> to drop the holds).</p>
      <div class="doc-example" data-example-id="example:ui-keyframes-presets"></div>

      <h2>4. Text animators: per character, word or line</h2>
      <p><code>text_animate(text, keyframes, by="char" | "word" | "line", lag_ratio=..., order=..., easing=...)</code> plays one animation on each piece of a text, one after another, as motion design tools do. It works on <strong>any <code>StringMobject</code></strong> (<code>Text</code>, <code>MarkupText</code>, <code>Tex</code>, <code>TexText</code>), on <code>Typst</code>/<code>TypstText</code>, and on groups of them nested to any depth. Glyphs are the leaves of the family. Words and lines come from the source string: a word is a run of non-space source (<code>e^{i\\pi}</code>, <code>+</code>, <code>1</code>; <code>&lt;b&gt;Bold&lt;/b&gt;</code> counts as <code>Bold</code>), and lines break at newlines and at Tex's <code>\\\\</code>. Texts placed side by side in a group share a line. Anything without a source string is grouped by where its glyphs sit.</p>
      <ul>
        <li><code>lag_ratio</code>: DataCut's meaning, each piece starts <code>lag_ratio × duration</code> after the one before (or give <code>stagger</code> in seconds)</li>
        <li><code>order</code>: <code>forward</code>, <code>reverse</code>, <code>center</code> (from the middle out), <code>edges</code>, <code>random</code> (with <code>seed</code>)</li>
        <li><code>easing</code>: any easing above, e.g. <code>"cubic-bezier(.2, 1.4, .4, 1)"</code> to overshoot or <code>"spring(1, 180, 12)"</code></li>
        <li>A word or line moves as one piece: <code>scale</code>, <code>rotate</code> and <code>skew</code> turn it around its own center (not each letter around its own), and percentages in <code>translate</code> are of the word's size</li>
        <li>Same thing from a preset: <code>ui_animate(title, "fade-up", by="word", lag_ratio=0.3)</code></li>
        <li><code>text_units(text, "word")</code> and <code>text_glyphs(text)</code> return the pieces; <code>split_glyphs(text)</code> makes each glyph a CSS node (<code>char</code>, with <code>--i</code>) for rules like <code>char:nth-child(odd) { color: #f43f5e }</code></li>
      </ul>
      <div class="doc-example" data-example-id="example:ui-text-animator"></div>

      <h2>5. FLIP layout transitions</h2>
      <p><code>LayoutTransition(root, change_fn, duration=.5, easing="ease-in-out")</code> makes any change to a layout tree (reorder, add or remove children, switch <code>flex-direction</code>, toggle a class) and blends everything from where it was to where it ends up, colors and sizes included. Children that appear fade and grow in; children that leave fade and shrink out.</p>

      <h2>6. Hover and press in interactive scenes</h2>
      <p><code>CSSInteraction(root)</code> wires the mouse to <code>:hover</code>, <code>:active</code> and <code>:focus</code>, with the sheet's transitions, and <code>.on_click(mob, fn)</code> runs code on a click.</p>

      <h2>7. UI components</h2>
      <p>Ready-made layout boxes that look right without a stylesheet and carry CSS classes to restyle: <code>Button(label, variant="primary" | "secondary" | "ghost" | "outline" | "danger" | "success", size="sm" | "md" | "lg", icon=None)</code>, <code>Badge(label, color)</code>, <code>Toggle(on=False)</code> (<code>.toggle()</code> animates it), <code>ProgressBar(value)</code> (its <code>.value</code> is a <code>State</code>: <code>self.play(bar.value.animate_to(.9))</code>), <code>Toast(message, title, kind="info" | "success" | "warning" | "error")</code> (<code>.show()</code>, <code>.dismiss()</code>) and <code>Avatar(name, status=None)</code>. Bind <code>UI_CSS</code> with your sheet (<code>apply_css(app, UI_CSS + CSS)</code>) for their hover, press and focus states. Labels are a string or any mobject; in the browser they are built with <code>await Button.create(...)</code>, which the editor writes for you.</p>
      <div class="doc-example" data-example-id="example:ui-components"></div>

      <h2>8. Interpolating any CSS value</h2>
      <p><code>State.animate_to</code> blends CSS strings too: <code>State("10px").animate_to("30px")</code> passes through <code>"20px"</code>, and colors, shadows, transforms and filters blend the way a browser blends them (<code>interpolate_css_value(prop, a, b, t)</code>).</p>
    `,
  },
  {
    id: "publishing-projects-brand",
    title: "Publishing, Projects & Brand Kits",
    html: `
      <h1>Publishing, Projects &amp; Brand Kits</h1>
      <p>Everything a finished video ships with (YouTube chapters, a thumbnail, vertical and square versions) comes out of the same render, and a project keeps its scenes, assets and channel look in one place.</p>

      <h2>YouTube chapters</h2>
      <p>Every chapter you <strong>name</strong> becomes a line of YouTube timestamps. Name a chapter with <code>name=</code> in <code>self.play</code> or <code>self.wait</code>, or start one anywhere with <code>self.mark_chapter("...")</code>. Writing a movie with <code>-w</code> also writes <code>&lt;Scene&gt;.chapters.txt</code> beside it, ready to paste into the video's description:</p>
      <pre><code>00:00 Intro
00:42 The sample space
02:10 Events</code></pre>
      <ul>
        <li>The first chapter always starts at <code>00:00</code>, as YouTube requires. If nothing is named at the start, the first line is called <code>Intro</code> (<code>file_writer.chapter_intro_name</code> in <code>custom_config.yml</code>).</li>
        <li>DataCut warns when YouTube would ignore the list: it needs at least 3 chapters, each lasting 10 seconds or more.</li>
        <li><code>--time_range</code> cuts are accounted for. Turn the file off with <code>--no_youtube_chapters</code> or <code>file_writer.youtube_chapters: False</code>.</li>
        <li><code>self.get_chapter_timestamps()</code> returns the same text at any time, and <code>self.export_chapters(path)</code> writes it to a file. In the editor, <code>print(self.get_chapter_timestamps())</code> shows it in the Output panel.</li>
      </ul>
      <div class="doc-example" data-example-id="example:youtube-chapters-brand"></div>

      <h2>Thumbnails</h2>
      <p><code>self.thumbnail()</code> saves the frame as it is at that moment as <code>&lt;Scene&gt;_thumbnail.png</code>. The image is scaled and cropped to cover 1280&times;720, or the size you pass as <code>resolution=</code>. With <code>name="..."</code> it is saved as <code>&lt;Scene&gt;_thumbnail_&lt;name&gt;.png</code>. It only saves while a movie or image is being written (<code>-w</code> / <code>-s</code>), so previews stay clean. From the command line, <code>--thumbnail 12.5</code> (or <code>1:05</code>) picks a time, and <code>--thumbnail "Results"</code> picks the last frame of the chapter with that name. Desktop only.</p>

      <h2>Aspect variants &amp; vertical export (Shorts / Reels)</h2>
      <p><code>--variants 16:9,9:16,1:1</code> renders the scene once per aspect ratio and adds each one's suffix to its file name: <code>Scene_16x9.mp4</code>, <code>Scene_9x16.mp4</code>, and so on. Chapters and thumbnails follow each variant. DataCut CSS is evaluated in each variant's own frame, so <code>@media (orientation: portrait)</code>, <code>vw</code> and <code>vh</code> adapt your layouts. You can also set it in <code>custom_config.yml</code> with <code>variants: ["16:9", "9:16"]</code>. Desktop only.</p>
      <p>To export a 9:16 video for YouTube Shorts, TikTok or Instagram Reels directly from Python—reframing the camera to respect platform safe zones and writing the movie, YouTube chapters (<code>.chapters.txt</code>) and a vertical PNG thumbnail in one pass—use <code>export_vertical</code>:</p>
      <pre><code>from datacut import export_vertical

res = export_vertical(
    MyScene,
    platform="youtube_shorts",   # or "tiktok", "reels"
    fit="safe_zone",             # "safe_zone" | "contain" | "crop"
    chapters=True,
    thumbnail=True,
)
print(res.movie_path, res.chapters_path, res.thumbnail_path)</code></pre>
      <p>Inside a scene, <code>self.fit_to_safe_zone(mob, preset="youtube_shorts")</code> (or <code>fit_to_safe_zone(mob, ...)</code>) scales down and centers any mobject so it stays clear of platform UI overlays.</p>

      <h2>New projects: <code>datacut new</code></h2>
      <pre><code>datacut new my_video --template explainer
cd my_video
datacut scenes/main.py Main -w</code></pre>
      <p>This creates <code>assets/{audio,img,video,fonts,models,data}</code>, <code>scenes/main.py</code>, a <code>custom_config.yml</code> that points DataCut's asset folders at <code>assets/</code> and writes videos to <code>videos/</code>, a <code>brand.yml</code> and <code>brand.css</code>, a <code>.gitignore</code> and a <code>README.md</code>. Templates:</p>
      <ul>
        <li><code>basic</code>: a title and a shape.</li>
        <li><code>explainer</code>: named chapters.</li>
        <li><code>data</code>: a bar chart.</li>
        <li><code>shorts</code>: 9:16 with safe zones.</li>
      </ul>
      <p><code>datacut new</code> refuses a folder that already has files. Add <code>--force</code> to add the missing files without overwriting any.</p>

      <h2>Brand kits</h2>
      <p>A <code>brand.yml</code> holds a channel's colors, fonts, logo, DataCut CSS and intro/outro cards. When it sits beside <code>custom_config.yml</code>, or is named with <code>brand:</code> there or with <code>--brand</code>, it is applied when DataCut starts:</p>
      <ul>
        <li>the background takes <code>colors.background</code>;</li>
        <li><code>Text</code> takes <code>fonts.body</code>;</li>
        <li>the default mobject color takes <code>colors.text</code>.</li>
      </ul>
      <p>A <code>-c</code> flag still wins over the brand background.</p>
      <pre><code>name: My Channel
colors: { primary: "#58C4DD", secondary: "#FC6255", background: "#111318", text: "#FFFFFF" }
fonts: { heading: Inter, body: Inter }
logo: assets/img/logo.png
css: brand.css
intro: { title: My Channel, subtitle: Episode 1, hold: 1.5 }
outro: { title: Thanks for watching }</code></pre>
      <ul>
        <li><code>self.brand.color("primary")</code>, <code>self.brand.font("heading")</code> and <code>self.brand.palette</code> read the kit.</li>
        <li><code>self.brand.apply(layout)</code> styles a layout with the brand's CSS. Every color and font is a variable on <code>:root</code> (<code>var(--brand-primary)</code>, <code>var(--brand-font-heading)</code>).</li>
        <li><code>BrandTitleCard</code> is the logo, title, accent bar and subtitle in brand colors.</li>
        <li><code>BrandIntro</code> fades a card in, holds it and fades it out. <code>BrandOutro</code> fades a card in and stays on it.</li>
        <li><code>self.play_intro()</code> / <code>self.play_outro()</code> play those as chapters named <code>Intro</code> / <code>Outro</code> and fade out whatever is on screen (<code>clear=False</code> keeps it).</li>
        <li>Arguments you pass override <code>brand.yml</code>. In the editor, build a brand with <code>Brand({...})</code> and pass it as <code>brand=</code>.</li>
      </ul>

      <h2>In the browser editor</h2>
      <ul>
        <li><strong>Templates:</strong> the template button next to <strong>New</strong> in the <strong>Projects</strong> panel creates a project from the same templates as <code>datacut new</code>.</li>
        <li><strong>Brand kit:</strong> the <strong>Brand kit</strong> view (palette icon in the left bar) edits colors, fonts, logo and intro/outro titles and writes them to <code>brand.py</code>, a <code>Brand({...})</code> that the scene's file imports with <code>from brand import *</code>. It calls <code>Brand.set_current(BRAND)</code>, so <code>self.brand</code>, <code>self.play_intro()</code> and the brand cards use it with no <code>brand=</code>. See the <strong>Editor Guide</strong>.</li>
      </ul>
    `,
  },
  {
    id: "version-history",
    title: "Version History",
    html: `
      <h1>Version History</h1>
      <p>The <strong>History</strong> view (clock icon in the left bar) keeps snapshots of the project's <strong>text files</strong>: code, CSS, JSON, CSV and the like. Images, video, audio, fonts and 3D models are not part of snapshots, and neither is a text file over 512 KB.</p>
      <ul>
        <li><strong>Automatic snapshots:</strong> one when the project opens, one each time you press <strong>Run</strong> or <strong>Restart</strong>, and one every two minutes while files change. A snapshot is skipped when nothing changed since the last one. The Visual Mode's own preview runs take none.</li>
        <li><strong>Save snapshot:</strong> takes one now, with an optional label. The latest 40 labelled snapshots and the latest 60 automatic ones are kept for each project.</li>
        <li><strong>Compare:</strong> click a snapshot to list its files compared with now (<em>changed since</em>, <em>new since</em>, <em>deleted since</em>), then click a file to open a side-by-side diff: the snapshot on the left, the current file on the right. <strong>Restore this file</strong> brings back only that file.</li>
        <li><strong>Restore:</strong> puts every text file back as it was in the snapshot. Files created later are removed, and assets are left as they are. Before restoring, the editor saves the current state as a <em>Before restore</em> snapshot, so you can always undo a restore.</li>
      </ul>
      <div class="doc-callout">Snapshots are stored in this browser (IndexedDB), apart from the project itself. Exporting a project as a <code>.zip</code> does not include its history.</div>
    `,
  },
  {
    id: "render-queue",
    title: "Render Queue",
    html: `
      <h1>Render Queue</h1>
      <p>The <strong>Render Queue</strong> view (the icon below History) exports several things one after another: different scenes, chapters or time ranges, as video or PNG, each at its own resolution.</p>
      <ul>
        <li><strong>Add a job:</strong> choose the scene, <em>Video</em> or <em>PNG frame</em>, the range, the resolution and the frame rate, then press <strong>Add job</strong>. From the <strong>Export Video</strong> dialog, <strong>Add to Queue</strong> queues a whole-scene export with the dialog's settings.</li>
        <li><strong>Ranges:</strong> <em>Whole scene</em> records the scene while it runs from the start. A <strong>chapter</strong> (each <code>self.play</code> or <code>self.wait</code>; name one with <code>name="..."</code>) or a <em>custom range</em> runs the scene once, then plays that stretch of its timeline back in real time, with its sound, while it records. Press the refresh button next to the range to list the chapters of the scene's last run.</li>
        <li><strong>PNG frame:</strong> the last frame, or the frame at a given time.</li>
        <li><strong>Render</strong> runs the queued jobs in order and shows each one's progress. A job can be cancelled, retried or removed. When it is done, <strong>Download</strong> saves its file, and <strong>Download .zip</strong> saves every finished result in one archive.</li>
      </ul>
      <div class="doc-callout">Recording happens in real time from the canvas, as with Export Video. Keep the tab visible while the queue renders, because browsers slow down hidden tabs.</div>
    `,
  },
  {
    id: "code-diff",
    title: "Animating Code Changes",
    html: `
      <h1>Animating code changes: <code>TransformCode</code></h1>
      <p><code>TransformCode(before, after)</code> turns one <code>Code</code> mobject into another, line by line, the way a code walkthrough shows an edit:</p>
      <ul>
        <li>lines that are kept move to their new place (a line that was only re-indented counts as kept);</li>
        <li>removed lines fade out (<code>FadeOut</code>);</li>
        <li>added lines fade in (<code>FadeIn</code>);</li>
        <li>an edited line is compared token by token (names, numbers, strings, symbols): the tokens it keeps move, and only the ones that changed fade out or in. In <code>x = 1</code> → <code>x = 2</code>, <code>x</code> and <code>=</code> stay and only <code>1</code> → <code>2</code> fades. Nothing morphs.</li>
      </ul>
      <p>By default, removals happen first, then moves, then additions (<code>staged=True</code>); <code>staged=False</code> runs them all at once. <code>shift=0.2</code> makes lines slide sideways as they fade. <code>after</code> is first placed over <code>before</code> (<code>align_to_source=True</code>), so code that does not change does not move. Pass <code>align_to_source=False</code> to keep <code>after</code> where you put it. When the animation ends, <code>after</code> is on screen.</p>
      <p><code>Code</code> also gives access to its lines: <code>code.get_lines()</code> returns one <code>VGroup</code> per source line (empty for a blank line), and <code>code.get_line(i)</code> returns a single line, so you can highlight or animate it:</p>
      <div class="doc-example" data-example-id="example:code-diff"></div>
      <h2>Highlights, line numbers and focus</h2>
      <p>All of these are off by default and only ever fade things in or out. Nothing morphs:</p>
      <ul>
        <li><strong>Highlight changes:</strong> <code>TransformCode(before, after, highlight=True)</code> flashes a band behind what changes. A red band appears behind the tokens about to be removed, then fades out with them. A green band appears with the new tokens, then fades once they are in. <code>highlight_color=YELLOW</code> uses one color for both, and <code>highlight_opacity</code> sets how strong the bands are.</li>
        <li><strong>Line numbers:</strong> <code>Code(src, line_numbers=True)</code> draws a right-aligned column of numbers (<code>line_number_color</code>, <code>first_line_number</code>). With <code>TransformCode</code>, a line that keeps its number takes the number with it when it moves. When a line is added or removed in the middle, the code below shifts but the number column stays put, and only the last number fades in or out. When a line gets a new number, for example because lines were added above it, the old number fades out and the new one fades in at the same spot. The column never slides. <code>code.get_line_numbers()</code> returns one <code>VGroup</code> per line.</li>
        <li><strong>Focus:</strong> <code>focus=True</code> dims every line that did not change (to <code>dim_opacity</code>) during the transition, and <code>after</code> stays dimmed. To undim it, play <code>self.play(after.animate.unfocus())</code>. <code>code.focus_lines([2, 3])</code> dims everything except the given lines (counted from 0) on any <code>Code</code>, and it can be animated too.</li>
      </ul>
      <h2>Step-by-step tutorials: <code>CodeSteps</code></h2>
      <p>To write a program step by step, pass every version to one animation: <code>self.play(CodeSteps(v1, v2, v3, v4))</code>, or <code>TransformCode.chain(v1, v2, v3, v4)</code>. <code>v1</code> must already be on screen. Each step is a <code>TransformCode</code> into the next version and takes <code>step_time</code> seconds, with <code>pause</code> seconds between steps. Options such as <code>highlight</code>, <code>focus</code> and <code>shift</code> apply to every step. When it ends, the last version is on screen.</p>
      <div class="doc-example" data-example-id="example:code-steps"></div>
    `,
  },
  {
    id: "plugins",
    title: "Plugins (Official & Community)",
    html: `
      <h1>DataCut Plugin System</h1>
      <p>DataCut's browser-native plugin system extends the editor with <strong>Pyodide/WASM packages</strong>, custom Python modules, Mobjects in <strong>Visual Mode's Shelf</strong> &amp; Monaco autocomplete, and docked <strong>interactive sidebar panels</strong>.</p>
      <p>Open the <strong>Plugins</strong> (puzzle piece) view in the Activity Bar to enable official plugins, manage active plugins, or install community plugins from GitHub, a manifest URL, a local <code>.json</code> file, or pasted JSON.</p>

      <h2>Official Plugins</h2>
      <table>
        <thead>
          <tr><th>Plugin</th><th>Packages &amp; Engine</th><th>Mobjects &amp; Sidebar Panel</th></tr>
        </thead>
        <tbody>
          <tr><td><strong>ActualDataCut</strong></td><td><code>pandas</code>, <code>scikit-learn</code>, <code>scipy</code>, <code>statsmodels</code></td><td><strong>Data Explorer</strong> panel + <code>DataFrameTable</code>, <code>RegressionPlot</code>, <code>ClusterScatterPlot</code>, <code>DistributionPlot</code>, <code>CorrelationHeatmap</code>, <code>ConfusionMatrixPlot</code>, <code>ROCCurvePlot</code> (CSV/JSON <code>from_csv</code> + <code>use_typst=True</code>).</td></tr>
          <tr><td><strong>GeoCut</strong></td><td><code>geopandas</code>, <code>osmnx</code>, <code>networkx</code>, <code>shapely</code>, <code>pyproj</code></td><td><strong>Geo Studio</strong> panel + 176-country Natural Earth <code>WorldChoroplethMap</code>, real OSM <code>StreetRoutingPlot</code> (batched 60fps A* &amp; Dijkstra animations), and 3D NASA Day/Night <code>EarthGlobe3D</code> with depth-tested 3D flight arcs.</td></tr>
          <tr><td><strong>PhysicsCut</strong></td><td><strong>Rapier3D WASM</strong> + <code>scipy</code>, <code>sympy</code></td><td><strong>Physics Lab</strong> panel + general-purpose 6-DOF 3D rigid-body <code>RigidBodySimulation3D</code> (<code>add_body</code> / <code>remove_body</code> + timeline scrubbing), plus general 2D ODE solver <code>ODESystemPlot</code> &amp; <code>RunODE</code> animation (with <code>use_typst=True</code>).</td></tr>
          <tr><td><strong>SymCut</strong></td><td><code>sympy</code> + native <strong>Typst</strong></td><td><strong>CAS Workbench</strong> panel (Diff, Integrate, Factor, Expand, Taylor, Solve → insert as <code>Typst(...)</code>) + <code>RiemannSumPlot</code> and <code>TaylorApproxPlot</code> with Typst math titles.</td></tr>
          <tr><td><strong>AlgoCut</strong></td><td><code>networkx</code></td><td><strong>Graph &amp; Algo</strong> panel + <code>GraphMobject</code> (shortest-path highlight) and <code>ArrayVisualizer</code> (<code>highlight_indices</code>, <code>swap</code>, <code>use_typst=True</code>).</td></tr>
          <tr><td><strong>SignalCut</strong></td><td><code>scipy</code></td><td><strong>Signal &amp; DSP</strong> panel + general-purpose <code>SignalWaveform</code> (any 1D signal + SciPy Butterworth filter) and <code>FFTSpectrum</code> real <code>rfft</code> spectrum (with <code>use_typst=True</code>).</td></tr>
        </tbody>
      </table>

      <h2>Installing Community Plugins</h2>
      <p>Switch to the <strong>Community</strong> tab inside the Plugins panel:</p>
      <ul>
        <li><strong>GitHub repo:</strong> type <code>owner/repo</code> or <code>owner/repo@branch</code> (DataCut fetches <code>datacut-plugin.json</code> and relative <code>python_entry</code> / <code>ui_entry</code> files automatically).</li>
        <li><strong>Manifest URL:</strong> paste any CORS-enabled HTTPS URL to a <code>datacut-plugin.json</code>.</li>
        <li><strong>Local <code>.json</code> upload</strong> or <strong>Paste JSON Manifest</strong> directly in the panel.</li>
      </ul>

      <h2>Creating Your Own Community Plugin</h2>
      <p>Host a public GitHub repository with a <code>datacut-plugin.json</code> manifest, a plain synchronous Python module (<code>my_plugin.py</code>), and an optional JS ES module (<code>panel.js</code>):</p>
      <pre><code>{
  "id": "my-awesome-plugin",
  "name": "My Awesome Plugin",
  "version": "1.0.0",
  "description": "Custom Mobjects and sidebar studio",
  "icon": "&lt;svg viewBox='0 0 24 24' fill='none' stroke='currentColor' stroke-width='2'&gt;&lt;circle cx='12' cy='12' r='9'/&gt;&lt;/svg&gt;",
  "pythonPackages": ["scipy"],
  "python_entry": "my_plugin.py",
  "ui_entry": "panel.js",
  "mobjects": [
    { "name": "NeonBadge", "category": "My Plugin", "positional": ["\"Hello\""], "defaults": {}, "desc": "Glowing badge", "is_vmobject": true }
  ],
  "exampleScene": "from datacut import *\\nfrom my_plugin import NeonBadge\\nclass Demo(Scene):\\n    def construct(self):\\n        self.play(FadeIn(NeonBadge('Hi!')))\\n"
}</code></pre>
      <ul>
        <li><strong>Visual Editor class standard:</strong> Define every plugin Mobject as a real <code>class Foo(VGroup)</code> (or <code>Group</code>) with <code>__editor_category__</code>, <code>__all__</code>, and typed <code>datacut.typing</code> annotations (<code>Range</code>, <code>Label</code>, <code>ManimColor</code>, <code>Literal</code>, <code>@editor_method</code>) so Visual Mode automatically renders sliders, color pickers, dropdowns, and thumbnails.</li>
        <li><strong>Custom parameter types &amp; widgets:</strong> Define custom type aliases like <code>TabularData = Annotated[Any, Widget("tabular_data"), Label("Data Table")]</code> in Python and register their dedicated Visual Inspector UI in <code>panel.js</code> via <code>api.registerParamWidget("tabular_data", (container, { spec, value, commit }) =&gt; { ... })</code>.</li>
        <li><strong>Automatic async promotion:</strong> Write normal synchronous Python in <code>my_plugin.py</code> — DataCut's <code>browser_code_transform.py</code> automatically promotes functions and classes using <code>Text</code>, <code>Typst</code>, or <code>Table</code> for the browser.</li>
        <li><strong>Custom UI panel:</strong> Export <code>export default async function setup(api)</code> in <code>panel.js</code> and call <code>api.registerSidebarPanel({ id, title, icon, description, mount })</code>. Use built-in classes (<code>.adc-input</code>, <code>.adc-select</code>, <code>.adc-btn</code>, <code>.adc-grid-2</code>, <code>.adc-grid-3</code>, <code>.adc-field</code>, <code>.adc-output</code>) to match the editor's dark theme.</li>
        <li><strong>Full guide:</strong> See <code>PLUGINS.md</code> in the repository for the complete manifest schema, <code>PluginAPI</code> reference, custom widget registry, and Pyodide best practices.</li>
      </ul>
    `,
  },
  {
    id: "whats-new",
    title: "What's New vs 3b1b/manim",
    html: `
      <h1>What's New Compared to <code>3b1b/manim</code></h1>
      <p>Both <a href="https://github.com/3b1b/manim" target="_blank" rel="noopener noreferrer">3b1b/manim</a> and DataCut (<a href="https://github.com/MathItYT/datacut" target="_blank" rel="noopener noreferrer">source</a>) share the modern engine built on <strong>WebGPU (<code>wgpu</code> + WGSL)</strong>, <code>VideoMobject</code> and SVG export. On top of that verified foundation, <code>MathItYT/datacut</code> adds:</p>

      <table>
        <thead>
          <tr><th>Area</th><th><code>3b1b/manim</code> (upstream)</th><th>DataCut</th></tr>
        </thead>
        <tbody>
          <tr><td><strong>WebGPU + Rust + Browser</strong></td><td>WebGPU (<code>wgpu</code> + WGSL) on desktop</td><td>Same WebGPU engine + full execution in the <strong>browser (Pyodide/WebGPU)</strong> and a native <strong>Rust</strong> module (<code>datacut_native</code>)</td></tr>
          <tr><td><strong>GPU VFX and Post-processing</strong></td><td>No VFX pipeline</td><td>Complete GPU pipeline (<code>post_process.py</code>, <code>vfx_presets.py</code>): Glow, Gaussian Blur, Drop Shadow, Vignette, Grain, Glitch, Chromatic Aberration, Liquid Glass, Masks, <code>CustomVFX</code> and 2D DAG ordering</td></tr>
          <tr><td><strong>Typography</strong></td><td>LaTeX + Pango</td><td>Adds <strong>native Typst</strong> (<code>Typst</code>, <code>TypstText</code>), a fast SVG parser and path caching (<code>path_cache.py</code>, <code>svg_parse.py</code>)</td></tr>
          <tr><td><strong>3D PBR, Lights and Models</strong></td><td><code>Surface</code> and basic shading</td><td><code>Mesh3D</code>, <strong>PBRMaterial</strong>, direct loading of <code>.glb/.gltf/.obj/.ply/.stl</code> (<code>load_model</code>), lights, <strong>shadow maps</strong> and environment maps</td></tr>
          <tr><td><strong>Cinematography</strong></td><td>Manual <code>CameraFrame</code> control</td><td><code>look_at</code>, <code>follow</code>/<code>stop_following</code>, <code>CameraPath</code>, <code>KeyframePath</code>, <code>DepthOfField</code>, <code>Haze</code> and <code>RotationalBlur</code></td></tr>
          <tr><td><strong>Audio, SFX and Whisper</strong></td><td>Basic <code>add_sound</code> on export</td><td><code>Sound</code> (synthesis and DSP), <code>SoundClip</code>, <code>register_sfx</code>/<code>add_sfx</code> library, live mixing and playback, transcription with <code>faster-whisper</code> (<code>Transcript</code>, <code>wait_for_word</code>), <code>Subtitles</code> (word highlight, word opacity, outline) and <code>Caption</code>; in the editor, <strong>microphone recording with filters</strong> (noise gate, compressor), <strong>Whisper on WebGPU</strong>, a transcript editor (words and timestamps) and a Narration track with chapters, word sync, subtitles and captions in Visual Mode</td></tr>
          <tr><td><strong>Timeline and Production</strong></td><td>Linear playback</td><td><strong>Navigable timeline</strong> (<code>p</code>, chapters, range export, erase future), interactive recording (<code>Shift+R/M/O</code>), <code>SceneTask</code>, performance overlay (<code>Shift+P</code>), <code>PresentationScene</code>, 2D/3D picking, incremental &amp; section-cached rendering (<code>--cache_sections</code>), quality profiles, GPU encoding, <strong>vertical aspect/safe-zone presets</strong> (<code>--aspect</code>, <code>--safe_zones</code>, <code>Shift+G</code>), <strong>one-call vertical export</strong> (<code>export_vertical</code>, <code>fit_to_safe_zone</code>) and <strong>in-browser video/PNG export</strong></td></tr>
          <tr><td><strong>Physics, Reactive, Layouts &amp; DataCut CSS</strong></td><td>Manual positioning &amp; 2-color fills</td><td><strong>Spring physics</strong> (<code>SpringTracker</code>, <code>SpringAnimation</code>, <code>CameraShake</code>), <strong>Reactive State</strong> (<code>State</code>, <code>Computed</code>, <code>Effect</code>, <code>ReactiveStore</code>), <strong>Declarative Layouts</strong> (<code>HStack</code>, <code>VStack</code>, <code>ZStack</code>, <code>FlexBox</code>, <code>Grid</code>, <code>Card</code>), <strong>DataCut CSS</strong> (W3C selectors, <code>var()</code>, <code>calc()</code>, <code>@media</code>, box model, transforms, filters), <strong>UI animations</strong> (CSS <code>transition</code>, <code>@keyframes</code>, 40 motion presets, FLIP <code>LayoutTransition</code>, text animators by char/word/line with lag and custom curves, UI components), <strong>GPU WGSL ShaderFill</strong> gradients/images with interpolation, Rust SVG gradients/patterns, and <strong>Cinematic VFX</strong> (<code>ColorGrading</code>, <code>AnamorphicLensFlare</code>, <code>Halation</code>, <code>Letterbox</code>)</td></tr>
          <tr><td><strong>Visual Mode</strong></td><td>Code-only workflow</td><td>Built-in <strong>lossless AST Visual Mode</strong>: drag-and-drop shelf with thumbnails, animations &amp; VFX dropped onto the object they apply to (transformations pick their target with a click), a <strong>typed live-preview inspector</strong> (parameters, configs like <code>axis_config</code>, construction alternatives, inherited methods) driven by <code>datacut.typing</code> hints your own classes can use, an Illustrator-like <strong>pen tool</strong> (<code>PenPath</code>), axis-bound graphs, live WebGPU gizmo (move/scale/3D rotate), deep submobject selection, multi-track timeline (<code>self.add/remove(..., at=t)</code>, <code>play_background</code>), live-validated Typst/Pango/Code editor, Axes/NumberLine custom numbers, <strong>Typst → Typst Equation Morph</strong>, <strong>Keyframe Animator</strong>, <strong>Cubic-Bezier Spline</strong> <code>rate_func</code> editor, and a DevTools-like <strong>CSS panel</strong> (rules, computed styles, flexbox controls with an on-canvas box model, transitions, UI presets, a lag/curve text animator and a <code>@keyframes</code> timeline)</td></tr>
          <tr><td><strong>Charts from Data</strong></td><td>A basic <code>BarChart</code></td><td><code>BarChart</code> (grouped, stacked, horizontal, sorted races), <code>LineChart</code>, <code>AreaChart</code>, <code>ScatterPlot</code>, <code>Histogram</code>, <code>PieChart</code>, <code>DonutChart</code>, <code>Heatmap</code> and <code>Table</code> built from CSV/TSV/JSON files, pandas/polars DataFrames or plain Python data, with nice axes, number formats, legends, animated <code>update_data</code>, <code>DrawChart</code>, reactive <code>State</code> binding and <code>chart.follow(tracker)</code>; data over time with <code>BarChartRace</code> and <code>GrowLineChart</code></td></tr>
          <tr><td><strong>Editor Workflow</strong></td><td>None</td><td><strong>Version history</strong> with diffs and restore, a <strong>render queue</strong> for batch video/PNG exports, <strong>in-place Docs example previews</strong>, <strong>share by link</strong> (direct <code>#p=</code> or ~55-char Discord-friendly GitHub Gist <code>#gist=</code>), project templates &amp; brand kit panel, inline runtime error markers, charts inserted by dropping a data file in Visual Mode, and <code>TransformCode</code> / <code>CodeSteps</code> to animate code changes</td></tr>
        </tbody>
      </table>
    `,
  },
];
