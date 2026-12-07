// The Brand kit panel: a project's colors, fonts, logo and intro/outro titles (datacut.brand),
// kept in the project as brand.py, which main.py imports.
//
// brand.py holds one `Brand({...})` call with a literal dict, the same settings brand.yml
// has on the desktop (`datacut new` writes one, see datacut/project.py), and makes it the
// run's brand: self.brand, self.play_intro() / play_outro(), BrandTitleCard, BrandIntro and
// BrandOutro use it, and the background, Text's font and the default color follow it. The
// panel reads that dict back, so brand.py may be edited by hand too; one it cannot read (no
// literal Brand({...}) in it) is left alone unless replaced on purpose.

import { injectStyle, el } from "./editor_dialog.js";

export const BRAND_FILE = "brand.py";
// A star import, which the linter does not call unused: it brings in BRAND alone (__all__)
export const BRAND_IMPORT = "from brand import *  # the brand kit (BRAND), see brand.py";
export const COLOR_KEYS = ["primary", "secondary", "accent", "background", "text"];
const IMAGE_EXT = /\.(png|jpe?g|webp|gif|svg)$/i;

/** The Python of brand.py for `data`, a brand.yml-like dict */
export function brandPySource(data) {
  const clean = sanitizeBrandData(data);
  const literal = JSON.stringify(clean, null, 4)
    // JSON is a Python literal but for these, which sanitizeBrandData leaves out anyway
    .replace(/\btrue\b/g, "True").replace(/\bfalse\b/g, "False").replace(/\bnull\b/g, "None");
  return `"""
The project's brand kit: colors, fonts, logo and intro/outro cards, see datacut.brand.

Written by the editor's Brand kit panel; edit it there, or here: the panel reads the
Brand({...}) below back as long as it stays a plain dict. main.py imports it, which makes
it this run's brand: self.brand, self.play_intro(), self.play_outro(), BrandTitleCard,
BrandIntro and BrandOutro use it, and the background, Text's font and the default color
follow it.
"""
from datacut import Brand
from datacut.config import manim_config

BRAND = Brand(${literal})

Brand.set_current(BRAND)
BRAND.apply_to_config(manim_config)

__all__ = ["BRAND"]
`;
}

/** Only what the panel edits and brand.yml knows, strings and numbers */
export function sanitizeBrandData(data = {}) {
  const out = {};
  const str = v => (v === undefined || v === null ? "" : String(v));
  if (str(data.name)) out.name = str(data.name);
  const colors = {};
  for (const [k, v] of Object.entries(data.colors || {})) if (str(v)) colors[k] = str(v);
  if (Object.keys(colors).length) out.colors = colors;
  const fonts = {};
  for (const [k, v] of Object.entries(data.fonts || {})) if (str(v)) fonts[k] = str(v);
  if (Object.keys(fonts).length) out.fonts = fonts;
  if (str(data.logo)) out.logo = str(data.logo);
  if (str(data.css)) out.css = str(data.css);
  for (const part of ["intro", "outro"]) {
    const spec = {};
    for (const [k, v] of Object.entries(data[part] || {})) {
      if (typeof v === "number" && Number.isFinite(v)) spec[k] = v;
      else if (typeof v === "string") spec[k] = v;
    }
    if (Object.keys(spec).length) out[part] = spec;
  }
  return out;
}

/**
 * `source` with the brand imported, after its imports at the top; unchanged if it imports
 * brand already
 */
export function withBrandImport(source) {
  if (/^\s*(from\s+brand\s+import\b|import\s+brand\b)/m.test(source)) return source;
  const lines = source.split("\n");
  let insertAt = 0;
  let i = 0;
  // Past a module docstring, comments and the import block at the top
  const docMatch = /^\s*(?:[rRuU]?)("""|''')/.exec(lines[0] || "");
  if (docMatch) {
    const quote = docMatch[1];
    const firstRest = lines[0].slice(lines[0].indexOf(quote) + 3);
    if (firstRest.includes(quote)) i = 1;
    else {
      i = 1;
      while (i < lines.length && !lines[i].includes(quote)) i++;
      i++;
    }
    insertAt = i;
  }
  for (; i < lines.length; i++) {
    const line = lines[i];
    if (/^(from\s+\S+\s+import\b|import\s)/.test(line)) {
      insertAt = i + 1;
      // A parenthesized import going on over lines
      if (line.includes("(") && !line.includes(")")) {
        while (i + 1 < lines.length && !lines[i].includes(")")) i++;
        insertAt = i + 1;
      }
    } else if (line.trim() === "" || line.trim().startsWith("#") || /^from\s+__future__/.test(line)) {
      continue;
    } else {
      break;
    }
  }
  lines.splice(insertAt, 0, BRAND_IMPORT);
  return lines.join("\n");
}

const READ_BRAND_PY = `
import ast as _ast, json as _json
def _dc_read_brand(_src):
    try:
        _tree = _ast.parse(_src)
    except SyntaxError as _e:
        return {"error": f"brand.py has a syntax error on line {_e.lineno}"}
    for _node in _ast.walk(_tree):
        if isinstance(_node, _ast.Call) and getattr(_node.func, "id", getattr(_node.func, "attr", None)) == "Brand":
            if _node.args and isinstance(_node.args[0], _ast.Dict):
                try:
                    return {"data": _ast.literal_eval(_node.args[0])}
                except Exception:
                    return {"error": "the dict in Brand({...}) is not a plain literal"}
    return {"error": "brand.py has no Brand({...}) call with a dict"}
`;

/**
 * The brand of a project as the panel shows it: { data, source, error? }, from brand.py, else
 * brand.yml, else DataCut's defaults for a new project (datacut.project.BRAND_YML).
 */
export async function readProjectBrand({ readFile, runPython, title = "My Channel" }) {
  const py = readFile(BRAND_FILE);
  if (py !== null && py !== undefined) {
    const raw = await runPython(READ_BRAND_PY + `\n_json.dumps(_dc_read_brand(${JSON.stringify(py)}))`);
    const result = JSON.parse(String(raw));
    return { data: result.data || null, source: "brand.py", error: result.error || null };
  }
  const yml = readFile("brand.yml") ?? readFile("brand.yaml");
  if (yml !== null && yml !== undefined) {
    const raw = await runPython(`import json as _json, yaml as _yaml\n_json.dumps(_yaml.safe_load(${JSON.stringify(yml)}) or {}, default=str)`);
    return { data: JSON.parse(String(raw)), source: "brand.yml", error: null };
  }
  return { data: await defaultBrandData({ runPython, title }), source: "defaults", error: null };
}

/** datacut new's brand.yml for `title`, with the browser's bundled font (Inter) for text */
export async function defaultBrandData({ runPython, title = "My Channel" }) {
  const safe = String(title).replace(/"/g, "'").replace(/\\/g, "/");
  const raw = await runPython(
    "import json as _json, yaml as _yaml\nfrom datacut import project as _project\n"
    + `_json.dumps(_yaml.safe_load(_project.BRAND_YML.format(title=${JSON.stringify(safe)})), default=str)`
  );
  const data = JSON.parse(String(raw));
  // Arial and Consolas are desktop fonts; the editor bundles Inter
  data.fonts = { ...(data.fonts || {}), heading: "Inter", body: "Inter" };
  delete data.fonts.code;
  // brand.css is written by templates only
  delete data.css;
  return data;
}

injectStyle("brand-kit-style", `
#brand-panel .brand-form { padding: 4px 12px 16px; overflow: auto; display: flex; flex-direction: column; gap: 10px; }
#brand-panel fieldset { border: 1px solid var(--line); border-radius: var(--radius); padding: 8px 10px 10px; margin: 0; }
#brand-panel legend { padding: 0 4px; color: var(--muted); font-size: 11.5px; text-transform: uppercase; letter-spacing: .04em; }
#brand-panel label.brand-field { display: grid; grid-template-columns: 78px 1fr; align-items: center; gap: 8px; margin: 5px 0; font-size: 12.5px; color: var(--text); }
#brand-panel input[type=text], #brand-panel select {
  width: 100%; min-width: 0; padding: 4px 6px; border-radius: 5px;
  border: 1px solid var(--line-strong); background: #0b1018; color: var(--text); font-size: 12.5px;
}
#brand-panel .brand-color { display: flex; gap: 6px; align-items: center; }
#brand-panel .brand-color input[type=color] { width: 28px; height: 24px; padding: 0; border: 1px solid var(--line-strong); border-radius: 5px; background: none; flex: none; }
#brand-panel .brand-preview {
  border-radius: var(--radius); padding: 14px 12px; border: 1px solid var(--line);
  display: flex; flex-direction: column; gap: 4px; align-items: flex-start;
}
#brand-panel .brand-preview .bp-title { font-size: 17px; font-weight: 700; }
#brand-panel .brand-preview .bp-bar { height: 4px; width: 60px; border-radius: 2px; }
#brand-panel .brand-preview .bp-sub { font-size: 12px; opacity: .85; }
#brand-panel .brand-preview .bp-swatches { display: flex; gap: 4px; margin-top: 6px; }
#brand-panel .brand-preview .bp-swatches span { width: 14px; height: 14px; border-radius: 3px; border: 1px solid rgba(255,255,255,.15); }
#brand-panel .brand-preview img { max-height: 28px; max-width: 120px; }
`);

const ICON = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M8 2.2a5.8 5.8 0 1 0 0 11.6c.9 0 1.3-.6 1.3-1.2 0-.8-.7-1-.7-1.8 0-.7.6-1.2 1.3-1.2h1.4a2.6 2.6 0 0 0 2.6-2.6C13.9 4.4 11.3 2.2 8 2.2z"/><circle cx="5" cy="7" r=".9" fill="currentColor"/><circle cx="7.6" cy="4.9" r=".9" fill="currentColor"/><circle cx="10.6" cy="5.6" r=".9" fill="currentColor"/></svg>`;

/**
 * Builds the panel and its activity-bar button.
 *   activityBar, sidebar      where the button and the panel go
 *   onToggle(panelId)         opens or closes the panel (toggleSidebarView); true when opened
 *   onClose()                 collapses the sidebar
 *   readFile(path)            a project text file's text, or null when there is none
 *   listFiles()               the project's file paths
 *   writeFiles({ path: text}) async: writes project files
 *   getRunPath()              the Python file that runs (getRunnablePythonInfo().path)
 *   editOpenFile(path, fn)    async: rewrites a file through the editor, undoable, when it is
 *                             the open one; false when it is not
 *   runPython(code)           async: Python in Pyodide, or rejects while it loads
 *   getProjectName()          the project's name, the brand's default name
 */
export function createBrandKit(deps) {
  const { activityBar, sidebar, onToggle, onClose, readFile, listFiles, writeFiles, getRunPath, editOpenFile, runPython, getProjectName = () => "My Channel", setStatus = () => {}, showToast = () => {} } = deps;

  const button = el("button", { id: "brand-toggle", class: "activity-btn", title: "Brand kit", type: "button" });
  button.innerHTML = ICON;
  activityBar.append(button);

  const closeBtn = el("button", { id: "brand-close", class: "icon-only ghost", title: "Collapse sidebar", type: "button" });
  closeBtn.innerHTML = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><line x1="4" y1="4" x2="12" y2="12"/><line x1="12" y1="4" x2="4" y2="12"/></svg>`;
  const status = el("div", { class: "panel-status", role: "status" });
  const form = el("div", { class: "brand-form" });
  const applyBtn = el("button", { class: "primary", type: "button", text: "Apply to project", title: "Write brand.py and import it in the scene's file" });
  const reloadBtn = el("button", { type: "button", text: "Reload", title: "Read brand.py again" });
  const panel = el("div", { id: "brand-panel", class: "sidebar-view", "aria-label": "Brand kit" },
    el("div", { class: "sidebar-header" }, el("div", { class: "sidebar-title", text: "Brand kit" }), closeBtn),
    el("div", { class: "panel-description", text: "The channel's colors, fonts, logo and intro/outro titles, written to brand.py and imported by the scene's file: self.brand, self.play_intro() and the Brand cards use them." }),
    el("div", { class: "panel-actions" }, applyBtn, reloadBtn),
    status,
    form,
  );
  sidebar.append(panel);

  let data = null;
  let unreadable = null; // why brand.py could not be read, when it could not
  const inputs = {};

  function field(label, input) {
    return el("label", { class: "brand-field" }, el("span", { text: label }), input);
  }

  function textInput(key, placeholder = "") {
    const input = el("input", { type: "text", placeholder, spellcheck: false });
    input.addEventListener("input", () => { setPath(key, input.value); renderPreview(); });
    inputs[key] = input;
    return input;
  }

  function colorInput(key) {
    const picker = el("input", { type: "color", title: key });
    const text = el("input", { type: "text", spellcheck: false, placeholder: "#RRGGBB" });
    picker.addEventListener("input", () => { text.value = picker.value.toUpperCase(); setPath(key, text.value); renderPreview(); });
    text.addEventListener("input", () => {
      if (/^#[0-9a-f]{6}$/i.test(text.value.trim())) picker.value = text.value.trim();
      setPath(key, text.value.trim());
      renderPreview();
    });
    inputs[key] = { picker, text };
    return el("div", { class: "brand-color" }, picker, text);
  }

  const logoSelect = el("select");
  logoSelect.addEventListener("change", () => { setPath("logo", logoSelect.value); renderPreview(); });

  function getPath(key) {
    return key.split(".").reduce((o, k) => (o && typeof o === "object" ? o[k] : undefined), data);
  }

  function setPath(key, value) {
    const parts = key.split(".");
    let o = data;
    for (const k of parts.slice(0, -1)) o = o[k] && typeof o[k] === "object" ? o[k] : (o[k] = {});
    o[parts[parts.length - 1]] = value;
  }

  const preview = el("div", { class: "brand-preview" });

  form.append(
    preview,
    el("fieldset", {}, el("legend", { text: "Channel" }), field("Name", textInput("name", "My Channel"))),
    el("fieldset", {}, el("legend", { text: "Colors" }), ...COLOR_KEYS.map(k => field(k[0].toUpperCase() + k.slice(1), colorInput("colors." + k)))),
    el("fieldset", {}, el("legend", { text: "Fonts" }),
      field("Heading", textInput("fonts.heading", "Inter")),
      field("Body", textInput("fonts.body", "Inter"))),
    el("fieldset", {}, el("legend", { text: "Logo" }), field("Image", logoSelect)),
    el("fieldset", {}, el("legend", { text: "Intro card" }),
      field("Title", textInput("intro.title")), field("Subtitle", textInput("intro.subtitle"))),
    el("fieldset", {}, el("legend", { text: "Outro card" }),
      field("Title", textInput("outro.title")), field("Subtitle", textInput("outro.subtitle"))),
  );

  function renderPreview() {
    const c = data?.colors || {};
    preview.replaceChildren();
    preview.style.background = c.background || "#111318";
    preview.style.color = c.text || "#fff";
    preview.style.fontFamily = `${data?.fonts?.heading || "Inter"}, Inter, system-ui, sans-serif`;
    const logo = data?.logo;
    if (logo && deps.logoUrl) {
      const url = deps.logoUrl(logo);
      if (url) preview.append(el("img", { src: url, alt: "" }));
    }
    preview.append(
      el("div", { class: "bp-title", text: data?.intro?.title || data?.name || "Title" }),
      Object.assign(el("div", { class: "bp-bar" }), { style: `background:${c.primary || "#58C4DD"}` }),
      el("div", { class: "bp-sub", text: data?.intro?.subtitle || "Subtitle" }),
    );
    const sw = el("div", { class: "bp-swatches" });
    for (const k of COLOR_KEYS) sw.append(Object.assign(el("span", { title: k }), { style: `background:${c[k] || "transparent"}` }));
    preview.append(sw);
  }

  function fill() {
    for (const [key, input] of Object.entries(inputs)) {
      const value = getPath(key);
      if (input.picker) {
        input.text.value = value || "";
        if (/^#[0-9a-f]{6}$/i.test(String(value || ""))) input.picker.value = value;
      } else {
        input.value = value ?? "";
      }
    }
    const images = listFiles().filter(p => IMAGE_EXT.test(p)).sort();
    logoSelect.replaceChildren(el("option", { value: "", text: images.length ? "No logo" : "No logo (upload an image in Files)" }));
    for (const path of images) logoSelect.append(el("option", { value: path, text: path }));
    if (data?.logo && !images.includes(data.logo)) logoSelect.append(el("option", { value: data.logo, text: data.logo + " (missing)" }));
    logoSelect.value = data?.logo || "";
    renderPreview();
  }

  async function load() {
    status.textContent = "Reading the brand…";
    try {
      const result = await readProjectBrand({ readFile, runPython, title: getProjectName() });
      unreadable = result.error;
      data = result.data || await defaultBrandData({ runPython, title: getProjectName() });
      data.colors = data.colors || {};
      data.fonts = data.fonts || {};
      data.intro = data.intro || {};
      data.outro = data.outro || {};
      fill();
      status.textContent = unreadable
        ? `brand.py was not written by this panel (${unreadable}); applying replaces it.`
        : result.source === "brand.py" ? "From brand.py." : result.source === "brand.yml" ? "From brand.yml: applying writes brand.py, which the browser uses." : "No brand yet: these are DataCut's defaults. Apply to add brand.py.";
    } catch (error) {
      status.textContent = /loading|not defined|pyodide/i.test(String(error?.message || error))
        ? "Python is still loading; open the panel again in a moment."
        : "Could not read the brand: " + (error?.message || error);
    }
  }

  async function apply() {
    if (!data) return;
    const runPath = getRunPath();
    const files = { [BRAND_FILE]: brandPySource(data) };
    try {
      if (unreadable) {
        const ok = await deps.confirm?.("Replace brand.py", "brand.py was edited in a way this panel cannot read back. Replace it with the panel's brand?", { confirmText: "Replace", danger: true });
        if (ok === false) return;
      }
      await writeFiles(files);
      unreadable = null;
      if (runPath && runPath !== BRAND_FILE) {
        const source = readFile(runPath);
        if (source !== null && withBrandImport(source) !== source) {
          const edited = await editOpenFile?.(runPath, withBrandImport);
          if (!edited) await writeFiles({ [runPath]: withBrandImport(source) });
        }
      }
      status.textContent = `brand.py written${runPath ? `; ${runPath} imports it` : ""}. Run to see it.`;
      showToast("Brand kit applied: brand.py");
    } catch (error) {
      console.error("[brand]", error);
      status.textContent = "Could not apply the brand: " + (error?.message || error);
      setStatus(status.textContent);
    }
  }

  button.addEventListener("click", () => { if (onToggle("brand-panel")) load(); });
  closeBtn.addEventListener("click", () => onClose());
  applyBtn.addEventListener("click", () => apply());
  reloadBtn.addEventListener("click", () => load());

  return { panelId: "brand-panel", buttonId: "brand-toggle", load, apply };
}
