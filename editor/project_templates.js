// "New from template": the templates of `datacut new` (datacut/project.py) as editor projects.
//
// The templates' text is read from datacut.project through Pyodide, so the editor and the CLI
// share one copy. A project made from one has main.py (the template's scene), brand.py (the
// brand kit of brand.yml, see brand_kit.js) imported by main.py, and brand.css.

import { openDialog, el, injectStyle } from "./editor_dialog.js";
import { brandPySource, withBrandImport, defaultBrandData, BRAND_FILE } from "./brand_kit.js";

// What each template is for (the scenes themselves come from datacut.project)
const DESCRIPTIONS = {
  basic: "A title and a shape, with the brand's intro and outro.",
  explainer: "An explainer in named chapters (YouTube chapters).",
  data: "A bar chart of values, in the brand's colors.",
  shorts: "Vertical 9:16 with safe zones, for Shorts and Reels.",
};

injectStyle("project-templates-style", `
.tpl-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; margin: 8px 0 4px; }
.tpl-card {
  text-align: left; display: flex; flex-direction: column; gap: 4px; padding: 10px 12px;
  height: auto; min-height: 64px; align-items: flex-start; justify-content: flex-start; white-space: normal;
  border-radius: var(--radius); border: 1px solid var(--line-strong); background: var(--surface);
  color: var(--text); cursor: pointer; font: inherit;
}
.tpl-card:hover { background: var(--surface-hover); }
.tpl-card.selected { border-color: var(--accent); background: var(--accent-soft); }
.tpl-card strong { font-size: 13.5px; text-transform: capitalize; }
.tpl-card span { color: var(--muted); font-size: 12px; }
.tpl-name { display: grid; grid-template-columns: 90px 1fr; align-items: center; gap: 8px; margin-top: 10px; }
.tpl-name input {
  padding: 6px 8px; border-radius: 6px; border: 1px solid var(--line-strong);
  background: #0b1018; color: var(--text); font-size: 13px;
}
.tpl-code { max-height: 180px; overflow: auto; margin: 8px 0 0; padding: 8px; border-radius: 6px; background: #0b1018; font: 11.5px/1.45 ui-monospace, monospace; white-space: pre; color: #cbd5e1; }
`);

/** datacut.project's templates: { names, scenes: { name: source }, brandCss } */
export async function loadTemplates(runPython) {
  const raw = await runPython(
    "import json as _json\nfrom datacut import project as _project\n"
    + "_json.dumps({'names': list(_project.TEMPLATES), 'scenes': _project.SCENES, 'brandCss': _project.BRAND_CSS})"
  );
  return JSON.parse(String(raw));
}

/**
 * The files of a project made from `template`: { files: { path: text }, activeFile, scene }.
 * `brandData` is the brand kit's dict (datacut new's brand.yml by default).
 */
export function templateFiles(templates, template, title, brandData) {
  const safeTitle = String(title).replace(/"/g, "'").replace(/\\/g, "/");
  const scene = templates.scenes[template].replace(/\{title\}/g, safeTitle);
  const data = { ...brandData, css: "brand.css" };
  return {
    files: {
      "main.py": withBrandImport(scene),
      [BRAND_FILE]: brandPySource(data),
      "brand.css": templates.brandCss,
    },
    activeFile: "main.py",
    scene: (/^class\s+(\w+)\s*\(/m.exec(scene) || [])[1] || null,
  };
}

/**
 * Wires the picker to a button.
 *   button                    opens the picker
 *   runPython(code)           async: Python in Pyodide
 *   createProject(name, files, { activeFile, scene })   async: a new project with these files
 *   setAspect(key)            sets the preview's aspect ratio, "9:16" for shorts
 */
export function createTemplatePicker({ button, runPython, createProject, setAspect = () => {}, setStatus = () => {}, showToast = () => {} }) {
  async function open() {
    let templates;
    try {
      templates = await loadTemplates(runPython);
    } catch (error) {
      setStatus(/loading|not defined|pyodide/i.test(String(error?.message || error))
        ? "Python is still loading; the templates are ready once it has."
        : "Could not read the templates: " + (error?.message || error));
      return;
    }
    let selected = templates.names[0];
    const grid = el("div", { class: "tpl-grid" });
    const code = el("pre", { class: "tpl-code" });
    const cards = templates.names.map(name => {
      const card = el("button", { type: "button", class: "tpl-card" }, el("strong", { text: name }), el("span", { text: DESCRIPTIONS[name] || "" }));
      card.addEventListener("click", () => select(name));
      card.addEventListener("dblclick", () => dialog.element.querySelector(".dc-dialog-footer .primary")?.click());
      grid.append(card);
      return [name, card];
    });
    const nameInput = el("input", { type: "text", value: "My Video", spellcheck: false });
    function select(name) {
      selected = name;
      for (const [n, card] of cards) card.classList.toggle("selected", n === name);
      code.textContent = templates.scenes[name].replace(/\{title\}/g, nameInput.value || "My Video");
    }
    nameInput.addEventListener("input", () => select(selected));
    const dialog = openDialog({
      title: "New project from a template",
      width: 620,
      body: [
        el("p", { class: "dc-note", text: "The templates of datacut new: a scene to start from, and a brand kit (brand.py, brand.css) that the Brand kit panel edits." }),
        grid,
        el("label", { class: "tpl-name" }, el("span", { text: "Project name" }), nameInput),
        code,
      ],
      actions: [
        { label: "Cancel" },
        {
          label: "Create project",
          primary: true,
          onClick: async () => {
            const title = nameInput.value.trim() || "My Video";
            try {
              const brand = await defaultBrandData({ runPython, title });
              const made = templateFiles(templates, selected, title, brand);
              await createProject(title, made.files, { activeFile: made.activeFile, scene: made.scene });
              if (selected === "shorts") setAspect("9:16");
              showToast(`Project “${title}” created from the ${selected} template.`);
            } catch (error) {
              console.error("[templates]", error);
              setStatus("Could not create the project: " + (error?.message || error));
              return false;
            }
          },
        },
      ],
    });
    select(selected);
    nameInput.focus();
    nameInput.select();
  }
  button?.addEventListener("click", () => open());
  return { open };
}
