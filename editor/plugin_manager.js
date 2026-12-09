// DataCut Plugin System: browser-native plugins that can bundle Pyodide Python packages,
// custom Mobjects/Animations (automatically exposed in Visual Mode's Shelf & Monaco),
// and custom editor UI (sidebar panels, inspector widgets, file previewers, example scenes).

import { injectStyle, el, showBanner } from "./editor_dialog.js";

const ENABLED_PLUGINS_KEY = "datacut.plugins.enabled.v1";
const CUSTOM_PLUGINS_KEY = "datacut.plugins.custom.v1";

const PLUGIN_ICON = `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M19.439 7.85c-.049.322.059.648.289.878l1.568 1.568c.47.47.706 1.087.706 1.704s-.235 1.233-.706 1.704l-1.611 1.611a.98.98 0 0 1-.837.276c-.47-.07-.802-.48-.968-.925a2.501 2.501 0 1 0-3.214 3.214c.446.166.855.497.925.968a.979.979 0 0 1-.276.837l-1.61 1.61a2.404 2.404 0 0 1-1.705.707 2.402 2.402 0 0 1-1.704-.706l-1.568-1.568a1.026 1.026 0 0 0-.877-.29c-.493.074-.84.504-1.02.968a2.5 2.5 0 1 1-3.237-3.237c.464-.18.894-.527.967-1.02a1.026 1.026 0 0 0-.289-.877l-1.568-1.568A2.402 2.402 0 0 1 1.998 12c0-.617.236-1.234.706-1.704L4.23 8.77c.24-.24.581-.353.917-.303.515.077.877.528 1.073 1.01a2.5 2.5 0 1 0 3.259-3.259c-.482-.196-.933-.558-1.01-1.073-.05-.336.062-.676.303-.917l1.525-1.525A2.402 2.402 0 0 1 12 1.998c.617 0 1.234.236 1.704.706l1.568 1.568c.23.23.556.338.877.29.493-.074.84-.504 1.02-.968a2.5 2.5 0 1 1 3.237 3.237c-.464.18-.894.527-.967 1.02Z"/></svg>`;

const CLOSE_ICON = `<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"><line x1="4" y1="4" x2="12" y2="12"/><line x1="12" y1="4" x2="4" y2="12"/></svg>`;

const STYLE = `
#plugins-panel { display: none; flex-direction: column; min-height: 0; }
#plugins-panel.open { display: flex; }
.plg-tabs { display: flex; gap: 4px; padding: 0 10px 8px; border-bottom: 1px solid var(--line, #22304a); }
.plg-tab { flex: 1; padding: 5px 8px; border-radius: 6px; border: 1px solid var(--line, #22304a); background: transparent; color: var(--muted, #94a3b8); font: 600 11px Inter, system-ui, sans-serif; cursor: pointer; }
.plg-tab.active { background: rgba(82, 139, 255, 0.16); color: #dbeafe; border-color: rgba(82, 139, 255, 0.45); }
.plg-body { flex: 1; overflow-y: auto; padding: 10px; display: flex; flex-direction: column; gap: 8px; min-height: 0; }
.plg-card { flex-shrink: 0; border: 1px solid var(--line, #22304a); border-radius: 8px; background: var(--surface, rgba(15, 23, 42, 0.72)); padding: 10px; display: flex; flex-direction: column; gap: 6px; }
.plg-card.enabled { border-color: rgba(52, 211, 153, 0.45); background: rgba(16, 185, 129, 0.06); }
.plg-head { display: flex; align-items: flex-start; gap: 8px; }
.plg-icon { width: 28px; height: 28px; border-radius: 7px; display: flex; align-items: center; justify-content: center; background: rgba(82, 139, 255, 0.15); color: #93c5fd; flex-shrink: 0; }
.plg-icon svg { width: 16px; height: 16px; display: block; }
.plg-meta { flex: 1; min-width: 0; }
.plg-title-row { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; }
.plg-name { font: 700 12.5px Inter, system-ui, sans-serif; color: var(--text, #f1f5f9); }
.plg-badge { font: 600 9.5px ui-monospace, monospace; padding: 1px 5px; border-radius: 999px; background: rgba(82, 139, 255, 0.2); color: #93c5fd; }
.plg-badge.official { background: rgba(52, 211, 153, 0.18); color: #6ee7b7; }
.plg-badge.custom { background: rgba(251, 191, 36, 0.18); color: #fde68a; }
.plg-desc { font: 400 11.5px/1.45 Inter, system-ui, sans-serif; color: var(--muted, #94a3b8); }
.plg-pkgs { display: flex; flex-wrap: wrap; gap: 4px; }
.plg-pkg { font: 500 10px ui-monospace, monospace; padding: 1px 6px; border-radius: 4px; background: rgba(148, 163, 184, 0.12); color: #cbd5e1; }
.plg-actions { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-top: 2px; }
.plg-btn { padding: 4px 10px; border-radius: 6px; border: 1px solid var(--line, #2b3954); background: rgba(30, 41, 59, 0.8); color: var(--text, #e2e8f0); font: 600 11px Inter, system-ui, sans-serif; cursor: pointer; }
.plg-btn:hover { background: rgba(51, 65, 85, 0.9); }
.plg-btn.primary { background: #3b82f6; border-color: #60a5fa; color: #fff; }
.plg-btn.primary:hover { background: #2563eb; }
.plg-btn.danger { background: rgba(239, 68, 68, 0.14); border-color: rgba(239, 68, 68, 0.4); color: #fca5a5; }
.plg-btn:disabled { opacity: 0.55; cursor: wait; }
.plg-status { font: 500 10.5px Inter, system-ui, sans-serif; color: #93c5fd; }
.plg-status.err { color: #fca5a5; }
.plg-custom-box { border: 1px dashed var(--line, #334155); border-radius: 8px; padding: 10px; display: flex; flex-direction: column; gap: 8px; background: rgba(15, 23, 42, 0.4); }
.plg-custom-box input, .plg-custom-box textarea { width: 100%; box-sizing: border-box; background: rgba(2, 6, 23, 0.7); border: 1px solid var(--line, #334155); border-radius: 6px; color: var(--text, #f1f5f9); padding: 6px 8px; font: 11.5px ui-monospace, monospace; }
.plg-search { margin: 8px 10px 4px; padding: 6px 8px; border-radius: 6px; border: 1px solid var(--line, #2b3954); background: rgba(2, 6, 23, 0.65); color: var(--text, #f1f5f9); font: 12px Inter, system-ui, sans-serif; box-sizing: border-box; width: calc(100% - 20px); }
.plg-sidebar-view { display: none; flex-direction: column; min-height: 0; flex: 1; }
.plg-sidebar-view.open { display: flex; }
.plg-sidebar-body { flex: 1; overflow-y: auto; overflow-x: hidden; padding: 10px; display: flex; flex-direction: column; gap: 8px; min-height: 0; align-items: stretch; }
.plg-sidebar-body > * { flex-shrink: 0; }
.adc-bar { display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
.adc-grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 6px; }
.adc-grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 6px; }
.adc-field { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
.adc-field-label { font: 600 10px Inter, system-ui, sans-serif; color: var(--muted, #94a3b8); letter-spacing: 0.02em; }
.adc-select, .adc-input { width: 100%; height: 32px; box-sizing: border-box; flex: 0 0 auto; padding: 5px 8px; border-radius: 6px; border: 1px solid var(--line, #2b3954); background: rgba(2, 6, 23, 0.78); color: var(--text, #f1f5f9); font: 12px Inter, system-ui, sans-serif; outline: none; transition: border-color 0.15s ease; }
.adc-select:focus, .adc-input:focus { border-color: #60a5fa; }
.adc-select option { background: #0f172a; color: #f1f5f9; }
.adc-bar > .adc-select, .adc-bar > .adc-input { flex: 1 1 0; width: auto; min-width: 0; }
.adc-actions { display: flex; flex-wrap: wrap; gap: 6px; }
.adc-btn { flex: 0 0 auto; padding: 6px 10px; border-radius: 6px; border: 1px solid var(--line, #2b3954); background: rgba(30, 41, 59, 0.85); color: #e2e8f0; font: 600 11.5px Inter, system-ui, sans-serif; cursor: pointer; text-align: center; transition: background 0.15s ease, border-color 0.15s ease; }
.adc-btn:hover { background: rgba(51, 65, 85, 0.95); border-color: #475569; }
.adc-btn.primary { background: #0d9488; border-color: #14b8a6; color: #fff; }
.adc-btn.primary:hover { background: #0f766e; }
.adc-btn.full { width: 100%; }
.adc-section-h { font: 700 10px Inter, system-ui, sans-serif; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted, #94a3b8); margin-top: 6px; padding-top: 6px; border-top: 1px solid rgba(51, 65, 85, 0.45); }
.adc-section-h:first-child { margin-top: 0; padding-top: 0; border-top: none; }
.adc-output { border: 1px solid var(--line, #22304a); border-radius: 7px; background: rgba(6, 10, 20, 0.82); padding: 8px 10px; font: 12px/1.45 ui-monospace, monospace; color: #5eead4; min-height: 36px; overflow-wrap: anywhere; white-space: pre-wrap; }
`;

function loadJsonStorage(key, fallback) {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : fallback;
  } catch (_) {
    return fallback;
  }
}

function saveJsonStorage(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch (_) {}
}

export function createPluginManager(deps) {
  injectStyle("datacut-plugins-style", STYLE);

  const {
    activityBar,
    sidebar,
    sidebarMap,
    onToggleSidebar,
    onCloseSidebar,
    getPyodide,
    runPython,
    refreshCompletions,
    onCatalogChanged,
    insertCode,
    setSceneCode,
    listFiles,
    readFileText,
    writeFileText,
    applyVisualOp,
    setStatus = () => {},
    showToast = () => {},
    officialPlugins = [],
  } = deps;

  // Global registry of plugin-defined custom Visual Inspector parameter widgets (Widget("<kind>"))
  const paramWidgets = (window.__datacutParamWidgets = window.__datacutParamWidgets || new Map());

  // Registered plugin definitions by id
  const registry = new Map();
  // Active runtime state by id: { panels: [{panelId, buttonId, panelEl, btnEl}], inspectorWidgets: [], cleanups: [] }
  const activeState = new Map();
  // Loading status per plugin id
  const loadingMsg = new Map();
  const errorMsg = new Map();

  let enabledIds = new Set(loadJsonStorage(ENABLED_PLUGINS_KEY, []));
  let customDefs = loadJsonStorage(CUSTOM_PLUGINS_KEY, []);
  let activeTab = "official"; // "official" | "installed" | "custom"
  let searchQuery = "";

  for (const def of officialPlugins) {
    registry.set(def.id, { ...def, official: true });
  }
  for (const cdef of customDefs) {
    if (cdef && cdef.id && !registry.has(cdef.id)) {
      const hydrated = {
        ...cdef,
        official: false,
        custom: true,
        setup: cdef.uiCode ? (api) => runCustomUiCode(hydrated, api) : undefined,
      };
      registry.set(cdef.id, hydrated);
    }
  }

  // ---- Activity Bar Button & Plugins Manager Panel ----
  const button = el("button", {
    id: "plugins-toggle",
    class: "activity-btn",
    title: "Plugins",
    type: "button",
    "aria-label": "Plugins",
  });
  button.innerHTML = PLUGIN_ICON;
  activityBar.append(button);

  const closeBtn = el("button", {
    id: "plugins-close",
    class: "icon-only ghost",
    title: "Collapse sidebar",
    type: "button",
    "aria-label": "Close plugins panel",
  });
  closeBtn.innerHTML = CLOSE_ICON;

  const searchInput = el("input", {
    id: "plugins-search",
    class: "plg-search",
    type: "search",
    placeholder: "Search plugins, packages, mobjects…",
    "aria-label": "Search plugins",
  });
  searchInput.addEventListener("input", () => {
    searchQuery = searchInput.value.trim().toLowerCase();
    render();
  });

  const tabsEl = el("div", { class: "plg-tabs" });
  const bodyEl = el("div", { class: "plg-body" });

  const panel = el(
    "div",
    { id: "plugins-panel", class: "sidebar-view", "aria-label": "Plugins" },
    el("div", { class: "sidebar-header" }, el("div", { class: "sidebar-title", text: "Plugins" }), closeBtn),
    el("div", { class: "panel-description", text: "Extend DataCut with browser-native Python packages (Pyodide), custom Mobjects, and interactive UI panels." }),
    searchInput,
    tabsEl,
    bodyEl,
  );
  sidebar.append(panel);

  if (sidebarMap) sidebarMap["plugins-panel"] = "plugins-toggle";
  button.addEventListener("click", () => {
    if (onToggleSidebar("plugins-panel")) render();
  });
  closeBtn.addEventListener("click", () => onCloseSidebar());

  // ---- Pyodide Bridge ----
  const PLUGIN_PY_DIR = "/assets/_datacut_plugins";

  async function installPluginPackages(pkgs, onProgress) {
    if (!pkgs || !pkgs.length) return;
    const py = getPyodide();
    if (!py) throw new Error("Python runtime (Pyodide) is still loading.");
    for (const entry of pkgs) {
      const pkg = typeof entry === "string" ? entry : entry.name;
      const noDeps = typeof entry === "object" && Boolean(entry.noDeps);
      onProgress?.(`Loading ${pkg}…`);
      // Try Pyodide built-in package first (fast prebuilt WASM), then micropip fallback
      let loaded = false;
      try {
        await py.loadPackage([pkg]);
        loaded = true;
      } catch (_) {}
      if (!loaded) {
        await runPython(`import micropip\nawait micropip.install(${JSON.stringify(pkg)}, deps=${noDeps ? "False" : "True"})`);
      }
    }
  }

  async function writePluginPythonModule(def) {
    if (!def.pythonModule || !def.pythonModule.name || !def.pythonModule.code) return;
    const py = getPyodide();
    if (!py) return;
    const modName = def.pythonModule.name.replace(/[^a-zA-Z0-9_]/g, "_");
    const filePath = `${PLUGIN_PY_DIR}/${modName}.py`;
    await runPython(`
import os, sys, importlib
os.makedirs(${JSON.stringify(PLUGIN_PY_DIR)}, exist_ok=True)
if ${JSON.stringify(PLUGIN_PY_DIR)} not in sys.path:
    sys.path.insert(0, ${JSON.stringify(PLUGIN_PY_DIR)})
with open(${JSON.stringify(filePath)}, "w", encoding="utf-8") as _f:
    _f.write(${JSON.stringify(def.pythonModule.code)})
sys.modules.pop(${JSON.stringify(modName)}, None)
importlib.invalidate_caches()
`);
  }

  // ---- Scoped Plugin API ----
  function createScopedApi(pluginId, state) {
    return {
      pluginId,
      getPyodide,
      runPython,
      insertCode: (code) => insertCode?.(code),
      setSceneCode: (code, opts) => setSceneCode?.(code, opts),
      listFiles: () => listFiles?.() || [],
      readFileText: (path) => readFileText?.(path) ?? null,
      writeFileText: (path, text) => writeFileText?.(path, text),
      applyVisualOp: (op) => applyVisualOp?.(op),
      setStatus,
      showToast,
      openSidebarPanel: (panelId) => onToggleSidebar?.(panelId),
      registerParamWidget(kind, mountFn) {
        if (!kind || typeof mountFn !== "function") return;
        paramWidgets.set(String(kind), mountFn);
        state.paramWidgetKinds.push(String(kind));
      },
      registerSidebarPanel({ id, title, icon, description = "", mount, onOpen }) {
        const panelId = `plugin-panel-${pluginId}-${id}`;
        const buttonId = `plugin-toggle-${pluginId}-${id}`;
        // Remove any stale DOM from previous activation
        document.getElementById(panelId)?.remove();
        document.getElementById(buttonId)?.remove();

        const btn = el("button", {
          id: buttonId,
          class: "activity-btn",
          title,
          type: "button",
          "aria-label": title,
        });
        btn.innerHTML = icon || PLUGIN_ICON;
        activityBar.append(btn);

        const pClose = el("button", {
          class: "icon-only ghost",
          title: "Collapse sidebar",
          type: "button",
          "aria-label": `Close ${title}`,
        });
        pClose.innerHTML = CLOSE_ICON;
        pClose.addEventListener("click", () => onCloseSidebar());

        const pBody = el("div", { class: "plg-sidebar-body" });
        const pEl = el(
          "div",
          { id: panelId, class: "sidebar-view plg-sidebar-view", "aria-label": title },
          el("div", { class: "sidebar-header" }, el("div", { class: "sidebar-title", text: title }), pClose),
          description ? el("div", { class: "panel-description", text: description }) : "",
          pBody,
        );
        sidebar.append(pEl);

        if (sidebarMap) sidebarMap[panelId] = buttonId;
        btn.addEventListener("click", () => {
          if (onToggleSidebar(panelId)) {
            onOpen?.(pBody);
          }
        });

        const cleanup = mount?.(pBody);
        if (typeof cleanup === "function") state.cleanups.push(cleanup);
        state.panels.push({ panelId, buttonId, panelEl: pEl, btnEl: btn, title });
        return { panelId, buttonId, bodyEl: pBody };
      },
      registerInspectorWidget(widget) {
        state.inspectorWidgets.push({ pluginId, ...widget });
      },
    };
  }

  // ---- Enable / Disable ----
  async function enable(pluginId, { silent = false } = {}) {
    const def = registry.get(pluginId);
    if (!def) throw new Error(`Unknown plugin: ${pluginId}`);
    if (activeState.has(pluginId)) return true;

    errorMsg.delete(pluginId);
    loadingMsg.set(pluginId, "Installing packages…");
    render();

    try {
      await installPluginPackages(def.pythonPackages || [], (msg) => {
        loadingMsg.set(pluginId, msg);
        setStatus(`[${def.name}] ${msg}`);
        render();
      });

      loadingMsg.set(pluginId, "Registering Python module…");
      render();
      await writePluginPythonModule(def);

      const state = { panels: [], inspectorWidgets: [], paramWidgetKinds: [], cleanups: [] };
      const api = createScopedApi(pluginId, state);
      if (typeof def.setup === "function") {
        await def.setup(api);
      }
      activeState.set(pluginId, state);
      enabledIds.add(pluginId);
      saveJsonStorage(ENABLED_PLUGINS_KEY, [...enabledIds]);

      loadingMsg.delete(pluginId);
      emitCatalog();
      refreshMissingPluginsBanner();
      refreshCompletions?.().catch(() => {});
      if (!silent) {
        showToast(`Plugin “${def.name}” enabled!`, 2600);
        setStatus(`Plugin “${def.name}” ready.`);
      }
      render();
      return true;
    } catch (err) {
      loadingMsg.delete(pluginId);
      errorMsg.set(pluginId, String(err?.message || err));
      setStatus(`Plugin “${def.name}” failed: ${err?.message || err}`);
      render();
      return false;
    }
  }

  function disable(pluginId) {
    const def = registry.get(pluginId);
    const state = activeState.get(pluginId);
    if (state) {
      for (const kind of state.paramWidgetKinds || []) {
      paramWidgets.delete(kind);
    }
    for (const fn of state.cleanups) {
        try { fn(); } catch (_) {}
      }
      for (const p of state.panels) {
        if (p.panelEl.classList.contains("open")) onCloseSidebar();
        p.panelEl.remove();
        p.btnEl.remove();
        if (sidebarMap) delete sidebarMap[p.panelId];
      }
      activeState.delete(pluginId);
    }
    enabledIds.delete(pluginId);
    saveJsonStorage(ENABLED_PLUGINS_KEY, [...enabledIds]);
    emitCatalog();
    if (def) showToast(`Plugin “${def.name}” disabled.`, 2200);
    render();
  }

  function getPluginCatalog() {
    const mobjects = [];
    const animations = [];
    const vfx = [];
    const updaters = [];
    const inspectorWidgets = [];
    for (const [id, state] of activeState.entries()) {
      const def = registry.get(id);
      if (!def) continue;
      for (const m of def.mobjects || []) {
        mobjects.push({
          ...m,
          plugin_id: id,
          plugin_name: def.name,
          import_from: m.import_from || def.pythonModule?.name || null,
          is_custom: true,
        });
      }
      for (const a of def.animations || []) {
        animations.push({
          ...a,
          plugin_id: id,
          plugin_name: def.name,
          import_from: a.import_from || def.pythonModule?.name || null,
          is_custom: true,
        });
      }
      for (const v of def.vfx || []) {
        vfx.push({
          ...v,
          plugin_id: id,
          plugin_name: def.name,
          import_from: v.import_from || def.pythonModule?.name || null,
          is_custom: true,
        });
      }
      for (const u of def.updaters || []) {
        updaters.push({
          ...u,
          plugin_id: id,
          plugin_name: def.name,
        });
      }
      inspectorWidgets.push(...state.inspectorWidgets);
    }
    return { mobjects, animations, vfx, updaters, inspectorWidgets };
  }

  function emitCatalog() {
    onCatalogChanged?.(getPluginCatalog());
  }

  // ---- Custom / Unofficial Community Plugin Loader ----
  function resolveManifestBase(url) {
    try {
      return new URL(".", url).href;
    } catch (_) {
      return null;
    }
  }

  async function resolveGitHubManifestUrl(input) {
    const trimmed = String(input || "").trim();
    // Match `owner/repo` or `owner/repo@branch`
    const shortMatch = /^([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)(?:@([A-Za-z0-9_./-]+))?$/.exec(trimmed);
    if (shortMatch) {
      const [, owner, repo, branch] = shortMatch;
      const branches = branch ? [branch] : ["main", "master"];
      for (const br of branches) {
        const candidate = `https://raw.githubusercontent.com/${owner}/${repo}/${br}/datacut-plugin.json`;
        try {
          const r = await fetch(candidate, { cache: "no-store" });
          if (r.ok) return { url: candidate, manifest: await r.json(), sourceLabel: `GitHub: ${owner}/${repo}@${br}` };
        } catch (_) {}
      }
      throw new Error(`Could not find datacut-plugin.json in GitHub repo ${owner}/${repo}.`);
    }
    // Match https://github.com/owner/repo(/tree/branch)?
    const ghUrlMatch = /^https?:\/\/github\.com\/([A-Za-z0-9_.-]+)\/([A-Za-z0-9_.-]+)(?:\/tree\/([^/?#]+))?/i.exec(trimmed);
    if (ghUrlMatch) {
      const [, owner, repo, branch] = ghUrlMatch;
      return resolveGitHubManifestUrl(`${owner}/${repo}${branch ? "@" + branch : ""}`);
    }
    // Direct URL to datacut-plugin.json
    const res = await fetch(trimmed, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${trimmed}`);
    const manifest = await res.json();
    return { url: trimmed, manifest, sourceLabel: new URL(trimmed).hostname };
  }

  async function hydrateExternalPlugin(manifest, baseUrl, sourceLabel, manifestUrl = null) {
    const hydrated = {
      ...manifest,
      sourceUrl: baseUrl || null,
      manifestUrl: manifestUrl || manifest.manifestUrl || null,
      sourceLabel: sourceLabel || "Custom JSON",
    };
    // Resolve external python_entry (.py file) relative to manifest URL
    if (!hydrated.pythonModule && hydrated.python_entry && baseUrl) {
      const pyUrl = new URL(hydrated.python_entry, baseUrl).href;
      const pyRes = await fetch(pyUrl, { cache: "no-store" });
      if (!pyRes.ok) throw new Error(`Could not fetch python_entry (${pyRes.status}): ${pyUrl}`);
      const code = await pyRes.text();
      const modName = (hydrated.python_module_name || hydrated.id || "community_plugin").replace(/[^a-zA-Z0-9_]/g, "_");
      hydrated.pythonModule = { name: modName, code };
    }
    // Resolve external ui_entry (.js ES module) relative to manifest URL
    if (!hydrated.uiCode && hydrated.ui_entry && baseUrl) {
      const uiUrl = new URL(hydrated.ui_entry, baseUrl).href;
      const uiRes = await fetch(uiUrl, { cache: "no-store" });
      if (!uiRes.ok) throw new Error(`Could not fetch ui_entry (${uiRes.status}): ${uiUrl}`);
      hydrated.uiCode = await uiRes.text();
    }
    // Resolve relative WASM wheel URLs into python_packages so micropip installs them
    if (Array.isArray(hydrated.wheels) && hydrated.wheels.length && baseUrl) {
      const resolvedWheels = hydrated.wheels.map(w => new URL(w, baseUrl).href);
      hydrated.pythonPackages = [...(hydrated.python_packages || hydrated.pythonPackages || []), ...resolvedWheels];
    }
    return hydrated;
  }

  async function runCustomUiCode(def, api) {
    if (!def.uiCode) return;
    const blob = new Blob([def.uiCode], { type: "text/javascript" });
    const url = URL.createObjectURL(blob);
    try {
      const mod = await import(url);
      const setupFn = mod.setup || mod.default;
      if (typeof setupFn === "function") {
        await setupFn(api);
      }
    } finally {
      URL.revokeObjectURL(url);
    }
  }

  function registerCustomManifest(raw) {
    if (!raw || typeof raw !== "object") throw new Error("Manifest must be a JSON object.");
    const id = String(raw.id || "").trim().toLowerCase().replace(/[^a-z0-9_-]/g, "-");
    const name = String(raw.name || "").trim();
    if (!id || !name) throw new Error("Manifest requires 'id' and 'name'.");
    const def = {
      id,
      name,
      version: String(raw.version || "0.1.0"),
      author: String(raw.author || "Community"),
      official: false,
      custom: true,
      icon: raw.icon || PLUGIN_ICON,
      category: raw.category || "Community",
      sourceLabel: raw.sourceLabel || "Community",
      sourceUrl: raw.sourceUrl || null,
      manifestUrl: raw.manifestUrl || null,
      description: String(raw.description || "Community DataCut plugin."),
      pythonPackages: Array.isArray(raw.python_packages || raw.pythonPackages) ? (raw.python_packages || raw.pythonPackages) : [],
      pythonModule: raw.pythonModule || (raw.python_module ? { name: raw.python_module.name, code: raw.python_module.code } : null),
      uiCode: raw.uiCode || raw.ui_code || null,
      mobjects: Array.isArray(raw.mobjects) ? raw.mobjects : [],
      animations: Array.isArray(raw.animations) ? raw.animations : [],
      vfx: Array.isArray(raw.vfx) ? raw.vfx : [],
      updaters: Array.isArray(raw.updaters) ? raw.updaters : [],
      exampleScene: raw.exampleScene || raw.example_scene || null,
      setup: raw.uiCode || raw.ui_code ? (api) => runCustomUiCode(def, api) : undefined,
    };
    registry.set(id, def);
    // Persist serializable form (without setup function)
    const { setup: _ignoreSetup, ...serializable } = def;
    customDefs = customDefs.filter(d => d.id !== id).concat([serializable]);
    saveJsonStorage(CUSTOM_PLUGINS_KEY, customDefs);
    render();
    return def;
  }

  function removeCustomPlugin(id) {
    disable(id);
    registry.delete(id);
    customDefs = customDefs.filter(d => d.id !== id);
    saveJsonStorage(CUSTOM_PLUGINS_KEY, customDefs);
    render();
  }

  // ---- Restore Enabled Plugins After Pyodide Boots ----
  async function restoreEnabled() {
    const toRestore = [...enabledIds].filter(id => registry.has(id));
    for (const id of toRestore) {
      await enable(id, { silent: true });
    }
  }

  // ---- Render Panel ----
  function renderCard(def) {
    const isEnabled = activeState.has(def.id);
    const loading = loadingMsg.get(def.id);
    const err = errorMsg.get(def.id);
    const state = activeState.get(def.id);

    const card = el("div", { class: `plg-card${isEnabled ? " enabled" : ""}`, "data-plugin-id": def.id });
    const iconBox = el("div", { class: "plg-icon" });
    const rawIcon = String(def.icon || "").trim();
    if (rawIcon.startsWith("<svg")) {
      iconBox.innerHTML = rawIcon;
    } else {
      iconBox.innerHTML = PLUGIN_ICON;
    }
    const head = el(
      "div",
      { class: "plg-head" },
      iconBox,
      el(
        "div",
        { class: "plg-meta" },
        el(
          "div",
          { class: "plg-title-row" },
          el("span", { class: "plg-name", text: def.name }),
          el("span", { class: `plg-badge ${def.official ? "official" : "custom"}`, text: def.official ? "Official" : "Community" }),
          el("span", { class: "plg-badge", text: `v${def.version || "0.1.0"}` }),
          !def.official && def.sourceLabel && def.sourceLabel !== "Community" ? el("span", { class: "plg-badge", text: def.sourceLabel }) : "",
        ),
        el("div", { class: "plg-desc", text: def.description || "" }),
      ),
    );
    card.append(head);

    const pkgs = def.pythonPackages || [];
    if (pkgs.length) {
      const pkgRow = el("div", { class: "plg-pkgs" });
      for (const p of pkgs) pkgRow.append(el("span", { class: "plg-pkg", text: typeof p === "string" ? p : p.name }));
      if ((def.mobjects || []).length) {
        pkgRow.append(el("span", { class: "plg-pkg", text: `${def.mobjects.length} mobjects` }));
      }
      card.append(pkgRow);
    }

    if (loading) card.append(el("div", { class: "plg-status", text: loading }));
    if (err) card.append(el("div", { class: "plg-status err", text: err }));

    const actions = el("div", { class: "plg-actions" });
    if (isEnabled) {
      const disBtn = el("button", { class: "plg-btn danger", type: "button", text: "Disable" });
      disBtn.addEventListener("click", () => disable(def.id));
      actions.append(disBtn);

      if (state?.panels?.length) {
        const openPanelBtn = el("button", {
          class: "plg-btn primary",
          type: "button",
          text: `Open ${state.panels[0].title}`,
        });
        openPanelBtn.addEventListener("click", () => onToggleSidebar(state.panels[0].panelId));
        actions.append(openPanelBtn);
      }
      if (def.exampleScene) {
        const exBtn = el("button", { class: "plg-btn", type: "button", text: "Load Demo" });
        exBtn.addEventListener("click", () => {
          setSceneCode?.(def.exampleScene, { run: true, title: `${def.name} Demo` });
        });
        actions.append(exBtn);
      }
    } else {
      const enBtn = el("button", {
        class: "plg-btn primary",
        type: "button",
        text: loading ? "Installing…" : "Enable",
        disabled: Boolean(loading),
      });
      enBtn.addEventListener("click", () => enable(def.id));
      actions.append(enBtn);
    }

    if (def.custom) {
      const rmBtn = el("button", { class: "plg-btn", type: "button", text: "Remove" });
      rmBtn.addEventListener("click", () => removeCustomPlugin(def.id));
      actions.append(rmBtn);
    }

    card.append(actions);
    return card;
  }

  function render() {
    tabsEl.replaceChildren();
    const installedCount = activeState.size;
    const tabs = [
      ["official", `Official (${officialPlugins.length})`],
      ["installed", `Active (${installedCount})`],
      ["custom", "Community"],
    ];
    for (const [id, label] of tabs) {
      const b = el("button", { class: `plg-tab${activeTab === id ? " active" : ""}`, type: "button", text: label });
      b.addEventListener("click", () => { activeTab = id; render(); });
      tabsEl.append(b);
    }

    bodyEl.replaceChildren();
    if (activeTab === "custom") {
      const urlIn = el("input", {
        type: "text",
        placeholder: "user/repo, GitHub URL, or https://…/datacut-plugin.json",
        "aria-label": "GitHub repo or plugin manifest URL",
      });
      const urlBtn = el("button", { class: "plg-btn primary", type: "button", text: "Install from GitHub / URL" });
      const fileIn = el("input", { type: "file", accept: ".json", style: "display:none", "aria-label": "Upload plugin manifest JSON" });
      const fileBtn = el("button", { class: "plg-btn", type: "button", text: "Upload .json File" });
      const tmplBtn = el("button", { class: "plg-btn", type: "button", text: "Fill Starter Template" });
      const jsonArea = el("textarea", {
        rows: "7",
        placeholder: '{"id":"my-plugin","name":"My Community Plugin","author":"@you","python_packages":["networkx"],"description":"..."}',
        "aria-label": "Plugin manifest JSON",
      });
      const jsonBtn = el("button", { class: "plg-btn primary", type: "button", text: "Install JSON Manifest" });
      const msg = el("div", { class: "plg-status" });

      urlBtn.addEventListener("click", async () => {
        const u = urlIn.value.trim();
        if (!u) return;
        try {
          msg.className = "plg-status";
          msg.textContent = "Resolving plugin manifest…";
          const { url, manifest, sourceLabel } = await resolveGitHubManifestUrl(u);
          msg.textContent = "Loading plugin assets…";
          const hydrated = await hydrateExternalPlugin(manifest, resolveManifestBase(url), sourceLabel, url);
          const def = registerCustomManifest(hydrated);
          msg.textContent = `Registered “${def.name}”. Enabling…`;
          await enable(def.id);
          activeTab = "installed";
          render();
        } catch (err) {
          msg.className = "plg-status err";
          msg.textContent = String(err?.message || err);
        }
      });

      fileBtn.addEventListener("click", () => fileIn.click());
      fileIn.addEventListener("change", async () => {
        const f = fileIn.files?.[0];
        if (!f) return;
        try {
          const text = await f.text();
          const manifest = JSON.parse(text);
          manifest.sourceLabel = `File: ${f.name}`;
          const def = registerCustomManifest(manifest);
          await enable(def.id);
          activeTab = "installed";
          render();
        } catch (err) {
          msg.className = "plg-status err";
          msg.textContent = String(err?.message || err);
        } finally {
          fileIn.value = "";
        }
      });

      tmplBtn.addEventListener("click", () => {
        jsonArea.value = JSON.stringify({
          id: "hello-community-plugin",
          name: "Hello Community Plugin",
          version: "0.1.0",
          author: "@community",
          icon: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>',
          description: "Example unofficial plugin with a custom Mobject and sidebar panel.",
          python_packages: [],
          python_module: {
            name: "hello_community",
            code: "from datacut import VGroup, RoundedRectangle, Text, WHITE\n\ndef CommunityBadge(label='Community Plugin', **kwargs):\n    mob = VGroup(**kwargs)\n    bg = RoundedRectangle(width=4.6, height=1.1, corner_radius=0.2, fill_color='#1E293B', fill_opacity=0.95, stroke_color='#FBBF24', stroke_width=2.5)\n    txt = Text(label, font_size=28, color=WHITE, weight='BOLD').move_to(bg)\n    mob.add(bg, txt)\n    return mob\n",
          },
          mobjects: [
            { name: "CommunityBadge", category: "Community", positional: ['"Hello Plugin!"'], defaults: {}, desc: "Custom badge from an unofficial plugin", is_vmobject: true },
          ],
          ui_code: "export function setup(api) { api.registerSidebarPanel({ id: 'hello', title: 'Community Hello', description: 'UI contributed by an unofficial user plugin!', mount(body) { const btn = document.createElement('button'); btn.className = 'plg-btn primary'; btn.textContent = '+ Insert CommunityBadge'; btn.onclick = () => api.insertCode('from hello_community import CommunityBadge\\nb = CommunityBadge(\"Made with Plugins!\")\\nself.play(FadeIn(b))'); body.append(btn); } }); }",
          example_scene: "from datacut import *\nfrom hello_community import CommunityBadge\n\nclass CommunityDemo(Scene):\n    def construct(self):\n        b = CommunityBadge('Community Plugin!')\n        self.play(FadeIn(b))\n        self.wait(1.2)\n",
        }, null, 2);
      });

      jsonBtn.addEventListener("click", async () => {
        try {
          const manifest = JSON.parse(jsonArea.value);
          const def = registerCustomManifest(manifest);
          await enable(def.id);
          activeTab = "installed";
          render();
        } catch (err) {
          msg.className = "plg-status err";
          msg.textContent = String(err?.message || err);
        }
      });

      bodyEl.append(
        el(
          "div",
          { class: "plg-custom-box" },
          el("div", { class: "plg-name", text: "Install Community / Unofficial Plugin" }),
          el("div", { class: "plg-desc", text: "Install plugins shared by other users via GitHub (owner/repo), direct manifest URL, .json upload, or pasted JSON. Unofficial plugins run in your browser." }),
          urlIn,
          el("div", { class: "plg-actions" }, urlBtn, fileBtn, fileIn),
          el("div", { class: "plg-actions" }, el("span", { class: "plg-desc", text: "Or paste a manifest JSON:" }), tmplBtn),
          jsonArea,
          jsonBtn,
          msg,
        ),
      );
      const customList = [...registry.values()].filter(d => d.custom);
      for (const d of customList) bodyEl.append(renderCard(d));
      return;
    }

    const list = [...registry.values()].filter(d => {
      if (activeTab === "official" && !d.official) return false;
      if (activeTab === "installed" && !activeState.has(d.id)) return false;
      if (!searchQuery) return true;
      const hay = `${d.name} ${d.description} ${(d.pythonPackages || []).map(p => typeof p === "string" ? p : p.name).join(" ")} ${(d.mobjects || []).map(m => m.name).join(" ")}`.toLowerCase();
      return hay.includes(searchQuery);
    });

    if (!list.length) {
      bodyEl.append(el("div", { class: "plg-desc", text: activeTab === "installed" ? "No plugins enabled yet. Enable Official plugins like ActualDataCut to get started." : "No matching plugins found." }));
      return;
    }
    for (const def of list) bodyEl.append(renderCard(def));
  }

  render();

  // ---- Project Plugin Manifest & Missing-Plugin Prompt ----
  let missingPluginsBanner = null;
  let missingPluginIds = [];

  function dismissMissingPluginsBanner() {
    if (missingPluginsBanner) {
      missingPluginsBanner.close();
      missingPluginsBanner = null;
    }
    missingPluginIds = [];
  }

  function refreshMissingPluginsBanner() {
    if (!missingPluginsBanner || !missingPluginIds.length) return;
    const stillMissing = missingPluginIds.filter(id => !activeState.has(id));
    if (!stillMissing.length) dismissMissingPluginsBanner();
  }

  function normalizePluginSpec(entry) {
    if (typeof entry === "string") {
      const id = entry.trim().toLowerCase().replace(/[^a-z0-9_-]/g, "-");
      if (!id) return null;
      const def = registry.get(id);
      const out = { id, name: def?.name || id };
      if (def?.manifestUrl) out.manifestUrl = def.manifestUrl;
      return out;
    }
    if (entry && typeof entry === "object" && entry.id) {
      const id = String(entry.id).trim().toLowerCase().replace(/[^a-z0-9_-]/g, "-");
      if (!id) return null;
      const def = registry.get(id);
      const out = { id, name: String(entry.name || def?.name || id) };
      const mUrl = entry.manifestUrl || def?.manifestUrl || null;
      if (mUrl && typeof mUrl === "string") out.manifestUrl = mUrl;
      return out;
    }
    return null;
  }

  function extractImportedModules(pyCode) {
    const mods = new Set();
    const lines = String(pyCode || "").split(/\r?\n/);
    for (const rawLine of lines) {
      const line = rawLine.replace(/#.*$/, "");
      const fromMatch = /^\s*from\s+([A-Za-z_][A-Za-z0-9_]*)(?:\.[A-Za-z0-9_]+)*\s+import\b/.exec(line);
      if (fromMatch) {
        mods.add(fromMatch[1]);
        continue;
      }
      const impMatch = /^\s*import\s+(.+)$/.exec(line);
      if (impMatch) {
        for (const part of impMatch[1].split(",")) {
          const m = /^\s*([A-Za-z_][A-Za-z0-9_]*)/.exec(part);
          if (m) mods.add(m[1]);
        }
      }
    }
    return mods;
  }

  function detectRequiredPlugins(pySources = [], declaredPlugins = []) {
    const byId = new Map();
    const addSpec = (raw) => {
      const spec = normalizePluginSpec(raw);
      if (!spec) return;
      const prev = byId.get(spec.id);
      if (!prev) {
        byId.set(spec.id, spec);
      } else {
        if (!prev.manifestUrl && spec.manifestUrl) prev.manifestUrl = spec.manifestUrl;
        if (prev.name === prev.id && spec.name !== spec.id) prev.name = spec.name;
      }
    };

    if (Array.isArray(declaredPlugins)) {
      for (const item of declaredPlugins) addSpec(item);
    }

    const modToDef = new Map();
    for (const def of registry.values()) {
      if (def.pythonModule?.name) {
        modToDef.set(def.pythonModule.name, def);
      }
    }

    const sources = Array.isArray(pySources)
      ? pySources
      : (pySources && typeof pySources === "object" ? Object.values(pySources) : []);
    for (const code of sources) {
      for (const modName of extractImportedModules(code)) {
        const def = modToDef.get(modName);
        if (def) addSpec(def.id);
      }
    }

    return [...byId.values()].map(spec => {
      const def = registry.get(spec.id);
      const out = { id: spec.id, name: def?.name || spec.name || spec.id };
      const mUrl = spec.manifestUrl || def?.manifestUrl || null;
      if (mUrl) out.manifestUrl = mUrl;
      return out;
    });
  }

  async function installFromUrl(urlInput) {
    const { url, manifest, sourceLabel } = await resolveGitHubManifestUrl(urlInput);
    const hydrated = await hydrateExternalPlugin(manifest, resolveManifestBase(url), sourceLabel, url);
    const def = registerCustomManifest(hydrated);
    await enable(def.id);
    return def;
  }

  function promptMissingPlugins(requiredPlugins, { onEnabled = null } = {}) {
    dismissMissingPluginsBanner();
    const normalized = (Array.isArray(requiredPlugins) ? requiredPlugins : [])
      .map(normalizePluginSpec)
      .filter(Boolean);
    const seen = new Set();
    const missing = [];
    for (const spec of normalized) {
      if (seen.has(spec.id) || activeState.has(spec.id)) continue;
      seen.add(spec.id);
      missing.push(spec);
    }
    if (!missing.length) return { missing: [], canAutoEnable: [], manualOnly: [] };

    const canAutoEnable = missing.filter(s => registry.has(s.id) || Boolean(s.manifestUrl));
    const manualOnly = missing.filter(s => !registry.has(s.id) && !s.manifestUrl);
    missingPluginIds = missing.map(s => s.id);

    const content = document.createElement("span");
    const names = missing.map(s => {
      const external = !registry.has(s.id) && s.manifestUrl;
      return external ? `${s.name} (community)` : s.name;
    });
    content.append(
      `This project uses ${missing.length === 1 ? "a plugin" : "plugins"} not currently enabled: `,
      el("strong", { text: names.join(", ") }),
      ".",
    );
    if (manualOnly.length) {
      content.append(
        " ",
        el("span", {
          class: "dc-note",
          text: `Not installed: ${manualOnly.map(s => s.name).join(", ")} (install in Plugins → Community).`,
        }),
      );
    }

    const actions = [];
    if (canAutoEnable.length) {
      const label = canAutoEnable.length === 1
        ? `Enable ${canAutoEnable[0].name}`
        : `Enable plugins (${canAutoEnable.length})`;
      actions.push({
        label,
        primary: true,
        onClick: async () => {
          const enabledNow = [];
          const failed = [];
          for (const spec of canAutoEnable) {
            try {
              if (registry.has(spec.id)) {
                const ok = await enable(spec.id);
                if (ok) enabledNow.push(spec.id);
                else failed.push(spec.name);
              } else if (spec.manifestUrl) {
                setStatus(`Installing plugin “${spec.name}”…`);
                const def = await installFromUrl(spec.manifestUrl);
                enabledNow.push(def.id);
              }
            } catch (err) {
              console.warn(`[plugins] Failed to enable ${spec.id}:`, err);
              failed.push(spec.name);
            }
          }
          if (enabledNow.length) {
            await onEnabled?.(enabledNow);
          }
          if (failed.length) {
            showToast(`Could not enable: ${failed.join(", ")}.`, 4200);
          }
          missingPluginsBanner = null;
          missingPluginIds = [];
        },
      });
    }
    if (manualOnly.length) {
      actions.push({
        label: "Open Plugins",
        onClick: () => {
          activeTab = "custom";
          render();
          onToggleSidebar("plugins-panel");
          missingPluginsBanner = null;
          missingPluginIds = [];
        },
      });
    }
    actions.push({
      label: "Dismiss",
      onClick: () => {
        missingPluginsBanner = null;
        missingPluginIds = [];
      },
    });

    missingPluginsBanner = showBanner({ content, actions });
    return { missing, canAutoEnable, manualOnly };
  }

  function getPluginPythonSources() {
    const out = {};
    for (const id of activeState.keys()) {
      const def = registry.get(id);
      if (def?.pythonModule?.name && typeof def.pythonModule.code === "string") {
        out[`${def.pythonModule.name}.py`] = def.pythonModule.code;
      }
    }
    return out;
  }

  return {
    panelId: "plugins-panel",
    buttonId: "plugins-toggle",
    enable,
    disable,
    restoreEnabled,
    getPluginCatalog,
    getPluginPythonSources,
    registerCustomManifest,
    detectRequiredPlugins,
    promptMissingPlugins,
    dismissMissingPluginsBanner,
    installFromUrl,
    isEnabled: (id) => activeState.has(id),
    listPlugins: () => [...registry.values()],
    render,
  };
}
