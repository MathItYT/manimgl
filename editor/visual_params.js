// Inspector cards built from datacut's own code for the Visual Mode right dock.
//
// Nothing here lists a class's parameters: datacut.utils.editor_signatures reads them from
// signatures and datacut.typing annotations (project classes included, read from their
// source), and this module turns each spec into a widget. Edits preview live on the canvas
// (the Python side swaps a rebuilt mobject in and keeps the original aside), apply as code,
// or revert to what was there. Text that does not compile is never shown: the preview fails
// and the canvas keeps the mobject as it was.

const PY_LIVE = "from datacut.scene.timeline import active_timeline\n_tl = active_timeline()\n";
const RESET = null; // a draft value meaning "back to the default": the keyword is dropped

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function pyStr(value) {
  return JSON.stringify(JSON.stringify(value));
}

// Python source of a string literal <-> its text
export function unquotePy(raw) {
  if (typeof raw !== "string") return "";
  let s = raw.trim();
  let isRaw = false;
  const pre = s.match(/^([rRbBuUfF]+)(?=['"])/);
  if (pre) {
    isRaw = /[rR]/.test(pre[1]);
    s = s.slice(pre[1].length);
  }
  for (const q of ['"""', "'''", '"', "'"]) {
    if (s.startsWith(q) && s.endsWith(q) && s.length >= q.length * 2) {
      let inner = s.slice(q.length, -q.length);
      if (!isRaw) {
        inner = inner.replace(/\\n/g, "\n").replace(/\\t/g, "\t").replace(/\\"/g, '"').replace(/\\'/g, "'").replace(/\\\\/g, "\\");
      }
      return inner;
    }
  }
  return null; // not a plain literal (a variable, an f-string...)
}

export function quotePy(text, preferRaw = false) {
  if (preferRaw && text.includes("\\") && !text.endsWith("\\") && !text.includes("\n")) {
    if (!text.includes('"')) return `r"${text}"`;
    if (!text.includes("'")) return `r'${text}'`;
  }
  if (text.includes("\n") && !text.includes('"""') && !text.endsWith('"')) {
    return (preferRaw && !text.endsWith("\\") ? 'r"""' : '"""') + text + '"""';
  }
  return JSON.stringify(text);
}

const NUM_RE = /^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$/;
const DEG_RE = /^([-+]?(?:\d+\.?\d*|\.\d+))\s*\*\s*(DEG|DEGREES)$/;

// Python source split at its top-level commas (or `sep`), past brackets and strings
function splitTopLevel(src, sep = ",") {
  const parts = [];
  let depth = 0, quote = null, start = 0;
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (quote) {
      if (ch === "\\") i++;
      else if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'") quote = ch;
    else if ("([{".includes(ch)) depth++;
    else if (")]}".includes(ch)) depth--;
    else if (ch === sep && depth === 0) {
      parts.push(src.slice(start, i));
      start = i + 1;
      if (sep === ":") break; // a key's colon: the rest is its value, lambdas and all
    }
  }
  parts.push(src.slice(start));
  return parts;
}

// Whether `open` at index 0 closes only at the very end: dict(...) and not dict(a) | b
function wrapsWhole(src, open) {
  let depth = 0, quote = null;
  for (let i = open; i < src.length; i++) {
    const ch = src[i];
    if (quote) {
      if (ch === "\\") i++;
      else if (ch === quote) quote = null;
      continue;
    }
    if (ch === '"' || ch === "'") quote = ch;
    else if ("([{".includes(ch)) depth++;
    else if (")]}".includes(ch) && --depth === 0) return i === src.length - 1;
  }
  return false;
}

// A config dict's entries {key: source} from dict(a=1) or {"a": 1}; null for anything else
export function parsePyDict(src) {
  const t = String(src ?? "").trim();
  if (!t) return {};
  let body, kwStyle;
  if (/^dict\s*\(/.test(t) && wrapsWhole(t, t.indexOf("("))) {
    body = t.slice(t.indexOf("(") + 1, -1);
    kwStyle = true;
  } else if (t.startsWith("{") && wrapsWhole(t, 0)) {
    body = t.slice(1, -1);
    kwStyle = false;
  } else return null;
  const out = {};
  for (const part of splitTopLevel(body)) {
    if (!part.trim()) continue;
    if (kwStyle) {
      const m = /^\s*([A-Za-z_]\w*)\s*=(?!=)\s*([\s\S]+)$/.exec(part);
      if (!m) return null;
      out[m[1]] = m[2].trim();
    } else {
      const kv = splitTopLevel(part, ":");
      if (kv.length < 2) return null;
      const key = unquotePy(kv[0].trim());
      if (key === null || !/^[A-Za-z_]\w*$/.test(key)) return null;
      out[key] = kv[1].trim();
    }
  }
  return out;
}

export function formatPyDict(entries) {
  return `dict(${Object.entries(entries).map(([k, v]) => `${k}=${v}`).join(", ")})`;
}

// A Python list/tuple/varargs literal -> array of element sources; null for variables/expressions
export function parsePySequence(src, container = "list") {
  const t = String(src ?? "").trim();
  if (!t || t === "None") return [];
  if (container === "varargs") {
    return splitTopLevel(t).map(s => s.trim()).filter(Boolean);
  }
  if ((t.startsWith("[") && wrapsWhole(t, 0)) || (t.startsWith("(") && wrapsWhole(t, 0))) {
    const body = t.slice(1, -1).trim();
    if (!body) return [];
    return splitTopLevel(body).map(s => s.trim()).filter(Boolean);
  }
  return null;
}

export function formatPySequence(items, container = "list") {
  const clean = (items || []).map(s => String(s ?? "").trim()).filter(Boolean);
  if (container === "varargs") return clean.join(", ");
  if (container === "tuple") return clean.length === 1 ? `(${clean[0]},)` : `(${clean.join(", ")})`;
  return `[${clean.join(", ")}]`;
}

function defaultListItem(itemSpec) {
  if (!itemSpec) return "0";
  if (itemSpec.example) return itemSpec.example;
  if (itemSpec.enum?.length) return itemSpec.enum[0];
  switch (itemSpec.widget) {
    case "color": return "WHITE";
    case "bool": return "True";
    case "int": return String(itemSpec.min ?? 0);
    case "float": return String(itemSpec.min ?? 0.0);
    case "str": case "compilable_text": case "file": return '""';
    case "point3": return "ORIGIN";
    case "point2": return "(0, 0)";
    case "angle": return "0";
    case "mobject": return "";
    default: return itemSpec.placeholder || "0";
  }
}

function angleDegOf(src) {
  const s = String(src ?? "").trim();
  let m = s.match(DEG_RE);
  if (m) return Number(m[1]);
  if (NUM_RE.test(s)) return Number(s) * 180 / Math.PI;
  m = s.match(/^([-+]?)(\d*\.?\d*)\s*\*?\s*(PI|TAU)(?:\s*\/\s*(\d+\.?\d*))?$/);
  if (m) {
    const k = m[2] ? Number(m[2]) : 1;
    const base = m[3] === "TAU" ? 360 : 180;
    return (m[1] === "-" ? -1 : 1) * k * base / (m[4] ? Number(m[4]) : 1);
  }
  return null;
}

function boundError(spec, src) {
  const s = String(src ?? "").trim();
  if (!NUM_RE.test(s)) return null; // an expression: Python checks it when previewing
  const v = Number(s);
  const lo = spec.lower, hi = spec.upper, ex = !!spec.exclusive;
  if (lo !== null && lo !== undefined && (v < lo || (ex && v === lo))) return `${spec.name} must be ${ex ? ">" : "≥"} ${lo}`;
  if (hi !== null && hi !== undefined && (v > hi || (ex && v === hi))) return `${spec.name} must be ${ex ? "<" : "≤"} ${hi}`;
  if (spec.widget === "int" && !Number.isInteger(v)) return `${spec.name} must be a whole number`;
  return null;
}

export function createParamInspector(ctx) {
  const {
    getPyodide, getCatalog, getCustomClasses, getModel, findLiveMatchForObj,
    applyOp, rerender, setStatus, showToast, getAvailableFonts, ensureFontLoaded,
  } = ctx;

  const describeCache = new Map(); // key -> description | "pending" | {ok:false}
  const drafts = new Map();        // var -> {param: source | RESET}
  const methodDrafts = new Map();  // var -> {method, values: {param: source}}
  const vfxDrafts = new Map();     // vfx id -> {param: source}
  let selectionKey = null;
  let previewTimer = 0;
  let previewBusy = false;
  let previewQueued = null;
  let livePreviewed = false;

  // ---------------------------------------------------------------- data

  function customEntry(className) {
    const cc = getCustomClasses() || {};
    for (const kind of ["mobjects", "animations", "vfx", "modifiers", "materials", "tasks"]) {
      const e = (cc[kind] || []).find(c => c.name === className);
      if (e) return e;
    }
    return null;
  }

  function receiverClassOf(obj) {
    const recv = obj?.constructor?.receiver;
    if (!recv) return null;
    const r = (getModel()?.objects || []).find(o => o.var === recv);
    return r ? r.class_name : null;
  }

  function describe(className, receiverClass = null) {
    const entry = customEntry(className);
    const key = `${className}|${receiverClass || ""}|${entry ? JSON.stringify(entry).length + ":" + (entry.module || "") : ""}`;
    const got = describeCache.get(key);
    if (got && got !== "pending") return got;
    if (got === "pending") return null;
    const py = getPyodide();
    if (!py) return null;
    describeCache.set(key, "pending");
    py.runPythonAsync(
      "import json\nfrom datacut.utils.visual_editor import describe_visual_class_json\n" +
      `describe_visual_class_json(json.loads(${pyStr(className)}), json.loads(${pyStr(receiverClass)}), ${entry ? pyStr(entry) : "None"})`
    ).then(raw => {
      describeCache.set(key, JSON.parse(String(raw)));
      rerender();
    }).catch(err => {
      describeCache.set(key, { ok: false, error: String(err?.message || err) });
      rerender();
    });
    return null;
  }

  function invalidate() {
    describeCache.clear();
  }

  // Specs of the call that builds obj now: the class's, or those of its redirect (ax.get_graph...)
  function callSpecs(obj, desc) {
    const via = obj?.constructor?.via;
    if (via) {
      const r = (desc.redirects || []).find(x => x.via === via);
      if (r) return r.params || [];
    }
    return desc.params || [];
  }

  // name -> {src, set, index?} from the code as it is
  function currentValues(obj, specs) {
    const out = {};
    const args = obj.args || [];
    let i = 0;
    for (const s of specs) {
      if (s.kind === "positional") {
        if (i < args.length) out[s.name] = { src: args[i], set: true, index: i };
        i++;
      } else if (s.kind === "var_positional") {
        if (i < args.length) out[s.name] = { src: args.slice(i).join(", "), set: true, index: i, rest: true };
        i = args.length;
      }
    }
    for (const [k, v] of Object.entries(obj.kwargs || {})) out[k] = { src: v, set: true, kw: true };
    for (const s of specs) {
      if (!out[s.name]) out[s.name] = { src: s.default ?? "", set: false };
    }
    return out;
  }

  // The call's args and kwargs with a draft applied
  function buildCall(obj, specs, draft) {
    const args = [...(obj.args || [])];
    const kwargs = { ...(obj.kwargs || {}) };
    const cur = currentValues(obj, specs);
    for (const [name, value] of Object.entries(draft || {})) {
      const spec = specs.find(s => s.name === name);
      if (!spec) continue;
      const c = cur[name];
      if (value === RESET) {
        if (c?.kw) delete kwargs[name];
        else if (c?.rest) args.length = c.index;
        else if (c && c.index !== undefined && spec.default !== null) args[c.index] = spec.default;
        continue;
      }
      if (c?.kw) kwargs[name] = value;
      else if (c?.rest) {
        args.length = c.index;
        for (const part of splitTopLevel(String(value ?? "")).map(s => s.trim()).filter(Boolean)) args.push(part);
      }
      else if (c && c.index !== undefined) args[c.index] = value;
      else if (spec.kind === "var_positional") {
        for (const part of splitTopLevel(String(value ?? "")).map(s => s.trim()).filter(Boolean)) args.push(part);
      }
      else if (spec.kind === "positional" && spec.required) {
        // A required positional the code lacks: in its place
        const pos = specs.filter(s => s.kind === "positional").indexOf(spec);
        while (args.length < pos) args.push("None");
        args[pos] = value;
      } else kwargs[name] = value;
    }
    return { args, kwargs };
  }

  // {variable: live index} of the scene's objects, so previews can use them (Brace(sq)...)
  function liveRefs() {
    const refs = {};
    for (const o of getModel()?.objects || []) {
      if (o.is_external) continue;
      const m = findLiveMatchForObj(o);
      if (m) refs[o.var] = [m.index];
    }
    return refs;
  }

  // ---------------------------------------------------------------- python calls

  async function runLive(code) {
    const py = getPyodide();
    if (!py) return { ok: false, error: "Pyodide is loading." };
    try {
      const raw = await py.runPythonAsync(PY_LIVE + code);
      return raw === undefined || raw === null ? { ok: false, error: "No live scene." } : JSON.parse(String(raw));
    } catch (err) {
      return { ok: false, error: String(err?.message || err).split("\n").filter(Boolean).pop() };
    }
  }

  function schedulePreview(job, delay = 220) {
    previewQueued = job;
    clearTimeout(previewTimer);
    previewTimer = setTimeout(flushPreview, delay);
  }

  async function flushPreview() {
    if (previewBusy || !previewQueued) return;
    const job = previewQueued;
    previewQueued = null;
    previewBusy = true;
    try {
      const res = await job.run();
      livePreviewed = livePreviewed || !!res.ok;
      job.done?.(res);
      ctx.redrawOverlay?.();
    } finally {
      previewBusy = false;
      if (previewQueued) flushPreview();
    }
  }

  function revertLive(mobRef = null) {
    clearTimeout(previewTimer);
    previewQueued = null;
    if (!livePreviewed) return Promise.resolve();
    livePreviewed = mobRef !== null && livePreviewed;
    return runLive(
      "from datacut.utils.visual_editor import revert_live_previews\nimport json\n" +
      `json.dumps({"ok": revert_live_previews(_tl.scene, json.loads(${pyStr(mobRef)}))}) if _tl is not None else None`
    ).then(() => ctx.redrawOverlay?.());
  }

  function forgetLive() {
    livePreviewed = false;
    const py = getPyodide();
    if (!py) return;
    py.runPythonAsync("from datacut.utils.visual_editor import forget_live_previews\nforget_live_previews()").catch(() => {});
  }

  // A live preview of obj built with other args/kwargs, from the canvas (the pen's anchors...)
  function previewArgs(obj, args, kwargs) {
    const m = findLiveMatchForObj(obj);
    if (!m) return;
    const payload = {
      mob_ref: [m.index], class_name: obj.class_name, args, kwargs,
      original_args: obj.args || [], original_kwargs: obj.kwargs || {},
      constructor: obj.constructor || null, refs: liveRefs(),
    };
    schedulePreview({
      run: () => runLive(
        "from datacut.utils.visual_editor import preview_live_object_params_json\n" +
        `(await preview_live_object_params_json(_tl.scene, ${pyStr(payload)})) if _tl is not None else None`
      ),
    }, 40);
  }

  // Selection or section changed: what was previewed goes back, drafts are dropped
  function sync(key) {
    if (key === selectionKey) return;
    selectionKey = key;
    drafts.clear();
    methodDrafts.clear();
    vfxDrafts.clear();
    revertLive(null);
  }

  // ---------------------------------------------------------------- widgets

  function colorSwatches(name, scope) {
    const colors = getCatalog()?.colors || [];
    return `
      <div class="vs-swatches">
        <label class="vs-color-pick" title="Custom color">
          <input type="color" data-${scope}-pick="${esc(name)}" value="#58c4dd"><span>Custom</span>
        </label>
        ${colors.map(([cname, hex]) => `<button type="button" class="vs-sw" data-${scope}-sw="${esc(name)}" data-val="${esc(cname)}" title="${esc(cname)}" style="background:${esc(hex)}"></button>`).join("")}
      </div>`;
  }

  function sceneObjectOptions(selectedSrc, excludeVar) {
    return (getModel()?.objects || []).filter(o => !o.is_external && o.var !== excludeVar)
      .map(o => `<option value="${esc(o.var)}"${o.var === selectedSrc ? " selected" : ""}>${esc(o.var)} (${esc(o.class_name)})</option>`).join("");
  }

  // One parameter's widget. `scope` names the card ("p" params, "m" method, "v" vfx)
  function widgetHtml(spec, value, { scope, drafted, isSet, selfVar, offBy = null }) {
    const html = widgetInner(spec, value, { scope, drafted, isSet, selfVar });
    if (!spec.one_of) return html;
    const chip = `<span class="vs-p-oneof" title="Cannot be set together with the others of “${esc(spec.one_of)}”">either/or</span>`;
    return html
      .replace('class="vs-p-row"', `class="vs-p-row${offBy ? " vs-p-off" : ""}" data-oneof="${esc(spec.one_of)}"${offBy ? ` title="Not used: ${esc(offBy)} is set"` : ""}`)
      .replace("</label>", `</label>${chip}`);
  }

  // The set parameter of spec's OneOf group other than spec, given values {name: {set}}
  function setSibling(spec, specs, isSetName) {
    if (!spec.one_of) return null;
    const sib = specs.find(o => o !== spec && o.one_of === spec.one_of && isSetName(o.name));
    return sib ? sib.name : null;
  }

  // Setting `name` drops its OneOf siblings from the draft; their rows dim in place
  function dropSiblings(root, specs, name, draft, isSetName) {
    const spec = specs.find(s => s.name === name);
    if (!spec?.one_of) return [];
    const dropped = [];
    for (const o of specs) {
      if (o === spec || o.one_of !== spec.one_of) continue;
      if (isSetName(o.name)) {
        draft[o.name] = RESET;
        dropped.push(o.name);
      }
    }
    root.querySelectorAll(`[data-oneof="${CSS.escape(spec.one_of)}"]`).forEach(row => {
      const off = row.dataset.row !== name;
      row.classList.toggle("vs-p-off", off);
      row.title = off ? `Not used: ${name} is set` : "";
    });
    return dropped;
  }

  function widgetInner(spec, value, { scope, drafted, isSet, selfVar }) {
    const n = esc(spec.name);
    const src = value ?? "";
    const label = esc(spec.label || spec.name);
    const tip = esc([spec.annotation ? `${spec.name}: ${spec.annotation}` : spec.name, spec.default !== null && spec.default !== undefined ? `= ${spec.default}` : "(required)", spec.doc || ""].filter(Boolean).join("  ·  "));
    const mark = drafted ? `<span class="vs-p-dot" title="Previewing an unapplied edit">●</span>` : "";
    const reset = (isSet || drafted) && spec.default !== null && spec.default !== undefined
      ? `<button type="button" class="vs-p-reset" data-${scope}-reset="${n}" title="Back to the default (${esc(spec.default)})">↺</button>` : "";
    const head = `<div class="vs-p-head"><label title="${tip}">${label}${spec.required ? " *" : ""}</label>${mark}${reset}</div>`;
    const err = boundError(spec, src);
    const errCls = err ? " vs-input-error" : "";
    const text = (extra = "") => `<input class="vs-input vs-p-src${errCls}" data-${scope}-src="${n}" value="${esc(src)}" placeholder="${esc(spec.placeholder || spec.example || "")}" spellcheck="false"${extra}>`;
    const w = spec.widget;

    if (window.__datacutParamWidgets?.has(w)) {
      return `<div class="vs-p-row" data-row="${n}">${head}<div class="vs-p-custom-widget" data-${scope}-custom-widget="${n}" data-widget-kind="${esc(w)}" data-widget-src="${esc(src)}"></div>${err ? `<div class="vs-p-err">${esc(err)}</div>` : ""}</div>`;
    }

    if (w === "float" || w === "int") {
      const hasRange = spec.min !== null && spec.min !== undefined && spec.max !== null && spec.max !== undefined;
      const num = NUM_RE.test(String(src).trim()) ? Number(src) : null;
      const slider = hasRange
        ? `<input type="range" data-${scope}-num="${n}" min="${spec.min}" max="${spec.max}" step="${spec.step || (w === "int" ? 1 : (spec.max - spec.min) / 100)}" value="${num ?? spec.min}">`
        : "";
      return `<div class="vs-p-row" data-row="${n}">${head}<div class="vs-p-num">${slider}${text(` style="width:${hasRange ? "72px" : "100%"}"`)}</div>${err ? `<div class="vs-p-err">${esc(err)}</div>` : ""}</div>`;
    }
    if (w === "angle") {
      const deg = angleDegOf(src);
      const lo = spec.min !== null && spec.min !== undefined ? Math.round(spec.min * 180 / Math.PI) : -360;
      const hi = spec.max !== null && spec.max !== undefined ? Math.round(spec.max * 180 / Math.PI) : 360;
      return `<div class="vs-p-row" data-row="${n}">${head}<div class="vs-p-num"><input type="range" data-${scope}-deg="${n}" min="${lo}" max="${hi}" step="1" value="${deg ?? 0}"><strong class="vs-p-deg">${deg === null ? "expr" : `${Math.round(deg * 10) / 10}°`}</strong>${text(' style="width:84px"')}</div></div>`;
    }
    if (w === "bool") {
      return `<div class="vs-p-row" data-row="${n}"><label class="vs-check" title="${tip}"><input type="checkbox" data-${scope}-bool="${n}"${String(src).trim() === "True" ? " checked" : ""}> ${label}</label>${mark}${reset}</div>`;
    }
    if (w === "color") {
      return `<div class="vs-p-row" data-row="${n}">${head}${text()}${colorSwatches(spec.name, scope)}</div>`;
    }
    if (w === "point3" || w === "point2") {
      const dirs = w === "point3" ? (getCatalog()?.directions || []) : [];
      return `<div class="vs-p-row" data-row="${n}">${head}<div class="vs-p-num">${text()}${dirs.length ? `<select class="vs-select" data-${scope}-dir="${n}" style="width:90px"><option value="">dir…</option>${dirs.map(d => `<option${d === String(src).trim() ? " selected" : ""}>${esc(d)}</option>`).join("")}</select>` : ""}</div></div>`;
    }
    if (w === "enum" && spec.enum?.length) {
      const opts = [...spec.enum];
      if (src && !opts.includes(src)) opts.unshift(src);
      return `<div class="vs-p-row" data-row="${n}">${head}<select class="vs-select" data-${scope}-sel="${n}">${opts.map(o => `<option value="${esc(o)}"${o === src ? " selected" : ""}>${esc(o)}</option>`).join("")}</select></div>`;
    }
    if (w === "rate_func") {
      const names = [...new Set([...(getModel()?.custom_rate_funcs || []), ...((getCatalog()?.rate_funcs || []).map(r => r.name))])];
      if (src && !names.includes(src)) names.unshift(src);
      return `<div class="vs-p-row" data-row="${n}">${head}<select class="vs-select" data-${scope}-sel="${n}">${names.map(o => `<option${o === src ? " selected" : ""}>${esc(o)}</option>`).join("")}</select></div>`;
    }
    if (w === "scene_class") {
      const m = getModel();
      const names = (m?.scenes || []).map(s => s.name).filter(nm => nm !== m?.active_scene);
      if (src && !names.includes(src)) names.unshift(src);
      return `<div class="vs-p-row" data-row="${n}">${head}${names.length
        ? `<select class="vs-select" data-${scope}-sel="${n}">${src ? "" : `<option value="" selected>Choose a scene…</option>`}${names.map(o => `<option${o === src ? " selected" : ""}>${esc(o)}</option>`).join("")}</select>`
        : `${text()}<div class="vs-p-err">Write another Scene class in this file to play it here</div>`}</div>`;
    }
    if (w === "font") {
      const fonts = typeof getAvailableFonts === "function" ? getAvailableFonts() : { loaded: [], catalog: [] };
      const cur = unquotePy(src) ?? "";
      const known = new Set([...fonts.loaded, ...fonts.catalog]);
      return `<div class="vs-p-row" data-row="${n}">${head}<select class="vs-select" data-${scope}-font="${n}">
        <option value=""${!cur ? " selected" : ""}>(default)</option>
        ${cur && !known.has(cur) ? `<option selected>${esc(cur)}</option>` : ""}
        <optgroup label="Loaded">${fonts.loaded.map(f => `<option${f === cur ? " selected" : ""}>${esc(f)}</option>`).join("")}</optgroup>
        ${fonts.catalog.length ? `<optgroup label="Catalog (auto-load)">${fonts.catalog.map(f => `<option${f === cur ? " selected" : ""}>${esc(f)}</option>`).join("")}</optgroup>` : ""}
      </select></div>`;
    }
    if (w === "compilable_text" || w === "str" || w === "file") {
      const plain = unquotePy(src);
      if (plain !== null || !String(src).trim()) {
        const rows = w === "compilable_text" ? Math.min(8, Math.max(2, (plain || "").split("\n").length + 1)) : 1;
        const field = w === "compilable_text"
          ? `<textarea class="vs-code-box${errCls}" data-${scope}-text="${n}" rows="${rows}" spellcheck="false">${esc(plain ?? "")}</textarea>`
          : `<input class="vs-input" data-${scope}-text="${n}" value="${esc(plain ?? "")}" placeholder="${esc(unquotePy(spec.example || "") || "")}" spellcheck="false">`;
        return `<div class="vs-p-row" data-row="${n}">${head}${field}</div>`;
      }
      return `<div class="vs-p-row" data-row="${n}">${head}${text()}</div>`; // a variable or expression: edited as code
    }
    if (w === "kwargs" && spec.fields?.length) {
      const entries = parsePyDict(src);
      if (entries !== null) {
        const sub = `${scope}k`;
        const has = key => Object.prototype.hasOwnProperty.call(entries, key);
        const fieldRow = f => widgetInner(
          { ...f, name: `${spec.name}.${f.name}`, label: f.label || f.name, one_of: null },
          has(f.name) ? entries[f.name] : (f.default ?? ""),
          { scope: sub, drafted: false, isSet: has(f.name), selfVar },
        );
        const body = groupByOwner(spec.fields).map((g, i) => {
          const rows = g.specs.map(fieldRow).join("");
          if (i === 0) return rows;
          return `<details class="vs-p-group"${g.specs.some(f => has(f.name)) ? " open" : ""}><summary>${esc(g.owner)} <small>${g.specs.length}</small></summary>${rows}</details>`;
        }).join("");
        const keys = Object.keys(entries);
        const unknown = keys.filter(k => !spec.fields.some(f => f.name === k));
        const target = String(spec.options?.target || "").split(".").pop();
        return `<div class="vs-p-row" data-row="${n}"><details class="vs-p-kw" data-kw="${n}" data-kw-scope="${esc(scope)}" data-kw-src="${esc(src)}"${keys.length ? " open" : ""}>
          <summary title="${tip}">${label} <small class="vs-p-kw-count">${keys.length ? `${keys.length} set` : `for ${esc(target)}`}</small>${mark}${reset}</summary>
          ${unknown.length ? `<div class="vs-hint">Also set, not listed here: ${esc(unknown.join(", "))}</div>` : ""}
          <div class="vs-p-kw-body">${body}</div>
        </details></div>`;
      }
      return `<div class="vs-p-row" data-row="${n}">${head}${text()}</div>`; // a variable: edited as code
    }
    if (w === "list" && spec.options?.item_spec) {
      const container = spec.options.container || "list";
      const items = parsePySequence(src, container);
      if (items !== null) {
        const sub = `${scope}l`;
        const itemSpec = spec.options.item_spec;
        const rowsHtml = items.map((itemVal, idx) => {
          const inner = widgetInner(
            { ...itemSpec, name: `${spec.name}[${idx}]`, label: `#${idx + 1}`, one_of: null, required: false, default: null },
            itemVal,
            { scope: sub, drafted: false, isSet: false, selfVar },
          );
          return `<div class="vs-p-list-item" data-list-idx="${idx}" style="display:flex;align-items:flex-start;gap:4px;margin-bottom:4px;"><div style="flex:1;min-width:0;">${inner}</div><button type="button" class="vs-mini" data-${scope}-list-del="${n}" data-idx="${idx}" title="Remove item" style="margin-top:18px;color:#f87171;padding:2px 6px;">×</button></div>`;
        }).join("");
        const summaryCount = items.length ? `${items.length} item${items.length === 1 ? "" : "s"}` : "empty";
        return `<div class="vs-p-row" data-row="${n}"><details class="vs-p-kw" data-list="${n}" data-list-scope="${esc(scope)}" data-list-container="${esc(container)}" data-list-src="${esc(src)}"${items.length <= 6 ? " open" : ""}>
          <summary title="${tip}">${label}${spec.required ? " *" : ""} <small class="vs-p-list-count">${summaryCount}</small>${mark}${reset}</summary>
          <div class="vs-p-kw-body" data-list-body="${n}">${rowsHtml || `<div class="vs-hint">No items yet.</div>`}<button type="button" class="vs-mini" data-${scope}-list-add="${n}" style="margin-top:4px;">+ Add item</button></div>
        </details></div>`;
      }
      return `<div class="vs-p-row" data-row="${n}">${head}${text()}</div>`;
    }
    if (w === "mobject") {
      return `<div class="vs-p-row" data-row="${n}">${head}<div class="vs-p-num">${text()}<select class="vs-select" data-${scope}-mob="${n}" style="width:110px"><option value="">object…</option>${sceneObjectOptions(String(src).trim(), selfVar)}</select></div></div>`;
    }
    return `<div class="vs-p-row" data-row="${n}">${head}${text()}</div>`;
  }

  // Wire widgets of `scope` inside root; onValue(name, source) on every change
  function wireWidgets(root, scope, specs, onValue, onReset) {
    const specOf = name => specs.find(s => s.name === name);
    const srcInput = name => root.querySelector(`[data-${scope}-src="${CSS.escape(name)}"]`);
    const setSrc = (name, value) => {
      const inp = srcInput(name);
      if (inp && inp.value !== value) inp.value = value;
    };
    const markError = (name, value) => {
      const spec = specOf(name);
      const inp = srcInput(name);
      const err = spec ? boundError(spec, value) : null;
      inp?.classList.toggle("vs-input-error", !!err);
      const row = root.querySelector(`[data-row="${CSS.escape(name)}"]`);
      let el = row?.querySelector(".vs-p-err");
      if (err && row && !el) {
        el = document.createElement("div");
        el.className = "vs-p-err";
        row.appendChild(el);
      }
      if (el) {
        el.textContent = err || "";
        el.hidden = !err;
      }
      return err;
    };
    const emit = (name, value) => onValue(name, value, markError(name, value));

    root.querySelectorAll(`[data-${scope}-custom-widget]`).forEach(container => {
      const name = container.dataset[`${scope}CustomWidget`];
      const kind = container.dataset.widgetKind;
      const mountFn = window.__datacutParamWidgets?.get(kind);
      if (typeof mountFn === "function") {
        try {
          mountFn(container, {
            spec: specOf(name),
            value: container.dataset.widgetSrc || "",
            commit: nextSrc => emit(name, String(nextSrc ?? "").trim()),
          });
        } catch (err) {
          container.textContent = `Widget "${kind}" error: ${err?.message || err}`;
        }
      }
    });

    root.querySelectorAll(`[data-${scope}-src]`).forEach(inp => {
      inp.addEventListener("input", () => {
        const name = inp.dataset[`${scope}Src`];
        const slider = root.querySelector(`[data-${scope}-num="${CSS.escape(name)}"]`);
        if (slider && NUM_RE.test(inp.value.trim())) slider.value = inp.value.trim();
        const deg = root.querySelector(`[data-${scope}-deg="${CSS.escape(name)}"]`);
        const d = angleDegOf(inp.value);
        if (deg && d !== null) deg.value = String(d);
        emit(name, inp.value.trim());
      });
    });
    root.querySelectorAll(`[data-${scope}-num]`).forEach(sl => {
      sl.addEventListener("input", () => {
        const name = sl.dataset[`${scope}Num`];
        const spec = specOf(name);
        let v = Number(sl.value);
        v = spec?.widget === "int" ? String(Math.round(v)) : String(Math.round(v * 1e4) / 1e4);
        setSrc(name, v);
        emit(name, v);
      });
    });
    root.querySelectorAll(`[data-${scope}-deg]`).forEach(sl => {
      sl.addEventListener("input", () => {
        const name = sl.dataset[`${scope}Deg`];
        const v = Number(sl.value) === 0 ? "0" : `${sl.value} * DEG`;
        const lbl = sl.parentElement?.querySelector(".vs-p-deg");
        if (lbl) lbl.textContent = `${sl.value}°`;
        setSrc(name, v);
        emit(name, v);
      });
    });
    root.querySelectorAll(`[data-${scope}-bool]`).forEach(cb => {
      cb.addEventListener("change", () => emit(cb.dataset[`${scope}Bool`], cb.checked ? "True" : "False"));
    });
    root.querySelectorAll(`[data-${scope}-sel]`).forEach(sel => {
      sel.addEventListener("change", () => emit(sel.dataset[`${scope}Sel`], sel.value));
    });
    root.querySelectorAll(`[data-${scope}-dir], [data-${scope}-mob]`).forEach(sel => {
      sel.addEventListener("change", () => {
        if (!sel.value) return;
        const name = sel.dataset[`${scope}Dir`] || sel.dataset[`${scope}Mob`];
        setSrc(name, sel.value);
        emit(name, sel.value);
      });
    });
    root.querySelectorAll(`[data-${scope}-sw]`).forEach(btn => {
      btn.addEventListener("click", () => {
        const name = btn.dataset[`${scope}Sw`];
        setSrc(name, btn.dataset.val);
        emit(name, btn.dataset.val);
      });
    });
    root.querySelectorAll(`[data-${scope}-pick]`).forEach(pick => {
      pick.addEventListener("input", () => {
        const name = pick.dataset[`${scope}Pick`];
        const v = `"${pick.value.toUpperCase()}"`;
        setSrc(name, v);
        emit(name, v);
      });
    });
    root.querySelectorAll(`[data-${scope}-text]`).forEach(inp => {
      inp.addEventListener("input", () => {
        const name = inp.dataset[`${scope}Text`];
        const spec = specOf(name);
        const latex = /latex|tex/i.test(`${spec?.owner || ""} ${spec?.annotation || ""}`) || inp.value.includes("\\");
        emit(name, quotePy(inp.value, latex));
      }, { passive: true });
    });
    root.querySelectorAll(`[data-${scope}-font]`).forEach(sel => {
      sel.addEventListener("change", async () => {
        const name = sel.dataset[`${scope}Font`];
        if (sel.value && typeof ensureFontLoaded === "function") {
          setStatus?.(`Loading font ${sel.value}…`);
          try { await ensureFontLoaded(sel.value); } catch (_) {}
        }
        emit(name, sel.value ? JSON.stringify(sel.value) : RESET);
      });
    });
    root.querySelectorAll(`[data-${scope}-reset]`).forEach(btn => {
      btn.addEventListener("click", ev => {
        ev.preventDefault(); // inside a config's summary: reset, do not fold
        onReset(btn.dataset[`${scope}Reset`]);
      });
    });

    // Wire generic typed arrays (list[T], tuple[T, ...], Sequence[T], *args: T) reusing scalar widgets
    const lists = {};
    for (const s of specs) {
      if (s.widget !== "list" || !s.options?.item_spec) continue;
      const listEl = root.querySelector(`[data-list="${CSS.escape(s.name)}"][data-list-scope="${CSS.escape(scope)}"]`);
      if (!listEl) continue;
      const container = listEl.dataset.listContainer || s.options.container || "list";
      const items = parsePySequence(listEl.dataset.listSrc, container);
      if (items !== null) lists[s.name] = { el: listEl, items, spec: s, container };
    }
    const listNames = Object.keys(lists);
    if (listNames.length) {
      const subScope = `${scope}l`;
      const emitList = parent => {
        const st = lists[parent];
        const formatted = formatPySequence(st.items, st.container);
        st.el.dataset.listSrc = formatted;
        const cnt = st.el.querySelector(".vs-p-list-count");
        if (cnt) cnt.textContent = st.items.length ? `${st.items.length} item${st.items.length === 1 ? "" : "s"}` : "empty";
        emit(parent, formatted);
      };
      const rerenderList = parent => {
        const st = lists[parent];
        const body = st.el.querySelector(`[data-list-body="${CSS.escape(parent)}"]`);
        if (!body) return;
        const itemSpec = st.spec.options.item_spec;
        const rowsHtml = st.items.map((itemVal, idx) => {
          const inner = widgetInner(
            { ...itemSpec, name: `${parent}[${idx}]`, label: `#${idx + 1}`, one_of: null, required: false, default: null },
            itemVal,
            { scope: subScope, drafted: false, isSet: false, selfVar: "" },
          );
          return `<div class="vs-p-list-item" data-list-idx="${idx}" style="display:flex;align-items:flex-start;gap:4px;margin-bottom:4px;"><div style="flex:1;min-width:0;">${inner}</div><button type="button" class="vs-mini" data-${scope}-list-del="${esc(parent)}" data-idx="${idx}" title="Remove item" style="margin-top:18px;color:#f87171;padding:2px 6px;">×</button></div>`;
        }).join("");
        body.innerHTML = `${rowsHtml || `<div class="vs-hint">No items yet.</div>`}<button type="button" class="vs-mini" data-${scope}-list-add="${esc(parent)}" style="margin-top:4px;">+ Add item</button>`;
        wireSingleList(parent);
      };
      const wireSingleList = parent => {
        const st = lists[parent];
        const itemSpec = st.spec.options.item_spec;
        const itemSpecs = st.items.map((_, idx) => ({ ...itemSpec, name: `${parent}[${idx}]`, one_of: null }));
        wireWidgets(st.el, subScope, itemSpecs, (q, value) => {
          const m = /^(.*)\[(\d+)\]$/.exec(q);
          if (!m || m[1] !== parent) return;
          const idx = Number(m[2]);
          if (idx >= 0 && idx < st.items.length) {
            st.items[idx] = value === RESET ? defaultListItem(itemSpec) : value;
            emitList(parent);
          }
        }, () => {});
        st.el.querySelectorAll(`[data-${scope}-list-del="${CSS.escape(parent)}"]`).forEach(btn => {
          btn.addEventListener("click", () => {
            const idx = Number(btn.dataset.idx);
            if (idx >= 0 && idx < st.items.length) {
              st.items.splice(idx, 1);
              emitList(parent);
              rerenderList(parent);
            }
          });
        });
        st.el.querySelector(`[data-${scope}-list-add="${CSS.escape(parent)}"]`)?.addEventListener("click", () => {
          st.items.push(defaultListItem(itemSpec));
          emitList(parent);
          rerenderList(parent);
        });
      };
      for (const name of listNames) wireSingleList(name);
    }

    const configs = {};
    for (const s of specs) {
      if (s.widget !== "kwargs" || !s.fields?.length) continue;
      const el = root.querySelector(`[data-kw="${CSS.escape(s.name)}"][data-kw-scope="${CSS.escape(scope)}"]`);
      const entries = el ? parsePyDict(el.dataset.kwSrc) : null;
      if (entries) configs[s.name] = { el, entries, spec: s };
    }
    const names = Object.keys(configs);
    if (!names.length) return;
    const fieldSpecs = names.flatMap(name => configs[name].spec.fields.map(f => ({ ...f, name: `${name}.${f.name}`, one_of: null })));
    const split = q => [q.slice(0, q.lastIndexOf(".")), q.slice(q.lastIndexOf(".") + 1)];
    const write = parent => {
      const c = configs[parent];
      const count = c.el.querySelector(".vs-p-kw-count");
      const n = Object.keys(c.entries).length;
      if (count) count.textContent = n ? `${n} set` : `for ${String(c.spec.options?.target || "").split(".").pop()}`;
      emit(parent, formatPyDict(c.entries));
    };
    wireWidgets(root, `${scope}k`, fieldSpecs, (q, value) => {
      const [parent, key] = split(q);
      if (!configs[parent]) return;
      if (value === RESET) delete configs[parent].entries[key];
      else configs[parent].entries[key] = value;
      write(parent);
    }, q => {
      const [parent, key] = split(q);
      if (!configs[parent]) return;
      delete configs[parent].entries[key];
      const f = fieldSpecs.find(x => x.name === q);
      const inp = root.querySelector(`[data-${scope}k-src="${CSS.escape(q)}"]`);
      if (inp && f) inp.value = f.default ?? "";
      write(parent);
    });
  }

  function groupByOwner(specs) {
    const groups = [];
    for (const s of specs) {
      let g = groups.find(x => x.owner === s.owner);
      if (!g) groups.push(g = { owner: s.owner, specs: [] });
      g.specs.push(s);
    }
    return groups;
  }

  // ---------------------------------------------------------------- object cards

  function objectCardsHtml(obj) {
    const desc = describe(obj.class_name, receiverClassOf(obj));
    if (!desc) return `<div class="vs-card"><div class="vs-card-h">Parameters</div><div class="vs-hint">Reading ${esc(obj.class_name)}…</div></div>`;
    if (!desc.ok) return `<div class="vs-card"><div class="vs-card-h">Parameters</div><div class="vs-hint">${esc(desc.error || "No parameters known.")}</div></div>`;
    const specs = callSpecs(obj, desc).filter(s => !s.hidden);
    const cur = currentValues(obj, specs);
    const draft = drafts.get(obj.var) || {};
    const dirty = Object.keys(draft).length > 0;
    const live = !!findLiveMatchForObj(obj);
    const groups = groupByOwner(specs);
    const viaLabel = obj.constructor?.via ? `${obj.constructor.receiver ? obj.constructor.receiver + "." : ""}${obj.constructor.via.split(".").pop()}(…)` : `${obj.class_name}(…)`;
    const isSetName = name => Object.prototype.hasOwnProperty.call(draft, name) ? draft[name] !== RESET : !!cur[name]?.set;
    const rowFor = s => {
      const drafted = Object.prototype.hasOwnProperty.call(draft, s.name);
      const value = drafted ? (draft[s.name] === RESET ? (s.default ?? "") : draft[s.name]) : cur[s.name]?.src;
      const offBy = isSetName(s.name) ? null : setSibling(s, specs, isSetName);
      return widgetHtml(s, value, { scope: "p", drafted, isSet: !!cur[s.name]?.set, selfVar: obj.var, offBy });
    };
    const groupHtml = (g, i) => {
      const anySet = g.specs.some(s => cur[s.name]?.set || Object.prototype.hasOwnProperty.call(draft, s.name));
      const body = g.specs.map(rowFor).join("");
      if (i === 0) return body;
      return `<details class="vs-p-group"${anySet ? " open" : ""}><summary>${esc(g.owner)} <small>${g.specs.length}</small></summary>${body}</details>`;
    };
    return `
      ${constructionCardHtml(obj, desc)}
      <div class="vs-card vs-p-card" data-pcard="${esc(obj.var)}">
        <div class="vs-card-h">Parameters <small class="vs-p-sig">${esc(viaLabel)}</small></div>
        ${desc.doc ? `<div class="vs-hint">${esc(desc.doc.split("\n")[0])}</div>` : ""}
        ${specs.length ? groups.map(groupHtml).join("") : `<div class="vs-hint">${esc(obj.class_name)} takes no parameters.</div>`}
        <div class="vs-row" style="justify-content:space-between;align-items:center">
          <span class="vs-text-status" id="vs-p-status">${dirty ? (live ? "Previewing on canvas" : "Not on canvas now: Apply to see it") : (live ? "Edits preview live" : "Not on canvas at this time")}</span>
          <span>
            <button type="button" class="vs-mini" id="vs-p-revert"${dirty ? "" : " disabled"}>Revert</button>
            <button type="button" class="vs-mini primary" id="vs-p-apply"${dirty ? "" : " disabled"}>Apply</button>
          </span>
        </div>
      </div>
      ${methodsCardHtml(obj, desc)}`;
  }

  function wireObjectCards(root, obj, targetExpr) {
    const desc = describe(obj.class_name, receiverClassOf(obj));
    if (!desc?.ok) return;
    const specs = callSpecs(obj, desc).filter(s => !s.hidden);
    const card = root.querySelector(".vs-p-card");
    if (!card) return;
    const status = card.querySelector("#vs-p-status");
    const applyBtn = card.querySelector("#vs-p-apply");
    const revertBtn = card.querySelector("#vs-p-revert");
    const errors = {};
    const setStatusEl = (cls, text) => {
      if (!status) return;
      status.className = "vs-text-status" + (cls ? " " + cls : "");
      status.textContent = text;
    };
    const refresh = () => {
      const dirty = Object.keys(drafts.get(obj.var) || {}).length > 0;
      const bad = Object.values(errors).some(Boolean);
      if (applyBtn) applyBtn.disabled = !dirty || bad;
      if (revertBtn) revertBtn.disabled = !dirty;
    };
    const preview = () => {
      const m = findLiveMatchForObj(obj);
      if (!m) {
        setStatusEl("", "Not on canvas at this time: Apply to see it");
        return;
      }
      if (Object.values(errors).some(Boolean)) {
        setStatusEl("err", Object.values(errors).find(Boolean));
        revertLive([m.index]);
        return;
      }
      const { args, kwargs } = buildCall(obj, specs, drafts.get(obj.var));
      const payload = {
        mob_ref: [m.index], class_name: obj.class_name, args, kwargs,
        original_args: obj.args || [], original_kwargs: obj.kwargs || {},
        constructor: obj.constructor || null, refs: liveRefs(),
      };
      setStatusEl("", "Previewing…");
      schedulePreview({
        run: () => runLive(
          "from datacut.utils.visual_editor import preview_live_object_params_json\n" +
          `(await preview_live_object_params_json(_tl.scene, ${pyStr(payload)})) if _tl is not None else None`
        ),
        done: res => {
          if (res.ok) setStatusEl("ok", "Previewing on canvas");
          else setStatusEl("err", `${res.error || "Cannot build it"}: showing it as it was`);
          refresh();
        },
      }, specs.some(s => s.widget === "compilable_text") ? 350 : 200);
    };
    wireWidgets(card, "p", specs, (name, value, err) => {
      const d = drafts.get(obj.var) || {};
      const cur = currentValues(obj, specs);
      if (value !== RESET) {
        const dropped = dropSiblings(card, specs, name, d,
          n => Object.prototype.hasOwnProperty.call(d, n) ? d[n] !== RESET : !!cur[n]?.set);
        if (dropped.length) setStatus?.(`${name} replaces ${dropped.join(", ")}: they cannot be set together`);
      }
      d[name] = value;
      drafts.set(obj.var, d);
      errors[name] = err;
      refresh();
      preview();
    }, name => {
      const d = drafts.get(obj.var) || {};
      d[name] = RESET;
      drafts.set(obj.var, d);
      errors[name] = null;
      rerender();
      preview();
    });
    revertBtn?.addEventListener("click", async () => {
      drafts.delete(obj.var);
      const m = findLiveMatchForObj(obj);
      await revertLive(m ? [m.index] : null);
      rerender();
    });
    applyBtn?.addEventListener("click", async () => {
      const { args, kwargs } = buildCall(obj, specs, drafts.get(obj.var));
      forgetLive();
      const ok = await applyOp({
        op: "update_object_args", lineno: obj.lineno, end_lineno: obj.end_lineno,
        var: obj.var, class_name: obj.class_name, args, kwargs,
      });
      if (ok) drafts.delete(obj.var);
    });
    wireConstruction(root, obj, desc);
    wireMethods(root, obj, desc, targetExpr);
  }

  // ---------------------------------------------------------------- construction

  function classHasBase(className, base) {
    if (className === base) return true;
    const cat = getCatalog();
    const entry = (cat?.mobjects || []).find(m => m.name === className) || customEntry(className);
    return !!entry && (entry.bases || []).includes(base);
  }

  function constructionCardHtml(obj, desc) {
    const reds = desc.redirects || [];
    if (!reds.length) return "";
    const curVia = obj.constructor?.via || "";
    const curCallable = obj.constructor?.callable || "";
    const curRecv = obj.constructor?.receiver || "";
    const objs = (getModel()?.objects || []).filter(o => !o.is_external && o.var !== obj.var);
    const opts = [`<option value=""${!curVia ? " selected" : ""}>Standalone: ${esc(obj.class_name)}(…)</option>`];
    for (const r of reds) {
      if (r.receiver && r.static) {
        // A class method: the receiver is the class, VideoMobject.from_scene(...)
        const sel = curVia === r.via || (curCallable === r.callable && curRecv === r.receiver);
        opts.push(`<option value="${esc(r.via)}|${esc(r.receiver)}|"${sel ? " selected" : ""}>${esc(r.label || r.via)}: ${esc(r.receiver)}.${esc(r.callable)}(…)</option>`);
      } else if (r.receiver) {
        const hosts = objs.filter(o => classHasBase(o.class_name, r.receiver));
        for (const h of hosts) {
          const sel = (curVia === r.via || curCallable === r.callable) && curRecv === h.var;
          opts.push(`<option value="${esc(r.via)}|${esc(h.var)}|${esc(h.class_name)}"${sel ? " selected" : ""}>${esc(r.label || r.via)}: ${esc(h.var)}.${esc(r.callable)}(…)</option>`);
        }
        if (!hosts.length) opts.push(`<option disabled>${esc(r.label || r.via)}: needs a ${esc(r.receiver)} in the scene</option>`);
      } else {
        const sel = curVia === r.via || (!curRecv && curCallable === r.callable);
        opts.push(`<option value="${esc(r.via)}||"${sel ? " selected" : ""}>${esc(r.label || r.via)}: ${esc(r.callable)}(…)</option>`);
      }
    }
    return `
      <div class="vs-card">
        <div class="vs-card-h">Construction</div>
        <div class="vs-hint">How ${esc(obj.var)} is built. Switching keeps the arguments both ways share.</div>
        <div class="vs-row"><select class="vs-select" id="vs-ctor-sel" style="flex:1">${opts.join("")}</select>
        <button type="button" class="vs-mini primary" id="vs-ctor-apply">Set</button></div>
      </div>`;
  }

  function wireConstruction(root, obj, desc) {
    root.querySelector("#vs-ctor-apply")?.addEventListener("click", async () => {
      const [via = "", receiver = "", receiverClass = ""] = (root.querySelector("#vs-ctor-sel")?.value || "").split("|");
      const specs = callSpecs(obj, desc);
      const { args, kwargs } = buildCall(obj, specs, drafts.get(obj.var));
      forgetLive();
      const ok = await applyOp({
        op: "set_constructor", lineno: obj.lineno, end_lineno: obj.end_lineno,
        var: obj.var, class_name: obj.class_name,
        via, receiver, receiver_class: receiverClass || null,
        from_via: obj.constructor?.via || "", args, kwargs,
      });
      if (ok) drafts.delete(obj.var);
    });
  }

  // ---------------------------------------------------------------- methods

  function methodsCardHtml(obj, desc) {
    const methods = desc.methods || [];
    if (!methods.length) return "";
    const st = methodDrafts.get(obj.var) || { method: "", values: {} };
    const m = methods.find(x => x.name === st.method);
    const cats = [];
    for (const x of methods) {
      let c = cats.find(c => c.name === x.category);
      if (!c) cats.push(c = { name: x.category, items: [] });
      c.items.push(x);
    }
    const specs = (m?.params || []).filter(s => !s.hidden);
    return `
      <div class="vs-card vs-m-card">
        <div class="vs-card-h">Methods</div>
        <select class="vs-select" id="vs-m-sel">
          <option value="">Call a method on ${esc(obj.var)}…</option>
          ${cats.map(c => `<optgroup label="${esc(c.name)}">${c.items.map(x => `<option value="${esc(x.name)}"${x.name === st.method ? " selected" : ""}>${esc(x.label || x.name)}</option>`).join("")}</optgroup>`).join("")}
        </select>
        ${m ? `
          ${m.doc ? `<div class="vs-hint">${esc(m.doc.split("\n")[0])}</div>` : ""}
          ${specs.map(s => {
            const has = Object.prototype.hasOwnProperty.call(st.values, s.name);
            return widgetHtml(s, has ? st.values[s.name] : (s.required ? (s.example || s.placeholder || "") : (s.default ?? "")), { scope: "m", drafted: has, isSet: has, selfVar: obj.var });
          }).join("")}
          <div class="vs-row" style="justify-content:space-between;align-items:center">
            <span class="vs-text-status" id="vs-m-status">Edits preview live</span>
            <span>
              <button type="button" class="vs-mini" id="vs-m-revert">Revert</button>
              <button type="button" class="vs-mini primary" id="vs-m-apply" title="Insert ${esc(obj.var)}.${esc(m.name)}(…) at the playhead">Apply</button>
              ${m.animatable ? `<button type="button" class="vs-mini" id="vs-m-anim" title="self.play(${esc(obj.var)}.animate.${esc(m.name)}(…))">Animate</button>` : ""}
            </span>
          </div>` : ""}
      </div>`;
  }

  function methodCall(m, values) {
    // Required params positionally, the rest as keywords when changed from their default
    const args = [];
    const kwargs = {};
    for (const s of (m.params || []).filter(s => !s.hidden)) {
      const has = Object.prototype.hasOwnProperty.call(values, s.name);
      const v = has ? values[s.name] : (s.required ? (s.example || s.placeholder || "") : null);
      if (s.kind === "var_positional") {
        if (v) args.push(v);
      } else if (s.required) {
        args.push(v || "None");
      } else if (has && v !== RESET && v !== s.default) {
        kwargs[s.name] = v;
      }
    }
    return { args, kwargs };
  }

  function wireMethods(root, obj, desc, targetExpr) {
    const card = root.querySelector(".vs-m-card");
    if (!card) return;
    card.querySelector("#vs-m-sel")?.addEventListener("change", async e => {
      methodDrafts.set(obj.var, { method: e.target.value, values: {} });
      const m = findLiveMatchForObj(obj);
      await revertLive(m ? [m.index] : null);
      rerender();
    });
    const st = methodDrafts.get(obj.var);
    const m = (desc.methods || []).find(x => x.name === st?.method);
    if (!m) return;
    const specs = (m.params || []).filter(s => !s.hidden);
    const status = card.querySelector("#vs-m-status");
    const errors = {};
    const preview = () => {
      const live = findLiveMatchForSelected(obj);
      if (!live) {
        if (status) status.textContent = "Not on canvas at this time";
        return;
      }
      const bad = Object.values(errors).find(Boolean);
      if (bad) {
        if (status) { status.className = "vs-text-status err"; status.textContent = bad; }
        revertLive([live[0]]);
        return;
      }
      const { args, kwargs } = methodCall(m, st.values);
      const payload = { mob_ref: live, method: m.name, args, kwargs, refs: liveRefs() };
      schedulePreview({
        run: () => runLive(
          "from datacut.utils.visual_editor import preview_live_object_method_json\n" +
          `preview_live_object_method_json(_tl.scene, ${pyStr(payload)}) if _tl is not None else None`
        ),
        done: res => {
          if (!status) return;
          status.className = "vs-text-status " + (res.ok ? "ok" : "err");
          status.textContent = res.ok ? "Previewing on canvas" : `${res.error}: showing it as it was`;
        },
      });
    };
    wireWidgets(card, "m", specs, (name, value, err) => {
      const spec = specs.find(s => s.name === name);
      if (spec?.one_of) {
        for (const o of specs) if (o !== spec && o.one_of === spec.one_of) delete st.values[o.name];
        dropSiblings(card, specs, name, {}, () => false);
      }
      st.values[name] = value;
      errors[name] = err;
      preview();
    }, name => {
      delete st.values[name];
      rerender();
      preview();
    });
    card.querySelector("#vs-m-revert")?.addEventListener("click", async () => {
      methodDrafts.set(obj.var, { method: m.name, values: {} });
      const live = findLiveMatchForObj(obj);
      await revertLive(live ? [live.index] : null);
      rerender();
    });
    card.querySelector("#vs-m-apply")?.addEventListener("click", async () => {
      if (Object.values(errors).some(Boolean)) return;
      const { args, kwargs } = methodCall(m, st.values);
      forgetLive();
      const ok = await applyOp({ op: "object_method", target: targetExpr || obj.var, method: m.name, args, kwargs });
      if (ok) methodDrafts.delete(obj.var);
    });
    card.querySelector("#vs-m-anim")?.addEventListener("click", async () => {
      if (Object.values(errors).some(Boolean)) return;
      const { args, kwargs } = methodCall(m, st.values);
      forgetLive();
      const ok = await applyOp({ op: "add_animation", animation: `animate.${m.name}`, target: targetExpr || obj.var, args, anim_kwargs: kwargs });
      if (ok) methodDrafts.delete(obj.var);
    });
  }

  // The live path of the selected (sub)mobject: [index, ...sub path]
  function findLiveMatchForSelected(obj) {
    const m = findLiveMatchForObj(obj);
    if (!m) return null;
    const sub = ctx.getSelectedSubPath?.() || [];
    return [m.index, ...sub];
  }

  // ---------------------------------------------------------------- VFX

  function vfxCardHtml(activeVfx) {
    const preset = activeVfx.preset.split(".")[0];
    const desc = describe(preset);
    if (!desc) return `<div class="vs-card"><div class="vs-card-h">${esc(preset)} Parameters</div><div class="vs-hint">Reading ${esc(preset)}…</div></div>`;
    if (!desc.ok) return "";
    const specs = (desc.params || []).filter(s => !s.hidden && s.kind !== "var_positional");
    const draft = vfxDrafts.get(activeVfx.id) || {};
    const dirty = Object.keys(draft).length > 0;
    return `
      <div class="vs-card vs-v-card">
        <div class="vs-card-h">${esc(preset)} Parameters</div>
        ${specs.map(s => {
          const drafted = Object.prototype.hasOwnProperty.call(draft, s.name);
          const set = Object.prototype.hasOwnProperty.call(activeVfx.kwargs || {}, s.name);
          const value = drafted ? (draft[s.name] === RESET ? (s.default ?? "") : draft[s.name]) : (set ? activeVfx.kwargs[s.name] : (s.default ?? ""));
          return widgetHtml(s, value, { scope: "v", drafted, isSet: set });
        }).join("")}
        <div class="vs-row" style="justify-content:space-between;align-items:center">
          <span class="vs-text-status" id="vs-v-status">${dirty ? "Previewing on canvas" : "Edits preview live"}</span>
          <span>
            <button type="button" class="vs-mini" id="vs-v-revert"${dirty ? "" : " disabled"}>Revert</button>
            <button type="button" class="vs-mini primary" id="vs-v-apply"${dirty ? "" : " disabled"}>Update ${esc(preset)}</button>
          </span>
        </div>
      </div>`;
  }

  function wireVfxCard(root, activeVfx, applyKwargs) {
    const card = root.querySelector(".vs-v-card");
    if (!card) return;
    const preset = activeVfx.preset.split(".")[0];
    const desc = describe(preset);
    if (!desc?.ok) return;
    const specs = (desc.params || []).filter(s => !s.hidden && s.kind !== "var_positional");
    const status = card.querySelector("#vs-v-status");
    const errors = {};
    const targetObj = (getModel()?.objects || []).find(o => o.var === activeVfx.target);
    const targetRef = () => {
      if (!activeVfx.target || activeVfx.target === "self.frame") return null;
      const m = targetObj ? findLiveMatchForObj(targetObj) : null;
      return m ? [m.index] : undefined;
    };
    const kwargsNow = () => {
      const kw = { ...(activeVfx.kwargs || {}) };
      for (const [k, v] of Object.entries(vfxDrafts.get(activeVfx.id) || {})) {
        if (v === RESET) delete kw[k];
        else kw[k] = v;
      }
      return kw;
    };
    const refresh = () => {
      const dirty = Object.keys(vfxDrafts.get(activeVfx.id) || {}).length > 0;
      const bad = Object.values(errors).some(Boolean);
      card.querySelector("#vs-v-apply").disabled = !dirty || bad;
      card.querySelector("#vs-v-revert").disabled = !dirty;
    };
    const preview = () => {
      const ref = targetRef();
      if (ref === undefined) {
        if (status) status.textContent = "Not on canvas at this time";
        return;
      }
      const bad = Object.values(errors).find(Boolean);
      if (bad) {
        if (status) { status.className = "vs-text-status err"; status.textContent = bad; }
        return;
      }
      const payload = { target_ref: ref, preset, kwargs: kwargsNow(), refs: liveRefs() };
      schedulePreview({
        run: () => runLive(
          "from datacut.utils.visual_editor import preview_live_vfx_params_json\n" +
          `preview_live_vfx_params_json(_tl.scene, ${pyStr(payload)}) if _tl is not None else None`
        ),
        done: res => {
          if (!status) return;
          status.className = "vs-text-status " + (res.ok ? "ok" : "err");
          status.textContent = res.ok ? "Previewing on canvas" : `${res.error}: showing it as it was`;
        },
      });
    };
    wireWidgets(card, "v", specs, (name, value, err) => {
      const d = vfxDrafts.get(activeVfx.id) || {};
      if (value !== RESET) {
        dropSiblings(card, specs, name, d,
          n => Object.prototype.hasOwnProperty.call(d, n) ? d[n] !== RESET : Object.prototype.hasOwnProperty.call(activeVfx.kwargs || {}, n));
      }
      d[name] = value;
      vfxDrafts.set(activeVfx.id, d);
      errors[name] = err;
      refresh();
      preview();
    }, name => {
      const d = vfxDrafts.get(activeVfx.id) || {};
      d[name] = RESET;
      vfxDrafts.set(activeVfx.id, d);
      rerender();
      preview();
    });
    card.querySelector("#vs-v-revert")?.addEventListener("click", async () => {
      vfxDrafts.delete(activeVfx.id);
      await revertLive(targetRef() ?? null);
      rerender();
    });
    card.querySelector("#vs-v-apply")?.addEventListener("click", async () => {
      const kw = kwargsNow();
      forgetLive();
      const ok = await applyKwargs(kw);
      if (ok) vfxDrafts.delete(activeVfx.id);
    });
  }

  // ---------------------------------------------------------------- quick previews

  // A method previewed on a copy (the Style card's scale / rotate / opacity / color sliders)
  function previewMethod(obj, method, args, statusEl) {
    const live = findLiveMatchForSelected(obj);
    if (!live) return;
    const payload = { mob_ref: live, method, args, kwargs: {}, refs: liveRefs() };
    schedulePreview({
      run: () => runLive(
        "from datacut.utils.visual_editor import preview_live_object_method_json\n" +
        `preview_live_object_method_json(_tl.scene, ${pyStr(payload)}) if _tl is not None else None`
      ),
      done: res => {
        if (statusEl && !res.ok) statusEl.textContent = res.error;
      },
    }, 60);
  }

  return {
    sync,
    invalidate,
    forgetLive,
    revertLive,
    previewArgs,
    objectCardsHtml,
    wireObjectCards,
    vfxCardHtml,
    wireVfxCard,
    previewMethod,
    customEntry,
    describe,
  };
}
