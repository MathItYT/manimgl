// The Visual Editor's CSS panel: a DevTools-like inspector for scenes styled with
// datacut.css (apply_css, layout boxes, UI components). Its Python side is
// datacut/utils/visual_css.py.
//
//   Rules     the rules matching the node, the winning declaration of each property and
//             the overridden ones struck through; every value editable, previewed live on
//             the canvas, written into the stylesheet in the code on Enter/blur
//   Classes   class chips, id and the :hover / :active / :focus states (previewed live)
//   Layout    flex direction, justify, align, wrap, gap and padding of a layout box, its
//             children (drag to reorder them in the code) and its box model on the canvas,
//             with handles to resize it
//   Motion    transitions (easing from the curve editor too), the built-in UI presets
//             (hover a chip to preview, click to add it to the timeline) and a @keyframes
//             timeline: stops on a track, scrubbed live, saved into the stylesheet
//   Sheet     the whole stylesheet, previewed as you type, applied to the code
//
// Nothing written here is kept on the canvas unless it is in the code: the next run of
// the scene shows the code.

const PY_LIVE = "import json\nfrom datacut.scene.timeline import active_timeline\n_tl = active_timeline()\n";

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

const COMMON_PROPS = [
  "background", "background-color", "color", "opacity", "border", "border-color", "border-width",
  "border-style", "border-radius", "box-shadow", "padding", "margin", "gap", "width", "height",
  "min-width", "max-width", "flex-direction", "justify-content", "align-items", "align-self",
  "flex-grow", "flex-shrink", "flex-basis", "flex-wrap", "display", "position", "top", "right",
  "bottom", "left", "z-index", "overflow", "transform", "transform-origin", "filter",
  "backdrop-filter", "font-size", "font-weight", "font-family", "letter-spacing", "transition",
  "animation", "visibility", "stroke", "stroke-width", "fill",
];

const EASINGS = [
  "ease", "ease-in", "ease-out", "ease-in-out", "linear", "ease-out-quint", "ease-out-expo",
  "ease-in-out-expo", "ease-out-back", "ease-in-back", "ease-in-out-back", "emphasized", "snappy",
  "spring(1, 180, 12)", "steps(4)",
];

const STATES = ["hover", "active", "focus", "disabled", "checked"];

// Curves for the easing editor, as cubic-bezier control points
const CURVES = [
  ["ease", [0.25, 0.1, 0.25, 1]],
  ["ease-out", [0, 0, 0.58, 1]],
  ["ease-in-out", [0.42, 0, 0.58, 1]],
  ["quint-out", [0.22, 1, 0.36, 1]],
  ["expo-out", [0.16, 1, 0.3, 1]],
  ["back-out", [0.34, 1.56, 0.64, 1]],
  ["back-in", [0.36, 0, 0.66, -0.56]],
  ["anticipate", [0.68, -0.6, 0.32, 1.6]],
  ["snappy", [0.2, 0.9, 0.1, 1]],
  ["linear", [0, 0, 1, 1]],
];

// The curve editor's plot: x 0..1 over 20..180, y over 150 (0) .. 50 (1), room for overshoot
const CX = x => 20 + x * 160;
const CY = y => 150 - y * 100;

function bezierPath(c) {
  return `M ${CX(0)} ${CY(0)} C ${CX(c.x1)} ${CY(c.y1)}, ${CX(c.x2)} ${CY(c.y2)}, ${CX(1)} ${CY(1)}`;
}

function bezierCss(c) {
  const r = v => Math.round(v * 100) / 100;
  return `cubic-bezier(${r(c.x1)}, ${r(c.y1)}, ${r(c.x2)}, ${r(c.y2)})`;
}

export function createCssPanel(ctx) {
  const {
    getPyodide, getSource, applyOp, getSelectedObject, getLiveRef, getSpline,
    rerender, redrawOverlay, showToast, setStatus, getFrame, setDragPayload,
  } = ctx;

  let info = null;          // the last inspect result
  let gen = 0;              // bumped when the scene changes: older answers are dropped
  let infoKey = "";
  let pickedPath = null;    // a CSS node picked in the tree, instead of the selection
  let subTab = "rules";
  let computedFilter = "";
  let busy = false;
  let sheetDraft = null;    // the stylesheet text being edited
  let sheetTimer = 0;
  let kfName = "";
  let kfFrames = null;      // [{offset, declarations}]
  let kfStop = 0;           // index of the selected stop
  let kfScrub = 0;
  let presetHoverRaf = 0;
  let showBox = true;
  // The text / children animator and its easing curve, kept across renders
  const motion = {
    split: "none", lag: 0.08, order: "forward", duration: "",
    useCurve: false, curve: { x1: 0.22, y1: 1, x2: 0.36, y2: 1 }, last: "fade-up", rfName: "ui_ease",
  };

  // ------------------------------------------------------------- python

  function ref() {
    const live = getLiveRef();
    if (!live) return null;
    return pickedPath ? { mob_ref: live, css_path: pickedPath } : { mob_ref: live };
  }

  async function inspect(force = false) {
    const py = getPyodide();
    const r = ref();
    if (!py || !r) {
      info = null;
      return null;
    }
    const key = JSON.stringify(r);
    if (!force && key === infoKey && info) return info;
    const asked = gen;
    try {
      const raw = await py.runPythonAsync(
        PY_LIVE + "from datacut.utils.visual_css import inspect_css_json\n" +
        `inspect_css_json(_tl.scene, ${pyStr(r)}) if _tl is not None else None`
      );
      if (asked !== gen) return info;  // read from a scene that has since been replaced
      info = raw ? JSON.parse(String(raw)) : null;
      infoKey = key;
    } catch (err) {
      if (asked !== gen) return info;
      info = { ok: false, error: String(err.message || err) };
    }
    return info;
  }

  async function preview(action, extra = {}) {
    const py = getPyodide();
    const r = ref();
    if (!py || !r) return null;
    const asked = gen;
    try {
      const raw = await py.runPythonAsync(
        PY_LIVE + "from datacut.utils.visual_css import preview_css_json\n" +
        `preview_css_json(_tl.scene, ${pyStr({ ref: r, action, ...extra })}) if _tl is not None else None`
      );
      const res = raw ? JSON.parse(String(raw)) : null;
      if (res && res.ok && asked === gen) {
        info = res;
        infoKey = JSON.stringify(r);
      } else if (res && res.error) {
        setStatus?.(res.error);
      }
      redrawOverlay?.();
      return res;
    } catch (err) {
      setStatus?.(String(err.message || err));
      return null;
    }
  }

  function isOwnNode() {
    return !pickedPath && Boolean(getSelectedObject()?.var);
  }

  function rootVar() {
    return getSelectedObject()?.var || "";
  }

  async function commitRule(selector, prop, value) {
    await applyOp({ op: "css_set_rule", selector, prop, value: value === "" ? null : value, root: rootVar() });
  }

  async function previewRule(selector, prop, value) {
    return preview("rule", { selector, prop, value: value === "" ? null : value });
  }

  // ------------------------------------------------------------- render

  function sync() {
    // Called when the selection changes: forget a picked node of another tree
    const r = getLiveRef();
    const key = JSON.stringify(r);
    if (key !== sync.last) {
      sync.last = key;
      pickedPath = null;
      kfFrames = null;
      sheetDraft = null;
    }
  }

  function html() {
    sync();
    const r = ref();
    if (!r) {
      return `<div class="vs-card"><div class="vs-card-h">CSS</div>
        <div class="vs-hint">Select an object on the canvas (at the playhead) to inspect its styles. Styles come from
        <code>apply_css(root, CSS)</code>; layout boxes and UI components (Button, Card, Toggle…) are styled this way.</div></div>`;
    }
    if (!info || infoKey !== JSON.stringify(r)) {
      // The box overlay on the canvas reads the same styles: draw it again with them
      inspect().then(() => { rerender(); redrawOverlay?.(); });
      return `<div class="vs-card"><div class="vs-hint">Reading styles…</div></div>`;
    }
    if (!info.ok) return `<div class="vs-card"><div class="vs-hint">${esc(info.error || "No styles.")}</div></div>`;
    const tabs = [["rules", "Rules"], ["computed", "Computed"], ["layout", "Layout"], ["motion", "Motion"], ["sheet", "Sheet"]];
    const body = {
      rules: rulesHtml, computed: computedHtml, layout: layoutHtml, motion: motionHtml, sheet: sheetHtml,
    }[subTab]();
    return `
      ${headerHtml()}
      <div class="vs-css-tabs">${tabs.map(([id, l]) => `<button type="button" class="vs-css-tab${subTab === id ? " active" : ""}" data-css-tab="${id}">${l}</button>`).join("")}</div>
      ${body}`;
  }

  function headerHtml() {
    const tree = info.tree || [];
    const curPath = JSON.stringify(info.css_path || []);
    const treeHtml = tree.length > 1 ? `
      <details class="vs-css-tree"${pickedPath ? " open" : ""}><summary>Tree · ${tree.length} nodes</summary>
        ${tree.map(n => `<div class="vs-css-node${JSON.stringify(n.path) === curPath ? " active" : ""}" style="padding-left:${6 + n.depth * 12}px" data-css-node="${esc(JSON.stringify(n.path))}">${n.is_box ? "▣" : "◦"} ${esc(n.label)}</div>`).join("")}
      </details>` : "";
    const own = isOwnNode();
    return `
      <div class="vs-card">
        <div class="vs-card-h">${esc(info.label)} ${info.bound ? (info.bound_root ? `<span class="vs-tag" title="Stylesheet bound to ${esc(info.bound_root)}">via ${esc(info.bound_root)}</span>` : "") : (info.brand_css ? `<span class="vs-tag" title="brand.css exists in project; bind via Sheet tab">brand.css (unbound)</span>` : `<span class="vs-tag">no stylesheet</span>`)}</div>
        ${treeHtml}
        <div class="vs-css-chips">
          ${(info.classes || []).map(c => `<span class="vs-css-chip">.${esc(c)}<button type="button" data-css-rmclass="${esc(c)}" title="Remove class">×</button></span>`).join("")}
          <input id="vs-css-addclass" class="vs-input vs-css-chip-in" placeholder="+ class" list="vs-css-classlist">
        </div>
        <div class="vs-row">
          <div class="vs-field" style="flex:1"><label>id</label><input id="vs-css-id" class="vs-input" value="${esc(info.id || "")}" placeholder="none"></div>
        </div>
        <div class="vs-row vs-css-states">
          ${STATES.map(s => `<button type="button" class="vs-mini${(info.states || []).includes(s) ? " active" : ""}" data-css-state="${s}" title="Preview :${s}">:${s}</button>`).join("")}
        </div>
        <div class="vs-hint">${own ? "Classes and id are written to the code." : "Classes and id preview here; pick the object by its name to write them, or edit its rule."}</div>
      </div>`;
  }

  function rulesHtml() {
    const rules = (info.rules || []).slice().reverse();
    const ruleHtml = rules.map(r => {
      const inline = r.selector.startsWith("style=");
      return `
        <div class="vs-css-rule">
          <div class="vs-css-sel">${esc(r.selector)}${r.media ? ` <span class="vs-tag">@media ${esc(r.media)}</span>` : ""} <span class="vs-css-spec">${esc((r.specificity || []).join(","))}</span></div>
          ${(r.declarations || []).map(d => `
            <div class="vs-css-decl${d.active === false ? " overridden" : ""}">
              <span class="vs-css-prop">${esc(d.prop)}</span>:
              <input class="vs-css-val" value="${esc(d.value)}" data-css-sel="${esc(inline ? "" : r.selector)}" data-css-prop="${esc(d.prop)}" data-css-inline="${inline ? 1 : 0}" spellcheck="false">
              <button type="button" class="vs-css-x" data-css-del-sel="${esc(inline ? "" : r.selector)}" data-css-del-prop="${esc(d.prop)}" data-css-inline="${inline ? 1 : 0}" title="Remove">×</button>
            </div>`).join("")}
        </div>`;
    }).join("") || `<div class="vs-hint">No rule matches this node yet.</div>`;
    return `
      <div class="vs-card">
        <div class="vs-card-h">New declaration</div>
        <div class="vs-row">
          <input id="vs-css-new-sel" class="vs-input" style="flex:1.1" value="${esc(info.selector)}" title="Selector">
          <input id="vs-css-new-prop" class="vs-input" style="flex:1" placeholder="property" list="vs-css-props">
        </div>
        <div class="vs-row">
          <input id="vs-css-new-val" class="vs-input" style="flex:1" placeholder="value  (e.g. 0 8px 24px rgba(0,0,0,.4))">
          <button type="button" class="vs-btn primary" id="vs-css-new-add">Add</button>
        </div>
        <datalist id="vs-css-props">${COMMON_PROPS.map(p => `<option value="${p}">`).join("")}</datalist>
        <div class="vs-hint">Values preview as you type; Enter writes them into the stylesheet.</div>
      </div>
      <div class="vs-card">
        <div class="vs-card-h">Matched rules</div>
        ${ruleHtml}
      </div>`;
  }

  function computedHtml() {
    const f = computedFilter.toLowerCase();
    const rows = Object.entries(info.computed || {}).filter(([k, v]) => !f || k.includes(f) || String(v).toLowerCase().includes(f));
    const vars = Object.entries(info.vars || {});
    return `
      <div class="vs-card">
        <div class="vs-card-h">Computed style</div>
        <input id="vs-css-cfilter" class="vs-input" placeholder="Filter" value="${esc(computedFilter)}">
        <div class="vs-css-table">
          ${rows.map(([k, v]) => `<div><span class="vs-css-prop">${esc(k)}</span><span>${swatch(v)}${esc(v)}</span></div>`).join("") || `<div class="vs-hint">Nothing set.</div>`}
        </div>
      </div>
      ${vars.length ? `<div class="vs-card"><div class="vs-card-h">Variables</div>
        <div class="vs-css-table">${vars.map(([k, v]) => `<div><span class="vs-css-prop">${esc(k)}</span><input class="vs-css-val" value="${esc(v)}" data-css-var="${esc(k)}"></div>`).join("")}</div>
        <div class="vs-hint">A variable change is written into <code>:root</code>.</div></div>` : ""}`;
  }

  function swatch(v) {
    const s = String(v);
    if (/^(#[0-9a-f]{3,8}|rgba?\(|hsla?\()/i.test(s.trim())) {
      return `<i class="vs-css-sw" style="background:${esc(s)}"></i>`;
    }
    return "";
  }

  function layoutHtml() {
    const lay = info.layout;
    if (!lay) {
      return `<div class="vs-card"><div class="vs-hint">Not a layout box. Wrap it in an HStack, VStack, Grid or Card to lay it out with flexbox.</div></div>`;
    }
    const p = lay.props || {};
    const comp = info.computed || {};
    const val = (cssName, propName) => comp[cssName] ?? p[propName] ?? "";
    const dir = String(val("flex-direction", "flex_direction") || "column");
    const just = String(val("justify-content", "justify_content") || "center");
    const align = String(val("align-items", "align_items") || "center");
    const wrap = String(val("flex-wrap", "flex_wrap") || "nowrap");
    const ppu = info.px_per_unit || 100;
    const gapPx = Math.round(parseFloat(comp["row-gap"]) || (Number(p.gap) || 0) * ppu);
    const padPx = Math.round(parseFloat(comp["padding-top"]) || (lay.padding?.[0] || 0) * ppu);
    const radPx = Math.round(parseFloat(comp["border-top-left-radius"]) || 0);
    const seg = (prop, cur, opts) => `<div class="vs-css-seg">${opts.map(([v, l]) => `<button type="button" class="vs-mini${cur === v ? " active" : ""}" data-css-set-prop="${prop}" data-css-set-val="${v}">${l}</button>`).join("")}</div>`;
    const kids = (lay.children || []).map(k => `
      <div class="vs-css-kid" draggable="true" data-css-kid="${k.index}"><span class="vs-css-grip">⋮⋮</span> ${esc(k.label)}</div>`).join("");
    return `
      <div class="vs-card">
        <div class="vs-card-h">Flexbox · <code>${esc(info.selector)}</code></div>
        <label class="vs-css-lbl">Direction</label>
        ${seg("flex-direction", dir, [["row", "→ row"], ["column", "↓ column"], ["row-reverse", "← row-rev"], ["column-reverse", "↑ col-rev"]])}
        <label class="vs-css-lbl">Justify</label>
        ${seg("justify-content", just, [["flex-start", "start"], ["center", "center"], ["flex-end", "end"], ["space-between", "between"], ["space-around", "around"], ["space-evenly", "evenly"]])}
        <label class="vs-css-lbl">Align</label>
        ${seg("align-items", align, [["flex-start", "start"], ["center", "center"], ["flex-end", "end"], ["stretch", "stretch"]])}
        <label class="vs-css-lbl">Wrap</label>
        ${seg("flex-wrap", wrap, [["nowrap", "nowrap"], ["wrap", "wrap"]])}
        <div class="vs-slider-row"><span>Gap</span><input type="range" min="0" max="120" step="1" value="${gapPx}" data-css-range="gap"><strong>${gapPx}px</strong></div>
        <div class="vs-slider-row"><span>Padding</span><input type="range" min="0" max="120" step="1" value="${padPx}" data-css-range="padding"><strong>${padPx}px</strong></div>
        <div class="vs-slider-row"><span>Radius</span><input type="range" min="0" max="80" step="1" value="${radPx}" data-css-range="border-radius"><strong>${radPx}px</strong></div>
        <label class="vs-check"><input type="checkbox" id="vs-css-showbox"${showBox ? " checked" : ""}> Box model on the canvas (drag the handles to resize)</label>
      </div>
      <div class="vs-card">
        <div class="vs-card-h">Children · drag to reorder</div>
        <div class="vs-css-kids">${kids || `<div class="vs-hint">No children.</div>`}</div>
        <div class="vs-hint">${isOwnNode() ? "Reordering rewrites the order of the arguments in the code." : "Select the box by its name to reorder its children in the code."}</div>
      </div>`;
  }

  function motionHtml() {
    const comp = info.computed || {};
    const sp = getSpline?.();
    const bez = sp ? `cubic-bezier(${sp.x1}, ${sp.y1}, ${sp.x2}, ${sp.y2})` : "";
    const presets = info.presets || [];
    const cats = [...new Set(presets.map(p => p.category))];
    const kfNames = info.keyframes || [];
    if (kfFrames === null) loadKeyframes(kfName || kfNames[0] || "");
    const frames = kfFrames || [];
    const stop = frames[kfStop];
    return `
      <div class="vs-card">
        <div class="vs-card-h">Transition · <code>${esc(info.selector)}</code></div>
        <div class="vs-hint">Now: <code>${esc(comp["transition"] || comp["transition-property"] ? (comp["transition"] || `${comp["transition-property"]} ${comp["transition-duration"] || ""}`) : "none")}</code></div>
        <div class="vs-row">
          <input id="vs-css-tr-prop" class="vs-input" style="flex:1.2" value="all" list="vs-css-props" title="Property">
          <input id="vs-css-tr-dur" class="vs-input" style="width:58px" value=".3s" title="Duration">
        </div>
        <div class="vs-row">
          <input id="vs-css-tr-ease" class="vs-input" style="flex:1" value="ease-out" list="vs-css-easings" title="Easing">
          <button type="button" class="vs-mini" id="vs-css-tr-bez" title="The Animator's curve (below)">⤳ curve</button>
        </div>
        <datalist id="vs-css-easings">${EASINGS.map(e => `<option value="${esc(e)}">`).join("")}${bez ? `<option value="${esc(bez)}">` : ""}</datalist>
        <div class="vs-row">
          <button type="button" class="vs-btn primary" id="vs-css-tr-set">Set transition</button>
          <button type="button" class="vs-btn" id="vs-css-tr-clear">Remove</button>
        </div>
        <div class="vs-hint">State changes played with <code>transition_class</code> / <code>transition_state</code>, and hover in interactive scenes, use it.</div>
        <div class="vs-row">
          <input id="vs-css-tc-class" class="vs-input" style="flex:1" placeholder="class to add (e.g. active)">
          <button type="button" class="vs-btn" id="vs-css-tc-add">+ transition_class</button>
        </div>
      </div>
      ${animatorHtml()}
      <div class="vs-card">
        <div class="vs-card-h">UI presets · hover to preview, click or drag onto an object</div>
        ${cats.map(c => `<div class="vs-css-lbl">${esc(c)}</div><div class="vs-css-presets">${presets.filter(p => p.category === c).map(p => `<button type="button" class="vs-css-preset" data-css-preset="${esc(p.name)}" title="${esc(p.description)} · ${p.duration}s ${esc(p.easing)}">${esc(p.name)}</button>`).join("")}</div>`).join("")}
      </div>
      <div class="vs-card">
        <div class="vs-card-h">@keyframes</div>
        <div class="vs-row">
          <select id="vs-css-kf-pick" class="vs-select" style="flex:1">
            ${kfNames.map(n => `<option value="${esc(n)}"${n === kfName ? " selected" : ""}>${esc(n)}</option>`).join("")}
            <option value="__new__"${!kfNames.includes(kfName) ? " selected" : ""}>${kfNames.includes(kfName) || !kfName ? "+ new…" : esc(kfName) + " (new)"}</option>
          </select>
          <input id="vs-css-kf-name" class="vs-input" style="width:96px" value="${esc(kfName || "my-anim")}" title="Name">
        </div>
        <div class="vs-css-kf-track" id="vs-css-kf-track" title="Click to add a stop; drag a stop to move it">
          ${frames.map((f, i) => `<div class="vs-css-kf-stop${i === kfStop ? " active" : ""}" style="left:${f.offset * 100}%" data-kf-stop="${i}" title="${Math.round(f.offset * 100)}%"></div>`).join("")}
          <div class="vs-css-kf-head" style="left:${kfScrub * 100}%"></div>
        </div>
        <div class="vs-slider-row"><span>Scrub</span><input type="range" id="vs-css-kf-scrub" min="0" max="1" step="0.01" value="${kfScrub}"><strong>${Math.round(kfScrub * 100)}%</strong></div>
        ${stop ? `
          <div class="vs-row"><span class="vs-css-lbl">Stop</span><input id="vs-css-kf-off" class="vs-input" style="width:60px" value="${Math.round(stop.offset * 100)}%"><button type="button" class="vs-mini danger" id="vs-css-kf-delstop">Delete stop</button></div>
          <textarea id="vs-css-kf-decls" class="vs-code-box" rows="3" spellcheck="false" placeholder="opacity: 0; transform: translateY(24px)">${esc(Object.entries(stop.declarations || {}).map(([k, v]) => `${k}: ${v}`).join(";\n"))}</textarea>` : `<div class="vs-hint">Click the track to add a stop.</div>`}
        <div class="vs-row">
          <button type="button" class="vs-btn primary" id="vs-css-kf-save">Save to stylesheet</button>
          <button type="button" class="vs-btn" id="vs-css-kf-play">+ Play on object</button>
        </div>
      </div>`;
  }

  function animatorHtml() {
    const c = motion.curve;
    const kids = (info.layout?.children || []).length;
    const splits = [["none", "whole"], ["char", "chars"], ["word", "words"], ["line", "lines"], ...(kids ? [["children", `children (${kids})`]] : [])];
    const grid = [0, 0.25, 0.5, 0.75, 1].map(v => `<line x1="${CX(0)}" y1="${CY(v)}" x2="${CX(1)}" y2="${CY(v)}" class="vs-css-cv-grid${v === 0 || v === 1 ? " strong" : ""}"/>`).join("");
    return `
      <div class="vs-card">
        <div class="vs-card-h">Animator · lag &amp; curve</div>
        <label class="vs-css-lbl">Split into</label>
        <div class="vs-css-seg">${splits.map(([v, l]) => `<button type="button" class="vs-mini${motion.split === v ? " active" : ""}" data-css-split="${v}">${l}</button>`).join("")}</div>
        <div class="vs-slider-row"><span>Lag ratio</span><input type="range" id="vs-css-lag" min="0" max="1" step="0.01" value="${motion.lag}"${motion.split === "none" ? " disabled" : ""}><strong>${motion.lag.toFixed(2)}</strong></div>
        <div class="vs-row">
          <div class="vs-field" style="flex:1"><label>Order</label><select id="vs-css-order" class="vs-select"${motion.split === "none" || motion.split === "children" ? " disabled" : ""}>
            ${["forward", "reverse", "center", "edges", "random"].map(o => `<option value="${o}"${motion.order === o ? " selected" : ""}>${o}</option>`).join("")}
          </select></div>
          <div class="vs-field" style="width:84px"><label>Duration (s)</label><input id="vs-css-dur" class="vs-input" value="${esc(motion.duration)}" placeholder="preset"></div>
        </div>
        <label class="vs-check"><input type="checkbox" id="vs-css-usecurve"${motion.useCurve ? " checked" : ""}> Easing from this curve</label>
        <svg id="vs-css-curve" class="vs-css-curve" viewBox="0 0 200 200">
          ${grid}
          <line x1="${CX(0)}" y1="${CY(0)}" x2="${CX(1)}" y2="${CY(1)}" class="vs-css-cv-diag"/>
          <line id="vs-css-cv-l1" x1="${CX(0)}" y1="${CY(0)}" x2="${CX(c.x1)}" y2="${CY(c.y1)}" class="vs-css-cv-arm a"/>
          <line id="vs-css-cv-l2" x1="${CX(1)}" y1="${CY(1)}" x2="${CX(c.x2)}" y2="${CY(c.y2)}" class="vs-css-cv-arm b"/>
          <path id="vs-css-cv-path" d="${bezierPath(c)}" class="vs-css-cv-path"/>
          <circle cx="${CX(0)}" cy="${CY(0)}" r="3" class="vs-css-cv-end"/>
          <circle cx="${CX(1)}" cy="${CY(1)}" r="3" class="vs-css-cv-end"/>
          <circle id="vs-css-cv-h1" cx="${CX(c.x1)}" cy="${CY(c.y1)}" r="6.5" class="vs-css-cv-h a" data-cv-h="1"/>
          <circle id="vs-css-cv-h2" cx="${CX(c.x2)}" cy="${CY(c.y2)}" r="6.5" class="vs-css-cv-h b" data-cv-h="2"/>
          <circle id="vs-css-cv-dot" cx="${CX(0)}" cy="${CY(0)}" r="4" class="vs-css-cv-dot"/>
        </svg>
        <div class="vs-css-presets">${CURVES.map(([n, v]) => `<button type="button" class="vs-css-preset" data-css-curve="${v.join(",")}">${n}</button>`).join("")}</div>
        <div class="vs-row">
          <code id="vs-css-cv-out" class="vs-css-cv-out">${esc(bezierCss(c))}</code>
          <button type="button" class="vs-mini" id="vs-css-cv-play" title="Preview ${esc(motion.last)} with these settings">▶ ${esc(motion.last)}</button>
        </div>
        <div class="vs-row">
          <input id="vs-css-rf-name" class="vs-input" style="flex:1" value="${esc(motion.rfName)}" title="Name of the rate function">
          <button type="button" class="vs-mini" id="vs-css-rf-save" title="Write this curve as a rate_func for any animation">Save as rate_func</button>
        </div>
      </div>`;
  }

  function animatorKwargs() {
    const kw = {};
    if (["char", "word", "line"].includes(motion.split)) {
      kw.by = JSON.stringify(motion.split);
      kw.lag_ratio = String(motion.lag);
      if (motion.order !== "forward") kw.order = JSON.stringify(motion.order);
    } else if (motion.split === "children") {
      kw.lag_ratio = String(motion.lag);
    }
    const d = parseFloat(motion.duration);
    if (Number.isFinite(d) && d > 0) kw.duration = String(d);
    if (motion.useCurve) kw.easing = JSON.stringify(bezierCss(motion.curve));
    return kw;
  }

  function animatorPreviewOpts() {
    const opts = {};
    if (["char", "word", "line"].includes(motion.split)) {
      Object.assign(opts, { by: motion.split, lag_ratio: motion.lag, order: motion.order });
    }
    const d = parseFloat(motion.duration);
    if (Number.isFinite(d) && d > 0) opts.duration = d;
    return opts;
  }

  function sheetHtml() {
    if (ownSheetCache.src !== getSource()) loadOwnSheet().then(() => rerender());
    const text = sheetDraft ?? ownSheetText();
    const selRoot = rootVar();
    const scopeNote = info?.scene_sheet
      ? `Bound on the whole scene with <code>self.set_stylesheet</code>: it styles every object the scene shows, including ones added later.`
      : info?.bound
      ? `Bound on <code>${esc(info.bound_root || selRoot)}</code> (rules apply to its subtree).`
      : `Not yet bound in code.${info?.brand_css ? " (<code>brand.css</code> exists in project.)" : ""}`;
    return `
      <div class="vs-card">
        <div class="vs-card-h">Stylesheet</div>
        <div class="vs-hint">${scopeNote}</div>
        ${!info?.bound ? `
        <div class="vs-field">
          <label>Apply target</label>
          <select id="vs-css-sheet-target" class="vs-select">
            <option value="__scene__">Whole scene, including objects added later (self.set_stylesheet)</option>
            ${selRoot ? `<option value="${esc(selRoot)}">Selected object only (${esc(selRoot)})</option>` : ""}
          </select>
        </div>` : ""}
        <textarea id="vs-css-sheet" class="vs-code-box vs-css-sheet" rows="16" spellcheck="false">${esc(text)}</textarea>
        <div class="vs-row">
          <button type="button" class="vs-btn primary" id="vs-css-sheet-apply">Apply to code</button>
          <button type="button" class="vs-btn" id="vs-css-sheet-revert">Revert</button>
        </div>
        <div class="vs-hint">The canvas previews as you type. Shared sheets (like <code>UI_CSS</code>) stay in front of yours.</div>
      </div>`;
  }

  // The project's own stylesheet text: the literal apply_css is given in the code
  let ownSheetCache = { src: null, text: "" };
  function ownSheetText() {
    return ownSheetCache.text;
  }
  async function loadOwnSheet() {
    const py = getPyodide();
    const src = getSource();
    if (!py || ownSheetCache.src === src) return;
    const raw = await py.runPythonAsync(
      "import json\nfrom datacut.utils.visual_css import stylesheet_from_source\n" +
      `stylesheet_from_source(json.loads(${pyStr(src)}))`
    );
    ownSheetCache = { src, text: String(raw ?? "") };
  }

  async function loadKeyframes(name) {
    kfName = name;
    kfStop = 0;
    const frames = (info?.keyframes_css || {})[name];
    if (frames) {
      kfFrames = frames.map(f => ({ offset: f.offset, declarations: { ...f.declarations } }));
    } else {
      kfFrames = [
        { offset: 0, declarations: { opacity: "0", transform: "translateY(24px)" } },
        { offset: 1, declarations: { opacity: "1", transform: "translateY(0)" } },
      ];
    }
  }

  // ------------------------------------------------------------- events

  function bind(root) {
    if (!info || !info.ok) return;
    root.querySelectorAll("[data-css-tab]").forEach(b => b.addEventListener("click", async () => {
      subTab = b.dataset.cssTab;
      if (subTab === "sheet") await loadOwnSheet();
      rerender();
      redrawOverlay?.();
    }));
    root.querySelectorAll("[data-css-node]").forEach(n => n.addEventListener("click", async () => {
      pickedPath = JSON.parse(n.dataset.cssNode);
      await inspect(true);
      rerender();
      redrawOverlay?.();
    }));

    // Classes, id, states
    root.querySelectorAll("[data-css-rmclass]").forEach(b => b.addEventListener("click", () => {
      setClasses((info.classes || []).filter(c => c !== b.dataset.cssRmclass));
    }));
    const addIn = root.querySelector("#vs-css-addclass");
    addIn?.addEventListener("keydown", e => {
      if (e.key !== "Enter") return;
      const add = addIn.value.trim().replace(/^\./, "").split(/\s+/).filter(Boolean);
      if (add.length) setClasses([...(info.classes || []), ...add.filter(c => !(info.classes || []).includes(c))]);
    });
    root.querySelector("#vs-css-id")?.addEventListener("change", async e => {
      const id = e.target.value.trim().replace(/^#/, "");
      await preview("id", { id });
      if (isOwnNode()) await applyOp({ op: "css_set_id", target: getSelectedObject().var, id });
      else rerender();
    });
    root.querySelectorAll("[data-css-state]").forEach(b => b.addEventListener("click", async () => {
      const s = b.dataset.cssState;
      await preview("state", { state: s, on: !(info.states || []).includes(s) });
      rerender();
    }));

    // Rules
    root.querySelectorAll(".vs-css-val[data-css-prop]").forEach(inp => {
      const sel = inp.dataset.cssSel;
      const prop = inp.dataset.cssProp;
      const inline = inp.dataset.cssInline === "1";
      let t = 0;
      inp.addEventListener("input", () => {
        clearTimeout(t);
        t = setTimeout(() => inline ? preview("inline", { prop, value: inp.value }) : previewRule(sel, prop, inp.value), 160);
      });
      inp.addEventListener("keydown", e => { if (e.key === "Enter") inp.blur(); });
      inp.addEventListener("change", () => commitDecl(sel, prop, inp.value, inline));
    });
    root.querySelectorAll("[data-css-del-prop]").forEach(b => b.addEventListener("click", () => {
      commitDecl(b.dataset.cssDelSel, b.dataset.cssDelProp, "", b.dataset.cssInline === "1");
    }));
    const newVal = root.querySelector("#vs-css-new-val");
    const newAdd = () => {
      const sel = root.querySelector("#vs-css-new-sel").value.trim();
      const prop = root.querySelector("#vs-css-new-prop").value.trim();
      const v = newVal.value.trim();
      if (sel && prop && v) commitRule(sel, prop, v);
    };
    let nt = 0;
    newVal?.addEventListener("input", () => {
      clearTimeout(nt);
      const sel = root.querySelector("#vs-css-new-sel").value.trim();
      const prop = root.querySelector("#vs-css-new-prop").value.trim();
      if (sel && prop) nt = setTimeout(() => previewRule(sel, prop, newVal.value.trim()), 180);
    });
    newVal?.addEventListener("keydown", e => { if (e.key === "Enter") newAdd(); });
    root.querySelector("#vs-css-new-add")?.addEventListener("click", newAdd);

    // Computed
    const cf = root.querySelector("#vs-css-cfilter");
    cf?.addEventListener("input", () => {
      computedFilter = cf.value;
      const pos = cf.selectionStart;
      rerender();
      const again = document.querySelector("#vs-css-cfilter");
      again?.focus();
      again?.setSelectionRange(pos, pos);
    });
    root.querySelectorAll("[data-css-var]").forEach(inp => {
      inp.addEventListener("input", () => previewRule(":root", inp.dataset.cssVar, inp.value));
      inp.addEventListener("change", () => commitRule(":root", inp.dataset.cssVar, inp.value));
    });

    // Layout
    root.querySelectorAll("[data-css-set-prop]").forEach(b => b.addEventListener("click", async () => {
      await previewRule(info.selector, b.dataset.cssSetProp, b.dataset.cssSetVal);
      commitRule(info.selector, b.dataset.cssSetProp, b.dataset.cssSetVal);
    }));
    root.querySelectorAll("[data-css-range]").forEach(r => {
      const prop = r.dataset.cssRange;
      let t = 0;
      r.addEventListener("input", () => {
        r.nextElementSibling.textContent = `${r.value}px`;
        clearTimeout(t);
        t = setTimeout(() => previewRule(info.selector, prop, `${r.value}px`), 40);
      });
      r.addEventListener("change", () => commitRule(info.selector, prop, `${r.value}px`));
    });
    root.querySelector("#vs-css-showbox")?.addEventListener("change", e => {
      showBox = e.target.checked;
      redrawOverlay?.();
    });
    let dragKid = null;
    root.querySelectorAll("[data-css-kid]").forEach(k => {
      k.addEventListener("dragstart", e => {
        dragKid = Number(k.dataset.cssKid);
        e.dataTransfer.effectAllowed = "move";
        e.dataTransfer.setData("text/plain", String(dragKid));
      });
      k.addEventListener("dragover", e => { e.preventDefault(); k.classList.add("over"); });
      k.addEventListener("dragleave", () => k.classList.remove("over"));
      k.addEventListener("drop", e => {
        e.preventDefault();
        k.classList.remove("over");
        const from = dragKid ?? Number(e.dataTransfer.getData("text/plain"));
        const to = Number(k.dataset.cssKid);
        if (Number.isFinite(from) && from !== to) reorderChild(from, to);
      });
    });

    // Motion
    root.querySelector("#vs-css-tr-bez")?.addEventListener("click", () => {
      root.querySelector("#vs-css-tr-ease").value = bezierCss(motion.curve);
    });
    root.querySelector("#vs-css-tr-set")?.addEventListener("click", () => {
      const p = root.querySelector("#vs-css-tr-prop").value.trim() || "all";
      const d = root.querySelector("#vs-css-tr-dur").value.trim() || ".3s";
      const e = root.querySelector("#vs-css-tr-ease").value.trim() || "ease";
      const existing = String((info.computed || {})["transition"] || "");
      // Add to the list unless that property is already there
      const parts = existing && existing !== "none" && p !== "all"
        ? existing.split(/,(?![^(]*\))/).map(s => s.trim()).filter(s => s && !s.startsWith(p + " ") && !s.startsWith("all "))
        : [];
      parts.push(`${p} ${d} ${e}`);
      commitRule(info.selector, "transition", parts.join(", "));
    });
    root.querySelector("#vs-css-tr-clear")?.addEventListener("click", () => commitRule(info.selector, "transition", ""));
    root.querySelector("#vs-css-tc-add")?.addEventListener("click", () => {
      const cls = root.querySelector("#vs-css-tc-class").value.trim().replace(/^\./, "");
      const target = getSelectedObject()?.var;
      if (!cls || !target) return showToast?.("Pick a named object and a class.", 2400);
      applyOp({ op: "add_animation", target, animation: "transition_class", args: [], anim_kwargs: { add: JSON.stringify(cls) } });
    });
    root.querySelectorAll("[data-css-preset]").forEach(b => {
      const name = b.dataset.cssPreset;
      b.addEventListener("mouseenter", () => { motion.last = name; playPresetPreview(name); });
      b.addEventListener("mouseleave", stopPresetPreview);
      b.addEventListener("click", () => {
        stopPresetPreview();
        const target = getSelectedObject()?.var;
        if (!target) return showToast?.("Select a named object first.", 2400);
        motion.last = name;
        applyOp({
          op: "add_animation", target, animation: "ui_animate", args: [JSON.stringify(name)],
          anim_kwargs: animatorKwargs(),
        });
      });
      b.draggable = true;
      b.addEventListener("dragstart", e => {
        stopPresetPreview();
        // Dropped on a canvas object: the editor's animation drop applies it there
        const payload = { kind: "anim", name: "ui_animate", extra: [JSON.stringify(name), ...Object.entries(animatorKwargs()).map(([k, v]) => `${k}=${v}`)] };
        setDragPayload?.(payload);
        e.dataTransfer.effectAllowed = "copy";
        e.dataTransfer.setData("text/plain", JSON.stringify(payload));
      });
    });

    // Animator: split, lag, order, duration, curve
    root.querySelectorAll("[data-css-split]").forEach(b => b.addEventListener("click", () => {
      motion.split = b.dataset.cssSplit;
      rerender();
    }));
    const lag = root.querySelector("#vs-css-lag");
    lag?.addEventListener("input", () => {
      motion.lag = Number(lag.value);
      lag.nextElementSibling.textContent = motion.lag.toFixed(2);
    });
    lag?.addEventListener("change", () => playPresetPreview(motion.last, true));
    root.querySelector("#vs-css-order")?.addEventListener("change", e => {
      motion.order = e.target.value;
      playPresetPreview(motion.last, true);
    });
    root.querySelector("#vs-css-dur")?.addEventListener("change", e => { motion.duration = e.target.value.trim(); });
    root.querySelector("#vs-css-usecurve")?.addEventListener("change", e => { motion.useCurve = e.target.checked; });
    root.querySelector("#vs-css-cv-play")?.addEventListener("click", () => playPresetPreview(motion.last, true));
    root.querySelector("#vs-css-rf-name")?.addEventListener("change", e => {
      motion.rfName = e.target.value.trim().replace(/[^\w]/g, "_") || "ui_ease";
    });
    root.querySelector("#vs-css-rf-save")?.addEventListener("click", () => {
      const c = motion.curve;
      applyOp({ op: "add_custom_rate_func", name: motion.rfName, x1: c.x1, y1: c.y1, x2: c.x2, y2: c.y2 });
    });
    const syncCurve = () => {
      const c = motion.curve;
      const q = id => root.querySelector(id);
      q("#vs-css-cv-path")?.setAttribute("d", bezierPath(c));
      q("#vs-css-cv-h1")?.setAttribute("cx", CX(c.x1)); q("#vs-css-cv-h1")?.setAttribute("cy", CY(c.y1));
      q("#vs-css-cv-h2")?.setAttribute("cx", CX(c.x2)); q("#vs-css-cv-h2")?.setAttribute("cy", CY(c.y2));
      q("#vs-css-cv-l1")?.setAttribute("x2", CX(c.x1)); q("#vs-css-cv-l1")?.setAttribute("y2", CY(c.y1));
      q("#vs-css-cv-l2")?.setAttribute("x2", CX(c.x2)); q("#vs-css-cv-l2")?.setAttribute("y2", CY(c.y2));
      const out = q("#vs-css-cv-out");
      if (out) out.textContent = bezierCss(c);
      const use = q("#vs-css-usecurve");
      if (use) use.checked = true;
      motion.useCurve = true;
    };
    root.querySelectorAll("[data-css-curve]").forEach(b => b.addEventListener("click", () => {
      const [x1, y1, x2, y2] = b.dataset.cssCurve.split(",").map(Number);
      Object.assign(motion.curve, { x1, y1, x2, y2 });
      syncCurve();
      playPresetPreview(motion.last, true);
    }));
    const svg = root.querySelector("#vs-css-curve");
    svg?.querySelectorAll("[data-cv-h]").forEach(h => h.addEventListener("pointerdown", e => {
      e.preventDefault();
      const which = h.dataset.cvH;
      h.setPointerCapture(e.pointerId);
      const move = ev => {
        const r = svg.getBoundingClientRect();
        const sx = (ev.clientX - r.left) / r.width * 200;
        const sy = (ev.clientY - r.top) / r.height * 200;
        // x stays in 0..1 (a function of time); y may overshoot
        const x = Math.min(1, Math.max(0, (sx - 20) / 160));
        const y = Math.min(1.5, Math.max(-0.5, (150 - sy) / 100));
        const snap = v => ev.shiftKey ? Math.round(v * 20) / 20 : Math.round(v * 100) / 100;
        motion.curve[`x${which}`] = snap(x);
        motion.curve[`y${which}`] = snap(y);
        syncCurve();
      };
      const up = () => {
        h.removeEventListener("pointermove", move);
        h.removeEventListener("pointerup", up);
        playPresetPreview(motion.last, true);
      };
      h.addEventListener("pointermove", move);
      h.addEventListener("pointerup", up);
    }));

    // Keyframes
    root.querySelector("#vs-css-kf-pick")?.addEventListener("change", e => {
      const v = e.target.value;
      if (v === "__new__") {
        kfName = root.querySelector("#vs-css-kf-name").value.trim() || "my-anim";
        kfFrames = null;
        loadKeyframes(kfName);
      } else loadKeyframes(v);
      rerender();
    });
    root.querySelector("#vs-css-kf-name")?.addEventListener("change", e => {
      kfName = e.target.value.trim().replace(/[^-\w]/g, "-") || "my-anim";
      rerender();
    });
    const track = root.querySelector("#vs-css-kf-track");
    if (track) {
      let dragging = null;
      track.addEventListener("pointerdown", e => {
        const rect = track.getBoundingClientRect();
        const off = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
        const stopEl = e.target.closest("[data-kf-stop]");
        if (stopEl) {
          kfStop = Number(stopEl.dataset.kfStop);
          dragging = kfStop;
          track.setPointerCapture(e.pointerId);
        } else {
          const before = interpolatedDecls(off);
          kfFrames.push({ offset: Math.round(off * 100) / 100, declarations: before });
          kfFrames.sort((a, b) => a.offset - b.offset);
          kfStop = kfFrames.findIndex(f => f.declarations === before);
          rerender();
        }
      });
      track.addEventListener("pointermove", e => {
        if (dragging === null) return;
        const rect = track.getBoundingClientRect();
        const off = Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width));
        kfFrames[dragging].offset = Math.round(off * 100) / 100;
        const el = track.querySelector(`[data-kf-stop="${dragging}"]`);
        if (el) el.style.left = `${off * 100}%`;
      });
      track.addEventListener("pointerup", () => {
        if (dragging === null) return;
        const moved = kfFrames[dragging];
        kfFrames.sort((a, b) => a.offset - b.offset);
        kfStop = kfFrames.indexOf(moved);
        dragging = null;
        rerender();
        scrubTo(kfScrub);
      });
    }
    const scrub = root.querySelector("#vs-css-kf-scrub");
    scrub?.addEventListener("input", () => {
      kfScrub = Number(scrub.value);
      scrub.nextElementSibling.textContent = `${Math.round(kfScrub * 100)}%`;
      const head = root.querySelector(".vs-css-kf-head");
      if (head) head.style.left = `${kfScrub * 100}%`;
      scrubTo(kfScrub);
    });
    scrub?.addEventListener("change", () => preview("scrub_stop"));
    root.querySelector("#vs-css-kf-off")?.addEventListener("change", e => {
      const v = parseFloat(e.target.value);
      if (!Number.isFinite(v)) return;
      const moved = kfFrames[kfStop];
      moved.offset = Math.min(1, Math.max(0, v / 100));
      kfFrames.sort((a, b) => a.offset - b.offset);
      kfStop = kfFrames.indexOf(moved);
      rerender();
    });
    root.querySelector("#vs-css-kf-delstop")?.addEventListener("click", () => {
      kfFrames.splice(kfStop, 1);
      kfStop = Math.max(0, kfStop - 1);
      rerender();
    });
    root.querySelector("#vs-css-kf-decls")?.addEventListener("input", e => {
      const decls = {};
      for (const part of e.target.value.split(/;(?![^(]*\))/)) {
        const i = part.indexOf(":");
        if (i > 0) decls[part.slice(0, i).trim()] = part.slice(i + 1).trim();
      }
      if (kfFrames[kfStop]) kfFrames[kfStop].declarations = decls;
    });
    root.querySelector("#vs-css-kf-save")?.addEventListener("click", () => {
      const name = (root.querySelector("#vs-css-kf-name")?.value.trim() || kfName || "my-anim").replace(/[^-\w]/g, "-");
      kfName = name;
      applyOp({ op: "css_set_keyframes", name, frames: kfFrames, root: rootVar() });
    });
    root.querySelector("#vs-css-kf-play")?.addEventListener("click", () => {
      const target = getSelectedObject()?.var;
      const name = (root.querySelector("#vs-css-kf-name")?.value.trim() || kfName).replace(/[^-\w]/g, "-");
      if (!target) return showToast?.("Select a named object first.", 2400);
      applyOp({ op: "add_animation", target, animation: "ui_animate", args: [JSON.stringify(name)], anim_kwargs: { duration: "0.6" } });
    });

    // Sheet
    const sheet = root.querySelector("#vs-css-sheet");
    sheet?.addEventListener("input", () => {
      sheetDraft = sheet.value;
      clearTimeout(sheetTimer);
      sheetTimer = setTimeout(() => {
        const full = info.stylesheet || "";
        const own = ownSheetText();
        const text = own && full.includes(own) ? full.replace(own, sheetDraft) : sheetDraft;
        preview("sheet", { css: text });
      }, 220);
    });
    sheet?.addEventListener("keydown", e => {
      if (e.key === "Tab") {
        e.preventDefault();
        const s = sheet.selectionStart;
        sheet.setRangeText("  ", s, sheet.selectionEnd, "end");
      }
    });
    root.querySelector("#vs-css-sheet-apply")?.addEventListener("click", async () => {
      const targetSel = root.querySelector("#vs-css-sheet-target")?.value || rootVar();
      const ok = await applyOp({ op: "css_set_stylesheet", css: sheet.value, root: targetSel });
      if (ok) sheetDraft = null;
    });
    root.querySelector("#vs-css-sheet-revert")?.addEventListener("click", async () => {
      sheetDraft = null;
      await preview("sheet", { css: info.stylesheet || "" });
      rerender();
    });
  }

  function interpolatedDecls(off) {
    const frames = kfFrames || [];
    const prev = frames.filter(f => f.offset <= off).pop() || frames[0];
    return { ...(prev?.declarations || {}) };
  }

  let scrubBusy = false;
  let scrubQueued = null;
  async function scrubTo(p) {
    if (scrubBusy) {
      scrubQueued = p;
      return;
    }
    scrubBusy = true;
    await preview("scrub", { keyframes: kfFrames, p });
    scrubBusy = false;
    if (scrubQueued !== null) {
      const q = scrubQueued;
      scrubQueued = null;
      scrubTo(q);
    }
  }

  function playPresetPreview(name, once = false) {
    stopPresetPreview();
    const preset = (info.presets || []).find(p => p.name === name);
    const opts = animatorPreviewOpts();
    const unit = Number(opts.duration) || Number(preset?.duration) || 0.6;
    // A text animator lasts the lags plus one unit: estimate the units from the glyphs
    const units = opts.by ? Math.max(1, (info.glyphs || {})[opts.by] || 1) : 1;
    const total = Math.max(0.2, unit * (1 + (units - 1) * (opts.lag_ratio || 0))) * 1000;
    const easing = motion.useCurve ? bezierCss(motion.curve) : null;
    const t0 = performance.now();
    let pending = false;
    const dot = document.querySelector("#vs-css-cv-dot");
    const tick = now => {
      const raw = (now - t0) / total;
      if (once && raw > 1.15) {
        stopPresetPreview();
        return;
      }
      const p = Math.min(once ? raw : ((now - t0) % (total + 350)) / total, 1);
      if (dot && motion.useCurve) {
        const y = sampleBezier(motion.curve, p);
        dot.setAttribute("cx", CX(p));
        dot.setAttribute("cy", CY(y));
      }
      if (!pending) {
        pending = true;
        preview("scrub", { keyframes: name, p, easing, opts }).finally(() => { pending = false; });
      }
      presetHoverRaf = requestAnimationFrame(tick);
    };
    presetHoverRaf = requestAnimationFrame(tick);
  }

  // y of a cubic-bezier easing at x (Newton on the x polynomial)
  function sampleBezier(c, x) {
    const bx = t => 3 * (1 - t) * (1 - t) * t * c.x1 + 3 * (1 - t) * t * t * c.x2 + t * t * t;
    const by = t => 3 * (1 - t) * (1 - t) * t * c.y1 + 3 * (1 - t) * t * t * c.y2 + t * t * t;
    let lo = 0, hi = 1, t = x;
    for (let i = 0; i < 30; i++) {
      t = (lo + hi) / 2;
      if (bx(t) < x) lo = t; else hi = t;
    }
    return by(t);
  }

  function stopPresetPreview() {
    if (!presetHoverRaf) return;
    cancelAnimationFrame(presetHoverRaf);
    presetHoverRaf = 0;
    setTimeout(() => preview("scrub_stop"), 30);
  }

  async function setClasses(classes) {
    await preview("classes", { classes });
    if (isOwnNode()) await applyOp({ op: "css_set_classes", target: getSelectedObject().var, classes });
    else rerender();
  }

  async function commitDecl(sel, prop, value, inline) {
    if (inline) {
      await preview("inline", { prop, value });
      if (isOwnNode()) await applyOp({ op: "css_set_inline", target: getSelectedObject().var, prop, value: value || null });
      return;
    }
    if (!sel) return;
    await commitRule(sel, prop, value);
  }

  async function reorderChild(from, to) {
    if (!isOwnNode()) {
      showToast?.("Select the box by its name to reorder its children in the code.", 2800);
      return;
    }
    await applyOp({ op: "css_reorder_child", target: getSelectedObject().var, from_index: from, to_index: to });
  }

  // ------------------------------------------------------------- canvas overlay

  // The box model of the inspected layout box, over the canvas: its border box, padding,
  // margins and children, with handles that resize it (width / height into its rule)
  function overlayHtml(active) {
    if (!active || !showBox || !info?.ok || subTab !== "layout" || !info.layout) return "";
    const { fw, fh, cx = 0, cy = 0 } = getFrame();
    const toPct = (x, y) => [((x - cx) / fw + 0.5) * 100, (0.5 - (y - cy) / fh) * 100];
    const box = (rect, cls, extra = "") => {
      const [l, t] = toPct(rect.center[0] - rect.width / 2, rect.center[1] + rect.height / 2);
      const w = rect.width / fw * 100;
      const h = rect.height / fh * 100;
      return `<div class="${cls}" style="left:${l}%;top:${t}%;width:${w}%;height:${h}%">${extra}</div>`;
    };
    const r = info.rect;
    const [pt, pr, pb, pl] = info.layout.padding || [0, 0, 0, 0];
    const [mt, mr, mb, ml] = info.layout.margin || [0, 0, 0, 0];
    const marginRect = { center: [r.center[0] + (mr - ml) / 2, r.center[1] + (mt - mb) / 2], width: r.width + ml + mr, height: r.height + mt + mb };
    const contentRect = { center: [r.center[0] + (pl - pr) / 2, r.center[1] + (pb - pt) / 2], width: Math.max(0, r.width - pl - pr), height: Math.max(0, r.height - pt - pb) };
    const kids = (info.layout.children || []).map(k => box(k.rect, "vs-css-ov-kid", `<span>${esc(k.label)}</span>`)).join("");
    return `
      <div class="vs-css-ov">
        ${mt || mr || mb || ml ? box(marginRect, "vs-css-ov-margin") : ""}
        ${box(r, "vs-css-ov-border", `
          <div class="vs-css-ov-handle e" data-css-resize="e" title="Drag: width"></div>
          <div class="vs-css-ov-handle s" data-css-resize="s" title="Drag: height"></div>
          <div class="vs-css-ov-handle se" data-css-resize="se" title="Drag: size"></div>
          <span class="vs-css-ov-tag">${esc(info.selector)} · ${Math.round(r.width * (info.px_per_unit || 100))}×${Math.round(r.height * (info.px_per_unit || 100))}</span>`)}
        ${box(contentRect, "vs-css-ov-content")}
        ${kids}
      </div>`;
  }

  function bindOverlay(overlayEl) {
    overlayEl.querySelectorAll("[data-css-resize]").forEach(h => {
      h.addEventListener("pointerdown", e => {
        e.stopPropagation();
        e.preventDefault();
        const dir = h.dataset.cssResize;
        const ovRect = overlayEl.getBoundingClientRect();
        const { fw, fh } = getFrame();
        const ppu = info.px_per_unit || 100;
        const w0 = info.rect.width;
        const h0 = info.rect.height;
        const x0 = e.clientX;
        const y0 = e.clientY;
        const selector = info.selector;
        let last = null;
        let running = null;   // the preview loop in flight
        const move = ev => {
          // A border handle moves one side: the size grows by twice that from the center
          const dw = (ev.clientX - x0) / ovRect.width * fw * 2;
          const dh = (ev.clientY - y0) / ovRect.height * fh * 2;
          const wPx = Math.max(4, Math.round((w0 + dw) * ppu));
          const hPx = Math.max(4, Math.round((h0 + dh) * ppu));
          last = { w: dir.includes("e") ? wPx : null, h: dir.includes("s") ? hPx : null };
          if (running) return;
          running = (async () => {
            // Keep previewing until the latest size has been shown (moves come faster than previews)
            let shown = null;
            while (last && JSON.stringify(last) !== shown) {
              const want = { ...last };
              shown = JSON.stringify(want);
              if (want.w !== null) await previewRule(selector, "width", `${want.w}px`);
              if (want.h !== null) await previewRule(selector, "height", `${want.h}px`);
            }
            running = null;
          })();
        };
        const up = async () => {
          window.removeEventListener("pointermove", move);
          window.removeEventListener("pointerup", up);
          if (!last) return;
          const final = { ...last };
          last = null;
          // A preview still in flight would land on top of the committed size
          if (running) await running;
          if (final.w !== null) await commitRule(selector, "width", `${final.w}px`);
          if (final.h !== null) await commitRule(selector, "height", `${final.h}px`);
        };
        window.addEventListener("pointermove", move);
        window.addEventListener("pointerup", up);
      });
    });
  }

  // A preset dropped on a canvas object (dragged from the Motion tab)
  function presetFromDrop(dataTransfer) {
    return dataTransfer?.getData?.("application/x-manim-ui-preset") || "";
  }

  return {
    html,
    bind,
    overlayHtml,
    bindOverlay,
    presetFromDrop,
    refresh: async () => { await inspect(true); },
    forget: () => { gen++; info = null; infoKey = ""; ownSheetCache = { src: null, text: "" }; },
    isActiveTab: tab => subTab === tab,
  };
}
