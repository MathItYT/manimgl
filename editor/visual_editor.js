// Visual Mode for DataCut Web Editor
// Drag-and-drop Motion Graphics Studio (After Effects / Blender / Figma style)
// 100% lossless round-trip with Python Code Mode via datacut.utils.visual_editor.

import { createParamInspector } from "./visual_params.js";
import { createPenTool } from "./visual_pen.js";
import { createCssPanel } from "./visual_css.js";
import { isDataFilePath, parseDataColumns, chooseChart, buildChartOperation } from "./data_drop.js";
import { narrationTrackHtml, chapterFlagsHtml, bindNarration, refreshPanel, openPanel, isPanelOpen, closePanel } from "./visual_narration.js";

function escHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// Compact SVG icons for the drag-and-drop palette
const ICON_SVGS = {
  Circle: '<circle cx="12" cy="12" r="8" fill="rgba(88,196,221,0.28)" stroke="#58C4DD" stroke-width="2"/>',
  Square: '<rect x="5" y="5" width="14" height="14" fill="rgba(92,208,179,0.28)" stroke="#5CD0B3" stroke-width="2"/>',
  Rectangle: '<rect x="3" y="7" width="18" height="10" fill="rgba(88,196,221,0.25)" stroke="#58C4DD" stroke-width="2"/>',
  RoundedRectangle: '<rect x="3" y="7" width="18" height="10" rx="3.5" fill="rgba(131,193,103,0.25)" stroke="#83C167" stroke-width="2"/>',
  Triangle: '<polygon points="12,4 20,19 4,19" fill="rgba(131,193,103,0.28)" stroke="#83C167" stroke-width="2"/>',
  RegularPolygon: '<polygon points="12,3 19.8,7.5 19.8,16.5 12,21 4.2,16.5 4.2,7.5" fill="rgba(154,114,172,0.28)" stroke="#9A72AC" stroke-width="2"/>',
  Arrow: '<line x1="4" y1="12" x2="18" y2="12" stroke="#FFFF00" stroke-width="2"/><polygon points="21,12 15,8.5 15,15.5" fill="#FFFF00"/>',
  Line: '<line x1="4" y1="18" x2="20" y2="6" stroke="#FFFFFF" stroke-width="2"/>',
  Dot: '<circle cx="12" cy="12" r="4" fill="#FFFF00"/>',
  Text: '<text x="12" y="16.5" text-anchor="middle" fill="#F8FAFC" font-size="13" font-weight="700" font-family="Inter,sans-serif">T</text>',
  Tex: '<text x="12" y="16" text-anchor="middle" fill="#F4D345" font-size="11" font-style="italic" font-family="serif">∑x</text>',
  Typst: '<text x="12" y="16" text-anchor="middle" fill="#5CD0B3" font-size="11" font-weight="700" font-family="monospace">Ty</text>',
  Code: '<polyline points="8,8 4,12 8,16" fill="none" stroke="#9CDCEB" stroke-width="2"/><polyline points="16,8 20,12 16,16" fill="none" stroke="#9CDCEB" stroke-width="2"/>',
  Cube: '<polygon points="12,3 20,7.5 12,12 4,7.5" fill="rgba(88,196,221,0.35)" stroke="#58C4DD" stroke-width="1.5"/><polygon points="4,7.5 12,12 12,21 4,16.5" fill="rgba(41,171,202,0.25)" stroke="#58C4DD" stroke-width="1.5"/><polygon points="20,7.5 12,12 12,21 20,16.5" fill="rgba(28,117,138,0.4)" stroke="#58C4DD" stroke-width="1.5"/>',
  Sphere: '<circle cx="12" cy="12" r="8" fill="rgba(88,196,221,0.22)" stroke="#58C4DD" stroke-width="1.6"/><ellipse cx="12" cy="12" rx="8" ry="3" fill="none" stroke="#58C4DD" stroke-width="1.2" opacity="0.7"/>',
  Torus: '<ellipse cx="12" cy="12" rx="8.5" ry="5" fill="rgba(154,114,172,0.28)" stroke="#CAA3E8" stroke-width="1.8"/><ellipse cx="12" cy="12" rx="3.5" ry="1.8" fill="#0b0f18" stroke="#CAA3E8" stroke-width="1.2"/>',
  Mesh3D: '<polygon points="12,3 20,8 20,16 12,21 4,16 4,8" fill="rgba(99,102,241,0.28)" stroke="#818cf8" stroke-width="1.6"/><line x1="12" y1="3" x2="12" y2="21" stroke="#818cf8" stroke-width="1" opacity="0.7"/><line x1="4" y1="8" x2="20" y2="16" stroke="#818cf8" stroke-width="1" opacity="0.7"/>',
  PointLight: '<circle cx="12" cy="12" r="4" fill="#FDE047"/><g stroke="#FDE047" stroke-width="1.5"><line x1="12" y1="3" x2="12" y2="6"/><line x1="12" y1="18" x2="12" y2="21"/><line x1="3" y1="12" x2="6" y2="12"/><line x1="18" y1="12" x2="21" y2="12"/></g>',
  Axes: '<line x1="4" y1="19" x2="20" y2="19" stroke="#94a3b8" stroke-width="1.8"/><line x1="5" y1="20" x2="5" y2="4" stroke="#94a3b8" stroke-width="1.8"/><path d="M5 17 Q11 6 19 10" fill="none" stroke="#F4D345" stroke-width="1.8"/>',
  NumberLine: '<line x1="2" y1="12" x2="22" y2="12" stroke="#94a3b8" stroke-width="1.8"/><line x1="6" y1="9" x2="6" y2="15" stroke="#58C4DD" stroke-width="1.5"/><line x1="12" y1="9" x2="12" y2="15" stroke="#58C4DD" stroke-width="1.5"/><line x1="18" y1="9" x2="18" y2="15" stroke="#58C4DD" stroke-width="1.5"/>',
  FunctionGraph: '<path d="M3 16 Q8 4 12 12 T21 8" fill="none" stroke="#58C4DD" stroke-width="2.1" stroke-linecap="round"/>',
  ParametricCurve: '<path d="M12 4 C19 4 19 12 12 12 C5 12 5 20 12 20 C19 20 19 12 12 12" fill="none" stroke="#F4D345" stroke-width="1.8"/>',
  ImplicitFunction: '<ellipse cx="12" cy="12" rx="8" ry="5.5" fill="none" stroke="#83C167" stroke-width="1.9" stroke-dasharray="3 1.5"/>',
  HStack: '<rect x="3" y="6" width="5" height="12" rx="1.5" fill="rgba(56,189,248,0.35)" stroke="#38bdf8" stroke-width="1.3"/><rect x="9.5" y="6" width="5" height="12" rx="1.5" fill="rgba(56,189,248,0.35)" stroke="#38bdf8" stroke-width="1.3"/><rect x="16" y="6" width="5" height="12" rx="1.5" fill="rgba(56,189,248,0.35)" stroke="#38bdf8" stroke-width="1.3"/>',
  VStack: '<rect x="4" y="3" width="16" height="5" rx="1.5" fill="rgba(56,189,248,0.35)" stroke="#38bdf8" stroke-width="1.3"/><rect x="4" y="9.5" width="16" height="5" rx="1.5" fill="rgba(56,189,248,0.35)" stroke="#38bdf8" stroke-width="1.3"/><rect x="4" y="16" width="16" height="5" rx="1.5" fill="rgba(56,189,248,0.35)" stroke="#38bdf8" stroke-width="1.3"/>',
  Card: '<rect x="4" y="5" width="16" height="14" rx="3" fill="rgba(99,102,241,0.25)" stroke="#818cf8" stroke-width="1.6"/><line x1="7" y1="10" x2="17" y2="10" stroke="#e2e8f0" stroke-width="1.6"/><line x1="7" y1="14" x2="13" y2="14" stroke="#94a3b8" stroke-width="1.4"/>',
};

// Thumbnails drawn from the mobjects themselves (datacut/utils/editor_thumbnails.py):
// datacut's from docs/mobject_thumbnails.json, a project's own built when first shown
// (animations as frames of them playing, VFX rendered on a few shapes)
const MOBJECT_THUMBNAILS = new Map();
const ANIMATION_THUMBNAILS = new Map();
const VFX_THUMBNAILS = new Map();
let thumbnailsLoading = null;

function loadMobjectThumbnails() {
  if (!thumbnailsLoading) {
    thumbnailsLoading = fetch(new URL("./docs/mobject_thumbnails.json", document.baseURI))
      .then(r => (r.ok ? r.json() : {}))
      .then(data => {
        const sections = [["mobjects", MOBJECT_THUMBNAILS], ["animations", ANIMATION_THUMBNAILS], ["vfx", VFX_THUMBNAILS]];
        for (const [key, map] of sections) {
          for (const [k, v] of Object.entries(data?.[key] || {})) map.set(k, v);
        }
      })
      .catch(() => {});
  }
  return thumbnailsLoading;
}

// A shelf chip's picture: the animation's or VFX's thumbnail, else the plain colored dot
function chipThumb(map, name) {
  const thumb = map.get(name);
  return thumb
    ? thumb.replace("<svg ", '<svg class="vs-chip-thumb" aria-hidden="true" ')
    : '<span class="vs-chip-dot"></span>';
}

function iconForMobject(name) {
  const thumb = MOBJECT_THUMBNAILS.get(name);
  if (thumb) return thumb.replace("<svg ", '<svg class="vs-tile-svg" aria-hidden="true" ');
  const inner = ICON_SVGS[name] || '<rect x="5" y="5" width="14" height="14" rx="3" fill="rgba(148,163,184,0.2)" stroke="#94a3b8" stroke-width="1.6"/>';
  return `<svg class="vs-tile-svg" viewBox="0 0 24 24" aria-hidden="true">${inner}</svg>`;
}

const UI_ICONS = {
  eye: '<svg class="vs-ui-ico" viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M1.5 8s2.5-4.5 6.5-4.5S14.5 8 14.5 8s-2.5 4.5-6.5 4.5S1.5 8 1.5 8z"/><circle cx="8" cy="8" r="2"/></svg>',
  eyeOff: '<svg class="vs-ui-ico" viewBox="0 0 16 16" width="13" height="13" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6.6 3.7A6.5 6.5 0 0 1 8 3.5c4 0 6.5 4.5 6.5 4.5a11 11 0 0 1-1.9 2.4M9.4 9.4a2 2 0 0 1-2.8-2.8M11.6 11.6A6.6 6.6 0 0 1 8 12.5c-4 0-6.5-4.5-6.5-4.5a11.3 11.3 0 0 1 2.9-3.2"/><line x1="2" y1="2" x2="14" y2="14"/></svg>',
  magnet: '<svg class="vs-ui-ico" viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M6 4v8a6 6 0 0 0 12 0V4h-4v8a2 2 0 0 1-4 0V4H6z"/><line x1="6" y1="8" x2="10" y2="8"/><line x1="14" y1="8" x2="18" y2="8"/></svg>',
  rotate: '<svg class="vs-ui-ico" viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M13 8a5 5 0 1 1-1.5-3.6L13 6"/><polyline points="13 2.5 13 6 9.5 6"/></svg>',
  move: '<svg class="vs-ui-ico" viewBox="0 0 16 16" width="12" height="12" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><line x1="8" y1="2" x2="8" y2="14"/><line x1="2" y1="8" x2="14" y2="8"/><polyline points="6 4 8 2 10 4"/><polyline points="6 12 8 14 10 12"/><polyline points="4 6 2 8 4 10"/><polyline points="12 6 14 8 12 10"/></svg>',
  play: '<svg class="vs-ui-ico" viewBox="0 0 16 16" width="12" height="12" fill="currentColor" aria-hidden="true"><polygon points="4,2.5 13.5,8 4,13.5"/></svg>',
  pause: '<svg class="vs-ui-ico" viewBox="0 0 16 16" width="12" height="12" fill="currentColor" aria-hidden="true"><rect x="3.5" y="2.5" width="3.2" height="11" rx="0.8"/><rect x="9.3" y="2.5" width="3.2" height="11" rx="0.8"/></svg>',
};

const QUICK_PALETTE_NAMES = [
  "Circle", "Square", "Rectangle", "RoundedRectangle", "Triangle", "RegularPolygon",
  "Arrow", "Line", "Dot", "Text", "Tex", "Typst", "Code",
  "Axes", "NumberLine", "FunctionGraph", "ParametricCurve", "ImplicitFunction",
  "Cube", "Sphere", "Torus", "Mesh3D", "PointLight", "HStack", "VStack", "Card",
];

const QUICK_ANIMS = [
  { name: "FadeIn", color: "#3b82f6", label: "Fade In" },
  { name: "ShowCreation", color: "#8b5cf6", label: "Draw" },
  { name: "Write", color: "#a855f7", label: "Write" },
  { name: "GrowFromCenter", color: "#06b6d4", label: "Grow" },
  { name: "Indicate", color: "#eab308", label: "Indicate" },
  { name: "Flash", color: "#f59e0b", label: "Flash" },
  { name: "Rotate", color: "#10b981", label: "Rotate" },
  { name: "animate.shift", color: "#14b8a6", label: "Move", extra: ["RIGHT * 2"] },
  { name: "animate.scale", color: "#0ea5e9", label: "Scale", extra: ["1.5"] },
  { name: "FadeOut", color: "#f97316", label: "Fade Out" },
  { name: "Uncreate", color: "#ef4444", label: "Uncreate" },
  { name: "CameraShake", color: "#ec4899", label: "Cam Shake", target: "self.frame" },
];

export function createVisualEditor({
  leftDockEl,
  rightDockEl,
  bottomDockEl,
  canvasOverlayEl,
  canvasEl,
  getPyodide,
  getSource,
  getActiveFilePath,
  getProjectPythonSources,
  getAvailableFonts,
  ensureFontLoaded,
  setSource,
  getSelectedSceneName,
  runPreview,
  setStatus,
  showToast,
  jumpTimelineToLine,
  seekTimelineToTime,
  isSceneRunning,
  toggleTimelinePlayback,
  // A data file dropped on the canvas: files from outside are imported into the project
  // (resolving to their project paths), and a project file's text is read for its columns
  importDataFiles = null,
  readProjectText = null,
  // Narration: recording, Whisper transcripts, picking words (editor/narration.js)
  narration = null,
}) {
  let catalog = null;
  let customClasses = { mobjects: [], animations: [], vfx: [], tasks: [], modifiers: [], materials: [] };
  let pluginCatalog = { mobjects: [], animations: [], inspectorWidgets: [] };
  let model = null;
  let liveLayout = { objects: [], frame_width: 14.222, frame_height: 8.0 };
  let isActive = false;
  let autoPreview = true;
  let snapGrid = true;
  let shelfTab = "objects"; // objects | anims | vfx | scripts
  let shelfSearch = "";
  let selected = { type: "camera", id: "self.frame" }; // object | camera | vfx | step | script
  let selectedSubPath = []; // e.g. [] for `eq`, [2] for `eq[2]`, [2, 0] for `eq[2][0]`
  let multiSelected = []; // [{ varName, subPath }] when selecting multiple mobjects (Shift/Ctrl+Click)
  let hoveredHit = null; // { varName, subPath, label, uv }
  let isTimelinePlaying = false;
  let morphPairs = []; // [{ src_idx, dst_idx, transform, path_arc, path_func }]
  let morphPendingSrc = null;
  let morphSrcVar = null;
  let morphDstVar = null;
  let morphMode = "manual";
  let morphFromCopy = false;
  let morphPathArcDeg = 0;
  let morphPathFunc = "straight_path";
  let morphPairTr = "ReplacementTransform";
  let morphRunTime = "1.2";
  let morphRateFunc = "smooth";
  let morphFadeUnmatched = true;
  let graphParentAxis = "__auto__"; // "__auto__" | "" (Standalone) | axis varName
  let graphExprInput = "";
  let splinePts = { name: "custom_ease", x1: 0.25, y1: 0.1, x2: 0.25, y2: 1.0 };
  let inspectorSection = "style"; // style | transform | keyframe | vfx | material | expr | reactive | script
  let insertAfterLineno = null;
  let insertMode = "playhead"; // "end" | "playhead" | "line"
  let continuousBg = true; // Use play_background / schedule for continuous non-blocking timeline
  let defaultAddMode = "add"; // "add" | "fade_in" | "show_creation" | "write"
  let playheadTime = 0;
  let liveDuration = 0;
  let pxPerSec = 90;
  let dragPayload = null; // { kind: 'mobject'|'anim'|'vfx'|'script', ... }
  // An animation waiting for the mobject it turns its own into: {name, target, args, extras}
  let pendingTargetPick = null;
  let isDraggingGizmo = false;
  let isScrubbingRuler = false;
  let liveTrackRaf = 0;
  let liveTrackBusy = false;
  let lastLiveTrackMs = 0;
  let canvasResizeObs = null;
  let wheelScaleAccum = 1.0;
  let wheelScaleBase = 1.0;
  let wheelScaleTimer = 0;
  let wheelScaleTarget = null;
  let wheelScaleMobIdx = -1;
  let wheelScaleAxis = "ALL"; // "ALL" | "X" | "Y" | "Z"
  let wheelRotAccumDeg = 0.0;
  let wheelRotBaseDeg = 0.0;
  let wheelRotTimer = 0;
  let wheelRotTarget = null;
  let wheelRotMobIdx = -1;
  let wheelRotAxis = "Z";
  let rotAxis = "Z"; // Active axis for gizmo drag & default Alt+Wheel ("X" | "Y" | "Z")
  let gizmoMode = "move"; // "move" | "scale" for 3D axis handles
  const heldAxisKeys = new Set();
  let livePreviewBusy = false;
  let pendingLiveMove = null; // { ref, pos }
  let pendingLiveScale = 1.0;
  let pendingLiveScaleAxis = "ALL";
  let pendingLiveRotRad = 0.0;
  let pendingLiveRotAxis = "Z";
  const undoStack = [];
  const redoStack = [];
  const MAX_HISTORY = 80;

  loadMobjectThumbnails().then(() => renderLeftDock?.());
  const thumbnailsRequested = new Set();

  // Thumbnails for classes the shipped ones lack, a project's own: built from the live scene's
  // module, where those classes are, else by name from datacut
  function requestMissingThumbnails(names, map = MOBJECT_THUMBNAILS) {
    const py = getPyodide();
    const missing = names.filter(n => !map.has(n) && !thumbnailsRequested.has(n));
    if (!py || !missing.length) return;
    missing.forEach(n => thumbnailsRequested.add(n));
    py.runPythonAsync(
      "import json\nfrom datacut.scene.timeline import active_timeline\n" +
      "from datacut.utils.editor_thumbnails import thumbnails_json_async\n_tl = active_timeline()\n" +
      `await thumbnails_json_async(json.loads(${JSON.stringify(JSON.stringify(missing))}), _tl.scene if _tl is not None else None)`
    ).then(raw => {
      const got = JSON.parse(String(raw));
      for (const [k, v] of Object.entries(got)) map.set(k, v);
      if (Object.keys(got).length) renderLeftDock();
    }).catch(() => {});
  }

  // Parameters, construction and methods of the selected object, read from datacut's code
  const paramInspector = createParamInspector({
    getPyodide,
    getCatalog: () => catalog,
    getCustomClasses: () => customClasses,
    getModel: () => model,
    findLiveMatchForObj: obj => findLiveMatchForObj(obj),
    getSelectedSubPath: () => selectedSubPath,
    applyOp: op => applyOp(op),
    rerender: () => renderRightDock(),
    redrawOverlay: () => refreshLiveLayout().then(() => renderCanvasOverlay()).catch(() => {}),
    setStatus,
    showToast,
    getAvailableFonts,
    ensureFontLoaded,
  });

  // The pen: PenPaths drawn on the canvas, and the anchors of a selected one edited there
  const penTool = createPenTool({
    getOverlay: () => canvasOverlayEl,
    getFrameSize: () => ({ fw: liveLayout.frame_width || 14.222, fh: liveLayout.frame_height || 8.0 }),
    getSnap: () => snapGrid,
    applyOp: op => applyOp(op),
    getModel: () => model,
    getSelectedObject: () => getSelectedObject(),
    findLiveMatchForObj: obj => findLiveMatchForObj(obj),
    previewArgs: (obj, args, kwargs) => paramInspector.previewArgs(obj, args, kwargs),
    revertPreview: () => paramInspector.revertLive(null),
    getAddMode: () => defaultAddMode,
    setStatus,
    rerender: () => renderAll(),
  });

  // The CSS panel: rules, computed styles, layout, motion and the stylesheet (visual_css.js)
  const cssPanel = createCssPanel({
    getPyodide,
    getSource,
    applyOp: op => applyOp(op),
    getSelectedObject: () => getSelectedObject(),
    getLiveRef: () => findLiveMatchForSelected()?.liveRef || null,
    getSpline: () => splinePts,
    rerender: () => { if (inspectorSection === "css") renderRightDock(); },
    redrawOverlay: () => renderCanvasOverlay(),
    showToast,
    setStatus,
    getFrame: () => ({ fw: liveLayout.frame_width || 14.222, fh: liveLayout.frame_height || 8.0 }),
    setDragPayload: p => { dragPayload = p; },
  });

  async function ensureCatalog() {
    if (catalog) return catalog;
    const py = getPyodide();
    if (!py) return null;
    const raw = await py.runPythonAsync(
      "import json\nfrom datacut.utils.visual_editor import get_visual_catalog\njson.dumps(get_visual_catalog())"
    );
    catalog = JSON.parse(String(raw));
    return catalog;
  }

  function syncOverlayRect() {
    if (!canvasOverlayEl || !canvasEl) return;
    const r = canvasEl.getBoundingClientRect();
    if (r.width > 0 && r.height > 0) {
      canvasOverlayEl.style.width = `${r.width}px`;
      canvasOverlayEl.style.height = `${r.height}px`;
    }
  }

  function getObjectEntryTime(varName) {
    if (!model?.steps?.length) return 0;
    let earliest = null;
    for (const st of model.steps) {
      let touches = false;
      if (st.kind === "add" && (st.targets || []).includes(varName)) touches = true;
      else if (st.kind === "schedule" && st.target === varName && (st.source || "").includes("add(")) touches = true;
      // An animation on it, or one that puts it on screen in another's place (TransformMatchingStrings(a, b) brings in b)
      else if ((st.kind === "play" || st.kind === "play_bg") && (st.animations || []).some(a => a.target === varName || a.enters === varName)) touches = true;
      if (touches) {
        const t = Number(st.start_time || 0);
        if (earliest === null || t < earliest) earliest = t;
      }
    }
    return earliest;
  }

  function getObjectExitTime(varName) {
    if (!model?.steps?.length) return null;
    let exitT = null;
    const entryT = getObjectEntryTime(varName);
    const EXIT_ANIMS = new Set(["FadeOut", "Uncreate", "VFadeOut", "ShrinkToCenter", "FadeOutToPoint"]);
    const REPLACE_ANIMS = new Set([
      "ReplacementTransform", "TransformMatchingStrings", "TransformMatchingShapes",
      "TransformMatchingTex", "FadeTransform", "FadeTransformPieces",
    ]);
    for (const st of model.steps) {
      const sStart = Number(st.start_time || 0);
      const sEnd = Number(st.end_time ?? sStart);
      if (entryT !== null && sEnd < entryT - 0.01) continue;
      if (st.kind === "remove" && (st.targets || []).includes(varName)) {
        exitT = exitT === null ? sStart : Math.min(exitT, sStart);
      } else if (st.kind === "play" || st.kind === "play_bg") {
        // Brand intro/outro with clear=True (default) fades out existing mobjects
        if (st.brand_card && String(st.kwargs?.clear ?? "True") !== "False" && entryT !== null && sStart > entryT + 0.01) {
          exitT = exitT === null ? sStart + 0.6 : Math.min(exitT, sStart + 0.6);
        }
        for (const a of (st.animations || [])) {
          if (a.target === varName && EXIT_ANIMS.has(a.animation)) {
            exitT = exitT === null ? sEnd : Math.min(exitT, sEnd);
          } else if (REPLACE_ANIMS.has(a.animation) && a.target === varName && a.enters !== varName) {
            exitT = exitT === null ? sEnd : Math.min(exitT, sEnd);
          }
        }
      }
    }
    return exitT;
  }

  function isObjVisibleAtPlayhead(obj) {
    if (!obj) return false;
    const entryT = getObjectEntryTime(obj.var);
    if (entryT === null) return Boolean(obj.in_scene);
    if (playheadTime + 0.02 < entryT) return false;
    const exitT = getObjectExitTime(obj.var);
    if (exitT !== null && playheadTime > exitT - 0.02) return false;
    return true;
  }

  function selKey(varName, subPath = []) {
    return `${varName}::${(subPath || []).join(".")}`;
  }

  function currentSelectionItems() {
    if (multiSelected.length) return multiSelected;
    if (selected?.type === "object" && selected.id) {
      return [{ varName: selected.id, subPath: selectedSubPath || [] }];
    }
    return [];
  }

  function isTrackSelected(varName) {
    if (multiSelected.length) return multiSelected.some(s => s.varName === varName);
    return selected?.type === "object" && selected.id === varName;
  }

  function clearObjectSelection() {
    multiSelected = [];
    selected = { type: "camera", id: "self.frame" };
    selectedSubPath = [];
    renderAll();
  }

  function toggleObjectSelection(varName, subPath = []) {
    const items = currentSelectionItems().slice();
    const k = selKey(varName, subPath);
    const idx = items.findIndex(it => selKey(it.varName, it.subPath) === k);
    if (idx >= 0) {
      items.splice(idx, 1);
    } else {
      items.push({ varName, subPath: subPath || [] });
    }
    if (!items.length) {
      clearObjectSelection();
      return;
    }
    if (items.length === 1) {
      multiSelected = [];
      selected = { type: "object", id: items[0].varName };
      selectedSubPath = items[0].subPath || [];
    } else {
      multiSelected = items;
      selected = { type: "object", id: items[0].varName };
      selectedSubPath = items[0].subPath || [];
    }
    if (inspectorSection === "script") inspectorSection = "style";
    renderAll();
  }

  function getSelectedTargetExpr() {
    if (multiSelected.length > 1) {
      const parts = multiSelected.map(s => {
        if (s.subPath?.length) return s.varName + s.subPath.map(i => `[${i}]`).join("");
        const o = (model?.objects || []).find(x => x.var === s.varName);
        return o?.is_collection ? `*${s.varName}` : s.varName;
      });
      return `Group(${parts.join(", ")})`;
    }
    const selObj = getSelectedObject();
    if (!selObj) return "self.frame";
    if (!selectedSubPath.length) return selObj.var;
    return selObj.var + selectedSubPath.map(i => `[${i}]`).join("");
  }

  function combineLiveMatches(matches) {
    const valid = (matches || []).filter(m => m && !m.hidden && m.uv);
    if (!valid.length) return null;
    if (valid.length === 1) return valid[0];
    let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity;
    let x0 = Infinity, y0 = Infinity, z0 = Infinity;
    let x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
    const groupRefs = [];
    const submobjects = [];
    valid.forEach((m, idx) => {
      u0 = Math.min(u0, m.uv[0]);
      v0 = Math.min(v0, m.uv[1]);
      u1 = Math.max(u1, m.uv[2]);
      v1 = Math.max(v1, m.uv[3]);
      const bMin = m.bb_min || m.center || [0, 0, 0];
      const bMax = m.bb_max || m.center || [0, 0, 0];
      x0 = Math.min(x0, bMin[0]); y0 = Math.min(y0, bMin[1]); z0 = Math.min(z0, bMin[2]);
      x1 = Math.max(x1, bMax[0]); y1 = Math.max(y1, bMax[1]); z1 = Math.max(z1, bMax[2]);
      const ref = m.liveRef || [m.index];
      if (ref && typeof ref === "object" && Array.isArray(ref.group)) {
        groupRefs.push(...ref.group);
      } else {
        groupRefs.push(ref);
      }
      submobjects.push({
        sub_path: [idx],
        depth: 1,
        type: m.type || "Mobject",
        hidden: Boolean(m.hidden),
        is_3d: Boolean(m.is_3d),
        center: m.center,
        bb_min: m.bb_min,
        bb_max: m.bb_max,
        uv: m.uv,
        box3d: m.box3d || null,
        liveRef: ref,
      });
    });
    const center = [
      Math.round(((x0 + x1) * 0.5) * 1000) / 1000,
      Math.round(((y0 + y1) * 0.5) * 1000) / 1000,
      Math.round(((z0 + z1) * 0.5) * 1000) / 1000,
    ];
    const bb_min = [Math.round(x0 * 1000) / 1000, Math.round(y0 * 1000) / 1000, Math.round(z0 * 1000) / 1000];
    const bb_max = [Math.round(x1 * 1000) / 1000, Math.round(y1 * 1000) / 1000, Math.round(z1 * 1000) / 1000];
    const is_3d = (z1 - z0) > 1e-3;
    const box3d = is_3d ? projectBox3DFromMinMax(bb_min, bb_max, false) : null;
    return {
      index: valid[0].index,
      type: "Group",
      hidden: false,
      is_3d,
      fixed_in_frame: false,
      center,
      bb_min,
      bb_max,
      uv: [u0, v0, u1, v1],
      box3d,
      liveRef: { group: groupRefs },
      submobjects,
    };
  }

  function findLiveMatchForObj(obj) {
    if (!obj || !liveLayout.objects?.length) return null;
    if (!isObjVisibleAtPlayhead(obj)) return null;
    if (obj.is_collection) {
      // Collect indices already claimed by standalone non-collection objects of the same classes
      const claimedByType = new Map();
      for (const other of (model?.objects || [])) {
        if (!other || other.is_collection || !isObjVisibleAtPlayhead(other)) continue;
        const cls = other.live_class || other.class_name;
        claimedByType.set(cls, (claimedByType.get(cls) || 0) + 1);
      }
      const skipUsed = new Map();
      const avail = liveLayout.objects.filter(l => {
        const used = skipUsed.get(l.type) || 0;
        const quota = claimedByType.get(l.type) || 0;
        if (used < quota) {
          skipUsed.set(l.type, used + 1);
          return false;
        }
        return true;
      });
      let members = [];
      if (Array.isArray(obj.collection_element_classes) && obj.collection_element_classes.length) {
        const pool = avail.slice();
        for (const wantCls of obj.collection_element_classes) {
          const i = pool.findIndex(l => l.type === wantCls);
          if (i >= 0) {
            members.push(pool.splice(i, 1)[0]);
          }
        }
      } else if (obj.collection_uniform_class) {
        members = avail.filter(l => l.type === obj.collection_uniform_class);
      }
      if (!members.length) return null;
      return combineLiveMatches(members);
    }
    const liveClass = o => o.live_class || o.class_name;
    const targetCls = liveClass(obj);
    const sameClassActive = (model?.objects || []).filter(o =>
      !o.is_collection && liveClass(o) === targetCls && isObjVisibleAtPlayhead(o)
    );
    const rank = sameClassActive.findIndex(o => o.var === obj.var);
    if (rank < 0) return null;
    let liveMatches = liveLayout.objects.filter(l => l.type === targetCls);
    if (!liveMatches.length && (targetCls === "Model3D" || targetCls === "ThreeDModel" || targetCls === "Mesh3D")) {
      liveMatches = liveLayout.objects.filter(l => l.type === "Model3D" || l.type === "ThreeDModel" || l.type === "Mesh3D");
    }
    return liveMatches[rank] || null;
  }

  function findLiveMatchForItem(varName, subPath = []) {
    const obj = (model?.objects || []).find(o => o.var === varName);
    const topMatch = findLiveMatchForObj(obj);
    if (!topMatch) return null;
    if (!subPath || !subPath.length) {
      return { ...topMatch, liveRef: topMatch.liveRef || [topMatch.index] };
    }
    const wantKey = subPath.join(".");
    const sub = (topMatch.submobjects || []).find(s => (s.sub_path || []).join(".") === wantKey);
    if (!sub) return { ...topMatch, liveRef: topMatch.liveRef || [topMatch.index] };
    return {
      ...sub,
      index: topMatch.index,
      liveRef: sub.liveRef || [topMatch.index, ...subPath],
      submobjects: topMatch.submobjects,
    };
  }

  function findLiveMatchForSelected() {
    if (multiSelected.length > 1) {
      const resolved = multiSelected.map(s => findLiveMatchForItem(s.varName, s.subPath)).filter(Boolean);
      return combineLiveMatches(resolved);
    }
    const selObj = getSelectedObject();
    if (!selObj) return null;
    return findLiveMatchForItem(selObj.var, selectedSubPath);
  }

  // A box on the canvas, in percent of it, from uv bounds: the part of the thing inside the
  // canvas, both edges clipped, so one partly out of view is boxed where it shows (clipping
  // only the near edge kept its full size and slid the box past what is drawn). At least
  // `minSize` percent, so a sliver or something wholly out of view stays visible at the edge.
  function boxInCanvas(uv, minSize) {
    const [u0, v0, u1, v1] = uv;
    const clip = (x) => Math.max(0, Math.min(100, x * 100));
    let left = clip(Math.min(u0, u1)), right = clip(Math.max(u0, u1));
    let top = clip(Math.min(v0, v1)), bottom = clip(Math.max(v0, v1));
    if (right - left < minSize) {
      left = Math.min(left, 100 - minSize);
      right = left + minSize;
    }
    if (bottom - top < minSize) {
      top = Math.min(top, 100 - minSize);
      bottom = top + minSize;
    }
    return { left, top, width: right - left, height: bottom - top };
  }

  const BOX3D_EDGES = [
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
    [0, 4], [1, 5], [2, 6], [3, 7],
  ];

  const AXIS_META = {
    X: { vec: [1, 0, 0], dim: 0, color: "#ef4444", label: "X" },
    Y: { vec: [0, 1, 0], dim: 1, color: "#22c55e", label: "Y" },
    Z: { vec: [0, 0, 1], dim: 2, color: "#3b82f6", label: "Z" },
  };

  function projectWorldPointToUV(pt, fixedInFrame = false) {
    const cam = liveLayout?.camera;
    if (!cam?.view || !cam?.rescale) return null;
    const [x, y, z] = pt;
    let vx = x, vy = y, vz = z;
    if (!fixedInFrame) {
      const V = cam.view;
      vx = V[0][0] * x + V[0][1] * y + V[0][2] * z + V[0][3];
      vy = V[1][0] * x + V[1][1] * y + V[1][2] * z + V[1][3];
      vz = V[2][0] * x + V[2][1] * y + V[2][2] * z + V[2][3];
    }
    const [rx, ry, rz] = cam.rescale;
    const sx = vx * rx, sy = vy * ry, sz = vz * rz;
    const w = 1.0 - sz;
    if (w <= 1e-3) return null;
    return [(sx / w + 1.0) * 0.5, (1.0 - sy / w) * 0.5];
  }

  function projectBox3DFromMinMax(bbMin, bbMax, fixedInFrame = false) {
    if (!bbMin || !bbMax) return null;
    const [x0, y0, z0] = bbMin;
    const [x1, y1, z1] = bbMax;
    const corners = [
      [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
      [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ];
    const out = corners.map(c => projectWorldPointToUV(c, fixedInFrame));
    return out.filter(Boolean).length >= 2 ? out : null;
  }

  function screenUVToWorldRay(u, v) {
    const cam = liveLayout?.camera;
    if (!cam?.inv_view || !cam?.rescale) return null;
    const [rx, ry, rz] = cam.rescale;
    if (Math.abs(rx) < 1e-8 || Math.abs(ry) < 1e-8 || Math.abs(rz) < 1e-8) return null;
    const ndcX = 2.0 * u - 1.0;
    const ndcY = 1.0 - 2.0 * v;
    const IV = cam.inv_view;
    const mul = (p) => [
      IV[0][0] * p[0] + IV[0][1] * p[1] + IV[0][2] * p[2] + IV[0][3],
      IV[1][0] * p[0] + IV[1][1] * p[1] + IV[1][2] * p[2] + IV[1][3],
      IV[2][0] * p[0] + IV[2][1] * p[1] + IV[2][2] * p[2] + IV[2][3],
    ];
    const origin = mul([0, 0, 1.0 / rz]);
    const p0 = mul([ndcX / rx, ndcY / ry, 0]);
    const raw = [p0[0] - origin[0], p0[1] - origin[1], p0[2] - origin[2]];
    const len = Math.hypot(raw[0], raw[1], raw[2]) || 1;
    const dir = [raw[0] / len, raw[1] / len, raw[2] / len];
    const fRaw = [-IV[0][2], -IV[1][2], -IV[2][2]];
    const flen = Math.hypot(fRaw[0], fRaw[1], fRaw[2]) || 1;
    return { origin, dir, camForward: [fRaw[0] / flen, fRaw[1] / flen, fRaw[2] / flen] };
  }

  function intersectRayPlane(ray, planePoint, planeNormal) {
    if (!ray) return null;
    const denom = ray.dir[0] * planeNormal[0] + ray.dir[1] * planeNormal[1] + ray.dir[2] * planeNormal[2];
    if (Math.abs(denom) < 1e-6) return null;
    const dx = planePoint[0] - ray.origin[0];
    const dy = planePoint[1] - ray.origin[1];
    const dz = planePoint[2] - ray.origin[2];
    const t = (dx * planeNormal[0] + dy * planeNormal[1] + dz * planeNormal[2]) / denom;
    if (!Number.isFinite(t) || t < 0) return null;
    return [
      ray.origin[0] + t * ray.dir[0],
      ray.origin[1] + t * ray.dir[1],
      ray.origin[2] + t * ray.dir[2],
    ];
  }

  function closestPointOnAxisFromRay(ray, axisOrigin, axisDir) {
    if (!ray) return null;
    const d1 = ray.dir;
    const d2 = axisDir;
    const w0 = [
      ray.origin[0] - axisOrigin[0],
      ray.origin[1] - axisOrigin[1],
      ray.origin[2] - axisOrigin[2],
    ];
    const b = d1[0] * d2[0] + d1[1] * d2[1] + d1[2] * d2[2];
    const d = d1[0] * w0[0] + d1[1] * w0[1] + d1[2] * w0[2];
    const e = d2[0] * w0[0] + d2[1] * w0[1] + d2[2] * w0[2];
    const denom = 1.0 - b * b;
    if (denom < 1e-5) return null;
    const t = (e - b * d) / denom;
    if (!Number.isFinite(t)) return null;
    return {
      t,
      point: [
        axisOrigin[0] + t * d2[0],
        axisOrigin[1] + t * d2[1],
        axisOrigin[2] + t * d2[2],
      ],
    };
  }

  function snapWorldCoord(v) {
    return snapGrid ? Math.round(v * 4) / 4 : Math.round(v * 100) / 100;
  }

  function formatCenterCoords(center, is3d) {
    const x = Number(center?.[0] ?? 0).toFixed(2);
    const y = Number(center?.[1] ?? 0).toFixed(2);
    const z = Number(center?.[2] ?? 0);
    if (is3d || Math.abs(z) > 1e-3) {
      return `${x}, ${y}, ${z.toFixed(2)}`;
    }
    return `${x}, ${y}`;
  }

  function box3DEdgesMarkup(box3d, cls) {
    if (!Array.isArray(box3d) || box3d.length < 8) return "";
    let svg = "";
    for (const [a, b] of BOX3D_EDGES) {
      const pa = box3d[a], pb = box3d[b];
      if (!pa || !pb) continue;
      svg += `<line class="${cls}" x1="${(pa[0] * 100).toFixed(2)}" y1="${(pa[1] * 100).toFixed(2)}" x2="${(pb[0] * 100).toFixed(2)}" y2="${(pb[1] * 100).toFixed(2)}"/>`;
    }
    return svg;
  }

  function axisHandlesMarkup(match) {
    if (!match || !match.center || !liveLayout?.camera) return "";
    const c = match.center;
    const fixed = Boolean(match.fixed_in_frame);
    const cUV = projectWorldPointToUV(c, fixed);
    if (!cUV) return "";
    const bbMin = match.bb_min || [c[0] - 0.5, c[1] - 0.5, c[2]];
    const bbMax = match.bb_max || [c[0] + 0.5, c[1] + 0.5, c[2]];
    const maxExt = Math.max(
      Math.abs(bbMax[0] - bbMin[0]),
      Math.abs(bbMax[1] - bbMin[1]),
      Math.abs(bbMax[2] - bbMin[2]),
      0.8
    );
    const handleLen = Math.max(0.7, Math.min(2.4, maxExt * 0.68));
    const cx = cUV[0] * 100, cy = cUV[1] * 100;
    let out = "";
    for (const axisKey of ["X", "Y", "Z"]) {
      const meta = AXIS_META[axisKey];
      const tipWorld = [c[0] + meta.vec[0] * handleLen, c[1] + meta.vec[1] * handleLen, c[2] + meta.vec[2] * handleLen];
      const tipUV = projectWorldPointToUV(tipWorld, fixed);
      if (!tipUV) continue;
      const tx = tipUV[0] * 100, ty = tipUV[1] * 100;
      const dx = tx - cx, dy = ty - cy;
      const screenLen = Math.hypot(dx, dy);
      if (screenLen < 1.6) continue;
      const ux = dx / screenLen, uy = dy / screenLen;
      const px = -uy, py = ux;
      const tipHtml = gizmoMode === "scale"
        ? `<rect class="vs-axis-tip" x="${(tx - 0.9).toFixed(2)}" y="${(ty - 0.9).toFixed(2)}" width="1.8" height="1.8" rx="0.25" fill="${meta.color}" stroke="#0f172a" stroke-width="0.35" vector-effect="non-scaling-stroke"/>`
        : `<polygon class="vs-axis-tip" points="${(tx + ux * 1.35).toFixed(2)},${(ty + uy * 1.35).toFixed(2)} ${(tx - ux * 0.7 + px * 0.85).toFixed(2)},${(ty - uy * 0.7 + py * 0.85).toFixed(2)} ${(tx - ux * 0.7 - px * 0.85).toFixed(2)},${(ty - uy * 0.7 - py * 0.85).toFixed(2)}" fill="${meta.color}" stroke="#0f172a" stroke-width="0.35" vector-effect="non-scaling-stroke"/>`;
      const actionVerb = gizmoMode === "scale" ? `Stretch ${axisKey}` : `Move along ${axisKey}`;
      out += `<g class="vs-axis-hit" data-axis-handle="${axisKey}">` +
        `<title>${actionVerb}</title>` +
        `<line x1="${cx.toFixed(2)}" y1="${cy.toFixed(2)}" x2="${tx.toFixed(2)}" y2="${ty.toFixed(2)}" stroke="transparent" stroke-width="14" vector-effect="non-scaling-stroke"/>` +
        `<line class="vs-axis-shaft" x1="${cx.toFixed(2)}" y1="${cy.toFixed(2)}" x2="${tx.toFixed(2)}" y2="${ty.toFixed(2)}" stroke="${meta.color}" stroke-width="2.2" stroke-linecap="round" vector-effect="non-scaling-stroke"/>` +
        tipHtml +
        `<circle cx="${tx.toFixed(2)}" cy="${ty.toFixed(2)}" r="2.2" fill="transparent"/>` +
        `</g>`;
    }
    return out;
  }

  function updateHoverBox(hit) {
    hoveredHit = hit;
    const el = canvasOverlayEl?.querySelector("#vs-hover-box");
    const svgHover = canvasOverlayEl?.querySelector("#vs-hover-box-3d");
    if (!el) return;
    if (!hit || !hit.uv) {
      el.hidden = true;
      el.classList.remove("is-3d");
      if (svgHover) svgHover.innerHTML = "";
      return;
    }
    const { left, top, width, height } = boxInCanvas(hit.uv, 1.5);
    const has3d = Boolean(hit.is_3d && hit.box3d);
    el.hidden = false;
    el.classList.toggle("is-3d", has3d);
    el.style.left = `${left}%`;
    el.style.top = `${top}%`;
    el.style.width = `${width}%`;
    el.style.height = `${height}%`;
    if (svgHover) {
      svgHover.innerHTML = has3d ? box3DEdgesMarkup(hit.box3d, "vs-box3d-hover-edge") : "";
    }
    const lbl = el.querySelector(".vs-hover-tag");
    if (lbl) lbl.textContent = hit.label;
  }

  function hitTestLiveAtUV(u, v) {
    if (!model?.objects?.length || !liveLayout.objects?.length) return null;
    const padChild = 0.006;
    const padTop = 0.014;
    const contains = (uv, pad) => uv && u >= uv[0] - pad && u <= uv[2] + pad && v >= uv[1] - pad && v <= uv[3] + pad;
    const area = (uv) => Math.max(1e-7, Math.max(0, uv[2] - uv[0]) * Math.max(0, uv[3] - uv[1]));

    const childHits = [];
    const topHits = [];
    for (const obj of model.objects) {
      const m = findLiveMatchForObj(obj);
      if (!m || m.hidden || !contains(m.uv, padTop)) continue;
      topHits.push({
        varName: obj.var,
        subPath: [],
        depth: 0,
        area: area(m.uv),
        label: `${obj.var} (${obj.class_name})`,
        uv: m.uv,
        is_3d: Boolean(m.is_3d),
        box3d: m.box3d || null,
      });
      for (const s of m.submobjects || []) {
        if (s.hidden || !contains(s.uv, padChild)) continue;
        const expr = obj.var + s.sub_path.map(i => `[${i}]`).join("");
        childHits.push({
          varName: obj.var,
          subPath: s.sub_path,
          depth: s.depth || s.sub_path.length,
          area: area(s.uv),
          label: `${expr} (${s.type})`,
          uv: s.uv,
          is_3d: Boolean(s.is_3d),
          box3d: s.box3d || null,
        });
      }
    }

    // Sort all hits (top-level and submobjects) by smallest bounding-box area first,
    // so a graph/dot inside an Axes bounding box wins over the Axes or its axis lines,
    // while smaller submobjects still win over their larger parent container.
    const allHits = [...topHits, ...childHits];
    if (allHits.length) {
      allHits.sort((a, b) => {
        const diff = a.area - b.area;
        if (Math.abs(diff) > 1e-4) return diff;
        return b.depth - a.depth;
      });
      return allHits[0];
    }

    // Fallback: hover any live scene mobject even if not bound to a top-level variable in AST
    const liveOnlyHits = [];
    for (const m of liveLayout.objects) {
      if (!m || m.hidden || !contains(m.uv, padTop)) continue;
      liveOnlyHits.push({
        varName: null,
        liveOnly: true,
        subPath: [],
        depth: 0,
        area: area(m.uv),
        label: m.type || "Mobject",
        uv: m.uv,
        is_3d: Boolean(m.is_3d),
        box3d: m.box3d || null,
      });
    }
    if (liveOnlyHits.length) {
      liveOnlyHits.sort((a, b) => a.area - b.area);
      return liveOnlyHits[0];
    }
    return null;
  }

  function updateGizmoInPlace() {
    if (!canvasOverlayEl || isDraggingGizmo) return;
    syncOverlayRect();
    const selObj = getSelectedObject();
    const match = findLiveMatchForSelected();
    const targetExpr = getSelectedTargetExpr();
    const existing = canvasOverlayEl.querySelector("#vs-gizmo-box");
    const svgSel = canvasOverlayEl.querySelector("#vs-gizmo-box-3d");
    const svgAxes = canvasOverlayEl.querySelector("#vs-gizmo-axes-3d");
    if (!selObj || !match || match.hidden) {
      if (existing) existing.remove();
      if (svgSel) svgSel.innerHTML = "";
      if (svgAxes) svgAxes.innerHTML = "";
      return;
    }
    const { left, top, width, height } = boxInCanvas(match.uv, 2);
    if (!existing || existing.dataset.mob !== targetExpr) {
      renderCanvasOverlay();
      return;
    }
    const has3d = Boolean(match.is_3d && match.box3d);
    existing.classList.toggle("is-3d", has3d);
    existing.style.left = `${left}%`;
    existing.style.top = `${top}%`;
    existing.style.width = `${width}%`;
    existing.style.height = `${height}%`;
    if (svgSel) svgSel.innerHTML = has3d ? box3DEdgesMarkup(match.box3d, "vs-box3d-sel-edge") : "";
    if (svgAxes) {
      svgAxes.innerHTML = axisHandlesMarkup(match);
      bindAxisHandleEvents(svgAxes, existing, selObj, targetExpr);
    }
    const tag = existing.querySelector(".vs-gizmo-tag");
    if (tag) tag.textContent = `${multiSelected.length > 3 ? `${multiSelected.length} selected` : targetExpr} (${formatCenterCoords(match.center, match.is_3d)})`;
  }

  function setPlayingState(playing, busy = Boolean(isSceneRunning?.())) {
    const next = Boolean(playing);
    const isBusy = Boolean(busy);
    isTimelinePlaying = next;
    const pBtn = bottomDockEl?.querySelector("#vs-tl-play-btn");
    // Followed many times a second: the button is touched only when what it shows changes
    const key = `${next ? 1 : 0}${isBusy ? 1 : 0}`;
    if (pBtn && pBtn.dataset.state === key) return;
    if (pBtn) {
      pBtn.dataset.state = key;
      pBtn.disabled = isBusy;
      pBtn.style.opacity = isBusy ? "0.45" : "";
      pBtn.style.cursor = isBusy ? "not-allowed" : "";
      pBtn.innerHTML = next ? UI_ICONS.pause : UI_ICONS.play;
      pBtn.title = isBusy
        ? "Running scene… Wait until it finishes to play/pause"
        : (next ? "Pause scene timeline" : "Play scene timeline");
      pBtn.setAttribute("aria-label", isBusy ? "Running scene" : (next ? "Pause" : "Play"));
    }
  }

  // The Python side of live tracking, looked up once: calling it straight from here spares
  // compiling a snippet of Python on every tick
  let liveTickFn = null;
  let liveTickPy = null;
  let liveLayoutSignature = "";
  let lastDetailedLayoutMs = 0;

  function getLiveTickFn(py) {
    if (liveTickFn && liveTickPy === py) return liveTickFn;
    try {
      liveTickFn?.destroy?.();
    } catch (_) {}
    liveTickFn = py.pyimport("datacut.utils.visual_editor").live_editor_tick;
    liveTickPy = py;
    return liveTickFn;
  }

  // `detailed`: the whole layout, submobjects included, whatever the scene is doing; else, as
  // live tracking asks, a light one while the scene moves and a detailed one once it is
  // still and has changed
  async function refreshLiveLayout({ detailed = true } = {}) {
    const py = getPyodide();
    if (!py) return;
    try {
      const wantLayout = detailed || isActive;
      const raw = getLiveTickFn(py)(wantLayout, liveLayoutSignature, detailed);
      const res = JSON.parse(String(raw));
      liveLayoutSignature = res.signature || "";
      if (res.layout) {
        liveLayout = res.layout;
        if (res.layout.detailed) lastDetailedLayoutMs = performance.now();
      }
      liveLayout.timeline_time = res.timeline_time;
      liveLayout.timeline_playing = res.timeline_playing;
      const isBusy = Boolean(isSceneRunning?.());
      // Playing: the construct pass, the past playing back, or now running on by itself
      const nowPlaying = isBusy || Boolean(res.timeline_playing) || Boolean(res.live_moving);
      setPlayingState(nowPlaying, isBusy);
      if (!isScrubbingRuler && typeof res.timeline_time === "number" && Number.isFinite(res.timeline_time)) {
        const t = Math.max(0, res.timeline_time);
        if (typeof res.timeline_duration === "number" && res.timeline_duration > 0) {
          liveDuration = res.timeline_duration;
        } else if (t > liveDuration) {
          liveDuration = t;
        }
        if (Math.abs(t - playheadTime) > 0.015) {
          playheadTime = t;
          const ph = bottomDockEl?.querySelector("#vs-playhead");
          if (ph) ph.style.left = `${Math.round(t * pxPerSec)}px`;
          const tm = bottomDockEl?.querySelector(".vs-tl-time");
          if (tm && model) {
            const totalDur = Math.max(Number(model.total_duration || 0), liveDuration, t);
            tm.textContent = `${t.toFixed(2)}s / ${totalDur.toFixed(1)}s`;
          }
        }
      }
    } catch (_) {}
  }

  let lastHoverUV = null;
  let canvasPointerDownPos = null;
  let canvasDidDrag = false;

  function startLiveTracking() {
    if (liveTrackRaf) return;
    const tick = (now) => {
      if (!isActive) {
        liveTrackRaf = 0;
        return;
      }
      liveTrackRaf = requestAnimationFrame(tick);
      if (liveTrackBusy || isDraggingGizmo || wheelScaleTarget !== null || wheelRotTarget !== null || (now - lastLiveTrackMs) < 33) return;
      lastLiveTrackMs = now;
      liveTrackBusy = true;
      // A still scene is looked at in detail again now and then, for what changes it without
      // its clock, its camera or its mobjects changing, the scene's own mouse handling say
      refreshLiveLayout({ detailed: (now - lastDetailedLayoutMs) > 1500 && !isTimelinePlaying })
        .then(() => {
          if (isActive && !isDraggingGizmo) {
            updateGizmoInPlace();
            if (lastHoverUV && !dragPayload && !pendingTargetPick) {
              updateHoverBox(hitTestLiveAtUV(lastHoverUV.u, lastHoverUV.v));
            }
          }
        })
        .finally(() => { liveTrackBusy = false; });
    };
    liveTrackRaf = requestAnimationFrame(tick);
  }

  function stopLiveTracking() {
    if (liveTrackRaf) {
      cancelAnimationFrame(liveTrackRaf);
      liveTrackRaf = 0;
    }
    liveTrackBusy = false;
  }

  function allMobjects() {
    const seen = new Set();
    const out = [];
    for (const m of [...(customClasses.mobjects || []), ...(pluginCatalog.mobjects || []), ...(catalog?.mobjects || [])]) {
      if (!m?.name || seen.has(m.name)) continue;
      seen.add(m.name);
      out.push(m);
    }
    return out;
  }
  function allAnimations() {
    const seen = new Set();
    const out = [];
    for (const a of [...(customClasses.animations || []), ...(pluginCatalog.animations || []), ...(catalog?.animations || [])]) {
      if (!a?.name || seen.has(a.name)) continue;
      seen.add(a.name);
      out.push(a);
    }
    return out;
  }
  function allVfx() {
    const seen = new Set();
    const out = [];
    for (const v of [...(customClasses.vfx || []), ...(pluginCatalog.vfx || []), ...(catalog?.vfx || [])]) {
      if (!v?.name || seen.has(v.name)) continue;
      seen.add(v.name);
      out.push(v);
    }
    return out;
  }

  async function refreshCustomClasses() {
    const py = getPyodide();
    if (!py) return;
    try {
      const baseSources = typeof getProjectPythonSources === "function"
        ? getProjectPythonSources()
        : { [typeof getActiveFilePath === "function" ? getActiveFilePath() : "main.py"]: getSource() };
      const pluginSources = window.__datacutPlugins?.getPluginPythonSources?.() || {};
      const sourcesByPath = { ...pluginSources, ...baseSources };
      const activePath = typeof getActiveFilePath === "function" ? getActiveFilePath() : "main.py";
      const raw = await py.runPythonAsync(
        "import json\n" +
        "from datacut.utils.visual_editor import discover_custom_classes\n" +
        `json.dumps(discover_custom_classes(json.loads(${JSON.stringify(JSON.stringify(sourcesByPath))}), json.loads(${JSON.stringify(JSON.stringify(activePath))})))`
      );
      const next = JSON.parse(String(raw));
      if (JSON.stringify(next) !== JSON.stringify(customClasses)) paramInspector.invalidate();
      customClasses = next;
    } catch (_) {}
  }

  async function refreshModel() {
    const py = getPyodide();
    if (!py) {
      if (leftDockEl) leftDockEl.innerHTML = `<div class="vs-empty">Loading studio…</div>`;
      return;
    }
    try {
      await ensureCatalog();
      await refreshCustomClasses();
      const source = getSource();
      const sceneName = getSelectedSceneName() || null;
      const raw = await py.runPythonAsync(
        "import json\n" +
        "from datacut.utils.visual_editor import parse_scene_visual_model\n" +
        `json.dumps(parse_scene_visual_model(json.loads(${JSON.stringify(JSON.stringify(source))}), json.loads(${JSON.stringify(JSON.stringify(sceneName))})))`
      );
      model = JSON.parse(String(raw));
      if (selected.type === "object" && !model.objects.some(o => o.var === selected.id)) {
        selected = model.objects.length
          ? { type: "object", id: model.objects[0].var }
          : { type: "camera", id: "self.frame" };
      }
      await refreshLiveLayout();
      renderAll();
    } catch (err) {
      console.error("[visual editor]", err);
      if (rightDockEl) rightDockEl.innerHTML = `<div class="vs-empty">Parse error: ${escHtml(err.message || err)}</div>`;
    }
  }

  // The code naming a canvas hit: sq, or one of its parts, sq[0][1]
  function hitExpr(hit) {
    return hit.varName + (hit.subPath || []).map(i => `[${i}]`).join("");
  }

  // What a dragged animation or VFX would land on at a canvas point: the whole object,
  // or with Alt (deep) the part of it under the pointer, as a click selects
  function dropHitAt(u, v, deep = false) {
    const hit = hitTestLiveAtUV(u, v);
    if (!hit || deep || !hit.subPath?.length) return hit;
    const obj = model.objects.find(o => o.var === hit.varName);
    const m = obj && findLiveMatchForObj(obj);
    return { ...hit, subPath: [], depth: 0, label: `${hit.varName} (${obj?.class_name || "?"})`, uv: m?.uv || hit.uv };
  }

  function applyVfxTo(target, name, extras = {}) {
    const spec = allVfx().find(v => v.name === name);
    const kw = {};
    (spec?.params || []).forEach(p => { if (p.default !== null && p.type !== "code") kw[p.name] = p.type === "enum" ? JSON.stringify(p.default) : (p.type === "bool" ? (p.default ? "True" : "False") : String(p.default)); });
    return applyOp({
      op: "add_vfx",
      target,
      preset: name,
      kwargs: kw,
      import_from: spec?.import_from || null,
      import_name: spec?.import_from ? spec.name : null,
      ...extras,
    });
  }

  // An animation on `target`. One that turns its mobject into another (Transform...) asks
  // for that other one first: the next object clicked on the canvas, or in the layers
  function applyAnimationTo(target, name, args, extras = {}) {
    const spec = allAnimations().find(a => a.name === name);
    const needsOther = (args || []).some(a => String(a).includes("{other}"));
    // With nothing else on screen to click, the Python side turns it into a moved copy
    const base = String(target || "").split("[")[0];
    const others = (model?.objects || []).some(o => !o.is_external && o.var !== base);
    if (needsOther && others && target && !target.startsWith("self.")) {
      pendingTargetPick = { name, target, args: [...args], extras, spec };
      setStatus?.(`${name}: click the object ${target} turns into · Esc to cancel`);
      renderCanvasOverlay();
      return Promise.resolve(false);
    }
    return applyOp({
      op: "add_animation",
      target,
      animation: name,
      args: args || [],
      requires_type: spec?.requires_type || null,
      ...getTargetCompatInfo(target),
      import_from: spec?.import_from || null,
      import_name: spec?.import_from ? spec.name : null,
      ...extras,
    });
  }

  function completeTargetPick(otherExpr) {
    const pick = pendingTargetPick;
    if (!pick) return;
    if (otherExpr === pick.target) {
      showToast?.(`Pick an object other than ${pick.target}`, 1800);
      return;
    }
    pendingTargetPick = null;
    const args = pick.args.map(a => String(a).split("{other}").join(otherExpr));
    applyAnimationTo(pick.target, pick.name, args, pick.extras).then(ok => {
      if (ok) showToast?.(`${pick.name}(${pick.target}, ${otherExpr})`, 1800);
    });
    renderCanvasOverlay();
  }

  function cancelTargetPick() {
    if (!pendingTargetPick) return false;
    pendingTargetPick = null;
    setStatus?.("Canceled");
    renderCanvasOverlay();
    return true;
  }

  function getTargetCompatInfo(targetVar) {
    const obj = (model?.objects || []).find(o => o.var === targetVar);
    if (!obj) return {};
    const customMob = (customClasses.mobjects || []).find(m => m.name === obj.class_name);
    if (!customMob) return {};
    return {
      target_is_vmobject: customMob.is_vmobject,
      target_bases: customMob.bases || [],
    };
  }

  async function applyOp(op) {
    const py = getPyodide();
    if (!py) {
      showToast?.("Wait for Pyodide to finish loading.", 2200);
      return false;
    }
    const payload = {
      ...op,
      scene_name: getSelectedSceneName() || model?.active_scene || null,
    };
    if (payload.continuous === undefined) {
      payload.continuous = continuousBg;
    }
    if (payload.after_lineno === undefined && payload.insert_at_time === undefined) {
      if (insertMode === "line" && insertAfterLineno !== null) {
        payload.after_lineno = insertAfterLineno;
      } else if (insertMode === "playhead") {
        payload.insert_at_time = Math.round(playheadTime * 100) / 100;
      }
    }
    try {
      const raw = await py.runPythonAsync(
        "import json\n" +
        "from datacut.utils.visual_editor import apply_visual_operation\n" +
        `json.dumps(apply_visual_operation(json.loads(${JSON.stringify(JSON.stringify(getSource()))}), json.loads(${JSON.stringify(JSON.stringify(payload))})))`
      );
      const res = JSON.parse(String(raw));
      if (!res.ok) {
        showToast?.(res.error || "Edit rejected.", 3500);
        setStatus?.(res.error || "Edit rejected.");
        return false;
      }
      const prevSource = getSource();
      if (prevSource !== res.source) {
        undoStack.push(prevSource);
        if (undoStack.length > MAX_HISTORY) undoStack.shift();
        redoStack.length = 0;
      }
      paramInspector.forgetLive();
      cssPanel.forget();
      setSource(res.source);
      model = res.model;
      renderAll();
      if (autoPreview && typeof runPreview === "function") {
        const animOps = new Set(["add_object", "add_animation", "set_clip_start_time", "set_play_duration"]);
        let previewOpts = {};
        if (animOps.has(payload.op)) {
          const fromT = typeof payload.insert_at_time === "number"
            ? payload.insert_at_time
            : (typeof payload.start_time === "number" ? payload.start_time : playheadTime);
          previewOpts = { fromTime: Math.max(0, Number(fromT) || 0) };
        }
        Promise.resolve(runPreview(previewOpts)).then(() => refreshLiveLayout().then(() => {
          renderCanvasOverlay();
          if (inspectorSection === "css") {
            cssPanel.forget();
            renderRightDock();
          }
        }));
      }
      return true;
    } catch (err) {
      console.error("[visual editor op]", err);
      showToast?.("Error: " + (err.message || err), 3500);
      return false;
    }
  }

  function clientToManimWorld(clientX, clientY) {
    const rect = canvasEl.getBoundingClientRect();
    const u = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(rect.width, 1)));
    const v = Math.max(0, Math.min(1, (clientY - rect.top) / Math.max(rect.height, 1)));
    const fw = liveLayout.frame_width || 14.222;
    const fh = liveLayout.frame_height || 8.0;
    let x = (u - 0.5) * fw;
    let y = (0.5 - v) * fh;
    if (snapGrid) {
      x = Math.round(x * 4) / 4;
      y = Math.round(y * 4) / 4;
    } else {
      x = Math.round(x * 100) / 100;
      y = Math.round(y * 100) / 100;
    }
    return { x, y, u, v };
  }

  function getSelectedObject() {
    if (!model || selected.type !== "object") return null;
    return model.objects.find(o => o.var === selected.id) || null;
  }

  function getSelectedStep() {
    if (!model || selected.type !== "step") return null;
    return model.steps.find(s => s.id === selected.id) || null;
  }

  function getSelectedVfx() {
    if (!model || selected.type !== "vfx") return null;
    return model.vfx.find(v => v.id === selected.id) || null;
  }

  // -------------------------------------------------------------------------
  // 1. LEFT DOCK — Drag-and-Drop Asset Shelf
  // -------------------------------------------------------------------------
  function catalogEntryOf(clsName) {
    return (catalog?.mobjects || []).find(m => m.name === clsName)
      || (customClasses.mobjects || []).find(m => m.name === clsName) || null;
  }
  // A coordinate system: what a graph can be drawn on (datacut's CoordinateSystem)
  function isAxisClass(clsName) {
    const e = catalogEntryOf(clsName);
    return !!e && (e.bases || []).includes("CoordinateSystem");
  }
  // A class one of whose ways of building is a coordinate system's method (ax.get_graph...)
  function isGraphClass(clsName) {
    const e = catalogEntryOf(clsName);
    return !!e && (e.redirects || []).some(r => r.receiver === "CoordinateSystem");
  }

  function getSceneAxesObjects() {
    return (model?.objects || []).filter(o => !o.is_external && isAxisClass(o.class_name));
  }

  function resolveGraphAxisBinding(clsName, { dropTrackId = null, dropUV = null } = {}) {
    if (!isGraphClass(clsName)) return {};
    const axesList = getSceneAxesObjects();
    if (!axesList.length) return {};
    let chosen = null;
    if (dropTrackId) {
      chosen = axesList.find(a => a.var === dropTrackId) || null;
    }
    if (!chosen && graphParentAxis && graphParentAxis !== "__auto__") {
      chosen = axesList.find(a => a.var === graphParentAxis) || null;
    }
    if (!chosen && graphParentAxis === "__auto__" && dropUV) {
      const [u, v] = dropUV;
      let bestDist = Infinity;
      for (const a of axesList) {
        const m = findLiveMatchForObj(a);
        if (m && !m.hidden && m.uv && u >= m.uv[0] && u <= m.uv[2] && v >= m.uv[1] && v <= m.uv[3]) {
          const cx = (m.uv[0] + m.uv[2]) / 2;
          const cy = (m.uv[1] + m.uv[3]) / 2;
          const d = Math.hypot(u - cx, v - cy);
          if (d < bestDist) {
            bestDist = d;
            chosen = a;
          }
        }
      }
    }
    if (!chosen) return {};
    return {
      parent_axis: chosen.var,
      parent_axis_class: chosen.class_name,
      graph_expr: graphExprInput.trim() || undefined,
    };
  }

  function renderLeftDock() {
    if (!leftDockEl || !catalog) return;
    const q = shelfSearch.trim().toLowerCase();
    let content = "";

    if (shelfTab === "objects") {
      const pluginMobNames = new Set((pluginCatalog.mobjects || []).map(m => m.name));
      const customMobs = [
        ...(pluginCatalog.mobjects || []),
        ...(customClasses.mobjects || []).filter(m => !pluginMobNames.has(m.name)),
      ].filter(m => !q || m.name.toLowerCase().includes(q) || m.category.toLowerCase().includes(q));
      requestMissingThumbnails(customMobs.filter(m => !m.thumbnail).map(m => m.name));
      const builtinList = q
        ? catalog.mobjects.filter(m => m.name.toLowerCase().includes(q) || m.category.toLowerCase().includes(q))
        : QUICK_PALETTE_NAMES.map(n => catalog.mobjects.find(m => m.name === n)).filter(Boolean);
      const list = [...customMobs, ...builtinList];
      const axesObjs = getSceneAxesObjects();
      if (graphParentAxis && graphParentAxis !== "__auto__" && !axesObjs.some(a => a.var === graphParentAxis)) {
        graphParentAxis = "__auto__";
      }
      const graphAxisBar = axesObjs.length ? `
        <div class="vs-card" style="padding:6px 7px;margin-bottom:6px">
          <div class="vs-field" style="margin-bottom:4px">
            <label>Graph Axis Target</label>
            <select id="vs-graph-axis-sel" class="vs-select" title="When dragging FunctionGraph / ParametricCurve / ImplicitFunction, bind to an axis (ax.get_graph / ax.get_parametric_curve) or place standalone">
              <option value="__auto__"${graphParentAxis === "__auto__" ? " selected" : ""}>Auto (drop on axis)</option>
              <option value=""${graphParentAxis === "" ? " selected" : ""}>Standalone</option>
              ${axesObjs.map(a => `<option value="${escHtml(a.var)}"${graphParentAxis === a.var ? " selected" : ""}>On ${escHtml(a.var)} (${escHtml(a.class_name)})</option>`).join("")}
            </select>
          </div>
          <div class="vs-field" style="margin:0">
            <label>Graph Expr (optional)</label>
            <input id="vs-graph-expr-inp" class="vs-input" value="${escHtml(graphExprInput)}" placeholder="np.sin(x) or [np.cos(t), np.sin(t), 0]">
          </div>
        </div>
      ` : "";
      content = `
        <button type="button" class="vs-pen-btn${penTool.active ? " active" : ""}" id="vs-pen-tool" title="Draw a path as with a pen (P): click for corners, drag for curves">
          <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true"><path d="M12 2l5 9-5 11-5-11z" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linejoin="round"/><circle cx="12" cy="12" r="1.6" fill="currentColor"/><path d="M12 2v8" stroke="currentColor" stroke-width="1.2"/></svg>
          <span>${penTool.active ? "Drawing: Enter to end, Esc to stop" : "Pen tool"}</span><kbd>P</kbd>
        </button>
        <div class="vs-hint">Drag onto Canvas to place, or click to add</div>
        ${graphAxisBar}
        <div class="vs-tile-grid">
          ${list.map(m => `
            <div class="vs-tile" draggable="true" data-drag-kind="mobject" data-mob-name="${escHtml(m.name)}" title="Drag onto canvas: ${escHtml(m.name)} (${escHtml(m.category)})">
              ${iconForMobject(m.name)}
              <span>${escHtml(m.name)}</span>
              ${m.is_custom ? `<small class="vs-tag" style="margin:0;font-size:8.5px">${escHtml(m.plugin_name || "Custom")}</small>` : ""}
            </div>`).join("")}
        </div>
        ${!q ? `<div class="vs-hint">Search above to browse all ${catalog.mobjects.length} DataCut objects${customMobs.length ? ` + ${customMobs.length} custom` : ""}</div>` : ""}
      `;
    } else if (shelfTab === "anims") {
      const customAnims = [...(pluginCatalog.animations || []), ...(customClasses.animations || [])]
        .filter(a => !q || a.name.toLowerCase().includes(q) || a.category.toLowerCase().includes(q))
        .map(a => ({ name: a.name, label: `${a.name} (${a.plugin_name || "Custom"})`, color: "#06b6d4", extra: [], import_from: a.import_from }));
      const builtinAnims = q
        ? catalog.animations.filter(a => a.name.toLowerCase().includes(q) || a.category.toLowerCase().includes(q))
            .map(a => ({ name: a.name, label: a.name, color: "#8b5cf6", extra: a.extra_args || [] }))
        : QUICK_ANIMS;
      const list = [...customAnims, ...builtinAnims];
      requestMissingThumbnails(customAnims.map(a => a.name), ANIMATION_THUMBNAILS);
      content = `
        <div class="vs-hint">Drag onto any Timeline track or click to animate selected</div>
        <div class="vs-chip-list">
          ${list.map(a => `
            <div class="vs-drag-chip" draggable="true" data-drag-kind="anim" data-anim-name="${escHtml(a.name)}" data-anim-extra="${escHtml(JSON.stringify(a.extra || []))}" style="--chip-color:${a.color}">
              ${chipThumb(ANIMATION_THUMBNAILS, a.name)}
              <span>${escHtml(a.label)}</span>
            </div>`).join("")}
        </div>
      `;
    } else if (shelfTab === "vfx") {
      const list = allVfx().filter(v => !q || v.name.toLowerCase().includes(q) || v.category.toLowerCase().includes(q));
      requestMissingThumbnails(list.filter(v => v.is_custom).map(v => v.name), VFX_THUMBNAILS);
      content = `
        <div class="vs-hint">Drag onto Canvas (Camera) or onto any Layer in Timeline</div>
        <div class="vs-chip-list">
          ${list.map(v => `
            <div class="vs-drag-chip" draggable="true" data-drag-kind="vfx" data-vfx-name="${escHtml(v.name)}" style="--chip-color:${v.is_custom ? "#06b6d4" : "#ec4899"}">
              ${chipThumb(VFX_THUMBNAILS, v.name)}
              <span>${escHtml(v.name)}</span>
              <small>${escHtml(v.category)}</small>
            </div>`).join("")}
        </div>
      `;
    } else {
      const customTasks = customClasses.tasks || [];
      content = `
        <div class="vs-hint">External libs, custom SceneTasks, expressions &amp; scripting</div>
        <div class="vs-chip-list">
          <button type="button" class="vs-script-btn" data-quick-script="custom">+ Custom Python Block</button>
          <button type="button" class="vs-script-btn" data-quick-script="state">+ Reactive State Signal</button>
          <button type="button" class="vs-script-btn" data-quick-script="wait">+ Wait 1.0s</button>
          <button type="button" class="vs-script-btn" data-quick-script="sound">+ Add Audio / SFX</button>
          ${customTasks.map(t => `<button type="button" class="vs-script-btn" data-add-task="${escHtml(t.name)}" data-import-from="${escHtml(t.import_from || "")}">+ Task: ${escHtml(t.name)} <small>(Custom)</small></button>`).join("")}
        </div>
        <div class="vs-sublabel">External / Script Nodes (${(model?.objects || []).filter(o => o.is_external).length})</div>
        <div class="vs-chip-list">
          ${(model?.objects || []).filter(o => o.is_external).map(o => `
            <button type="button" class="vs-script-btn" data-focus-obj="${escHtml(o.var)}">
              <strong>${escHtml(o.var)}</strong> <small>L${o.lineno}</small>
            </button>`).join("") || `<div class="vs-hint">No external script variables yet.</div>`}
        </div>
      `;
    }

    leftDockEl.innerHTML = `
      <div class="vs-dock-tabs">
        <button type="button" class="vs-dtab${shelfTab === "objects" ? " active" : ""}" data-shelf="objects">Shapes</button>
        <button type="button" class="vs-dtab${shelfTab === "anims" ? " active" : ""}" data-shelf="anims">Anims</button>
        <button type="button" class="vs-dtab${shelfTab === "vfx" ? " active" : ""}" data-shelf="vfx">VFX</button>
        <button type="button" class="vs-dtab${shelfTab === "scripts" ? " active" : ""}" data-shelf="scripts">Script</button>
      </div>
      ${shelfTab !== "scripts" ? `<div class="vs-search-wrap"><input id="vs-shelf-search" class="vs-input" placeholder="Search ${shelfTab}…" value="${escHtml(shelfSearch)}"></div>` : ""}
      <div class="vs-dock-scroll">${content}</div>
    `;

    // Wire shelf events
    leftDockEl.querySelectorAll("[data-shelf]").forEach(btn => {
      btn.addEventListener("click", () => { shelfTab = btn.dataset.shelf; shelfSearch = ""; renderLeftDock(); });
    });
    const searchEl = leftDockEl.querySelector("#vs-shelf-search");
    if (searchEl) {
      searchEl.addEventListener("input", (e) => {
        shelfSearch = e.target.value;
        renderLeftDock();
        const next = leftDockEl.querySelector("#vs-shelf-search");
        if (next) { next.focus(); next.setSelectionRange(next.value.length, next.value.length); }
      });
    }

    leftDockEl.querySelector("#vs-pen-tool")?.addEventListener("click", () => penTool.toggle());
    leftDockEl.querySelector("#vs-graph-axis-sel")?.addEventListener("change", (e) => {
      graphParentAxis = e.target.value;
    });
    leftDockEl.querySelector("#vs-graph-expr-inp")?.addEventListener("input", (e) => {
      graphExprInput = e.target.value;
    });

    // Drag start & click-to-add on tiles/chips
    leftDockEl.querySelectorAll("[draggable='true']").forEach(el => {
      el.addEventListener("dragstart", (e) => {
        const kind = el.dataset.dragKind;
        if (kind === "mobject") dragPayload = { kind, name: el.dataset.mobName };
        else if (kind === "anim") dragPayload = { kind, name: el.dataset.animName, extra: JSON.parse(el.dataset.animExtra || "[]") };
        else if (kind === "vfx") dragPayload = { kind, name: el.dataset.vfxName };
        e.dataTransfer.effectAllowed = "copy";
        e.dataTransfer.setData("text/plain", JSON.stringify(dragPayload));
        canvasOverlayEl?.classList.add("vs-drop-ready");
      });
      el.addEventListener("dragend", () => {
        dragPayload = null;
        canvasOverlayEl?.classList.remove("vs-drop-ready", "vs-drop-hover");
      });
      el.addEventListener("click", () => {
        const kind = el.dataset.dragKind;
        if (kind === "mobject") {
          const spec = allMobjects().find(m => m.name === el.dataset.mobName);
          if (spec) {
            const axisBind = resolveGraphAxisBinding(spec.name);
            applyOp({
              op: "add_object",
              class_name: spec.name,
              args: spec.positional || [],
              kwargs: spec.defaults || {},
              add_mode: defaultAddMode,
              background: continuousBg && insertMode !== "end",
              is_vmobject: spec.is_vmobject,
              import_from: spec.import_from || null,
              import_name: spec.import_from ? spec.name : null,
              ...axisBind,
            });
          }
        } else if (kind === "anim") {
          const target = el.dataset.animName === "CameraShake" ? "self.frame" : (getSelectedObject() ? getSelectedTargetExpr() : (model?.objects?.[0]?.var || "self.frame"));
          applyAnimationTo(target, el.dataset.animName, JSON.parse(el.dataset.animExtra || "[]"));
        } else if (kind === "vfx") {
          applyVfxTo(getSelectedObject() ? getSelectedTargetExpr() : "self.frame", el.dataset.vfxName);
        }
      });
    });

    leftDockEl.querySelectorAll("[data-quick-script]").forEach(btn => {
      btn.addEventListener("click", () => {
        const t = btn.dataset.quickScript;
        if (t === "wait") applyOp({ op: "add_wait", duration: "1.0" });
        else if (t === "state") applyOp({ op: "add_reactive_state", class_name: "State", var: "val", initial: "0.0" });
        else if (t === "sound") applyOp({ op: "add_audio", method: "self.add_sound", args: ['"sound.wav"'] });
        else { selected = { type: "script", id: "new" }; inspectorSection = "script"; renderRightDock(); }
      });
    });
    leftDockEl.querySelectorAll("[data-add-task]").forEach(btn => {
      btn.addEventListener("click", () => {
        const name = btn.dataset.addTask;
        const impFrom = btn.dataset.importFrom || null;
        applyOp({
          op: "insert_custom_code",
          code: `self.tasks.append(${name}(self, start=${playheadTime.toFixed(2)}))`,
          import_from: impFrom,
          import_name: impFrom ? name : null,
        });
      });
    });
    leftDockEl.querySelectorAll("[data-focus-obj]").forEach(btn => {
      btn.addEventListener("click", () => {
        selected = { type: "object", id: btn.dataset.focusObj };
        inspectorSection = "script";
        renderAll();
      });
    });
  }

  function flushLiveMovePreview() {
    if (livePreviewBusy || !pendingLiveMove) return;
    const py = getPyodide();
    if (!py) return;
    const req = pendingLiveMove;
    pendingLiveMove = null;
    livePreviewBusy = true;
    py.runPythonAsync(
      "from datacut.scene.timeline import active_timeline\n" +
      "from datacut.utils.visual_editor import preview_live_object_move\n" +
      "_tl = active_timeline()\n" +
      `if _tl is not None: preview_live_object_move(_tl.scene, ${JSON.stringify(req.ref)}, [${Number(req.pos[0])}, ${Number(req.pos[1])}, ${Number(req.pos[2] || 0)}])`
    ).catch(() => {}).finally(() => {
      livePreviewBusy = false;
      if (pendingLiveMove) flushLiveMovePreview();
    });
  }

  function flushLiveScalePreview(mobRef, axis = "ALL") {
    if (livePreviewBusy || Math.abs(pendingLiveScale - 1.0) < 1e-4) return;
    const py = getPyodide();
    if (!py) return;
    const step = pendingLiveScale;
    const ax = pendingLiveScaleAxis || axis || "ALL";
    pendingLiveScale = 1.0;
    livePreviewBusy = true;
    py.runPythonAsync(
      "from datacut.scene.timeline import active_timeline\n" +
      "from datacut.utils.visual_editor import preview_live_object_scale\n" +
      "_tl = active_timeline()\n" +
      `if _tl is not None: preview_live_object_scale(_tl.scene, ${JSON.stringify(mobRef)}, ${Number(step)}, ${JSON.stringify(ax)})`
    ).catch(() => {}).finally(() => {
      livePreviewBusy = false;
      if (Math.abs(pendingLiveScale - 1.0) >= 1e-4 && mobRef !== null) {
        flushLiveScalePreview(mobRef, pendingLiveScaleAxis);
      }
    });
  }

  function flushLiveRotatePreview(mobRef, axis = "Z") {
    if (livePreviewBusy || Math.abs(pendingLiveRotRad) < 1e-4) return;
    const py = getPyodide();
    if (!py) return;
    const rad = pendingLiveRotRad;
    const ax = pendingLiveRotAxis || axis || "Z";
    pendingLiveRotRad = 0.0;
    livePreviewBusy = true;
    py.runPythonAsync(
      "from datacut.scene.timeline import active_timeline\n" +
      "from datacut.utils.visual_editor import preview_live_object_rotate\n" +
      "_tl = active_timeline()\n" +
      `if _tl is not None: preview_live_object_rotate(_tl.scene, ${JSON.stringify(mobRef)}, ${Number(rad)}, ${JSON.stringify(ax)})`
    ).catch(() => {}).finally(() => {
      livePreviewBusy = false;
      if (Math.abs(pendingLiveRotRad) >= 1e-4 && mobRef !== null) {
        flushLiveRotatePreview(mobRef, pendingLiveRotAxis);
      }
    });
  }

  const NOTABLE_ANGLES = [0, 30, -30, 45, -45, 60, -60, 90, -90, 120, -120, 135, -135, 150, -150, 180, -180];
  function snapAngleDeg(deg) {
    const norm = ((deg + 180) % 360 + 360) % 360 - 180;
    if (!snapGrid) return { deg: Math.round(norm * 2) / 2, snapped: false };
    for (const a of NOTABLE_ANGLES) {
      if (Math.abs(norm - a) <= 5.0) return { deg: a === -180 ? 180 : a, snapped: true };
    }
    return { deg: Math.round(norm * 2) / 2, snapped: false };
  }

  function getExistingObjectScale(varName, axis = "ALL") {
    if (!model?.steps?.length) return 1.0;
    const ax = String(axis || "ALL").toUpperCase();
    const dimMap = { X: 0, Y: 1, Z: 2 };
    const wantDim = dimMap[ax];
    for (let i = model.steps.length - 1; i >= 0; i--) {
      const st = model.steps[i];
      if (wantDim === undefined) {
        if (st.kind === "method_call" && st.target === varName && st.method === "scale" && st.args?.length === 1) {
          const v = Number(st.args[0]);
          if (Number.isFinite(v) && v > 0) return v;
        }
      } else {
        if (st.kind === "method_call" && st.target === varName && st.method === "stretch" && st.args?.length === 2 && Number(st.args[1]) === wantDim) {
          const v = Number(st.args[0]);
          if (Number.isFinite(v) && v > 0) return v;
        }
      }
    }
    return 1.0;
  }

  function getExistingObjectRotDeg(varName, axis = "Z") {
    if (!model?.steps?.length) return 0.0;
    const wantAx = String(axis || "Z").toUpperCase();
    for (let i = model.steps.length - 1; i >= 0; i--) {
      const st = model.steps[i];
      if (st.kind === "method_call" && st.target === varName && st.method === "rotate" && st.args?.length >= 1) {
        const src = String(st.source || "");
        let stAx = "Z";
        if (/axis\s*=\s*(RIGHT|X_AXIS)|,\s*(RIGHT|X_AXIS)\b/.test(src)) stAx = "X";
        else if (/axis\s*=\s*(UP|Y_AXIS)|,\s*(UP|Y_AXIS)\b/.test(src)) stAx = "Y";
        if (stAx !== wantAx) continue;
        const s = String(st.args[0]).replace(/\s+/g, "");
        const map = { "PI/6": 30, "-PI/6": -30, "PI/4": 45, "-PI/4": -45, "PI/3": 60, "-PI/3": -60, "PI/2": 90, "-PI/2": -90, "2*PI/3": 120, "-2*PI/3": -120, "3*PI/4": 135, "-3*PI/4": -135, "5*PI/6": 150, "-5*PI/6": -150, "PI": 180, "-PI": -180 };
        if (s in map) return map[s];
        const m = s.match(/^(-?\d+(?:\.\d+)?)\*DEGREES$/);
        if (m) return Number(m[1]);
        const n = Number(s);
        if (Number.isFinite(n)) return (n * 180) / Math.PI;
      }
    }
    return 0.0;
  }

  function bindAxisHandleEvents(svgAxes, gizmoBox, selObj, targetExpr) {
    if (!svgAxes || !gizmoBox || !selObj) return;
    svgAxes.querySelectorAll("[data-axis-handle]").forEach(handle => {
      handle.addEventListener("mousedown", (e) => { e.preventDefault(); e.stopPropagation(); });
      handle.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const axisKey = handle.dataset.axisHandle;
        const meta = AXIS_META[axisKey];
        if (!meta) return;
        isDraggingGizmo = true;
        if (canvasOverlayEl) canvasOverlayEl.style.pointerEvents = "auto";
        const activeMatch = findLiveMatchForSelected();
        const mobRef = activeMatch?.liveRef || null;
        const origCenter = activeMatch?.center ? [...activeMatch.center] : [0, 0, 0];
        const origBbMin = activeMatch?.bb_min ? [...activeMatch.bb_min] : null;
        const origBbMax = activeMatch?.bb_max ? [...activeMatch.bb_max] : null;
        const fixed = Boolean(activeMatch?.fixed_in_frame);
        const coordsEl = bottomDockEl?.querySelector("#vs-hud-coords");
        const tagEl = gizmoBox.querySelector(".vs-gizmo-tag");
        const svgSel = canvasOverlayEl?.querySelector("#vs-gizmo-box-3d");
        const svgGuide = canvasOverlayEl?.querySelector("#vs-gizmo-guide-3d");

        const rect = canvasEl.getBoundingClientRect();
        const startU = (e.clientX - rect.left) / Math.max(rect.width, 1);
        const startV = (e.clientY - rect.top) / Math.max(rect.height, 1);
        const startRay = screenUVToWorldRay(startU, startV);
        const startHit = closestPointOnAxisFromRay(startRay, origCenter, meta.vec);
        const startT = startHit ? startHit.t : 0;

        // Draw subtle guide line along the active 3D axis
        if (svgGuide) {
          const gA = projectWorldPointToUV([origCenter[0] - meta.vec[0] * 12, origCenter[1] - meta.vec[1] * 12, origCenter[2] - meta.vec[2] * 12], fixed);
          const gB = projectWorldPointToUV([origCenter[0] + meta.vec[0] * 12, origCenter[1] + meta.vec[1] * 12, origCenter[2] + meta.vec[2] * 12], fixed);
          if (gA && gB) {
            svgGuide.innerHTML = `<line class="vs-box3d-guide" x1="${(gA[0]*100).toFixed(2)}" y1="${(gA[1]*100).toFixed(2)}" x2="${(gB[0]*100).toFixed(2)}" y2="${(gB[1]*100).toFixed(2)}" stroke="${meta.color}"/>`;
          }
        }

        if (gizmoMode === "scale") {
          // Per-axis stretch drag along X, Y, or Z
          const baseScale = getExistingObjectScale(targetExpr, axisKey);
          const halfExt = origBbMin && origBbMax ? Math.max(0.25, Math.abs(origBbMax[meta.dim] - origBbMin[meta.dim]) * 0.5) : 0.8;
          let appliedAccum = 1.0;
          let finalAccum = 1.0;
          const onMove = (ev) => {
            ev.preventDefault();
            ev.stopPropagation();
            const r = canvasEl.getBoundingClientRect();
            const u = (ev.clientX - r.left) / Math.max(r.width, 1);
            const v = (ev.clientY - r.top) / Math.max(r.height, 1);
            const ray = screenUVToWorldRay(u, v);
            const hit = closestPointOnAxisFromRay(ray, origCenter, meta.vec);
            if (!hit) return;
            const deltaT = hit.t - startT;
            let rawAccum = Math.max(0.1, Math.min(10.0, 1.0 + deltaT / Math.max(halfExt, 0.5)));
            let total = baseScale * rawAccum;
            let snappedOne = false;
            if (snapGrid && Math.abs(total - 1.0) <= 0.06) {
              total = 1.0;
              rawAccum = 1.0 / baseScale;
              snappedOne = true;
            }
            const step = rawAccum / appliedAccum;
            appliedAccum = rawAccum;
            finalAccum = rawAccum;
            if (mobRef && Math.abs(step - 1.0) > 1e-4) {
              pendingLiveScaleAxis = axisKey;
              pendingLiveScale *= step;
              flushLiveScalePreview(mobRef, axisKey);
            }
            if (svgSel && origBbMin && origBbMax && activeMatch?.is_3d) {
              const sMin = [...origBbMin], sMax = [...origBbMax];
              sMin[meta.dim] = origCenter[meta.dim] + (origBbMin[meta.dim] - origCenter[meta.dim]) * rawAccum;
              sMax[meta.dim] = origCenter[meta.dim] + (origBbMax[meta.dim] - origCenter[meta.dim]) * rawAccum;
              const b3d = projectBox3DFromMinMax(sMin, sMax, fixed);
              if (b3d) svgSel.innerHTML = box3DEdgesMarkup(b3d, "vs-box3d-sel-edge");
            }
            const lbl = `Stretch ${axisKey} ×${total.toFixed(2)}${snappedOne ? " [snap 1×]" : ""}`;
            if (tagEl) tagEl.textContent = `${targetExpr} · ${lbl}`;
            if (coordsEl) coordsEl.textContent = `${lbl} (${targetExpr})`;
          };
          const onUp = () => {
            isDraggingGizmo = false;
            if (canvasOverlayEl) canvasOverlayEl.style.pointerEvents = "";
            if (svgGuide) svgGuide.innerHTML = "";
            pendingLiveScale = 1.0;
            window.removeEventListener("pointermove", onMove, true);
            window.removeEventListener("pointerup", onUp, true);
            if (Math.abs(finalAccum - 1.0) > 0.005) {
              applyOp({ op: "set_object_scale", target: targetExpr, factor: finalAccum, axis: axisKey });
            }
          };
          window.addEventListener("pointermove", onMove, true);
          window.addEventListener("pointerup", onUp, true);
        } else {
          // 3D Axis-constrained translation along X, Y, or Z
          let lastPos = null;
          const onMove = (ev) => {
            ev.preventDefault();
            ev.stopPropagation();
            const r = canvasEl.getBoundingClientRect();
            const u = (ev.clientX - r.left) / Math.max(r.width, 1);
            const v = (ev.clientY - r.top) / Math.max(r.height, 1);
            const ray = screenUVToWorldRay(u, v);
            const hit = closestPointOnAxisFromRay(ray, origCenter, meta.vec);
            if (!hit) return;
            const deltaT = hit.t - startT;
            const nextPos = [...origCenter];
            nextPos[meta.dim] = snapWorldCoord(origCenter[meta.dim] + deltaT);
            lastPos = nextPos;
            const d = [nextPos[0] - origCenter[0], nextPos[1] - origCenter[1], nextPos[2] - origCenter[2]];
            const cUV = projectWorldPointToUV(nextPos, fixed);
            if (cUV) {
              gizmoBox.style.left = `${(cUV[0] * 100) - parseFloat(gizmoBox.style.width) / 2}%`;
              gizmoBox.style.top = `${(cUV[1] * 100) - parseFloat(gizmoBox.style.height) / 2}%`;
            }
            if (svgSel && origBbMin && origBbMax && activeMatch?.is_3d) {
              const sMin = [origBbMin[0] + d[0], origBbMin[1] + d[1], origBbMin[2] + d[2]];
              const sMax = [origBbMax[0] + d[0], origBbMax[1] + d[1], origBbMax[2] + d[2]];
              const b3d = projectBox3DFromMinMax(sMin, sMax, fixed);
              if (b3d) svgSel.innerHTML = box3DEdgesMarkup(b3d, "vs-box3d-sel-edge");
            }
            if (tagEl) tagEl.textContent = `${targetExpr} (${formatCenterCoords(nextPos, true)})`;
            if (coordsEl) coordsEl.textContent = `Move ${targetExpr} [${axisKey}] → (${formatCenterCoords(nextPos, true)})`;
            if (mobRef) {
              pendingLiveMove = { ref: mobRef, pos: nextPos };
              flushLiveMovePreview();
            }
          };
          const onUp = () => {
            isDraggingGizmo = false;
            if (canvasOverlayEl) canvasOverlayEl.style.pointerEvents = "";
            if (svgGuide) svgGuide.innerHTML = "";
            pendingLiveMove = null;
            window.removeEventListener("pointermove", onMove, true);
            window.removeEventListener("pointerup", onUp, true);
            if (lastPos) {
              applyOp({ op: "set_object_position", target: targetExpr, position: lastPos });
            }
          };
          window.addEventListener("pointermove", onMove, true);
          window.addEventListener("pointerup", onUp, true);
        }
      });
    });
  }

  // -------------------------------------------------------------------------
  // 2. CANVAS OVERLAY — Direct Drop Zone + Interactive Transform Gizmo
  // -------------------------------------------------------------------------
  function renderCanvasOverlay() {
    if (!canvasOverlayEl) return;
    const selObj = getSelectedObject();
    const targetExpr = getSelectedTargetExpr();
    let gizmoHtml = "";
    let selBox3dSvg = "";
    let selAxesSvg = "";
    const match = findLiveMatchForSelected();
    if (selObj && match && !match.hidden) {
      const { left, top, width, height } = boxInCanvas(match.uv, 2);
      const has3d = Boolean(match.is_3d && match.box3d);
      if (has3d) selBox3dSvg = box3DEdgesMarkup(match.box3d, "vs-box3d-sel-edge");
      selAxesSvg = axisHandlesMarkup(match);
      gizmoHtml = `
        <div class="vs-gizmo-box${has3d ? " is-3d" : ""}" id="vs-gizmo-box" style="left:${left}%;top:${top}%;width:${width}%;height:${height}%" data-mob="${escHtml(targetExpr)}">
          <div class="vs-gizmo-rot-bar">
            <div class="vs-axis-pills" title="3D Axis Handle Mode: Move or Stretch (X/Y/Z)">
              <button type="button" class="vs-axis-btn vs-ax-all${gizmoMode === "move" ? " active" : ""}" data-gizmo-mode="move" title="Move along X/Y/Z axes">Move</button>
              <button type="button" class="vs-axis-btn vs-ax-all${gizmoMode === "scale" ? " active" : ""}" data-gizmo-mode="scale" title="Stretch along X/Y/Z axes">Scale</button>
            </div>
            <div class="vs-gizmo-rot" id="vs-gizmo-rot" title="Drag to rotate around ${rotAxis} (Alt+X/Y/Z+Wheel also rotates)">${UI_ICONS.rotate}</div>
            <div class="vs-axis-pills">
              <button type="button" class="vs-axis-btn vs-ax-x${rotAxis === "X" ? " active" : ""}" data-rot-axis="X" title="Rotate around X axis (Alt+X+Wheel)">X</button>
              <button type="button" class="vs-axis-btn vs-ax-y${rotAxis === "Y" ? " active" : ""}" data-rot-axis="Y" title="Rotate around Y axis (Alt+Y+Wheel)">Y</button>
              <button type="button" class="vs-axis-btn vs-ax-z${rotAxis === "Z" ? " active" : ""}" data-rot-axis="Z" title="Rotate around Z axis (Alt+Z+Wheel / Alt+Wheel)">Z</button>
            </div>
            <button type="button" class="vs-axis-btn vs-ax-all" id="vs-gizmo-deselect" title="Deselect (Esc)" style="background:rgba(15,23,42,0.85);border:1px solid rgba(148,163,184,0.35);border-radius:99px;color:#cbd5e1;">×</button>
          </div>
          <div class="vs-gizmo-tag">${escHtml(multiSelected.length > 3 ? `${multiSelected.length} selected` : targetExpr)} (${formatCenterCoords(match.center, match.is_3d)})</div>
          <div class="vs-gizmo-move" id="vs-gizmo-move" title="Drag to move in 3D (hold X/Y/Z to lock axis) · Click to drill into submobjects · Shift+(X/Y/Z)+Wheel scale/stretch · Alt+(X/Y/Z)+Wheel rotate">${UI_ICONS.move}</div>
          <div class="vs-gizmo-scale-corner" id="vs-gizmo-scale-all" title="Drag to scale uniformly (all axes)"></div>
        </div>`;
    }

    const pick = pendingTargetPick;
    canvasOverlayEl.innerHTML = `
      <div class="vs-drop-crosshair" id="vs-drop-crosshair" hidden></div>
      <svg class="vs-box3d-svg" id="vs-box3d-svg" viewBox="0 0 100 100" preserveAspectRatio="none">
        <g id="vs-hover-box-3d"></g>
        <g id="vs-gizmo-guide-3d"></g>
        <g id="vs-gizmo-box-3d">${pick ? "" : selBox3dSvg}</g>
        <g id="vs-gizmo-axes-3d">${pick ? "" : selAxesSvg}</g>
      </svg>
      <div class="vs-hover-box" id="vs-hover-box" hidden><div class="vs-hover-tag"></div></div>
      ${pick ? "" : gizmoHtml}
      ${cssPanel.overlayHtml(inspectorSection === "css" && !pick && Boolean(selObj))}
      ${pick ? `<div class="vs-pick-layer" id="vs-pick-layer">
        <div class="vs-pick-banner"><strong>${escHtml(pick.name)}</strong> ${escHtml(pick.target)} → <em>click its target</em> <span class="vs-pick-hint">Alt: a part</span> <button type="button" class="vs-mini" id="vs-pick-cancel">Cancel (Esc)</button></div>
      </div>` : ""}
    `;
    cssPanel.bindOverlay(canvasOverlayEl);
    if (pick) {
      const layer = canvasOverlayEl.querySelector("#vs-pick-layer");
      const hitOf = ev => {
        const w = clientToManimWorld(ev.clientX, ev.clientY);
        const hit = dropHitAt(w.u, w.v, ev.altKey);
        return hit && hitExpr(hit) !== pick.target ? hit : null;
      };
      layer.addEventListener("pointermove", ev => {
        ev.stopPropagation();
        updateHoverBox(hitOf(ev));
      });
      layer.addEventListener("pointerleave", () => updateHoverBox(null));
      layer.addEventListener("pointerdown", ev => {
        if (ev.button !== 0 || ev.target.closest(".vs-pick-banner")) return;
        ev.preventDefault();
        ev.stopPropagation();
        const hit = hitOf(ev);
        if (hit) completeTargetPick(hitExpr(hit));
        else showToast?.("Click an object on the canvas (or a layer), or Esc to cancel", 1800);
      });
      canvasOverlayEl.querySelector("#vs-pick-cancel")?.addEventListener("click", ev => {
        ev.stopPropagation();
        cancelTargetPick();
      });
    }

    // Bind 3D X/Y/Z axis handles (Move or Stretch)
    const gizmoBox = canvasOverlayEl.querySelector("#vs-gizmo-box");
    const svgAxes = canvasOverlayEl.querySelector("#vs-gizmo-axes-3d");
    if (svgAxes && gizmoBox && selObj) {
      bindAxisHandleEvents(svgAxes, gizmoBox, selObj, targetExpr);
    }

    // Gizmo deselect button
    const deselBtn = canvasOverlayEl.querySelector("#vs-gizmo-deselect");
    if (deselBtn) {
      deselBtn.addEventListener("mousedown", (e) => { e.preventDefault(); e.stopPropagation(); });
      deselBtn.addEventListener("pointerdown", (e) => { e.preventDefault(); e.stopPropagation(); });
      deselBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        clearObjectSelection();
      });
    }

    // Gizmo mode buttons (Move / Scale)
    canvasOverlayEl.querySelectorAll("[data-gizmo-mode]").forEach(btn => {
      btn.addEventListener("mousedown", (e) => { e.preventDefault(); e.stopPropagation(); });
      btn.addEventListener("pointerdown", (e) => { e.preventDefault(); e.stopPropagation(); });
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        gizmoMode = btn.dataset.gizmoMode === "scale" ? "scale" : "move";
        renderCanvasOverlay();
      });
    });

    // Interactive drag-to-move on the canvas gizmo (true 3D camera-plane drag, or X/Y/Z key lock)
    const moveHandle = canvasOverlayEl.querySelector("#vs-gizmo-move");
    if (moveHandle && gizmoBox && selObj) {
      moveHandle.addEventListener("mousedown", (e) => { e.preventDefault(); e.stopPropagation(); });
      moveHandle.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        isDraggingGizmo = true;
        if (canvasOverlayEl) canvasOverlayEl.style.pointerEvents = "auto";
        const activeMatch = findLiveMatchForSelected();
        const mobRef = activeMatch?.liveRef || null;
        const origCenter = activeMatch?.center ? [...activeMatch.center] : [0, 0, 0];
        const origBbMin = activeMatch?.bb_min ? [...activeMatch.bb_min] : null;
        const origBbMax = activeMatch?.bb_max ? [...activeMatch.bb_max] : null;
        const fixed = Boolean(activeMatch?.fixed_in_frame);
        const coordsEl = bottomDockEl?.querySelector("#vs-hud-coords");
        const tagEl = gizmoBox.querySelector(".vs-gizmo-tag");
        const svgSel = canvasOverlayEl?.querySelector("#vs-gizmo-box-3d");
        const startX = e.clientX, startY = e.clientY;
        const startRect = canvasEl.getBoundingClientRect();
        const startU = (e.clientX - startRect.left) / Math.max(startRect.width, 1);
        const startV = (e.clientY - startRect.top) / Math.max(startRect.height, 1);
        const startRay = screenUVToWorldRay(startU, startV);
        const planeNormal = startRay ? startRay.camForward : [0, 0, -1];
        const startPlanePt = intersectRayPlane(startRay, origCenter, planeNormal) || origCenter;
        let didDrag = false;
        let lastPos = null;
        const onMove = (ev) => {
          ev.preventDefault();
          ev.stopPropagation();
          if (Math.hypot(ev.clientX - startX, ev.clientY - startY) > 4) didDrag = true;
          if (!didDrag) return;
          const r = canvasEl.getBoundingClientRect();
          const u = (ev.clientX - r.left) / Math.max(r.width, 1);
          const v = (ev.clientY - r.top) / Math.max(r.height, 1);
          let nextPos;
          const lockKey = heldAxisKeys.has("x") ? "X" : (heldAxisKeys.has("y") ? "Y" : (heldAxisKeys.has("z") ? "Z" : null));
          const ray = screenUVToWorldRay(u, v);
          if (lockKey && ray) {
            const meta = AXIS_META[lockKey];
            const sHit = closestPointOnAxisFromRay(startRay, origCenter, meta.vec);
            const cHit = closestPointOnAxisFromRay(ray, origCenter, meta.vec);
            if (sHit && cHit) {
              nextPos = [...origCenter];
              nextPos[meta.dim] = snapWorldCoord(origCenter[meta.dim] + (cHit.t - sHit.t));
            }
          }
          if (!nextPos && ray && !fixed) {
            const hitPt = intersectRayPlane(ray, origCenter, planeNormal);
            if (hitPt) {
              nextPos = [
                snapWorldCoord(origCenter[0] + (hitPt[0] - startPlanePt[0])),
                snapWorldCoord(origCenter[1] + (hitPt[1] - startPlanePt[1])),
                snapWorldCoord(origCenter[2] + (hitPt[2] - startPlanePt[2])),
              ];
            }
          }
          if (!nextPos) {
            const w = clientToManimWorld(ev.clientX, ev.clientY);
            nextPos = [w.x, w.y, origCenter[2]];
          }
          lastPos = nextPos;
          const d = [nextPos[0] - origCenter[0], nextPos[1] - origCenter[1], nextPos[2] - origCenter[2]];
          const cUV = projectWorldPointToUV(nextPos, fixed);
          if (cUV) {
            gizmoBox.style.left = `${(cUV[0] * 100) - parseFloat(gizmoBox.style.width) / 2}%`;
            gizmoBox.style.top = `${(cUV[1] * 100) - parseFloat(gizmoBox.style.height) / 2}%`;
          } else {
            gizmoBox.style.left = `${(u * 100) - parseFloat(gizmoBox.style.width) / 2}%`;
            gizmoBox.style.top = `${(v * 100) - parseFloat(gizmoBox.style.height) / 2}%`;
          }
          if (svgSel && origBbMin && origBbMax && activeMatch?.is_3d) {
            const sMin = [origBbMin[0] + d[0], origBbMin[1] + d[1], origBbMin[2] + d[2]];
            const sMax = [origBbMax[0] + d[0], origBbMax[1] + d[1], origBbMax[2] + d[2]];
            const b3d = projectBox3DFromMinMax(sMin, sMax, fixed);
            if (b3d) svgSel.innerHTML = box3DEdgesMarkup(b3d, "vs-box3d-sel-edge");
          }
          const coordText = formatCenterCoords(nextPos, activeMatch?.is_3d || Math.abs(nextPos[2]) > 1e-3);
          if (tagEl) tagEl.textContent = `${targetExpr} (${coordText})`;
          if (coordsEl) coordsEl.textContent = `Move ${targetExpr}${lockKey ? ` [${lockKey}]` : ""} → (${coordText})`;
          if (mobRef) {
            pendingLiveMove = { ref: mobRef, pos: nextPos };
            flushLiveMovePreview();
          }
        };
        const onUp = (ev) => {
          isDraggingGizmo = false;
          if (canvasOverlayEl) canvasOverlayEl.style.pointerEvents = "";
          pendingLiveMove = null;
          window.removeEventListener("pointermove", onMove, true);
          window.removeEventListener("pointerup", onUp, true);
          if (didDrag && lastPos) {
            applyOp({ op: "set_object_position", target: targetExpr, position: lastPos });
          } else {
            // Simple click on selected gizmo -> Shift/Ctrl+Click toggles/deselects; plain click drills into submobject!
            const w = clientToManimWorld(ev.clientX, ev.clientY);
            const hit = hitTestLiveAtUV(w.u, w.v);
            if (ev.shiftKey || ev.ctrlKey || ev.metaKey) {
              if (hit && !hit.liveOnly && hit.varName) {
                toggleObjectSelection(hit.varName, hit.subPath || []);
              } else if (selObj) {
                toggleObjectSelection(selObj.var, selectedSubPath);
              }
            } else if (hit && !hit.liveOnly && hit.varName) {
              multiSelected = [];
              selected = { type: "object", id: hit.varName };
              selectedSubPath = hit.subPath || [];
              if (inspectorSection === "script") inspectorSection = "style";
              renderAll();
            }
          }
        };
        window.addEventListener("pointermove", onMove, true);
        window.addEventListener("pointerup", onUp, true);
      });
    }

    // Corner handle: uniform scaling (All axes)
    const scaleAllHandle = canvasOverlayEl.querySelector("#vs-gizmo-scale-all");
    if (scaleAllHandle && gizmoBox && selObj) {
      scaleAllHandle.addEventListener("mousedown", (e) => { e.preventDefault(); e.stopPropagation(); });
      scaleAllHandle.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        isDraggingGizmo = true;
        if (canvasOverlayEl) canvasOverlayEl.style.pointerEvents = "auto";
        const activeMatch = findLiveMatchForSelected();
        const mobRef = activeMatch?.liveRef || null;
        const origCenter = activeMatch?.center ? [...activeMatch.center] : [0, 0, 0];
        const origBbMin = activeMatch?.bb_min ? [...activeMatch.bb_min] : null;
        const origBbMax = activeMatch?.bb_max ? [...activeMatch.bb_max] : null;
        const fixed = Boolean(activeMatch?.fixed_in_frame);
        const boxRect = gizmoBox.getBoundingClientRect();
        const cx = boxRect.left + boxRect.width / 2;
        const cy = boxRect.top + boxRect.height / 2;
        const startDist = Math.max(16, Math.hypot(e.clientX - cx, e.clientY - cy));
        const baseScale = getExistingObjectScale(targetExpr, "ALL");
        const coordsEl = bottomDockEl?.querySelector("#vs-hud-coords");
        const tagEl = gizmoBox.querySelector(".vs-gizmo-tag");
        const svgSel = canvasOverlayEl?.querySelector("#vs-gizmo-box-3d");
        let appliedAccum = 1.0;
        let finalAccum = 1.0;

        const onMove = (ev) => {
          ev.preventDefault();
          ev.stopPropagation();
          const curDist = Math.max(4, Math.hypot(ev.clientX - cx, ev.clientY - cy));
          let rawAccum = Math.max(0.1, Math.min(10.0, curDist / startDist));
          let total = baseScale * rawAccum;
          let snappedOne = false;
          if (snapGrid && Math.abs(total - 1.0) <= 0.06) {
            total = 1.0;
            rawAccum = 1.0 / baseScale;
            snappedOne = true;
          }
          const step = rawAccum / appliedAccum;
          appliedAccum = rawAccum;
          finalAccum = rawAccum;
          if (mobRef && Math.abs(step - 1.0) > 1e-4) {
            pendingLiveScaleAxis = "ALL";
            pendingLiveScale *= step;
            flushLiveScalePreview(mobRef, "ALL");
          }
          if (svgSel && origBbMin && origBbMax && activeMatch?.is_3d) {
            const sMin = [0, 1, 2].map(d => origCenter[d] + (origBbMin[d] - origCenter[d]) * rawAccum);
            const sMax = [0, 1, 2].map(d => origCenter[d] + (origBbMax[d] - origCenter[d]) * rawAccum);
            const b3d = projectBox3DFromMinMax(sMin, sMax, fixed);
            if (b3d) svgSel.innerHTML = box3DEdgesMarkup(b3d, "vs-box3d-sel-edge");
          } else {
            gizmoBox.style.transform = `scale(${rawAccum.toFixed(3)})`;
          }
          const lbl = `Scale ×${total.toFixed(2)}${snappedOne ? " [snap 1×]" : ""}`;
          if (tagEl) tagEl.textContent = `${targetExpr} · ${lbl}`;
          if (coordsEl) coordsEl.textContent = `${lbl} (${targetExpr})`;
        };
        const onUp = () => {
          isDraggingGizmo = false;
          if (canvasOverlayEl) canvasOverlayEl.style.pointerEvents = "";
          gizmoBox.style.transform = "";
          pendingLiveScale = 1.0;
          window.removeEventListener("pointermove", onMove, true);
          window.removeEventListener("pointerup", onUp, true);
          if (Math.abs(finalAccum - 1.0) > 0.005) {
            applyOp({ op: "set_object_scale", target: targetExpr, factor: finalAccum, axis: "ALL" });
          }
        };
        window.addEventListener("pointermove", onMove, true);
        window.addEventListener("pointerup", onUp, true);
      });
    }

    // Axis selector buttons (X / Y / Z)
    canvasOverlayEl.querySelectorAll("[data-rot-axis]").forEach(btn => {
      btn.addEventListener("mousedown", (e) => { e.preventDefault(); e.stopPropagation(); });
      btn.addEventListener("pointerdown", (e) => { e.preventDefault(); e.stopPropagation(); });
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        rotAxis = btn.dataset.rotAxis;
        renderCanvasOverlay();
      });
    });

    // Interactive drag-to-rotate handle above the gizmo (with X/Y/Z axis, notable angle magnets + live WebGPU preview)
    const rotHandle = canvasOverlayEl.querySelector("#vs-gizmo-rot");
    if (rotHandle && gizmoBox && selObj) {
      rotHandle.addEventListener("mousedown", (e) => { e.preventDefault(); e.stopPropagation(); });
      rotHandle.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        isDraggingGizmo = true;
        if (canvasOverlayEl) canvasOverlayEl.style.pointerEvents = "auto";
        const axis = rotAxis;
        const activeMatch = findLiveMatchForSelected();
        const mobRef = activeMatch?.liveRef || null;
        const boxRect = gizmoBox.getBoundingClientRect();
        const cx = boxRect.left + boxRect.width / 2;
        const cy = boxRect.top + boxRect.height / 2;
        const startPointerAngle = Math.atan2(e.clientY - cy, e.clientX - cx);
        const baseDeg = getExistingObjectRotDeg(targetExpr, axis);
        let appliedDeltaDeg = 0.0;
        let finalDeltaDeg = 0.0;
        const coordsEl = bottomDockEl?.querySelector("#vs-hud-coords");
        const tagEl = gizmoBox.querySelector(".vs-gizmo-tag");

        const onMove = (ev) => {
          ev.preventDefault();
          ev.stopPropagation();
          const curAngle = Math.atan2(ev.clientY - cy, ev.clientX - cx);
          const rawDeltaDeg = -((curAngle - startPointerAngle) * 180) / Math.PI;
          const { deg: snappedTotal, snapped } = snapAngleDeg(baseDeg + rawDeltaDeg);
          finalDeltaDeg = snappedTotal - baseDeg;
          const stepDeg = finalDeltaDeg - appliedDeltaDeg;
          appliedDeltaDeg = finalDeltaDeg;

          if (mobRef && Math.abs(stepDeg) > 1e-3) {
            pendingLiveRotAxis = axis;
            pendingLiveRotRad += (stepDeg * Math.PI) / 180;
            flushLiveRotatePreview(mobRef, axis);
          }
          const lbl = `${axis}: ${snappedTotal.toFixed(snapped ? 0 : 1)}°${snapped ? (Math.abs(snappedTotal) < 0.05 ? " [snap 0°]" : " [snap]") : ""}`;
          if (tagEl) tagEl.textContent = `${targetExpr} · ${lbl}`;
          if (coordsEl) coordsEl.textContent = `Rotate ${targetExpr} (${lbl})`;
        };
        const onUp = () => {
          isDraggingGizmo = false;
          if (canvasOverlayEl) canvasOverlayEl.style.pointerEvents = "";
          pendingLiveRotRad = 0.0;
          window.removeEventListener("pointermove", onMove, true);
          window.removeEventListener("pointerup", onUp, true);
          if (Math.abs(finalDeltaDeg) > 0.05) {
            applyOp({ op: "set_object_rotation", target: targetExpr, delta_deg: finalDeltaDeg, axis });
          }
        };
        window.addEventListener("pointermove", onMove, true);
        window.addEventListener("pointerup", onUp, true);
      });
    }
    penTool.render();
  }

  // A .csv/.tsv/.json file dropped on the canvas, from the project tree (its path) or from
  // outside (imported into the project first): a chart of it, its kind and columns chosen in
  // a small dialog, is inserted as `chart = LineChart.from_data("file.csv", x=..., y=...)`
  async function dropDataFile(treePath, files, world) {
    let path = treePath && isDataFilePath(treePath) ? treePath : null;
    if (!path && files.length) {
      const dataFiles = files.filter(f => isDataFilePath(f.name));
      if (!dataFiles.length) {
        showToast?.("Only .csv, .tsv and .json files can be dropped on the canvas (as charts).", 3200);
        return;
      }
      if (!importDataFiles) return;
      const paths = await importDataFiles(dataFiles.slice(0, 1));
      path = paths?.[0] || null;
    }
    if (!path) {
      if (treePath) showToast?.("Only .csv, .tsv and .json files can be dropped on the canvas (as charts).", 3200);
      return;
    }
    const text = readProjectText ? await readProjectText(path) : null;
    if (text === null || text === undefined) {
      showToast?.(`Could not read ${path}.`, 3000);
      return;
    }
    const info = parseDataColumns(text, path);
    if (!info.columns.length) {
      showToast?.(`${path} has no columns to chart.`, 3000);
      return;
    }
    const choice = await chooseChart(path, info);
    if (!choice) return;
    const op = buildChartOperation(choice.chart, path, choice.x, choice.y);
    await applyOp({
      ...op,
      position: world ? [world.x, world.y, 0] : undefined,
      add_mode: defaultAddMode,
      background: continuousBg && insertMode !== "end",
    });
  }

  // Install persistent Drag & Drop listeners on the canvas overlay
  function installCanvasDropHandlers() {
    if (!canvasOverlayEl || canvasOverlayEl.__vsDropInstalled) return;
    canvasOverlayEl.__vsDropInstalled = true;

    // Enable drop target on #ve-canvas-overlay for OS file drags and project tree file drags too
    const isFileDrag = (e) => {
      const types = Array.from(e.dataTransfer?.types || []);
      return types.includes("Files") || types.includes("application/x-manim-file-path");
    };
    window.addEventListener("dragenter", (e) => {
      if (!isActive || !canvasOverlayEl) return;
      if (isFileDrag(e)) canvasOverlayEl.classList.add("vs-drop-ready");
    }, true);
    window.addEventListener("dragend", () => {
      canvasOverlayEl?.classList.remove("vs-drop-ready", "vs-drop-hover");
    }, true);
    window.addEventListener("drop", () => {
      canvasOverlayEl?.classList.remove("vs-drop-ready", "vs-drop-hover");
    }, true);

    canvasOverlayEl.addEventListener("dragover", (e) => {
      if (!dragPayload) {
        // A file from the project tree or from outside: a data file becomes a chart on drop
        const types = Array.from(e.dataTransfer?.types || []);
        if (types.includes("Files") || types.includes("application/x-manim-file-path")) {
          e.preventDefault();
          e.dataTransfer.dropEffect = "copy";
          canvasOverlayEl.classList.add("vs-drop-hover");
          const coords = bottomDockEl?.querySelector("#vs-hud-coords");
          if (coords) coords.textContent = "Drop a .csv, .tsv or .json file to make a chart of it";
        }
        return;
      }
      e.preventDefault();
      e.dataTransfer.dropEffect = "copy";
      canvasOverlayEl.classList.add("vs-drop-hover");
      const w = clientToManimWorld(e.clientX, e.clientY);
      const cross = canvasOverlayEl.querySelector("#vs-drop-crosshair");
      const coords = bottomDockEl?.querySelector("#vs-hud-coords");
      if (cross) {
        cross.hidden = false;
        cross.style.left = `${w.u * 100}%`;
        cross.style.top = `${w.v * 100}%`;
      }
      const landing = dragPayload.kind === "anim" || dragPayload.kind === "vfx" ? dropHitAt(w.u, w.v, e.altKey) : null;
      updateHoverBox(landing);
      if (coords && landing) {
        coords.textContent = `Apply ${dragPayload.name} to ${hitExpr(landing)}`;
      } else if (coords && dragPayload.kind === "vfx") {
        coords.textContent = `Apply ${dragPayload.name} to the camera`;
      } else if (coords) {
        const whenStr = insertMode === "playhead"
          ? `@ ${playheadTime.toFixed(2)}s`
          : (insertMode === "line" && insertAfterLineno !== null ? `@ L${insertAfterLineno}` : "@ End");
        coords.textContent = dragPayload.kind === "mobject"
          ? `Drop ${dragPayload.name} at (${w.x.toFixed(2)}, ${w.y.toFixed(2)}) ${whenStr}`
          : `Apply ${dragPayload.name} ${whenStr}`;
      }
    });

    canvasOverlayEl.addEventListener("dragleave", () => {
      updateHoverBox(null);
      canvasOverlayEl.classList.remove("vs-drop-hover");
      const cross = canvasOverlayEl.querySelector("#vs-drop-crosshair");
      if (cross) cross.hidden = true;
    });

    canvasOverlayEl.addEventListener("drop", async (e) => {
      e.preventDefault();
      canvasOverlayEl.classList.remove("vs-drop-ready", "vs-drop-hover");
      const cross = canvasOverlayEl.querySelector("#vs-drop-crosshair");
      if (cross) cross.hidden = true;
      let payload = dragPayload;
      dragPayload = null;
      if (!payload) {
        const treePath = e.dataTransfer.getData("application/x-manim-file-path");
        const files = Array.from(e.dataTransfer.files || []);
        if (treePath || files.length) {
          await dropDataFile(treePath, files, clientToManimWorld(e.clientX, e.clientY));
          return;
        }
        try { payload = JSON.parse(e.dataTransfer.getData("text/plain") || "null"); } catch (_) {}
      }
      if (!payload || !catalog) return;
      const w = clientToManimWorld(e.clientX, e.clientY);

      if (payload.kind === "mobject") {
        const spec = allMobjects().find(m => m.name === payload.name);
        if (spec) {
          const axisBind = resolveGraphAxisBinding(spec.name, { dropUV: [w.u, w.v] });
          await applyOp({
            op: "add_object",
            class_name: spec.name,
            args: spec.positional || [],
            kwargs: spec.defaults || {},
            position: axisBind.parent_axis ? undefined : [w.x, w.y, 0],
            add_mode: defaultAddMode,
            background: continuousBg && insertMode !== "end",
            is_vmobject: spec.is_vmobject,
            import_from: spec.import_from || null,
            import_name: spec.import_from ? spec.name : null,
            ...axisBind,
          });
        }
      } else if (payload.kind === "vfx" || payload.kind === "anim") {
        // On the object dropped on (or the part of it); a VFX on empty canvas is the camera's
        const hit = dropHitAt(w.u, w.v, e.altKey);
        if (hit) {
          selected = { type: "object", id: hit.varName };
          selectedSubPath = hit.subPath || [];
        }
        if (payload.kind === "vfx") {
          await applyVfxTo(hit ? hitExpr(hit) : "self.frame", payload.name);
        } else {
          const target = payload.name === "CameraShake" ? "self.frame"
            : (hit ? hitExpr(hit) : (getSelectedObject() ? getSelectedTargetExpr() : (model?.objects?.[0]?.var || "self.frame")));
          await applyAnimationTo(target, payload.name, payload.extra || []);
        }
      }
    });
  }

  // -------------------------------------------------------------------------
  // 3. RIGHT DOCK — Visual Properties Inspector (Sliders, Alignment, Color Picker)
  // -------------------------------------------------------------------------
  function renderPaletteHtml(inputId, quoteHex = true) {
    if (!catalog) return "";
    return `
      <div class="vs-swatches">
        <label class="vs-color-pick" title="Custom color">
          <input type="color" data-pick-for="${escHtml(inputId)}" data-pick-quote="${quoteHex ? "1" : "0"}" value="#58c4dd">
          <span>Custom</span>
        </label>
        ${catalog.colors.map(([name, hex]) =>
          `<button type="button" class="vs-sw" data-sw-for="${escHtml(inputId)}" data-sw-val="${escHtml(name)}" title="${escHtml(name)}" style="background:${escHtml(hex)}"></button>`
        ).join("")}
      </div>`;
  }

  function renderRightDock() {
    if (!rightDockEl) return;
    if (!model || !model.ok) {
      rightDockEl.innerHTML = `<div class="vs-empty">${model?.error ? escHtml(model.error) : "Loading…"}</div>`;
      return;
    }
    const prevScrollTop = rightDockEl.scrollTop;
    const prevTrState = inspectorSection === "transform" ? {
      src: rightDockEl.querySelector("#vs-tr-src")?.value,
      dst: rightDockEl.querySelector("#vs-tr-dst")?.value,
      kind: rightDockEl.querySelector("#vs-tr-kind")?.value,
      arc: rightDockEl.querySelector("#vs-tr-arc")?.value,
      pfunc: rightDockEl.querySelector("#vs-tr-pfunc")?.value,
      rt: rightDockEl.querySelector("#vs-tr-rt")?.value,
      rf: rightDockEl.querySelector("#vs-tr-rf")?.value,
    } : null;

    const obj = getSelectedObject();
    const step = getSelectedStep();
    const selVfx = getSelectedVfx();
    const isCam = !selected || selected.type === "camera";
    paramInspector.sync(`${selected?.type || "camera"}:${selected?.id || "camera"}:${selectedSubPath.join(".")}:${inspectorSection}`);
    const titleText = obj ? obj.var : (selVfx ? selVfx.preset : (step ? `Step L${step.lineno}` : "Camera & Scene"));
    const subText = obj ? obj.class_name : (selVfx ? (selVfx.target || "self.frame") : (step ? step.kind : "self.frame"));

    const secTabs = [
      ["style", "Style"],
      ["css", "CSS"],
      ["transform", "Morph"],
      ["keyframe", "Key/Spline"],
      ["vfx", "VFX"],
      ["material", "3D/Mat"],
      ["expr", "Expr"],
      ["reactive", "State"],
      ["script", "Script"],
    ];

    const allRateFuncs = [
      ...(model.custom_rate_funcs || []),
      ...((catalog?.rate_funcs || []).map(r => r.name)),
    ];
    const uniqueRateFuncs = Array.from(new Set(allRateFuncs.length ? allRateFuncs : ["smooth", "linear", "there_and_back", "bouncy_spring", "snappy_spring"]));
    const rateFuncOptsHtml = (selRf = "smooth") => uniqueRateFuncs.map(rf => `<option value="${escHtml(rf)}"${rf === selRf ? " selected" : ""}>${escHtml(rf)}</option>`).join("");
    const nonExtObjs = (model.objects || []).filter(o => !o.is_external);
    const activeTargetExpr = isCam ? "self.frame" : (obj ? getSelectedTargetExpr() : (nonExtObjs[0]?.var || "self.frame"));

    let body = "";
    if (inspectorSection === "script" || step) {
      if (step) {
        body = `
          <div class="vs-card">
            <div class="vs-card-h">Edit Step Code (L${step.lineno}${step.end_lineno > step.lineno ? "-" + step.end_lineno : ""})</div>
            ${step.kind === "play" || step.kind === "wait" ? `
              <div class="vs-slider-row">
                <span>Duration</span>
                <input type="range" id="vs-step-dur-sl" min="0.1" max="6" step="0.1" value="${step.duration || 1}">
                <strong id="vs-step-dur-val">${step.duration || 1}s</strong>
              </div>` : ""}
            <textarea id="vs-step-src" class="vs-code-box" rows="7">${escHtml(step.source)}</textarea>
            <div class="vs-row">
              <button type="button" class="vs-btn primary" id="vs-step-save">Apply</button>
              <button type="button" class="vs-btn danger" id="vs-step-del">Delete</button>
            </div>
          </div>`;
      } else {
        body = `
          <div class="vs-card">
            <div class="vs-card-h">Script / External Dependencies</div>
            <div class="vs-hint">Insert any Python (pandas, numpy, loops, custom helpers). Preserved 100% verbatim.</div>
            <textarea id="vs-new-script" class="vs-code-box" rows="7" placeholder="import pandas as pd\ndf = pd.DataFrame({'x': [1, 2, 3]})"></textarea>
            <button type="button" class="vs-btn primary" id="vs-insert-script-btn">+ Insert Script Block</button>
          </div>`;
      }
    } else if (isCam && inspectorSection === "style") {
      body = `
        <div class="vs-card">
          <div class="vs-card-h">3D Camera Orientation</div>
          <div class="vs-slider-row"><span>Theta</span><input type="range" id="vs-cam-th" min="-180" max="180" step="5" value="0"><strong id="vs-cam-th-v">0°</strong></div>
          <div class="vs-slider-row"><span>Phi</span><input type="range" id="vs-cam-ph" min="0" max="180" step="5" value="0"><strong id="vs-cam-ph-v">0°</strong></div>
          <div class="vs-slider-row"><span>Zoom (H)</span><input type="range" id="vs-cam-h" min="2" max="18" step="0.5" value="8"><strong id="vs-cam-h-v">8.0</strong></div>
          <div class="vs-row">
            <button type="button" class="vs-btn primary" id="vs-cam-set">Set Camera</button>
            <button type="button" class="vs-btn" id="vs-cam-anim">Animate Camera</button>
          </div>
          <div class="vs-row">
            <button type="button" class="vs-btn" id="vs-cam-shake">CameraShake</button>
            <button type="button" class="vs-btn" id="vs-cam-orbit">Orbit Spin</button>
          </div>
        </div>
        <div class="vs-card">
          <div class="vs-card-h">Background &amp; Environment</div>
          <div class="vs-row">
            <input id="vs-cam-bg" class="vs-input" value="${escHtml(liveLayout?.background_color || model?.background_color || "#111827")}">
            <button type="button" class="vs-btn primary" id="vs-cam-bg-apply">Set</button>
          </div>
          ${renderPaletteHtml("vs-cam-bg", false)}
          <div class="vs-row">
            <button type="button" class="vs-btn" id="vs-cam-env">+ Sky Env</button>
            <button type="button" class="vs-btn" id="vs-cam-dof">+ DOF</button>
            <button type="button" class="vs-btn" id="vs-cam-haze">+ Haze</button>
          </div>
        </div>
      `;
    } else if (inspectorSection === "css") {
      body = cssPanel.html();
    } else if (inspectorSection === "transform") {
      const objOpts = nonExtObjs.map(o => `<option value="${escHtml(o.var)}">${escHtml(o.var)} (${escHtml(o.class_name)})</option>`).join("");
      const typstObjs = nonExtObjs.filter(o => ["Typst", "TypstText", "Tex", "TexText", "Text", "MarkupText"].includes(o.class_name));
      const defaultSrc = activeTargetExpr !== "self.frame" ? activeTargetExpr : (typstObjs[0]?.var || nonExtObjs[0]?.var || "");
      const defaultDst = (
        (obj && typstObjs.some(o => o.var === obj.var) ? typstObjs.find(o => o.var !== obj.var) : null)
        || typstObjs.find(o => o.var !== defaultSrc)
        || nonExtObjs.find(o => o.var !== obj?.var)
        || nonExtObjs[0]
      )?.var || "";
      const morphSrcObj = (morphSrcVar && nonExtObjs.find(o => o.var === morphSrcVar))
        || typstObjs.find(o => o.var === obj?.var)
        || typstObjs[0]
        || nonExtObjs[0];
      const morphDstObj = (morphDstVar && nonExtObjs.find(o => o.var === morphDstVar))
        || typstObjs.find(o => o.var !== morphSrcObj?.var)
        || nonExtObjs.find(o => o.var !== morphSrcObj?.var)
        || morphSrcObj;
      if (morphSrcObj) morphSrcVar = morphSrcObj.var;
      if (morphDstObj) morphDstVar = morphDstObj.var;
      const srcLive = morphSrcObj ? findLiveMatchForObj(morphSrcObj) : null;
      const dstLive = morphDstObj ? findLiveMatchForObj(morphDstObj) : null;
      const srcSubs = (srcLive?.submobjects || []).filter(s => s.depth === 1);
      const dstSubs = (dstLive?.submobjects || []).filter(s => s.depth === 1);

      const pairsHtml = morphPairs.map((p, idx) => `
        <div class="vs-row" style="justify-content:space-between;font-size:10.5px;background:#070a11;padding:3px 6px;border-radius:4px">
          <span><strong>[${p.src_idx}] → [${p.dst_idx}]</strong> · ${escHtml(morphFromCopy ? "TransformFromCopy" : p.transform)}${p.path_arc && p.path_arc !== "0" ? ` (arc ${escHtml(p.path_arc)})` : ""}${p.path_func && p.path_func !== "straight_path" ? ` (${escHtml(p.path_func)})` : ""}</span>
          <button type="button" class="vs-mini danger" data-del-mpair="${idx}">×</button>
        </div>`).join("") || `<div class="vs-hint">Click a source part [i], then a target part [j] to map them.</div>`;

      body = `
        <div class="vs-card">
          <div class="vs-card-h">Two-Mobject Transform &amp; Path</div>
          <div class="vs-row">
            <div class="vs-field" style="flex:1"><label>Source (supports [i])</label><input id="vs-tr-src" class="vs-input" value="${escHtml(defaultSrc)}" list="vs-mob-datalist"></div>
            <div class="vs-field" style="flex:1"><label>Target (supports [j])</label><input id="vs-tr-dst" class="vs-input" value="${escHtml(defaultDst)}" list="vs-mob-datalist"></div>
          </div>
          <datalist id="vs-mob-datalist">${objOpts}</datalist>
          <div class="vs-row">
            <select id="vs-tr-kind" class="vs-select">
              <option value="Transform">Transform</option>
              <option value="ReplacementTransform">ReplacementTransform</option>
              <option value="TransformFromCopy">TransformFromCopy</option>
              <option value="FadeTransform">FadeTransform</option>
              <option value="FadeTransformPieces">FadeTransformPieces</option>
              <option value="TransformMatchingShapes">TransformMatchingShapes</option>
              <option value="TransformMatchingStrings">TransformMatchingStrings</option>
              <option value="ClockwiseTransform">ClockwiseTransform</option>
              <option value="CounterclockwiseTransform">CounterclockwiseTransform</option>
            </select>
          </div>
          <div class="vs-slider-row">
            <label>Path Arc</label>
            <input type="range" id="vs-tr-arc" min="-180" max="180" step="15" value="0">
            <span id="vs-tr-arc-v">0°</span>
          </div>
          <div class="vs-row">
            <button type="button" class="vs-mini" data-tr-arc="-90">-90°</button>
            <button type="button" class="vs-mini" data-tr-arc="0">0°</button>
            <button type="button" class="vs-mini" data-tr-arc="90">+90°</button>
            <button type="button" class="vs-mini" data-tr-arc="180">180°</button>
            <select id="vs-tr-pfunc" class="vs-select" style="flex:1">
              <option value="straight_path">straight_path</option>
              <option value="clockwise_path">clockwise_path</option>
              <option value="counterclockwise_path">counterclockwise_path</option>
            </select>
          </div>
          <div class="vs-row">
            <div class="vs-field" style="width:64px"><label>Run Time</label><input id="vs-tr-rt" class="vs-input" value="1.2"></div>
            <div class="vs-field" style="flex:1"><label>Rate Func</label><select id="vs-tr-rf" class="vs-select">${rateFuncOptsHtml("smooth")}</select></div>
          </div>
          <button type="button" class="vs-btn primary" id="vs-tr-apply">+ Add Transform</button>
        </div>

        <div class="vs-card">
          <div class="vs-card-h">Typst → Typst Equation Morph</div>
          <div class="vs-row">
            <div class="vs-field" style="flex:1"><label>Source Eq</label><select id="vs-mp-src" class="vs-select">${nonExtObjs.map(o => `<option value="${escHtml(o.var)}"${o.var === morphSrcObj?.var ? " selected" : ""}>${escHtml(o.var)} (${escHtml(o.class_name)})</option>`).join("")}</select></div>
            <div class="vs-field" style="flex:1"><label>Target Eq</label><select id="vs-mp-dst" class="vs-select">${nonExtObjs.map(o => `<option value="${escHtml(o.var)}"${o.var === morphDstObj?.var ? " selected" : ""}>${escHtml(o.var)} (${escHtml(o.class_name)})</option>`).join("")}</select></div>
          </div>
          <div class="vs-field"><label>Morph Mode</label>
            <select id="vs-mp-mode" class="vs-select">
              <option value="manual"${morphMode === "manual" ? " selected" : ""}>Manual Part-by-Part (submobject [i] → [j])</option>
              <option value="matching_strings"${morphMode === "matching_strings" ? " selected" : ""}>TransformMatchingStrings (key_map)</option>
              <option value="matching_shapes"${morphMode === "matching_shapes" ? " selected" : ""}>TransformMatchingShapes (auto)</option>
            </select>
          </div>
          <label class="vs-check" title="Keep the first object intact by transforming from a copy"><input type="checkbox" id="vs-mp-from-copy"${morphFromCopy ? " checked" : ""}> Transform from copy (keep source)</label>
          <div class="vs-slider-row">
            <label>Path Arc</label>
            <input type="range" id="vs-mp-arc" min="-180" max="180" step="15" value="${morphPathArcDeg}">
            <span id="vs-mp-arc-v">${morphPathArcDeg}°</span>
          </div>
          <div class="vs-row">
            <button type="button" class="vs-mini" data-mp-arc="-90">-90°</button>
            <button type="button" class="vs-mini" data-mp-arc="0">0°</button>
            <button type="button" class="vs-mini" data-mp-arc="90">+90°</button>
            <button type="button" class="vs-mini" data-mp-arc="180">180°</button>
            <select id="vs-mp-pfunc" class="vs-select" style="flex:1">
              <option value="straight_path"${morphPathFunc === "straight_path" ? " selected" : ""}>straight_path</option>
              <option value="clockwise_path"${morphPathFunc === "clockwise_path" ? " selected" : ""}>clockwise_path</option>
              <option value="counterclockwise_path"${morphPathFunc === "counterclockwise_path" ? " selected" : ""}>counterclockwise_path</option>
            </select>
          </div>
          <div class="vs-row">
            <div class="vs-field" style="flex:1"><label>Pair Transform</label>
              <select id="vs-mp-pair-tr" class="vs-select"${morphFromCopy ? " disabled" : ""}>
                <option value="ReplacementTransform"${morphPairTr === "ReplacementTransform" ? " selected" : ""}>ReplacementTransform</option>
                <option value="Transform"${morphPairTr === "Transform" ? " selected" : ""}>Transform</option>
                <option value="TransformFromCopy"${morphPairTr === "TransformFromCopy" ? " selected" : ""}>TransformFromCopy</option>
                <option value="FadeTransform"${morphPairTr === "FadeTransform" ? " selected" : ""}>FadeTransform</option>
              </select>
            </div>
            <div class="vs-field" style="width:58px"><label>Run Time</label><input id="vs-mp-rt" class="vs-input" value="${escHtml(morphRunTime)}"></div>
          </div>
          <div class="vs-field"><label>Rate Func</label><select id="vs-mp-rf" class="vs-select">${rateFuncOptsHtml(morphRateFunc)}</select></div>
          <div class="vs-field">
            <label>Source Parts (${srcSubs.length}) — click to pick${morphPendingSrc !== null ? ` · Selected [${morphPendingSrc}]` : ""}</label>
            <div class="vs-morph-chips">
              ${srcSubs.map((_, i) => `<button type="button" class="vs-morph-chip${morphPendingSrc === i ? " active" : ""}" data-mp-src-i="${i}" data-mp-hover="src:${i}">[${i}]</button>`).join("") || `<span class="vs-hint">Run scene to inspect equation parts</span>`}
            </div>
          </div>
          <div class="vs-field">
            <label>Target Parts (${dstSubs.length}) — click to pair</label>
            <div class="vs-morph-chips">
              ${dstSubs.map((_, j) => `<button type="button" class="vs-morph-chip" data-mp-dst-j="${j}" data-mp-hover="dst:${j}">[${j}]</button>`).join("") || `<span class="vs-hint">${dstLive ? "No submobjects on target" : "Target not on screen at current playhead (seek to it, or use MatchingStrings)"}</span>`}
            </div>
          </div>
          ${pairsHtml}
          <div class="vs-field"><label>key_map (for MatchingStrings, e.g. +: -, x: y)</label><input id="vs-mp-keymap" class="vs-input" placeholder="+: -, 2: 2"></div>
          <label class="vs-check"><input type="checkbox" id="vs-mp-fade"${morphFadeUnmatched ? " checked" : ""}> ${morphFromCopy ? "FadeIn unmatched target parts" : "FadeOut/FadeIn unmatched parts"}</label>
          <div class="vs-row">
            <button type="button" class="vs-btn primary" id="vs-mp-apply">Apply Equation Morph</button>
            <button type="button" class="vs-btn" id="vs-mp-clear">Clear</button>
          </div>
        </div>
      `;
    } else if (inspectorSection === "keyframe") {
      const matchNow = findLiveMatchForSelected();
      const curX = matchNow?.center?.[0] ?? 0;
      const curY = matchNow?.center?.[1] ?? 0;
      const curZ = matchNow?.center?.[2] ?? 0;
      const bx = (x) => 20 + x * 140;
      const by = (y) => 110 - y * 80;
      const p1x = bx(splinePts.x1), p1y = by(splinePts.y1);
      const p2x = bx(splinePts.x2), p2y = by(splinePts.y2);

      body = `
        <div class="vs-card">
          <div class="vs-card-h">Keyframe Animator · ${escHtml(activeTargetExpr)}</div>
          <div class="vs-row">
            <div class="vs-field" style="flex:1"><label>Start (s)</label><input id="vs-kf-start" class="vs-input" value="${playheadTime.toFixed(2)}"></div>
            <div class="vs-field" style="flex:1"><label>Duration (s)</label><input id="vs-kf-dur" class="vs-input" value="1.0"></div>
          </div>
          <div class="vs-field"><label>Rate Func</label><select id="vs-kf-rf" class="vs-select">${rateFuncOptsHtml(splinePts.name && (model.custom_rate_funcs || []).includes(splinePts.name) ? splinePts.name : "smooth")}</select></div>
          <div class="vs-row">
            <label class="vs-check"><input type="checkbox" id="vs-kf-use-pos" checked> Pos</label>
            <input id="vs-kf-px" class="vs-input" style="max-width:52px" value="${curX}">
            <input id="vs-kf-py" class="vs-input" style="max-width:52px" value="${curY}">
            <input id="vs-kf-pz" class="vs-input" style="max-width:52px" value="${curZ}">
          </div>
          <div class="vs-row">
            <label class="vs-check"><input type="checkbox" id="vs-kf-use-sc"> Scale</label>
            <input id="vs-kf-sc" class="vs-input" style="max-width:64px" value="1.5">
            <label class="vs-check"><input type="checkbox" id="vs-kf-use-rot"> Rot°</label>
            <input id="vs-kf-rot" class="vs-input" style="max-width:54px" value="90">
            <select id="vs-kf-ax" class="vs-select" style="max-width:44px"><option value="Z">Z</option><option value="X">X</option><option value="Y">Y</option></select>
          </div>
          <div class="vs-row">
            <label class="vs-check"><input type="checkbox" id="vs-kf-use-col"> Color</label>
            <input id="vs-kf-col" class="vs-input" style="max-width:90px" value="YELLOW">
            <label class="vs-check"><input type="checkbox" id="vs-kf-use-op"> Opac</label>
            <input id="vs-kf-op" class="vs-input" style="max-width:52px" value="1.0">
          </div>
          <button type="button" class="vs-btn primary" id="vs-kf-add">+ Add Keyframe Interpolation</button>
        </div>

        <div class="vs-card">
          <div class="vs-card-h">Custom Rate Func Spline Editor</div>
          <div class="vs-row">
            <input id="vs-sp-name" class="vs-input" value="${escHtml(splinePts.name)}" placeholder="custom_ease">
            <button type="button" class="vs-btn primary" id="vs-sp-save">Save Func</button>
          </div>
          <div class="vs-row">
            <button type="button" class="vs-mini" data-sp-pre="0.25,0.1,0.25,1">Ease</button>
            <button type="button" class="vs-mini" data-sp-pre="0.42,0,1,1">In</button>
            <button type="button" class="vs-mini" data-sp-pre="0,0,0.58,1">Out</button>
            <button type="button" class="vs-mini" data-sp-pre="0.34,1.56,0.64,1">Overshoot</button>
            <button type="button" class="vs-mini" data-sp-pre="0.85,0,0.15,1">Snap</button>
            <button type="button" class="vs-mini" data-sp-pre="0,0,1,1">Linear</button>
          </div>
          <svg id="vs-spline-svg" class="vs-spline-svg" viewBox="0 -24 180 188">
            <rect x="20" y="30" width="140" height="80" fill="rgba(7,10,17,0.8)" stroke="rgba(148,163,184,0.25)" stroke-width="1"/>
            <line x1="20" y1="110" x2="160" y2="30" stroke="rgba(148,163,184,0.2)" stroke-dasharray="3,3"/>
            <line id="vs-sp-l1" x1="20" y1="110" x2="${p1x}" y2="${p1y}" stroke="#38bdf8" stroke-width="1.2"/>
            <line id="vs-sp-l2" x1="160" y1="30" x2="${p2x}" y2="${p2y}" stroke="#a78bfa" stroke-width="1.2"/>
            <path id="vs-sp-curve" d="M 20 110 C ${p1x} ${p1y}, ${p2x} ${p2y}, 160 30" fill="none" stroke="#f8fafc" stroke-width="2.2"/>
            <circle cx="20" cy="110" r="3" fill="#94a3b8"/>
            <circle cx="160" cy="30" r="3" fill="#94a3b8"/>
            <circle id="vs-sp-h1" class="vs-sp-handle" cx="${p1x}" cy="${p1y}" r="6" fill="#38bdf8" stroke="#fff" stroke-width="1.5"/>
            <circle id="vs-sp-h2" class="vs-sp-handle" cx="${p2x}" cy="${p2y}" r="6" fill="#a78bfa" stroke="#fff" stroke-width="1.5"/>
          </svg>
          <div id="vs-sp-readout" class="vs-hint" style="font-family:ui-monospace,monospace">cubic-bezier(${splinePts.x1}, ${splinePts.y1}, ${splinePts.x2}, ${splinePts.y2})</div>
        </div>
      `;
    } else if (inspectorSection === "vfx" || selVfx) {
      const target = selVfx ? (selVfx.target || "self.frame") : (obj?.var || "self.frame");
      const applied = (model.vfx || []).filter(v => (v.target || "self.frame") === target);
      const activeVfx = selVfx || applied[0] || null;
      body = `
        <div class="vs-card">
          <div class="vs-card-h">VFX Stack on ${escHtml(target)}</div>
          <div class="vs-hint">Drag any VFX from the left shelf onto a layer or canvas.</div>
          ${applied.length ? applied.map(v => `
            <div class="vs-vfx-item${activeVfx?.id === v.id ? " active" : ""}">
              <span data-pick-vfx="${escHtml(v.id)}"><strong>${escHtml(v.preset)}</strong> <small>L${v.lineno}</small></span>
              <div>
                <button type="button" class="vs-mini" data-vfx-rem-t="${escHtml(v.id)}" title="Remove at playhead (remove_vfx)">Remove @t</button>
                <button type="button" class="vs-mini danger" data-vfx-del="${escHtml(v.id)}" title="Destroy VFX">×</button>
              </div>
            </div>`).join("") : `<div class="vs-hint">No VFX on ${escHtml(target)}.</div>`}
        </div>
        ${activeVfx ? paramInspector.vfxCardHtml(activeVfx) : ""}
      `;
    } else if (inspectorSection === "material") {
      const target = obj?.var || model.objects?.[0]?.var || "mesh";
      const targetObj = obj || model.objects?.[0] || null;
      const MESH3D_CLASSES = new Set([
        "Mesh3D", "Cube3D", "Sphere3D", "Cylinder3D", "Cone3D", "Torus3D",
        "Plane3D", "Prism3D", "Icosphere3D", "ExtrudedMesh", "LatheMesh",
        "LoftMesh", "GLTFMesh", "OBJMesh", "STLMesh", "Mesh",
      ]);
      const supportsModifiers = !targetObj || MESH3D_CLASSES.has(targetObj.class_name) || targetObj.category === "3D Meshes" || targetObj.is_external;
      body = `
        <div class="vs-card">
          <div class="vs-card-h">PBR Material (${escHtml(target)})</div>
          <div class="vs-field"><label>Albedo Color</label><input id="vs-mat-col" class="vs-input" value="BLUE"></div>
          ${renderPaletteHtml("vs-mat-col", true)}
          <div class="vs-slider-row"><span>Roughness</span><input type="range" id="vs-mat-rough" min="0" max="1" step="0.02" value="0.35"><strong id="vs-mat-rough-v">0.35</strong></div>
          <div class="vs-slider-row"><span>Metallic</span><input type="range" id="vs-mat-metal" min="0" max="1" step="0.02" value="0.5"><strong id="vs-mat-metal-v">0.50</strong></div>
          <div class="vs-slider-row"><span>Opacity</span><input type="range" id="vs-mat-op" min="0" max="1" step="0.02" value="1.0"><strong id="vs-mat-op-v">1.00</strong></div>
          <div class="vs-slider-row"><span>Emissive</span><input type="range" id="vs-mat-em" min="0" max="6" step="0.1" value="0.0"><strong id="vs-mat-em-v">0.0</strong></div>
          <button type="button" class="vs-btn primary" id="vs-mat-apply">Apply PBRMaterial</button>
        </div>
        <div class="vs-card">
          <div class="vs-card-h">3D Modifiers</div>
          ${supportsModifiers ? `
          <div class="vs-row">
            ${(catalog.modifiers || []).map(m => `<button type="button" class="vs-btn" data-add-mod="${escHtml(m.name)}">+ ${escHtml(m.name)}</button>`).join("")}
          </div>` : `
          <div class="vs-empty" style="padding:6px 0;text-align:left;">3D modifiers require a <code>Mesh3D</code> object (e.g. Cube3D, Sphere3D, ExtrudedMesh); <code>${escHtml(targetObj.class_name)}</code> does not support <code>add_modifier</code>.</div>`}
        </div>
      `;
    } else if (inspectorSection === "expr") {
      const target = obj?.var || model.objects?.[0]?.var || "mob";
      body = `
        <div class="vs-card">
          <div class="vs-card-h">Expression &amp; Updater Engine (${escHtml(target)})</div>
          <div class="vs-row">
            ${(catalog.updaters || []).map(u => `<button type="button" class="vs-btn" data-expr-preset="${escHtml(u.id)}" title="${escHtml(u.desc)}">${escHtml(u.label)}</button>`).join("")}
          </div>
          <textarea id="vs-expr-code" class="vs-code-box" rows="3">${escHtml(`always_rotate(${target}, rate=45 * DEG)`)}</textarea>
          <div class="vs-row">
            <button type="button" class="vs-btn primary" id="vs-expr-apply">+ Attach Expression</button>
            <button type="button" class="vs-btn" id="vs-expr-clear">Clear</button>
          </div>
        </div>
      `;
    } else if (inspectorSection === "reactive") {
      const target = obj?.var || model.objects?.[0]?.var || "mob";
      const states = (model.reactive || []).filter(r => r.kind !== "bind");
      body = `
        <div class="vs-card">
          <div class="vs-card-h">Reactive State &amp; Bindings</div>
          <div class="vs-row">
            <input id="vs-st-var" class="vs-input" value="progress" placeholder="name">
            <input id="vs-st-init" class="vs-input" value="0.0" placeholder="initial">
            <button type="button" class="vs-btn primary" id="vs-st-add">+ State</button>
          </div>
          <div class="vs-row">
            <select id="vs-bd-prop" class="vs-select">${["x", "y", "z", "scale", "opacity", "color", "width", "height"].map(p => `<option>${p}</option>`).join("")}</select>
            <input id="vs-bd-expr" class="vs-input" value="${escHtml(states[0]?.var || "progress")}">
            <button type="button" class="vs-btn" id="vs-bd-add">Bind</button>
          </div>
          <div class="vs-row">
            <input id="vs-sa-target" class="vs-input" value="1.0" placeholder="target">
            <button type="button" class="vs-btn primary" id="vs-sa-play">Animate State</button>
          </div>
        </div>
      `;
    } else if (obj) {
      // Visual Object Style & Transform Inspector: its parameters, construction and methods
      // come from the class's code (see visual_params.js)
      const generatedCardsHtml = selectedSubPath.length ? "" : paramInspector.objectCardsHtml(obj);
      body = `
        <div class="vs-card">
          <div class="vs-card-h">Visibility &amp; Lifecycle</div>
          <div class="vs-row">
            <button type="button" class="vs-btn${!obj.hidden ? " primary" : ""}" id="vs-vis-show">${UI_ICONS.eye} Visible</button>
            <button type="button" class="vs-btn${obj.hidden ? " primary" : ""}" id="vs-vis-hide">${UI_ICONS.eyeOff} Hidden</button>
            <button type="button" class="vs-btn" id="vs-obj-rem">Remove @t</button>
            <button type="button" class="vs-btn danger" id="vs-obj-del">Destroy</button>
          </div>
        </div>
        ${generatedCardsHtml}

        <div class="vs-card">
          <div class="vs-card-h">Align &amp; Position (or drag on Canvas)</div>
          <div class="vs-align-pad">
            ${["UL", "UP", "UR", "LEFT", "ORIGIN", "RIGHT", "DL", "DOWN", "DR"].map(dir =>
              `<button type="button" class="vs-align-btn" data-align-dir="${dir}" title="Align to ${dir}">${dir === "ORIGIN" ? "●" : dir}</button>`
            ).join("")}
          </div>
          <div class="vs-slider-row"><span>Scale</span><input type="range" id="vs-sl-scale" min="0.2" max="3.0" step="0.1" value="1.0"><strong id="vs-sl-scale-v">1.0×</strong><button type="button" class="vs-mini" id="vs-ap-scale">Set</button></div>
          <div class="vs-slider-row"><span>Rotate</span><input type="range" id="vs-sl-rot" min="-180" max="180" step="5" value="0"><strong id="vs-sl-rot-v">0°</strong><button type="button" class="vs-mini" id="vs-ap-rot">Set</button></div>
          <div class="vs-slider-row"><span>Opacity</span><input type="range" id="vs-sl-op" min="0" max="1" step="0.05" value="1.0"><strong id="vs-sl-op-v">100%</strong><button type="button" class="vs-mini" id="vs-ap-op">Set</button></div>
        </div>

        <div class="vs-card">
          <div class="vs-card-h">Color &amp; Fill</div>
          <div class="vs-row">
            <input id="vs-obj-col" class="vs-input" value="${escHtml(obj.kwargs?.color || "BLUE")}">
            <button type="button" class="vs-btn primary" id="vs-ap-col">Apply</button>
          </div>
          ${renderPaletteHtml("vs-obj-col", true)}
        </div>
        ${(isAxisClass(obj.class_name) || obj.class_name === "NumberLine") ? `
          <div class="vs-card">
            <div class="vs-card-h">${obj.class_name === "NumberLine" ? "NumberLine Numbers" : "Axis Coordinate Numbers"}</div>
            <div class="vs-row">
              <div class="vs-field" style="flex:1"><label>${obj.class_name === "ComplexPlane" ? "Numbers (list)" : "X Values (list/range)"}</label><input id="vs-ax-xvals" class="vs-input" placeholder="${obj.class_name === "NumberLine" ? "[-4, -2, 0, 2, 4]" : "range(-4, 5, 2)"}"></div>
              ${obj.class_name !== "NumberLine" && obj.class_name !== "ComplexPlane" ? `<div class="vs-field" style="flex:1"><label>Y Values</label><input id="vs-ax-yvals" class="vs-input" placeholder="range(-3, 4, 1)"></div>` : ""}
            </div>
            <div class="vs-row">
              ${obj.class_name !== "ComplexPlane" ? `<div class="vs-field" style="flex:1;min-width:0"><label>Exclude</label><input id="vs-ax-excl" class="vs-input" value="${obj.class_name === "NumberLine" ? "" : "[0]"}" placeholder="[0]"></div>` : ""}
              <div class="vs-field" style="flex:0 0 46px;min-width:0"><label>Size</label><input id="vs-ax-fsize" class="vs-input" value="${obj.class_name === "ComplexPlane" ? "36" : "24"}"></div>
              ${obj.class_name !== "ComplexPlane" ? `<div class="vs-field" style="flex:0 0 42px;min-width:0"><label>Dec</label><input id="vs-ax-dec" class="vs-input" value="0"></div>` : ""}
            </div>
            <button type="button" class="vs-btn primary" id="vs-ax-nums-apply">Apply Numbers</button>
          </div>
          <div class="vs-card">
            <div class="vs-card-h">Custom Positioned Numbers</div>
            <div class="vs-row">
              <div class="vs-field" style="flex:1"><label>Placement</label>
                <select id="vs-ax-ckind" class="vs-select">
                  ${obj.class_name === "NumberLine"
                    ? `<option value="number_line">NumberLine (n2p)</option>`
                    : `<option value="x_axis">X Axis (x_axis.n2p)</option><option value="y_axis">Y Axis (y_axis.n2p)</option><option value="point">2D Point (c2p(x, y))</option>`}
                </select>
              </div>
              <div class="vs-field" style="width:68px"><label>Type</label>
                <select id="vs-ax-ccls" class="vs-select">
                  <option value="Typst">Typst</option>
                  <option value="Tex">Tex</option>
                  <option value="Text">Text</option>
                </select>
              </div>
            </div>
            <div class="vs-row">
              <div class="vs-field" style="flex:1"><label>Direction</label>
                <select id="vs-ax-cdir" class="vs-select">
                  <option value="DOWN">DOWN</option>
                  <option value="UP">UP</option>
                  <option value="LEFT">LEFT</option>
                  <option value="RIGHT">RIGHT</option>
                  <option value="UR">UR</option>
                </select>
              </div>
              <div class="vs-field" style="width:58px"><label>Size</label><input id="vs-ax-cfsize" class="vs-input" value="28"></div>
            </div>
            <div class="vs-field">
              <label>Labels</label>
              <div class="vs-ax-crows" id="vs-ax-crows"></div>
              <button type="button" class="vs-mini vs-ax-cadd" id="vs-ax-cadd">+ Add label</button>
            </div>
            <button type="button" class="vs-btn primary" id="vs-ax-custom-apply">+ Add Custom Numbers</button>
          </div>
        ` : ""}
      `;
    }

    const breadcrumbHtml = obj && selectedSubPath.length
      ? `<div class="vs-breadcrumb">
           <button type="button" class="vs-crumb" data-crumb-depth="0">${escHtml(obj.var)}</button>
           ${selectedSubPath.map((idx, d) => `<span>›</span><button type="button" class="vs-crumb${d === selectedSubPath.length - 1 ? " active" : ""}" data-crumb-depth="${d + 1}">[${idx}]</button>`).join("")}
         </div>`
      : "";

    rightDockEl.innerHTML = `
      <div class="vs-insp-head">
        <div><strong>${escHtml(obj ? activeTargetExpr : titleText)}</strong> <span class="vs-tag">${escHtml(subText)}</span></div>
      </div>
      ${breadcrumbHtml}
      <div class="vs-dock-tabs">
        ${secTabs.map(([id, lbl]) => `<button type="button" class="vs-dtab${inspectorSection === id ? " active" : ""}" data-isec="${id}">${lbl}</button>`).join("")}
      </div>
      <div class="vs-dock-scroll">${body}</div>
    `;

    if (inspectorSection === "css" && !step) cssPanel.bind(rightDockEl);

    // Submobject breadcrumb navigation (step back up to parent mobject/submobject)
    rightDockEl.querySelectorAll("[data-crumb-depth]").forEach(btn => {
      btn.addEventListener("click", () => {
        const d = Number(btn.dataset.crumbDepth);
        selectedSubPath = selectedSubPath.slice(0, d);
        renderAll();
      });
    });

    // Wire Inspector events
    rightDockEl.querySelectorAll("[data-isec]").forEach(btn => {
      btn.addEventListener("click", () => {
        if (selected.type === "step") selected = { type: "camera", id: "self.frame" };
        inspectorSection = btn.dataset.isec;
        renderRightDock();
      });
    });

    // Swatches & Custom Color Picker
    rightDockEl.querySelectorAll("[data-sw-for]").forEach(btn => {
      btn.addEventListener("click", () => {
        const inp = rightDockEl.querySelector("#" + btn.dataset.swFor);
        if (inp) {
          inp.value = btn.dataset.swVal;
          inp.dispatchEvent(new Event("input", { bubbles: true }));
        }
      });
    });
    const resolveHexColor = (raw) => {
      const s = String(raw || "").trim().replace(/^["']|["']$/g, "");
      if (/^#[0-9a-fA-F]{6}$/.test(s)) return s.toLowerCase();
      if (/^#[0-9a-fA-F]{3}$/.test(s)) return ("#" + s[1] + s[1] + s[2] + s[2] + s[3] + s[3]).toLowerCase();
      const hit = (catalog?.colors || []).find(([n]) => n === s);
      return hit ? hit[1].toLowerCase() : null;
    };
    rightDockEl.querySelectorAll("[data-pick-for]").forEach(picker => {
      const inp = rightDockEl.querySelector("#" + picker.dataset.pickFor);
      const syncFromInput = () => {
        if (!inp) return;
        const hex = resolveHexColor(inp.value);
        if (hex) picker.value = hex;
      };
      syncFromInput();
      inp?.addEventListener("input", syncFromInput);
      inp?.addEventListener("change", syncFromInput);
      picker.addEventListener("input", () => {
        if (!inp) return;
        const hex = picker.value.toUpperCase();
        inp.value = picker.dataset.pickQuote === "1" ? `"${hex}"` : hex;
        inp.dispatchEvent(new Event("input", { bubbles: true }));
      });
    });

    // Live slider value labels
    const bindSlider = (slId, lblId, fmt) => {
      const sl = rightDockEl.querySelector("#" + slId);
      const lb = rightDockEl.querySelector("#" + lblId);
      if (sl && lb) sl.addEventListener("input", () => { lb.textContent = fmt(sl.value); });
    };
    bindSlider("vs-sl-scale", "vs-sl-scale-v", v => `${Number(v).toFixed(1)}×`);
    bindSlider("vs-sl-rot", "vs-sl-rot-v", v => `${v}°`);
    bindSlider("vs-sl-op", "vs-sl-op-v", v => `${Math.round(Number(v) * 100)}%`);
    bindSlider("vs-cam-th", "vs-cam-th-v", v => `${v}°`);
    bindSlider("vs-cam-ph", "vs-cam-ph-v", v => `${v}°`);
    bindSlider("vs-cam-h", "vs-cam-h-v", v => Number(v).toFixed(1));
    bindSlider("vs-mat-rough", "vs-mat-rough-v", v => Number(v).toFixed(2));
    bindSlider("vs-mat-metal", "vs-mat-metal-v", v => Number(v).toFixed(2));
    bindSlider("vs-mat-op", "vs-mat-op-v", v => Number(v).toFixed(2));
    bindSlider("vs-mat-em", "vs-mat-em-v", v => Number(v).toFixed(1));
    bindSlider("vs-step-dur-sl", "vs-step-dur-val", v => `${Number(v).toFixed(1)}s`);

    // Object Style actions
    if (obj) {
      rightDockEl.querySelector("#vs-vis-show")?.addEventListener("click", () => applyOp({ op: "set_visibility", target: obj.var, hidden: false }));
      rightDockEl.querySelector("#vs-vis-hide")?.addEventListener("click", () => applyOp({ op: "set_visibility", target: obj.var, hidden: true }));
      rightDockEl.querySelector("#vs-obj-rem")?.addEventListener("click", () => applyOp({ op: "remove_from_scene", target: obj.var }));
      rightDockEl.querySelector("#vs-obj-del")?.addEventListener("click", () => applyOp({ op: "destroy_object", target: obj.var, remove_references: true }));

      if (!selectedSubPath.length) paramInspector.wireObjectCards(rightDockEl, obj, activeTargetExpr);
      rightDockEl.querySelectorAll("[data-align-dir]").forEach(btn => {
        btn.addEventListener("click", () => {
          const d = btn.dataset.alignDir;
          if (d === "ORIGIN") applyOp({ op: "object_method", target: obj.var, method: "move_to", args: ["ORIGIN"] });
          else if (["UL", "UR", "DL", "DR"].includes(d)) applyOp({ op: "object_method", target: obj.var, method: "to_corner", args: [d] });
          else applyOp({ op: "object_method", target: obj.var, method: "to_edge", args: [d] });
        });
      });
      const quickPreview = (id, method, toArgs) => {
        rightDockEl.querySelector(id)?.addEventListener("input", e => paramInspector.previewMethod(obj, method, toArgs(e.target.value)));
      };
      quickPreview("#vs-sl-scale", "scale", v => [String(v)]);
      quickPreview("#vs-sl-rot", "rotate", v => [`${v} * DEG`]);
      quickPreview("#vs-sl-op", "set_opacity", v => [String(v)]);
      quickPreview("#vs-obj-col", "set_color", v => [v.trim() || "WHITE"]);
      rightDockEl.querySelector("#vs-ap-scale")?.addEventListener("click", () => applyOp({ op: "object_method", target: activeTargetExpr, method: "scale", args: [rightDockEl.querySelector("#vs-sl-scale").value] }));
      rightDockEl.querySelector("#vs-ap-rot")?.addEventListener("click", () => applyOp({ op: "object_method", target: activeTargetExpr, method: "rotate", args: [`${rightDockEl.querySelector("#vs-sl-rot").value} * DEG`] }));
      rightDockEl.querySelector("#vs-ap-op")?.addEventListener("click", () => applyOp({ op: "object_method", target: activeTargetExpr, method: "set_opacity", args: [rightDockEl.querySelector("#vs-sl-op").value] }));
      rightDockEl.querySelector("#vs-ap-col")?.addEventListener("click", () => applyOp({ op: "object_method", target: activeTargetExpr, method: "set_color", args: [rightDockEl.querySelector("#vs-obj-col").value.trim()] }));
      rightDockEl.querySelector("#vs-ax-nums-apply")?.addEventListener("click", () => {
        applyOp({
          op: "configure_axis_numbers",
          target: obj.var,
          class_name: obj.class_name,
          x_values: rightDockEl.querySelector("#vs-ax-xvals")?.value.trim() || "",
          y_values: rightDockEl.querySelector("#vs-ax-yvals")?.value.trim() || "",
          excluding: rightDockEl.querySelector("#vs-ax-excl")?.value.trim() || "",
          font_size: rightDockEl.querySelector("#vs-ax-fsize")?.value.trim() || "",
          num_decimal_places: rightDockEl.querySelector("#vs-ax-dec")?.value.trim() || "",
        });
      });
      // One row per label: where it goes (a number, or x and y for a 2D point) and what it says
      const rowsEl = rightDockEl.querySelector("#vs-ax-crows");
      const kindEl = rightDockEl.querySelector("#vs-ax-ckind");
      const isPoint = () => kindEl?.value === "point";
      // What people type for a position, as Python: π → PI, 2π → 2*PI, ½ → 1/2, − → -
      const posExpr = txt => String(txt || "").trim()
        .replace(/[−–]/g, "-").replace(/×/g, "*").replace(/÷/g, "/")
        .replace(/½/g, "(1/2)").replace(/¼/g, "(1/4)").replace(/¾/g, "(3/4)")
        .replace(/(\d)\s*(π|pi\b|PI\b|τ|tau\b|TAU\b)/g, "$1*$2")
        .replace(/π|\bpi\b/g, "PI").replace(/τ|\btau\b/g, "TAU");
      const readRows = () => [...rowsEl.querySelectorAll(".vs-ax-crow")].map(r => ({
        x: r.querySelector("[data-cx]")?.value ?? "",
        y: r.querySelector("[data-cy]")?.value ?? "",
        label: r.querySelector("[data-clabel]")?.value ?? "",
      }));
      const rowHtml = (row, i) => `
        <div class="vs-ax-crow">
          ${isPoint()
            ? `<input class="vs-input" data-cx value="${escHtml(row.x)}" placeholder="x" title="x (e.g. 2, π/2, -1.5)">
               <input class="vs-input" data-cy value="${escHtml(row.y)}" placeholder="y" title="y">`
            : `<input class="vs-input" data-cx value="${escHtml(row.x)}" placeholder="${["π", "1.5", "-2"][i % 3]}" title="Where on the axis (e.g. 2, π/2, -1.5)">`}
          <input class="vs-input vs-ax-clabel" data-clabel value="${escHtml(row.label)}" placeholder="Label (blank: the number)">
          <button type="button" class="vs-mini vs-ax-cdel" data-cdel="${i}" title="Remove">×</button>
        </div>`;
      const drawRows = rows => {
        if (!rowsEl) return;
        rowsEl.innerHTML = (rows.length ? rows : [{ x: "", y: "", label: "" }]).map(rowHtml).join("");
        rowsEl.querySelectorAll("[data-cdel]").forEach(btn => btn.addEventListener("click", () => {
          const rows = readRows();
          rows.splice(Number(btn.dataset.cdel), 1);
          drawRows(rows);
        }));
        // Enter in the last row starts the next one
        rowsEl.querySelectorAll("input").forEach(inp => inp.addEventListener("keydown", ev => {
          if (ev.key !== "Enter") return;
          ev.preventDefault();
          const rows = readRows();
          const at = [...rowsEl.querySelectorAll(".vs-ax-crow")].indexOf(inp.closest(".vs-ax-crow"));
          if (at === rows.length - 1) {
            drawRows([...rows, { x: "", y: "", label: "" }]);
            rowsEl.querySelector(".vs-ax-crow:last-child [data-cx]")?.focus();
          } else {
            rowsEl.querySelectorAll(".vs-ax-crow")[at + 1]?.querySelector("[data-cx]")?.focus();
          }
        }));
      };
      drawRows([]);
      kindEl?.addEventListener("change", () => drawRows(readRows()));
      rightDockEl.querySelector("#vs-ax-cadd")?.addEventListener("click", () => {
        drawRows([...readRows(), { x: "", y: "", label: "" }]);
        rowsEl.querySelector(".vs-ax-crow:last-child [data-cx]")?.focus();
      });

      rightDockEl.querySelector("#vs-ax-custom-apply")?.addEventListener("click", () => {
        const entries = readRows().map(r => {
          const x = posExpr(r.x);
          const y = posExpr(r.y);
          if (!x || (isPoint() && !y)) return null;
          const pos = isPoint() ? `${x}, ${y}` : x;
          const label = r.label.trim() || (isPoint() ? `(${r.x.trim()}, ${r.y.trim()})` : r.x.trim());
          return { pos, label };
        }).filter(Boolean);
        if (!entries.length) {
          showToast?.("Give at least one label a position.", 1800);
          return;
        }
        applyOp({
          op: "add_axis_custom_numbers",
          target: obj.var,
          axis_kind: rightDockEl.querySelector("#vs-ax-ckind")?.value || (obj.class_name === "NumberLine" ? "number_line" : "x_axis"),
          label_cls: rightDockEl.querySelector("#vs-ax-ccls")?.value || "Typst",
          direction: rightDockEl.querySelector("#vs-ax-cdir")?.value || "DOWN",
          font_size: rightDockEl.querySelector("#vs-ax-cfsize")?.value.trim() || "28",
          entries,
        });
      });
    }

    // Camera actions
    const camArgs = () => `${rightDockEl.querySelector("#vs-cam-th")?.value || 0}, ${rightDockEl.querySelector("#vs-cam-ph")?.value || 0}, 0, (0, 0, 0), ${rightDockEl.querySelector("#vs-cam-h")?.value || 8}`;
    rightDockEl.querySelector("#vs-cam-set")?.addEventListener("click", () => applyOp({ op: "camera_action", code: `self.frame.reorient(${camArgs()})` }));
    rightDockEl.querySelector("#vs-cam-anim")?.addEventListener("click", () => {
      const th = Number(rightDockEl.querySelector("#vs-cam-th")?.value || 0);
      const ph = Number(rightDockEl.querySelector("#vs-cam-ph")?.value || 0);
      const h = Number(rightDockEl.querySelector("#vs-cam-h")?.value || 8);
      if (Math.abs(th) < 1e-6 && Math.abs(ph) < 1e-6 && Math.abs(h - 8) < 1e-6) {
        if (typeof showToast === "function") showToast("Adjust Theta, Phi, or Zoom before animating the camera.", 2600);
        return;
      }
      applyOp({ op: "camera_action", code: `self.play(self.frame.animate.reorient(${camArgs()}), run_time=1.5)` });
    });
    rightDockEl.querySelector("#vs-cam-shake")?.addEventListener("click", () => applyOp({ op: "camera_action", code: "self.play(CameraShake(self.frame, intensity=0.25, run_time=0.6))" }));
    rightDockEl.querySelector("#vs-cam-orbit")?.addEventListener("click", () => applyOp({ op: "camera_action", code: "self.frame.add_ambient_rotation(15 * DEG)" }));
    rightDockEl.querySelector("#vs-cam-bg-apply")?.addEventListener("click", () => applyOp({ op: "camera_action", code: `self.set_background_color(${JSON.stringify(rightDockEl.querySelector("#vs-cam-bg").value.trim())})` }));
    rightDockEl.querySelector("#vs-cam-env")?.addEventListener("click", () => applyOp({ op: "camera_action", code: "self.set_environment(gradient_environment())" }));
    rightDockEl.querySelector("#vs-cam-dof")?.addEventListener("click", () => applyOp({ op: "add_vfx", target: "self.frame", preset: "DepthOfField", kwargs: { aperture: "1.2" } }));
    rightDockEl.querySelector("#vs-cam-haze")?.addEventListener("click", () => applyOp({ op: "add_vfx", target: "self.frame", preset: "Haze", kwargs: { density: "0.002" } }));

    // VFX actions
    rightDockEl.querySelectorAll("[data-pick-vfx]").forEach(el => el.addEventListener("click", () => { selected = { type: "vfx", id: el.dataset.pickVfx }; renderRightDock(); }));
    rightDockEl.querySelectorAll("[data-vfx-rem-t]").forEach(btn => btn.addEventListener("click", () => {
      const v = (model.vfx || []).find(x => x.id === btn.dataset.vfxRemT);
      if (v) applyOp({ op: "remove_vfx_at_step", target: v.target || "self.frame", preset: v.preset.split(".")[0] });
    }));
    rightDockEl.querySelectorAll("[data-vfx-del]").forEach(btn => btn.addEventListener("click", () => {
      const v = (model.vfx || []).find(x => x.id === btn.dataset.vfxDel);
      if (v) applyOp({ op: "destroy_vfx", lineno: v.lineno, end_lineno: v.end_lineno });
    }));
    if (inspectorSection === "vfx" || selVfx) {
      const target = selVfx ? (selVfx.target || "self.frame") : (obj?.var || "self.frame");
      const activeVfx = selVfx || (model.vfx || []).find(v => (v.target || "self.frame") === target);
      if (activeVfx) {
        paramInspector.wireVfxCard(rightDockEl, activeVfx, kw => applyOp({
          op: "update_vfx", lineno: activeVfx.lineno, end_lineno: activeVfx.end_lineno, var: activeVfx.var,
          target: activeVfx.target || "self.frame", preset: activeVfx.preset.split(".")[0], kwargs: kw,
        }));
      }
    }

    // Material & Modifiers
    rightDockEl.querySelector("#vs-mat-apply")?.addEventListener("click", () => {
      const target = obj?.var || model.objects?.[0]?.var;
      if (!target) return;
      applyOp({
        op: "set_material",
        target,
        kwargs: {
          color: rightDockEl.querySelector("#vs-mat-col").value.trim(),
          roughness: rightDockEl.querySelector("#vs-mat-rough").value,
          metallic: rightDockEl.querySelector("#vs-mat-metal").value,
          opacity: rightDockEl.querySelector("#vs-mat-op").value,
          emissive_strength: rightDockEl.querySelector("#vs-mat-em").value,
        },
      });
    });
    rightDockEl.querySelectorAll("[data-add-mod]").forEach(btn => btn.addEventListener("click", () => {
      const target = obj?.var || model.objects?.[0]?.var;
      const spec = catalog.modifiers.find(m => m.name === btn.dataset.addMod);
      if (target && spec) applyOp({ op: "add_modifier", target, modifier: spec.name, kwargs: spec.defaults || {} });
    }));

    // Expressions
    rightDockEl.querySelectorAll("[data-expr-preset]").forEach(btn => btn.addEventListener("click", () => {
      const target = obj?.var || model.objects?.[0]?.var || "mob";
      const preset = catalog.updaters.find(u => u.id === btn.dataset.exprPreset);
      const box = rightDockEl.querySelector("#vs-expr-code");
      if (preset && box) {
        let code = preset.template.replaceAll("{mob}", target);
        (preset.params || []).forEach(p => { code = code.replaceAll(`{${p.name}}`, p.default); });
        box.value = code;
      }
    }));
    rightDockEl.querySelector("#vs-expr-apply")?.addEventListener("click", () => {
      const code = rightDockEl.querySelector("#vs-expr-code")?.value.trim();
      if (code) applyOp({ op: "add_updater", code });
    });
    rightDockEl.querySelector("#vs-expr-clear")?.addEventListener("click", () => {
      const target = obj?.var || model.objects?.[0]?.var;
      if (target) applyOp({ op: "clear_updaters", target, action: "clear" });
    });

    // Reactive
    rightDockEl.querySelector("#vs-st-add")?.addEventListener("click", () => applyOp({
      op: "add_reactive_state", class_name: "State",
      var: rightDockEl.querySelector("#vs-st-var").value.trim(),
      initial: rightDockEl.querySelector("#vs-st-init").value.trim() || "0.0",
    }));
    rightDockEl.querySelector("#vs-bd-add")?.addEventListener("click", () => applyOp({
      op: "add_reactive_bind",
      target: obj?.var || model.objects?.[0]?.var,
      prop: rightDockEl.querySelector("#vs-bd-prop").value,
      expr: rightDockEl.querySelector("#vs-bd-expr").value.trim(),
    }));
    rightDockEl.querySelector("#vs-sa-play")?.addEventListener("click", () => applyOp({
      op: "add_animation",
      target: rightDockEl.querySelector("#vs-bd-expr").value.trim(),
      animation: "animate_to",
      args: [rightDockEl.querySelector("#vs-sa-target").value.trim() || "1.0"],
      anim_kwargs: { run_time: "1.0", rate_func: "bouncy_spring" },
    }));

    // Step / Script editing
    rightDockEl.querySelector("#vs-insert-script-btn")?.addEventListener("click", () => {
      const code = rightDockEl.querySelector("#vs-new-script")?.value;
      if (code?.trim()) applyOp({ op: "insert_custom_code", code });
    });

    // Two-Mobject Transform & Path Controls
    const trArcSl = rightDockEl.querySelector("#vs-tr-arc");
    const trArcVal = rightDockEl.querySelector("#vs-tr-arc-v");
    trArcSl?.addEventListener("input", () => { if (trArcVal) trArcVal.textContent = `${trArcSl.value}°`; });
    rightDockEl.querySelectorAll("[data-tr-arc]").forEach(btn => {
      btn.addEventListener("click", () => {
        if (trArcSl) trArcSl.value = btn.dataset.trArc;
        if (trArcVal) trArcVal.textContent = `${btn.dataset.trArc}°`;
      });
    });
    rightDockEl.querySelector("#vs-tr-apply")?.addEventListener("click", () => {
      const src = rightDockEl.querySelector("#vs-tr-src")?.value.trim();
      const dst = rightDockEl.querySelector("#vs-tr-dst")?.value.trim();
      if (!src || !dst) { showToast?.("Specify both Source and Target mobjects.", 2000); return; }
      const deg = Number(trArcSl?.value || 0);
      const arcMap = { 90: "PI / 2", "-90": "-PI / 2", 180: "PI", "-180": "-PI", 45: "PI / 4", "-45": "-PI / 4" };
      const arcExpr = deg === 0 ? "0" : (arcMap[deg] || `${deg} * DEGREES`);
      applyOp({
        op: "add_transform",
        animation: rightDockEl.querySelector("#vs-tr-kind")?.value || "Transform",
        source: src,
        target_mob: dst,
        path_arc: arcExpr,
        path_func: rightDockEl.querySelector("#vs-tr-pfunc")?.value || "straight_path",
        run_time: rightDockEl.querySelector("#vs-tr-rt")?.value.trim() || "1.2",
        rate_func: rightDockEl.querySelector("#vs-tr-rf")?.value || "smooth",
      });
    });

    // Typst -> Typst Equation Morph Studio
    const degToArcExpr = (deg) => {
      const n = Number(deg || 0);
      if (n === 0) return "0";
      if (n === 90) return "PI / 2";
      if (n === -90) return "-PI / 2";
      if (n === 180) return "PI";
      if (n === -180) return "-PI";
      return `${n} * DEGREES`;
    };
    rightDockEl.querySelector("#vs-mp-src")?.addEventListener("change", (e) => {
      morphSrcVar = e.target.value;
      morphPairs = [];
      morphPendingSrc = null;
      renderRightDock();
    });
    rightDockEl.querySelector("#vs-mp-dst")?.addEventListener("change", (e) => {
      morphDstVar = e.target.value;
      morphPairs = [];
      morphPendingSrc = null;
      renderRightDock();
    });
    rightDockEl.querySelector("#vs-mp-mode")?.addEventListener("change", (e) => {
      morphMode = e.target.value;
    });
    rightDockEl.querySelector("#vs-mp-from-copy")?.addEventListener("change", (e) => {
      morphFromCopy = e.target.checked;
      renderRightDock();
    });
    const mpArcSlider = rightDockEl.querySelector("#vs-mp-arc");
    const mpArcLabel = rightDockEl.querySelector("#vs-mp-arc-v");
    mpArcSlider?.addEventListener("input", () => {
      morphPathArcDeg = Number(mpArcSlider.value || 0);
      if (mpArcLabel) mpArcLabel.textContent = `${morphPathArcDeg}°`;
    });
    rightDockEl.querySelectorAll("[data-mp-arc]").forEach(btn => {
      btn.addEventListener("click", () => {
        morphPathArcDeg = Number(btn.dataset.mpArc || 0);
        if (mpArcSlider) mpArcSlider.value = String(morphPathArcDeg);
        if (mpArcLabel) mpArcLabel.textContent = `${morphPathArcDeg}°`;
      });
    });
    rightDockEl.querySelector("#vs-mp-pfunc")?.addEventListener("change", (e) => {
      morphPathFunc = e.target.value;
    });
    rightDockEl.querySelector("#vs-mp-pair-tr")?.addEventListener("change", (e) => {
      morphPairTr = e.target.value;
    });
    rightDockEl.querySelector("#vs-mp-rt")?.addEventListener("change", (e) => {
      morphRunTime = e.target.value.trim() || "1.2";
    });
    rightDockEl.querySelector("#vs-mp-rf")?.addEventListener("change", (e) => {
      morphRateFunc = e.target.value;
    });
    rightDockEl.querySelector("#vs-mp-fade")?.addEventListener("change", (e) => {
      morphFadeUnmatched = e.target.checked;
    });
    rightDockEl.querySelectorAll("[data-mp-src-i]").forEach(btn => {
      btn.addEventListener("click", () => {
        morphPendingSrc = Number(btn.dataset.mpSrcI);
        renderRightDock();
      });
    });
    rightDockEl.querySelectorAll("[data-mp-dst-j]").forEach(btn => {
      btn.addEventListener("click", () => {
        if (morphPendingSrc === null) { showToast?.("Pick a Source part [i] first.", 1600); return; }
        const tr = morphFromCopy ? "TransformFromCopy" : (rightDockEl.querySelector("#vs-mp-pair-tr")?.value || morphPairTr || "ReplacementTransform");
        const pa = degToArcExpr(morphPathArcDeg);
        const pf = rightDockEl.querySelector("#vs-mp-pfunc")?.value || morphPathFunc || "straight_path";
        morphPairs.push({ src_idx: morphPendingSrc, dst_idx: Number(btn.dataset.mpDstJ), transform: tr, path_arc: pa, path_func: pf });
        morphPendingSrc = null;
        renderRightDock();
      });
    });
    rightDockEl.querySelectorAll("[data-mp-hover]").forEach(btn => {
      btn.addEventListener("pointerenter", () => {
        const [which, idxStr] = btn.dataset.mpHover.split(":");
        const varName = rightDockEl.querySelector(which === "src" ? "#vs-mp-src" : "#vs-mp-dst")?.value;
        const mObj = (model.objects || []).find(o => o.var === varName);
        const liveM = mObj ? findLiveMatchForObj(mObj) : null;
        const sub = (liveM?.submobjects || []).find(s => s.depth === 1 && s.sub_path?.[0] === Number(idxStr));
        if (sub) updateHoverBox({ varName, subPath: [Number(idxStr)], label: `${varName}[${idxStr}]`, uv: sub.uv });
      });
      btn.addEventListener("pointerleave", () => updateHoverBox(null));
    });
    rightDockEl.querySelectorAll("[data-del-mpair]").forEach(btn => {
      btn.addEventListener("click", () => {
        morphPairs.splice(Number(btn.dataset.delMpair), 1);
        renderRightDock();
      });
    });
    rightDockEl.querySelector("#vs-mp-clear")?.addEventListener("click", () => {
      morphPairs = [];
      morphPendingSrc = null;
      renderRightDock();
    });
    rightDockEl.querySelector("#vs-mp-apply")?.addEventListener("click", () => {
      const srcVar = rightDockEl.querySelector("#vs-mp-src")?.value || morphSrcVar;
      const dstVar = rightDockEl.querySelector("#vs-mp-dst")?.value || morphDstVar;
      const mode = rightDockEl.querySelector("#vs-mp-mode")?.value || morphMode || "manual";
      if (!srcVar || !dstVar) return;
      const kmRaw = rightDockEl.querySelector("#vs-mp-keymap")?.value.trim() || "";
      const keyMap = {};
      if (kmRaw) {
        kmRaw.split(",").forEach(pair => {
          const [k, v] = pair.split(":").map(s => s.trim());
          if (k && v !== undefined) keyMap[k] = v;
        });
      }
      const srcObjM = (model.objects || []).find(o => o.var === srcVar);
      const dstObjM = (model.objects || []).find(o => o.var === dstVar);
      const srcCnt = ((srcObjM ? findLiveMatchForObj(srcObjM)?.submobjects : []) || []).filter(s => s.depth === 1).length;
      const dstCnt = ((dstObjM ? findLiveMatchForObj(dstObjM)?.submobjects : []) || []).filter(s => s.depth === 1).length;
      applyOp({
        op: "add_typst_morph",
        source_var: srcVar,
        target_var: dstVar,
        mode,
        from_copy: Boolean(rightDockEl.querySelector("#vs-mp-from-copy")?.checked),
        pairs: morphPairs,
        key_map: keyMap,
        src_count: srcCnt,
        dst_count: dstCnt,
        fade_unmatched: Boolean(rightDockEl.querySelector("#vs-mp-fade")?.checked),
        path_arc: degToArcExpr(morphPathArcDeg),
        path_func: rightDockEl.querySelector("#vs-mp-pfunc")?.value || morphPathFunc || "straight_path",
        run_time: rightDockEl.querySelector("#vs-mp-rt")?.value.trim() || morphRunTime || "1.2",
        rate_func: rightDockEl.querySelector("#vs-mp-rf")?.value || morphRateFunc || "smooth",
      });
    });

    // Keyframe Interpolator
    rightDockEl.querySelector("#vs-kf-add")?.addEventListener("click", () => {
      const props = {};
      if (rightDockEl.querySelector("#vs-kf-use-pos")?.checked) {
        props.position = [
          Number(rightDockEl.querySelector("#vs-kf-px")?.value || 0),
          Number(rightDockEl.querySelector("#vs-kf-py")?.value || 0),
          Number(rightDockEl.querySelector("#vs-kf-pz")?.value || 0),
        ];
      }
      if (rightDockEl.querySelector("#vs-kf-use-sc")?.checked) props.scale = Number(rightDockEl.querySelector("#vs-kf-sc")?.value || 1);
      if (rightDockEl.querySelector("#vs-kf-use-rot")?.checked) {
        props.rotate_deg = Number(rightDockEl.querySelector("#vs-kf-rot")?.value || 0);
        props.rotate_axis = rightDockEl.querySelector("#vs-kf-ax")?.value || "Z";
      }
      if (rightDockEl.querySelector("#vs-kf-use-col")?.checked) props.color = rightDockEl.querySelector("#vs-kf-col")?.value.trim();
      if (rightDockEl.querySelector("#vs-kf-use-op")?.checked) props.opacity = Number(rightDockEl.querySelector("#vs-kf-op")?.value || 1);
      applyOp({
        op: "add_keyframe",
        target: activeTargetExpr,
        start_time: Number(rightDockEl.querySelector("#vs-kf-start")?.value || playheadTime),
        duration: Number(rightDockEl.querySelector("#vs-kf-dur")?.value || 1.0),
        rate_func: rightDockEl.querySelector("#vs-kf-rf")?.value || "smooth",
        props,
      });
    });

    // Interactive Cubic-Bezier Spline Editor for Custom Rate Funcs
    const splineSvg = rightDockEl.querySelector("#vs-spline-svg");
    if (splineSvg) {
      const updateSplineSvg = () => {
        const bx = (x) => 20 + x * 140;
        const by = (y) => 110 - y * 80;
        const p1x = bx(splinePts.x1), p1y = by(splinePts.y1);
        const p2x = bx(splinePts.x2), p2y = by(splinePts.y2);
        splineSvg.querySelector("#vs-sp-h1")?.setAttribute("cx", p1x);
        splineSvg.querySelector("#vs-sp-h1")?.setAttribute("cy", p1y);
        splineSvg.querySelector("#vs-sp-h2")?.setAttribute("cx", p2x);
        splineSvg.querySelector("#vs-sp-h2")?.setAttribute("cy", p2y);
        splineSvg.querySelector("#vs-sp-l1")?.setAttribute("x2", p1x);
        splineSvg.querySelector("#vs-sp-l1")?.setAttribute("y2", p1y);
        splineSvg.querySelector("#vs-sp-l2")?.setAttribute("x2", p2x);
        splineSvg.querySelector("#vs-sp-l2")?.setAttribute("y2", p2y);
        splineSvg.querySelector("#vs-sp-curve")?.setAttribute("d", `M 20 110 C ${p1x} ${p1y}, ${p2x} ${p2y}, 160 30`);
        const rd = rightDockEl.querySelector("#vs-sp-readout");
        if (rd) rd.textContent = `cubic-bezier(${splinePts.x1}, ${splinePts.y1}, ${splinePts.x2}, ${splinePts.y2})`;
      };
      const bindHandle = (id, which) => {
        const h = splineSvg.querySelector("#" + id);
        if (!h) return;
        h.addEventListener("pointerdown", (e) => {
          e.preventDefault();
          const onMove = (ev) => {
            const r = splineSvg.getBoundingClientRect();
            const sx = ((ev.clientX - r.left) / Math.max(r.width, 1)) * 180;
            const sy = -24 + ((ev.clientY - r.top) / Math.max(r.height, 1)) * 188;
            const nx = Math.round(Math.max(0, Math.min(1, (sx - 20) / 140)) * 100) / 100;
            const ny = Math.round(Math.max(-0.5, Math.min(1.6, (110 - sy) / 80)) * 100) / 100;
            if (which === 1) { splinePts.x1 = nx; splinePts.y1 = ny; }
            else { splinePts.x2 = nx; splinePts.y2 = ny; }
            updateSplineSvg();
          };
          const onUp = () => { window.removeEventListener("pointermove", onMove); window.removeEventListener("pointerup", onUp); };
          window.addEventListener("pointermove", onMove);
          window.addEventListener("pointerup", onUp);
        });
      };
      bindHandle("vs-sp-h1", 1);
      bindHandle("vs-sp-h2", 2);
      rightDockEl.querySelectorAll("[data-sp-pre]").forEach(btn => {
        btn.addEventListener("click", () => {
          const [x1, y1, x2, y2] = btn.dataset.spPre.split(",").map(Number);
          splinePts.x1 = x1; splinePts.y1 = y1; splinePts.x2 = x2; splinePts.y2 = y2;
          updateSplineSvg();
        });
      });
      rightDockEl.querySelector("#vs-sp-save")?.addEventListener("click", () => {
        splinePts.name = rightDockEl.querySelector("#vs-sp-name")?.value.trim() || "custom_ease";
        applyOp({ op: "add_custom_rate_func", ...splinePts });
      });
    }
    if (step) {
      rightDockEl.querySelector("#vs-step-dur-sl")?.addEventListener("change", (e) => {
        applyOp({ op: "set_play_duration", lineno: step.lineno, end_lineno: step.end_lineno, duration: Number(e.target.value) });
      });
      rightDockEl.querySelector("#vs-step-save")?.addEventListener("click", () => {
        const code = rightDockEl.querySelector("#vs-step-src")?.value;
        if (code?.trim()) applyOp({ op: "edit_step_code", lineno: step.lineno, end_lineno: step.end_lineno, code });
      });
      rightDockEl.querySelector("#vs-step-del")?.addEventListener("click", () => {
        applyOp({ op: "delete_step", lineno: step.lineno, end_lineno: step.end_lineno });
      });
    }
    if (prevTrState) {
      const setV = (sel, val) => { const el = rightDockEl.querySelector(sel); if (el && val !== undefined) el.value = val; };
      setV("#vs-tr-src", prevTrState.src);
      setV("#vs-tr-dst", prevTrState.dst);
      setV("#vs-tr-kind", prevTrState.kind);
      setV("#vs-tr-arc", prevTrState.arc);
      if (prevTrState.arc !== undefined) {
        const lbl = rightDockEl.querySelector("#vs-tr-arc-v");
        if (lbl) lbl.textContent = `${prevTrState.arc}°`;
      }
      setV("#vs-tr-pfunc", prevTrState.pfunc);
      setV("#vs-tr-rt", prevTrState.rt);
      setV("#vs-tr-rf", prevTrState.rf);
    }
    rightDockEl.scrollTop = prevScrollTop;
  }

  // -------------------------------------------------------------------------
  // 4. BOTTOM DOCK — Horizontal Multi-Track Timeline (After Effects Style!)
  // -------------------------------------------------------------------------
  function renderBottomDock() {
    if (!bottomDockEl || !model || !model.ok) return;
    const totalDur = Math.max(Number(model.total_duration || 0), liveDuration);
    const rulerDur = Math.max(totalDur, 4.0);
    if (totalDur > 0 && playheadTime > totalDur) playheadTime = totalDur;
    const laneWidth = Math.max(640, Math.ceil((rulerDur + 1.5) * pxPerSec));

    // Build tracks: Camera + each object + Scripts/Global
    const tracks = [{ id: "self.frame", label: "Camera", sub: "frame", kind: "camera", hidden: false }];
    for (const o of model.objects || []) {
      tracks.push({ id: o.var, label: o.var, sub: o.class_name, kind: o.is_external ? "script" : "object", hidden: o.hidden });
    }
    tracks.push({ id: "__scene__", label: "Scene / Scripts", sub: "global", kind: "script", hidden: false });

    const stepsByTrack = new Map(tracks.map(t => [t.id, []]));
    for (const st of model.steps || []) {
      let targetTrack = "__scene__";
      if (st.kind === "camera" || st.target === "self.frame") targetTrack = "self.frame";
      else if (st.target && stepsByTrack.has(st.target)) targetTrack = st.target;
      else if (st.targets?.length === 1 && stepsByTrack.has(st.targets[0])) targetTrack = st.targets[0];
      else if ((st.kind === "play" || st.kind === "play_bg") && st.animations?.length) {
        const firstT = st.animations[0].target;
        if (firstT && stepsByTrack.has(firstT)) targetTrack = firstT;
      }
      stepsByTrack.get(targetTrack).push(st);
    }

    // Time ruler ticks every 0.5s
    let rulerTicks = "";
    for (let t = 0; t <= totalDur + 1.0; t += 0.5) {
      const left = Math.round(t * pxPerSec);
      const isWhole = Math.abs(t - Math.round(t)) < 1e-3;
      rulerTicks += `<span class="vs-tick${isWhole ? " major" : ""}" style="left:${left}px">${isWhole ? `${Math.round(t)}s` : ""}</span>`;
    }

    // Non-overlapping sub-lane packing per track!
    function assignSubLanes(clips) {
      const sorted = [...clips].sort((a, b) => (a.start_time || 0) - (b.start_time || 0));
      const laneEnds = [];
      const placed = sorted.map(st => {
        const left = Math.round((st.start_time || 0) * pxPerSec);
        const dur = st.duration || 0;
        const width = dur > 0 ? Math.max(44, Math.round(dur * pxPerSec)) : 72;
        const right = left + width + 4;
        let laneIdx = laneEnds.findIndex(endPx => endPx <= left);
        if (laneIdx === -1) {
          laneIdx = laneEnds.length;
          laneEnds.push(right);
        } else {
          laneEnds[laneIdx] = right;
        }
        return { st, left, width, laneIdx };
      });
      return { placed, numLanes: Math.max(1, laneEnds.length) };
    }

    const trackRowsHtml = tracks.map(tr => {
      const isSel = (tr.kind === "object" && isTrackSelected(tr.id)) || (selected.type === "camera" && tr.id === "self.frame");
      const clips = stepsByTrack.get(tr.id) || [];
      const { placed, numLanes } = assignSubLanes(clips);
      const rowHeight = Math.max(30, numLanes * 26 + 4);
      const clipsHtml = placed.map(({ st, left, width, laneIdx }) => {
        const top = 4 + laneIdx * 26;
        const isClipSel = selected.type === "step" && selected.id === st.id;
        const resizable = st.kind === "play" || st.kind === "play_bg" || st.kind === "wait";
        const draggableTime = (
          st.kind === "play_bg" ||
          st.kind === "schedule" ||
          st.kind === "create" ||
          st.kind === "add" ||
          st.kind === "remove" ||
          st.kind === "play" ||
          st.kind === "reactive" ||
          (st.kind === "custom_code" && Boolean(st.target || st.assign_var))
        );
        return `
          <div class="vs-clip vs-clip-${escHtml(st.kind)}${isClipSel ? " selected" : ""}${draggableTime ? " vs-clip-movable" : ""}" style="left:${left}px;top:${top}px;width:${width}px" data-clip-id="${escHtml(st.id)}" data-clip-line="${st.lineno}" data-clip-end="${st.end_lineno}"${draggableTime ? ' data-move-clip="1"' : ""} title="${escHtml(st.source)}${draggableTime ? " (Drag horizontally to retime)" : ""}">
            <span class="vs-clip-text">${escHtml(st.label)}</span>
            ${resizable ? `<span class="vs-clip-resize" data-resize-clip="${escHtml(st.id)}" title="Drag to resize duration"></span>` : ""}
          </div>`;
      }).join("");

      return `
        <div class="vs-track-row${isSel ? " selected" : ""}" style="height:${rowHeight}px" data-track-id="${escHtml(tr.id)}" data-track-kind="${tr.kind}">
          <div class="vs-track-head" data-select-track="${escHtml(tr.id)}" data-track-kind="${tr.kind}">
            ${tr.kind === "object" ? `<button type="button" class="vs-eye-btn" data-track-eye="${escHtml(tr.id)}" data-next-h="${tr.hidden ? "0" : "1"}" title="Toggle hidden">${tr.hidden ? UI_ICONS.eyeOff : UI_ICONS.eye}</button>` : `<span class="vs-eye-pad"></span>`}
            <span class="vs-track-name">${escHtml(tr.label)}</span>
            <span class="vs-track-sub">${escHtml(tr.sub)}</span>
          </div>
          <div class="vs-track-lane" style="width:${laneWidth}px" data-drop-track="${escHtml(tr.id)}">
            ${clipsHtml}
          </div>
        </div>`;
    }).join("");

    const insertBadge = insertMode === "playhead"
      ? `Insert @ ${playheadTime.toFixed(2)}s`
      : (insertMode === "line" && insertAfterLineno !== null ? `Insert @ L${insertAfterLineno}` : "Insert @ End");

    const isBusyRun = Boolean(isSceneRunning?.());
    bottomDockEl.innerHTML = `
      <div class="vs-tl-bar">
        <div class="vs-tl-controls">
          <button type="button" class="vs-mini primary" id="vs-tl-play-btn"${isBusyRun ? ' disabled style="opacity:0.45;cursor:not-allowed"' : ""} title="${isBusyRun ? "Running scene… Wait until it finishes to play/pause" : (isTimelinePlaying ? "Pause scene timeline" : "Play scene timeline")}" aria-label="${isBusyRun ? "Running scene" : (isTimelinePlaying ? "Pause" : "Play")}">${isTimelinePlaying ? UI_ICONS.pause : UI_ICONS.play}</button>
          <span class="vs-tl-title">TIMELINE</span>
          <span class="vs-tl-time">${playheadTime.toFixed(2)}s / ${totalDur.toFixed(1)}s</span>
          <span class="vs-tl-cursor" id="vs-tl-insert-badge">${insertBadge}</span>
          <button type="button" class="vs-mini${insertMode === "playhead" && playheadTime <= 0.01 ? " primary" : ""}" id="vs-ins-start" title="Insert at 0.00s (beginning of scene)">0.0s</button>
          <button type="button" class="vs-mini${insertMode === "playhead" && playheadTime > 0.01 ? " primary" : ""}" id="vs-ins-playhead" title="Insert at current playhead time">Playhead</button>
          <button type="button" class="vs-mini${insertMode === "end" ? " primary" : ""}" id="vs-ins-end" title="Insert at end of scene">End</button>
          <button type="button" class="vs-mini${isPanelOpen() ? " primary" : ""}" id="vs-narration-btn" title="Narration: record, transcribe (Whisper), sync steps to words, chapters, subtitles and captions">🎙 Narration</button>
        </div>
        <div class="vs-tl-controls">
          <span class="vs-hud-coords" id="vs-hud-coords">Drag shapes to canvas or timeline</span>
          <select class="vs-select" id="vs-add-mode" style="width:auto;height:21px;padding:0 5px;font-size:10px" title="Entry mode for dropped objects">
            <option value="add"${defaultAddMode === "add" ? " selected" : ""}>Instant</option>
            <option value="fade_in"${defaultAddMode === "fade_in" ? " selected" : ""}>FadeIn</option>
            <option value="show_creation"${defaultAddMode === "show_creation" ? " selected" : ""}>Draw</option>
            <option value="write"${defaultAddMode === "write" ? " selected" : ""}>Write</option>
          </select>
          <label class="vs-check" title="Use Scene.play_background & Scene.schedule for continuous non-blocking timeline"><input type="checkbox" id="vs-bg-toggle"${continuousBg ? " checked" : ""}> Continuous</label>
          <button type="button" class="vs-mini${snapGrid ? " primary" : ""}" id="vs-magnet-btn" title="Toggle magnets (timeline clip alignment, scale 1×, notable angles, 0.25u grid)">${UI_ICONS.magnet} Magnet ${snapGrid ? "ON" : "OFF"}</button>
          <label class="vs-check"><input type="checkbox" id="vs-auto-toggle"${autoPreview ? " checked" : ""}> Auto-Preview</label>
        </div>
      </div>
      <div class="vs-tl-scroll">
        <div class="vs-ruler-row">
          <div class="vs-ruler-corner">LAYERS</div>
          <div class="vs-ruler-lane" id="vs-ruler-lane" style="width:${laneWidth}px">
            ${rulerTicks}
            ${chapterFlagsHtml(model, pxPerSec)}
            <div class="vs-playhead" id="vs-playhead" style="left:${Math.round(playheadTime * pxPerSec)}px"></div>
            <div class="vs-snap-guide" id="vs-snap-guide" hidden></div>
          </div>
        </div>
        <div class="vs-tracks-body">${narrationTrackHtml(model, pxPerSec, laneWidth, getSelectedStep())}${trackRowsHtml}</div>
      </div>
    `;

    bottomDockEl.querySelector("#vs-tl-play-btn")?.addEventListener("click", async () => {
      if (isSceneRunning?.()) return;
      if (typeof toggleTimelinePlayback === "function") {
        const nextPlaying = await toggleTimelinePlayback();
        if (typeof nextPlaying === "boolean") setPlayingState(nextPlaying, Boolean(isSceneRunning?.()));
      }
    });
    const narrationCtx = {
      root: bottomDockEl,
      model,
      narration,
      applyOp,
      getSelectedStep,
      playheadTime: () => playheadTime,
      showToast,
      seek: (t) => {
        playheadTime = Math.max(0, t);
        insertMode = "playhead";
        insertAfterLineno = null;
        if (typeof seekTimelineToTime === "function") seekTimelineToTime(playheadTime);
        renderBottomDock();
      },
    };
    bottomDockEl.querySelector("#vs-narration-btn")?.addEventListener("click", () => {
      if (isPanelOpen()) closePanel();
      else openPanel(narrationCtx);
      const btn = bottomDockEl.querySelector("#vs-narration-btn");
      btn?.classList.toggle("primary", isPanelOpen());
    });
    bindNarration(narrationCtx);
    refreshPanel(narrationCtx);
    bottomDockEl.querySelector("#vs-add-mode")?.addEventListener("change", e => { defaultAddMode = e.target.value; });
    bottomDockEl.querySelector("#vs-bg-toggle")?.addEventListener("change", e => { continuousBg = e.target.checked; });
    bottomDockEl.querySelector("#vs-magnet-btn")?.addEventListener("click", () => {
      snapGrid = !snapGrid;
      renderBottomDock();
      showToast?.(`Magnets ${snapGrid ? "ON" : "OFF"}`, 1200);
    });
    bottomDockEl.querySelector("#vs-auto-toggle")?.addEventListener("change", e => { autoPreview = e.target.checked; });
    bottomDockEl.querySelector("#vs-ins-start")?.addEventListener("click", () => {
      playheadTime = 0;
      insertMode = "playhead";
      insertAfterLineno = null;
      if (typeof seekTimelineToTime === "function") seekTimelineToTime(0);
      renderBottomDock();
    });
    bottomDockEl.querySelector("#vs-ins-playhead")?.addEventListener("click", () => {
      insertMode = "playhead";
      insertAfterLineno = null;
      renderBottomDock();
    });
    bottomDockEl.querySelector("#vs-ins-end")?.addEventListener("click", () => {
      insertMode = "end";
      insertAfterLineno = null;
      renderBottomDock();
    });

    // Ruler scrub -> seek live DataCut timeline AND set insertion time!
    const rulerLane = bottomDockEl.querySelector("#vs-ruler-lane");
    if (rulerLane) {
      // The playhead sticks to the clips' edges (not to where it is itself)
      const scrubAnchors = getTimelineSnapAnchors(null, false).concat([Math.round(totalDur * 100) / 100]);
      const seekAtClientX = (clientX) => {
        const r = rulerLane.getBoundingClientRect();
        const maxSeek = Math.max(totalDur, 0.0);
        const raw = Math.max(0, Math.min(maxSeek, (clientX - r.left) / pxPerSec));
        const { t: snapped, at } = snapTime(raw, scrubAnchors);
        const t = Math.max(0, Math.min(maxSeek, snapped));
        showSnapGuide(at);
        playheadTime = t;
        insertMode = "playhead";
        insertAfterLineno = null;
        const ph = bottomDockEl.querySelector("#vs-playhead");
        if (ph) ph.style.left = `${Math.round(t * pxPerSec)}px`;
        const tm = bottomDockEl.querySelector(".vs-tl-time");
        if (tm) tm.textContent = `${t.toFixed(2)}s / ${totalDur.toFixed(1)}s`;
        const badge = bottomDockEl.querySelector("#vs-tl-insert-badge");
        if (badge) badge.textContent = `Insert @ ${t.toFixed(2)}s`;
        if (typeof seekTimelineToTime === "function") seekTimelineToTime(t);
      };
      rulerLane.addEventListener("pointerdown", (e) => {
        isScrubbingRuler = true;
        seekAtClientX(e.clientX);
        const onMove = (ev) => seekAtClientX(ev.clientX);
        const onUp = () => {
          isScrubbingRuler = false;
          showSnapGuide(null);
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
          renderBottomDock();
          refreshLiveLayout().then(() => updateGizmoInPlace());
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
      });
    }

    // Track head select & eye toggle
    bottomDockEl.querySelectorAll("[data-select-track]").forEach(el => {
      el.addEventListener("click", (e) => {
        if (e.target.closest("button")) return;
        const id = el.dataset.selectTrack;
        const kind = el.dataset.trackKind;
        if (pendingTargetPick && kind !== "camera" && id !== "__scene__") {
          completeTargetPick(id);
          return;
        }
        if (kind === "object" && (e.shiftKey || e.ctrlKey || e.metaKey)) {
          toggleObjectSelection(id, []);
          return;
        }
        multiSelected = [];
        selectedSubPath = [];
        if (kind === "camera") { selected = { type: "camera", id: "self.frame" }; inspectorSection = "style"; }
        else if (id === "__scene__") { selected = { type: "script", id: "new" }; inspectorSection = "script"; }
        else { selected = { type: "object", id }; inspectorSection = kind === "script" ? "script" : "style"; }
        renderAll();
      });
    });
    bottomDockEl.querySelectorAll("[data-track-eye]").forEach(btn => {
      btn.addEventListener("click", () => applyOp({ op: "set_visibility", target: btn.dataset.trackEye, hidden: btn.dataset.nextH === "1" }));
    });

    // Timeline alignment magnet helpers
    const snapGuideEl = bottomDockEl.querySelector("#vs-snap-guide");
    function getTimelineSnapAnchors(excludeStepId, withPlayhead = true) {
      const anchors = new Set([0]);
      if (withPlayhead) anchors.add(Math.round(playheadTime * 100) / 100);
      for (const s of model.steps || []) {
        if (s.id === excludeStepId) continue;
        if (typeof s.start_time === "number") anchors.add(Math.round(s.start_time * 100) / 100);
        if (typeof s.end_time === "number") anchors.add(Math.round(s.end_time * 100) / 100);
      }
      return Array.from(anchors);
    }
    // How near, in pixels, a time must come to an anchor to stick to it: in pixels, so it feels
    // the same however the timeline is zoomed
    const SNAP_PX = 10;
    // `rawT` (and, with `dur`, its end rawT + dur) stuck to the nearest anchor within reach,
    // measured from where the pointer puts it, not from an anchor already taken: { t, at },
    // `at` the anchor stuck to or null
    function snapTime(rawT, anchors, dur = 0, minT = 0) {
      const t0 = Math.max(minT, rawT);
      if (!snapGrid) return { t: t0, at: null };
      let best = SNAP_PX / Math.max(pxPerSec, 1e-6), t = t0, at = null;
      for (const a of anchors) {
        const dStart = Math.abs(t0 - a);
        if (a >= minT && dStart < best) { best = dStart; t = a; at = a; }
        if (dur > 0 && a - dur >= minT) {
          const dEnd = Math.abs(t0 + dur - a);
          if (dEnd < best) { best = dEnd; t = a - dur; at = a; }
        }
      }
      return { t, at };
    }
    function showSnapGuide(tSec) {
      if (!snapGuideEl) return;
      if (tSec === null || tSec === undefined) { snapGuideEl.hidden = true; return; }
      snapGuideEl.hidden = false;
      snapGuideEl.style.left = `${Math.round(tSec * pxPerSec)}px`;
    }

    // Clip click, drag-to-retime (play_background / schedule) with alignment magnets, & drag-to-resize duration
    bottomDockEl.querySelectorAll("[data-clip-id]").forEach(el => {
      el.addEventListener("click", (e) => {
        if (e.target.closest("[data-resize-clip]") || el.__vsJustDragged) {
          el.__vsJustDragged = false;
          return;
        }
        selected = { type: "step", id: el.dataset.clipId };
        insertMode = "line";
        insertAfterLineno = Number(el.dataset.clipEnd);
        inspectorSection = "script";
        if (typeof jumpTimelineToLine === "function") jumpTimelineToLine(Number(el.dataset.clipLine));
        renderRightDock();
        renderBottomDock();
      });

      if (el.dataset.moveClip === "1") {
        el.addEventListener("pointerdown", (e) => {
          if (e.button !== 0 || e.target.closest("[data-resize-clip]")) return;
          e.preventDefault();
          e.stopPropagation();
          const st = (model.steps || []).find(s => s.id === el.dataset.clipId);
          if (!st) return;
          const startX = e.clientX;
          const startT = st.start_time || 0;
          const clipDur = st.duration || 0;
          const anchors = getTimelineSnapAnchors(st.id);
          let finalT = startT;
          let moved = false;
          const coords = bottomDockEl.querySelector("#vs-hud-coords");
          const onMove = (ev) => {
            if (Math.abs(ev.clientX - startX) > 4) moved = true;
            if (!moved) return;
            const deltaSec = (ev.clientX - startX) / pxPerSec;
            const { t: candT, at: snappedAt } = snapTime(startT + deltaSec, anchors, clipDur);
            finalT = Math.max(0, Math.round(candT * 100) / 100);
            el.style.left = `${Math.round(finalT * pxPerSec)}px`;
            showSnapGuide(snappedAt);
            if (coords) coords.textContent = `Retime ${st.label} → @ ${finalT.toFixed(2)}s${snappedAt !== null ? " [snap]" : ""}`;
          };
          const cleanup = () => {
            showSnapGuide(null);
            window.removeEventListener("pointermove", onMove);
            window.removeEventListener("pointerup", onUp);
            window.removeEventListener("pointercancel", cleanup);
          };
          const onUp = () => {
            cleanup();
            if (moved && Math.abs(finalT - startT) > 0.02) {
              el.__vsJustDragged = true;
              applyOp({ op: "set_clip_start_time", lineno: st.lineno, end_lineno: st.end_lineno, start_time: finalT });
            }
          };
          window.addEventListener("pointermove", onMove);
          window.addEventListener("pointerup", onUp);
          window.addEventListener("pointercancel", cleanup);
        });
      }
    });
    bottomDockEl.querySelectorAll("[data-resize-clip]").forEach(handle => {
      handle.addEventListener("pointerdown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        const st = (model.steps || []).find(s => s.id === handle.dataset.resizeClip);
        if (!st) return;
        const clipEl = handle.closest(".vs-clip");
        const startX = e.clientX;
        const startT = st.start_time || 0;
        const startDur = st.duration || 1.0;
        const anchors = getTimelineSnapAnchors(st.id);
        let finalDur = startDur;
        const coords = bottomDockEl.querySelector("#vs-hud-coords");
        const onMove = (ev) => {
          const deltaSec = (ev.clientX - startX) / pxPerSec;
          const { t: candEnd, at: snappedAt } = snapTime(startT + startDur + deltaSec, anchors, 0, startT + 0.1);
          finalDur = Math.max(0.1, Math.round((candEnd - startT) * 100) / 100);
          if (clipEl) clipEl.style.width = `${Math.max(44, Math.round(finalDur * pxPerSec))}px`;
          showSnapGuide(snappedAt);
          if (coords) coords.textContent = `Duration ${st.label} → ${finalDur.toFixed(2)}s${snappedAt !== null ? " [snap]" : ""}`;
        };
        const onUp = () => {
          showSnapGuide(null);
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
          if (Math.abs(finalDur - startDur) > 0.04) {
            applyOp({ op: "set_play_duration", lineno: st.lineno, end_lineno: st.end_lineno, duration: finalDur });
          }
        };
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
      });
    });

    // Where on a lane a drop lands, stuck to the clips' edges and the playhead
    function laneDropTime(lane, clientX) {
      const r = lane.getBoundingClientRect();
      const { t, at } = snapTime((clientX - r.left) / pxPerSec, getTimelineSnapAnchors(null));
      return { t: Math.max(0, Math.round(t * 100) / 100), at };
    }

    // Drag-and-drop Mobject / Animation / VFX chips directly onto any Track Lane at exact time!
    bottomDockEl.querySelectorAll("[data-drop-track]").forEach(lane => {
      lane.addEventListener("dragover", (e) => {
        if (!dragPayload || (dragPayload.kind !== "mobject" && dragPayload.kind !== "anim" && dragPayload.kind !== "vfx")) return;
        e.preventDefault();
        lane.classList.add("vs-lane-hover");
        const { t: dropT, at } = laneDropTime(lane, e.clientX);
        showSnapGuide(at);
        const coords = bottomDockEl?.querySelector("#vs-hud-coords");
        if (coords) coords.textContent = `Drop ${dragPayload.name} @ ${dropT.toFixed(2)}s${at !== null ? " [snap]" : ""}`;
      });
      lane.addEventListener("dragleave", () => { lane.classList.remove("vs-lane-hover"); showSnapGuide(null); });
      lane.addEventListener("drop", async (e) => {
        e.preventDefault();
        lane.classList.remove("vs-lane-hover");
        let payload = dragPayload;
        dragPayload = null;
        if (!payload) { try { payload = JSON.parse(e.dataTransfer.getData("text/plain") || "null"); } catch (_) {} }
        showSnapGuide(null);
        if (!payload || !catalog) return;
        const { t: dropT } = laneDropTime(lane, e.clientX);
        playheadTime = dropT;
        insertMode = "playhead";
        insertAfterLineno = null;
        const trackId = lane.dataset.dropTrack;
        const target = trackId === "__scene__" ? "self.frame" : trackId;
        if (payload.kind === "mobject") {
          const spec = allMobjects().find(m => m.name === payload.name);
          if (spec) {
            const axisBind = resolveGraphAxisBinding(spec.name, { dropTrackId: trackId });
            await applyOp({
              op: "add_object",
              class_name: spec.name,
              args: spec.positional || [],
              kwargs: spec.defaults || {},
              add_mode: defaultAddMode,
              background: continuousBg,
              insert_at_time: dropT,
              is_vmobject: spec.is_vmobject,
              import_from: spec.import_from || null,
              import_name: spec.import_from ? spec.name : null,
              ...axisBind,
            });
          }
        } else if (payload.kind === "anim") {
          await applyAnimationTo(target, payload.name, payload.extra || [], { insert_at_time: dropT });
        } else if (payload.kind === "vfx") {
          await applyVfxTo(target, payload.name, { insert_at_time: dropT });
        }
      });
    });
  }

  async function performUndo() {
    if (!undoStack.length) {
      showToast?.("Nothing to undo.", 1400);
      return;
    }
    const cur = getSource();
    const prev = undoStack.pop();
    if (prev === cur) return;
    redoStack.push(cur);
    if (redoStack.length > MAX_HISTORY) redoStack.shift();
    setSource(prev);
    await refreshModel();
    showToast?.("Undo", 1200);
    if (autoPreview && typeof runPreview === "function") {
      Promise.resolve(runPreview()).then(() => refreshLiveLayout().then(() => renderCanvasOverlay()));
    }
  }

  async function performRedo() {
    if (!redoStack.length) {
      showToast?.("Nothing to redo.", 1400);
      return;
    }
    const cur = getSource();
    const next = redoStack.pop();
    if (next === cur) return;
    undoStack.push(cur);
    if (undoStack.length > MAX_HISTORY) undoStack.shift();
    setSource(next);
    await refreshModel();
    showToast?.("Redo", 1200);
    if (autoPreview && typeof runPreview === "function") {
      Promise.resolve(runPreview()).then(() => refreshLiveLayout().then(() => renderCanvasOverlay()));
    }
  }

  function onStudioWheel(e) {
    if (!isActive || (!e.shiftKey && !e.altKey)) return;
    const selObj = getSelectedObject();
    const match = findLiveMatchForSelected();
    if (!selObj || !match || match.hidden) return;
    e.preventDefault();
    e.stopPropagation();

    const delta = e.deltaY || e.deltaX || 0;
    if (delta === 0) return;

    // Alt + (X/Y/Z) + Wheel -> Continuous Rotation around X, Y, or Z with notable angle magnets
    const targetExpr = getSelectedTargetExpr();
    const liveRef = match.liveRef || [match.index];
    if (e.altKey) {
      const axis = heldAxisKeys.has("x") ? "X" : (heldAxisKeys.has("y") ? "Y" : (heldAxisKeys.has("z") ? "Z" : rotAxis));
      const stepDeg = delta < 0 ? 5.0 : -5.0;
      if (wheelRotTarget !== targetExpr || wheelRotAxis !== axis) {
        if (wheelRotTimer) { clearTimeout(wheelRotTimer); wheelRotTimer = 0; }
        if (wheelRotTarget && Math.abs(wheelRotAccumDeg) > 0.05) {
          applyOp({ op: "set_object_rotation", target: wheelRotTarget, delta_deg: wheelRotAccumDeg, axis: wheelRotAxis });
        }
        wheelRotTarget = targetExpr;
        wheelRotMobIdx = liveRef;
        wheelRotAxis = axis;
        wheelRotBaseDeg = getExistingObjectRotDeg(targetExpr, axis);
        wheelRotAccumDeg = 0.0;
        pendingLiveRotRad = 0.0;
      }
      const prevApplied = wheelRotAccumDeg;
      const rawTotal = wheelRotBaseDeg + wheelRotAccumDeg + stepDeg;
      const { deg: snappedTotal, snapped } = snapAngleDeg(rawTotal);
      wheelRotAccumDeg = snappedTotal - wheelRotBaseDeg;
      const appliedStepDeg = wheelRotAccumDeg - prevApplied;

      if (wheelRotMobIdx !== null && Math.abs(appliedStepDeg) > 1e-3) {
        pendingLiveRotAxis = axis;
        pendingLiveRotRad += (appliedStepDeg * Math.PI) / 180;
        flushLiveRotatePreview(wheelRotMobIdx, axis);
      }
      const coordsEl = bottomDockEl?.querySelector("#vs-hud-coords");
      if (coordsEl) {
        coordsEl.textContent = `Rotate ${targetExpr} (${axis}: ${snappedTotal.toFixed(snapped ? 0 : 1)}°${snapped ? (Math.abs(snappedTotal) < 0.05 ? " [snap 0°]" : " [snap]") : ""})`;
      }
      if (wheelRotTimer) clearTimeout(wheelRotTimer);
      wheelRotTimer = setTimeout(() => {
        const target = wheelRotTarget;
        const deltaDeg = wheelRotAccumDeg;
        const commitAxis = wheelRotAxis;
        wheelRotTarget = null;
        wheelRotMobIdx = null;
        wheelRotAccumDeg = 0.0;
        pendingLiveRotRad = 0.0;
        wheelRotTimer = 0;
        if (target && Math.abs(deltaDeg) > 0.05) {
          applyOp({ op: "set_object_rotation", target, delta_deg: deltaDeg, axis: commitAxis });
        }
      }, 420);
      return;
    }

    // Shift + (optional X/Y/Z) + Wheel -> Continuous Scaling (All) or Stretch (X/Y/Z) with magnet at 1.0
    const scaleAxis = heldAxisKeys.has("x") ? "X" : (heldAxisKeys.has("y") ? "Y" : (heldAxisKeys.has("z") ? "Z" : "ALL"));
    const step = delta < 0 ? 1.06 : 1 / 1.06;
    if (wheelScaleTarget !== targetExpr || wheelScaleAxis !== scaleAxis) {
      if (wheelScaleTimer) { clearTimeout(wheelScaleTimer); wheelScaleTimer = 0; }
      if (wheelScaleTarget && Math.abs(wheelScaleAccum - 1.0) > 0.005) {
        applyOp({ op: "set_object_scale", target: wheelScaleTarget, factor: wheelScaleAccum, axis: wheelScaleAxis });
      }
      wheelScaleTarget = targetExpr;
      wheelScaleMobIdx = liveRef;
      wheelScaleAxis = scaleAxis;
      wheelScaleBase = getExistingObjectScale(targetExpr, scaleAxis);
      wheelScaleAccum = 1.0;
      pendingLiveScale = 1.0;
      pendingLiveScaleAxis = scaleAxis;
    }
    let nextAccum = Math.max(0.1, Math.min(10.0, wheelScaleAccum * step));
    let totalScale = wheelScaleBase * nextAccum;
    let snappedOne = false;
    if (snapGrid && Math.abs(totalScale - 1.0) <= 0.06) {
      totalScale = 1.0;
      nextAccum = 1.0 / wheelScaleBase;
      snappedOne = true;
    }
    const appliedStep = nextAccum / wheelScaleAccum;
    wheelScaleAccum = nextAccum;

    if (wheelScaleMobIdx !== null && Math.abs(appliedStep - 1.0) > 1e-4) {
      pendingLiveScaleAxis = scaleAxis;
      pendingLiveScale *= appliedStep;
      flushLiveScalePreview(wheelScaleMobIdx, scaleAxis);
    }

    const gizmoBox = canvasOverlayEl?.querySelector("#vs-gizmo-box");
    if (gizmoBox && !match.is_3d) {
      if (scaleAxis === "X") gizmoBox.style.transform = `scaleX(${wheelScaleAccum.toFixed(3)})`;
      else if (scaleAxis === "Y") gizmoBox.style.transform = `scaleY(${wheelScaleAccum.toFixed(3)})`;
      else if (scaleAxis === "ALL") gizmoBox.style.transform = `scale(${wheelScaleAccum.toFixed(3)})`;
    }
    const coordsEl = bottomDockEl?.querySelector("#vs-hud-coords");
    if (coordsEl) {
      const prefix = scaleAxis === "ALL" ? "Scale" : `Stretch ${scaleAxis}`;
      coordsEl.textContent = `${prefix} ${targetExpr} ×${totalScale.toFixed(2)}${snappedOne ? " [snap 1×]" : ""}`;
    }

    if (wheelScaleTimer) clearTimeout(wheelScaleTimer);
    wheelScaleTimer = setTimeout(() => {
      const target = wheelScaleTarget;
      const factor = wheelScaleAccum;
      const commitAxis = wheelScaleAxis;
      wheelScaleTarget = null;
      wheelScaleMobIdx = null;
      wheelScaleAxis = "ALL";
      wheelScaleAccum = 1.0;
      pendingLiveScale = 1.0;
      pendingLiveScaleAxis = "ALL";
      wheelScaleTimer = 0;
      if (gizmoBox) gizmoBox.style.transform = "";
      if (target && Math.abs(factor - 1.0) > 0.005) {
        applyOp({ op: "set_object_scale", target, factor, axis: commitAxis });
      }
    }, 420);
  }

  function onStudioKeyUp(e) {
    const k = (e.key || "").toLowerCase();
    if (k === "x" || k === "y" || k === "z") heldAxisKeys.delete(k);
    if (k === "alt" || k === "shift") heldAxisKeys.clear();
  }

  function onStudioBlur() {
    heldAxisKeys.clear();
  }

  function onStudioKeyDown(e) {
    if (!isActive) return;
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toUpperCase() : "";
    const inEditable = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || Boolean(e.target?.isContentEditable);
    if (inEditable) return;
    if (e.key === "Escape") {
      if (cancelTargetPick()) {
        e.preventDefault();
        e.stopPropagation();
        return;
      }
      if (penTool.handleKey(e)) return;
      if (selected && selected.type !== "camera") {
        clearObjectSelection();
        e.preventDefault();
        return;
      }
    }
    if (penTool.handleKey(e)) return;

    const mod = e.ctrlKey || e.metaKey;
    const key = e.key;
    const lowerKey = key.toLowerCase();

    if ((e.altKey || e.shiftKey || isDraggingGizmo) && (lowerKey === "x" || lowerKey === "y" || lowerKey === "z")) {
      heldAxisKeys.add(lowerKey);
      e.preventDefault();
      return;
    }

    if (mod && !e.altKey) {
      const lower = key.toLowerCase();
      if (lower === "z" && !e.shiftKey) {
        e.preventDefault();
        e.stopPropagation();
        performUndo();
        return;
      }
      if (lower === "y" || (lower === "z" && e.shiftKey)) {
        e.preventDefault();
        e.stopPropagation();
        performRedo();
        return;
      }
    }

    if (!mod && !e.altKey && (key === "Delete" || key === "Backspace")) {
      if (selected.type === "object" && selected.id) {
        e.preventDefault();
        e.stopPropagation();
        const target = selected.id;
        applyOp({ op: "destroy_object", target, remove_references: true }).then((ok) => {
          if (ok) showToast?.(`Destroyed ${target} (Ctrl+Z to undo)`, 1800);
        });
      } else if (selected.type === "step" && selected.id && model?.steps) {
        const st = model.steps.find(s => s.id === selected.id);
        if (st) {
          e.preventDefault();
          e.stopPropagation();
          applyOp({ op: "delete_step", lineno: st.lineno, end_lineno: st.end_lineno }).then((ok) => {
            if (ok) showToast?.("Deleted timeline clip (Ctrl+Z to undo)", 1800);
          });
        }
      }
    }
  }

  function renderAll() {
    if (!isActive) return;
    renderLeftDock();
    renderCanvasOverlay();
    renderRightDock();
    renderBottomDock();
  }

  function onCanvasPointerDown(e) {
    if (e.button !== 0) return;
    canvasPointerDownPos = { x: e.clientX, y: e.clientY };
    canvasDidDrag = false;
  }

  function onCanvasHoverMove(e) {
    if (canvasPointerDownPos && (e.buttons & 1)) {
      if (Math.hypot(e.clientX - canvasPointerDownPos.x, e.clientY - canvasPointerDownPos.y) > 4) {
        canvasDidDrag = true;
      }
    }
    if (pendingTargetPick) return;
    if (!isActive || isDraggingGizmo || dragPayload) {
      lastHoverUV = null;
      updateHoverBox(null);
      return;
    }
    const rect = canvasEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const u = (e.clientX - rect.left) / rect.width;
    const v = (e.clientY - rect.top) / rect.height;
    if (u < 0 || u > 1 || v < 0 || v > 1) {
      lastHoverUV = null;
      updateHoverBox(null);
      return;
    }
    lastHoverUV = { u, v };
    const hit = hitTestLiveAtUV(u, v);
    updateHoverBox(hit);
  }

  function onCanvasClickSelect(e) {
    const wasDrag = canvasDidDrag;
    canvasPointerDownPos = null;
    canvasDidDrag = false;
    if (wasDrag) return;
    if (!isActive || isDraggingGizmo || dragPayload || pendingTargetPick || e.button !== 0) return;
    if (e.target && e.target.closest && e.target.closest("#vs-gizmo-box")) return;
    const rect = canvasEl.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const u = (e.clientX - rect.left) / rect.width;
    const v = (e.clientY - rect.top) / rect.height;
    const hit = hitTestLiveAtUV(u, v);
    if (hit && !hit.liveOnly && hit.varName) {
      if (e.shiftKey || e.ctrlKey || e.metaKey) {
        toggleObjectSelection(hit.varName, hit.subPath || []);
      } else {
        multiSelected = [];
        selected = { type: "object", id: hit.varName };
        selectedSubPath = hit.subPath || [];
        if (inspectorSection === "script") inspectorSection = "style";
        renderAll();
      }
    } else if (!e.shiftKey && !e.ctrlKey && !e.metaKey && (multiSelected.length || (selected && selected.type !== "camera"))) {
      clearObjectSelection();
    }
  }

  function onCanvasLeave() {
    lastHoverUV = null;
    updateHoverBox(null);
  }

  return {
    /** The moment the timeline's playhead is at, in seconds */
    playheadTime: () => playheadTime,
    async activate() {
      isActive = true;
      installCanvasDropHandlers();
      syncOverlayRect();
      if (canvasEl && typeof ResizeObserver !== "undefined" && !canvasResizeObs) {
        canvasResizeObs = new ResizeObserver(() => {
          syncOverlayRect();
          if (isActive) updateGizmoInPlace();
        });
        canvasResizeObs.observe(canvasEl);
      }
      window.addEventListener("resize", syncOverlayRect);
      window.addEventListener("keydown", onStudioKeyDown, true);
      window.addEventListener("keyup", onStudioKeyUp, true);
      window.addEventListener("blur", onStudioBlur);
      canvasEl?.addEventListener("pointerdown", onCanvasPointerDown);
      canvasEl?.addEventListener("pointermove", onCanvasHoverMove);
      canvasOverlayEl?.addEventListener("pointermove", onCanvasHoverMove);
      canvasEl?.addEventListener("pointerleave", onCanvasLeave);
      canvasEl?.addEventListener("click", onCanvasClickSelect);
      canvasEl?.addEventListener("wheel", onStudioWheel, { passive: false, capture: true });
      canvasOverlayEl?.addEventListener("wheel", onStudioWheel, { passive: false, capture: true });
      await refreshModel();
      startLiveTracking();
    },
    deactivate() {
      isActive = false;
      dragPayload = null;
      penTool.off();
      heldAxisKeys.clear();
      stopLiveTracking();
      if (wheelScaleTimer) { clearTimeout(wheelScaleTimer); wheelScaleTimer = 0; }
      if (wheelRotTimer) { clearTimeout(wheelRotTimer); wheelRotTimer = 0; }
      wheelScaleTarget = null;
      wheelScaleAccum = 1.0;
      wheelRotTarget = null;
      wheelRotAccumDeg = 0.0;
      if (canvasResizeObs) {
        canvasResizeObs.disconnect();
        canvasResizeObs = null;
      }
      window.removeEventListener("resize", syncOverlayRect);
      window.removeEventListener("keydown", onStudioKeyDown, true);
      window.removeEventListener("keyup", onStudioKeyUp, true);
      window.removeEventListener("blur", onStudioBlur);
      canvasEl?.removeEventListener("pointerdown", onCanvasPointerDown);
      canvasEl?.removeEventListener("pointermove", onCanvasHoverMove);
      canvasOverlayEl?.removeEventListener("pointermove", onCanvasHoverMove);
      canvasEl?.removeEventListener("pointerleave", onCanvasLeave);
      canvasEl?.removeEventListener("click", onCanvasClickSelect);
      canvasEl?.removeEventListener("wheel", onStudioWheel, { capture: true });
      canvasOverlayEl?.removeEventListener("wheel", onStudioWheel, { capture: true });
      if (canvasOverlayEl) canvasOverlayEl.innerHTML = "";
      closePanel();
    },
    async refresh() {
      if (isActive) await refreshModel();
    },
    async syncAfterRun() {
      if (!isActive) return;
      // Styles read before this run came from the scene it replaced
      cssPanel.forget();
      await refreshLiveLayout();
      renderCanvasOverlay();
      if (inspectorSection === "css") renderRightDock();
    },
    setPlayingState,
    setPluginCatalog(cat) {
      pluginCatalog = cat || { mobjects: [], animations: [], vfx: [], updaters: [], inspectorWidgets: [] };
      for (const m of pluginCatalog.mobjects || []) {
        if (m.name && m.thumbnail) MOBJECT_THUMBNAILS.set(m.name, m.thumbnail);
      }
      if (isActive) {
        refreshCustomClasses().then(() => {
          renderLeftDock();
          renderRightDock();
        });
      }
    },
    isActive: () => isActive,
  };
}
