// The Visual Editor's pen tool: paths drawn on the canvas as an illustration program's pen
// draws them, written as datacut's PenPath (datacut/mobject/geometry.py).
//
// Drawing (P, or the Pen button on the Shapes shelf):
//   click             a corner anchor
//   click and drag    a smooth anchor, its handles pulled out symmetric; Alt pulls only the
//                     outgoing one, leaving a cusp
//   Shift             keeps the segment, or the handle, at a multiple of 45°
//   click the first anchor   closes the path
//   Enter, double-click      ends it open; Escape too (or cancels a path of one anchor)
//   Backspace         takes the last anchor back
//
// Editing a selected PenPath (out of drawing): drag an anchor to move it with its handles,
// drag a handle to bend its curves (the opposite handle stays in line unless Alt is held),
// double-click an anchor to turn it from smooth to corner or back. The canvas previews
// live and the code changes on release.

const SVG_NS = "http://www.w3.org/2000/svg";
const CLOSE_PX = 9;
const DRAG_PX = 3;

// ------------------------------------------------------------------ nodes <-> Python

// A literal of nested tuples/lists of numbers and None, as PenPath's nodes are written; null
// for anything else (a variable, a comprehension...), which the canvas then leaves alone
export function parseNodeLiteral(src) {
  const tokens = String(src ?? "").match(/\s*(\(|\)|\[|\]|,|None|-?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*/gy);
  if (!tokens || tokens.join("").length !== String(src).length) return null;
  let i = 0;
  const parse = () => {
    const t = tokens[i++]?.trim();
    if (t === "(" || t === "[") {
      const close = t === "(" ? ")" : "]";
      const out = [];
      while (tokens[i] && tokens[i].trim() !== close) {
        out.push(parse());
        if (tokens[i]?.trim() === ",") i++;
      }
      if (tokens[i++]?.trim() !== close) throw new Error("unclosed");
      return out;
    }
    if (t === "None") return null;
    if (t !== undefined && t !== "," && !")]".includes(t)) return Number(t);
    throw new Error("unexpected");
  };
  let value;
  try {
    value = parse();
  } catch (_) {
    return null;
  }
  if (i !== tokens.length || !Array.isArray(value)) return null;
  const isPoint = p => Array.isArray(p) && p.length >= 2 && p.length <= 3 && p.every(v => typeof v === "number");
  const nodes = [];
  for (const n of value) {
    if (isPoint(n)) nodes.push({ a: [n[0], n[1]], hin: null, hout: null });
    else if (Array.isArray(n) && n.length === 3 && isPoint(n[0]) && (n[1] === null || isPoint(n[1])) && (n[2] === null || isPoint(n[2]))) {
      nodes.push({ a: [n[0][0], n[0][1]], hin: n[1] && [n[1][0], n[1][1]], hout: n[2] && [n[2][0], n[2][1]] });
    } else return null;
  }
  return nodes;
}

const num = v => String(Number(v.toFixed(2)) || 0);
const pt = p => `(${num(p[0])}, ${num(p[1])})`;

export function formatNodes(nodes) {
  return `[${nodes.map(n => (n.hin || n.hout)
    ? `(${pt(n.a)}, ${n.hin ? pt(n.hin) : "None"}, ${n.hout ? pt(n.hout) : "None"})`
    : pt(n.a)).join(", ")}]`;
}

// ------------------------------------------------------------------ geometry

const sub = (p, q) => [p[0] - q[0], p[1] - q[1]];
const add = (p, q) => [p[0] + q[0], p[1] + q[1]];
const len = v => Math.hypot(v[0], v[1]);
const mirror = (h, a) => [2 * a[0] - h[0], 2 * a[1] - h[1]];

// `p` turned about `from` to the nearest multiple of 45°
function snap45(p, from) {
  const v = sub(p, from);
  const r = len(v);
  const ang = Math.round(Math.atan2(v[1], v[0]) / (Math.PI / 4)) * (Math.PI / 4);
  return [from[0] + r * Math.cos(ang), from[1] + r * Math.sin(ang)];
}

function segments(nodes, closed) {
  const out = [];
  for (let i = 0; i + 1 < nodes.length; i++) out.push([nodes[i], nodes[i + 1]]);
  if (closed && nodes.length > 1) out.push([nodes[nodes.length - 1], nodes[0]]);
  return out;
}

// Points along the curves: the path's extent, as the canvas draws it
function samplePath(nodes, closed) {
  const pts = nodes.length ? [nodes[0].a] : [];
  for (const [a, b] of segments(nodes, closed)) {
    const c1 = a.hout || a.a, c2 = b.hin || b.a;
    for (let k = 1; k <= 12; k++) {
      const t = k / 12, s = 1 - t;
      pts.push([
        s * s * s * a.a[0] + 3 * s * s * t * c1[0] + 3 * s * t * t * c2[0] + t * t * t * b.a[0],
        s * s * s * a.a[1] + 3 * s * s * t * c1[1] + 3 * s * t * t * c2[1] + t * t * t * b.a[1],
      ]);
    }
  }
  return pts;
}

// ------------------------------------------------------------------ the tool

export function createPenTool(ctx) {
  const {
    getOverlay, getFrameSize, getSnap, applyOp, getModel, getSelectedObject,
    findLiveMatchForObj, previewArgs, revertPreview, getAddMode, setStatus, rerender,
  } = ctx;

  let active = false;
  let nodes = [];          // the path being drawn: {a, hin, hout} in scene units
  let cursor = null;       // scene point under the pointer
  let drag = null;         // {kind: "new" | "anchor" | "handle", ...}
  let layer = null;

  // ---------------------------------------------------------------- coordinates

  function box() {
    const el = getOverlay();
    const r = el.getBoundingClientRect();
    const { fw, fh } = getFrameSize();
    return { r, fw, fh };
  }

  function toPx(p, b = box(), offset = [0, 0]) {
    return [((p[0] + offset[0]) / b.fw + 0.5) * b.r.width, (0.5 - (p[1] + offset[1]) / b.fh) * b.r.height];
  }

  function toScene(ev, fine = false, b = box()) {
    let x = ((ev.clientX - b.r.left) / Math.max(b.r.width, 1) - 0.5) * b.fw;
    let y = (0.5 - (ev.clientY - b.r.top) / Math.max(b.r.height, 1)) * b.fh;
    // On the grid, anchors snap to quarters and handles to twentieths
    const step = getSnap() ? (fine ? 0.05 : 0.25) : 0.01;
    x = Math.round(x / step) * step;
    y = Math.round(y / step) * step;
    return [x, y];
  }

  // ---------------------------------------------------------------- drawing a new path

  function setActive(on) {
    if (active === on) return;
    active = on;
    nodes = [];
    cursor = null;
    drag = null;
    setStatus?.(on
      ? "Pen: click for corners, drag for curves (Alt: cusp, Shift: 45°). Click the first anchor to close; Enter ends it."
      : "Pen off");
    rerender();
  }

  function finish(closed) {
    const drawn = nodes;
    nodes = [];
    drag = null;
    if (drawn.length < 2) {
      render();
      return;
    }
    const taken = new Set((getModel()?.objects || []).map(o => o.var));
    let name = "path";
    for (let k = 2; taken.has(name); k++) name = `path_${k}`;
    const kwargs = { color: "BLUE" };
    if (closed) {
      kwargs.closed = "True";
      kwargs.fill_opacity = "0.5";
    }
    applyOp({
      op: "add_object", class_name: "PenPath", var: name,
      args: [formatNodes(drawn)], kwargs,
      add_mode: getAddMode(), is_vmobject: true,
    });
    setActive(false);
  }

  function onDrawDown(ev) {
    if (ev.button !== 0) return;
    ev.preventDefault();
    ev.stopPropagation();
    const b = box();
    let p = toScene(ev, false, b);
    if (nodes.length >= 2) {
      const first = toPx(nodes[0].a, b);
      if (Math.hypot(ev.clientX - b.r.left - first[0], ev.clientY - b.r.top - first[1]) <= CLOSE_PX) {
        finish(true);
        return;
      }
    }
    if (ev.shiftKey && nodes.length) p = snap45(p, nodes[nodes.length - 1].a);
    const node = { a: p, hin: null, hout: null };
    nodes.push(node);
    drag = { kind: "new", node, x: ev.clientX, y: ev.clientY, moved: false };
    layer.setPointerCapture?.(ev.pointerId);
    render();
  }

  function onDrawMove(ev) {
    const b = box();
    cursor = toScene(ev, false, b);
    if (drag?.kind === "new") {
      if (!drag.moved && Math.hypot(ev.clientX - drag.x, ev.clientY - drag.y) < DRAG_PX) return;
      drag.moved = true;
      let h = toScene(ev, true, b);
      if (ev.shiftKey) h = snap45(h, drag.node.a);
      drag.node.hout = h;
      drag.node.hin = ev.altKey ? null : mirror(h, drag.node.a);
    } else if (ev.shiftKey && nodes.length) {
      cursor = snap45(cursor, nodes[nodes.length - 1].a);
    }
    render();
  }

  function onDrawUp() {
    drag = null;
  }

  // ---------------------------------------------------------------- editing a PenPath

  function editable() {
    const obj = getSelectedObject();
    if (!obj || obj.class_name !== "PenPath" || obj.is_external) return null;
    const parsed = parseNodeLiteral(obj.args?.[0] ?? "");
    if (!parsed?.length) return null;
    const closed = String(obj.kwargs?.closed ?? "False").trim() === "True";
    // Where the path is on the canvas, if moved since: its curves' middle against the live one's
    const m = findLiveMatchForObj(obj);
    // Do not draw PenPath handles at times when the path is not on screen yet (or already hidden)
    if (!m || m.hidden) return null;
    let offset = [0, 0];
    if (m?.center) {
      // datacut's center counts the curves' control points, which reach past the curves:
      // between the middle of the curves and that of their handles, it has not moved
      const mid = pts => {
        const xs = pts.map(p => p[0]), ys = pts.map(p => p[1]);
        return [(Math.min(...xs) + Math.max(...xs)) / 2, (Math.min(...ys) + Math.max(...ys)) / 2];
      };
      const curve = mid(samplePath(parsed, closed));
      const hull = mid(parsed.flatMap(n => [n.a, n.hin, n.hout].filter(Boolean)));
      const moved = [0, 1].some(k => m.center[k] < Math.min(curve[k], hull[k]) - 0.05 || m.center[k] > Math.max(curve[k], hull[k]) + 0.05);
      if (moved) offset = [m.center[0] - curve[0], m.center[1] - curve[1]];
    }
    return { obj, nodes: parsed, closed, offset, live: !!m };
  }

  function commitEdit(edit) {
    const args = [formatNodes(edit.nodes), ...(edit.obj.args || []).slice(1)];
    applyOp({
      op: "update_object_args", lineno: edit.obj.lineno, end_lineno: edit.obj.end_lineno,
      var: edit.obj.var, class_name: edit.obj.class_name, args, kwargs: edit.obj.kwargs || {},
    });
  }

  function onEditDown(ev, edit, index, part) {
    if (ev.button !== 0) return;
    ev.preventDefault();
    ev.stopPropagation();
    const node = edit.nodes[index];
    drag = {
      kind: part, edit, node, x: ev.clientX, y: ev.clientY, moved: false,
      start: { a: [...node.a], hin: node.hin && [...node.hin], hout: node.hout && [...node.hout] },
    };
    const onMove = e => {
      if (!drag.moved && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < DRAG_PX) return;
      drag.moved = true;
      const b = box();
      const p = sub(toScene(e, part !== "anchor", b), edit.offset);
      const s = drag.start;
      if (part === "anchor") {
        const d = sub(p, s.a);
        node.a = p;
        node.hin = s.hin && add(s.hin, d);
        node.hout = s.hout && add(s.hout, d);
      } else {
        const own = part === "hin" ? "hin" : "hout";
        const other = own === "hin" ? "hout" : "hin";
        node[own] = e.shiftKey ? snap45(p, node.a) : p;
        // A smooth anchor stays smooth: the other handle in line, at its own length
        if (!e.altKey && s[other]) {
          const r = len(sub(s[other], node.a));
          const v = sub(node.a, node[own]);
          const l = len(v) || 1;
          node[other] = [node.a[0] + v[0] / l * r, node.a[1] + v[1] / l * r];
        }
      }
      render();
      if (edit.live) previewArgs(edit.obj, [formatNodes(edit.nodes), ...(edit.obj.args || []).slice(1)], edit.obj.kwargs || {});
    };
    const onUp = () => {
      window.removeEventListener("pointermove", onMove, true);
      window.removeEventListener("pointerup", onUp, true);
      const moved = drag?.moved;
      drag = null;
      if (moved) commitEdit(edit);
    };
    window.addEventListener("pointermove", onMove, true);
    window.addEventListener("pointerup", onUp, true);
  }

  // Double-click: a smooth anchor becomes a corner; a corner gets handles along its neighbors
  function toggleSmooth(edit, index) {
    const n = edit.nodes[index];
    if (n.hin || n.hout) {
      n.hin = n.hout = null;
    } else {
      const prev = edit.nodes[index - 1] || (edit.closed ? edit.nodes[edit.nodes.length - 1] : null);
      const next = edit.nodes[index + 1] || (edit.closed ? edit.nodes[0] : null);
      const dir = sub(next ? next.a : n.a, prev ? prev.a : n.a);
      const l = len(dir) || 1;
      const r = Math.min(1, l / 4);
      const u = len(dir) ? [dir[0] / l, dir[1] / l] : [1, 0];
      n.hin = [n.a[0] - u[0] * r, n.a[1] - u[1] * r];
      n.hout = [n.a[0] + u[0] * r, n.a[1] + u[1] * r];
    }
    commitEdit(edit);
  }

  // ---------------------------------------------------------------- the SVG layer

  function el(tag, attrs, parent) {
    const e = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    parent?.appendChild(e);
    return e;
  }

  function pathD(list, closed, b, offset) {
    if (!list.length) return "";
    const P = p => toPx(p, b, offset).map(v => v.toFixed(1)).join(" ");
    let d = `M ${P(list[0].a)}`;
    for (const [a, c] of segments(list, closed)) {
      d += (!a.hout && !c.hin) ? ` L ${P(c.a)}` : ` C ${P(a.hout || a.a)} ${P(c.hin || c.a)} ${P(c.a)}`;
    }
    return closed ? `${d} Z` : d;
  }

  function drawHandles(svg, list, b, offset, edit) {
    list.forEach((n, i) => {
      const A = toPx(n.a, b, offset);
      for (const part of ["hin", "hout"]) {
        if (!n[part]) continue;
        const H = toPx(n[part], b, offset);
        el("line", { x1: A[0], y1: A[1], x2: H[0], y2: H[1], class: "vs-pen-arm" }, svg);
        const c = el("circle", { cx: H[0], cy: H[1], r: 3.6, class: "vs-pen-handle" }, svg);
        if (edit) c.addEventListener("pointerdown", ev => onEditDown(ev, edit, i, part));
      }
      const s = 7;
      const sq = el("rect", {
        x: A[0] - s / 2, y: A[1] - s / 2, width: s, height: s,
        class: `vs-pen-anchor${(n.hin || n.hout) ? " smooth" : ""}${i === 0 && !edit && list.length >= 2 ? " first" : ""}`,
      }, svg);
      if (edit) {
        sq.addEventListener("pointerdown", ev => onEditDown(ev, edit, i, "anchor"));
        sq.addEventListener("dblclick", ev => {
          ev.preventDefault();
          ev.stopPropagation();
          toggleSmooth(edit, i);
        });
      }
    });
  }

  // The layer, kept while its mode lasts: made anew it would lose the pointer mid-drag
  function ensureLayer(overlay, mode, b) {
    if (layer && layer.isConnected && layer.parentNode === overlay && layer.dataset.mode === mode) {
      while (layer.firstChild) layer.firstChild.remove();
    } else {
      layer?.remove();
      layer = el("svg", { class: `vs-pen-layer${mode === "draw" ? " drawing" : ""}` });
      layer.dataset.mode = mode;
      overlay.appendChild(layer);
      if (mode === "draw") {
        layer.addEventListener("pointerdown", onDrawDown);
        layer.addEventListener("pointermove", onDrawMove);
        layer.addEventListener("pointerup", onDrawUp);
        layer.addEventListener("pointerleave", () => { cursor = null; render(); });
        layer.addEventListener("dblclick", ev => {
          ev.preventDefault();
          // A double-click's second click added the same anchor again: the end is the first
          while (nodes.length >= 2 && len(sub(nodes[nodes.length - 1].a, nodes[nodes.length - 2].a)) < 1e-6) nodes.pop();
          finish(false);
        });
      }
    }
    layer.setAttribute("width", b.r.width);
    layer.setAttribute("height", b.r.height);
    layer.setAttribute("viewBox", `0 0 ${b.r.width} ${b.r.height}`);
  }

  function render() {
    const overlay = getOverlay();
    if (!overlay) return;
    // Mid-drag the code is not yet changed: the nodes being dragged are drawn
    const edit = active ? null : (drag?.edit || editable());
    if (!active && !edit) {
      layer?.remove();
      layer = null;
      return;
    }
    const b = box();
    ensureLayer(overlay, active ? "draw" : "edit", b);
    if (active) {
      if (nodes.length) {
        el("path", { d: pathD(nodes, false, b, [0, 0]), class: "vs-pen-path" }, layer);
        const last = nodes[nodes.length - 1];
        if (cursor && !drag) {
          const ghost = [last, { a: cursor, hin: null, hout: null }];
          el("path", { d: pathD(ghost, false, b, [0, 0]), class: "vs-pen-ghost" }, layer);
        }
        drawHandles(layer, nodes, b, [0, 0], null);
      }
      if (cursor) {
        const C = toPx(cursor, b);
        el("text", { x: C[0] + 10, y: C[1] - 8, class: "vs-pen-coord" }, layer).textContent = `(${num(cursor[0])}, ${num(cursor[1])})`;
      }
    } else {
      el("path", { d: pathD(edit.nodes, edit.closed, b, edit.offset), class: "vs-pen-outline" }, layer);
      drawHandles(layer, edit.nodes, b, edit.offset, edit);
    }
  }

  // Keys while drawing; true when the key was the pen's
  function handleKey(ev) {
    const key = ev.key;
    if (!active) {
      if ((key === "p" || key === "P") && !ev.ctrlKey && !ev.metaKey && !ev.altKey) {
        ev.preventDefault();
        setActive(true);
        return true;
      }
      return false;
    }
    if (key === "Enter") finish(false);
    else if (key === "Escape") {
      if (nodes.length >= 2) finish(false);
      else setActive(false);
    } else if (key === "Backspace" || key === "Delete") {
      nodes.pop();
      render();
    } else if ((key === "p" || key === "P") && !nodes.length) setActive(false);
    else return false;
    ev.preventDefault();
    ev.stopPropagation();
    return true;
  }

  return {
    get active() { return active; },
    toggle: () => setActive(!active),
    off: () => setActive(false),
    render,
    handleKey,
    revert: () => revertPreview?.(),
  };
}
