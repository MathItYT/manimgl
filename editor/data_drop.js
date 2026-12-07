// A data file (.csv, .tsv, .json) dropped on the Visual Mode canvas becomes a chart: its
// columns are read here, a small dialog asks which chart and which columns, and the code
// inserted is `chart = LineChart.from_data("ventas.csv", x="mes", y="total")` + self.add.

export const DATA_FILE_EXTENSIONS = ["csv", "tsv", "json"];

export const CHART_TYPES = [
  { name: "BarChart", label: "Bar chart", y: "single" },
  { name: "LineChart", label: "Line chart", y: "multi" },
  { name: "AreaChart", label: "Area chart", y: "multi" },
  { name: "ScatterPlot", label: "Scatter plot", y: "multi" },
  { name: "Histogram", label: "Histogram", y: "none" },
  { name: "PieChart", label: "Pie chart", y: "single" },
  { name: "DonutChart", label: "Donut chart", y: "single" },
  { name: "Table", label: "Table", y: "none", noX: true },
];

export function isDataFilePath(path) {
  const m = /\.([A-Za-z0-9]+)$/.exec(String(path || ""));
  return Boolean(m && DATA_FILE_EXTENSIONS.includes(m[1].toLowerCase()));
}

// One line of delimited text into fields, quotes ("a, b" and "" for a quote) kept together
export function splitDelimitedLine(line, delimiter) {
  const out = [];
  let field = "";
  let quoted = false;
  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (quoted) {
      if (ch === '"' && line[i + 1] === '"') { field += '"'; i++; }
      else if (ch === '"') quoted = false;
      else field += ch;
    } else if (ch === '"' && field.trim() === "") {
      quoted = true;
      field = "";
    } else if (ch === delimiter) {
      out.push(field.trim());
      field = "";
    } else {
      field += ch;
    }
  }
  out.push(field.trim());
  return out;
}

function guessDelimiter(headerLine, ext) {
  if (ext === "tsv") return "\t";
  const counts = [",", ";", "\t", "|"].map(d => [d, splitDelimitedLine(headerLine, d).length]);
  counts.sort((a, b) => b[1] - a[1]);
  return counts[0][1] > 1 ? counts[0][0] : ",";
}

function looksNumeric(value) {
  if (value === null || value === undefined) return false;
  if (typeof value === "number") return Number.isFinite(value);
  const s = String(value).trim().replace(/[%$€£]/g, "").replace(/_/g, "");
  return s !== "" && Number.isFinite(Number(s));
}

/**
 * The columns of a data file and which of them hold numbers:
 * { columns: [{ name, numeric }], rows: number, delimiter }
 */
export function parseDataColumns(text, path = "") {
  const ext = (/\.([A-Za-z0-9]+)$/.exec(path)?.[1] || "").toLowerCase();
  text = String(text || "").replace(/^﻿/, "");
  if (ext === "json" || /^\s*[[{]/.test(text)) {
    let data;
    try { data = JSON.parse(text); } catch (_) { data = null; }
    if (data !== null) {
      let records = [];
      if (Array.isArray(data)) {
        records = data.filter(r => r && typeof r === "object" && !Array.isArray(r));
      } else if (data && typeof data === "object") {
        // { column: [values] }
        const keys = Object.keys(data).filter(k => Array.isArray(data[k]));
        const n = Math.max(0, ...keys.map(k => data[k].length));
        for (let i = 0; i < Math.min(n, 50); i++) {
          const row = {};
          for (const k of keys) row[k] = data[k][i];
          records.push(row);
        }
      }
      const names = [];
      for (const r of records.slice(0, 50)) for (const k of Object.keys(r)) if (!names.includes(k)) names.push(k);
      return {
        columns: names.map(name => ({
          name,
          numeric: records.slice(0, 50).filter(r => r[name] !== undefined && r[name] !== null && r[name] !== "").every(r => looksNumeric(r[name]))
            && records.some(r => looksNumeric(r[name])),
        })),
        rows: Array.isArray(data) ? records.length : records.length,
        delimiter: null,
      };
    }
  }
  const lines = text.split(/\r?\n/).filter(l => l.trim() !== "");
  if (!lines.length) return { columns: [], rows: 0, delimiter: "," };
  const delimiter = guessDelimiter(lines[0], ext);
  const header = splitDelimitedLine(lines[0], delimiter).map((h, i) => h || `column_${i + 1}`);
  const sample = lines.slice(1, 51).map(l => splitDelimitedLine(l, delimiter));
  return {
    columns: header.map((name, i) => {
      const values = sample.map(r => r[i]).filter(v => v !== undefined && v !== "");
      return { name, numeric: values.length > 0 && values.every(looksNumeric) };
    }),
    rows: lines.length - 1,
    delimiter,
  };
}

function pyString(s) {
  return JSON.stringify(String(s));
}

/**
 * The add_object operation for a chart of `path`: { class_name, via: "from_data", args, kwargs }.
 * `y` is a column name or a list of them.
 */
export function buildChartOperation(chartName, path, x, y) {
  const spec = CHART_TYPES.find(c => c.name === chartName) || CHART_TYPES[0];
  const kwargs = {};
  if (!spec.noX && x) kwargs.x = pyString(x);
  if (spec.y !== "none") {
    const ys = (Array.isArray(y) ? y : [y]).filter(Boolean);
    if (ys.length === 1) kwargs.y = pyString(ys[0]);
    else if (ys.length > 1) kwargs.y = `[${ys.map(pyString).join(", ")}]`;
  }
  return {
    op: "add_object",
    class_name: spec.name,
    via: "from_data",
    var_hint: "chart",
    args: [pyString(path)],
    kwargs,
  };
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/**
 * Asks which chart to make of `path`, whose columns are `info.columns`. Resolves to
 * { chart, x, y } or null if cancelled.
 */
export function chooseChart(path, info) {
  return new Promise(resolve => {
    const backdrop = el("div", "dd-backdrop");
    const card = el("div", "dd-card");
    const head = el("div", "dd-head");
    head.append(el("span", "dd-title", `Chart from ${path}`), el("span", "dd-sub", `${info.rows} rows · ${info.columns.length} columns`));
    const body = el("div", "dd-body");

    const types = el("div", "dd-types");
    let chart = info.columns.some(c => !c.numeric) ? "BarChart" : "LineChart";
    const typeButtons = CHART_TYPES.map(t => {
      const b = el("button", "dd-type", t.label);
      b.type = "button";
      b.dataset.chart = t.name;
      b.addEventListener("click", () => { chart = t.name; sync(); });
      types.appendChild(b);
      return b;
    });

    const xRow = el("label", "dd-row");
    const xSelect = el("select");
    xRow.append(el("span", "", "X / labels"), xSelect);
    const firstText = info.columns.find(c => !c.numeric) || info.columns[0];
    for (const c of info.columns) {
      const o = el("option", "", `${c.name}${c.numeric ? " (numbers)" : ""}`);
      o.value = c.name;
      xSelect.appendChild(o);
    }
    if (firstText) xSelect.value = firstText.name;

    const yRow = el("div", "dd-row dd-y");
    const yLabel = el("span", "", "Y / values");
    const yList = el("div", "dd-checks");
    yRow.append(yLabel, yList);
    const numeric = info.columns.filter(c => c.numeric);
    const yBoxes = info.columns.map(c => {
      const lab = el("label", "dd-check");
      const box = el("input");
      box.type = "checkbox";
      box.value = c.name;
      lab.append(box, el("span", "", c.name));
      yList.appendChild(lab);
      return box;
    });
    const firstY = numeric.find(c => c.name !== xSelect.value) || info.columns.find(c => c.name !== xSelect.value);
    if (firstY) yBoxes.find(b => b.value === firstY.name).checked = true;

    const code = el("pre", "dd-code");
    const foot = el("div", "dd-foot");
    const cancel = el("button", "", "Cancel");
    cancel.type = "button";
    const ok = el("button", "primary", "Insert chart");
    ok.type = "button";
    foot.append(cancel, ok);

    function chosenY() {
      return yBoxes.filter(b => b.checked).map(b => b.value);
    }

    function sync() {
      const spec = CHART_TYPES.find(t => t.name === chart);
      typeButtons.forEach(b => b.classList.toggle("active", b.dataset.chart === chart));
      xRow.hidden = Boolean(spec.noX);
      yRow.hidden = spec.y === "none";
      if (spec.y === "single") {
        // One series: only the first ticked box counts
        let seen = false;
        for (const b of yBoxes) { if (b.checked && seen) b.checked = false; if (b.checked) seen = true; }
      }
      const op = buildChartOperation(chart, path, xSelect.value, chosenY());
      const kw = Object.entries(op.kwargs).map(([k, v]) => `, ${k}=${v}`).join("");
      code.textContent = `chart = ${op.class_name}.from_data(${op.args[0]}${kw})\nself.add(chart)`;
      ok.disabled = spec.y !== "none" && chosenY().length === 0;
    }

    yBoxes.forEach(b => b.addEventListener("change", () => {
      const spec = CHART_TYPES.find(t => t.name === chart);
      if (spec.y === "single" && b.checked) yBoxes.forEach(o => { if (o !== b) o.checked = false; });
      sync();
    }));
    xSelect.addEventListener("change", sync);

    function close(result) {
      backdrop.remove();
      document.removeEventListener("keydown", onKey, true);
      resolve(result);
    }
    function onKey(ev) {
      if (ev.key === "Escape") { ev.stopPropagation(); close(null); }
    }
    cancel.addEventListener("click", () => close(null));
    backdrop.addEventListener("click", ev => { if (ev.target === backdrop) close(null); });
    ok.addEventListener("click", () => close({ chart, x: xSelect.value, y: chosenY() }));
    document.addEventListener("keydown", onKey, true);

    body.append(types, xRow, yRow, code);
    card.append(head, body, foot);
    backdrop.appendChild(card);
    document.body.appendChild(backdrop);
    sync();
    ok.focus();
  });
}
