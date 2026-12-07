// Runtime errors pointed at the line: when a run raises, the deepest frame of the user's own
// code (the file that ran, compiled as "<editor>", or a module of the project under /assets)
// gets an Error marker with the message, the editor goes to that line, and the error pane
// opens with a summary and, for common mistakes, a hint.
//
// The browser compiles the user's code from its transformed tree with the original line
// numbers kept (datacut.utils.browser_code_transform.compile_browser_source), so the line a
// traceback names is the line in the editor.

const MARKER_OWNER = "datacut-runtime-error";
const EDITOR_FILENAME = "<editor>";
const ASSET_ROOT = "/assets/";

/**
 * The last traceback of `text` (a chained one's final part): its frames, outermost first, and
 * the exception's type and message. null when `text` holds no exception line.
 */
export function parseTraceback(text) {
  const all = String(text || "").replace(/\r\n?/g, "\n");
  // Chained exceptions: the one that was raised last is the last "Traceback" block
  const start = all.lastIndexOf("Traceback (most recent call last):");
  const lines = (start >= 0 ? all.slice(start) : all).split("\n");
  const frames = [];
  let lastFrameIndex = -1;
  lines.forEach((line, index) => {
    const m = /^\s*File "([^"]+)", line (\d+)(?:, in (.+))?\s*$/.exec(line);
    if (m) {
      frames.push({ file: m[1], line: Number(m[2]), name: m[3] || "", column: null });
      lastFrameIndex = index;
    }
  });
  // After the last frame: its source line and carets (indented), then "Type: message"
  let i = lastFrameIndex + 1;
  while (i < lines.length && (/^\s/.test(lines[i]) || !lines[i].trim())) i++;
  const rest = lines.slice(i).join("\n").trim();
  const head = /^([A-Za-z_][\w.]*)(?::\s?([\s\S]*))?$/.exec(rest);
  if (!head) return null;
  const type = head[1].split(".").pop();
  const message = (head[2] || "").trim();
  return { frames, type, message };
}

/** The project path of a traceback file: `runPath` for "<editor>", a path under /assets as is */
export function projectPathOfFrame(file, runPath) {
  if (file === EDITOR_FILENAME) return runPath || null;
  if (file.startsWith(ASSET_ROOT)) return file.slice(ASSET_ROOT.length);
  return null;
}

/** The deepest frame of the user's code, with its project path, or null */
export function deepestUserFrame(frames, runPath) {
  for (let i = frames.length - 1; i >= 0; i--) {
    const path = projectPathOfFrame(frames[i].file, runPath);
    if (path) return { ...frames[i], path };
  }
  return null;
}

function editDistance(a, b) {
  a = a.toLowerCase();
  b = b.toLowerCase();
  const prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    let diag = prev[0];
    prev[0] = i;
    for (let j = 1; j <= b.length; j++) {
      const tmp = prev[j];
      prev[j] = Math.min(prev[j] + 1, prev[j - 1] + 1, diag + (a[i - 1] === b[j - 1] ? 0 : 1));
      diag = tmp;
    }
  }
  return prev[b.length];
}

/** The candidates closest to `name`, best first, only those near enough */
export function closestNames(name, candidates, limit = 3) {
  const base = String(name).split("/").pop();
  return [...new Set(candidates)]
    .map(c => ({ c, d: Math.min(editDistance(name, c), editDistance(base, String(c).split("/").pop())) }))
    .filter(({ c, d }) => d <= Math.max(2, Math.floor(String(c).split("/").pop().length / 3)))
    .sort((x, y) => x.d - y.d || x.c.localeCompare(y.c))
    .slice(0, limit)
    .map(({ c }) => c);
}

function quoteList(names) {
  return names.map(n => "`" + n + "`").join(", ");
}

/** The file a "not found" message names, or null */
export function missingFileName(type, message) {
  if (!/FileNotFoundError|IOError|OSError/.test(type) && !/not found/i.test(message)) return null;
  const quoted = /(?:No such file or directory|No data file at|not found|cannot find)[^'"]*['"]([^'"]+)['"]/i.exec(message)
    || /['"]([^'"]+\.[A-Za-z0-9]{1,5})['"]/.exec(message);
  if (quoted) return quoted[1];
  const bare = /^(\S+\.[A-Za-z0-9]{1,5}) not Found/i.exec(message);
  return bare ? bare[1] : null;
}

/**
 * A hint for a common mistake, or "" for none.
 *   nameCandidates(name)  async () => close names Python knows (datacut's, builtins, the run's)
 *   projectFiles          the project's file paths
 */
export async function hintFor({ type, message }, { nameCandidates = async () => [], projectFiles = [] } = {}) {
  if (type === "RuntimeError" && /Whisper does not run in the browser/i.test(message)) {
    // The transcription panel deals with this one
    return "";
  }
  if (type === "NameError") {
    const m = /name '([^']+)' is not defined/.exec(message);
    if (!m) return "";
    if (/Did you mean/i.test(message)) return "";
    const close = await nameCandidates(m[1]).catch(() => []);
    if (close.length) return `Did you mean ${quoteList(close)}?`;
    return `\`${m[1]}\` is not defined: check its spelling, or import it (\`from datacut import *\` brings in every DataCut name).`;
  }
  if (type === "KeyError" || type === "ValueError") {
    const m = /No column '([^']+)'; the table has \[([^\]]*)\]/.exec(message);
    if (m) {
      const columns = [...m[2].matchAll(/'([^']*)'|"([^"]*)"/g)].map(x => x[1] ?? x[2]);
      const close = closestNames(m[1], columns, 1);
      return (close.length ? `Did you mean the column \`${close[0]}\`? ` : "")
        + `The table's columns are ${quoteList(columns)}.`;
    }
  }
  if (type === "ModuleNotFoundError") {
    const m = /No module named '([^']+)'/.exec(message);
    if (m) {
      const local = projectFiles.filter(p => p.endsWith(".py")).map(p => p.slice(0, -3).replace(/\//g, "."));
      const close = closestNames(m[1], local, 1);
      if (close.length) return `Did you mean the project's module \`${close[0]}\`?`;
      return `Install \`${m[1].split(".")[0]}\` from the Packages panel, or add \`${m[1].replace(/\./g, "/")}.py\` to the project.`;
    }
  }
  const missing = missingFileName(type, message);
  if (missing) {
    const assets = projectFiles.filter(p => !p.endsWith(".py"));
    if (!assets.length) return `\`${missing}\` is not in the project: upload it in the Files panel (paths are relative to the project's root).`;
    const close = closestNames(missing.replace(/^\.?\//, "").replace(/^\/assets\//, ""), assets, 2);
    const ext = (missing.split(".").pop() || "").toLowerCase();
    const sameKind = assets.filter(p => p.toLowerCase().endsWith("." + ext)).slice(0, 8);
    const listed = sameKind.length ? sameKind : assets.slice(0, 8);
    return (close.length ? `Did you mean ${quoteList(close)}? ` : "")
      + `Files in the project: ${quoteList(listed)}${(sameKind.length ? sameKind : assets).length > listed.length ? ", …" : ""}. Paths are relative to the project's root.`;
  }
  return "";
}

/**
 * Wires runtime errors to the editor.
 *   getMonaco, getEditor   the Monaco namespace and the code editor
 *   getCurrentFile         () => the project path open in the editor
 *   openFile(path)         async: opens a project file in the editor
 *   listProjectFiles       () => the project's file paths
 *   runPython(code)        async: runs Python in Pyodide and gives back its result
 *   errorsElement          the error pane (#errors), which showError fills first
 */
export function createRuntimeErrors({
  getMonaco, getEditor, getCurrentFile, openFile, listProjectFiles = () => [], runPython, errorsElement,
}) {
  if (!document.getElementById("runtime-errors-style")) {
    const style = document.createElement("style");
    style.id = "runtime-errors-style";
    style.textContent = RUNTIME_ERROR_CSS;
    document.head.append(style);
  }
  // The error being shown: { path, line, column, text } for each marked place
  let marks = [];
  let listening = false;

  async function nameCandidates(name) {
    if (!runPython) return [];
    const raw = await runPython(
      "import builtins as _b, difflib as _d, json as _j, datacut as _dc\n"
      + `_j.dumps(_d.get_close_matches(${JSON.stringify(name)}, sorted({n for n in (*dir(_dc), *dir(_b), *globals()) if not n.startswith('_')}), n=3, cutoff=0.72))`
    );
    return JSON.parse(String(raw));
  }

  function applyMarkers() {
    const monaco = getMonaco?.();
    const editor = getEditor?.();
    const model = editor?.getModel?.();
    if (!monaco || !model) return;
    const current = getCurrentFile?.();
    const here = marks.filter(m => m.path === current && m.line >= 1 && m.line <= model.getLineCount());
    monaco.editor.setModelMarkers(model, MARKER_OWNER, here.map(m => {
      const content = model.getLineContent(m.line);
      const first = Math.max(1, content.length - content.trimStart().length + 1);
      return {
        severity: monaco.MarkerSeverity.Error,
        message: m.text,
        source: "Runtime error",
        startLineNumber: m.line,
        startColumn: m.column && m.column <= content.length ? m.column : first,
        endLineNumber: m.line,
        endColumn: Math.max(content.length + 1, first + 1),
      };
    }));
  }

  function listen() {
    const editor = getEditor?.();
    if (listening || !editor) return;
    listening = true;
    // Opening another file replaces the editor's text (a flush): markers follow their file
    editor.onDidChangeModelContent(event => {
      if (event.isFlush && marks.length) setTimeout(applyMarkers, 0);
    });
  }

  function reveal(mark) {
    const editor = getEditor?.();
    if (!editor) return;
    editor.revealLineInCenterIfOutsideViewport?.(mark.line);
    editor.setPosition({ lineNumber: mark.line, column: mark.column || 1 });
  }

  async function goTo(mark) {
    if (getCurrentFile?.() !== mark.path) await openFile?.(mark.path);
    applyMarkers();
    reveal(mark);
    getEditor?.()?.focus();
  }

  function renderSummary(error, place, hint) {
    if (!errorsElement) return;
    errorsElement.querySelector(".runtime-error-summary")?.remove();
    const box = document.createElement("div");
    box.className = "runtime-error-summary";
    const title = document.createElement("div");
    title.className = "runtime-error-title";
    title.textContent = `${error.type}${error.message ? ": " + error.message.split("\n")[0] : ""}`;
    box.append(title);
    if (place) {
      const link = document.createElement("button");
      link.type = "button";
      link.className = "runtime-error-link";
      link.textContent = `${place.path}, line ${place.line}`;
      link.title = "Go to the line";
      link.addEventListener("click", () => goTo(place));
      box.append(link);
    }
    if (hint) {
      const hintEl = document.createElement("div");
      hintEl.className = "runtime-error-hint";
      // Hints are plain text with `code` in backticks
      for (const [index, piece] of hint.split("`").entries()) {
        if (index % 2) {
          const code = document.createElement("code");
          code.textContent = piece;
          hintEl.append(code);
        } else if (piece) {
          hintEl.append(document.createTextNode(piece));
        }
      }
      box.append(hintEl);
    }
    errorsElement.prepend(box);
    errorsElement.style.display = "block";
  }

  /** Clears the markers of the last error */
  function clear() {
    marks = [];
    const monaco = getMonaco?.();
    const model = getEditor?.()?.getModel?.();
    if (monaco && model) monaco.editor.setModelMarkers(model, MARKER_OWNER, []);
  }

  /**
   * Marks where `error` (a Pyodide PythonError, or anything with a traceback in its message)
   * was raised in the user's code. `runPath` is the project file that ran as "<editor>".
   * Gives back what was found: { type, message, place, hint } or null.
   */
  async function report(error, { runPath } = {}) {
    clear();
    listen();
    const parsed = parseTraceback(error?.message || String(error || ""));
    if (!parsed) return null;
    const place = deepestUserFrame(parsed.frames, runPath);
    let hint = "";
    try {
      hint = await hintFor(parsed, { nameCandidates, projectFiles: listProjectFiles() || [] });
    } catch (err) {
      console.warn("[runtime errors] hint", err);
    }
    const firstLine = parsed.message.split("\n")[0];
    const text = `${parsed.type}${firstLine ? ": " + firstLine : ""}${hint ? "\n" + hint.replace(/`/g, "") : ""}`;
    if (place) {
      marks.push({ path: place.path, line: place.line, column: place.column, text });
      // Raised in another file of the project: the line of the open file that led there too
      const current = getCurrentFile?.();
      if (place.path !== current) {
        for (let i = parsed.frames.length - 1; i >= 0; i--) {
          const path = projectPathOfFrame(parsed.frames[i].file, runPath);
          if (path === current) {
            marks.push({ path, line: parsed.frames[i].line, column: null, text: `${text}\n(raised in ${place.path}, line ${place.line})` });
            break;
          }
        }
      }
    }
    renderSummary(parsed, place, hint);
    if (place) {
      const here = marks.find(m => m.path === getCurrentFile?.());
      applyMarkers();
      if (here) reveal(here);
    }
    return { ...parsed, place, hint };
  }

  return { report, clear, goTo };
}

export const RUNTIME_ERROR_CSS = `
#errors .runtime-error-summary {
  font: 12.5px/1.5 system-ui, sans-serif;
  white-space: normal;
  margin: 0 0 8px;
  padding: 0 0 8px;
  border-bottom: 1px solid rgba(244, 63, 94, 0.25);
}
#errors .runtime-error-title { color: #fecdd3; font-weight: 600; }
#errors .runtime-error-link {
  margin: 4px 0 0;
  padding: 1px 8px;
  border-radius: 4px;
  border: 1px solid rgba(244, 63, 94, 0.45);
  background: rgba(244, 63, 94, 0.12);
  color: #fda4af;
  font: 12px ui-monospace, monospace;
  cursor: pointer;
}
#errors .runtime-error-link:hover { background: rgba(244, 63, 94, 0.22); }
#errors .runtime-error-hint { margin-top: 6px; color: #fde68a; }
#errors .runtime-error-hint code {
  font: 12px ui-monospace, monospace;
  background: rgba(253, 230, 138, 0.12);
  padding: 0 4px;
  border-radius: 3px;
}
`;
