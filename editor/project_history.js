// Project version history: snapshots of a project's text files, kept in IndexedDB.
//
// A snapshot is taken on Run, every so often while the files change, and by hand with a
// label. The History panel lists them, shows a file of one beside its current version in
// Monaco's diff editor, and restores one; restoring first snapshots what is there now, so a
// restore can itself be undone. Binary assets (images, video, audio, fonts, models) are not
// kept: they do not change by editing and would fill the browser's storage.

const DB_NAME = "datacut-editor-history";
const DB_VERSION = 1;
const STORE = "snapshots";
// Snapshots taken by the editor (on Run, on a timer) kept per project; labelled ones are
// kept apart, up to their own cap
const MAX_AUTOMATIC = 60;
const MAX_LABELLED = 40;
const AUTO_INTERVAL_MS = 2 * 60 * 1000;
// A text file larger than this is left out of snapshots (a big CSV, say)
const MAX_FILE_BYTES = 512 * 1024;

const REASON_LABELS = {
  run: "Run",
  auto: "Autosave",
  manual: "Saved",
  restore: "Before restore",
  import: "Before import",
};

function openDb() {
  return new Promise((resolve, reject) => {
    if (!("indexedDB" in window)) {
      reject(new Error("IndexedDB is not available in this browser."));
      return;
    }
    const request = indexedDB.open(DB_NAME, DB_VERSION);
    request.onupgradeneeded = () => {
      const db = request.result;
      if (!db.objectStoreNames.contains(STORE)) {
        const store = db.createObjectStore(STORE, { keyPath: "id", autoIncrement: true });
        store.createIndex("projectId", "projectId", { unique: false });
      }
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error || new Error("Could not open the history database."));
  });
}

function withStore(mode, action) {
  return openDb().then(db => new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, mode);
    let result;
    try {
      result = action(tx.objectStore(STORE));
    } catch (error) {
      db.close();
      reject(error);
      return;
    }
    tx.oncomplete = () => {
      db.close();
      resolve(result && "result" in result ? result.result : result);
    };
    tx.onerror = () => { db.close(); reject(tx.error || new Error("History database error.")); };
    tx.onabort = () => { db.close(); reject(tx.error || new Error("History database error.")); };
  }));
}

// A cheap fingerprint of a set of files, to skip snapshots that change nothing
export function hashFiles(files) {
  let h = 0x811c9dc5;
  for (const path of Object.keys(files).sort()) {
    const s = path + "\u0000" + files[path] + "\u0001";
    for (let i = 0; i < s.length; i++) {
      h ^= s.charCodeAt(i);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
  }
  return h.toString(16);
}

// What changed from `before` to `after`, both { path: text }
export function diffFileSets(before, after) {
  const added = [];
  const removed = [];
  const modified = [];
  for (const path of Object.keys(after)) {
    if (!(path in before)) added.push(path);
    else if (before[path] !== after[path]) modified.push(path);
  }
  for (const path of Object.keys(before)) {
    if (!(path in after)) removed.push(path);
  }
  const sort = list => list.sort((a, b) => a.localeCompare(b));
  return { added: sort(added), removed: sort(removed), modified: sort(modified) };
}

// Which snapshots to delete so that at most `maxAuto` automatic and `maxLabelled` labelled
// ones are left, the newest kept. `snapshots` are { id, createdAt, reason }.
export function snapshotsToPrune(snapshots, maxAuto = MAX_AUTOMATIC, maxLabelled = MAX_LABELLED) {
  const newestFirst = [...snapshots].sort((a, b) => b.createdAt - a.createdAt);
  const auto = newestFirst.filter(s => s.reason !== "manual");
  const labelled = newestFirst.filter(s => s.reason === "manual");
  return [...auto.slice(maxAuto), ...labelled.slice(maxLabelled)].map(s => s.id);
}

function formatWhen(ms) {
  const d = new Date(ms);
  const now = new Date();
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  if (d.toDateString() === now.toDateString()) return time;
  return d.toLocaleDateString([], { month: "short", day: "numeric" }) + " " + time;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/**
 * deps: {
 *   getProject(): { id, name } | null,
 *   collectFiles(): Promise<{ [path]: text }>    the project's text files as they are now
 *   applyFiles(files, removePaths): Promise<void>  write these text files, delete those
 *   isTextPath(path): boolean,
 *   getMonaco(): monaco | null,
 *   monacoLanguageForPath(path): string,
 *   setStatus(text), showToast(text),
 *   uiPrompt(title, value, message, options), uiConfirm(title, message, options),
 *   elements: { list, saveButton, status, diffModal, diffTitle, diffHost, diffClose, diffRestoreFile }
 * }
 */
export function createProjectHistory(deps) {
  const { elements } = deps;
  let lastHash = new Map();      // projectId -> hash of its latest snapshot
  let busy = Promise.resolve();
  let timer = null;
  let expandedId = null;
  let diffEditor = null;
  let diffModels = [];
  let currentDiff = null;        // { snapshot, path }

  function serialize(task) {
    const next = busy.then(task, task);
    busy = next.catch(() => {});
    return next;
  }

  async function listSnapshots(projectId) {
    const all = await withStore("readonly", store => store.index("projectId").getAll(projectId));
    return (all || []).sort((a, b) => b.createdAt - a.createdAt);
  }

  async function latestHash(projectId) {
    if (lastHash.has(projectId)) return lastHash.get(projectId);
    const list = await listSnapshots(projectId);
    const hash = list[0]?.hash ?? null;
    lastHash.set(projectId, hash);
    return hash;
  }

  async function filesNow() {
    const files = await deps.collectFiles();
    const kept = {};
    for (const [path, text] of Object.entries(files)) {
      if (deps.isTextPath(path) && text.length <= MAX_FILE_BYTES) kept[path] = text;
    }
    return kept;
  }

  // Takes a snapshot of the active project; with `force`, even if nothing changed since the
  // last one. Resolves to the snapshot, or null if none was taken.
  function snapshot(reason = "auto", label = "", { force = false } = {}) {
    return serialize(async () => {
      const project = deps.getProject();
      if (!project) return null;
      const files = await filesNow();
      const hash = hashFiles(files);
      if (!force && hash === await latestHash(project.id)) return null;
      const record = {
        projectId: project.id,
        createdAt: Date.now(),
        reason,
        label: String(label || "").slice(0, 120),
        hash,
        files,
      };
      record.id = await withStore("readwrite", store => store.add(record));
      lastHash.set(project.id, hash);
      const list = await listSnapshots(project.id);
      const prune = snapshotsToPrune(list);
      if (prune.length) {
        await withStore("readwrite", store => { for (const id of prune) store.delete(id); });
      }
      render().catch(() => {});
      return record;
    });
  }

  async function restore(snapshotId) {
    const project = deps.getProject();
    if (!project) return;
    const list = await listSnapshots(project.id);
    const target = list.find(s => s.id === snapshotId);
    if (!target) return;
    const ok = await deps.uiConfirm(
      "Restore snapshot",
      `Restore the project's text files to “${describe(target)}” (${formatWhen(target.createdAt)})? ` +
      "The current files are saved as a snapshot first, so this can be undone.",
      { confirmText: "Restore" },
    );
    if (!ok) return;
    await snapshot("restore", "", { force: true });
    await serialize(async () => {
      const now = await filesNow();
      await deps.applyFiles({ ...target.files }, Object.keys(now).filter(p => !(p in target.files)));
      lastHash.set(project.id, target.hash);
    });
    deps.setStatus(`Restored snapshot from ${formatWhen(target.createdAt)}`);
    deps.showToast?.("Snapshot restored. The previous state is in History as “Before restore”.");
    closeDiff();
    await render();
  }

  async function deleteSnapshot(snapshotId) {
    const project = deps.getProject();
    await withStore("readwrite", store => store.delete(snapshotId));
    if (project) lastHash.delete(project.id);
    if (expandedId === snapshotId) expandedId = null;
    await render();
  }

  function describe(snap) {
    if (snap.label) return snap.label;
    return REASON_LABELS[snap.reason] || "Snapshot";
  }

  // ---- Diff view ----

  function ensureDiffEditor() {
    const monaco = deps.getMonaco();
    if (!monaco || !elements.diffHost) return null;
    if (!diffEditor) {
      diffEditor = monaco.editor.createDiffEditor(elements.diffHost, {
        readOnly: true,
        originalEditable: false,
        automaticLayout: true,
        renderSideBySide: true,
        minimap: { enabled: false },
        scrollBeyondLastLine: false,
        fontSize: 13,
        theme: "datacut-dark",
      });
    }
    return diffEditor;
  }

  async function openDiff(snap, path) {
    const monaco = deps.getMonaco();
    const editor = ensureDiffEditor();
    if (!monaco || !editor) {
      deps.setStatus("The diff view needs the code editor to finish loading.");
      return;
    }
    const current = await filesNow();
    const lang = deps.monacoLanguageForPath(path);
    for (const m of diffModels) m.dispose();
    const original = monaco.editor.createModel(snap.files[path] ?? "", lang);
    const modified = monaco.editor.createModel(current[path] ?? "", lang);
    diffModels = [original, modified];
    editor.setModel({ original, modified });
    currentDiff = { snap, path };
    const state = !(path in snap.files) ? " (not in the snapshot)" : !(path in current) ? " (deleted since)" : "";
    elements.diffTitle.textContent = `${path}${state} — ${describe(snap)}, ${formatWhen(snap.createdAt)} ↔ now`;
    if (elements.diffRestoreFile) elements.diffRestoreFile.disabled = !(path in snap.files);
    elements.diffModal.classList.add("open");
    requestAnimationFrame(() => editor.layout());
  }

  function closeDiff() {
    elements.diffModal?.classList.remove("open");
    currentDiff = null;
  }

  async function restoreCurrentDiffFile() {
    if (!currentDiff) return;
    const { snap, path } = currentDiff;
    if (!(path in snap.files)) return;
    await snapshot("restore", "", { force: true });
    await serialize(async () => {
      await deps.applyFiles({ [path]: snap.files[path] }, []);
      lastHash.delete(snap.projectId);
    });
    deps.setStatus(`Restored ${path} from ${formatWhen(snap.createdAt)}`);
    await openDiff(snap, path);
    await render();
  }

  // ---- Panel ----

  async function render() {
    const list = elements.list;
    if (!list) return;
    const project = deps.getProject();
    list.replaceChildren();
    if (!project) {
      list.appendChild(el("div", "history-empty", "No project is open."));
      return;
    }
    const snaps = await listSnapshots(project.id);
    if (elements.status) {
      elements.status.textContent = snaps.length
        ? `${snaps.length} snapshot${snaps.length === 1 ? "" : "s"} of “${project.name}”`
        : `No snapshots of “${project.name}” yet`;
    }
    if (!snaps.length) {
      list.appendChild(el("div", "history-empty",
        "Snapshots are taken when you Run, every couple of minutes while files change, and when you press Save snapshot."));
      return;
    }
    const current = await filesNow();
    snaps.forEach((snap, index) => {
      const older = snaps[index + 1];
      const change = diffFileSets(older ? older.files : {}, snap.files);
      const item = el("div", "history-item" + (snap.id === expandedId ? " expanded" : ""));
      const head = el("div", "history-item-head");
      const info = el("div", "history-info");
      const title = el("div", "history-title", describe(snap));
      if (snap.reason === "manual") title.classList.add("labelled");
      const counts = [];
      if (change.modified.length) counts.push(`${change.modified.length} changed`);
      if (change.added.length) counts.push(`${change.added.length} added`);
      if (change.removed.length) counts.push(`${change.removed.length} removed`);
      const meta = el("div", "history-meta",
        `${formatWhen(snap.createdAt)} · ${older ? (counts.join(", ") || "no changes") : `${Object.keys(snap.files).length} files`}`);
      info.append(title, meta);
      const actions = el("div", "history-actions");
      const restoreBtn = el("button", "ghost history-btn", "Restore");
      restoreBtn.title = "Restore the project's text files to this snapshot";
      restoreBtn.addEventListener("click", ev => { ev.stopPropagation(); restore(snap.id); });
      const delBtn = el("button", "ghost icon-only history-btn danger", "✕");
      delBtn.title = "Delete this snapshot";
      delBtn.addEventListener("click", ev => { ev.stopPropagation(); deleteSnapshot(snap.id); });
      actions.append(restoreBtn, delBtn);
      head.append(info, actions);
      head.addEventListener("click", () => {
        expandedId = expandedId === snap.id ? null : snap.id;
        render();
      });
      item.appendChild(head);

      if (snap.id === expandedId) {
        const vsNow = diffFileSets(snap.files, current);
        const files = el("div", "history-files");
        const paths = [...new Set([...Object.keys(snap.files), ...Object.keys(current)])].sort();
        const note = el("div", "history-files-note", "Compared with now — click a file to see the diff");
        files.appendChild(note);
        for (const path of paths) {
          let state = "same";
          if (vsNow.modified.includes(path)) state = "modified";
          else if (vsNow.added.includes(path)) state = "added";
          else if (vsNow.removed.includes(path)) state = "removed";
          const row = el("button", `history-file ${state}`);
          row.type = "button";
          row.append(el("span", "history-file-path", path), el("span", "history-file-state", {
            same: "unchanged", modified: "changed since", added: "new since", removed: "deleted since",
          }[state]));
          row.addEventListener("click", () => openDiff(snap, path));
          files.appendChild(row);
        }
        item.appendChild(files);
      }
      list.appendChild(item);
    });
  }

  async function saveWithLabel() {
    const label = await deps.uiPrompt("Save snapshot", "", "Label for this snapshot (optional):", { confirmText: "Save" });
    if (label === null) return;
    const snap = await snapshot("manual", label.trim(), { force: true });
    if (snap) deps.setStatus(`Snapshot saved${snap.label ? ": " + snap.label : ""}.`);
  }

  function start() {
    if (timer) return;
    timer = setInterval(() => { snapshot("auto").catch(() => {}); }, AUTO_INTERVAL_MS);
  }

  function stop() {
    if (timer) clearInterval(timer);
    timer = null;
  }

  elements.saveButton?.addEventListener("click", () => saveWithLabel().catch(err => deps.setStatus("Could not save snapshot: " + (err?.message || err))));
  elements.diffClose?.addEventListener("click", closeDiff);
  elements.diffRestoreFile?.addEventListener("click", () => restoreCurrentDiffFile().catch(err => deps.setStatus("Could not restore file: " + (err?.message || err))));
  elements.diffModal?.addEventListener("click", ev => { if (ev.target === elements.diffModal) closeDiff(); });
  document.addEventListener("keydown", ev => {
    if (ev.key === "Escape" && elements.diffModal?.classList.contains("open")) closeDiff();
  });

  return {
    snapshot,
    render,
    start,
    stop,
    restore,
    // A project switched to or imported: its own latest snapshot is read again
    forgetCache() { lastHash = new Map(); expandedId = null; },
  };
}
