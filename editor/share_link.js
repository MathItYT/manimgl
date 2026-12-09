// Sharing a project by link:
//   - Direct link (`#p=...`): the project's text files (or just the active file) compressed
//     with deflate-raw in base64url inside the URL fragment. Nothing is sent to any server.
//   - Short GitHub Gist link (`#gist=<id>`, ~55 chars, Discord-friendly): loads a public or
//     secret Gist via GitHub's CORS-enabled Gist API (either `datacut-project.json` or any
//     plain Gist's files). Users can create a secret Gist in one click (with a GitHub token
//     having `gist` scope, kept only in localStorage) or paste any Gist URL/ID.
//
// Opening a page with `#p=...` or `#gist=...` shows a banner offering to open it as a new
// project; before that, the project open now gets a snapshot in its version history.

import { openDialog, showBanner, el, injectStyle } from "./editor_dialog.js";

export const SHARE_PREFIX = "p=";
export const GIST_PREFIX = "gist=";
// Discord rejects messages over 2,000 characters
export const DISCORD_LIMIT_CHARS = 2000;
// Above this, some chat apps, browsers and servers cut or refuse a link
export const LONG_LINK_CHARS = 8000;
// A text file larger than this, or what passes this in all, is left out of the link
const MAX_FILE_CHARS = 64 * 1024;
const MAX_TOTAL_CHARS = 256 * 1024;
const FORMAT = 1;
const GIST_TOKEN_KEY = "datacut-editor:github-gist-token:v1";
const GIST_MANIFEST = "datacut-project.json";

function toBase64Url(bytes) {
  let binary = "";
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  }
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fromBase64Url(text) {
  const b64 = String(text).replace(/-/g, "+").replace(/_/g, "/");
  const binary = atob(b64 + "===".slice((b64.length + 3) % 4));
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

async function pipe(bytes, stream) {
  return new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(stream)).arrayBuffer());
}

/** A path kept inside the project: no leading slash, no "." or ".." */
export function safeSharedPath(path) {
  const parts = String(path || "").replace(/\\/g, "/").split("/").filter(p => p && p !== "." && p !== "..");
  return parts.join("/");
}

/** Extract a GitHub Gist ID from a full Gist URL or bare hex ID, or null. */
export function parseGistId(input) {
  const raw = String(input || "").trim();
  if (!raw) return null;
  // Bare hex ID (GitHub Gist IDs are 20 or 32 hex chars; accept 8..64 hex chars)
  if (/^[0-9a-f]{8,64}$/i.test(raw)) return raw;
  const m = raw.match(/gist\.github\.com\/(?:[^/?#]+\/)?([0-9a-f]{8,64})(?:[/?#]|$)/i)
    || raw.match(/#gist=([0-9a-f]{8,64})/i);
  return m ? m[1] : null;
}

function normalizeSharedPlugins(list) {
  if (!Array.isArray(list)) return [];
  const out = [];
  const seen = new Set();
  for (const item of list.slice(0, 50)) {
    if (typeof item === "string") {
      const id = item.trim().toLowerCase().replace(/[^a-z0-9_-]/g, "-");
      if (!id || seen.has(id)) continue;
      seen.add(id);
      out.push({ id, name: id });
    } else if (item && typeof item === "object" && item.id) {
      const id = String(item.id).trim().toLowerCase().replace(/[^a-z0-9_-]/g, "-");
      if (!id || seen.has(id)) continue;
      seen.add(id);
      const entry = { id, name: String(item.name || id).slice(0, 80) };
      if (typeof item.manifestUrl === "string" && item.manifestUrl.trim()) {
        entry.manifestUrl = item.manifestUrl.trim().slice(0, 500);
      }
      out.push(entry);
    }
  }
  return out;
}

/**
 * What a link carries: { v, name, scene, activeFile, files: { path: text }, omitted: [path], plugins?: [...] }.
 * `files` are the project's text files, `binaryPaths` its other files (only named).
 * When `activeOnly` is true, only `activeFile` (or the first `.py` file) is kept.
 */
export function buildSharePayload({ name, scene, activeFile, files, binaryPaths = [], plugins = [], activeOnly = false }) {
  const kept = {};
  const omitted = [...binaryPaths];
  let total = 0;
  const allPaths = Object.keys(files).sort((a, b) => (b.endsWith(".py") - a.endsWith(".py")) || a.localeCompare(b));
  const targetOnly = activeOnly
    ? (activeFile && files[activeFile] !== undefined ? activeFile : allPaths[0])
    : null;

  for (const path of allPaths) {
    if (targetOnly && path !== targetOnly) {
      omitted.push(path);
      continue;
    }
    const text = String(files[path] ?? "");
    if (text.length > MAX_FILE_CHARS || total + text.length > MAX_TOTAL_CHARS) {
      omitted.push(path);
      continue;
    }
    kept[path] = text;
    total += text.length;
  }
  const payload = {
    v: FORMAT,
    name: String(name || ""),
    files: kept,
  };
  if (scene) payload.scene = scene;
  if (activeFile && kept[activeFile] !== undefined) payload.activeFile = activeFile;
  if (omitted.length) payload.omitted = omitted.sort();
  const normPlugins = normalizeSharedPlugins(plugins);
  if (normPlugins.length) payload.plugins = normPlugins;
  return payload;
}

export async function encodeSharePayload(payload) {
  const json = new TextEncoder().encode(JSON.stringify(payload));
  return toBase64Url(await pipe(json, new CompressionStream("deflate-raw")));
}

export function normalizePayload(data) {
  if (!data || typeof data !== "object" || typeof data.files !== "object" || !data.files) {
    throw new Error("This link does not hold a DataCut project.");
  }
  const files = {};
  for (const [path, text] of Object.entries(data.files)) {
    const clean = safeSharedPath(path);
    if (clean && typeof text === "string") files[clean] = text;
  }
  if (!Object.keys(files).length) throw new Error("The shared project has no files.");
  return {
    v: Number(data.v) || FORMAT,
    name: String(data.name || "Shared project").slice(0, 120),
    scene: typeof data.scene === "string" ? data.scene : null,
    activeFile: typeof data.activeFile === "string" ? safeSharedPath(data.activeFile) : null,
    files,
    omitted: Array.isArray(data.omitted) ? data.omitted.map(String).slice(0, 200) : [],
    plugins: normalizeSharedPlugins(data.plugins),
  };
}

export async function decodeSharePayload(encoded) {
  const json = await pipe(fromBase64Url(encoded), new DecompressionStream("deflate-raw"));
  return normalizePayload(JSON.parse(new TextDecoder().decode(json)));
}

/** Fetch a GitHub Gist by ID and turn it into a normalized DataCut share payload. */
export async function fetchGistPayload(gistId) {
  const id = parseGistId(gistId);
  if (!id) throw new Error("Invalid GitHub Gist ID.");
  const resp = await fetch(`https://api.github.com/gists/${id}`, {
    headers: { Accept: "application/vnd.github+json" },
  });
  if (!resp.ok) {
    throw new Error(resp.status === 404 ? "GitHub Gist not found (or private)." : `GitHub API returned ${resp.status}.`);
  }
  const gist = await resp.json();
  const gistFiles = gist?.files || {};

  // Prefer the full manifest when present (preserves subdirectories, scene, activeFile)
  if (gistFiles[GIST_MANIFEST]) {
    let raw = gistFiles[GIST_MANIFEST].content || "";
    if (gistFiles[GIST_MANIFEST].truncated && gistFiles[GIST_MANIFEST].raw_url) {
      const r = await fetch(gistFiles[GIST_MANIFEST].raw_url);
      if (r.ok) raw = await r.text();
    }
    return normalizePayload(JSON.parse(raw));
  }

  // Otherwise load every file in the Gist directly (works with any plain Gist!)
  const files = {};
  for (const [fname, entry] of Object.entries(gistFiles)) {
    if (!entry) continue;
    let content = entry.content ?? "";
    if (entry.truncated && entry.raw_url) {
      const r = await fetch(entry.raw_url);
      if (r.ok) content = await r.text();
    }
    const clean = safeSharedPath(fname);
    if (clean) files[clean] = String(content);
  }
  const pyFiles = Object.keys(files).filter(f => f.endsWith(".py"));
  return normalizePayload({
    v: FORMAT,
    name: gist.description || "Shared Gist",
    activeFile: pyFiles[0] || Object.keys(files)[0] || null,
    files,
  });
}

/** Create a secret GitHub Gist holding the project and return its short `#gist=<id>` URL. */
export async function createGistShare(payload, token) {
  const cleanToken = String(token || "").trim();
  if (!cleanToken) throw new Error("Paste a GitHub personal access token (with the 'gist' scope).");
  const gistFiles = {
    [GIST_MANIFEST]: { content: JSON.stringify(payload, null, 2) },
  };
  // Also include the main Python file directly so the Gist is readable on github.com
  const mainPath = payload.activeFile && payload.files[payload.activeFile]
    ? payload.activeFile
    : Object.keys(payload.files).find(p => p.endsWith(".py"));
  if (mainPath && payload.files[mainPath]) {
    const baseName = mainPath.split("/").pop() || "main.py";
    if (baseName !== GIST_MANIFEST) {
      gistFiles[baseName] = { content: payload.files[mainPath] };
    }
  }
  const resp = await fetch("https://api.github.com/gists", {
    method: "POST",
    headers: {
      Accept: "application/vnd.github+json",
      Authorization: `Bearer ${cleanToken}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      description: `DataCut project: ${payload.name || "Untitled"}`,
      public: false,
      files: gistFiles,
    }),
  });
  if (!resp.ok) {
    let detail = "";
    try { detail = (await resp.json())?.message || ""; } catch (_) {}
    throw new Error(detail ? `GitHub: ${detail}` : `GitHub API returned ${resp.status}.`);
  }
  const data = await resp.json();
  const url = new URL(window.location.href);
  url.hash = GIST_PREFIX + data.id;
  return { id: data.id, link: url.toString(), gistUrl: data.html_url };
}

/** The `#p=...` part of `hash`, or null */
export function sharedFragment(hash) {
  const h = String(hash || "").replace(/^#/, "");
  return h.startsWith(SHARE_PREFIX) ? h.slice(SHARE_PREFIX.length) : null;
}

/** The `#gist=...` ID from `hash`, or null */
export function sharedGistFragment(hash) {
  const h = String(hash || "").replace(/^#/, "");
  return h.startsWith(GIST_PREFIX) ? parseGistId(h.slice(GIST_PREFIX.length)) : null;
}

injectStyle("share-link-style", `
.share-link-row { display: flex; gap: 8px; margin: 8px 0 6px; align-items: center; }
.share-link-row input {
  flex: 1; min-width: 0; padding: 6px 8px; border-radius: 6px;
  border: 1px solid var(--line-strong); background: #0b1018; color: var(--text);
  font: 12px ui-monospace, monospace;
}
.share-options-row {
  display: flex; align-items: center; justify-content: space-between; gap: 10px;
  flex-wrap: wrap; margin: 4px 0 6px; font-size: 12px; color: var(--muted);
}
.share-options-row label { display: inline-flex; align-items: center; gap: 6px; cursor: pointer; color: var(--text); }
.share-badge {
  display: inline-flex; align-items: center; padding: 2px 8px; border-radius: 999px;
  font-size: 11px; font-weight: 600;
}
.share-badge.ok { background: rgba(52, 211, 153, 0.14); color: var(--emerald, #34d399); }
.share-badge.warn { background: rgba(251, 191, 36, 0.14); color: #fbbf24; }
.share-divider { border: 0; border-top: 1px solid var(--line); margin: 12px 0; }
.share-section-title { font-size: 12.5px; font-weight: 600; color: #f8fafc; margin: 0 0 4px; }
.share-gist-status { font-size: 12px; margin: 4px 0 0; min-height: 16px; }
.share-gist-status.ok { color: var(--emerald, #34d399); }
.share-gist-status.err { color: var(--danger, #f87171); }
.share-omitted { margin: 4px 0 0; padding-left: 18px; color: var(--muted); font-size: 12px; }
`);

async function copyText(text) {
  return await Promise.race([
    (async () => { await navigator.clipboard.writeText(text); return true; })().catch(() => false),
    new Promise(resolve => setTimeout(() => resolve(false), 1500)),
  ]).catch(() => false);
}

/**
 * Wires sharing to the editor.
 *   getShareSource   async () => { name, scene, activeFile, files: { path: text }, binaryPaths }
 *   openShared       async (payload) => opens it as a new project (the current one kept)
 *   exportZip        optional () => triggers a .zip download of the active project
 *   isReady          () => whether the projects have loaded, so one can be opened
 *   buttons          elements that share the project when clicked
 */
export function createShareLink({ getShareSource, openShared, exportZip = null, isReady = () => true, buttons = [], setStatus = () => {}, showToast = () => {} }) {
  let banner = null;

  async function makeLink({ activeOnly = false } = {}) {
    const source = await getShareSource();
    const payload = buildSharePayload({ ...source, activeOnly });
    const encoded = await encodeSharePayload(payload);
    const url = new URL(window.location.href);
    url.hash = SHARE_PREFIX + encoded;
    return { link: url.toString(), payload, source };
  }

  async function share() {
    let source;
    try {
      source = await getShareSource();
    } catch (error) {
      console.error("[share]", error);
      setStatus("Could not make a share link: " + (error?.message || error));
      return;
    }

    const fileKeys = Object.keys(source.files || {});
    let activeOnly = false;
    let currentLink = "";
    let currentPayload = null;

    const input = el("input", { readOnly: true, value: "", "aria-label": "Share link" });
    input.addEventListener("focus", () => input.select());
    const copyBtn = el("button", { type: "button", text: "Copy" });
    copyBtn.addEventListener("click", async () => {
      input.select();
      if (await copyText(currentLink)) {
        copyBtn.textContent = "Copied";
        showToast("Share link copied to the clipboard.");
      } else {
        document.execCommand?.("copy");
      }
    });

    const badge = el("span", { class: "share-badge ok" });
    const noteEl = el("p", { class: "dc-note" });
    const warnEl = el("p", { class: "dc-warning", style: "display:none" });
    const omittedWrap = el("div");

    const activeCheck = el("input", { type: "checkbox" });
    const activeLabel = el("label", {}, activeCheck, `Current file only (${source.activeFile || fileKeys[0] || "main.py"})`);

    async function refreshDirectLink(autoCopy = false) {
      currentPayload = buildSharePayload({ ...source, activeOnly });
      const encoded = await encodeSharePayload(currentPayload);
      const url = new URL(window.location.href);
      url.hash = SHARE_PREFIX + encoded;
      currentLink = url.toString();
      input.value = currentLink;

      const fileCount = Object.keys(currentPayload.files).length;
      const chars = currentLink.length;
      const fitsDiscord = chars <= DISCORD_LIMIT_CHARS;
      badge.className = "share-badge " + (fitsDiscord ? "ok" : "warn");
      badge.textContent = fitsDiscord
        ? `Discord-friendly (${chars.toLocaleString()} / ${DISCORD_LIMIT_CHARS.toLocaleString()} chars)`
        : `${chars.toLocaleString()} chars (over Discord's 2,000 limit)`;

      noteEl.textContent = `${fileCount} file${fileCount === 1 ? "" : "s"}${currentPayload.scene ? `, scene ${currentPayload.scene}` : ""}. Compressed in the URL fragment (#p=...) — nothing is uploaded.`;

      if (chars > LONG_LINK_CHARS) {
        warnEl.style.display = "";
        warnEl.textContent = `This link is very long (over ${LONG_LINK_CHARS.toLocaleString()} chars). Use a short GitHub Gist link below or export as .zip for Discord.`;
      } else if (!fitsDiscord) {
        warnEl.style.display = "";
        warnEl.textContent = "Too long for a single Discord message (2,000-char limit). Try “Current file only”, create a ~55-char GitHub Gist link below, or export as .zip.";
      } else {
        warnEl.style.display = "none";
      }

      omittedWrap.replaceChildren();
      if (currentPayload.omitted?.length) {
        const list = el("ul", { class: "share-omitted" });
        for (const path of currentPayload.omitted.slice(0, 8)) list.append(el("li", { text: path }));
        if (currentPayload.omitted.length > 8) list.append(el("li", { text: `… and ${currentPayload.omitted.length - 8} more` }));
        omittedWrap.append(el("p", { class: "dc-note", text: "Not in this direct link:" }), list);
      }

      if (autoCopy) {
        const copied = await copyText(currentLink);
        copyBtn.textContent = copied ? "Copied" : "Copy";
        if (copied) showToast("Share link copied to the clipboard.");
      } else {
        copyBtn.textContent = "Copy";
      }
    }

    activeCheck.addEventListener("change", () => {
      activeOnly = activeCheck.checked;
      refreshDirectLink(false);
    });

    // --- Short link for Discord via GitHub Gist (#gist=<id>) ---
    let savedToken = "";
    try { savedToken = localStorage.getItem(GIST_TOKEN_KEY) || ""; } catch (_) {}

    const gistStatus = el("p", { class: "share-gist-status" });
    const gistResultRow = el("div", { class: "share-link-row", style: "display:none" });
    const gistLinkInput = el("input", { readOnly: true, "aria-label": "Short Gist link" });
    gistLinkInput.addEventListener("focus", () => gistLinkInput.select());
    const gistCopyBtn = el("button", { type: "button", text: "Copy" });
    gistCopyBtn.addEventListener("click", async () => {
      gistLinkInput.select();
      if (await copyText(gistLinkInput.value)) {
        gistCopyBtn.textContent = "Copied";
        showToast("Short link copied to the clipboard.");
      }
    });
    gistResultRow.append(gistLinkInput, gistCopyBtn);

    const tokenInput = el("input", {
      type: "password",
      value: savedToken,
      placeholder: "GitHub token (gist scope, saved locally)",
      "aria-label": "GitHub personal access token",
    });
    const createGistBtn = el("button", { type: "button", class: "primary", text: "Create short Gist link" });
    const forgetBtn = el("button", { type: "button", text: "Forget", style: savedToken ? "" : "display:none" });
    forgetBtn.addEventListener("click", () => {
      try { localStorage.removeItem(GIST_TOKEN_KEY); } catch (_) {}
      tokenInput.value = "";
      forgetBtn.style.display = "none";
      gistStatus.className = "share-gist-status";
      gistStatus.textContent = "Token removed from this browser.";
    });

    createGistBtn.addEventListener("click", async () => {
      const tok = tokenInput.value.trim();
      if (!tok) {
        gistStatus.className = "share-gist-status err";
        gistStatus.textContent = "Paste a GitHub token with the 'gist' scope (github.com/settings/tokens), or paste a Gist URL below.";
        tokenInput.focus();
        return;
      }
      createGistBtn.disabled = true;
      gistStatus.className = "share-gist-status";
      gistStatus.textContent = "Creating secret Gist…";
      try {
        try { localStorage.setItem(GIST_TOKEN_KEY, tok); forgetBtn.style.display = ""; } catch (_) {}
        const fullPayload = buildSharePayload({ ...source, activeOnly });
        const { link } = await createGistShare(fullPayload, tok);
        gistLinkInput.value = link;
        gistResultRow.style.display = "";
        const ok = await copyText(link);
        gistCopyBtn.textContent = ok ? "Copied" : "Copy";
        gistStatus.className = "share-gist-status ok";
        gistStatus.textContent = `Short link ready (${link.length} chars — fits anywhere, including Discord).`;
        if (ok) showToast("Short Gist link copied to the clipboard.");
      } catch (err) {
        gistStatus.className = "share-gist-status err";
        gistStatus.textContent = err?.message || String(err);
      } finally {
        createGistBtn.disabled = false;
      }
    });

    // No-token path: paste any GitHub Gist URL/ID to turn it into #gist=<id>
    const pasteGistInput = el("input", {
      type: "text",
      placeholder: "Or paste any GitHub Gist URL / ID…",
      "aria-label": "GitHub Gist URL or ID",
    });
    const convertGistBtn = el("button", { type: "button", text: "Make short link" });
    convertGistBtn.addEventListener("click", async () => {
      const id = parseGistId(pasteGistInput.value);
      if (!id) {
        gistStatus.className = "share-gist-status err";
        gistStatus.textContent = "Could not find a Gist ID in that text.";
        return;
      }
      const url = new URL(window.location.href);
      url.hash = GIST_PREFIX + id;
      const shortLink = url.toString();
      gistLinkInput.value = shortLink;
      gistResultRow.style.display = "";
      const ok = await copyText(shortLink);
      gistCopyBtn.textContent = ok ? "Copied" : "Copy";
      gistStatus.className = "share-gist-status ok";
      gistStatus.textContent = `Short link ready (${shortLink.length} chars).`;
      if (ok) showToast("Short Gist link copied to the clipboard.");
    });

    await refreshDirectLink(false);

    const optionsRow = el("div", { class: "share-options-row" },
      fileKeys.length > 1 ? activeLabel : el("span"),
      badge,
    );

    const body = [
      el("p", { class: "share-section-title", text: "Direct link (no account needed)" }),
      optionsRow,
      el("div", { class: "share-link-row" }, input, copyBtn),
      noteEl,
      warnEl,
      omittedWrap,
      el("hr", { class: "share-divider" }),
      el("p", { class: "share-section-title", text: "Short link for Discord (~55 chars via GitHub Gist)" }),
      el("div", { class: "share-link-row" }, tokenInput, createGistBtn, forgetBtn),
      el("div", { class: "share-link-row" }, pasteGistInput, convertGistBtn),
      gistResultRow,
      gistStatus,
    ];

    const actions = [];
    if (exportZip) {
      actions.push({
        label: "Export .zip",
        onClick: () => {
          exportZip();
          return false;
        },
      });
    }
    actions.push({ label: "Done", primary: true });
    openDialog({ title: "Share project", body, actions });
  }

  for (const btn of buttons) btn?.addEventListener("click", () => share());

  async function waitUntilReady() {
    for (let i = 0; i < 600 && !isReady(); i++) await new Promise(r => setTimeout(r, 100));
    if (!isReady()) throw new Error("The editor is still loading; try again in a moment.");
  }

  function clearFragment() {
    if (sharedFragment(window.location.hash) === null && sharedGistFragment(window.location.hash) === null) return;
    const url = new URL(window.location.href);
    url.hash = "";
    history.replaceState(history.state, "", url.toString().replace(/#$/, ""));
  }

  async function offerFromLocation() {
    const encoded = sharedFragment(window.location.hash);
    const gistId = encoded ? null : sharedGistFragment(window.location.hash);
    if (!encoded && !gistId) return;
    banner?.close();
    let payload;
    try {
      payload = gistId ? await fetchGistPayload(gistId) : await decodeSharePayload(encoded);
    } catch (error) {
      console.warn("[share] could not read the link", error);
      banner = showBanner({
        content: el("span", { text: "This page's link holds a shared project that could not be read: " + (error?.message || error) }),
        actions: [{ label: "Dismiss", onClick: clearFragment }],
      });
      return;
    }
    const count = Object.keys(payload.files).length;
    const content = el("span", {},
      "Shared project ", el("strong", { text: `“${payload.name || "Shared project"}”` }),
      ` (${count} file${count === 1 ? "" : "s"}${payload.scene ? `, scene ${payload.scene}` : ""}). Open it as a new project? Your current project stays as it is, with a snapshot in its History.`);
    banner = showBanner({
      content,
      actions: [
        {
          label: "Open as new project",
          primary: true,
          onClick: async () => {
            try {
              await waitUntilReady();
              await openShared(payload);
              clearFragment();
              showToast(`Opened the shared project “${payload.name}”.`);
            } catch (error) {
              console.error("[share]", error);
              setStatus("Could not open the shared project: " + (error?.message || error));
              return false;
            }
          },
        },
        { label: "Dismiss", onClick: clearFragment },
      ],
    });
  }

  window.addEventListener("hashchange", () => { offerFromLocation(); });
  offerFromLocation();
  return { share, makeLink, offerFromLocation };
}
