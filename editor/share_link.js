// Sharing a project by link: the project's code (its text files, small ones only) and the
// scene picked, as JSON compressed with deflate-raw and written in base64url into the URL's
// fragment, `#p=...`. A fragment never leaves the browser: nothing is sent to any server.
//
// Opening a page with such a fragment shows a banner offering to open it as a new project;
// before that, the project open now gets a snapshot in its version history.

import { openDialog, showBanner, el, injectStyle } from "./editor_dialog.js";

export const SHARE_PREFIX = "p=";
// Above this, some chat apps, browsers and servers cut or refuse a link
export const LONG_LINK_CHARS = 8000;
// A text file larger than this, or what passes this in all, is left out of the link
const MAX_FILE_CHARS = 64 * 1024;
const MAX_TOTAL_CHARS = 256 * 1024;
const FORMAT = 1;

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

/**
 * What a link carries: { v, name, scene, activeFile, files: { path: text }, omitted: [path] }.
 * `files` are all the project's text files, `binaryPaths` its other files (only named).
 */
export function buildSharePayload({ name, scene, activeFile, files, binaryPaths = [] }) {
  const kept = {};
  const omitted = [...binaryPaths];
  let total = 0;
  // Python first, so that what matters most fits
  const paths = Object.keys(files).sort((a, b) => (b.endsWith(".py") - a.endsWith(".py")) || a.localeCompare(b));
  for (const path of paths) {
    const text = String(files[path] ?? "");
    if (text.length > MAX_FILE_CHARS || total + text.length > MAX_TOTAL_CHARS) {
      omitted.push(path);
      continue;
    }
    kept[path] = text;
    total += text.length;
  }
  return { v: FORMAT, name: String(name || ""), scene: scene || null, activeFile: activeFile || null, files: kept, omitted: omitted.sort() };
}

export async function encodeSharePayload(payload) {
  const json = new TextEncoder().encode(JSON.stringify(payload));
  return toBase64Url(await pipe(json, new CompressionStream("deflate-raw")));
}

export async function decodeSharePayload(encoded) {
  const json = await pipe(fromBase64Url(encoded), new DecompressionStream("deflate-raw"));
  const data = JSON.parse(new TextDecoder().decode(json));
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
  };
}

/** The `#p=...` part of `hash`, or null */
export function sharedFragment(hash) {
  const h = String(hash || "").replace(/^#/, "");
  return h.startsWith(SHARE_PREFIX) ? h.slice(SHARE_PREFIX.length) : null;
}

injectStyle("share-link-style", `
.share-link-row { display: flex; gap: 8px; margin: 10px 0 6px; }
.share-link-row input {
  flex: 1; min-width: 0; padding: 6px 8px; border-radius: 6px;
  border: 1px solid var(--line-strong); background: #0b1018; color: var(--text);
  font: 12px ui-monospace, monospace;
}
.share-omitted { margin: 4px 0 0; padding-left: 18px; color: var(--muted); font-size: 12px; }
`);

/**
 * Wires sharing to the editor.
 *   getShareSource   async () => { name, scene, activeFile, files: { path: text }, binaryPaths }
 *   openShared       async (payload) => opens it as a new project (the current one kept)
 *   isReady          () => whether the projects have loaded, so one can be opened
 *   buttons          elements that share the project when clicked
 */
export function createShareLink({ getShareSource, openShared, isReady = () => true, buttons = [], setStatus = () => {}, showToast = () => {} }) {
  let banner = null;

  async function makeLink() {
    const payload = buildSharePayload(await getShareSource());
    const encoded = await encodeSharePayload(payload);
    const url = new URL(window.location.href);
    url.hash = SHARE_PREFIX + encoded;
    return { link: url.toString(), payload };
  }

  async function share() {
    let result;
    try {
      result = await makeLink();
    } catch (error) {
      console.error("[share]", error);
      setStatus("Could not make a share link: " + (error?.message || error));
      return;
    }
    const { link, payload } = result;
    // The clipboard may wait on a permission, or never answer when the page lacks focus
    const copied = await Promise.race([
      (async () => { await navigator.clipboard.writeText(link); return true; })().catch(() => false),
      new Promise(resolve => setTimeout(() => resolve(false), 1500)),
    ]).catch(() => false);
    const fileCount = Object.keys(payload.files).length;
    const input = el("input", { readOnly: true, value: link, "aria-label": "Share link" });
    input.addEventListener("focus", () => input.select());
    const copyBtn = el("button", { type: "button", text: copied ? "Copied" : "Copy" });
    copyBtn.addEventListener("click", async () => {
      input.select();
      try { await navigator.clipboard.writeText(link); copyBtn.textContent = "Copied"; } catch (_) { document.execCommand?.("copy"); }
    });
    const body = [
      el("p", { text: copied ? "The link is copied to the clipboard." : "Copy the link below." }),
      el("div", { class: "share-link-row" }, input, copyBtn),
      el("p", { class: "dc-note", text: `${fileCount} file${fileCount === 1 ? "" : "s"}${payload.scene ? `, scene ${payload.scene}` : ""}, ${link.length.toLocaleString()} characters. The project travels inside the link itself (after #), compressed; it is not uploaded anywhere.` }),
    ];
    if (link.length > LONG_LINK_CHARS) {
      body.push(el("p", { class: "dc-warning", text: `This link is long (over ${LONG_LINK_CHARS.toLocaleString()} characters): some apps and sites cut long links. To share a big project, export it as a .zip instead.` }));
    }
    if (payload.omitted.length) {
      const list = el("ul", { class: "share-omitted" });
      for (const path of payload.omitted.slice(0, 12)) list.append(el("li", { text: path }));
      if (payload.omitted.length > 12) list.append(el("li", { text: `… and ${payload.omitted.length - 12} more` }));
      body.push(el("p", { class: "dc-note", text: "Not in the link (assets and large files; share them separately or export a .zip):" }), list);
    }
    openDialog({ title: "Share project", body, actions: [{ label: "Done", primary: true }] });
    if (copied) showToast("Share link copied to the clipboard.");
  }

  for (const btn of buttons) btn?.addEventListener("click", () => share());

  async function waitUntilReady() {
    for (let i = 0; i < 600 && !isReady(); i++) await new Promise(r => setTimeout(r, 100));
    if (!isReady()) throw new Error("The editor is still loading; try again in a moment.");
  }

  function clearFragment() {
    if (sharedFragment(window.location.hash) === null) return;
    const url = new URL(window.location.href);
    url.hash = "";
    history.replaceState(history.state, "", url.toString().replace(/#$/, ""));
  }

  async function offerFromLocation() {
    const encoded = sharedFragment(window.location.hash);
    if (!encoded) return;
    banner?.close();
    let payload;
    try {
      payload = await decodeSharePayload(encoded);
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
