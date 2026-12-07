// The editor's changelog: DataCut's releases, from docs/changelog.json (written from the
// repository's GitHub releases by editor/scripts/generate_changelog.py on every deployment).
//
// When the editor opens on a DataCut newer than the one this browser last saw, the releases
// since then are shown at once; the "What's new" button shows them all at any time, and wears
// a dot while there is something not yet seen. A first visit shows nothing (the Quickstart is
// what greets a new visitor) and only notes the version, so that the next release is news.

const SEEN_KEY = "datacut-editor:changelog-seen:v1";

/** "0.10.2" > "0.9.9": versions compared number by number; a pre-release comes before its release */
export function compareVersions(a, b) {
  const parse = v => {
    const [main, pre = ""] = String(v || "").replace(/^v/i, "").split("-", 2);
    return { nums: main.split(".").map(n => parseInt(n, 10) || 0), pre };
  };
  const x = parse(a), y = parse(b);
  for (let i = 0; i < Math.max(x.nums.length, y.nums.length); i++) {
    const d = (x.nums[i] || 0) - (y.nums[i] || 0);
    if (d) return Math.sign(d);
  }
  if (x.pre === y.pre) return 0;
  if (!x.pre) return 1;
  if (!y.pre) return -1;
  return x.pre < y.pre ? -1 : 1;
}

/** The releases newer than `seen`, newest first; with nothing seen, none */
export function unseenReleases(releases, seen) {
  if (!seen) return [];
  return releases.filter(r => compareVersions(r.version, seen) > 0);
}

function readSeen() {
  try { return localStorage.getItem(SEEN_KEY); } catch (_) { return null; }
}

function writeSeen(version) {
  try { localStorage.setItem(SEEN_KEY, version); } catch (_) {}
}

function formatDate(iso) {
  if (!iso) return "";
  const date = new Date(`${iso}T00:00:00Z`);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleDateString(undefined, { year: "numeric", month: "long", day: "numeric", timeZone: "UTC" });
}

/**
 * Wires the changelog to the editor.
 *   button        the "What's new" button
 *   modal         the #changelog-modal backdrop, with #changelog-list, #changelog-close,
 *                 #changelog-done and #changelog-all inside
 *   isFirstVisit  () => whether this browser has never opened the editor before
 *   canShowNow    () => whether nothing else holds the screen, so news may open by itself
 */
export function createChangelog({ button, modal, isFirstVisit = () => false, canShowNow = () => true, url = "./docs/changelog.json" }) {
  const list = modal.querySelector("#changelog-list");
  const allLink = modal.querySelector("#changelog-all");
  let releases = [];
  let loaded = null;

  function latest() {
    return releases.length ? releases[0].version : null;
  }

  function markSeen() {
    const version = latest();
    if (version) writeSeen(version);
    button.classList.remove("has-news");
    button.title = "What's new in DataCut";
  }

  function render(shown, fresh) {
    list.replaceChildren();
    if (!shown.length) {
      const empty = document.createElement("p");
      empty.className = "changelog-empty";
      empty.textContent = releases.length ? "No releases to show." : "The changelog could not be loaded.";
      list.append(empty);
      return;
    }
    const freshVersions = new Set(fresh.map(r => r.version));
    for (const release of shown) {
      const article = document.createElement("article");
      article.className = "changelog-release";

      const head = document.createElement("header");
      const title = document.createElement("h2");
      title.textContent = release.title || `DataCut ${release.version}`;
      head.append(title);
      if (freshVersions.has(release.version)) {
        const badge = document.createElement("span");
        badge.className = "changelog-badge";
        badge.textContent = "New";
        head.append(badge);
      }
      if (release.prerelease) {
        const badge = document.createElement("span");
        badge.className = "changelog-badge pre";
        badge.textContent = "Pre-release";
        head.append(badge);
      }
      const meta = document.createElement("span");
      meta.className = "changelog-meta";
      meta.textContent = formatDate(release.date);
      if (release.url) {
        const link = document.createElement("a");
        link.href = release.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = "View on GitHub";
        meta.append(link);
      }
      head.append(meta);

      // Notes made by generate_changelog.py, which escapes everything but the Markdown it
      // turns into HTML itself
      const notes = document.createElement("div");
      notes.className = "changelog-notes";
      notes.innerHTML = release.html || "";

      article.append(head, notes);
      list.append(article);
    }
    list.scrollTop = 0;
  }

  function open({ onlyNew = false } = {}) {
    const fresh = unseenReleases(releases, readSeen());
    const shown = onlyNew && fresh.length ? fresh : releases;
    render(shown, fresh);
    modal.classList.add("open");
    window.addEventListener("keydown", onKey, true);
    requestAnimationFrame(() => modal.querySelector("#changelog-done")?.focus());
  }

  function close() {
    if (!modal.classList.contains("open")) return;
    modal.classList.remove("open");
    window.removeEventListener("keydown", onKey, true);
    markSeen();
  }

  function onKey(ev) {
    if (ev.key === "Escape") {
      ev.preventDefault();
      ev.stopPropagation();
      close();
    }
  }

  modal.querySelector("#changelog-close")?.addEventListener("click", close);
  modal.querySelector("#changelog-done")?.addEventListener("click", close);
  modal.addEventListener("click", ev => { if (ev.target === modal) close(); });
  button.addEventListener("click", async () => {
    await loaded;
    open();
  });

  async function load() {
    try {
      const response = await fetch(url, { cache: "no-cache" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      releases = Array.isArray(data.releases) ? data.releases.filter(r => r && r.version) : [];
      releases.sort((a, b) => compareVersions(b.version, a.version));
    } catch (err) {
      console.warn("[changelog] could not load", url, err);
      releases = [];
    }
    if (allLink && releases[0]?.url) {
      allLink.href = releases[0].url.replace(/\/tag\/[^/]+$/, "");
    }
    const version = latest();
    if (!version) return;

    const seen = readSeen();
    if (!seen) {
      if (isFirstVisit()) {
        // Someone new: the Quickstart greets them; this release is not news to them
        writeSeen(version);
        return;
      }
      // Someone who used the editor before the changelog existed: the latest release is news
      writeSeen(releases.length > 1 ? releases[1].version : "0.0.0");
    }
    if (unseenReleases(releases, readSeen()).length) {
      button.classList.add("has-news");
      button.title = `What's new in DataCut ${version}`;
      if (canShowNow()) open({ onlyNew: true });
    }
  }

  loaded = load();
  return { open, close, loaded: () => loaded, releases: () => releases };
}
