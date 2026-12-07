// A small non-blocking dialog and banner for the editor's own modules (share links,
// templates, brand kit), styled like #ui-modal, and a helper to add a module's CSS once.

export function injectStyle(id, css) {
  if (document.getElementById(id)) return;
  const style = document.createElement("style");
  style.id = id;
  style.textContent = css;
  document.head.append(style);
}

injectStyle("editor-dialog-style", `
.dc-dialog-backdrop {
  position: fixed; inset: 0; z-index: 9000;
  display: flex; align-items: center; justify-content: center;
  padding: 24px; background: rgba(3, 6, 12, 0.62);
}
.dc-dialog {
  width: min(560px, 100%); max-height: calc(100vh - 48px);
  display: flex; flex-direction: column;
  border-radius: var(--radius-lg, 12px); border: 1px solid var(--line-strong, #334);
  background: linear-gradient(180deg, #161d2c 0%, #101622 100%);
  box-shadow: var(--shadow-lg); color: var(--text, #eef2f9); overflow: hidden;
}
.dc-dialog-header {
  display: flex; align-items: center; gap: 8px;
  padding: 14px 16px 10px; font-size: 15px; font-weight: 650;
}
.dc-dialog-header > span { flex: 1; }
.dc-dialog-body { padding: 0 16px 12px; overflow: auto; font-size: 13px; line-height: 1.55; color: var(--text); }
.dc-dialog-body p { margin: 6px 0; }
.dc-dialog-footer {
  display: flex; justify-content: flex-end; gap: 8px; padding: 12px 16px;
  border-top: 1px solid var(--line, #223);
}
.dc-note { color: var(--muted, #8494ae); font-size: 12px; }
.dc-warning { color: #fbbf24; font-size: 12.5px; }
.dc-banner {
  position: fixed; top: 58px; left: 50%; transform: translateX(-50%); z-index: 8500;
  display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
  max-width: min(760px, calc(100vw - 24px));
  padding: 10px 12px 10px 16px; border-radius: var(--radius, 8px);
  border: 1px solid rgba(82, 139, 255, 0.45);
  background: #111a2c; box-shadow: var(--shadow-lg); font-size: 13px; color: var(--text);
}
.dc-banner-text { flex: 1 1 260px; }
.dc-banner-text strong { color: #fff; }
`);

function button(label, { primary = false, onClick } = {}) {
  const b = document.createElement("button");
  b.type = "button";
  b.textContent = label;
  if (primary) b.className = "primary";
  if (onClick) b.addEventListener("click", onClick);
  return b;
}

/**
 * Opens a dialog. `body` is a node (or nodes); `actions` [{ label, primary, onClick }] where
 * onClick may return false to keep it open. Esc and the backdrop close it. Gives back { close }.
 */
export function openDialog({ title, body, actions = [{ label: "Close" }], onClose, width }) {
  const backdrop = document.createElement("div");
  backdrop.className = "dc-dialog-backdrop";
  backdrop.setAttribute("role", "dialog");
  backdrop.setAttribute("aria-modal", "true");
  const card = document.createElement("div");
  card.className = "dc-dialog";
  if (width) card.style.width = `min(${width}px, 100%)`;
  const header = document.createElement("div");
  header.className = "dc-dialog-header";
  const titleEl = document.createElement("span");
  titleEl.textContent = title;
  const closeBtn = button("×", { onClick: () => close() });
  closeBtn.className = "icon-only ghost";
  closeBtn.title = "Close";
  header.append(titleEl, closeBtn);
  const bodyEl = document.createElement("div");
  bodyEl.className = "dc-dialog-body";
  for (const node of [].concat(body || [])) bodyEl.append(node);
  const footer = document.createElement("div");
  footer.className = "dc-dialog-footer";
  for (const action of actions) {
    footer.append(button(action.label, {
      primary: action.primary,
      onClick: async () => {
        const keep = action.onClick ? await action.onClick() : undefined;
        if (keep !== false) close();
      },
    }));
  }
  card.append(header, bodyEl, footer);
  backdrop.append(card);
  backdrop.addEventListener("click", ev => { if (ev.target === backdrop) close(); });
  function onKey(ev) {
    if (ev.key === "Escape") { ev.preventDefault(); ev.stopPropagation(); close(); }
  }
  window.addEventListener("keydown", onKey, true);
  document.body.append(backdrop);
  let closed = false;
  function close() {
    if (closed) return;
    closed = true;
    window.removeEventListener("keydown", onKey, true);
    backdrop.remove();
    onClose?.();
  }
  requestAnimationFrame(() => (footer.querySelector(".primary") || closeBtn).focus());
  return { close, element: card, body: bodyEl };
}

/** A banner at the top of the page with a message node and actions; gives back { close } */
export function showBanner({ content, actions = [] }) {
  const banner = document.createElement("div");
  banner.className = "dc-banner";
  banner.setAttribute("role", "status");
  const text = document.createElement("div");
  text.className = "dc-banner-text";
  text.append(content);
  banner.append(text);
  for (const action of actions) {
    banner.append(button(action.label, {
      primary: action.primary,
      onClick: async () => {
        const keep = action.onClick ? await action.onClick() : undefined;
        if (keep !== false) close();
      },
    }));
  }
  document.body.append(banner);
  function close() { banner.remove(); }
  return { close, element: banner };
}

/** An element with text and children */
export function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k in node) node[k] = v;
    else node.setAttribute(k, v);
  }
  for (const child of children) if (child != null) node.append(child);
  return node;
}
