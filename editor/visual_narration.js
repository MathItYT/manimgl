// Narration in Visual Mode: the timeline's Narration track (each voice's words where they are
// said), chapter flags on the ruler, and the Narration panel: record, transcribe and correct
// voices, sync steps to words, chapters, subtitles and captions. Everything is written as code
// through the visual editor's operations (datacut/utils/visual_editor.py), as the rest of
// Visual Mode is.

import { phraseOccurrence } from "./transcript_editor.js";

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

const STYLE = `
.vs-track-row.vs-narration-row .vs-track-lane { background: rgba(250, 204, 21, 0.035); }
.vs-voice-clip { position: absolute; top: 4px; height: 34px; border-radius: 6px; border: 1px solid rgba(253, 224, 71, 0.55); background: rgba(161, 98, 7, 0.22); overflow: hidden; }
.vs-voice-clip.no-words { display: flex; align-items: center; gap: 6px; padding: 0 8px; font-size: 10.5px; color: #fde68a; }
.vs-voice-clip .vs-voice-name { position: absolute; left: 4px; top: 1px; font-size: 9px; color: #fde68a; opacity: .75; pointer-events: none; white-space: nowrap; }
.vs-word { position: absolute; top: 13px; height: 18px; border-radius: 3px; background: rgba(253, 224, 71, 0.2); border: 1px solid rgba(253, 224, 71, 0.45); font-size: 10px; line-height: 16px; color: #fef3c7; padding: 0 2px; overflow: hidden; white-space: nowrap; cursor: pointer; box-sizing: border-box; }
.vs-word:hover { background: rgba(253, 224, 71, 0.5); color: #111; }
.vs-word.synced { background: rgba(52, 211, 153, 0.45); border-color: #34d399; }
.vs-narration-hint { position: absolute; right: 8px; top: 2px; font-size: 10px; color: var(--muted, #8494ae); pointer-events: none; }
.vs-chapter-flag { position: absolute; top: 0; bottom: 0; width: 0; border-left: 2px solid #f472b6; z-index: 4; }
.vs-chapter-flag span { position: absolute; left: 2px; top: 0; font-size: 9.5px; line-height: 13px; padding: 0 4px; border-radius: 0 3px 3px 0; background: #f472b6; color: #1f0a16; white-space: nowrap; cursor: pointer; max-width: 160px; overflow: hidden; text-overflow: ellipsis; }
.vs-clip-word_sync { background: rgba(16, 185, 129, 0.55); border-color: #34d399; }
.vs-clip-chapter { background: rgba(244, 114, 182, 0.55); border-color: #f472b6; }
.vs-clip-subtitles, .vs-clip-caption { background: rgba(14, 116, 144, 0.65); border-color: #67e8f9; }
.vs-clip-word_sync.unresolved { background: rgba(120, 53, 15, 0.6); border-style: dashed; }
#vs-narration-panel { position: fixed; width: 380px; overflow: auto; z-index: 60; background: var(--panel, #0f141f); border: 1px solid var(--line-strong, #334); border-radius: 10px; box-shadow: 0 18px 50px rgba(0,0,0,.55); padding: 10px 12px; font-size: 12px; color: var(--text, #eef2f9); }
#vs-narration-panel h4 { margin: 10px 0 6px; font-size: 10.5px; letter-spacing: .06em; text-transform: uppercase; color: var(--muted, #8494ae); display: flex; align-items: center; gap: 6px; }
#vs-narration-panel h4:first-child { margin-top: 0; }
#vs-narration-panel .vn-row { display: flex; align-items: center; gap: 6px; margin: 4px 0; flex-wrap: wrap; }
#vs-narration-panel .vn-item { display: flex; align-items: center; gap: 6px; padding: 5px 6px; border-radius: 6px; background: var(--surface, #151c2b); margin: 4px 0; }
#vs-narration-panel .vn-item .vn-name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
#vs-narration-panel .vn-muted { color: var(--muted, #8494ae); font-size: 11px; }
#vs-narration-panel .vn-ok { color: #34d399; font-size: 11px; }
#vs-narration-panel .vn-warn { color: #fbbf24; font-size: 11px; }
#vs-narration-panel input[type=text], #vs-narration-panel input[type=number], #vs-narration-panel select { background: var(--bg-elevated, #0c1018); color: inherit; border: 1px solid var(--line-strong, #334); border-radius: 5px; padding: 3px 6px; font: inherit; min-width: 0; }
#vs-narration-panel input[type=text] { flex: 1; }
#vs-narration-panel input[type=number] { width: 64px; }
#vs-narration-panel label.vn-check { display: flex; align-items: center; gap: 5px; cursor: pointer; }
#vs-narration-panel .vn-grid { display: grid; grid-template-columns: auto 1fr; gap: 5px 8px; align-items: center; margin: 6px 0; }
#vs-narration-panel .vn-sync { padding: 6px 8px; border-radius: 6px; background: rgba(52, 211, 153, 0.1); border: 1px solid rgba(52, 211, 153, 0.35); margin: 4px 0; }
`;

function ensureStyle() {
  if (document.getElementById("vs-narration-style")) return;
  const style = document.createElement("style");
  style.id = "vs-narration-style";
  style.textContent = STYLE;
  document.head.append(style);
}

/** The project path of a sound of the model: where it is in the project's files */
export function soundRel(sound) {
  const full = String(sound.audio_path || "");
  if (full.startsWith("/assets/")) return full.slice("/assets/".length);
  return String(sound.path || "").replace(/^\.\//, "");
}

/** The voices (or any sound with words) a step can be synced to */
function syncableSounds(model) {
  return (model?.sounds || []).filter(s => s.path);
}

/** Which words of each sound some step already waits for: "var:index" */
function syncedWordKeys(model) {
  const keys = new Set();
  for (const st of model?.steps || []) {
    if (st.kind !== "word_sync" || st.resolved_time == null) continue;
    const v = st.resolved_sound_var || st.sound_var;
    const sound = (model.sounds || []).find(s => s.var === v);
    if (!sound?.words) continue;
    const rel = st.resolved_time - sound.start_time;
    const i = sound.words.findIndex(w => Math.abs(w[st.end ? 2 : 1] - rel) < 0.011);
    if (i >= 0) keys.add(`${v}:${i}`);
  }
  return keys;
}

/** The ruler's chapter flags */
export function chapterFlagsHtml(model, pxPerSec) {
  ensureStyle();
  return (model?.chapters || []).map((c, i) =>
    `<div class="vs-chapter-flag" style="left:${Math.round(c.time * pxPerSec)}px"><span data-chapter-index="${i}" title="Chapter “${esc(c.title)}” at ${c.time.toFixed(2)}s — click to rename">${esc(c.title)}</span></div>`
  ).join("");
}

/** The Narration track row, or "" when the scene has no sound */
export function narrationTrackHtml(model, pxPerSec, laneWidth, selectedStep) {
  ensureStyle();
  const sounds = model?.sounds || [];
  if (!sounds.length) return "";
  const synced = syncedWordKeys(model);
  // Sounds which play at once each get a row of their own, so their words never overlap
  const laneEnds = [];
  const laneOf = sounds.map(s => {
    const start = s.start_time || 0, end = start + Math.max(s.duration || 2, 90 / pxPerSec);
    let lane = laneEnds.findIndex(e => e <= start + 1e-6);
    if (lane < 0) { lane = laneEnds.length; laneEnds.push(end); } else laneEnds[lane] = end;
    return lane;
  });
  const LANE = 38;
  const clips = sounds.map((s, si) => {
    const left = Math.round(s.start_time * pxPerSec);
    const width = Math.max(90, Math.round((s.duration || 2) * pxPerSec));
    const top = 4 + laneOf[si] * LANE;
    const name = esc(s.var || s.path || "sound");
    if (!s.words || !s.words.length) {
      return `<div class="vs-voice-clip no-words" style="left:${left}px;top:${top}px;width:${width}px" title="${esc(s.path)}">
        <span>${name}: ${s.has_transcript ? "no words" : "not transcribed"}</span>
        ${s.has_transcript ? "" : `<button type="button" class="vs-mini primary" data-vn-transcribe="${si}">Transcribe</button>`}
      </div>`;
    }
    const words = s.words.map((w, wi) => {
      const wl = Math.round(w[1] * pxPerSec);
      const ww = Math.max(3, Math.round((w[2] - w[1]) * pxPerSec) - 1);
      const key = `${s.var}:${wi}`;
      return `<span class="vs-word${synced.has(key) ? " synced" : ""}" style="left:${wl}px;width:${ww}px" data-vn-sound="${si}" data-vn-word="${wi}" title="“${esc(w[0].trim())}” ${(s.start_time + w[1]).toFixed(2)}s">${ww > 14 ? esc(w[0].trim()) : ""}</span>`;
    }).join("");
    return `<div class="vs-voice-clip" style="left:${left}px;top:${top}px;width:${width}px" title="${esc(s.path)}"><span class="vs-voice-name">${name}</span>${words}</div>`;
  }).join("");
  const hint = selectedStep
    ? `Click a word: “${esc(selectedStep.label)}” starts when it is said`
    : "Click a word to go there · select a step first to sync it";
  return `
    <div class="vs-track-row vs-narration-row" style="height:${6 + laneEnds.length * LANE}px" data-track-id="__narration__">
      <div class="vs-track-head" data-vn-open-panel="1" title="Narration: record, transcribe, subtitles, chapters">
        <span class="vs-eye-pad"></span>
        <span class="vs-track-name">Narration</span>
        <span class="vs-track-sub">${sounds.length} sound${sounds.length === 1 ? "" : "s"}</span>
      </div>
      <div class="vs-track-lane" style="width:${laneWidth}px;position:relative">${clips}<span class="vs-narration-hint">${hint}</span></div>
    </div>`;
}

/**
 * Binds the Narration track, the chapter flags and the panel button, after renderBottomDock.
 * ctx: { root, model, narration, applyOp, getSelectedStep, seek(t), render(), playheadTime(), showToast }
 */
export function bindNarration(ctx) {
  const { root, model } = ctx;
  root.querySelectorAll("[data-vn-transcribe]").forEach(btn => btn.addEventListener("click", ev => {
    ev.stopPropagation();
    const sound = model.sounds[Number(btn.dataset.vnTranscribe)];
    transcribeSound(ctx, sound);
  }));
  root.querySelectorAll("[data-vn-word]").forEach(el => el.addEventListener("click", ev => {
    ev.stopPropagation();
    const sound = model.sounds[Number(el.dataset.vnSound)];
    const wi = Number(el.dataset.vnWord);
    const step = ctx.getSelectedStep();
    if (step) syncStepToWords(ctx, step, sound, wi, wi);
    else ctx.seek(sound.start_time + sound.words[wi][1]);
  }));
  root.querySelectorAll("[data-chapter-index]").forEach(el => el.addEventListener("pointerdown", ev => {
    ev.stopPropagation();
    const chapter = model.chapters[Number(el.dataset.chapterIndex)];
    openPanel(ctx, { focusChapter: chapter });
  }));
  root.querySelectorAll("[data-vn-open-panel]").forEach(el => el.addEventListener("click", () => openPanel(ctx)));
}

function words(sound) {
  return (sound.words || []).map(([text, start, end]) => ({ text, start, end }));
}

async function transcribeSound(ctx, sound) {
  if (!ctx.narration) return;
  const rel = soundRel(sound);
  try {
    await ctx.narration.transcribe(rel);
  } catch (error) {
    ctx.showToast?.(`Whisper failed: ${error?.message || error}`, 4000);
  }
}

function syncStepToWords(ctx, step, sound, first, last) {
  const { phrase, occurrence } = phraseOccurrence(words(sound), first, last);
  return ctx.applyOp({
    op: "sync_to_word",
    lineno: step.lineno,
    end_lineno: step.end_lineno,
    sound_var: sound.var || "",
    sound_lineno: sound.lineno,
    phrase,
    occurrence,
  });
}

// ---------------------------------------------------------------------------
// The Narration panel
// ---------------------------------------------------------------------------

let panelState = { open: false, focusChapter: null };

function onPanelKeyDown(ev) {
  if (ev.key === "Escape" && panelState.open) {
    ev.preventDefault();
    ev.stopPropagation();
    closePanel();
  }
}

function onPanelOutsideDown(ev) {
  if (!panelState.open) return;
  const panel = document.getElementById("vs-narration-panel");
  if (!panel) return;
  if (panel.contains(ev.target)) return;
  if (ev.target?.closest?.("#vs-narration-btn, [data-vn-open-panel], [data-chapter-index]")) return;
  closePanel();
}

export function isPanelOpen() {
  return panelState.open;
}

export function closePanel() {
  panelState.open = false;
  document.getElementById("vs-narration-panel")?.remove();
  window.removeEventListener("resize", placePanel);
  document.removeEventListener("keydown", onPanelKeyDown, true);
  document.removeEventListener("pointerdown", onPanelOutsideDown, true);
}

// Over the page, above the timeline (whose dock clips what overflows it), as tall as fits
function placePanel() {
  const panel = document.getElementById("vs-narration-panel");
  const dock = panel?.__vnDock;
  if (!panel || !dock || !dock.isConnected) return;
  const r = dock.getBoundingClientRect();
  const width = Math.min(380, window.innerWidth - 16);
  panel.style.width = `${width}px`;
  panel.style.left = `${Math.max(8, Math.min(r.right - width - 8, window.innerWidth - width - 8))}px`;
  const above = r.top - 14;
  if (above >= 260) {
    panel.style.top = "";
    panel.style.bottom = `${window.innerHeight - r.top + 6}px`;
    panel.style.maxHeight = `${Math.min(above, 640)}px`;
  } else {
    panel.style.bottom = "";
    panel.style.top = "8px";
    panel.style.maxHeight = `${window.innerHeight - 16}px`;
  }
}

export function openPanel(ctx, { focusChapter = null } = {}) {
  panelState = { open: true, focusChapter };
  renderPanel(ctx);
  document.addEventListener("keydown", onPanelKeyDown, true);
  document.addEventListener("pointerdown", onPanelOutsideDown, true);
}

const COLOR_CHOICES = [
  ["YELLOW", "#FFFF00"], ["GOLD", "#F0AC5F"], ["ORANGE", "#FF862F"], ["RED", "#FC6255"], ["PINK", "#D147BD"],
  ["BLUE", "#58C4DD"], ["TEAL", "#5CD0B3"], ["GREEN", "#83C167"], ["WHITE", "#FFFFFF"],
];

function subtitleState(model) {
  const steps = model?.steps || [];
  const srt = steps.find(s => s.kind === "subtitles" && s.method === "self.enable_subtitles");
  const screen = steps.find(s => s.kind === "subtitles" && s.method === "self.add_subtitles");
  const kw = screen?.kwargs || {};
  const fontMatch = /font_size\s*=\s*([\d.]+)/.exec(kw.text_config || "");
  return {
    srt: !!srt,
    onScreen: !!screen,
    highlight: kw.highlight_color || "YELLOW",
    edge: kw.edge || "DOWN",
    fontSize: fontMatch ? fontMatch[1] : "",
    background: kw.background_opacity || "",
    outline: kw.outline_width || "",
    maxChars: kw.max_chars || "",
    upcoming: kw.upcoming_opacity || "",
    spoken: kw.spoken_opacity || "",
  };
}

/** Re-renders the panel in place (after the model changed), when it is open */
export function refreshPanel(ctx) {
  if (panelState.open) renderPanel(ctx);
}

function renderPanel(ctx) {
  const { root, model } = ctx;
  ensureStyle();
  const previous = document.getElementById("vs-narration-panel");
  const scrollTop = previous?.scrollTop || 0;
  previous?.remove();
  const panel = document.createElement("div");
  panel.id = "vs-narration-panel";
  panel.__vnDock = root;
  const sounds = model?.sounds || [];
  const step = ctx.getSelectedStep();
  const sub = subtitleState(model);
  const t = ctx.playheadTime();
  const voices = sounds.map((s, i) => `
    <div class="vn-item">
      <span class="vn-name" title="${esc(s.path)}">${esc(s.var || "(unnamed)")} · ${esc(s.path)}</span>
      ${s.has_transcript ? `<span class="vn-ok">${(s.words || []).length} words</span>` : `<span class="vn-warn">no transcript</span>`}
      <button type="button" class="vs-mini${s.has_transcript ? "" : " primary"}" data-vp-transcribe="${i}">${s.has_transcript ? "Redo" : "Transcribe"}</button>
      <button type="button" class="vs-mini" data-vp-edit="${i}" title="Correct words and their timing">Edit</button>
    </div>`).join("");
  const syncBlock = step ? (sounds.length ? `
      <div class="vn-sync">
        <div>Start <strong>${esc(step.label)}</strong> (L${step.lineno}) when the narration says…</div>
        <div class="vn-row">
          <select id="vp-sync-sound">${sounds.map((s, i) => `<option value="${i}">${esc(s.var || s.path)}</option>`).join("")}</select>
          <button type="button" class="vs-mini primary" id="vp-sync-pick">Choose words…</button>
        </div>
        <div class="vn-muted">Or click a word in the Narration track. Shift+click words in the transcript to wait for a phrase.</div>
      </div>` : `<div class="vn-muted">Add a voice first to sync steps to it.</div>`)
    : `<div class="vn-muted">Select a step in the timeline to start it on a word.</div>`;
  const chapters = (model?.chapters || []).map((c, i) => `
    <div class="vn-item"${panelState.focusChapter && panelState.focusChapter.lineno === c.lineno ? ' style="outline:1px solid #f472b6"' : ""}>
      <span class="vn-muted" style="min-width:44px">${c.time.toFixed(2)}s</span>
      ${c.editable || c.form === "name"
        ? `<input type="text" value="${esc(c.title)}" data-vp-chapter-title="${i}" aria-label="Chapter title">`
        : `<span class="vn-name">${esc(c.title)}</span>`}
      <button type="button" class="vs-mini" data-vp-chapter-go="${i}" title="Go there">Go</button>
      ${c.form === "mark" ? `<button type="button" class="vs-mini danger" data-vp-chapter-del="${i}" title="Delete">✕</button>` : ""}
    </div>`).join("");

  panel.innerHTML = `
    <h4>Voices <span style="flex:1"></span><button type="button" class="vs-mini primary" id="vp-record">● Record</button></h4>
    ${voices || `<div class="vn-muted">No sound in the scene yet. Record narration, or right-click an audio file in Files → Add to the scene.</div>`}
    <h4>Sync to words</h4>
    ${syncBlock}
    <h4>Chapters</h4>
    ${chapters || `<div class="vn-muted">No chapters yet: they become the YouTube chapters (.chapters.txt).</div>`}
    <div class="vn-row">
      <input type="text" id="vp-chapter-new" placeholder="New chapter at ${t.toFixed(2)}s">
      <button type="button" class="vs-mini primary" id="vp-chapter-add">Add</button>
    </div>
    <h4>Subtitles</h4>
    <label class="vn-check"><input type="checkbox" id="vp-sub-srt"${sub.srt ? " checked" : ""}> Write an .srt beside the movie</label>
    <label class="vn-check"><input type="checkbox" id="vp-sub-screen"${sub.onScreen ? " checked" : ""}> Show subtitles in the video, the word being said lit up</label>
    <div class="vn-grid">
      <span>Highlight</span>
      <select id="vp-sub-highlight">
        ${COLOR_CHOICES.map(([name]) => `<option value="${name}"${sub.highlight === name ? " selected" : ""}>${name}</option>`).join("")}
        <option value="None"${sub.highlight === "None" ? " selected" : ""}>No highlight</option>
        ${COLOR_CHOICES.some(([n]) => n === sub.highlight) || sub.highlight === "None" ? "" : `<option value="${esc(sub.highlight)}" selected>${esc(sub.highlight)}</option>`}
      </select>
      <span>Position</span>
      <select id="vp-sub-edge"><option value="DOWN"${sub.edge === "DOWN" ? " selected" : ""}>Bottom</option><option value="UP"${sub.edge === "UP" ? " selected" : ""}>Top</option></select>
      <span>Font size</span><input type="number" id="vp-sub-size" min="8" max="120" step="1" value="${esc(sub.fontSize)}" placeholder="27">
      <span title="The soft dark outline behind the letters; 0 for none">Outline</span><input type="number" id="vp-sub-outline" min="0" max="20" step="1" value="${esc(sub.outline)}" placeholder="6">
      <span title="A rounded box behind each line; 0 (the default) for none">Box opacity</span><input type="number" id="vp-sub-bg" min="0" max="1" step="0.05" value="${esc(sub.background)}" placeholder="0">
      <span title="Words not said yet: lower it for words to come up as they are said">Upcoming words</span><input type="number" id="vp-sub-upcoming" min="0" max="1" step="0.05" value="${esc(sub.upcoming)}" placeholder="1">
      <span title="Words already said: lower it to fade what has been said">Said words</span><input type="number" id="vp-sub-spoken" min="0" max="1" step="0.05" value="${esc(sub.spoken)}" placeholder="1">
      <span>Max characters</span><input type="number" id="vp-sub-chars" min="10" max="120" step="1" value="${esc(sub.maxChars)}" placeholder="42">
    </div>
    <div class="vn-row"><button type="button" class="vs-mini primary" id="vp-sub-apply">Apply subtitles</button></div>
    <h4>Caption</h4>
    <div class="vn-muted">Your own text as a subtitle, shown in the background from the playhead.</div>
    <div class="vn-row">
      <input type="text" id="vp-caption-text" placeholder="Caption text">
      <input type="number" id="vp-caption-dur" min="0.2" step="0.1" value="2.5" title="Seconds on screen">
      <button type="button" class="vs-mini primary" id="vp-caption-add">Add at ${t.toFixed(2)}s</button>
    </div>
    <div class="vn-row" style="justify-content:flex-end"><button type="button" class="vs-mini" id="vp-close">Close</button></div>
  `;
  document.body.append(panel);
  placePanel();
  panel.scrollTop = scrollTop;
  window.addEventListener("resize", placePanel);
  panel.addEventListener("pointerdown", ev => ev.stopPropagation());
  panel.addEventListener("keydown", ev => ev.stopPropagation());

  const $ = sel => panel.querySelector(sel);
  $("#vp-close").addEventListener("click", () => {
    closePanel();
    root.querySelector("#vs-narration-btn")?.classList.remove("primary");
  });
  $("#vp-record").addEventListener("click", () => ctx.narration?.record());
  panel.querySelectorAll("[data-vp-transcribe]").forEach(b => b.addEventListener("click", () => transcribeSound(ctx, sounds[Number(b.dataset.vpTranscribe)])));
  panel.querySelectorAll("[data-vp-edit]").forEach(b => b.addEventListener("click", () => ctx.narration?.editTranscript(soundRel(sounds[Number(b.dataset.vpEdit)]))));

  $("#vp-sync-pick")?.addEventListener("click", async () => {
    const sound = sounds[Number($("#vp-sync-sound").value)];
    const picked = await ctx.narration?.pickWords(soundRel(sound), `Start “${step.label}” here`);
    if (!picked) return;
    await ctx.applyOp({
      op: "sync_to_word", lineno: step.lineno, end_lineno: step.end_lineno,
      sound_var: sound.var || "", sound_lineno: sound.lineno,
      phrase: picked.phrase, occurrence: picked.occurrence,
    });
  });

  const chapterList = model?.chapters || [];
  panel.querySelectorAll("[data-vp-chapter-title]").forEach(input => {
    const commit = () => {
      const c = chapterList[Number(input.dataset.vpChapterTitle)];
      const title = input.value.trim();
      if (c && title && title !== c.title) ctx.applyOp({ op: "rename_chapter", lineno: c.lineno, title });
    };
    input.addEventListener("change", commit);
    input.addEventListener("keydown", ev => { if (ev.key === "Enter") input.blur(); });
  });
  panel.querySelectorAll("[data-vp-chapter-go]").forEach(b => b.addEventListener("click", () => ctx.seek(chapterList[Number(b.dataset.vpChapterGo)].time)));
  panel.querySelectorAll("[data-vp-chapter-del]").forEach(b => b.addEventListener("click", () => {
    const c = chapterList[Number(b.dataset.vpChapterDel)];
    ctx.applyOp({ op: "delete_step", lineno: c.lineno, end_lineno: c.end_lineno });
  }));
  const addChapter = () => {
    const title = $("#vp-chapter-new").value.trim();
    if (!title) { $("#vp-chapter-new").focus(); return; }
    ctx.applyOp({ op: "add_chapter", title, insert_at_time: Math.round(ctx.playheadTime() * 100) / 100 });
  };
  $("#vp-chapter-add").addEventListener("click", addChapter);
  $("#vp-chapter-new").addEventListener("keydown", ev => { if (ev.key === "Enter") addChapter(); });

  $("#vp-sub-apply").addEventListener("click", () => {
    const num = (sel, lo, hi) => {
      const v = parseFloat($(sel).value);
      return Number.isFinite(v) ? String(Math.min(hi, Math.max(lo, v))) : "";
    };
    ctx.applyOp({
      op: "set_subtitles",
      srt: $("#vp-sub-srt").checked,
      on_screen: $("#vp-sub-screen").checked,
      options: {
        highlight_color: $("#vp-sub-highlight").value,
        edge: $("#vp-sub-edge").value === "DOWN" ? "" : $("#vp-sub-edge").value,
        font_size: num("#vp-sub-size", 8, 120),
        background_opacity: num("#vp-sub-bg", 0, 1),
        outline_width: num("#vp-sub-outline", 0, 20),
        upcoming_opacity: num("#vp-sub-upcoming", 0, 1),
        spoken_opacity: num("#vp-sub-spoken", 0, 1),
        max_chars: num("#vp-sub-chars", 10, 120),
      },
    });
  });

  const addCaption = () => {
    const text = $("#vp-caption-text").value.trim();
    if (!text) { $("#vp-caption-text").focus(); return; }
    const dur = Math.max(0.2, parseFloat($("#vp-caption-dur").value) || 2.5);
    ctx.applyOp({
      op: "insert_custom_code",
      code: `self.caption(${JSON.stringify(text)}, duration=${dur})`,
      insert_at_time: Math.round(ctx.playheadTime() * 100) / 100,
    });
  };
  $("#vp-caption-add").addEventListener("click", addCaption);
  $("#vp-caption-text").addEventListener("keydown", ev => { if (ev.key === "Enter") addCaption(); });
}
