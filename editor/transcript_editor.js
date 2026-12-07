// Editing a narration's transcript, NAME.transcript.json beside the sound: what Whisper heard
// can be put right word by word, text and timing. The words lie on the sound's waveform as
// blocks: drag one to move it, its edges to change when it starts and ends, double-click it
// (or press Enter) to retype it. Below, the words as text, and the selected word's numbers.
//
// It also picks words: opened with pick, choosing words (shift+click for a phrase) and
// "Use these words" hands back the phrase and which time it is said, for a step to wait for.
//
//   const editor = createTranscriptEditor({ onSave: async (path, jsonText) => … });
//   editor.open({ title, audioBytes, transcriptText, transcriptPath, onRetranscribe, pick });

import { parseTranscriptJson, transcriptJson, WHISPER_MODELS, WHISPER_LANGUAGES } from "./transcription.js";

const STYLE = `
#tx-modal { position: fixed; inset: 0; z-index: 3900; display: none; align-items: center; justify-content: center; background: rgba(3,6,12,0.66); backdrop-filter: blur(3px); }
#tx-modal.open { display: flex; }
#tx-modal .tx-card { width: min(1100px, 96vw); height: min(760px, 92vh); display: flex; flex-direction: column; background: var(--panel); border: 1px solid var(--line-strong); border-radius: var(--radius-lg); box-shadow: var(--shadow-lg); color: var(--text); font-size: 13px; overflow: hidden; }
#tx-modal header { display: flex; align-items: center; gap: 8px; padding: 12px 16px; border-bottom: 1px solid var(--line); flex-wrap: wrap; }
#tx-modal header h2 { font-size: 15px; margin: 0; flex: 1; min-width: 160px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
#tx-modal .tx-tools { display: flex; align-items: center; gap: 6px; padding: 8px 16px; border-bottom: 1px solid var(--line); flex-wrap: wrap; }
#tx-modal .tx-tools .sep { width: 1px; height: 18px; background: var(--line-strong); margin: 0 4px; }
#tx-modal select, #tx-modal input[type=text], #tx-modal input[type=number] { background: var(--surface); color: var(--text); border: 1px solid var(--line-strong); border-radius: var(--radius-sm); padding: 4px 7px; font: inherit; }
#tx-modal input[type=number] { width: 84px; font-variant-numeric: tabular-nums; }
#tx-modal .tx-time { font-variant-numeric: tabular-nums; color: var(--muted); min-width: 92px; }
#tx-modal .tx-track { position: relative; height: 150px; overflow-x: auto; overflow-y: hidden; border-bottom: 1px solid var(--line); background: var(--bg-elevated); flex: none; }
#tx-modal .tx-inner { position: relative; height: 100%; }
#tx-modal canvas.tx-wave { position: absolute; left: 0; top: 0; height: 100%; pointer-events: none; }
#tx-modal .tx-ruler { position: absolute; left: 0; right: 0; top: 0; height: 18px; border-bottom: 1px solid var(--line); cursor: pointer; }
#tx-modal .tx-tick { position: absolute; top: 2px; font-size: 10px; color: var(--subtle); transform: translateX(2px); }
#tx-modal .tx-tick::before { content: ""; position: absolute; left: -2px; top: -2px; height: 6px; border-left: 1px solid var(--line-strong); }
#tx-modal .tx-word { position: absolute; top: 74px; height: 36px; box-sizing: border-box; border-radius: 5px; background: rgba(82,139,255,.22); border: 1px solid rgba(82,139,255,.55); color: var(--text); font-size: 12px; line-height: 34px; padding: 0 5px; white-space: nowrap; overflow: hidden; text-overflow: clip; cursor: grab; user-select: none; }
#tx-modal .tx-word.low { background: rgba(251,191,36,.18); border-color: rgba(251,191,36,.6); }
#tx-modal .tx-word.selected { background: rgba(82,139,255,.5); border-color: #9ec0ff; z-index: 2; }
#tx-modal .tx-word.playing { box-shadow: 0 0 0 2px var(--emerald) inset; }
#tx-modal .tx-word .tx-edge { position: absolute; top: 0; bottom: 0; width: 6px; cursor: ew-resize; }
#tx-modal .tx-word .tx-edge.l { left: -1px; } #tx-modal .tx-word .tx-edge.r { right: -1px; }
#tx-modal .tx-word input { width: 100%; background: transparent; border: none; color: inherit; font: inherit; outline: none; padding: 0; }
#tx-modal .tx-playhead { position: absolute; top: 0; bottom: 0; width: 2px; background: var(--emerald); pointer-events: none; z-index: 3; }
#tx-modal .tx-body { display: grid; grid-template-columns: 1fr 260px; flex: 1; min-height: 0; }
#tx-modal .tx-text { padding: 14px 16px; overflow: auto; line-height: 2.1; font-size: 14px; }
#tx-modal .tx-chip { padding: 2px 2px; border-radius: 4px; cursor: pointer; }
#tx-modal .tx-chip:hover { background: var(--surface-hover); }
#tx-modal .tx-chip.selected { background: rgba(82,139,255,.35); }
#tx-modal .tx-chip.low { text-decoration: underline wavy rgba(251,191,36,.8); }
#tx-modal .tx-chip.playing { color: var(--emerald); }
#tx-modal .tx-side { border-left: 1px solid var(--line); padding: 14px; overflow: auto; display: flex; flex-direction: column; gap: 10px; }
#tx-modal .tx-side label { display: grid; gap: 4px; color: var(--muted); font-size: 12px; }
#tx-modal .tx-side .tx-row { display: flex; gap: 6px; flex-wrap: wrap; }
#tx-modal .tx-side h3 { margin: 0; font-size: 12px; text-transform: uppercase; letter-spacing: .05em; color: var(--muted); }
#tx-modal .tx-hint { color: var(--muted); font-size: 12px; line-height: 1.5; }
#tx-modal footer { display: flex; align-items: center; gap: 8px; padding: 10px 16px; border-top: 1px solid var(--line); }
#tx-modal footer .tx-status { flex: 1; color: var(--muted); }
#tx-modal .tx-empty { padding: 40px; text-align: center; color: var(--muted); }
#tx-modal .tx-pickbar { background: var(--accent-soft); color: var(--text); padding: 8px 16px; border-bottom: 1px solid var(--line); display: none; align-items: center; gap: 10px; }
#tx-modal.picking .tx-pickbar { display: flex; }
`;

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v === undefined || v === null || v === false) continue;
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? "" : v);
  }
  for (const child of [].concat(children)) if (child) node.append(child);
  return node;
}

const fmt = t => {
  const m = Math.floor(t / 60);
  const s = t - m * 60;
  return `${m}:${s.toFixed(2).padStart(5, "0")}`;
};
const round3 = x => Math.round(x * 1000) / 1000;

// As Python's _normalized (datacut/scene/transcript.py): lower case, no accents, no punctuation
export function normalizeWords(text) {
  return String(text).toLowerCase().normalize("NFD").replace(/\p{Mn}/gu, "")
    .replace(/[^\p{L}\p{N}_\s]/gu, " ").trim().split(/\s+/).filter(Boolean);
}

/**
 * Which time words[first..last] are said, as Transcript.at counts it: their letters run
 * together, found letter by letter from the start. Hands back { phrase, occurrence }.
 */
export function phraseOccurrence(words, first, last) {
  const phrase = words.slice(first, last + 1).map(w => w.text.trim()).join(" ");
  const target = normalizeWords(phrase).join("");
  if (!target) return { phrase, occurrence: 1 };
  let letters = "";
  const starts = [];
  for (const w of words) {
    starts.push(letters.length);
    letters += normalizeWords(w.text).join("");
  }
  const wanted = starts[first];
  let occurrence = 0;
  let at = letters.indexOf(target);
  while (at >= 0) {
    occurrence++;
    if (at >= wanted) break;
    at = letters.indexOf(target, at + 1);
  }
  return { phrase, occurrence: Math.max(1, occurrence) };
}

export function createTranscriptEditor({ onSave } = {}) {
  if (!document.getElementById("tx-editor-style")) {
    document.head.append(el("style", { id: "tx-editor-style", text: STYLE }));
  }

  let words = [];          // [{ text, start, end, probability }]
  let meta = { language: null, duration: 0, sourceSha256: null };
  let path = null;
  let selFirst = -1, selLast = -1;
  let pxPerSec = 120;
  let dirty = false;
  let audioCtx = null, audioBuffer = null, peaks = null;
  let playing = null;      // { source, startedAt, offset, until }
  let raf = 0;
  let pickOptions = null;
  let retranscribe = null;
  const history = [];      // undo: snapshots of words
  let editingIndex = -1;

  // ---- markup
  const title = el("h2", { text: "Transcript" });
  const modelSelect = el("select", { title: "Whisper model" },
    WHISPER_MODELS.map(m => el("option", { value: m.id, text: `${m.label} (${m.size})` })));
  const langSelect = el("select", { title: "Language" },
    WHISPER_LANGUAGES.map(([code, name]) => el("option", { value: code, text: name })));
  const retranscribeBtn = el("button", { type: "button", text: "Transcribe again", title: "Run Whisper on the sound again (your edits are replaced)" });
  const playBtn = el("button", { type: "button", class: "primary", text: "▶ Play", title: "Play from the selected word (Space)" });
  const timeEl = el("span", { class: "tx-time", text: "0:00.00" });
  const zoomInput = el("input", { type: "range", min: "30", max: "600", value: String(pxPerSec), title: "Zoom", style: "width:110px" });
  const undoBtn = el("button", { type: "button", text: "Undo", title: "Ctrl+Z" });
  const splitBtn = el("button", { type: "button", text: "Split", title: "Split the selected word in two" });
  const mergeBtn = el("button", { type: "button", text: "Merge", title: "Join the selected words into one" });
  const insertBtn = el("button", { type: "button", text: "+ Word", title: "Insert a word after the selected one" });
  const deleteBtn = el("button", { type: "button", text: "Delete", title: "Delete the selected words (Del)" });
  const shiftInput = el("input", { type: "number", step: "0.05", value: "0", title: "Seconds to shift every word by" });
  const shiftBtn = el("button", { type: "button", text: "Shift all", title: "Move every word by these seconds (to line up with the sound)" });

  const ruler = el("div", { class: "tx-ruler", title: "Click to play from here" });
  const wave = el("canvas", { class: "tx-wave", height: "150" });
  const playhead = el("div", { class: "tx-playhead" });
  const inner = el("div", { class: "tx-inner" }, [wave, ruler, playhead]);
  const track = el("div", { class: "tx-track" }, [inner]);
  const textView = el("div", { class: "tx-text" });

  const wordText = el("input", { type: "text", "aria-label": "Word" });
  const wordStart = el("input", { type: "number", step: "0.01", min: "0", "aria-label": "Start" });
  const wordEnd = el("input", { type: "number", step: "0.01", min: "0", "aria-label": "End" });
  const startAtPlayhead = el("button", { type: "button", text: "Start ← playhead" });
  const endAtPlayhead = el("button", { type: "button", text: "End ← playhead" });
  const side = el("div", { class: "tx-side" }, [
    el("h3", { text: "Selected word" }),
    el("label", {}, [el("span", { text: "Text" }), wordText]),
    el("div", { class: "tx-row" }, [
      el("label", {}, [el("span", { text: "Start (s)" }), wordStart]),
      el("label", {}, [el("span", { text: "End (s)" }), wordEnd]),
    ]),
    el("div", { class: "tx-row" }, [startAtPlayhead, endAtPlayhead]),
    el("p", { class: "tx-hint" }),
  ]);
  side.querySelector(".tx-hint").innerHTML =
    "Drag a word to move it, its edges to retime it. Double-click (or Enter) to retype it." +
    "<br>Shift+click selects a phrase. Space plays, ←/→ go word by word, Del deletes." +
    "<br>Words in yellow are those Whisper was least sure of.";

  const pickPhrase = el("strong", { text: "" });
  const pickUse = el("button", { type: "button", class: "primary", text: "Use these words" });
  const pickbar = el("div", { class: "tx-pickbar" }, [
    el("span", { text: "Choose the words to wait for:" }), pickPhrase, el("span", { style: "flex:1" }), pickUse,
  ]);
  const status = el("span", { class: "tx-status" });
  const saveBtn = el("button", { type: "button", class: "primary", text: "Save transcript" });
  const closeBtn = el("button", { type: "button", text: "Close" });

  const card = el("div", { class: "tx-card", role: "dialog", "aria-modal": "true" }, [
    el("header", {}, [title, modelSelect, langSelect, retranscribeBtn]),
    pickbar,
    el("div", { class: "tx-tools" }, [
      playBtn, timeEl, el("span", { class: "sep" }), undoBtn, splitBtn, mergeBtn, insertBtn, deleteBtn,
      el("span", { class: "sep" }), shiftInput, shiftBtn, el("span", { class: "sep" }),
      el("span", { text: "Zoom", class: "tx-hint" }), zoomInput,
    ]),
    track,
    el("div", { class: "tx-body" }, [textView, side]),
    el("footer", {}, [status, closeBtn, saveBtn]),
  ]);
  const modal = el("div", { id: "tx-modal" }, [card]);
  document.body.append(modal);

  // ---- state helpers
  function snapshot() {
    history.push(JSON.stringify(words));
    if (history.length > 200) history.shift();
  }

  function changed() {
    dirty = true;
    status.textContent = "Edited — not saved yet";
    render();
  }

  function duration() {
    return Math.max(meta.duration || 0, audioBuffer?.duration || 0, words.length ? words[words.length - 1].end : 0, 1);
  }

  function select(first, last = first) {
    selFirst = Math.max(-1, Math.min(first, words.length - 1));
    selLast = Math.max(selFirst, Math.min(last, words.length - 1));
    editingIndex = -1;
    render();
    const block = inner.querySelector(`.tx-word[data-i="${selFirst}"]`);
    if (block) {
      const l = block.offsetLeft, r = l + block.offsetWidth;
      if (l < track.scrollLeft || r > track.scrollLeft + track.clientWidth) {
        track.scrollLeft = Math.max(0, l - track.clientWidth / 3);
      }
    }
  }

  function selection() {
    return selFirst < 0 ? [] : words.slice(selFirst, selLast + 1);
  }

  // ---- rendering
  function drawWave() {
    const width = Math.ceil(duration() * pxPerSec);
    inner.style.width = `${width}px`;
    wave.width = Math.min(width, 32000);
    wave.style.width = `${width}px`;
    const g = wave.getContext("2d");
    g.clearRect(0, 0, wave.width, wave.height);
    if (!peaks) return;
    g.fillStyle = "rgba(148,163,184,0.45)";
    const mid = 18 + (wave.height - 18) / 2, half = (wave.height - 24) / 2;
    for (let x = 0; x < wave.width; x++) {
      const t0 = (x / wave.width) * duration(), t1 = ((x + 1) / wave.width) * duration();
      const i0 = Math.floor(t0 * peaks.rate), i1 = Math.max(i0 + 1, Math.floor(t1 * peaks.rate));
      let p = 0;
      for (let i = i0; i < Math.min(i1, peaks.data.length); i++) p = Math.max(p, peaks.data[i]);
      g.fillRect(x, mid - p * half, 1, Math.max(1, 2 * p * half));
    }
  }

  function renderRuler() {
    ruler.replaceChildren();
    const step = pxPerSec >= 200 ? 0.5 : pxPerSec >= 60 ? 1 : 5;
    for (let t = 0; t <= duration(); t += step) {
      ruler.append(el("span", { class: "tx-tick", style: `left:${t * pxPerSec}px`, text: Number.isInteger(t) ? `${t}s` : "" }));
    }
  }

  function render() {
    // Blocks on the waveform
    for (const b of inner.querySelectorAll(".tx-word")) b.remove();
    words.forEach((w, i) => {
      const selected = i >= selFirst && i <= selLast && selFirst >= 0;
      const block = el("div", {
        class: `tx-word${selected ? " selected" : ""}${w.probability < 0.5 ? " low" : ""}`,
        "data-i": String(i),
        style: `left:${w.start * pxPerSec}px;width:${Math.max(6, (w.end - w.start) * pxPerSec)}px`,
        title: `${w.text.trim()}  ${w.start.toFixed(2)}–${w.end.toFixed(2)}s`,
      });
      if (i === editingIndex) {
        const input = el("input", { type: "text", value: w.text.trim() });
        block.append(input);
        requestAnimationFrame(() => { input.focus(); input.select(); });
        const commit = () => {
          if (editingIndex !== i) return;
          editingIndex = -1;
          const text = input.value.trim();
          if (text && text !== w.text.trim()) {
            snapshot();
            w.text = " " + text;
            w.probability = 1;
            changed();
          } else {
            render();
          }
        };
        input.addEventListener("keydown", ev => {
          ev.stopPropagation();
          if (ev.key === "Enter") commit();
          if (ev.key === "Escape") { editingIndex = -1; render(); }
        });
        input.addEventListener("blur", commit);
      } else {
        block.append(el("span", { text: w.text.trim() }));
      }
      block.append(el("span", { class: "tx-edge l", "data-edge": "l" }), el("span", { class: "tx-edge r", "data-edge": "r" }));
      inner.append(block);
    });

    // The words as text
    textView.replaceChildren();
    if (!words.length) {
      textView.append(el("div", { class: "tx-empty", text: "No words yet. Transcribe the sound, or add words with “+ Word”." }));
    }
    words.forEach((w, i) => {
      const selected = i >= selFirst && i <= selLast && selFirst >= 0;
      const chip = el("span", {
        class: `tx-chip${selected ? " selected" : ""}${w.probability < 0.5 ? " low" : ""}`,
        "data-i": String(i),
        title: `${w.start.toFixed(2)}–${w.end.toFixed(2)}s${w.probability < 1 ? `, ${Math.round(w.probability * 100)}% sure` : ""}`,
        text: w.text.trim(),
      });
      textView.append(chip, document.createTextNode(" "));
    });

    // The selected word's numbers
    const w = words[selFirst];
    for (const input of [wordText, wordStart, wordEnd, startAtPlayhead, endAtPlayhead]) input.disabled = !w;
    if (w && document.activeElement !== wordText) wordText.value = selection().map(x => x.text.trim()).join(" ");
    if (w && document.activeElement !== wordStart) wordStart.value = w.start.toFixed(2);
    const last = words[selLast];
    if (last && document.activeElement !== wordEnd) wordEnd.value = last.end.toFixed(2);
    wordText.disabled = !w || selLast > selFirst;
    undoBtn.disabled = !history.length;
    splitBtn.disabled = !w || selLast > selFirst;
    mergeBtn.disabled = !w || selLast === selFirst;
    deleteBtn.disabled = !w;
    saveBtn.disabled = !dirty;

    if (pickOptions) {
      const sel = selection();
      pickPhrase.textContent = sel.length ? `“${sel.map(x => x.text.trim()).join(" ")}” at ${sel[0].start.toFixed(2)}s` : "—";
      pickUse.disabled = !sel.length;
    }
  }

  function fullRender() {
    drawWave();
    renderRuler();
    render();
  }

  // ---- playback
  async function ensureAudio() {
    if (!audioCtx) audioCtx = new AudioContext();
    if (audioCtx.state === "suspended") await audioCtx.resume();
  }

  function stopPlaying() {
    if (playing) {
      try { playing.source.stop(); } catch (_) {}
      playing = null;
    }
    cancelAnimationFrame(raf);
    playBtn.textContent = "▶ Play";
    for (const n of modal.querySelectorAll(".playing")) n.classList.remove("playing");
  }

  async function play(from, until = null) {
    stopPlaying();
    if (!audioBuffer) { status.textContent = "The sound could not be decoded, so it cannot be played here."; return; }
    await ensureAudio();
    const source = audioCtx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(audioCtx.destination);
    const offset = Math.max(0, Math.min(from, audioBuffer.duration));
    source.start(0, offset, until != null ? Math.max(0.05, until - offset) : undefined);
    playing = { source, startedAt: audioCtx.currentTime, offset };
    source.onended = () => { if (playing?.source === source) stopPlaying(); };
    playBtn.textContent = "■ Stop";
    const tick = () => {
      if (!playing) return;
      const t = playing.offset + (audioCtx.currentTime - playing.startedAt);
      showTime(t);
      raf = requestAnimationFrame(tick);
    };
    tick();
  }

  let lastPlayingIndex = -1;
  function showTime(t) {
    playhead.style.left = `${t * pxPerSec}px`;
    timeEl.textContent = fmt(t);
    const i = words.findIndex(w => t >= w.start && t < w.end);
    if (i !== lastPlayingIndex) {
      for (const n of modal.querySelectorAll(".playing")) n.classList.remove("playing");
      if (i >= 0) for (const n of modal.querySelectorAll(`[data-i="${i}"]`)) n.classList.add("playing");
      lastPlayingIndex = i;
    }
    if (playing) {
      const x = t * pxPerSec;
      if (x > track.scrollLeft + track.clientWidth - 40) track.scrollLeft = x - 80;
    }
  }

  function playheadTime() {
    return parseFloat(playhead.style.left || "0") / pxPerSec || 0;
  }

  // ---- editing
  function setTimes(i, start, end) {
    const w = words[i];
    const prevEnd = i > 0 ? words[i - 1].end : 0;
    const nextStart = i < words.length - 1 ? words[i + 1].start : duration();
    w.start = round3(Math.max(prevEnd, Math.min(start, end - 0.02)));
    w.end = round3(Math.min(nextStart, Math.max(end, w.start + 0.02)));
  }

  inner.addEventListener("pointerdown", ev => {
    const block = ev.target.closest(".tx-word");
    if (!block || ev.target.tagName === "INPUT") return;
    const i = Number(block.dataset.i);
    if (ev.shiftKey && selFirst >= 0) {
      select(Math.min(selFirst, i), Math.max(selLast, i));
      return;
    }
    if (!(i >= selFirst && i <= selLast)) select(i);
    const edge = ev.target.dataset.edge;
    const w = words[i];
    const x0 = ev.clientX, s0 = w.start, e0 = w.end;
    let moved = false;
    block.setPointerCapture(ev.pointerId);
    const onMove = e => {
      const dt = (e.clientX - x0) / pxPerSec;
      if (!moved && Math.abs(e.clientX - x0) < 3) return;
      if (!moved) { snapshot(); moved = true; }
      if (edge === "l") setTimes(i, s0 + dt, e0);
      else if (edge === "r") setTimes(i, s0, e0 + dt);
      else {
        const len = e0 - s0;
        const lo = i > 0 ? words[i - 1].end : 0;
        const hi = (i < words.length - 1 ? words[i + 1].start : duration()) - len;
        const s = Math.max(lo, Math.min(hi, s0 + dt));
        w.start = round3(s);
        w.end = round3(s + len);
      }
      block.style.left = `${w.start * pxPerSec}px`;
      block.style.width = `${Math.max(6, (w.end - w.start) * pxPerSec)}px`;
      wordStart.value = w.start.toFixed(2);
      wordEnd.value = w.end.toFixed(2);
    };
    const onUp = () => {
      block.removeEventListener("pointermove", onMove);
      block.removeEventListener("pointerup", onUp);
      if (moved) changed();
      else play(w.start, w.end);
    };
    block.addEventListener("pointermove", onMove);
    block.addEventListener("pointerup", onUp);
  });

  inner.addEventListener("dblclick", ev => {
    const block = ev.target.closest(".tx-word");
    if (!block) return;
    editingIndex = Number(block.dataset.i);
    render();
  });

  ruler.addEventListener("pointerdown", ev => {
    const r = inner.getBoundingClientRect();
    const t = Math.max(0, (ev.clientX - r.left) / pxPerSec);
    showTime(t);
    play(t);
  });

  textView.addEventListener("click", ev => {
    const chip = ev.target.closest(".tx-chip");
    if (!chip) return;
    const i = Number(chip.dataset.i);
    if (ev.shiftKey && selFirst >= 0) select(Math.min(selFirst, i), Math.max(selLast, i));
    else { select(i); play(words[i].start, words[i].end); }
  });
  textView.addEventListener("dblclick", ev => {
    const chip = ev.target.closest(".tx-chip");
    if (!chip) return;
    editingIndex = Number(chip.dataset.i);
    render();
  });

  wordText.addEventListener("change", () => {
    const w = words[selFirst];
    const text = wordText.value.trim();
    if (!w || !text || selLast > selFirst) return;
    snapshot();
    w.text = " " + text;
    w.probability = 1;
    changed();
  });
  const numberEdit = () => {
    if (selFirst < 0) return;
    snapshot();
    const s = parseFloat(wordStart.value), e = parseFloat(wordEnd.value);
    if (selLast === selFirst) setTimes(selFirst, isNaN(s) ? words[selFirst].start : s, isNaN(e) ? words[selFirst].end : e);
    else {
      if (!isNaN(s)) setTimes(selFirst, s, words[selFirst].end);
      if (!isNaN(e)) setTimes(selLast, words[selLast].start, e);
    }
    changed();
  };
  wordStart.addEventListener("change", numberEdit);
  wordEnd.addEventListener("change", numberEdit);
  startAtPlayhead.addEventListener("click", () => {
    if (selFirst < 0) return;
    snapshot();
    setTimes(selFirst, playheadTime(), words[selFirst].end);
    changed();
  });
  endAtPlayhead.addEventListener("click", () => {
    if (selLast < 0) return;
    snapshot();
    setTimes(selLast, words[selLast].start, playheadTime());
    changed();
  });

  undoBtn.addEventListener("click", undo);
  function undo() {
    if (!history.length) return;
    words = JSON.parse(history.pop());
    selFirst = Math.min(selFirst, words.length - 1);
    selLast = Math.min(Math.max(selLast, selFirst), words.length - 1);
    changed();
  }

  splitBtn.addEventListener("click", () => {
    const w = words[selFirst];
    if (!w) return;
    snapshot();
    const parts = w.text.trim().split(/\s+/);
    const mid = round3((w.start + w.end) / 2);
    const a = parts.length > 1 ? parts.slice(0, Math.ceil(parts.length / 2)).join(" ") : w.text.trim();
    const b = parts.length > 1 ? parts.slice(Math.ceil(parts.length / 2)).join(" ") : "…";
    words.splice(selFirst, 1,
      { text: " " + a, start: w.start, end: mid, probability: w.probability },
      { text: " " + b, start: mid, end: w.end, probability: w.probability });
    selLast = selFirst;
    changed();
  });

  mergeBtn.addEventListener("click", () => {
    if (selFirst < 0 || selLast === selFirst) return;
    snapshot();
    const group = selection();
    const merged = {
      text: " " + group.map(w => w.text.trim()).join(" "),
      start: group[0].start,
      end: group[group.length - 1].end,
      probability: Math.min(...group.map(w => w.probability)),
    };
    words.splice(selFirst, group.length, merged);
    selLast = selFirst;
    changed();
  });

  insertBtn.addEventListener("click", () => {
    snapshot();
    const i = selLast >= 0 ? selLast : words.length - 1;
    const start = i >= 0 ? words[i].end : playheadTime();
    const next = words[i + 1]?.start ?? duration();
    const end = Math.min(next, start + 0.4);
    if (end - start < 0.03) {
      history.pop();
      status.textContent = "No room after that word: shorten it or the next one first.";
      return;
    }
    words.splice(i + 1, 0, { text: " word", start: round3(start), end: round3(end), probability: 1 });
    selFirst = selLast = i + 1;
    editingIndex = i + 1;
    changed();
  });

  deleteBtn.addEventListener("click", deleteSelection);
  function deleteSelection() {
    if (selFirst < 0) return;
    snapshot();
    words.splice(selFirst, selLast - selFirst + 1);
    selFirst = selLast = Math.min(selFirst, words.length - 1);
    changed();
  }

  shiftBtn.addEventListener("click", () => {
    const dt = parseFloat(shiftInput.value);
    if (!dt) return;
    snapshot();
    for (const w of words) {
      w.start = round3(Math.max(0, w.start + dt));
      w.end = round3(Math.max(w.start + 0.02, w.end + dt));
    }
    changed();
  });

  zoomInput.addEventListener("input", () => {
    const center = (track.scrollLeft + track.clientWidth / 2) / pxPerSec;
    pxPerSec = Number(zoomInput.value);
    fullRender();
    track.scrollLeft = center * pxPerSec - track.clientWidth / 2;
  });
  track.addEventListener("wheel", ev => {
    if (!ev.ctrlKey) return;
    ev.preventDefault();
    zoomInput.value = String(Math.max(30, Math.min(600, pxPerSec * (ev.deltaY < 0 ? 1.15 : 1 / 1.15))));
    zoomInput.dispatchEvent(new Event("input"));
  }, { passive: false });

  playBtn.addEventListener("click", () => {
    if (playing) stopPlaying();
    else play(selFirst >= 0 ? words[selFirst].start : playheadTime());
  });

  retranscribeBtn.addEventListener("click", async () => {
    if (!retranscribe) return;
    if (dirty || words.length) {
      // Two clicks, rather than a browser confirm: the first arms it
      if (retranscribeBtn.dataset.armed !== "1") {
        retranscribeBtn.dataset.armed = "1";
        retranscribeBtn.textContent = "Replace my edits? Click again";
        setTimeout(() => { retranscribeBtn.dataset.armed = ""; retranscribeBtn.textContent = "Transcribe again"; }, 4000);
        return;
      }
    }
    retranscribeBtn.dataset.armed = "";
    retranscribeBtn.textContent = "Transcribe again";
    retranscribeBtn.disabled = true;
    try {
      const result = await retranscribe({
        model: modelSelect.value,
        language: langSelect.value,
        onStatus: text => { status.textContent = text; },
      });
      if (result) {
        snapshot();
        loadTranscript(result.json);
        // What Whisper wrote is already saved beside the sound
        dirty = false;
        status.textContent = `Transcribed with Whisper ${result.model} on ${result.device === "webgpu" ? "the GPU (WebGPU)" : "the CPU"} and saved`;
        fullRender();
      }
    } catch (error) {
      status.textContent = `Whisper failed: ${error?.message || error}`;
    } finally {
      retranscribeBtn.disabled = false;
    }
  });

  saveBtn.addEventListener("click", save);
  async function save() {
    if (!path) return false;
    const text = transcriptJson({
      words: words.map(w => [w.text, w.start, w.end, Math.round(w.probability * 1000) / 1000]),
      language: meta.language,
      duration: round3(duration()),
    }, meta.sourceSha256);
    saveBtn.disabled = true;
    try {
      await onSave?.(path, text);
      dirty = false;
      status.textContent = `Saved ${path}`;
      return true;
    } catch (error) {
      status.textContent = `Could not save: ${error?.message || error}`;
      saveBtn.disabled = false;
      return false;
    }
  }

  pickUse.addEventListener("click", async () => {
    if (!pickOptions || selFirst < 0) return;
    if (dirty && !(await save())) return;
    const { phrase, occurrence } = phraseOccurrence(words, selFirst, selLast);
    const done = pickOptions.onPick;
    const at = words[selFirst].start;
    close(true);
    done?.({ phrase, occurrence, time: at });
  });

  closeBtn.addEventListener("click", () => close());
  modal.addEventListener("pointerdown", ev => { if (ev.target === modal) close(); });

  function onKey(ev) {
    if (!modal.classList.contains("open")) return;
    const typing = ev.target instanceof HTMLInputElement || ev.target instanceof HTMLSelectElement;
    if (ev.key === "Escape") { ev.preventDefault(); ev.stopPropagation(); close(); return; }
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "s") { ev.preventDefault(); ev.stopPropagation(); save(); return; }
    if (typing) return;
    ev.stopPropagation();
    if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "z") { ev.preventDefault(); undo(); }
    else if (ev.code === "Space") { ev.preventDefault(); playBtn.click(); }
    else if (ev.key === "ArrowRight") { ev.preventDefault(); select(Math.min(words.length - 1, selLast + 1)); }
    else if (ev.key === "ArrowLeft") { ev.preventDefault(); select(Math.max(0, selFirst - 1)); }
    else if (ev.key === "Delete" || ev.key === "Backspace") { ev.preventDefault(); deleteSelection(); }
    else if (ev.key === "Enter" && selFirst >= 0) { ev.preventDefault(); editingIndex = selFirst; render(); }
  }

  // ---- open / close
  function loadTranscript(text) {
    if (!text) { words = []; return; }
    const parsed = parseTranscriptJson(text);
    words = parsed.words.map(w => ({ ...w }));
    meta = { language: parsed.language, duration: parsed.duration, sourceSha256: parsed.sourceSha256 || meta.sourceSha256 };
  }

  async function decodeAudio(bytes) {
    audioBuffer = null;
    peaks = null;
    if (!bytes) return;
    try {
      await ensureAudio();
      const copy = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
      audioBuffer = await audioCtx.decodeAudioData(copy);
      // A peak every 10 ms, for drawing at any zoom
      const rate = 100;
      const ch = audioBuffer.getChannelData(0);
      const per = Math.max(1, Math.floor(audioBuffer.sampleRate / rate));
      const data = new Float32Array(Math.ceil(ch.length / per));
      for (let i = 0; i < data.length; i++) {
        let p = 0;
        for (let j = i * per; j < Math.min(ch.length, (i + 1) * per); j++) p = Math.max(p, Math.abs(ch[j]));
        data[i] = p;
      }
      let max = 0;
      for (const p of data) max = Math.max(max, p);
      if (max > 0) for (let i = 0; i < data.length; i++) data[i] /= max;
      peaks = { rate, data };
    } catch (error) {
      console.warn("[transcript editor] could not decode the sound", error);
    }
  }

  /**
   * title         heading, the sound's name
   * audioBytes    the sound file's bytes (for the waveform and playback)
   * transcriptText  NAME.transcript.json's text, or null for none yet
   * transcriptPath  where it is saved
   * sourceSha256    the sound's hash, for a transcript written from scratch
   * onRetranscribe  ({ model, language, onStatus }) => { json, model, device } | null
   * pick            { onPick({ phrase, occurrence, time }), label } to choose words for a step
   * settings        { model, language } preselected
   */
  async function open({ title: heading, audioBytes, transcriptText, transcriptPath, sourceSha256, onRetranscribe, pick, settings } = {}) {
    title.textContent = heading || "Transcript";
    path = transcriptPath;
    retranscribe = onRetranscribe || null;
    retranscribeBtn.hidden = !retranscribe;
    modelSelect.hidden = langSelect.hidden = !retranscribe;
    if (settings?.model) modelSelect.value = settings.model;
    if (settings?.language != null) langSelect.value = settings.language;
    pickOptions = pick || null;
    modal.classList.toggle("picking", !!pick);
    if (pick?.label) pickUse.textContent = pick.label;
    meta = { language: null, duration: 0, sourceSha256: sourceSha256 || null };
    history.length = 0;
    dirty = false;
    loadTranscript(transcriptText);
    selFirst = selLast = words.length ? 0 : -1;
    status.textContent = transcriptText ? "" : "No transcript yet: transcribe the sound first.";
    modal.classList.add("open");
    window.addEventListener("keydown", onKey, true);
    await decodeAudio(audioBytes);
    pxPerSec = Number(zoomInput.value);
    fullRender();
    showTime(0);
    track.scrollLeft = 0;
  }

  function close(force = false) {
    if (dirty && !force && closeBtn.dataset.armed !== "1") {
      closeBtn.dataset.armed = "1";
      closeBtn.textContent = "Discard edits? Click again";
      setTimeout(() => { closeBtn.dataset.armed = ""; closeBtn.textContent = "Close"; }, 4000);
      return;
    }
    closeBtn.dataset.armed = "";
    closeBtn.textContent = "Close";
    stopPlaying();
    modal.classList.remove("open");
    window.removeEventListener("keydown", onKey, true);
    if (pickOptions && !force) pickOptions.onCancel?.();
    pickOptions = null;
  }

  return { open, close, isOpen: () => modal.classList.contains("open") };
}
