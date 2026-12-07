// Recording narration from the microphone, in the editor: a dialog that records through a
// chain of filters (high-pass, noise gate, compressor, gain, limiter, plus the browser's own
// noise suppression, echo cancellation and auto gain), shows the level as it goes, and hands
// back a WAV file to add to the project's files, transcribe, and add to the scene.
//
//   const recorder = createMicRecorder({ onSave: async ({ name, bytes, transcribe, addToScene }) => … });
//   recorder.open({ suggestedName: "narration_1.wav" });

const SETTINGS_KEY = "datacut-editor:mic:v1";

export const DEFAULT_MIC_SETTINGS = {
  deviceId: "",
  noiseSuppression: true,
  echoCancellation: false,
  autoGainControl: false,
  highpass: true, highpassHz: 80,
  gate: true, gateThresholdDb: -50, gateReleaseMs: 180, gateRangeDb: -60,
  compressor: true, compThresholdDb: -24, compRatio: 3,
  gainDb: 0,
  limiter: true,
  trimSilence: true,
  normalize: true,
  monitor: false,
  transcribe: true,
  addToScene: true,
};

export function loadMicSettings() {
  try {
    return { ...DEFAULT_MIC_SETTINGS, ...JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}") };
  } catch (_) {
    return { ...DEFAULT_MIC_SETTINGS };
  }
}

function saveMicSettings(settings) {
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); } catch (_) {}
}

// ---------------------------------------------------------------------------
// Audio processing: a worklet with the noise gate and the recorder
// ---------------------------------------------------------------------------

const WORKLET_SOURCE = `
const dbToGain = db => Math.pow(10, db / 20);

// A noise gate: opens when the level passes the threshold, holds, then closes over the
// release time down to the range (-60 dB, nearly silent), so breaths and room hum between
// phrases go away without chopping the ends of words
class DataCutGate extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [
      { name: "threshold", defaultValue: -50, minValue: -100, maxValue: 0 },
      { name: "release", defaultValue: 180, minValue: 10, maxValue: 2000 },
      { name: "range", defaultValue: -60, minValue: -100, maxValue: 0 },
      { name: "enabled", defaultValue: 1, minValue: 0, maxValue: 1 },
    ];
  }
  constructor() {
    super();
    this.env = 0;
    this.gain = 1;
    this.hold = 0;
    this.frames = 0;
  }
  process(inputs, outputs, params) {
    const input = inputs[0], output = outputs[0];
    if (!input || !input.length) return true;
    const enabled = params.enabled[0] >= 0.5;
    const threshold = dbToGain(params.threshold[0]);
    const floor = dbToGain(params.range[0]);
    const attackCoef = Math.exp(-1 / (0.002 * sampleRate));
    const releaseCoef = Math.exp(-1 / ((params.release[0] / 1000) * sampleRate));
    const envCoef = Math.exp(-1 / (0.01 * sampleRate));
    const holdSamples = 0.05 * sampleRate;
    const n = input[0].length;
    let peak = 0;
    for (let i = 0; i < n; i++) {
      let x = 0;
      for (let c = 0; c < input.length; c++) x = Math.max(x, Math.abs(input[c][i]));
      peak = Math.max(peak, x);
      this.env = x > this.env ? x : envCoef * this.env + (1 - envCoef) * x;
      let target = 1;
      if (enabled) {
        if (this.env >= threshold) { this.hold = holdSamples; target = 1; }
        else if (this.hold > 0) { this.hold--; target = 1; }
        else target = floor;
      }
      const coef = target > this.gain ? attackCoef : releaseCoef;
      this.gain = coef * this.gain + (1 - coef) * target;
      for (let c = 0; c < output.length; c++) {
        output[c][i] = (input[c] || input[0])[i] * this.gain;
      }
    }
    if ((this.frames += n) >= sampleRate / 30) {
      this.frames = 0;
      this.port.postMessage({ level: peak, open: this.gain > 0.5 });
    }
    return true;
  }
}
registerProcessor("datacut-gate", DataCutGate);

// Hands what it hears to the page, mono, while recording
class DataCutRecorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.recording = false;
    this.frames = 0;
    this.peak = 0;
    this.port.onmessage = ev => { this.recording = !!ev.data.recording; };
  }
  process(inputs) {
    const input = inputs[0];
    if (input && input.length) {
      const n = input[0].length;
      const mono = new Float32Array(n);
      for (let c = 0; c < input.length; c++) {
        const ch = input[c];
        for (let i = 0; i < n; i++) mono[i] += ch[i] / input.length;
      }
      for (let i = 0; i < n; i++) this.peak = Math.max(this.peak, Math.abs(mono[i]));
      if (this.recording) this.port.postMessage({ samples: mono }, [mono.buffer]);
      if ((this.frames += n) >= sampleRate / 30) {
        this.port.postMessage({ level: this.peak });
        this.frames = 0;
        this.peak = 0;
      }
    }
    return true;
  }
}
registerProcessor("datacut-recorder", DataCutRecorder);
`;

const dbToGain = db => Math.pow(10, db / 20);
const gainToDb = g => (g > 0 ? 20 * Math.log10(g) : -Infinity);

/** Mono float samples as a 16-bit PCM WAV file */
export function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const text = (offset, s) => { for (let i = 0; i < s.length; i++) view.setUint8(offset + i, s.charCodeAt(i)); };
  text(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  text(8, "WAVE");
  text(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  text(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Uint8Array(buffer);
}

/** Without the silence before the first sound and after the last, keeping `padding` seconds */
export function trimSilence(samples, sampleRate, { thresholdDb = -45, padding = 0.15 } = {}) {
  const threshold = dbToGain(thresholdDb);
  const window = Math.max(1, Math.round(sampleRate * 0.01));
  let first = -1, last = -1;
  for (let i = 0; i < samples.length; i += window) {
    let peak = 0;
    for (let j = i; j < Math.min(samples.length, i + window); j++) peak = Math.max(peak, Math.abs(samples[j]));
    if (peak >= threshold) {
      if (first < 0) first = i;
      last = Math.min(samples.length, i + window);
    }
  }
  if (first < 0) return samples;
  const pad = Math.round(padding * sampleRate);
  return samples.slice(Math.max(0, first - pad), Math.min(samples.length, last + pad));
}

/** Scaled so the loudest sample sits at `peakDb` (-1 dBFS) */
export function normalize(samples, peakDb = -1) {
  let peak = 0;
  for (let i = 0; i < samples.length; i++) peak = Math.max(peak, Math.abs(samples[i]));
  if (peak < 1e-6) return samples;
  const k = dbToGain(peakDb) / peak;
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) out[i] = samples[i] * k;
  return out;
}

// ---------------------------------------------------------------------------
// The dialog
// ---------------------------------------------------------------------------

const STYLE = `
#mic-modal { position: fixed; inset: 0; z-index: 4000; display: none; align-items: center; justify-content: center; background: rgba(3,6,12,0.66); backdrop-filter: blur(3px); }
#mic-modal.open { display: flex; }
#mic-modal .mic-card { width: min(720px, 94vw); max-height: 92vh; overflow: auto; background: var(--panel); border: 1px solid var(--line-strong); border-radius: var(--radius-lg); box-shadow: var(--shadow-lg); padding: 18px 20px; color: var(--text); font-size: 13px; }
#mic-modal header { display: flex; align-items: center; gap: 10px; margin-bottom: 12px; }
#mic-modal header h2 { font-size: 16px; margin: 0; flex: 1; }
#mic-modal .mic-row { display: flex; align-items: center; gap: 10px; margin: 8px 0; flex-wrap: wrap; }
#mic-modal select, #mic-modal input[type=text] { background: var(--surface); color: var(--text); border: 1px solid var(--line-strong); border-radius: var(--radius-sm); padding: 5px 8px; font: inherit; }
#mic-modal .mic-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px 16px; margin: 10px 0; }
#mic-modal fieldset { border: 1px solid var(--line); border-radius: var(--radius); padding: 8px 10px; margin: 0; }
#mic-modal legend { color: var(--muted); padding: 0 4px; font-size: 11.5px; text-transform: uppercase; letter-spacing: .04em; }
#mic-modal label.mic-check { display: flex; align-items: center; gap: 6px; cursor: pointer; }
#mic-modal .mic-slider { display: grid; grid-template-columns: 92px 1fr 62px; align-items: center; gap: 8px; margin-top: 6px; color: var(--muted); }
#mic-modal .mic-slider output { text-align: right; color: var(--text); font-variant-numeric: tabular-nums; }
#mic-modal input[type=range] { width: 100%; accent-color: var(--accent); }
#mic-modal .mic-meter { position: relative; height: 14px; flex: 1; min-width: 200px; background: var(--surface); border-radius: 999px; overflow: hidden; border: 1px solid var(--line); }
#mic-modal .mic-meter-fill { position: absolute; inset: 0 auto 0 0; width: 0; background: linear-gradient(90deg, #34d399 0%, #34d399 70%, #fbbf24 85%, #f43f5e 100%); transition: width 50ms linear; }
#mic-modal .mic-meter-threshold { position: absolute; top: -2px; bottom: -2px; width: 2px; background: #f8fafc; opacity: .7; }
#mic-modal .mic-gate { font-size: 11px; padding: 2px 7px; border-radius: 999px; background: var(--surface); color: var(--muted); }
#mic-modal .mic-gate.open { background: rgba(52,211,153,.16); color: var(--emerald); }
#mic-modal .mic-actions { display: flex; gap: 8px; justify-content: flex-end; margin-top: 14px; flex-wrap: wrap; }
#mic-modal button { font: inherit; }
#mic-modal .mic-record { display: inline-flex; align-items: center; gap: 8px; }
#mic-modal .mic-record .dot { width: 10px; height: 10px; border-radius: 50%; background: var(--danger); }
#mic-modal .mic-record.recording .dot { animation: mic-pulse 1s infinite; }
@keyframes mic-pulse { 50% { opacity: .25; } }
#mic-modal .mic-time { font-variant-numeric: tabular-nums; color: var(--muted); min-width: 48px; }
#mic-modal canvas.mic-wave { width: 100%; height: 70px; background: var(--bg-elevated); border-radius: var(--radius); border: 1px solid var(--line); display: block; }
#mic-modal .mic-error { color: var(--danger); margin: 6px 0; }
#mic-modal .mic-hint { color: var(--muted); font-size: 12px; }
`;

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const child of [].concat(children)) if (child) node.append(child);
  return node;
}

export function createMicRecorder({ onSave, getUserMedia = c => navigator.mediaDevices.getUserMedia(c) } = {}) {
  if (!document.getElementById("mic-recorder-style")) {
    document.head.append(el("style", { id: "mic-recorder-style", text: STYLE }));
  }
  const settings = loadMicSettings();
  let ctx = null, stream = null, nodes = null, workletReady = null;
  let chunks = [], recordedFrames = 0, recording = false, recordStart = 0, timer = null;
  let take = null;   // { samples: Float32Array, sampleRate }
  let playback = null;

  // ---- markup
  const deviceSelect = el("select", { "aria-label": "Microphone" });
  const meterFill = el("div", { class: "mic-meter-fill" });
  const meterThreshold = el("div", { class: "mic-meter-threshold" });
  const meter = el("div", { class: "mic-meter", title: "Input level after the filters; the white line is the gate's threshold" }, [meterFill, meterThreshold]);
  const gateBadge = el("span", { class: "mic-gate", text: "gate" });
  const errorEl = el("div", { class: "mic-error", hidden: "" });
  const recordBtn = el("button", { type: "button", class: "primary mic-record" }, [el("span", { class: "dot" }), el("span", { text: "Record" })]);
  const timeEl = el("span", { class: "mic-time", text: "0:00" });
  const wave = el("canvas", { class: "mic-wave", width: "1200", height: "140", hidden: "" });
  const playBtn = el("button", { type: "button", text: "Play take", disabled: "" });
  const nameInput = el("input", { type: "text", value: "narration_1.wav", "aria-label": "File name", size: "24" });
  const saveBtn = el("button", { type: "button", class: "primary", text: "Save to project", disabled: "" });
  const cancelBtn = el("button", { type: "button", text: "Close" });

  function check(key, label, title) {
    const input = el("input", { type: "checkbox" });
    input.checked = !!settings[key];
    input.addEventListener("change", () => {
      settings[key] = input.checked;
      saveMicSettings(settings);
      applySettings(["noiseSuppression", "echoCancellation", "autoGainControl", "deviceId"].includes(key));
    });
    return el("label", { class: "mic-check", title: title || "" }, [input, el("span", { text: label })]);
  }

  function slider(key, label, min, max, step, unit) {
    const input = el("input", { type: "range", min: String(min), max: String(max), step: String(step) });
    input.value = String(settings[key]);
    const out = el("output", { text: `${settings[key]} ${unit}` });
    input.addEventListener("input", () => {
      settings[key] = Number(input.value);
      out.textContent = `${settings[key]} ${unit}`;
      saveMicSettings(settings);
      applySettings(false);
    });
    return el("div", { class: "mic-slider" }, [el("span", { text: label }), input, out]);
  }

  const card = el("div", { class: "mic-card", role: "dialog", "aria-modal": "true", "aria-labelledby": "mic-title" }, [
    el("header", {}, [el("h2", { id: "mic-title", text: "Record narration" })]),
    el("div", { class: "mic-row" }, [el("span", { text: "Microphone" }), deviceSelect]),
    el("div", { class: "mic-row" }, [meter, gateBadge]),
    errorEl,
    el("div", { class: "mic-grid" }, [
      el("fieldset", {}, [
        el("legend", { text: "Browser" }),
        check("noiseSuppression", "Noise suppression", "The browser's own noise suppression, before everything else"),
        check("echoCancellation", "Echo cancellation", "Removes what your speakers play from the recording"),
        check("autoGainControl", "Auto gain", "The browser adjusts the microphone's level as you speak"),
        check("monitor", "Hear yourself", "Plays the filtered input through your speakers (use headphones)"),
      ]),
      el("fieldset", {}, [
        el("legend", { text: "Noise gate" }),
        check("gate", "Gate on", "Silences what is quieter than the threshold: hum, breaths, the room"),
        slider("gateThresholdDb", "Threshold", -90, -10, 1, "dB"),
        slider("gateReleaseMs", "Release", 20, 800, 10, "ms"),
      ]),
      el("fieldset", {}, [
        el("legend", { text: "Tone" }),
        check("highpass", "High-pass (rumble)", "Cuts what is lower than the voice: desk knocks, traffic, wind"),
        slider("highpassHz", "Cutoff", 40, 200, 5, "Hz"),
        slider("gainDb", "Gain", -12, 24, 1, "dB"),
      ]),
      el("fieldset", {}, [
        el("legend", { text: "Dynamics" }),
        check("compressor", "Compressor", "Evens out loud and quiet words"),
        slider("compThresholdDb", "Threshold", -50, 0, 1, "dB"),
        slider("compRatio", "Ratio", 1, 12, 0.5, ": 1"),
        check("limiter", "Limiter", "Never clips, whatever the peaks"),
      ]),
    ]),
    el("div", { class: "mic-row" }, [recordBtn, timeEl, el("span", { class: "mic-hint", text: "Space starts and stops recording" })]),
    wave,
    el("div", { class: "mic-row" }, [
      playBtn,
      check("trimSilence", "Trim silence at the ends"),
      check("normalize", "Normalize to −1 dB"),
    ]),
    el("div", { class: "mic-row" }, [
      el("span", { text: "Save as" }), nameInput,
      check("transcribe", "Transcribe (Whisper)", "Writes NAME.transcript.json beside it, for wait_for_word and subtitles"),
      check("addToScene", "Add to the scene", "Adds self.add_sound(..., voice=True) to the scene"),
    ]),
    el("div", { class: "mic-actions" }, [cancelBtn, saveBtn]),
  ]);
  const modal = el("div", { id: "mic-modal" }, [card]);
  document.body.append(modal);

  // ---- audio graph
  function constraints() {
    return {
      audio: {
        deviceId: settings.deviceId ? { exact: settings.deviceId } : undefined,
        noiseSuppression: settings.noiseSuppression,
        echoCancellation: settings.echoCancellation,
        autoGainControl: settings.autoGainControl,
        channelCount: 1,
      },
    };
  }

  async function ensureContext() {
    if (!ctx) {
      ctx = new AudioContext({ latencyHint: "interactive" });
      const url = URL.createObjectURL(new Blob([WORKLET_SOURCE], { type: "text/javascript" }));
      workletReady = ctx.audioWorklet.addModule(url).finally(() => URL.revokeObjectURL(url));
    }
    await workletReady;
    if (ctx.state === "suspended") await ctx.resume();
    return ctx;
  }

  async function startStream() {
    stopStream();
    errorEl.hidden = true;
    try {
      await ensureContext();
      stream = await getUserMedia(constraints());
    } catch (error) {
      errorEl.hidden = false;
      errorEl.textContent = error?.name === "NotAllowedError"
        ? "The browser did not allow the microphone. Allow it from the address bar and try again."
        : `The microphone could not be opened: ${error?.message || error}`;
      recordBtn.disabled = true;
      return;
    }
    recordBtn.disabled = false;
    const source = ctx.createMediaStreamSource(stream);
    const highpass = ctx.createBiquadFilter();
    highpass.type = "highpass";
    const gate = new AudioWorkletNode(ctx, "datacut-gate");
    const compressor = ctx.createDynamicsCompressor();
    compressor.attack.value = 0.005;
    compressor.release.value = 0.12;
    compressor.knee.value = 6;
    const gain = ctx.createGain();
    const limiter = ctx.createDynamicsCompressor();
    limiter.threshold.value = -1;
    limiter.knee.value = 0;
    limiter.ratio.value = 20;
    limiter.attack.value = 0.001;
    limiter.release.value = 0.05;
    const recorder = new AudioWorkletNode(ctx, "datacut-recorder");
    const monitor = ctx.createGain();
    // A recorder node must reach the destination to be run; at zero gain it is silent
    const sink = ctx.createGain();
    sink.gain.value = 0;
    nodes = { source, highpass, gate, compressor, gain, limiter, recorder, monitor, sink };
    gate.port.onmessage = ev => {
      gateBadge.classList.toggle("open", !!ev.data.open || !settings.gate);
      gateBadge.textContent = !settings.gate ? "gate off" : ev.data.open ? "gate open" : "gate closed";
    };
    recorder.port.onmessage = ev => {
      if (ev.data.samples) {
        chunks.push(ev.data.samples);
        recordedFrames += ev.data.samples.length;
      } else if (ev.data.level != null) {
        showLevel(ev.data.level);
      }
    };
    wire();
    applySettings(false);
    await listDevices();
  }

  // source → [high-pass] → gate → [compressor] → gain → [limiter] → recorder, monitor
  function wire() {
    const n = nodes;
    for (const node of Object.values(n)) { try { node.disconnect(); } catch (_) {} }
    let at = n.source;
    if (settings.highpass) { at.connect(n.highpass); at = n.highpass; }
    at.connect(n.gate); at = n.gate;
    if (settings.compressor) { at.connect(n.compressor); at = n.compressor; }
    at.connect(n.gain); at = n.gain;
    if (settings.limiter) { at.connect(n.limiter); at = n.limiter; }
    at.connect(n.recorder);
    n.recorder.connect(n.sink);
    n.sink.connect(ctx.destination);
    at.connect(n.monitor);
    n.monitor.connect(ctx.destination);
  }

  let wiredWith = "";
  function applySettings(restartStream) {
    if (restartStream) {
      if (!recording) startStream();
      return;
    }
    if (!nodes) return;
    const shape = [settings.highpass, settings.compressor, settings.limiter].join();
    if (shape !== wiredWith) { wiredWith = shape; wire(); }
    const t = ctx.currentTime;
    nodes.highpass.frequency.setTargetAtTime(settings.highpassHz, t, 0.02);
    nodes.gate.parameters.get("enabled").setValueAtTime(settings.gate ? 1 : 0, t);
    nodes.gate.parameters.get("threshold").setValueAtTime(settings.gateThresholdDb, t);
    nodes.gate.parameters.get("release").setValueAtTime(settings.gateReleaseMs, t);
    nodes.gate.parameters.get("range").setValueAtTime(settings.gateRangeDb, t);
    nodes.compressor.threshold.setValueAtTime(settings.compThresholdDb, t);
    nodes.compressor.ratio.setValueAtTime(settings.compRatio, t);
    nodes.gain.gain.setTargetAtTime(dbToGain(settings.gainDb), t, 0.02);
    nodes.monitor.gain.setTargetAtTime(settings.monitor ? 1 : 0, t, 0.02);
    meterThreshold.hidden = !settings.gate;
    meterThreshold.style.left = `${levelToPct(dbToGain(settings.gateThresholdDb))}%`;
  }

  function levelToPct(level) {
    // -60 dB .. 0 dB across the meter
    const db = Math.max(-60, Math.min(0, gainToDb(level)));
    return ((db + 60) / 60) * 100;
  }

  function showLevel(level) {
    meterFill.style.width = `${levelToPct(level)}%`;
  }

  function stopStream() {
    if (nodes) {
      for (const node of Object.values(nodes)) { try { node.disconnect(); } catch (_) {} }
      nodes = null;
      wiredWith = "";
    }
    stream?.getTracks().forEach(t => t.stop());
    stream = null;
  }

  async function listDevices() {
    try {
      const devices = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "audioinput");
      deviceSelect.replaceChildren(el("option", { value: "", text: "Default microphone" }));
      devices.forEach((d, i) => {
        if (!d.deviceId || d.deviceId === "default") return;
        const opt = el("option", { value: d.deviceId, text: d.label || `Microphone ${i + 1}` });
        deviceSelect.append(opt);
      });
      deviceSelect.value = settings.deviceId || "";
    } catch (_) {}
  }

  deviceSelect.addEventListener("change", () => {
    settings.deviceId = deviceSelect.value;
    saveMicSettings(settings);
    applySettings(true);
  });

  // ---- recording
  function formatTime(seconds) {
    const s = Math.floor(seconds);
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  }

  function startRecording() {
    if (!nodes) return;
    stopPlayback();
    chunks = [];
    recordedFrames = 0;
    recording = true;
    recordStart = performance.now();
    nodes.recorder.port.postMessage({ recording: true });
    recordBtn.classList.add("recording");
    recordBtn.lastChild.textContent = "Stop";
    saveBtn.disabled = true;
    playBtn.disabled = true;
    deviceSelect.disabled = true;
    timer = setInterval(() => { timeEl.textContent = formatTime((performance.now() - recordStart) / 1000); }, 200);
  }

  function stopRecording() {
    if (!recording) return;
    recording = false;
    nodes?.recorder.port.postMessage({ recording: false });
    clearInterval(timer);
    recordBtn.classList.remove("recording");
    recordBtn.lastChild.textContent = "Record again";
    deviceSelect.disabled = false;
    // The last chunks are still on their way from the worklet
    setTimeout(() => {
      const samples = new Float32Array(recordedFrames);
      let at = 0;
      for (const c of chunks) { samples.set(c, at); at += c.length; }
      chunks = [];
      take = { samples, sampleRate: ctx.sampleRate };
      timeEl.textContent = formatTime(samples.length / ctx.sampleRate);
      drawWave(processedTake());
      const ok = samples.length > ctx.sampleRate * 0.2;
      saveBtn.disabled = !ok;
      playBtn.disabled = !ok;
    }, 150);
  }

  function processedTake() {
    if (!take) return null;
    let samples = take.samples;
    if (settings.trimSilence) samples = trimSilence(samples, take.sampleRate);
    if (settings.normalize) samples = normalize(samples, -1);
    return { samples, sampleRate: take.sampleRate };
  }

  function drawWave(processed) {
    wave.hidden = !processed;
    if (!processed) return;
    const g = wave.getContext("2d");
    const { width, height } = wave;
    g.clearRect(0, 0, width, height);
    g.fillStyle = "#528bff";
    const { samples } = processed;
    const step = Math.max(1, Math.floor(samples.length / width));
    for (let x = 0; x < width; x++) {
      let lo = 0, hi = 0;
      for (let i = x * step; i < Math.min(samples.length, (x + 1) * step); i++) {
        lo = Math.min(lo, samples[i]);
        hi = Math.max(hi, samples[i]);
      }
      g.fillRect(x, height / 2 - hi * height / 2, 1, Math.max(1, (hi - lo) * height / 2));
    }
  }

  function stopPlayback() {
    try { playback?.stop(); } catch (_) {}
    playback = null;
    playBtn.textContent = "Play take";
  }

  playBtn.addEventListener("click", async () => {
    if (playback) { stopPlayback(); return; }
    const processed = processedTake();
    if (!processed) return;
    await ensureContext();
    const buffer = ctx.createBuffer(1, processed.samples.length, processed.sampleRate);
    buffer.copyToChannel(processed.samples, 0);
    playback = ctx.createBufferSource();
    playback.buffer = buffer;
    playback.connect(ctx.destination);
    playback.onended = () => stopPlayback();
    playback.start();
    playBtn.textContent = "Stop";
  });

  recordBtn.addEventListener("click", () => (recording ? stopRecording() : startRecording()));

  // Trim and normalize redraw the take as they change
  for (const input of card.querySelectorAll(".mic-row input[type=checkbox]")) {
    input.addEventListener("change", () => drawWave(processedTake()));
  }

  saveBtn.addEventListener("click", async () => {
    const processed = processedTake();
    if (!processed) return;
    let name = nameInput.value.trim().replace(/[\\/:*?"<>|]+/g, "_") || "narration.wav";
    if (!/\.wav$/i.test(name)) name += ".wav";
    saveBtn.disabled = true;
    try {
      await onSave?.({
        name,
        bytes: encodeWav(processed.samples, processed.sampleRate),
        duration: processed.samples.length / processed.sampleRate,
        transcribe: settings.transcribe,
        addToScene: settings.addToScene,
      });
      close();
    } catch (error) {
      errorEl.hidden = false;
      errorEl.textContent = `Could not save the recording: ${error?.message || error}`;
      saveBtn.disabled = false;
    }
  });

  function onKey(ev) {
    if (!modal.classList.contains("open")) return;
    if (ev.key === "Escape") { ev.preventDefault(); ev.stopPropagation(); close(); }
    else if (ev.code === "Space" && !(ev.target instanceof HTMLInputElement && ev.target.type === "text") && !(ev.target instanceof HTMLSelectElement)) {
      ev.preventDefault();
      ev.stopPropagation();
      if (!recordBtn.disabled) recordBtn.click();
    }
  }

  cancelBtn.addEventListener("click", () => close());
  modal.addEventListener("click", ev => { if (ev.target === modal) close(); });

  async function open({ suggestedName } = {}) {
    if (suggestedName) nameInput.value = suggestedName;
    take = null;
    wave.hidden = true;
    saveBtn.disabled = true;
    playBtn.disabled = true;
    timeEl.textContent = "0:00";
    recordBtn.lastChild.textContent = "Record";
    modal.classList.add("open");
    window.addEventListener("keydown", onKey, true);
    await startStream();
    recordBtn.focus();
  }

  function close() {
    if (recording) stopRecording();
    stopPlayback();
    stopStream();
    modal.classList.remove("open");
    window.removeEventListener("keydown", onKey, true);
    if (ctx) { ctx.close().catch(() => {}); ctx = null; workletReady = null; }
  }

  return { open, close, isOpen: () => modal.classList.contains("open") };
}
