// Transcribing narration in the editor: Whisper on WebGPU (WebAssembly where the browser has
// no WebGPU) in a worker, see whisper_worker.js. What it writes is what
// `python -m datacut.transcribe` writes on the desktop, NAME.transcript.json beside the sound,
// so a scene reads it with no change: voice.at("word"), wait_for_word, Subtitles.

const SETTINGS_KEY = "datacut-editor:whisper:v1";

// The models offered, smallest first: what they cost to download the first time, roughly
export const WHISPER_MODELS = [
  { id: "tiny", label: "Tiny", size: "~75 MB", note: "fastest, rough" },
  { id: "base", label: "Base", size: "~150 MB", note: "fast" },
  { id: "small", label: "Small", size: "~300 MB", note: "good balance" },
  { id: "large-v3-turbo", label: "Large v3 Turbo", size: "~1 GB", note: "most accurate, needs WebGPU" },
];

// Languages Whisper is most often asked for. There is no "detect": Whisper in the browser
// takes an unnamed language for English, and turns other speech into English, so a language
// is always named, the browser's own unless chosen
export const WHISPER_LANGUAGES = [
  ["es", "Español"], ["en", "English"], ["pt", "Português"], ["fr", "Français"],
  ["de", "Deutsch"], ["it", "Italiano"], ["ja", "日本語"], ["zh", "中文"], ["ko", "한국어"],
  ["ru", "Русский"], ["ar", "العربية"], ["hi", "हिन्दी"],
];

/** The browser's language, "es" for es-CL: what narration is taken to be in unless told */
export function defaultLanguage() {
  const code = String(navigator.language || "en").toLowerCase().split("-")[0];
  return /^[a-z]{2,3}$/.test(code) ? code : "en";
}

export function loadWhisperSettings() {
  try {
    return { model: null, language: "", ...JSON.parse(localStorage.getItem(SETTINGS_KEY) || "{}") };
  } catch (_) {
    return { model: null, language: "" };
  }
}

export function saveWhisperSettings(settings) {
  try { localStorage.setItem(SETTINGS_KEY, JSON.stringify(settings)); } catch (_) {}
}

/** overview1.wav -> overview1.transcript.json, beside it */
export function transcriptPathFor(audioPath) {
  const slash = audioPath.lastIndexOf("/");
  const dot = audioPath.lastIndexOf(".");
  const stem = dot > slash ? audioPath.slice(0, dot) : audioPath;
  return stem + ".transcript.json";
}

export function isAudioPath(path) {
  return /\.(wav|mp3|ogg|oga|flac|m4a|aac|opus|webm)$/i.test(String(path || ""));
}

export async function sha256Hex(bytes) {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2, "0")).join("");
}

/** Any audio the browser decodes, as Whisper wants it: 16 kHz mono float samples */
export async function decodeTo16kMono(bytes) {
  const buffer = bytes instanceof ArrayBuffer ? bytes.slice(0) : bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
  const probe = new OfflineAudioContext(1, 1, 16000);
  const decoded = await probe.decodeAudioData(buffer);
  const length = Math.max(1, Math.ceil(decoded.duration * 16000));
  const offline = new OfflineAudioContext(1, length, 16000);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const rendered = await offline.startRendering();
  return rendered.getChannelData(0);
}

/**
 * A transcript as Transcript.save writes it (datacut/scene/transcript.py): a word to a line,
 * so a misheard word is easily put right by hand
 */
export function transcriptJson({ words, language, duration }, sourceSha256) {
  const head = { language: language || null, duration: duration || 0 };
  if (sourceSha256) head.source_sha256 = sourceSha256;
  const headText = JSON.stringify(head).slice(1, -1);
  const lines = words.map(w => "  " + JSON.stringify(w)).join(",\n");
  return "{" + headText + ',\n "words": [\n' + lines + "\n ]}\n";
}

export function parseTranscriptJson(text) {
  const data = JSON.parse(text);
  return {
    language: data.language || null,
    duration: Number(data.duration) || 0,
    sourceSha256: data.source_sha256 || null,
    words: (data.words || []).map(([text, start, end, probability = 1]) => ({
      text: String(text), start: Number(start), end: Number(end), probability: Number(probability),
    })),
  };
}

/**
 * What the scene asked for, from the TranscriptionNeeded it raised
 * (datacut/scene/transcript.py): { path, language, model, prompt }, or null
 */
export function parseTranscriptionNeeded(message) {
  const text = String(message || "");
  const marker = "[datacut:transcribe] ";
  const at = text.lastIndexOf(marker);
  if (at < 0) return null;
  const line = text.slice(at + marker.length).split("\n")[0];
  try {
    return JSON.parse(line);
  } catch (_) {
    return null;
  }
}

/** The Whisper worker, started on first use and kept for the models it has loaded */
export function createTranscriber({ workerUrl = new URL("./whisper_worker.js", import.meta.url) } = {}) {
  let worker = null;
  let nextId = 1;
  const pending = new Map();
  let probed = null;

  function ensureWorker() {
    if (worker) return worker;
    worker = new Worker(workerUrl, { type: "module" });
    worker.addEventListener("message", ev => {
      const msg = ev.data || {};
      const job = pending.get(msg.id);
      if (!job) return;
      if (msg.type === "progress") {
        job.onProgress?.(msg);
      } else if (msg.type === "error") {
        pending.delete(msg.id);
        job.reject(new Error(msg.message));
      } else {
        pending.delete(msg.id);
        job.resolve(msg);
      }
    });
    worker.addEventListener("error", ev => {
      for (const job of pending.values()) job.reject(new Error(ev.message || "The Whisper worker failed"));
      pending.clear();
      worker = null;
    });
    return worker;
  }

  function call(message, onProgress, transfer = []) {
    const id = nextId++;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject, onProgress });
      ensureWorker().postMessage({ ...message, id }, transfer);
    });
  }

  /** { device: "webgpu" | "wasm", shaderF16 } */
  function probe() {
    if (!probed) probed = call({ type: "probe" });
    return probed;
  }

  async function defaultModel() {
    const { device } = await probe();
    return device === "webgpu" ? "small" : "base";
  }

  /**
   * Transcribes audio file bytes. Hands back the transcript's JSON text (to write beside the
   * sound) and the words. onProgress({ stage, progress }) is told how far it has got.
   */
  async function transcribe(bytes, { model, language, onProgress } = {}) {
    const chosen = model || await defaultModel();
    onProgress?.({ stage: "decode", progress: 0 });
    const [audio, sha] = await Promise.all([decodeTo16kMono(bytes), sha256Hex(bytes)]);
    const result = await call(
      { type: "transcribe", audio, model: chosen, language: language || null },
      onProgress,
      [audio.buffer],
    );
    return {
      ...result,
      json: transcriptJson(result, sha),
      sourceSha256: sha,
    };
  }

  function dispose() {
    worker?.terminate();
    worker = null;
    probed = null;
  }

  return { probe, defaultModel, transcribe, dispose };
}

/** "Downloading Whisper small… 42%" */
export function describeProgress({ stage, progress }, model) {
  const pct = progress != null ? ` ${Math.round(progress * 100)}%` : "";
  switch (stage) {
    case "decode": return "Decoding the audio…";
    case "download": return `Downloading Whisper ${model || ""} (first time only)…${pct}`;
    case "load": return `Loading Whisper ${model || ""}…`;
    case "transcribe": return "Transcribing with Whisper…";
    default: return "Transcribing…";
  }
}
