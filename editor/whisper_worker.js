// Whisper in the browser: transcribes narration word by word, on the GPU through WebGPU where
// the browser has it and on the CPU (WebAssembly) otherwise, with Transformers.js. Runs in a
// worker so the editor never freezes; see transcription.js, which drives it.
//
// In:  { type: "transcribe", id, audio: Float32Array (16 kHz mono), model, language }
//      { type: "probe", id }                       which device and models would be used
// Out: { type: "progress", id, stage: "download" | "load" | "transcribe", progress (0..1), file }
//      { type: "result", id, words: [[text, start, end, probability]], language, duration, device, model }
//      { type: "error", id, message }

const TRANSFORMERS_URL = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2/dist/transformers.min.js";

// The models faster-whisper knows by these names, as ONNX exports that keep the cross
// attention word timestamps are worked out from
export const MODELS = {
  "tiny": "onnx-community/whisper-tiny_timestamped",
  "base": "onnx-community/whisper-base_timestamped",
  "small": "onnx-community/whisper-small_timestamped",
  "medium": "onnx-community/whisper-medium_timestamped",
  "large-v3-turbo": "onnx-community/whisper-large-v3-turbo_timestamped",
};

let transformers = null;
let device = null;          // "webgpu" | "wasm"
let shaderF16 = false;
const pipelines = new Map(); // model name -> Promise<pipeline>

async function lib() {
  if (!transformers) {
    transformers = await import(TRANSFORMERS_URL);
    // Models come from the Hugging Face Hub and are kept in the browser's cache
    transformers.env.allowLocalModels = false;
    transformers.env.useBrowserCache = true;
  }
  return transformers;
}

async function pickDevice() {
  if (device) return device;
  device = "wasm";
  try {
    if (self.navigator?.gpu) {
      const adapter = await navigator.gpu.requestAdapter();
      if (adapter) {
        device = "webgpu";
        shaderF16 = adapter.features.has("shader-f16");
      }
    }
  } catch (_) {
    device = "wasm";
  }
  return device;
}

// Precision per part: the encoder decides the accuracy and is run once per 30 s, so it is kept
// at full (or half, on GPUs that do it natively) precision; the decoder runs once per token,
// and 4-bit weights keep it fast with little loss
function dtypeFor(dev) {
  if (dev === "webgpu") {
    return { encoder_model: shaderF16 ? "fp16" : "fp32", decoder_model_merged: "q4" };
  }
  return { encoder_model: "q8", decoder_model_merged: "q8" };
}

function getPipeline(model, id) {
  const key = `${model}@${device}`;
  if (!pipelines.has(key)) {
    const repo = MODELS[model];
    if (!repo) throw new Error(`Unknown Whisper model "${model}"; one of ${Object.keys(MODELS).join(", ")}`);
    const files = new Map();
    const promise = lib().then(t => t.pipeline("automatic-speech-recognition", repo, {
      device,
      dtype: dtypeFor(device),
      progress_callback: info => {
        // Download progress per file, summed over the files of the model
        if (info.status === "progress" && info.total) {
          files.set(info.file, [info.loaded, info.total]);
          let loaded = 0, total = 0;
          for (const [l, t] of files.values()) { loaded += l; total += t; }
          post({ type: "progress", id, stage: "download", progress: total ? loaded / total : 0, file: info.file });
        } else if (info.status === "ready") {
          post({ type: "progress", id, stage: "load", progress: 1 });
        }
      },
    }));
    // A model that failed to load is tried again next time
    promise.catch(() => pipelines.delete(key));
    pipelines.set(key, promise);
  }
  return pipelines.get(key);
}

function post(message) {
  self.postMessage(message);
}

async function transcribe({ id, audio, model = "base", language = null }) {
  await pickDevice();
  let asr;
  try {
    asr = await getPipeline(model, id);
  } catch (error) {
    if (device !== "webgpu") throw error;
    // Some GPUs lack what a model needs: the CPU always works
    console.warn("[whisper] WebGPU failed, using WebAssembly:", error);
    device = "wasm";
    asr = await getPipeline(model, id);
  }
  post({ type: "progress", id, stage: "transcribe", progress: 0 });
  const duration = audio.length / 16000;
  const output = await asr(audio, {
    return_timestamps: "word",
    chunk_length_s: 30,
    stride_length_s: 5,
    language: language || null,
    task: "transcribe",
  });
  const words = [];
  for (const chunk of output.chunks || []) {
    const text = String(chunk.text || "");
    if (!text.trim()) continue;
    let [start, end] = chunk.timestamp || [];
    if (start == null) continue;
    if (end == null) end = Math.min(duration, start + 0.3);
    // A word as faster-whisper gives it: led by its space
    words.push([text.startsWith(" ") ? text : " " + text, round3(start), round3(Math.max(end, start)), 1.0]);
  }
  post({ type: "result", id, words, language: language || null, duration: round3(duration), device, model });
}

function round3(x) {
  return Math.round(Number(x) * 1000) / 1000;
}

self.addEventListener("message", async ev => {
  const msg = ev.data || {};
  try {
    if (msg.type === "probe") {
      await pickDevice();
      post({ type: "probe", id: msg.id, device, shaderF16, models: Object.keys(MODELS) });
    } else if (msg.type === "transcribe") {
      await transcribe(msg);
    }
  } catch (error) {
    post({ type: "error", id: msg.id, message: String(error?.message || error) });
  }
});
