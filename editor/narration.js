// Narration in the editor, tying together the microphone (mic_recorder.js), Whisper on
// WebGPU (transcription.js, whisper_worker.js) and the transcript editor
// (transcript_editor.js), over the project's files. index.html hands it what it needs:
//
//   readFile(rel) -> Uint8Array | null      writeFile(rel, bytes)      hasFile(rel)
//   relFromFsPath(fsPath) -> rel | null     addSoundToScene(rel)       runScene()
//   setStatus(text)  showToast(text, ms)  confirm(title, message, opts) -> bool
//   onFilesChanged()   (the visual editor reads transcripts again)

import {
  createTranscriber, defaultLanguage, describeProgress, isAudioPath, loadWhisperSettings, parseTranscriptionNeeded,
  saveWhisperSettings, sha256Hex, transcriptPathFor, WHISPER_LANGUAGES, WHISPER_MODELS,
} from "./transcription.js";
import { createMicRecorder } from "./mic_recorder.js";
import { createTranscriptEditor } from "./transcript_editor.js";

export { isAudioPath, transcriptPathFor };

export function createNarration(hooks) {
  const transcriber = createTranscriber();
  const busy = new Map(); // rel -> Promise, so one sound is never transcribed twice at once

  const transcriptEditor = createTranscriptEditor({
    onSave: async (path, text) => {
      await hooks.writeFile(path, new TextEncoder().encode(text));
      hooks.onFilesChanged?.();
    },
  });

  const recorder = createMicRecorder({
    onSave: async ({ name, bytes, transcribe: wantsTranscript, addToScene }) => {
      const rel = uniqueName(name);
      await hooks.writeFile(rel, bytes);
      hooks.showToast?.(`Saved ${rel}`, 2500);
      if (addToScene) await hooks.addSoundToScene?.(rel);
      if (wantsTranscript) {
        // In the background: the dialog closes, the status bar tells how far it has got
        transcribe(rel).catch(error => hooks.setStatus?.(`Whisper failed: ${error?.message || error}`));
      } else {
        hooks.onFilesChanged?.();
      }
    },
  });

  function uniqueName(name) {
    if (!hooks.hasFile(name)) return name;
    const dot = name.lastIndexOf(".");
    const stem = dot > 0 ? name.slice(0, dot) : name, ext = dot > 0 ? name.slice(dot) : "";
    let n = 2;
    while (hooks.hasFile(`${stem}_${n}${ext}`)) n++;
    return `${stem}_${n}${ext}`;
  }

  function nextRecordingName() {
    let n = 1;
    while (hooks.hasFile(`narration_${n}.wav`)) n++;
    return `narration_${n}.wav`;
  }

  /**
   * Transcribes project file `rel` with Whisper and writes REL.transcript.json beside it.
   * options: { model, language } (else the last ones used), onStatus(text)
   */
  function transcribe(rel, { model, language, onStatus } = {}) {
    if (busy.has(rel)) return busy.get(rel);
    const job = (async () => {
      const bytes = await hooks.readFile(rel);
      if (!bytes) throw new Error(`${rel} is not in the project`);
      const settings = loadWhisperSettings();
      const chosenModel = model || settings.model || await transcriber.defaultModel();
      const chosenLanguage = language || settings.language || defaultLanguage();
      saveWhisperSettings({ ...settings, model: chosenModel, language: chosenLanguage });
      const say = text => { hooks.setStatus?.(`${rel}: ${text}`); onStatus?.(text); };
      say("Starting Whisper…");
      const t0 = performance.now();
      const result = await transcriber.transcribe(bytes, {
        model: chosenModel,
        language: chosenLanguage,
        onProgress: p => say(describeProgress(p, chosenModel)),
      });
      const path = transcriptPathFor(rel);
      await hooks.writeFile(path, new TextEncoder().encode(result.json));
      const secs = ((performance.now() - t0) / 1000).toFixed(1);
      const where = result.device === "webgpu" ? "GPU (WebGPU)" : "CPU";
      say(`Transcribed: ${result.words.length} words in ${secs}s on the ${where}. Wrote ${path}.`);
      hooks.onFilesChanged?.();
      return { ...result, path };
    })();
    busy.set(rel, job);
    job.finally(() => busy.delete(rel)).catch(() => {});
    return job;
  }

  async function transcriptTextFor(rel) {
    const bytes = await hooks.readFile(transcriptPathFor(rel));
    return bytes ? new TextDecoder().decode(bytes) : null;
  }

  /** Opens the transcript of `rel` to edit; with pick, to choose words for a step to wait for */
  async function editTranscript(rel, { pick } = {}) {
    const audioBytes = await hooks.readFile(rel);
    if (!audioBytes) {
      hooks.showToast?.(`${rel} is not in the project.`, 3000);
      return;
    }
    let text = await transcriptTextFor(rel);
    if (!text && pick) {
      // Nothing to pick from yet: transcribe first, then pick
      const ok = await askToTranscribe(rel);
      if (!ok) return;
      try {
        await transcribe(rel);
      } catch (error) {
        hooks.setStatus?.(`Whisper failed: ${error?.message || error}`);
        return;
      }
      text = await transcriptTextFor(rel);
    }
    const settings = loadWhisperSettings();
    await transcriptEditor.open({
      title: `Transcript — ${rel}`,
      audioBytes,
      transcriptText: text,
      transcriptPath: transcriptPathFor(rel),
      sourceSha256: await sha256Hex(audioBytes),
      settings: { model: settings.model || "small", language: settings.language || defaultLanguage() },
      onRetranscribe: async ({ model, language, onStatus }) => transcribe(rel, { model, language, onStatus }),
      pick,
    });
  }

  /** Chooses words of `rel`'s narration: resolves to { phrase, occurrence, time } or null */
  function pickWords(rel, label = "Use these words") {
    return new Promise(resolve => {
      editTranscript(rel, { pick: { label, onPick: resolve, onCancel: () => resolve(null) } });
    });
  }

  async function askToTranscribe(rel) {
    const settings = loadWhisperSettings();
    if (settings.autoTranscribe) return true;
    const { device } = await transcriber.probe().catch(() => ({ device: "wasm" }));
    const model = settings.model || (device === "webgpu" ? "small" : "base");
    const size = WHISPER_MODELS.find(m => m.id === model)?.size || "";
    const language = settings.language || defaultLanguage();
    const languageName = WHISPER_LANGUAGES.find(([code]) => code === language)?.[1] || language;
    const ok = await hooks.confirm(
      "Transcribe the narration?",
      `${rel} has no transcript yet. Transcribe it here with Whisper ${model} on the ` +
      `${device === "webgpu" ? "GPU (WebGPU)" : "CPU (no WebGPU in this browser)"}? ` +
      `It is taken to be in ${languageName} (another language can be chosen in Edit transcript, or ` +
      `with self.set_transcription(language="en")). ` +
      `The model is downloaded once (${size}) and kept by the browser; the sound never leaves it. ` +
      `From then on narration is transcribed without asking.`,
      { confirmText: "Transcribe" },
    );
    if (ok) saveWhisperSettings({ ...loadWhisperSettings(), autoTranscribe: true });
    return ok;
  }

  /**
   * A scene that stopped for a sound without a transcript (TranscriptionNeeded): transcribes
   * the sound and runs the scene again. True when it was that, to show no error.
   */
  function handleRunError(error) {
    const info = parseTranscriptionNeeded(error?.message || String(error || ""));
    if (!info || !info.path) return false;
    const rel = hooks.relFromFsPath(info.path) || (hooks.hasFile(info.path) ? info.path : null);
    if (!rel || !hooks.hasFile(rel)) return false;
    hooks.setStatus?.(`${rel} needs a transcript…`);
    setTimeout(async () => {
      if (!(await askToTranscribe(rel))) {
        hooks.setStatus?.(`${rel} has no transcript: the scene cannot wait for its words. Transcribe it from its menu in Files.`);
        return;
      }
      try {
        // The scene's language where it names one; its model is faster-whisper's default, not a
        // choice, so the editor's own is used
        await transcribe(rel, { language: info.language || undefined });
        hooks.runScene?.();
      } catch (error2) {
        hooks.setStatus?.(`Whisper failed on ${rel}: ${error2?.message || error2}`);
      }
    }, 0);
    return true;
  }

  return {
    transcribe,
    editTranscript,
    pickWords,
    handleRunError,
    record: () => recorder.open({ suggestedName: nextRecordingName() }),
    isAudioPath,
    transcriptPathFor,
    hasTranscript: rel => hooks.hasFile(transcriptPathFor(rel)),
    probe: () => transcriber.probe(),
  };
}
