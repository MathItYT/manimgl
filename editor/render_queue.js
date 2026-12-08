// Render queue: export jobs (a scene, a stretch of it or a chapter, as video or PNG, at a
// resolution) run one after another in the browser, through the same canvas recording the
// Export Video button uses. Each job shows its progress and can be cancelled, removed, retried
// and downloaded; finished results can be downloaded together as a .zip.
//
// A whole scene is recorded while it runs from the start. A chapter or a custom stretch is
// recorded by running the scene once, then playing that stretch of its timeline back in time
// (with its sound) while recording, as the timeline does when you press play in the past.

const PY_HELPERS = "from datacut.utils.visual_editor import timeline_chapters, timeline_seek, timeline_play_from, timeline_position, timeline_stop_playing\n";

let nextJobId = 1;

export function describeRange(job) {
  const fmt = t => `${Number(t).toFixed(2)}s`;
  if (job.kind === "png") {
    return job.time === "end" || job.time === null || job.time === undefined ? "last frame" : `frame at ${fmt(job.time)}`;
  }
  if (job.range.type === "full") return "whole scene";
  if (job.range.type === "chapter") return `chapter #${job.range.index} ${job.range.label || ""}`.trim();
  return `${fmt(job.range.start)} – ${fmt(job.range.end)}`;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

/**
 * deps: {
 *   getSceneNames(): string[], getSelectedScene(): string | null, selectScene(name),
 *   runScene(options): Promise, stopScene(): Promise, isRunning(): boolean,
 *   runPython(code): Promise<any>,
 *   startRecording({ format, fps, bitrate, resolution }): { stop(): Promise<{ blob, filename }> } | null,
 *   capturePng(resolution): Promise<{ blob, filename }>,
 *   buildZip(entries): Promise<Blob>, downloadBlob(blob, name),
 *   setStatus(text), showToast(text),
 *   elements: { list, status, runButton, zipButton, clearButton, form... }
 * }
 */
export function createRenderQueue(deps) {
  const { elements } = deps;
  const jobs = [];
  let processing = false;
  let chapterCache = { scene: null, duration: 0, chapters: [] };

  function add(spec) {
    const job = {
      id: nextJobId++,
      scene: spec.scene || deps.getSelectedScene() || null,
      kind: spec.kind === "png" ? "png" : "video",
      range: spec.range || { type: "full" },
      time: spec.time ?? "end",
      resolution: Number(spec.resolution) || 1080,
      fps: Number(spec.fps) || 60,
      format: spec.format || "auto",
      bitrate: Number(spec.bitrate) || 45000000,
      status: "queued",
      progress: 0,
      result: null,
      error: null,
      cancel: false,
    };
    jobs.push(job);
    render();
    return job;
  }

  function remove(id) {
    const i = jobs.findIndex(j => j.id === id);
    if (i < 0) return;
    if (jobs[i].status === "running") {
      cancel(id);
      return;
    }
    jobs.splice(i, 1);
    render();
  }

  function cancel(id) {
    const job = jobs.find(j => j.id === id);
    if (!job) return;
    if (job.status === "queued") {
      job.status = "canceled";
    } else if (job.status === "running") {
      job.cancel = true;
      if (job.kind === "video" && job.range.type === "full") deps.stopScene().catch(() => {});
    }
    render();
  }

  function retry(id) {
    const job = jobs.find(j => j.id === id);
    if (!job || job.status === "running") return;
    Object.assign(job, { status: "queued", progress: 0, result: null, error: null, cancel: false });
    render();
    process();
  }

  async function py(code) {
    return deps.runPython(PY_HELPERS + code);
  }

  async function loadChapters() {
    try {
      chapterCache = JSON.parse(String(await py("timeline_chapters()")));
    } catch (_) {
      chapterCache = { scene: null, duration: 0, chapters: [] };
    }
    return chapterCache;
  }

  async function waitUntilIdle() {
    if (deps.isRunning()) {
      await deps.stopScene();
      for (let i = 0; i < 100 && deps.isRunning(); i++) await sleep(50);
    }
  }

  async function runSceneOnce(job, { fixedFps = null } = {}) {
    if (job.scene) deps.selectScene(job.scene);
    await waitUntilIdle();
    // For a video exported frame by frame, the scene's clock moves exactly 1/fps a frame
    const fixed = fixedFps && typeof deps.setFixedExportFps === "function";
    if (fixed) await deps.setFixedExportFps(fixedFps);
    try {
      await deps.runScene({ keepTime: false });
    } finally {
      if (fixed) await deps.setFixedExportFps(null).catch(() => {});
    }
  }

  function exportsOffline(job) {
    return typeof deps.exportOffline === "function" && job.format !== "webm";
  }

  async function recordWholeScene(job) {
    if (exportsOffline(job)) {
      await runSceneOnce(job, { fixedFps: job.fps });
      if (job.cancel) return null;
      const offline = await deps.exportOffline({
        format: job.format,
        fps: job.fps,
        bitrate: job.bitrate,
        resolution: job.resolution,
        start: 0,
        end: null,
        onProgress: frac => { job.progress = frac; renderProgress(job); },
        shouldCancel: () => job.cancel,
      });
      if (offline !== null) return job.cancel ? null : offline;
      if (job.cancel) return null;
    }
    if (job.scene) deps.selectScene(job.scene);
    await waitUntilIdle();
    const recording = deps.startRecording(job);
    if (!recording) throw new Error("Video recording is not supported in this browser.");
    try {
      await deps.runScene({ keepTime: false });
    } finally {
      await sleep(120);
    }
    const result = await recording.stop();
    if (job.cancel) return null;
    return result;
  }

  async function recordStretch(job, start, end) {
    await runSceneOnce(job, { fixedFps: exportsOffline(job) ? job.fps : null });
    if (job.cancel) return null;
    const info = await loadChapters();
    end = Math.min(end, info.duration);
    if (!(end > start)) throw new Error(`Nothing to record between ${start.toFixed(2)}s and ${end.toFixed(2)}s (the scene lasts ${info.duration.toFixed(2)}s).`);
    if (exportsOffline(job)) {
      const offline = await deps.exportOffline({
        format: job.format,
        fps: job.fps,
        bitrate: job.bitrate,
        resolution: job.resolution,
        start,
        end,
        onProgress: frac => { job.progress = frac; renderProgress(job); },
        shouldCancel: () => job.cancel,
      });
      if (offline !== null) return job.cancel ? null : offline;
      if (job.cancel) return null;
    }
    // The moment to start from is shown before recording begins, so the video opens on it
    await py(`timeline_seek(${start})`);
    await sleep(80);
    const recording = deps.startRecording(job);
    if (!recording) throw new Error("Video recording is not supported in this browser.");
    let stopping = null;
    try {
      const started = String(await py(`timeline_play_from(${start})`));
      if (started !== "True" && started !== "true") throw new Error("The timeline could not play from " + start.toFixed(2) + "s.");
      for (;;) {
        await sleep(60);
        if (job.cancel) break;
        const pos = JSON.parse(String(await py("timeline_position()")));
        job.progress = Math.max(0, Math.min(1, (pos.time - start) / (end - start)));
        renderProgress(job);
        if (pos.time >= end - 1e-3 || !pos.browsing || !pos.playing) break;
      }
    } finally {
      stopping = recording.stop();
      await py("timeline_stop_playing(True)").catch(() => {});
    }
    const stopped = await stopping;
    return job.cancel ? null : stopped;
  }

  async function capturePngAt(job) {
    await runSceneOnce(job);
    if (job.cancel) return null;
    if (job.time !== "end" && job.time !== null && job.time !== undefined) {
      await py(`timeline_seek(${Number(job.time)})`);
      await sleep(80);
    }
    const shot = await deps.capturePng(job.resolution);
    if (job.time !== "end") await py("timeline_stop_playing(True)").catch(() => {});
    return shot;
  }

  async function runJob(job) {
    if (job.kind === "png") return capturePngAt(job);
    if (job.range.type === "full") return recordWholeScene(job);
    if (job.range.type === "chapter") {
      const info = await loadChapters();
      // The chapter's times are those of the run the job was made from, looked up again
      // after the run in case the code changed since
      const chapter = info.chapters.find(c => c.index === job.range.index);
      const start = chapter ? chapter.start : job.range.start;
      const end = chapter ? chapter.end : job.range.end;
      return recordStretch(job, start, end);
    }
    return recordStretch(job, Number(job.range.start) || 0, Number(job.range.end) || 0);
  }

  async function process() {
    if (processing) return;
    processing = true;
    try {
      for (;;) {
        const job = jobs.find(j => j.status === "queued");
        if (!job) break;
        job.status = "running";
        job.progress = 0;
        render();
        deps.setStatus(`Render queue: ${job.scene || "scene"} — ${describeRange(job)}…`);
        try {
          const result = await runJob(job);
          if (job.cancel) {
            job.status = "canceled";
          } else {
            job.result = result;
            job.progress = 1;
            job.status = "done";
          }
        } catch (error) {
          job.status = "failed";
          job.error = String(error?.message || error);
        }
        render();
      }
      const done = jobs.filter(j => j.status === "done").length;
      const failed = jobs.filter(j => j.status === "failed").length;
      deps.setStatus(`Render queue finished: ${done} done${failed ? `, ${failed} failed` : ""}.`);
    } finally {
      processing = false;
      render();
    }
  }

  async function downloadAllAsZip() {
    const done = jobs.filter(j => j.status === "done" && j.result);
    if (!done.length) return;
    const used = new Set();
    const entries = [];
    for (const job of done) {
      let name = job.result.filename;
      for (let k = 2; used.has(name); k++) name = job.result.filename.replace(/(\.\w+)$/, `_${k}$1`);
      used.add(name);
      entries.push({ path: name, bytes: new Uint8Array(await job.result.blob.arrayBuffer()), mtime: Date.now() });
    }
    deps.downloadBlob(await deps.buildZip(entries), "renders.zip");
  }

  // ---- Panel ----

  function renderProgress(job) {
    const bar = elements.list?.querySelector(`[data-job="${job.id}"] .rq-progress-fill`);
    if (bar) bar.style.width = `${Math.round(job.progress * 100)}%`;
  }

  function render() {
    const list = elements.list;
    if (!list) return;
    list.replaceChildren();
    if (!jobs.length) {
      list.appendChild(el("div", "history-empty", "No exports queued. Add a job above, or use “Add to Queue” in the Export Video dialog."));
    }
    for (const job of jobs) {
      const item = el("div", `rq-item ${job.status}`);
      item.dataset.job = String(job.id);
      const head = el("div", "rq-head");
      const info = el("div", "rq-info");
      info.append(
        el("div", "rq-title", `${job.kind === "png" ? "PNG" : "Video"} · ${job.scene || "current scene"}`),
        el("div", "rq-meta", `${describeRange(job)} · ${job.resolution}p${job.kind === "video" ? ` · ${job.fps} fps` : ""}`),
      );
      const badge = el("span", `rq-badge ${job.status}`, job.status);
      head.append(info, badge);
      item.appendChild(head);
      if (job.status === "running") {
        const bar = el("div", "rq-progress");
        const fill = el("div", "rq-progress-fill");
        fill.style.width = `${Math.round(job.progress * 100)}%`;
        bar.appendChild(fill);
        item.appendChild(bar);
      }
      if (job.error) item.appendChild(el("div", "rq-error", job.error));
      const actions = el("div", "rq-actions");
      const button = (label, title, onClick, cls = "ghost") => {
        const b = el("button", `${cls} rq-btn`, label);
        b.type = "button";
        b.title = title;
        b.addEventListener("click", onClick);
        actions.appendChild(b);
      };
      if (job.status === "done" && job.result) {
        button("Download", job.result.filename, () => deps.downloadBlob(job.result.blob, job.result.filename));
      }
      if (job.status === "running" || job.status === "queued") button("Cancel", "Cancel this job", () => cancel(job.id));
      if (job.status === "failed" || job.status === "canceled" || job.status === "done") button("Retry", "Run this job again", () => retry(job.id));
      if (job.status !== "running") button("Remove", "Remove from the queue", () => remove(job.id), "ghost danger");
      item.appendChild(actions);
      list.appendChild(item);
    }
    const doneCount = jobs.filter(j => j.status === "done").length;
    const queued = jobs.filter(j => j.status === "queued").length;
    if (elements.zipButton) elements.zipButton.disabled = doneCount === 0;
    if (elements.runButton) {
      elements.runButton.disabled = processing || queued === 0;
      elements.runButton.textContent = processing ? "Rendering…" : `Render ${queued || ""}`.trim();
    }
    if (elements.status) {
      elements.status.textContent = jobs.length
        ? `${jobs.length} job${jobs.length === 1 ? "" : "s"} · ${doneCount} done${queued ? ` · ${queued} queued` : ""}`
        : "Queue is empty";
    }
  }

  // ---- The add-job form ----

  function fillSceneSelect() {
    const select = elements.sceneSelect;
    if (!select) return;
    const names = deps.getSceneNames();
    const current = select.value || deps.getSelectedScene();
    select.replaceChildren();
    for (const name of names.length ? names : [""]) {
      const opt = el("option", "", name || "(current scene)");
      opt.value = name;
      select.appendChild(opt);
    }
    if (names.includes(current)) select.value = current;
  }

  function fillRangeSelect() {
    const select = elements.rangeSelect;
    if (!select) return;
    const previous = select.value;
    select.replaceChildren();
    const add = (value, label) => {
      const opt = el("option", "", label);
      opt.value = value;
      select.appendChild(opt);
    };
    add("full", "Whole scene");
    add("custom", "Custom range…");
    const scene = elements.sceneSelect?.value || deps.getSelectedScene();
    if (chapterCache.scene && (!scene || chapterCache.scene === scene)) {
      for (const c of chapterCache.chapters) {
        add(`chapter:${c.index}`, `#${c.index} ${c.label} (${c.start.toFixed(1)}–${c.end.toFixed(1)}s)`);
      }
    }
    if ([...select.options].some(o => o.value === previous)) select.value = previous;
    syncFormVisibility();
  }

  function syncFormVisibility() {
    const kind = elements.kindSelect?.value || "video";
    const range = elements.rangeSelect?.value || "full";
    elements.rangeRow?.toggleAttribute("hidden", kind !== "video");
    elements.customRow?.toggleAttribute("hidden", kind !== "video" || range !== "custom");
    elements.timeRow?.toggleAttribute("hidden", kind !== "png");
    elements.fpsRow?.toggleAttribute("hidden", kind !== "video");
  }

  function readForm() {
    const kind = elements.kindSelect?.value || "video";
    const rangeValue = elements.rangeSelect?.value || "full";
    let range = { type: "full" };
    if (rangeValue === "custom") {
      range = { type: "custom", start: Number(elements.startInput?.value) || 0, end: Number(elements.endInput?.value) || 0 };
    } else if (rangeValue.startsWith("chapter:")) {
      const index = Number(rangeValue.slice(8));
      const c = chapterCache.chapters.find(ch => ch.index === index);
      range = { type: "chapter", index, label: c?.label || "", start: c?.start ?? 0, end: c?.end ?? 0 };
    }
    const timeRaw = (elements.timeInput?.value || "").trim();
    return {
      scene: elements.sceneSelect?.value || null,
      kind,
      range,
      time: timeRaw === "" ? "end" : Number(timeRaw),
      resolution: elements.resolutionSelect?.value,
      fps: elements.fpsSelect?.value,
      format: elements.formatSelect?.value,
    };
  }

  elements.kindSelect?.addEventListener("change", syncFormVisibility);
  elements.rangeSelect?.addEventListener("change", syncFormVisibility);
  elements.sceneSelect?.addEventListener("change", fillRangeSelect);
  elements.chaptersButton?.addEventListener("click", async () => {
    await loadChapters();
    fillRangeSelect();
    deps.setStatus(chapterCache.chapters.length
      ? `Loaded ${chapterCache.chapters.length} chapters of ${chapterCache.scene}.`
      : "Run the scene first: chapters come from its last run.");
  });
  elements.addButton?.addEventListener("click", () => {
    const spec = readForm();
    if (spec.kind === "video" && spec.range.type === "custom" && !(spec.range.end > spec.range.start)) {
      deps.setStatus("The range's end must come after its start.");
      return;
    }
    add(spec);
  });
  elements.runButton?.addEventListener("click", () => process());
  elements.zipButton?.addEventListener("click", () => downloadAllAsZip().catch(err => deps.setStatus("Could not build the .zip: " + (err?.message || err))));
  elements.clearButton?.addEventListener("click", () => {
    for (let i = jobs.length - 1; i >= 0; i--) {
      if (jobs[i].status !== "running" && jobs[i].status !== "queued") jobs.splice(i, 1);
    }
    render();
  });

  return {
    add,
    process,
    render,
    // When the panel opens: the scenes of the code as it is now, and chapters of the last run
    async refresh() {
      fillSceneSelect();
      await loadChapters();
      fillRangeSelect();
      render();
    },
    get jobs() { return jobs; },
  };
}
