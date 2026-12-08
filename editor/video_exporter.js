// Deterministic offline video exporter using WebCodecs (VideoEncoder + AudioEncoder)
// and a self-contained ISO-BMFF (MP4) muxer, with OfflineAudioContext mixing of scene SoundClips.

function concatBytes(parts) {
  let total = 0;
  for (const p of parts) total += p.byteLength;
  const out = new Uint8Array(total);
  let off = 0;
  for (const p of parts) {
    out.set(p, off);
    off += p.byteLength;
  }
  return out;
}

function u32(v) {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, v >>> 0, false);
  return b;
}

function u16(v) {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setUint16(0, v & 0xffff, false);
  return b;
}

function i16(v) {
  const b = new Uint8Array(2);
  new DataView(b.buffer).setInt16(0, v, false);
  return b;
}

function ascii(s) {
  const b = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) b[i] = s.charCodeAt(i) & 0xff;
  return b;
}

function box(type, ...payloads) {
  const body = concatBytes(payloads);
  return concatBytes([u32(8 + body.byteLength), ascii(type), body]);
}

function fullBox(type, version, flags, ...payloads) {
  const vf = new Uint8Array(4);
  vf[0] = version & 0xff;
  vf[1] = (flags >> 16) & 0xff;
  vf[2] = (flags >> 8) & 0xff;
  vf[3] = flags & 0xff;
  return box(type, vf, ...payloads);
}

function buildAudioSpecificConfig(sampleRate, channels) {
  const srTable = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
  let srIdx = srTable.indexOf(sampleRate);
  if (srIdx < 0) srIdx = 3; // 48000
  const objType = 2; // AAC-LC
  const b0 = ((objType & 0x1f) << 3) | ((srIdx & 0x0e) >> 1);
  const b1 = ((srIdx & 0x01) << 7) | ((channels & 0x0f) << 3);
  return new Uint8Array([b0, b1]);
}

function buildEsdsBox(asc) {
  // Elementary Stream Descriptor for AAC-LC
  const decSpecific = new Uint8Array([0x05, asc.byteLength, ...asc]);
  const decConfig = concatBytes([
    new Uint8Array([
      0x04, 13 + decSpecific.byteLength,
      0x40,       // objectTypeIndication: MPEG-4 Audio
      0x15,       // streamType: audioStream (5 << 2 | 1)
      0x00, 0x00, 0x00, // bufferSizeDB
      0x00, 0x04, 0x00, 0x00, // maxBitrate (~262144)
      0x00, 0x03, 0x00, 0x00, // avgBitrate (~196608)
    ]),
    decSpecific,
  ]);
  const slConfig = new Uint8Array([0x06, 0x01, 0x02]);
  const esDesc = concatBytes([
    new Uint8Array([0x03, 3 + decConfig.byteLength + slConfig.byteLength, 0x00, 0x01, 0x00]),
    decConfig,
    slConfig,
  ]);
  return fullBox("esds", 0, 0, esDesc);
}

function buildStts(samples, timescale) {
  const entries = [];
  for (const s of samples) {
    const delta = Math.max(1, Math.round(s.durationUs * timescale / 1e6));
    if (entries.length && entries[entries.length - 1].delta === delta) {
      entries[entries.length - 1].count++;
    } else {
      entries.push({ count: 1, delta });
    }
  }
  const parts = [u32(entries.length)];
  for (const e of entries) {
    parts.push(u32(e.count), u32(e.delta));
  }
  return fullBox("stts", 0, 0, ...parts);
}

function buildStss(samples) {
  const syncs = [];
  for (let i = 0; i < samples.length; i++) {
    if (samples[i].isKeyframe) syncs.push(i + 1);
  }
  const parts = [u32(syncs.length)];
  for (const idx of syncs) parts.push(u32(idx));
  return fullBox("stss", 0, 0, ...parts);
}

function buildStsz(samples) {
  const parts = [u32(0), u32(samples.length)];
  for (const s of samples) parts.push(u32(s.data.byteLength));
  return fullBox("stsz", 0, 0, ...parts);
}

function buildStscSingleChunk(sampleCount) {
  return fullBox("stsc", 0, 0, u32(1), u32(1), u32(sampleCount), u32(1));
}

function buildStco(offsets) {
  // Use 32-bit stco when all offsets fit in uint32, else 64-bit co64
  const needs64 = offsets.some(o => o > 0xffffffff);
  if (!needs64) {
    const parts = [u32(offsets.length)];
    for (const o of offsets) parts.push(u32(o));
    return fullBox("stco", 0, 0, ...parts);
  }
  const parts = [u32(offsets.length)];
  for (const o of offsets) {
    const b = new Uint8Array(8);
    const dv = new DataView(b.buffer);
    dv.setUint32(0, Math.floor(o / 0x100000000) >>> 0, false);
    dv.setUint32(4, o >>> 0, false);
    parts.push(b);
  }
  return fullBox("co64", 0, 0, ...parts);
}

// Opus in MP4 (ISO/IEC 23003-5 "Encapsulation of Opus in ISO Base Media File Format"):
// the dOps box, from the encoder's OpusHead when it gives one
function buildDOpsBox(description, channels, sampleRate) {
  let preSkip = 312;
  let inputRate = sampleRate;
  let outputGain = 0;
  if (description && description.byteLength >= 19) {
    const head = new DataView(description.buffer, description.byteOffset, description.byteLength);
    // "OpusHead", version, channels, pre-skip (LE), input rate (LE), gain (LE), mapping
    preSkip = head.getUint16(10, true);
    inputRate = head.getUint32(12, true);
    outputGain = head.getInt16(16, true);
  }
  const b = new Uint8Array(11);
  const dv = new DataView(b.buffer);
  dv.setUint8(0, 0);            // Version
  dv.setUint8(1, channels);     // OutputChannelCount
  dv.setUint16(2, preSkip);     // PreSkip
  dv.setUint32(4, inputRate);   // InputSampleRate
  dv.setInt16(8, outputGain);   // OutputGain
  dv.setUint8(10, 0);           // ChannelMappingFamily (mono/stereo)
  return box("dOps", b);
}

export class Mp4Muxer {
  constructor({ width, height, fps, audioSampleRate = 48000, audioChannels = 2, audioCodec = "aac" }) {
    this.width = width;
    this.height = height;
    this.fps = fps;
    this.videoTimescale = 90000;
    this.audioSampleRate = audioSampleRate;
    this.audioChannels = audioChannels;
    this.audioCodec = audioCodec; // "aac" | "opus"
    this.videoSamples = [];
    this.audioSamples = [];
    this.avcC = null;
    this.audioAsc = null;
  }

  addVideoChunk(chunk, meta) {
    if (!this.avcC && meta?.decoderConfig?.description) {
      const desc = meta.decoderConfig.description;
      this.avcC = desc instanceof Uint8Array ? new Uint8Array(desc) : new Uint8Array(desc);
    }
    const data = new Uint8Array(chunk.byteLength);
    chunk.copyTo(data);
    this.videoSamples.push({
      data,
      timestampUs: chunk.timestamp,
      durationUs: chunk.duration || Math.round(1e6 / this.fps),
      isKeyframe: chunk.type === "key",
    });
  }

  addAudioChunk(chunk, meta) {
    if (!this.audioAsc && meta?.decoderConfig?.description) {
      const desc = meta.decoderConfig.description;
      this.audioAsc = desc instanceof Uint8Array ? new Uint8Array(desc) : new Uint8Array(desc);
    }
    const data = new Uint8Array(chunk.byteLength);
    chunk.copyTo(data);
    this.audioSamples.push({
      data,
      timestampUs: chunk.timestamp,
      durationUs: chunk.duration || Math.round((1024 / this.audioSampleRate) * 1e6),
      isKeyframe: true,
    });
  }

  finalize() {
    const ftyp = box("ftyp", ascii("isom"), u32(0x200), ascii("isom"), ascii("iso2"), ascii("avc1"), ascii("mp41"));
    const movieTimescale = 1000;
    const totalVideoUs = this.videoSamples.reduce((a, s) => a + s.durationUs, 0);
    const totalAudioUs = this.audioSamples.reduce((a, s) => a + s.durationUs, 0);
    const totalDurationUs = Math.max(totalVideoUs, totalAudioUs, Math.round(1e6 / this.fps));
    const movieDuration = Math.max(1, Math.round(totalDurationUs * movieTimescale / 1e6));

    // Layout: [ftyp][mdat (video bytes, then audio bytes)][moov]
    const videoDataBytes = concatBytes(this.videoSamples.map(s => s.data));
    const audioDataBytes = concatBytes(this.audioSamples.map(s => s.data));
    const mdatHeaderSize = 8;
    const videoOffset = ftyp.byteLength + mdatHeaderSize;
    const audioOffset = videoOffset + videoDataBytes.byteLength;
    const mdat = box("mdat", videoDataBytes, audioDataBytes);

    const matrix = concatBytes([
      u32(0x00010000), u32(0), u32(0),
      u32(0), u32(0x00010000), u32(0),
      u32(0), u32(0), u32(0x40000000),
    ]);

    const hasAudio = this.audioSamples.length > 0;
    const mvhd = fullBox(
      "mvhd", 0, 0,
      u32(0), u32(0), u32(movieTimescale), u32(movieDuration),
      u32(0x00010000), i16(0x0100), new Uint8Array(10),
      matrix, new Uint8Array(24),
      u32(hasAudio ? 3 : 2),
    );

    const dinf = box("dinf", fullBox("dref", 0, 0, u32(1), fullBox("url ", 0, 1)));

    // Video track
    const videoDurationTs = Math.max(1, Math.round(totalVideoUs * this.videoTimescale / 1e6));
    const vTkhd = fullBox(
      "tkhd", 0, 3,
      u32(0), u32(0), u32(1), u32(0), u32(movieDuration),
      new Uint8Array(8), i16(0), i16(0), i16(0), u16(0),
      matrix, u32(this.width << 16), u32(this.height << 16),
    );
    const vMdhd = fullBox("mdhd", 0, 0, u32(0), u32(0), u32(this.videoTimescale), u32(videoDurationTs), u16(0x55c4), u16(0));
    const vHdlr = fullBox("hdlr", 0, 0, u32(0), ascii("vide"), new Uint8Array(12), ascii("VideoHandler\0"));
    const vmhd = fullBox("vmhd", 0, 1, u16(0), u16(0), u16(0), u16(0));
    const avcCBox = this.avcC ? box("avcC", this.avcC) : new Uint8Array(0);
    const avc1 = box(
      "avc1",
      new Uint8Array(6), u16(1),
      u16(0), u16(0), new Uint8Array(12),
      u16(this.width), u16(this.height),
      u32(0x00480000), u32(0x00480000), u32(0), u16(1),
      new Uint8Array(32), u16(0x0018), i16(-1),
      avcCBox,
    );
    const vStsd = fullBox("stsd", 0, 0, u32(1), avc1);
    const vStbl = box(
      "stbl",
      vStsd,
      buildStts(this.videoSamples, this.videoTimescale),
      buildStss(this.videoSamples),
      buildStscSingleChunk(this.videoSamples.length),
      buildStsz(this.videoSamples),
      buildStco([videoOffset]),
    );
    const vTrak = box("trak", vTkhd, box("mdia", vMdhd, vHdlr, box("minf", vmhd, dinf, vStbl)));

    const tracks = [vTrak];

    // Audio track (optional)
    if (hasAudio) {
      const audioDurationTs = Math.max(1, Math.round(totalAudioUs * this.audioSampleRate / 1e6));
      const aTkhd = fullBox(
        "tkhd", 0, 3,
        u32(0), u32(0), u32(2), u32(0), u32(movieDuration),
        new Uint8Array(8), i16(0), i16(0), i16(0x0100), u16(0),
        matrix, u32(0), u32(0),
      );
      const aMdhd = fullBox("mdhd", 0, 0, u32(0), u32(0), u32(this.audioSampleRate), u32(audioDurationTs), u16(0x55c4), u16(0));
      const aHdlr = fullBox("hdlr", 0, 0, u32(0), ascii("soun"), new Uint8Array(12), ascii("SoundHandler\0"));
      const smhd = fullBox("smhd", 0, 0, i16(0), u16(0));
      const isOpus = this.audioCodec === "opus";
      const codecBox = isOpus
        ? buildDOpsBox(this.audioAsc, this.audioChannels, this.audioSampleRate)
        : buildEsdsBox(this.audioAsc || buildAudioSpecificConfig(this.audioSampleRate, this.audioChannels));
      const sampleEntry = box(
        isOpus ? "Opus" : "mp4a",
        new Uint8Array(6), u16(1),
        new Uint8Array(8),
        u16(this.audioChannels), u16(16), u16(0), u16(0),
        u32(this.audioSampleRate * 65536),
        codecBox,
      );
      const aStsd = fullBox("stsd", 0, 0, u32(1), sampleEntry);
      const aStbl = box(
        "stbl",
        aStsd,
        buildStts(this.audioSamples, this.audioSampleRate),
        buildStscSingleChunk(this.audioSamples.length),
        buildStsz(this.audioSamples),
        buildStco([audioOffset]),
      );
      const aTrak = box("trak", aTkhd, box("mdia", aMdhd, aHdlr, box("minf", smhd, dinf, aStbl)));
      tracks.push(aTrak);
    }

    const moov = box("moov", mvhd, ...tracks);
    return new Blob([ftyp, mdat, moov], { type: "video/mp4" });
  }
}

export function supportsWebCodecsExport() {
  return typeof VideoEncoder === "function" && typeof VideoFrame === "function";
}

async function pickAvcConfig(width, height, fps, bitrate) {
  // Even dimensions required by H.264 4:2:0
  const w = width % 2 === 0 ? width : width - 1;
  const h = height % 2 === 0 ? height : height - 1;
  const codecs = [
    "avc1.640033", // High Profile L5.1 (up to 4K60)
    "avc1.64002a", // High Profile L4.2 (1080p60)
    "avc1.4d002a", // Main Profile L4.2
    "avc1.420028", // Baseline L4.0
    "avc1.42e01f", // Constrained Baseline L3.1
  ];
  for (const codec of codecs) {
    for (const bitrateMode of ["constant", "variable"]) {
      const cfg = {
        codec,
        width: w,
        height: h,
        bitrate: Math.max(500_000, Number(bitrate) || 20_000_000),
        bitrateMode,
        framerate: fps,
        avc: { format: "avc" },
      };
      try {
        const res = await VideoEncoder.isConfigSupported(cfg);
        if (res && res.supported) return res.config || cfg;
      } catch (_) {}
    }
  }
  return null;
}

// The scene's sounds as the browser plays them (Scene._browser_sound_clips, see Scene.add_sound):
// for each, its audio and everything that shapes how it is heard, mixed below as the movie's is
const PY_EXPORT_AUDIO_MANIFEST = `
import base64, json

def _dc_export_audio_manifest():
    from datacut.scene.timeline import active_timeline
    from datacut.scene.sound import Sound
    from datacut.scene.sound_clip import combine_gain_keys, duck_keys_for, process_stretch
    from datacut.utils.sounds import get_full_sound_file_path
    tl = active_timeline()
    scene = tl.scene if tl is not None else globals().get("_editor_scene")
    if scene is None:
        return json.dumps({"duration": 0.0, "clips": []})
    dur = float(tl.duration) if (tl is not None and tl.snapshots) else float(getattr(scene, "time", 0.0))
    # The video ends where construct() did: a live scene's clock goes on after it
    end = getattr(scene, "construct_end_time", None)
    if end is not None and 0.0 < float(end) <= dur:
        dur = float(end)
    clips = list(getattr(scene, "_browser_sound_clips", None) or [])
    voices = [c for c in clips if getattr(c, "voice", False)]
    out = []
    for clip in clips:
        src = clip.source
        gain_db = float(getattr(clip, "browser_gain", 0.0) or 0.0)
        base_db = 0.0
        try:
            if isinstance(src, Sound):
                # Registered with its gain baked in, see Scene.add_sound
                sound = src.gain(gain_db)
                for a, b, fn, xf in clip.edits:
                    sound = process_stretch(sound, a, b, fn, xf)
                raw = sound.to_wav_bytes()
            else:
                path = get_full_sound_file_path(src)
                base_db = gain_db
                if clip.edits:
                    sound = Sound.from_file(path)
                    for a, b, fn, xf in clip.edits:
                        sound = process_stretch(sound, a, b, fn, xf)
                    raw = sound.to_wav_bytes()
                else:
                    with open(path, "rb") as fh:
                        raw = fh.read()
        except Exception as exc:
            print(f"Video export: sound {src!r} left out: {exc}")
            continue
        if not raw:
            continue
        duck = duck_keys_for(clip, voices) if getattr(clip, "duck_gain", None) is not None else []
        keys = combine_gain_keys(list(clip.gain_keys or []), duck)
        loop = clip.loop
        out.append({
            "start": float(clip.scene_start),
            "base_db": base_db,
            "fade_in": float(clip.fade_in or 0.0),
            "fade_out": float(clip.fade_out or 0.0),
            "loop": True if loop is True else (int(loop) if loop else 0),
            "loop_until": float(clip.loop_until) if getattr(clip, "loop_until", None) is not None else None,
            "stop_at": float(clip.stop_at) if clip.stop_at is not None else None,
            "stop_fade": float(getattr(clip, "stop_fade", 0.0) or 0.0),
            "gain_keys": [[float(t), float(g)] for t, g in keys],
            "b64": base64.b64encode(raw).decode("ascii"),
        })
    return json.dumps({"duration": dur, "clips": out})
`;

function b64ToArrayBuffer(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes.buffer;
}

// As datacut.scene.sound_clip.gain_at: decibels at `t`, linear between keys, held past the last
function gainAt(keys, t) {
  if (!keys.length || t < keys[0][0]) return 0;
  for (let i = 0; i + 1 < keys.length; i++) {
    const [t0, g0] = keys[i];
    const [t1, g1] = keys[i + 1];
    if (t0 <= t && t < t1) return g0 + (g1 - g0) * (t - t0) / (t1 - t0);
  }
  let value = 0;
  for (const [tk, gk] of keys) if (tk <= t) value = gk;
  return value;
}

const EXPORT_SAMPLE_RATE = 48000;

// The scene's sounds mixed between `start` and `end`, as SoundClip.processed hears each one
async function mixSceneAudio(manifest, start, end) {
  if (!manifest?.clips?.length || typeof OfflineAudioContext !== "function") return null;
  const sr = EXPORT_SAMPLE_RATE;
  const total = Math.max(1, Math.ceil((end - start) * sr));
  const left = new Float32Array(total);
  const right = new Float32Array(total);
  // Only for decoding, at the export's rate
  const decoder = new OfflineAudioContext(2, 1, sr);
  let mixedAny = false;

  for (const clip of manifest.clips) {
    let buf;
    try {
      buf = await decoder.decodeAudioData(b64ToArrayBuffer(clip.b64));
    } catch (err) {
      console.warn("Video export: a sound could not be decoded", err);
      continue;
    }
    const chL = buf.getChannelData(0);
    const chR = buf.numberOfChannels > 1 ? buf.getChannelData(1) : chL;
    const srcLen = buf.length / sr;
    const loop = clip.loop;
    // How long it plays for, as SoundClip.full_length and duration have it
    let fullLen;
    if (loop === true) {
      fullLen = clip.stop_at != null ? Math.max(clip.stop_at, srcLen)
        : (clip.loop_until != null ? Math.max(clip.loop_until, 0) : Infinity);
    } else {
      fullLen = loop ? srcLen * loop : srcLen;
    }
    const playLen = clip.stop_at != null ? Math.min(fullLen, clip.stop_at) : fullLen;
    const endU = Number.isFinite(playLen) ? playLen : Math.max(0, end - clip.start);
    let fadeOut = clip.fade_out || 0;
    if (clip.stop_at != null && clip.stop_at <= fullLen) fadeOut = clip.stop_fade || 0;
    else if (loop === true && clip.stop_at == null && clip.loop_until == null) fadeOut = 0;
    const fadeIn = clip.fade_in || 0;
    const keys = clip.gain_keys || [];

    const n0 = Math.max(0, Math.ceil((clip.start - start) * sr));
    const n1 = Math.min(total, Math.floor((clip.start + endU - start) * sr));
    for (let n = n0; n < n1; n++) {
      const u = (start + n / sr) - clip.start;
      let si = Math.floor(u * sr);
      if (loop) si %= buf.length;
      if (si < 0 || si >= buf.length) continue;
      let g = Math.pow(10, ((clip.base_db || 0) + gainAt(keys, u)) / 20);
      if (fadeIn > 0 && u < fadeIn) g *= u / fadeIn;
      if (fadeOut > 0 && u > endU - fadeOut) g *= Math.max(0, (endU - u) / fadeOut);
      left[n] += chL[si] * g;
      right[n] += chR[si] * g;
    }
    mixedAny = mixedAny || n1 > n0;
  }
  if (!mixedAny) return null;
  for (let i = 0; i < total; i++) {
    left[i] = Math.max(-1, Math.min(1, left[i]));
    right[i] = Math.max(-1, Math.min(1, right[i]));
  }
  return { left, right, sampleRate: sr };
}

// The first audio codec this browser encodes that MP4 carries: AAC, else Opus
async function pickAudioConfig() {
  if (typeof AudioEncoder !== "function" || typeof AudioData !== "function") return null;
  const candidates = [
    { kind: "aac", cfg: { codec: "mp4a.40.2", sampleRate: EXPORT_SAMPLE_RATE, numberOfChannels: 2, bitrate: 256000 } },
    { kind: "opus", cfg: { codec: "opus", sampleRate: EXPORT_SAMPLE_RATE, numberOfChannels: 2, bitrate: 192000 } },
  ];
  for (const c of candidates) {
    try {
      const sup = await AudioEncoder.isConfigSupported(c.cfg);
      if (sup && sup.supported) return c;
    } catch (_) {}
  }
  return null;
}

async function encodeAudio(mix, audioCfg, muxer) {
  let encError = null;
  const encoder = new AudioEncoder({
    output: (chunk, meta) => muxer.addAudioChunk(chunk, meta),
    error: (err) => { encError = err; },
  });
  encoder.configure(audioCfg);
  const frameSize = 1024;
  const { left, right, sampleRate } = mix;
  for (let offset = 0; offset < left.length; offset += frameSize) {
    if (encError) throw encError;
    const count = Math.min(frameSize, left.length - offset);
    const planar = new Float32Array(count * 2);
    planar.set(left.subarray(offset, offset + count), 0);
    planar.set(right.subarray(offset, offset + count), count);
    const audioData = new AudioData({
      format: "f32-planar",
      sampleRate,
      numberOfFrames: count,
      numberOfChannels: 2,
      timestamp: Math.round((offset / sampleRate) * 1e6),
      data: planar,
    });
    encoder.encode(audioData);
    audioData.close();
    if (encoder.encodeQueueSize > 16) await new Promise(r => setTimeout(r, 0));
  }
  await encoder.flush();
  encoder.close();
  if (encError) throw encError;
  return muxer.audioSamples.length > 0;
}

/**
 * Deterministically render a scene's timeline frame by frame into a constant-fps MP4
 * with mixed audio using WebCodecs.
 */
export async function exportOfflineVideo({
  canvas,
  pyodide,
  sceneName = "datacut_scene",
  start = 0,
  end = null,
  fps = 60,
  width = 1920,
  height = 1080,
  bitrate = 45_000_000,
  onProgress = null,
  shouldCancel = null,
}) {
  if (!supportsWebCodecsExport()) {
    throw new Error("WebCodecs VideoEncoder is not available in this browser.");
  }
  const w = width % 2 === 0 ? width : width - 1;
  const h = height % 2 === 0 ? height : height - 1;
  const videoConfig = await pickAvcConfig(w, h, fps, bitrate);
  if (!videoConfig) {
    throw new Error(`No supported H.264 encoder configuration for ${w}x${h} @ ${fps}fps.`);
  }

  // The scene's sounds and how long the timeline is
  const manifestRaw = await pyodide.runPythonAsync(
    PY_EXPORT_AUDIO_MANIFEST + "\n_dc_export_audio_manifest()"
  );
  const manifest = JSON.parse(String(manifestRaw));
  const totalDur = Number(manifest.duration) || 0;
  const rangeStart = Math.max(0, Number(start) || 0);
  const rangeEnd = end == null ? totalDur : Math.min(totalDur, Number(end));
  if (!(rangeEnd > rangeStart)) {
    throw new Error("Nothing to export: scene duration is 0s.");
  }

  const totalFrames = Math.max(1, Math.round((rangeEnd - rangeStart) * fps));
  const frameDurationUs = Math.round(1e6 / fps);
  const keyframeInterval = Math.max(1, Math.round(fps * 2));

  // Mixed before the frames, so the muxer knows which audio codec it carries
  let mix = null;
  let audio = null;
  let audioNote = null;
  if (manifest.clips?.length) {
    try {
      mix = await mixSceneAudio(manifest, rangeStart, rangeEnd);
      audio = mix ? await pickAudioConfig() : null;
      if (mix && !audio) audioNote = "this browser cannot encode AAC or Opus audio";
    } catch (err) {
      console.warn("Video export: mixing the sound failed", err);
      audioNote = "mixing the sound failed: " + (err?.message || err);
      mix = null;
    }
  }

  const muxer = new Mp4Muxer({ width: w, height: h, fps, audioCodec: audio?.kind || "aac" });
  let encError = null;
  const videoEncoder = new VideoEncoder({
    output: (chunk, meta) => muxer.addVideoChunk(chunk, meta),
    error: (err) => { encError = err; },
  });
  videoEncoder.configure(videoConfig);

  // Offscreen 2D canvas if we need to clamp odd pixels or guarantee WebGPU readback
  let copyCanvas = null;
  let copyCtx = null;
  if (canvas.width !== w || canvas.height !== h) {
    copyCanvas = document.createElement("canvas");
    copyCanvas.width = w;
    copyCanvas.height = h;
    copyCtx = copyCanvas.getContext("2d");
  }

  // A frame is taken once the browser has presented what was drawn; a hidden tab gets no
  // animation frames, so a timeout stands in for one there
  const presented = () => new Promise(r => {
    let done = false;
    const finish = () => { if (!done) { done = true; r(); } };
    requestAnimationFrame(finish);
    setTimeout(finish, 100);
  });

  try {
    for (let i = 0; i < totalFrames; i++) {
      if (shouldCancel && shouldCancel()) {
        videoEncoder.close();
        return null;
      }
      if (encError) throw encError;
      const t = rangeStart + i / fps;
      // The moment drawn without the timeline's bar over it
      await pyodide.runPythonAsync(
        `from datacut.utils.visual_editor import timeline_render_frame\ntimeline_render_frame(${t.toFixed(6)})`
      );
      await presented();

      let frameSource = canvas;
      if (copyCtx) {
        copyCtx.drawImage(canvas, 0, 0, w, h);
        frameSource = copyCanvas;
      }
      const frame = new VideoFrame(frameSource, {
        timestamp: Math.round((i / fps) * 1e6),
        duration: frameDurationUs,
      });
      videoEncoder.encode(frame, { keyFrame: i % keyframeInterval === 0 });
      frame.close();

      while (videoEncoder.encodeQueueSize > 8) {
        await new Promise(r => setTimeout(r, 4));
      }
      if (onProgress && (i % 5 === 0 || i === totalFrames - 1)) {
        onProgress((i + 1) / totalFrames, i + 1, totalFrames);
      }
    }

    await videoEncoder.flush();
    videoEncoder.close();
    if (encError) throw encError;
  } catch (err) {
    try { videoEncoder.close(); } catch (_) {}
    throw err;
  } finally {
    // The timeline's bar comes back
    try {
      await pyodide.runPythonAsync("from datacut.utils.visual_editor import timeline_end_render\ntimeline_end_render()");
    } catch (_) {}
  }

  let hasAudio = false;
  if (mix && audio) {
    try {
      hasAudio = await encodeAudio(mix, audio.cfg, muxer);
    } catch (err) {
      console.warn("Audio export failed, continuing with video only:", err);
      audioNote = "encoding the sound failed: " + (err?.message || err);
    }
  }

  const blob = muxer.finalize();
  const safeName = String(sceneName || "datacut_scene").replace(/[^\w-]+/g, "_");
  const filename = `${safeName}_${w}x${h}_${fps}fps.mp4`;
  const durationSec = totalFrames / fps;
  const videoBytes = muxer.videoSamples.reduce((a, s) => a + s.data.byteLength, 0);
  const bitrateActual = durationSec > 0 ? Math.round((videoBytes * 8) / durationSec) : 0;
  return {
    blob, filename, fps, frameCount: totalFrames, hasAudio,
    audioCodec: hasAudio ? audio.kind : null,
    audioNote,
    bitrateActual,
    bitrateRequested: Number(bitrate) || 0,
  };
}
