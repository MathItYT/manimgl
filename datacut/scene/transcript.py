"""
What is said in a sound, word by word, with when each word is said, worked out by faster-whisper.

    voice = self.add_sound("overview1.wav", voice=True)
    self.wait_until(voice.at("the densest mathematics"))  # when those words begin
    self.play(Write(title))

    self.enable_subtitles()                              # an .srt beside the movie
    self.enable_subtitles(format="vtt")                  # a WebVTT .vtt instead, or both:
    self.enable_subtitles(format=("srt", "vtt"))

A transcript is worked out once for each sound, model and language and kept in manim's cache,
so that rendering again takes no time and gives the same timings: what the scene waits for does
not shift between renders.

A transcript can also go with the sound, as a file beside it named after it, overview1.wav's
being overview1.transcript.json, which is then used instead of whisper wherever it is found.
faster-whisper does not run in the browser. There the web editor transcribes the sound itself,
with Whisper on WebGPU (or WebAssembly), and writes that file beside it: a scene that needs a
transcript raises TranscriptionNeeded, and the editor offers to transcribe the sound and runs the
scene again. One can also be written on the desktop and brought along with the sound,

    python -m datacut.transcribe overview1.wav --language es

or handed to add_sound(..., transcript="narration.json") under any name. One written of
other audio than the sound's, the sound having been edited since say, is said to be so; on the
desktop whisper then works the sound out anew.

faster-whisper is not a dependency of datacut. Install it with

    pip install faster-whisper

On a Python faster-whisper's onnxruntime has no build for, 3.15 at the time of writing, its other
dependencies are enough, onnxruntime serving only its voice activity filter, which is not used:

    pip install "ctranslate2>=4" tokenizers huggingface_hub
    pip install --no-deps faster-whisper

It runs on the gpu where ctranslate2 finds CUDA 12's cuBLAS and cuDNN 9, and on the cpu
otherwise. A CUDA toolkit of another version does not do, nor does one without cuDNN, which none
comes with; NVIDIA's pip packages of both do, and are found wherever they are installed:

    pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12>=9,<10"
 Sounds are handed to it decoded, see Sound, so any format datacut reads will do, and
Sounds which were never files too.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass

from datacut.logger import log
from datacut.scene.sound import Sound

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Iterable

__all__ = [
    "Word", "Transcript", "TranscriptionNeeded", "transcribe", "transcript_file_for",
    "write_transcript_file",
]

# Bumped whenever what is cached changes meaning, so that old entries are worked out again
CACHE_VERSION = 1
# Nearly as accurate as large-v3 and several times faster; ~1.6GB, downloaded the first time
DEFAULT_MODEL = "large-v3-turbo"

_MODELS: dict[tuple, object] = {}
# Set once the gpu has failed, CUDA found but some of what it needs missing, which may only show
# once a model runs on it
_GPU_FAILED = False


@dataclass(frozen=True)
class Word:
    """One word said, from `start` to `end` seconds into the sound"""
    text: str
    start: float
    end: float
    probability: float = 1.0


def _normalized(text: str) -> str:
    """For finding words: lower case, without accents or punctuation"""
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"[^\w\s]", " ", text).strip()


def _tokens(text: str) -> list[str]:
    return _normalized(text).split()


class Transcript(object):
    """The words said in a sound, in order, see the module's docstring"""

    def __init__(self, words: Iterable[Word], language: str | None = None, duration: float = 0.0):
        self.words: list[Word] = list(words)
        self.language = language
        self.duration = duration

    def __repr__(self) -> str:
        return f"Transcript({len(self.words)} words, {self.language!r}: {self.text[:60]!r})"

    def __len__(self) -> int:
        return len(self.words)

    @property
    def text(self) -> str:
        return " ".join(w.text.strip() for w in self.words)

    # Finding what was said

    def find(self, phrase: str, occurrence: int = 1, after: float = 0.0) -> tuple[Word, Word]:
        """
        The first and last words of where `phrase` is said, the `occurrence`th time from
        `after` seconds in. Found regardless of case, accents and punctuation; a word whisper
        heard as two, or two as one, is still found, the phrase being matched letter by letter.
        """
        target = "".join(_tokens(phrase))
        if not target:
            raise ValueError("Nothing to find")
        # Each word's letters, run together, with where each word starts among them
        letters, starts = "", []
        for word in self.words:
            starts.append(len(letters))
            letters += "".join(_tokens(word.text))
        found = 0
        pos = 0
        while True:
            pos = letters.find(target, pos)
            if pos < 0:
                break
            # Only where the phrase starts at a word's start and ends at a word's end
            first = _word_at(starts, pos)
            last = _word_at(starts, pos + len(target) - 1)
            ends_cleanly = pos + len(target) == (
                starts[last + 1] if last + 1 < len(starts) else len(letters)
            )
            if starts[first] == pos and ends_cleanly and self.words[first].start >= after:
                found += 1
                if found == occurrence:
                    return self.words[first], self.words[last]
            pos += 1
        heard = self.text
        raise KeyError(
            f"{phrase!r} is not said" + (f" {occurrence} times" if occurrence > 1 else "")
            + (f" after {after}s" if after else "") + f"; what is said is: {heard!r}"
        )

    def at(self, phrase: str, occurrence: int = 1, end: bool = False, after: float = 0.0) -> float:
        """When `phrase` begins to be said, or when it has been, for end=True, in seconds"""
        first, last = self.find(phrase, occurrence, after)
        return last.end if end else first.start

    def shifted(self, offset: float) -> Transcript:
        """The same words, said `offset` seconds later"""
        return Transcript(
            (Word(w.text, w.start + offset, w.end + offset, w.probability) for w in self.words),
            self.language, self.duration,
        )

    def until(self, time: float) -> Transcript:
        """Only the words begun before `time` seconds, the last cut off there"""
        words = [
            Word(w.text, w.start, min(w.end, time), w.probability)
            for w in self.words if w.start < time
        ]
        return Transcript(words, self.language, min(self.duration, time))

    # Subtitles

    def groups(
        self,
        max_chars: int = 42,
        max_duration: float = 5.0,
        max_gap: float = 0.8,
    ) -> list[list[Word]]:
        """
        The words grouped into subtitles: a new one once a line would pass `max_chars`
        characters or `max_duration` seconds, at a pause longer than `max_gap` seconds, and after
        a sentence ends where the subtitle already has some length to it. Words whisper heard as
        nothing but space are left out.
        """
        groups: list[list[Word]] = []
        current: list[Word] = []

        def line(words):
            return " ".join(w.text.strip() for w in words)

        for word in self.words:
            text = word.text.strip()
            if not text:
                continue
            if current and (
                len(line(current)) + 1 + len(text) > max_chars
                or word.end - current[0].start > max_duration
                or word.start - current[-1].end > max_gap
            ):
                groups.append(current)
                current = []
            current.append(word)
            if text[-1] in ".?!…" and len(line(current)) > max_chars / 2:
                groups.append(current)
                current = []
        if current:
            groups.append(current)
        return groups

    def cues(self, **group_options) -> list[tuple[float, float, str]]:
        """
        Subtitles, (start, end, text), the words grouped as groups groups them, see there for
        the options: max_chars, max_duration and max_gap.
        """
        return [
            (g[0].start, g[-1].end, " ".join(w.text.strip() for w in g))
            for g in self.groups(**group_options)
        ]

    def to_srt(self, **cue_options) -> str:
        """As a SubRip (.srt) file, see cues for the options"""
        return cues_to_srt(self.cues(**cue_options))

    def to_vtt(self, **cue_options) -> str:
        """As a WebVTT (.vtt) file, for <track> in a web page, see cues for the options"""
        return cues_to_vtt(self.cues(**cue_options))

    # Kept

    def to_json(self) -> dict:
        return {
            "language": self.language,
            "duration": self.duration,
            "words": [[w.text, w.start, w.end, w.probability] for w in self.words],
        }

    def save(self, path: str, source_sha256: str | None = None) -> str:
        """Writes it to `path` as JSON, noting what audio it is of where given; hands back `path`"""
        data = self.to_json()
        if source_sha256 is not None:
            data["source_sha256"] = source_sha256
        # A word to a line, for a word misheard to be put right by hand
        words = data.pop("words")
        head = json.dumps(data, ensure_ascii=False)[1:-1]
        lines = ",\n".join("  " + json.dumps(w, ensure_ascii=False) for w in words)
        with open(path, "w", encoding="utf-8") as file:
            file.write("{" + head + ',\n "words": [\n' + lines + "\n ]}\n")
        return path

    @classmethod
    def load(cls, path: str) -> Transcript:
        """One written by save, or found beside a sound, see the module's docstring"""
        from datacut.utils.sounds import get_full_sound_file_path
        try:
            path = os.fspath(get_full_sound_file_path(os.fspath(path)))
        except OSError:
            pass
        with open(path, encoding="utf-8") as file:
            return cls.from_json(json.load(file))

    @classmethod
    def from_json(cls, data: dict) -> Transcript:
        return cls(
            (Word(t, s, e, p) for t, s, e, p in data["words"]),
            data.get("language"), data.get("duration", 0.0),
        )


def _word_at(starts: list[int], pos: int) -> int:
    """Which word the letter at `pos` belongs to"""
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if starts[mid] <= pos:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _srt_time(t: float) -> str:
    ms = max(int(round(t * 1000)), 0)
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def cues_to_srt(cues: Iterable[tuple[float, float, str]]) -> str:
    """Subtitles, (start, end, text), as a SubRip (.srt) file"""
    blocks = [
        f"{i}\n{_srt_time(start)} --> {_srt_time(end)}\n{text}\n"
        for i, (start, end, text) in enumerate(cues, 1)
    ]
    return "\n".join(blocks)


def _vtt_time(t: float) -> str:
    return _srt_time(t).replace(",", ".")


def _vtt_text(text: str) -> str:
    """A cue's text as WebVTT has it: &, < and > escaped, and no blank line, which ends a cue"""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return "\n".join(line for line in text.splitlines() if line.strip()) or " "


def cues_to_vtt(cues: Iterable[tuple[float, float, str]]) -> str:
    """Subtitles, (start, end, text), as a WebVTT (.vtt) file"""
    blocks = [
        f"{i}\n{_vtt_time(start)} --> {_vtt_time(end)}\n{_vtt_text(text)}\n"
        for i, (start, end, text) in enumerate(cues, 1)
    ]
    return "\n".join(["WEBVTT\n", *blocks])


# The subtitle files Scene.enable_subtitles can write, by extension
SUBTITLE_FORMATS = {"srt": cues_to_srt, "vtt": cues_to_vtt}


def parse_subtitle_formats(formats: str | Iterable[str]) -> tuple[str, ...]:
    """
    "srt", "vtt", "srt,vtt" or ("srt", "vtt") as a tuple of the formats, each once, in the
    order given; ValueError for one there is none of
    """
    if isinstance(formats, str):
        formats = formats.split(",")
    result: list[str] = []
    for name in formats:
        name = str(name).strip().lower().lstrip(".")
        if name not in SUBTITLE_FORMATS:
            raise ValueError(
                f"No subtitle format {name!r}: " + ", ".join(repr(f) for f in SUBTITLE_FORMATS)
            )
        if name not in result:
            result.append(name)
    if not result:
        raise ValueError("enable_subtitles needs a format: 'srt', 'vtt' or both")
    return tuple(result)


# Working it out

def _source_key(source: str | Sound) -> tuple[str, Sound | None]:
    """
    What identifies a sound's audio, and the Sound if it had to be read to know: a file's
    bytes, where it is one, so that a transcript already worked out needs no decoding.
    """
    h = hashlib.sha256()
    if isinstance(source, Sound):
        h.update(str(source.sample_rate).encode())
        h.update(str(source.samples.shape).encode())
        h.update(source.samples.tobytes())
        return h.hexdigest(), source
    from datacut.utils.sounds import get_full_sound_file_path
    path = get_full_sound_file_path(os.fspath(source))
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest(), None


def transcript_file_for(source) -> str | None:
    """
    Where the transcript going with sound file `source` is, beside it and named after it,
    overview1.wav's being overview1.transcript.json; None for a Sound, or a file not found.
    """
    if isinstance(source, Sound) or not isinstance(source, (str, os.PathLike)):
        return None
    from datacut.utils.sounds import get_full_sound_file_path
    try:
        path = os.fspath(get_full_sound_file_path(os.fspath(source)))
    except OSError:
        return None
    return os.path.splitext(path)[0] + ".transcript.json"


def write_transcript_file(source: str, **options) -> str:
    """
    Transcribes sound file `source` with `options`, see transcribe, and writes the transcript
    beside it, see transcript_file_for, for wherever whisper cannot run. Hands back its path.
    """
    path = transcript_file_for(source)
    if path is None:
        raise FileNotFoundError(source)
    source_key, _ = _source_key(source)
    transcript = transcribe(source, use_file=False, **options)
    return transcript.save(path, source_sha256=source_key)


class TranscriptionNeeded(RuntimeError):
    """
    Raised in the browser, where faster-whisper cannot run, for a sound with no transcript beside
    it. The web editor catches it: it transcribes the sound with Whisper on WebGPU (see
    editor/transcription.js), writes NAME.transcript.json beside it, and runs the scene again.
    Elsewhere, transcribe the sound on the desktop with `python -m datacut.transcribe`.

    Its message ends in a line the editor reads, `[datacut:transcribe] {...}`, with the sound's
    path and the options it was asked for.
    """

    MARKER = "[datacut:transcribe]"

    def __init__(self, source, language: str | None = None, model: str | None = None,
                 prompt: str | None = None):
        self.source = source
        self.language = language
        self.model = model
        self.prompt = prompt
        if isinstance(source, Sound):
            self.path = None
            name = "this Sound"
            how = "hand add_sound(..., transcript=...) a transcript of it"
        else:
            self.path = _full_sound_path(source)
            name = os.path.basename(os.fspath(source))
            stem = os.path.splitext(name)[0]
            how = (
                f"transcribe it in the editor (Whisper on WebGPU), or on the desktop with\n"
                f"    python -m datacut.transcribe {name}" + (f" --language {language}" if language else "")
                + f"\nand import {stem}.transcript.json beside it"
            )
        info = json.dumps({
            "path": self.path, "language": language, "model": model, "prompt": prompt,
        }, ensure_ascii=False)
        super().__init__(f"{name} has no transcript yet: {how}.\n{self.MARKER} {info}")


def _full_sound_path(source) -> str | None:
    from datacut.utils.sounds import get_full_sound_file_path
    try:
        return os.path.abspath(os.fspath(get_full_sound_file_path(os.fspath(source))))
    except OSError:
        return None


def _from_file_beside(source, source_key: str) -> Transcript | None:
    """The transcript going with `source`, where there is one of the same audio, see the docstring"""
    path = transcript_file_for(source)
    if path is None or not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    written_of = data.get("source_sha256")
    if written_of is not None and written_of != source_key:
        if sys.platform == "emscripten":
            log.warning(f"{path} was written of other audio than {source}'s; used all the same")
        else:
            log.warning(f"{path} was written of other audio than {source}'s; transcribing it anew")
            return None
    return Transcript.from_json(data)


def _cache_path(key: str) -> str:
    from datacut.utils.directories import get_cache_dir
    folder = os.path.join(get_cache_dir(), "transcripts")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, f"{key}.json")


def _find_cuda_libraries() -> None:
    """
    Lets ctranslate2 find the CUDA libraries NVIDIA's pip packages hold, nvidia-cublas-cu12 and
    nvidia-cudnn-cu12, which Windows would not look for in site-packages on its own. Nothing
    where they are not installed, or off Windows, where the packages see to it themselves.
    """
    global _CUDA_LIBRARIES_FOUND
    if _CUDA_LIBRARIES_FOUND or os.name != "nt":
        return
    _CUDA_LIBRARIES_FOUND = True
    try:
        import nvidia
    except ImportError:
        return
    import glob
    folders = [
        folder for root in getattr(nvidia, "__path__", [])
        for folder in sorted(glob.glob(os.path.join(root, "*", "bin")))
    ]
    for folder in folders:
        try:
            os.add_dll_directory(folder)
        except OSError:
            pass
    # ctranslate2 loads them by name, which looks along PATH rather than the folders above
    if folders:
        os.environ["PATH"] = os.pathsep.join(folders + [os.environ.get("PATH", "")])


_CUDA_LIBRARIES_FOUND = False


def _model(name: str, device: str, compute_type: str | None):
    """
    A loaded model, kept for the next sound, and the device it is on: for "auto" the gpu if it
    can be, else the cpu.
    """
    _find_cuda_libraries()
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise ImportError(
            "Transcribing needs faster-whisper; see datacut.scene.transcript for how to "
            "install it"
        ) from error
    attempts = [(device, compute_type)]
    if device == "auto":
        attempts = [("cpu", compute_type or "int8")]
        if not _GPU_FAILED:
            attempts.insert(0, ("cuda", compute_type or "float16"))
    last_error = None
    for dev, ctype in attempts:
        key = (name, dev, ctype)
        if key in _MODELS:
            return _MODELS[key], dev
        try:
            model = WhisperModel(name, device=dev, compute_type=ctype or "default")
            _MODELS[key] = model
            return model, dev
        except Exception as error:
            last_error = error
    raise last_error


def transcribe(
    source: str | Sound,
    language: str | None = None,
    model: str = DEFAULT_MODEL,
    device: str = "auto",
    compute_type: str | None = None,
    prompt: str | None = None,
    use_file: bool = True,
) -> Transcript:
    """
    The words said in `source`, a sound file or a Sound, with when each is said.

    language: its language code, "es" say, or None for whisper to tell
    model: which whisper model, large-v3-turbo unless said otherwise; from "tiny" through
        "base", "small", "medium" to "large-v3" they are slower and more accurate in that
        order, large-v3-turbo about as accurate as large-v3 at a fraction of its time
    prompt: words whisper should expect, names and terms it might otherwise mishear

    Worked out once and kept in manim's cache, see the module's docstring. A transcript
    beside the file, see transcript_file_for, is used instead where there is one, whatever the
    options, unless `use_file` is False.
    """
    source_key, sound = _source_key(source)
    if use_file:
        beside = _from_file_beside(source, source_key)
        if beside is not None:
            return beside
    if sys.platform == "emscripten":
        raise TranscriptionNeeded(source, language=language, model=model, prompt=prompt)
    key = hashlib.sha256(json.dumps(
        [CACHE_VERSION, source_key, model, language, prompt], ensure_ascii=False,
    ).encode()).hexdigest()[:32]
    path = _cache_path(key)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as file:
            return Transcript.from_json(json.load(file))

    if sound is None:
        sound = Sound.from_file(os.fspath(source))
    audio = sound.to_mono().resample(16000).samples[:, 0]
    name = source if isinstance(source, str) else repr(sound)
    log.info(f"Transcribing {name} with whisper {model}")
    whisper, used = _model(model, device, compute_type)
    try:
        segments, info = whisper.transcribe(
            audio, language=language, word_timestamps=True, vad_filter=False,
            initial_prompt=prompt,
        )
        words = [
            Word(w.word, float(w.start), float(w.end), float(w.probability))
            for segment in segments for w in (segment.words or [])
        ]
    except RuntimeError:
        if device != "auto" or used != "cuda":
            raise
        # CUDA found but not all of it, which only showed once it ran: the cpu from now on
        global _GPU_FAILED
        _GPU_FAILED = True
        for k in [k for k in _MODELS if k[1] == "cuda"]:
            del _MODELS[k]
        log.info("Transcribing on the cpu, the gpu lacking what whisper needs to run on it")
        return transcribe(source, language, model, "auto", compute_type, prompt, use_file)
    transcript = Transcript(words, info.language, float(info.duration))
    with open(path, "w", encoding="utf-8") as file:
        json.dump(transcript.to_json(), file, ensure_ascii=False)
    return transcript
