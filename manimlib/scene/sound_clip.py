"""
Sounds added to a scene, as Scene.add_sound hands them back: each can fade in and out, have its
volume changed over time, be stopped early, and duck under narration.

    music = self.add_sound("music.mp3", gain=-6, fade_in=2, duck=True)
    with AudioContextManager(self, "overview1.wav"):       # or add_sound(..., voice=True)
        ...
    music.set_gain(-18, duration=1.5)    # from now, over a second and a half
    ...
    music.stop(fade_out=3)               # fading out from now, for three seconds

    voice = self.add_sound("overview1.wav", voice=True)
    voice.process_words("clave", lambda s: s.reverb(room=0.95, wet=0.6))   # as in a cathedral
    voice.process(lambda s: s.highpass(120), start=3.0, end=5.5)          # scene clock times

    self.add_sound("loop.wav", loop=True, fade_out=2)   # over and over until the scene ends,
                                                       # fading out over its last two seconds
    self.add_sound("ding.wav", loop=3)                  # three times over

All of it is written into the movie's audio, see SceneFileWriter: what can be known when a
sound is added, its fades, is applied there and then; what depends on what the scene goes on to
do, changes of volume, stopping it and ducking, once the scene is over, on the same events
every other sound of the scene is mixed from. A sound none of this is asked of is mixed exactly
as it always was.

Volumes are in decibels, as gain always has been: 0 is the sound as it was given, -6 about half
as loud, and a change of volume moves evenly in decibels between where it was and where it goes.
Fades are even in amplitude, from silence.

Playing a scene in a window, or in the browser, plays its sounds as they are, none of this
applied; but for process and process_words, which the browser hears too, for a sound which is a
WAV file or a Sound, asked of it before it starts playing.
"""
from __future__ import annotations

import numpy as np

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable, Sequence
    from manimlib.scene.sound import Sound
    from pydub import AudioSegment
    from manimlib.scene.scene_file_writer import SceneFileWriter


# How far a ducked sound drops under narration, in decibels, and how long it takes to get
# there before the voice comes in and to come back after it stops, in seconds
DEFAULT_DUCK_GAIN = -12.0
DEFAULT_DUCK_ATTACK = 0.15
DEFAULT_DUCK_RELEASE = 0.5

# Below this a sound is taken to be silent, so that a ramp down to "nothing" can be asked for
SILENT_DB = -120.0


class SoundClip(object):
    """
    One sound of a scene, from where it starts on the scene's clock.

    Handed back by Scene.add_sound. One made while nothing is being written, as in a window or
    while animations are being skipped, takes the same calls and does nothing with them.
    """

    def __init__(
        self,
        file_writer: SceneFileWriter | None = None,
        segment: AudioSegment | None = None,
        scene_start: float = 0.0,
        event: tuple | None = None,
        fade_in: float = 0.0,
        fade_out: float = 0.0,
        voice: bool = False,
        duck: bool | float = False,
        duck_attack: float = DEFAULT_DUCK_ATTACK,
        duck_release: float = DEFAULT_DUCK_RELEASE,
        loop: bool | int = False,
        source=None,
        transcription: dict | None = None,
        transcript=None,
        window_mixer=None,
    ):
        self.file_writer = file_writer
        self.window_mixer = window_mixer
        # What it was made from, a file's name or a Sound, for transcribing it, see transcript
        self.source = source
        # How to transcribe it unless told otherwise, see Scene.set_transcription
        self.transcription: dict = dict(transcription or {})
        self._transcripts: dict = {}
        # One handed over, a Transcript or a JSON file's name, used instead of transcribing
        self.given_transcript = transcript
        # In the browser, what plays it, so that what process does is heard there too: the
        # scene, and its entry in the scene's sound events, see Scene.add_sound
        self.browser_scene = None
        self.browser_event: tuple | None = None
        self.browser_gain: float = 0.0
        self.browser_gain_baked: bool = False
        self.browser_gain_to_background: float | None = None
        # As given, gain included, before anything here is done to it
        self.raw = segment
        self.scene_start = scene_start
        # Its entry in the file writer's audio_events, replaced whenever it is mixed anew
        self.event = event
        self.fade_in = max(float(fade_in), 0.0)
        self.fade_out = max(float(fade_out), 0.0)
        self.voice = voice
        if duck is True:
            duck = DEFAULT_DUCK_GAIN
        self.duck_gain: float | None = None if duck is False or duck is None else float(duck)
        self.duck_attack = max(float(duck_attack), 0.0)
        self.duck_release = max(float(duck_release), 0.0)
        # Played over and over, True for until stopped or the scene ends, a number for that
        # many times in all
        if loop is True or loop is False:
            self.loop = loop
        else:
            self.loop = max(int(loop), 1)
        # For loop=True with no stop, how far into the clip the scene ends, set once it has,
        # see SceneFileWriter.apply_sound_clip_changes
        self.loop_until: float | None = None
        # Changes of volume, as (seconds into the clip, decibels), in order. Before the first
        # the clip plays as given
        self.gain_keys: list[tuple[float, float]] = []
        # Where it is cut off and over how long it fades out to there, seconds into the clip
        self.stop_at: float | None = None
        self.stop_fade = 0.0
        # Stretches of it put through a function, see process: (from, to, function,
        # crossfade), seconds into the clip, in the order asked
        self.edits: list[tuple[float, float, Callable, float]] = []
        self._edited: tuple[int, AudioSegment] | None = None
        # Whether something asked of it since it was added has yet to be mixed in, see
        # SceneFileWriter.apply_sound_clip_changes
        self.pending = False

    @property
    def is_null(self) -> bool:
        if self.browser_scene is not None:
            return False
        return (self.file_writer is None and self.window_mixer is None) or self.raw is None

    @property
    def loops_until_end(self) -> bool:
        """Whether it goes on looping until the scene ends, there being nothing to stop it"""
        return self.loop is True and self.stop_at is None

    def source_length(self) -> float:
        """
        How long the sound is, once through. For a clip handed back while nothing is written,
        read from what it was made from the first time it is asked, so that waiting for it to
        end takes as long whether the scene is written, previewed or skipped through.
        """
        if self.raw is not None:
            return self.raw.duration_seconds
        if self.source is None:
            return 0.0
        if getattr(self, "_source_length", None) is None:
            self._source_length = _length_of(self.source)
        return self._source_length

    def full_length(self) -> float:
        """How long it plays for before any stop, looped as many times as it is"""
        length = self.source_length()
        if self.loop is True:
            if self.stop_at is not None:
                return max(self.stop_at, length)
            if self.loop_until is not None:
                return max(self.loop_until, 0.0)
            return length
        if self.loop:
            return length * self.loop
        return length

    @property
    def duration(self) -> float:
        """How long it plays for, in seconds, cut short by stop"""
        if self.raw is None and self.source is None:
            return 0.0
        length = self.full_length()
        if self.stop_at is not None:
            length = min(length, self.stop_at)
        return length

    def edited(self) -> AudioSegment:
        """
        The segment with every stretch asked for put through its function, see process: the
        very segment it was given where none was.
        """
        if not self.edits or self.raw is None:
            return self.raw
        if self._edited is not None and self._edited[0] == len(self.edits):
            return self._edited[1]
        from manimlib.scene.sound import Sound
        sound = Sound.from_segment(self.raw)
        for start, end, function, crossfade in self.edits:
            sound = process_stretch(sound, start, end, function, crossfade)
        width = 4 if self.raw.sample_width >= 3 else self.raw.sample_width
        seg = sound.to_segment(width)
        self._edited = (len(self.edits), seg)
        return seg

    def looped(self) -> AudioSegment:
        """The segment played over as many times as it is looped, cut to how long that is"""
        seg = self.edited()
        if not self.loop:
            return seg
        target_ms = int(round(self.full_length() * 1000))
        if target_ms <= len(seg):
            return seg if self.loop is True and self.loop_until is None else seg[:target_ms]
        times = -(-target_ms // max(len(seg), 1))
        return (seg * times)[:target_ms]

    @property
    def scene_end(self) -> float:
        return self.scene_start + self.duration

    # What is said in it

    def transcript(self, **options):
        """
        What is said in it, word by word, see manimlib.scene.transcript. `options` go to
        transcribe, over the scene's, see Scene.set_transcription. Cut short where it was
        stopped. Known even while nothing is being written, as when animations are skipped,
        so that waiting on its words takes the same time either way.
        """
        from manimlib.scene.sound import Sound
        from manimlib.scene.transcript import transcribe
        if self.given_transcript is not None:
            from manimlib.scene.transcript import Transcript
            if not isinstance(self.given_transcript, Transcript):
                self.given_transcript = Transcript.load(self.given_transcript)
            result = self.given_transcript
            if self.stop_at is not None and self.raw is not None:
                result = result.until(self.duration)
            return result
        if self.source is None:
            raise ValueError("A sound with nothing to transcribe")
        opts = {**self.transcription, **options}
        key = tuple(sorted(opts.items()))
        if key not in self._transcripts:
            source = self.source
            if not isinstance(source, (str, Sound)) and not hasattr(source, "__fspath__"):
                # A pydub AudioSegment
                source = Sound.from_segment(source)
            self._transcripts[key] = transcribe(source, **opts)
        result = self._transcripts[key]
        if self.stop_at is not None and self.raw is not None:
            result = result.until(self.duration)
        return result

    def at(
        self,
        phrase: str,
        occurrence: int = 1,
        end: bool = False,
        after: float | None = None,
        **options,
    ) -> float:
        """
        When on the scene's clock `phrase` begins to be said in it, or when it has been for
        end=True: what to hand Scene.wait_until. Found regardless of case, accents and
        punctuation; `occurrence` picks which time it is said, counting from 1, from `after`
        on the scene's clock where given.
        """
        within = 0.0 if after is None else max(after - self.scene_start, 0.0)
        return self.scene_start + self.transcript(**options).at(phrase, occurrence, end, after=within)

    def now(self) -> float:
        """How far into the clip the scene now is"""
        if self.file_writer is not None:
            scene = self.file_writer.scene
        elif self.window_mixer is not None:
            scene = self.window_mixer.scene
        else:
            scene = self.browser_scene
        return float(scene.get_time()) - self.scene_start

    def _notify_mixer(self) -> None:
        if self.window_mixer is not None:
            self.window_mixer.mark_dirty(self)

    # Asked for while the scene runs

    def set_gain(self, gain: float, duration: float = 0.0) -> SoundClip:
        """
        Takes the volume from wherever it is now to `gain` decibels, over `duration` seconds,
        or at once. Whatever was asked for after now is dropped, this being what happens next.
        """
        if self.is_null:
            return self
        start = max(self.now(), 0.0)
        current = gain_at(self.gain_keys, start)
        keys = [key for key in self.gain_keys if key[0] <= start]
        keys.append((start, current))
        keys.append((start + max(float(duration), 0.0), float(gain)))
        self.gain_keys = keys
        self.pending = True
        self._notify_mixer()
        return self

    def fade_to(self, gain: float, duration: float = 1.0) -> SoundClip:
        """set_gain, over a second unless said otherwise"""
        return self.set_gain(gain, duration)

    def process(
        self,
        function: Callable[[Sound], Sound],
        start: float | None = None,
        end: float | None = None,
        crossfade: float = 0.01,
    ) -> SoundClip:
        """
        Puts the stretch of it from `start` to `end` on the scene's clock, as `at` hands back,
        through `function`, from Sound to Sound, see manimlib.scene.sound; the whole of it where
        neither is given:

            voice.process(lambda s: s.reverb(room=0.9, wet=0.5), voice.at("es la"), voice.at("clave", end=True))

        What `function` hands back takes the stretch's place, crossfaded in and out over
        `crossfade` seconds just outside it so that nothing clicks, and may be longer, a
        reverb's tail say, which is then heard over what follows. Asked again, each is put
        through in turn. The movie written hears it, and the browser, for a WAV file or a Sound
        asked of before it starts playing; a window plays it as it was.
        """
        if self.is_null and self.browser_scene is None:
            return self
        a = 0.0 if start is None else max(float(start) - self.scene_start, 0.0)
        b = self.source_length() if end is None else float(end) - self.scene_start
        if b <= a:
            return self
        self.edits.append((a, b, function, max(float(crossfade), 0.0)))
        self.pending = True
        self._notify_mixer()
        if self.browser_scene is not None:
            self._play_edited_in_browser()
        return self

    def _play_edited_in_browser(self) -> None:
        """Has the browser play the sound with every edit, in place of what it was to play"""
        from manimlib.logger import log
        from manimlib.scene.sound import Sound
        scene = self.browser_scene
        if float(scene.get_time()) > self.scene_start + 1e-6:
            log.warning(
                "The browser has begun playing this sound, and plays it as it was: process it "
                "right after adding it"
            )
            return
        source = self.source
        if isinstance(source, Sound):
            sound = source.gain(self.browser_gain)
        else:
            sound = Sound.from_file(source)
        for start, end, function, crossfade in self.edits:
            sound = process_stretch(sound, start, end, function, crossfade)
        key = f"manimgl-sound-{id(self)}-edit-{len(self.edits)}"
        from manimlib.utils.browser_audio import browser_audio
        browser_audio.register_wav(key, sound.to_wav_bytes())
        events = scene._interactive_sound_events
        for i, event in enumerate(events):
            if event is self.browser_event:
                self.browser_event = (event[0], key, event[2])
                events[i] = self.browser_event
                break

    def process_words(
        self,
        phrase: str,
        function: Callable[[Sound], Sound],
        occurrence: int = 1,
        pad: float = 0.03,
        crossfade: float = 0.01,
        **options,
    ) -> SoundClip:
        """
        Puts what is said where `phrase` is through `function`, see process, from `pad` seconds
        before it begins to `pad` after it ends; `occurrence` picks which time it is said:

            voice.process_words("clave", lambda s: s.reverb(room=0.95, wet=0.6))

        Found as `at` finds it, transcribing the clip with `options` if it is not yet.
        """
        if self.is_null and self.browser_scene is None:
            return self
        start = self.at(phrase, occurrence, **options) - pad
        end = self.at(phrase, occurrence, end=True, **options) + pad
        return self.process(function, start, end, crossfade)

    def stop(self, fade_out: float = 0.0) -> SoundClip:
        """Fades it out from now over `fade_out` seconds, or cuts it off now"""
        if self.is_null:
            return self
        fade_out = max(float(fade_out), 0.0)
        self.stop_at = max(self.now(), 0.0) + fade_out
        self.stop_fade = fade_out
        self.pending = True
        self._notify_mixer()
        return self

    # Mixing

    def processed(self, duck_keys: Sequence[tuple[float, float]] = ()) -> AudioSegment:
        """
        The clip as it is to be heard: cut short where stopped, its volume changes and any
        ducking applied, and faded in and out. The very segment it was given where none of
        that changes anything.
        """
        if self.raw is None:
            return self.raw
        seg = self.looped()
        length = self.full_length()
        if self.stop_at is not None and self.stop_at < length:
            seg = seg[:int(round(self.stop_at * 1000))]
        fade_out = self.fade_out
        if self.stop_at is not None and self.stop_at <= length:
            fade_out = self.stop_fade
        elif self.loops_until_end and self.loop_until is None:
            # Where it ends is not known until the scene has, and its fade out goes there
            fade_out = 0.0
        keys = combine_gain_keys(self.gain_keys, duck_keys)
        if not keys and self.fade_in <= 0 and fade_out <= 0:
            return seg
        return apply_envelope(seg, keys, self.fade_in, fade_out)


def process_stretch(
    sound: Sound,
    start: float,
    end: float,
    function: Callable[[Sound], Sound],
    crossfade: float = 0.01,
) -> Sound:
    """
    `sound` with what it has from `start` to `end` seconds in put through `function`, see
    SoundClip.process: the stretch, faded in and out over `crossfade` seconds outside it, is
    taken out of the sound and what `function` makes of it put back in its place, overlaid from
    where it was taken, so that the two fades add up to the sound as it was wherever `function`
    leaves it alone.
    """
    from manimlib.scene.sound import Sound
    rate = sound.sample_rate
    n = len(sound)
    t = np.arange(n) / rate
    if crossfade > 0:
        mask = np.clip((t - (start - crossfade)) / crossfade, 0.0, 1.0)
        mask *= np.clip(((end + crossfade) - t) / crossfade, 0.0, 1.0)
    else:
        mask = ((t >= start) & (t < end)).astype(float)
    lo = max(int(np.floor((start - crossfade) * rate)), 0)
    hi = min(int(np.ceil((end + crossfade) * rate)), n)
    if hi <= lo:
        return sound
    samples = sound.samples.astype(np.float64)
    piece = Sound(samples[lo:hi] * mask[lo:hi, None], rate)
    rest = Sound(samples * (1.0 - mask[:, None]), rate)
    return rest.overlay(function(piece), at=lo / rate)


def _length_of(source) -> float:
    """How long a sound file, Sound or AudioSegment is, decoded as the movie's audio is"""
    from manimlib.scene.sound import Sound
    if isinstance(source, Sound):
        return source.duration
    if hasattr(source, "duration_seconds"):
        return source.duration_seconds
    from manimlib.utils.sounds import get_full_sound_file_path
    path = get_full_sound_file_path(source)
    try:
        from pydub import AudioSegment
    except ImportError:
        return Sound.from_file(path).duration
    return AudioSegment.from_file(path).duration_seconds


def gain_at(keys: Sequence[tuple[float, float]], t: float) -> float:
    """The volume, in decibels, `keys` put at `t`: even between keys, held past the last"""
    if not keys or t < keys[0][0]:
        return 0.0
    for (t0, g0), (t1, g1) in zip(keys, keys[1:]):
        if t0 <= t < t1:
            return g0 + (g1 - g0) * (t - t0) / (t1 - t0)
    # Past the last key, or on a step, two keys at one time, where the later one holds
    value = 0.0
    for tk, gk in keys:
        if tk <= t:
            value = gk
    return value


def combine_gain_keys(
    a: Sequence[tuple[float, float]],
    b: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Two sets of volume changes heard together: their decibels added, at every key of either"""
    if not a:
        return list(b)
    if not b:
        return list(a)
    times = sorted({t for t, _ in a} | {t for t, _ in b})
    return [(t, gain_at(a, t) + gain_at(b, t)) for t in times]


def duck_keys_for(
    clip: SoundClip,
    voices: Sequence[SoundClip],
) -> list[tuple[float, float]]:
    """
    The volume changes ducking puts on `clip`, in seconds into it: down by its duck gain over
    its attack before each stretch of narration, back up over its release after. Stretches
    closer together than that are run together rather than let the sound bob up between them.
    """
    if clip.duck_gain is None:
        return []
    spans = sorted(
        (v.scene_start, v.scene_end) for v in voices
        if v is not clip and not v.is_null and v.duration > 0
    )
    merged: list[list[float]] = []
    gap = clip.duck_attack + clip.duck_release
    for a, b in spans:
        if merged and a - merged[-1][1] <= gap:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    keys: list[tuple[float, float]] = []
    for a, b in merged:
        a -= clip.scene_start
        b -= clip.scene_start
        keys += [
            (a - clip.duck_attack, 0.0),
            (a, clip.duck_gain),
            (b, clip.duck_gain),
            (b + clip.duck_release, 0.0),
        ]
    return keys


def apply_envelope(
    seg: AudioSegment,
    keys: Sequence[tuple[float, float]],
    fade_in: float,
    fade_out: float,
) -> AudioSegment:
    """
    `seg` with its volume taken through `keys` (seconds, decibels), then faded in from silence
    over `fade_in` seconds and out to silence over its last `fade_out`, each sample scaled and
    kept within what its sample width can hold.
    """
    if seg.sample_width == 3:
        # numpy has no 24-bit integers
        seg = seg.set_sample_width(4)
    dtype = {1: np.int8, 2: np.int16, 4: np.int32}[seg.sample_width]
    samples = np.frombuffer(seg.raw_data, dtype=dtype).reshape(-1, seg.channels)
    n = len(samples)
    if n == 0:
        return seg
    t = np.arange(n) / seg.frame_rate

    scale = np.ones(n)
    if keys:
        times = np.array([k[0] for k in keys], dtype=float)
        gains = np.array([k[1] for k in keys], dtype=float)
        # np.interp wants times strictly increasing: a step, two keys at one time, has the
        # later one moved a hair later, so that it holds from there on as gain_at has it
        for i in range(1, len(times)):
            if times[i] <= times[i - 1]:
                times[i] = np.nextafter(times[i - 1], np.inf)
        # Held past the ends; before the first key the clip plays as given
        db = np.interp(t, times, gains)
        db[t < times[0]] = 0.0
        db = np.maximum(db, SILENT_DB)
        scale *= 10.0 ** (db / 20.0)
    if fade_in > 0:
        scale *= np.clip(t / fade_in, 0.0, 1.0)
    if fade_out > 0:
        length = n / seg.frame_rate
        scale *= np.clip((length - t) / fade_out, 0.0, 1.0)

    info = np.iinfo(dtype)
    out = np.clip(np.round(samples * scale[:, None]), info.min, info.max).astype(dtype)
    return seg._spawn(out.tobytes())
