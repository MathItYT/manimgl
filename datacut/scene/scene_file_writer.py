from __future__ import annotations

import os
import platform
import shutil
import subprocess as sp
import sys

import numpy as np
if sys.platform != "emscripten":
    from pydub import AudioSegment
else:
    AudioSegment = None
from tqdm.auto import tqdm as ProgressDisplay
from pathlib import Path

from datacut.logger import log
from datacut.mobject.mobject import Mobject
from datacut.utils.file_ops import guarantee_existence
from datacut.camera.camera import FrameStream
from datacut.scene.sound import Sound
from datacut.scene.sound_clip import SoundClip
from datacut.scene.sound_clip import duck_keys_for
from datacut.utils.sounds import get_full_sound_file_path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from PIL.Image import Image

    from datacut.scene.scene import Scene


# Named ways of encoding a movie, see the --quality flag. Set before the scene runs, so that
# what the scene sets of its own, its crf say, still has the last word.
QUALITY_PROFILES: dict[str, dict] = {
    # Quick to write and small, to look at what was made
    "preview": dict(video_codec="libx264", pixel_format="yuv420p", crf=28, preset="veryfast"),
    # For uploading: little lost, playing everywhere, and playable before it has all arrived
    "youtube": dict(
        video_codec="libx264", pixel_format="yuv420p", crf=16, preset="slow",
        container_flags=["-movflags", "+faststart"],
    ),
    # For editing further: ProRes 422 HQ, ten bits, as Resolve, Premiere and Final Cut take it
    "master": dict(
        video_codec="prores_ks", pixel_format="yuv422p10le", crf=None, preset=None,
        movie_flags=["-profile:v", "3", "-vendor", "apl0"], movie_file_extension=".mov",
        note="ProRes for editing, which Windows' own player does not open",
    ),
    # With the background left transparent, to be laid over other footage: ProRes 4444 with its
    # alpha, ten bits, as Resolve, Premiere and Final Cut take it
    "alpha": dict(
        video_codec="prores_ks", pixel_format="yuva444p10le", crf=None, preset=None,
        movie_flags=["-profile:v", "4", "-vendor", "apl0"], movie_file_extension=".mov",
        transparent=True, png_mode="RGBA",
        note="ProRes 4444 with a transparent background, for laying over other footage",
    ),
    # Every pixel exactly as drawn, as rgb, for measuring against
    "lossless": dict(
        video_codec="libx264rgb", pixel_format="rgb24", crf=0, preset="veryfast", encoder="cpu",
        note="exact rgb, which players decoding on the graphics card do not open",
    ),
}
# Pixel formats the graphics cards' H.264 encoders take
HARDWARE_PIXEL_FORMATS = ("yuv420p", "nv12", "yuv444p")
# The H.264 encoders tried, in order, see hardware_h264_encoder
HARDWARE_H264_ENCODERS = ("h264_nvenc", "h264_amf", "h264_qsv")
_hardware_h264: dict[str, str | None] = {}
# x264's presets, as NVENC's, which run p1, fastest, to p7, best
NVENC_PRESETS = {
    "ultrafast": "p1", "superfast": "p1", "veryfast": "p2", "faster": "p3", "fast": "p4",
    "medium": "p5", "slow": "p6", "slower": "p7", "veryslow": "p7", "placebo": "p7",
}


def hardware_h264_encoder(ffmpeg_bin: str = "ffmpeg") -> str | None:
    """
    The first of the graphics card's H.264 encoders ffmpeg has which encodes here, found by
    having each encode a few frames, once a run. None where there is none.
    """
    if ffmpeg_bin in _hardware_h264:
        return _hardware_h264[ffmpeg_bin]
    found = None
    for codec in HARDWARE_H264_ENCODERS:
        try:
            result = sp.run(
                [ffmpeg_bin, "-v", "error", "-f", "lavfi", "-i", "color=size=256x256:rate=30",
                 "-frames:v", "3", "-c:v", codec, "-f", "null", "-"],
                capture_output=True, timeout=20,
            )
        except (OSError, sp.TimeoutExpired):
            continue
        if result.returncode == 0:
            found = codec
            break
    _hardware_h264[ffmpeg_bin] = found
    return found


def hardware_quality_options(codec: str, crf: int | None, preset: str | None) -> list[str]:
    """crf and preset, as x264 has them, in a graphics card encoder's own terms"""
    quality = 23 if crf is None else int(crf)
    if codec == "h264_nvenc":
        options = ["-preset", NVENC_PRESETS.get(preset or "medium", "p5")]
        if quality <= 0:
            return options + ["-tune", "lossless"]
        # No B-frames: NVENC gives them a coarser quantizer than the P-frames around them, and
        # what changes little from a frame to the next, a thin stroke being drawn or something
        # fading in, is dropped in them and caught up at the next P-frame, every fourth frame,
        # so that it moves at a quarter of the frame rate
        return options + ["-tune", "hq", "-rc", "vbr", "-cq", str(quality), "-b:v", "0", "-bf", "0"]
    if codec == "h264_amf":
        return ["-quality", "quality", "-rc", "cqp",
                "-qp_i", str(quality), "-qp_p", str(quality), "-qp_b", str(quality)]
    if codec == "h264_qsv":
        return ["-global_quality", str(max(quality, 1))]
    return []


# What a movie says of its colors. Left unsaid, ffmpeg turns rgb into yuv as BT.601 has it, while
# players take a movie saying nothing, of HD size, to be BT.709, and turn it back into rgb by
# another reckoning than it was made with: reds and oranges go towards yellow, and every color's
# saturation shifts. Made as BT.709, see open_movie_pipe, and said to be, it is seen as drawn.
COLOR_TAGS = [
    "-colorspace", "bt709", "-color_primaries", "bt709",
    "-color_trc", "bt709", "-color_range", "tv",
]


def chapter_file_name(name: str, limit: int = 60) -> str:
    """A chapter's name made fit to name a file with"""
    import re
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip().rstrip(".")
    return (name[:limit].rstrip() or "Chapter")


class PieceMismatch(RuntimeError):
    """A piece taken from before does not match its chapter played again, see check_pieces_taken"""


class SceneFileWriter(object):
    def __init__(
        self,
        scene: Scene,
        write_to_movie: bool = False,
        subdivide_output: bool = False,
        png_mode: str = "RGBA",
        save_last_frame: bool = False,
        movie_file_extension: str = ".mp4",
        # Where should this be written
        output_directory: str = ".",
        file_name: str | None = None,
        open_file_upon_completion: bool = False,
        show_file_location_upon_completion: bool = False,
        quiet: bool = False,
        total_frames: int = 0,
        progress_description_len: int = 40,
        # Name of the binary used for ffmpeg
        ffmpeg_bin: str = "ffmpeg",
        video_codec: str = "libx264",
        pixel_format: str = "yuv420p",
        # How hard the encoder should try, where zero means keep every pixel exactly. Left
        # unsaid the encoder's default stands, which throws away a good deal, so it is worth
        # setting for anything a frame will be measured against.
        crf: int | None = None,
        preset: str | None = "fast",
        saturation: float = 1.0,
        gamma: float = 1.0,
        # How the movie is encoded, named, see QUALITY_PROFILES; what the scene sets of its
        # own, its crf say, still has the last word
        quality: str | None = None,
        # Where H.264 is encoded: "auto", on the graphics card's encoder where there is one
        # and on the processor otherwise, "gpu" or "cpu", see hardware_h264_encoder
        encoder: str = "auto",
        # Every play and wait a chapter of the movie, and each written on its own too
        chapters: bool = False,
        # Only chapters which could have changed drawn again, see datacut.scene.incremental
        incremental: bool = False,
        # Only what follows the first chapter which could have changed drawn again, the rest
        # taken from before, see datacut.scene.section_cache
        cache_sections: bool = False,
        # Only this stretch of the scene, (start, end) in seconds, end below zero for the end
        time_range: tuple[float, float] | None = None,
        # The chapters the scene names, as timestamps to paste in a YouTube description,
        # written beside the movie as <movie>.chapters.txt, see datacut.scene.publishing
        youtube_chapters: bool = True,
        # What the first of those is called when the scene names nothing at its start
        chapter_intro_name: str = "Intro",
        # Put after the file's name, _9x16 for an aspect variant say, see --variants
        file_name_suffix: str = "",
        # How big a thumbnail is, see Scene.thumbnail
        thumbnail_resolution: tuple[int, int] | str = (1280, 720),
    ):
        self.scene: Scene = scene
        self.encoder = encoder
        self.quality = quality
        # The ffmpeg encoder the movie was written with, once it is known, see video_options
        self.encoder_used: str | None = None
        # Said to the encoder, and to the file every time it is written, see QUALITY_PROFILES
        self.movie_flags: list[str] = []
        self.container_flags: list[str] = []
        # The background left transparent whatever the scene sets, see Scene.draw_frame
        self.transparent = False
        self.chapters = chapters
        self.youtube_chapters = youtube_chapters
        self.chapter_intro_name = chapter_intro_name
        self.file_name_suffix = file_name_suffix or ""
        self.thumbnail_resolution = thumbnail_resolution
        # Thumbnails saved, see Scene.thumbnail
        self.thumbnail_paths: list[str] = []
        self.incremental = incremental
        self.cache_sections = cache_sections
        # The chain of keys of the pieces, see datacut.scene.section_cache
        self.section_cache = None
        # Pieces kept, by file name, with their number of frames, see load_piece_manifest
        self.piece_manifest: dict[str, int] | None = None
        # The pieces of the movie, see begin_chapter: (path, frames written, taken from before)
        self.pieces: list[list] = []
        self.piece_dry = False
        self.time_range = time_range
        if time_range is not None:
            start, end = time_range
            # A movie of its own, rather than in place of the whole scene's
            # A decimal comma, a point being taken for the start of an extension
            span = (f"{start:g}s-{end:g}s" if end >= 0 else f"{start:g}s-end").replace(".", ",")
            file_name = f"{file_name or str(scene)}_{span}"
        self.write_to_movie = write_to_movie
        self.subdivide_output = subdivide_output
        self.png_mode = png_mode
        self.save_last_frame = save_last_frame
        self.movie_file_extension = movie_file_extension
        self.output_directory = output_directory
        self.file_name = file_name
        self.open_file_upon_completion = open_file_upon_completion
        self.show_file_location_upon_completion = show_file_location_upon_completion
        self.quiet = quiet
        self.total_frames = total_frames
        self.progress_description_len = progress_description_len
        self.ffmpeg_bin = ffmpeg_bin
        self.video_codec = video_codec
        self.pixel_format = pixel_format
        self.crf = crf
        self.preset = preset
        if quality is not None:
            self.apply_quality(quality)
        self.saturation = saturation
        self.gamma = gamma

        # State during file writing
        self.writing_process: sp.Popen | None = None
        self.progress_display: ProgressDisplay | None = None
        self.ended_with_interrupt: bool = False
        self.output_time: float = 0.0
        self.audio_time_offset: float = 0.0
        self.audio_events: list[tuple[float, object, float | None]] = []
        # Every sound added, for what is asked of them after, see apply_sound_clip_changes
        self.sound_clips: list[SoundClip] = []
        # What the whole of the audio is put through before it goes in the movie, see
        # Scene.set_master_audio
        self.master_audio = None
        # How subtitles are grouped, None for none to be written, see Scene.enable_subtitles
        self.subtitle_options: dict | None = None
        # Which files they are written as, "srt" and/or "vtt"
        self.subtitle_formats: tuple[str, ...] = ("srt",)

        self.init_output_directories()
        self.init_audio()

    # Output directories and files
    def init_output_directories(self) -> None:
        if self.save_last_frame:
            self.image_file_path = self.init_image_file_path()
        if self.write_to_movie:
            self.movie_file_path = self.init_movie_file_path()
        if self.subdivide_output:
            self.partial_movie_directory = self.init_partial_movie_directory()

    def init_image_file_path(self) -> Path:
        return self.get_output_file_rootname().with_suffix(".png")

    def init_movie_file_path(self) -> Path:
        return self.get_output_file_rootname().with_suffix(self.movie_file_extension)

    def init_partial_movie_directory(self):
        return guarantee_existence(self.get_output_file_rootname())

    def get_output_file_rootname(self) -> Path:
        return Path(
            guarantee_existence(self.output_directory),
            self.get_output_file_name()
        )

    def get_output_file_name(self) -> str:
        return self._get_output_file_name() + self.file_name_suffix

    def _get_output_file_name(self) -> str:
        if self.file_name:
            return self.file_name
        # Otherwise, use the name of the scene, potentially
        # appending animation numbers
        name = str(self.scene)
        saan = self.scene.start_at_animation_number
        eaan = self.scene.end_at_animation_number
        if saan is not None:
            name += f"_{saan}"
        if eaan is not None:
            name += f"_{eaan}"
        return name

    # Directory getters
    def get_image_file_path(self) -> str:
        return self.image_file_path

    def get_next_partial_movie_path(self) -> str:
        result = Path(self.partial_movie_directory, f"{self.scene.num_plays:05}")
        return result.with_suffix(self.movie_file_extension)

    def get_movie_file_path(self) -> str:
        return self.movie_file_path

    # Sound
    def init_audio(self) -> None:
        self.includes_sound: bool = False

    def create_audio_segment(self) -> None:
        if sys.platform == "emscripten":
            return
        self.audio_segment = AudioSegment.silent()

    def add_audio_segment(
        self,
        new_segment: AudioSegment,
        time: float | None = None,
        gain_to_background: float | None = None
    ) -> None:
        if not self.includes_sound:
            self.includes_sound = True
            self.create_audio_segment()
        segment = self.audio_segment
        curr_end = segment.duration_seconds
        if time is None:
            time = curr_end
        if time < 0:
            raise Exception("Adding sound at timestamp < 0")

        new_end = time + new_segment.duration_seconds
        diff = new_end - curr_end
        if diff > 0:
            segment = segment.append(
                AudioSegment.silent(int(np.ceil(diff * 1000))),
                crossfade=0,
            )
        self.audio_segment = segment.overlay(
            new_segment,
            position=int(1000 * time),
            gain_during_overlay=gain_to_background,
        )

    def add_sound(
        self,
        sound_file: str | Sound | AudioSegment,
        time: float | None = None,
        gain: float | None = None,
        gain_to_background: float | None = None,
        fade_in: float = 0.0,
        fade_out: float = 0.0,
        voice: bool = False,
        duck: bool | float = False,
        scene_start: float | None = None,
        loop: bool | int = False,
        transcription: dict | None = None,
        transcript=None,
    ) -> SoundClip:
        """
        Mixes a sound in at `time`, and hands back the SoundClip which can change it later,
        see datacut.scene.sound_clip, where what fade_in, fade_out, voice and duck mean is
        set out. The sound is a file's name, a Sound, or a pydub AudioSegment.
        `scene_start` is where it starts on the scene's clock, which is what its
        later changes are timed against, `time` by default. `loop` plays it over and over,
        until stopped or the scene ends for True, or that many times in all.
        """
        if sys.platform == "emscripten":
            # Browser audio is handled by BrowserAudio. Scene.add_sound() records
            # the event without decoding it through pydub/audioop.
            return SoundClip(
                source=sound_file, scene_start=scene_start or time or 0.0,
                transcription=transcription, transcript=transcript,
            )
        if isinstance(sound_file, Sound):
            new_segment = sound_file.to_segment()
        elif isinstance(sound_file, AudioSegment):
            new_segment = sound_file
        else:
            file_path = get_full_sound_file_path(sound_file)
            new_segment = AudioSegment.from_file(file_path)
        if gain:
            new_segment = new_segment.apply_gain(gain)
        clip = SoundClip(
            self, new_segment,
            scene_start=(time if scene_start is None else scene_start) or 0.0,
            fade_in=fade_in, fade_out=fade_out, voice=voice, duck=duck, loop=loop,
            source=sound_file, transcription=transcription, transcript=transcript,
        )
        # What can be known now, its fades, goes in now; the very segment where there are none
        new_segment = clip.processed()
        scene_time = time
        if scene_time is not None:
            self.audio_events.append((scene_time, new_segment, gain_to_background))
            clip.event = self.audio_events[-1]
            time = scene_time - self.audio_time_offset
        self.sound_clips.append(clip)
        self.add_audio_segment(new_segment, time, gain_to_background)
        return clip

    def apply_sound_clip_changes(self) -> None:
        """
        Mixes in what was asked of sounds after they were added: changes of volume, stopping
        them, and ducking under narration, which depends on every voice the scene went on to
        add. Each such sound's event is replaced by the sound as it is now to be heard, and the
        audio mixed again from the events, as VideoMobject does with what it changes.

        Run again, it does nothing but what has changed since. Scenes asking none of this
        leave their audio as it is. Audio replayed after a seek, see replay_audio_from, is
        mixed again from the events like the rest.
        """
        clips = [c for c in self.sound_clips if not c.is_null and c.event is not None]
        if not clips:
            return
        # A sound looping until the scene ends loops until now, which is the end of it once
        # the scene is over, before anything is reckoned from how long the sounds play
        now = float(self.scene.get_time())
        for clip in clips:
            if clip.loops_until_end:
                clip.loop_until = now - clip.scene_start
        voices = [c for c in clips if c.voice]
        replacements = {}
        for clip in clips:
            duck = duck_keys_for(clip, voices) if clip.duck_gain is not None else []
            state = (
                tuple(clip.gain_keys), clip.stop_at, clip.stop_fade, tuple(duck),
                clip.loop_until, len(clip.edits),
            )
            applied = getattr(clip, "_applied_state", None)
            if applied is None:
                # As added, which is what was mixed in then
                applied = ((), None, 0.0, (), None, 0)
            if state == applied:
                continue
            clip._applied_state = state
            ev_time, _, gain_bg = clip.event
            replacements[id(clip.event)] = (clip, (ev_time, clip.processed(duck), gain_bg))
        if not replacements:
            return
        new_events = []
        for ev in self.audio_events:
            found = replacements.get(id(ev))
            if found is None:
                new_events.append(ev)
                continue
            clip, replacement = found
            clip.event = replacement
            new_events.append(replacement)
        self.audio_events = new_events
        self.includes_sound = False
        self.create_audio_segment()
        for ev_time, seg, gain_bg in self.audio_events:
            self.add_audio_segment(seg, ev_time - self.audio_time_offset, gain_bg)

    def get_output_time(self) -> float:
        return self.output_time

    def set_audio_time_offset(self, offset: float) -> None:
        self.audio_time_offset = offset

    def replay_audio_from(self, scene_time: float) -> None:
        """Replay audio events from the requested scene time on the output timeline."""
        output_start = self.output_time

        for event_time, segment, gain_to_background in self.audio_events:
            # The event already finished before the seek.
            if event_time + segment.duration_seconds <= scene_time:
                continue

            # If the event started before the seek, discard the part that has
            # already elapsed and play the remaining portion immediately.
            if event_time < scene_time:
                elapsed = scene_time - event_time
                segment = segment[int(elapsed * 1000):]
                output_time = output_start
            else:
                output_time = output_start + event_time - scene_time

            self.add_audio_segment(segment, output_time, gain_to_background)

    # Writers
    def writes_in_pieces(self) -> bool:
        return (self.incremental or self.cache_sections) and self.write_to_movie and not self.subdivide_output

    def begin(self) -> None:
        if self.writes_in_pieces():
            # Written a chapter at a time, see begin_chapter
            return
        if not self.subdivide_output and self.write_to_movie:
            # Opened with the first frame rather than now, so that how the movie is encoded,
            # its crf or pixel format, may still be set in the scene's setup or construct
            self.pending_movie_path = self.get_movie_file_path()

    # Pieces, see datacut.scene.incremental

    def pieces_dir(self) -> Path:
        movie = Path(self.get_movie_file_path())
        folder = Path(movie.parent, ".sections" if self.cache_sections else ".incremental", movie.stem)
        guarantee_existence(folder)
        return folder

    def piece_settings(self) -> tuple:
        camera = self.scene.camera
        return (
            tuple(camera.get_pixel_shape()), camera.fps, getattr(camera, "samples", None),
            self.video_codec, self.pixel_format, self.crf, self.preset, self.quality,
            self.encoder, self.saturation, self.gamma, self.movie_file_extension,
            self.transparent, tuple(self.movie_flags),
        )

    def end_piece(self) -> None:
        if self.pieces and not self.pieces[-1][2] and self.writing_process is not None:
            self.close_movie_pipe(final=False)
        self.piece_dry = False
        self.scene.dry_run = False

    def load_piece_manifest(self) -> dict[str, int]:
        """The pieces kept, by file name, with how many frames each has"""
        if self.piece_manifest is None:
            import json
            try:
                with open(Path(self.pieces_dir(), "manifest.json"), encoding="utf-8") as file:
                    data = json.load(file)
                self.piece_manifest = {str(k): int(v) for k, v in data.get("pieces", {}).items()}
            except (OSError, ValueError, AttributeError, TypeError):
                self.piece_manifest = {}
        return self.piece_manifest

    def save_piece_manifest(self) -> None:
        import json
        folder = self.pieces_dir()
        manifest = {
            name: frames for name, frames in self.load_piece_manifest().items()
            if os.path.exists(Path(folder, name))
        }
        for path, frames, _ in self.pieces:
            if frames > 0 and os.path.exists(path):
                manifest[os.path.basename(path)] = frames
        self.piece_manifest = manifest
        with open(Path(folder, "manifest.json"), "w", encoding="utf-8") as file:
            json.dump({"pieces": manifest}, file, indent=0, sort_keys=True)

    def begin_chapter(self, animations: list, extra=None) -> None:
        """
        A chapter is about to be played: written as a piece of its own, or, if a piece with
        the same fingerprint was written before, played without being drawn and that piece
        used, see datacut.scene.incremental and datacut.scene.section_cache. `extra` is what
        else its frames depend on, a wait's duration say.
        """
        if not self.writes_in_pieces():
            return
        self.end_piece()
        if self.scene.skip_animations:
            return
        from datacut.scene.incremental import chapter_key
        key = chapter_key(self.scene, animations, self.piece_settings(), extra)
        if self.cache_sections:
            if self.section_cache is None:
                from datacut.scene.section_cache import SectionCache
                self.section_cache = SectionCache(self)
            key = self.section_cache.next_key(key, sys._getframe(1))
        path = str(Path(self.pieces_dir(), key[:32] + self.movie_file_extension))
        cached = os.path.exists(path)
        if self.cache_sections:
            # Only a piece listed, with its frames, and none if the inputs cannot be vouched for
            cached = (
                cached and self.section_cache.usable
                and os.path.basename(path) in self.load_piece_manifest()
            )
        self.pieces.append([path, 0, cached])
        if cached:
            self.piece_dry = True
            self.scene.dry_run = True
        else:
            self.open_movie_pipe(path)

    def finish_pieces(self) -> None:
        """The pieces put together, without encoding them again, as the movie"""
        self.end_piece()
        used = [p for p in self.pieces if p[1] > 0]
        movie = self.get_movie_file_path()
        folder = self.pieces_dir()
        self.check_pieces_taken()
        if not used:
            return
        list_path = Path(folder, "pieces.txt")
        with open(list_path, "w", encoding="utf-8") as file:
            for path, _, _ in used:
                file.write("file '" + str(path).replace("\\", "/").replace("'", "'\\''") + "'\n")
        stem, ext = os.path.splitext(movie)
        temp = stem + "_temp" + ext
        sp.call([
            self.ffmpeg_bin, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0",
            "-i", str(list_path), "-c", "copy", *self.container_flags, temp,
        ])
        os.remove(list_path)
        shutil.move(temp, movie)
        self.movie_file_path = movie
        if not self.ended_with_interrupt:
            # Pieces no longer part of the scene go
            keep = {os.path.normcase(os.path.abspath(p[0])) for p in self.pieces}
            for name in os.listdir(folder):
                full = os.path.normcase(os.path.abspath(os.path.join(folder, name)))
                if name.endswith(self.movie_file_extension) and full not in keep:
                    os.remove(full)
        self.save_piece_manifest()
        if not self.quiet:
            reused = sum(1 for p in used if p[2])
            log.info(
                f"{'Cached sections' if self.cache_sections else 'Incremental'}: "
                f"{len(used) - reused} of {len(used)} chapters drawn, "
                f"{reused} taken from before"
            )

    def check_pieces_taken(self) -> None:
        """
        Every piece taken from before has as many frames as playing its chapter again came
        to, as the manifest has them. One which has not, and those after it, are deleted, and
        no movie is written, rather than a wrong one: writing again draws them.
        """
        manifest = self.load_piece_manifest()
        for index, (path, frames, cached) in enumerate(self.pieces):
            name = os.path.basename(path)
            if not cached or name not in manifest or manifest[name] == frames:
                continue
            expected = manifest[name]
            for later_path, _, later_cached in self.pieces[index:]:
                if later_cached and os.path.exists(later_path):
                    os.remove(later_path)
                manifest.pop(os.path.basename(later_path), None)
            self.save_piece_manifest()
            movie = self.get_movie_file_path()
            if os.path.exists(movie):
                os.remove(movie)
            raise PieceMismatch(
                f"A chapter taken from before has {expected} frames, but playing it again came "
                f"to {frames}: the scene does not play the same "
                "way twice from the same state. Those pieces were deleted and no movie was "
                "written; write it again to draw them."
            )

    def open_pending_movie_pipe(self) -> None:
        path = getattr(self, "pending_movie_path", None)
        if path is not None and self.writing_process is None:
            self.pending_movie_path = None
            self.open_movie_pipe(path)

    def begin_animation(self) -> None:
        if self.subdivide_output and self.write_to_movie:
            self.open_movie_pipe(self.get_next_partial_movie_path())

    def end_animation(self) -> None:
        if self.subdivide_output and self.write_to_movie:
            self.close_movie_pipe()

    def finish(self) -> None:
        if not self.subdivide_output and self.write_to_movie:
            if self.writes_in_pieces():
                self.finish_pieces()
                if self.progress_display is not None:
                    self.progress_display.close()
                    self.progress_display = None
            else:
                self.close_movie_pipe()
            if self.includes_sound:
                self.add_sound_to_video()
            summary = self.scene.performance.summary() if hasattr(self.scene, "performance") else None
            if summary and not self.quiet:
                log.info(f"Written at {summary}, encoded by {self.encoder_used}")
            if not self.ended_with_interrupt:
                if self.time_range is not None:
                    self.cut_to_time_range()
                if self.chapters:
                    self.write_chapters()
                if self.youtube_chapters:
                    self.write_youtube_chapters()
            self.print_file_ready_message(self.get_movie_file_path())
            self.write_subtitles()
        if self.save_last_frame:
            self.scene.update_frame(force_draw=True)
            self.save_final_image(self.scene.get_image())
        if self.should_open_file():
            self.open_file()

    def open_movie_pipe(self, file_path: str) -> None:
        stem, ext = os.path.splitext(file_path)
        self.final_file_path = file_path
        self.temp_file_path = stem + "_temp" + ext

        fps = self.scene.camera.fps
        width, height = self.scene.camera.get_pixel_shape()

        # Frames come back a row at a time from the top, as a texture is laid out
        command = [
            self.ffmpeg_bin,
            '-y',  # overwrite output file if it exists
            '-f', 'rawvideo',
            '-s', f'{width}x{height}',  # size of one frame
            '-pix_fmt', 'rgba',
            '-r', str(fps),  # frames per second
            '-i', '-',  # The input comes from a pipe
            '-an',  # Tells ffmpeg not to expect any audio
            '-loglevel', 'error',
        ]
        filters = []
        # Asked for neither more saturation nor a different gamma there is nothing to filter,
        # and saying so anyway is not free: eq works in yuv, so even an identity one sends
        # every pixel out of rgb and back, moving most of them by one or two out of 255.
        if (self.saturation, self.gamma) != (1.0, 1.0):
            filters.append(f'eq=saturation={self.saturation}:gamma={self.gamma}')
        if self.is_yuv():
            # Into yuv as BT.709 has it, and said so in the file, see COLOR_TAGS
            filters.append('scale=out_color_matrix=bt709:out_range=tv')
            # Said of every frame too, which the encoder goes by over its own options
            filters.append('setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv')
        if filters:
            command += ['-vf', ','.join(filters)]
        command += self.video_options()
        if self.is_yuv():
            command += COLOR_TAGS
        if self.pixel_format and self.pixel_format.startswith(("yuv422", "yuv444")):
            log.warning(
                f"{self.pixel_format} keeps color sharper, but players decoding on the GPU, as "
                "Windows' own and QuickTime do, cannot open it and call the file broken; "
                "yuv420p plays everywhere"
            )
        command += [self.temp_file_path]
        self.writing_process = sp.Popen(command, stdin=sp.PIPE)
        # Frames reach the pipe a frame after they were drawn, see FrameStream
        self.frames = FrameStream(self.scene.camera, self.writing_process.stdin)

        if not self.quiet and self.progress_display is None:
            self.progress_display = ProgressDisplay(
                range(self.total_frames),
                leave=False,
                ascii=True if platform.system() == 'Windows' else None,
                dynamic_ncols=True,
            )
            self.set_progress_display_description()

    def use_fast_encoding(self):
        self.video_codec = "libx264rgb"
        self.pixel_format = "rgb32"

    def get_insert_file_path(self, index: int) -> Path:
        movie_path = Path(self.get_movie_file_path())
        scene_name = movie_path.stem
        insert_dir = Path(movie_path.parent, "inserts")
        guarantee_existence(insert_dir)
        return Path(insert_dir, f"{scene_name}_{index}").with_suffix(self.movie_file_extension)

    def begin_insert(self):
        # Begin writing process
        self.write_to_movie = True
        self.init_output_directories()
        index = 0
        while (insert_path := self.get_insert_file_path(index)).exists():
            index += 1
        self.inserted_file_path = insert_path
        self.open_movie_pipe(self.inserted_file_path)

    def end_insert(self):
        self.close_movie_pipe()
        self.write_to_movie = False
        self.print_file_ready_message(self.inserted_file_path)

    def has_progress_display(self):
        return self.progress_display is not None

    def set_progress_display_description(self, file: str = "", sub_desc: str = "") -> None:
        if self.progress_display is None:
            return

        desc_len = self.progress_description_len
        if not file:
            file = os.path.split(self.get_movie_file_path())[1]
        full_desc = f"{file} {sub_desc}"
        if len(full_desc) > desc_len:
            full_desc = full_desc[:desc_len - 3] + "..."
        else:
            full_desc += " " * (desc_len - len(full_desc))
        self.progress_display.set_description(full_desc)

    def write_frame(self) -> None:
        if self.write_to_movie and self.writes_in_pieces():
            if not self.pieces:
                # A frame before any chapter, a piece of its own
                self.begin_chapter([])
            self.pieces[-1][1] += 1
            if self.piece_dry:
                # Taken from before: nothing drawn, nothing written, time goes on
                self.output_time += 1 / self.scene.camera.fps
                if self.progress_display is not None:
                    self.progress_display.update()
                return
        if self.write_to_movie:
            self.open_pending_movie_pipe()
            self.frames.send()
            self.output_time += 1 / self.scene.camera.fps
            if self.progress_display is not None:
                self.progress_display.update()

    def close_movie_pipe(self, final: bool = True) -> None:
        # A movie never written to is opened and closed as it always was
        self.open_pending_movie_pipe()
        # Whatever is still on its way off the gpu, before there is nowhere to put it
        self.frames.drain()
        self.writing_process.stdin.close()
        self.writing_process.wait()
        self.writing_process.terminate()
        self.writing_process = None
        if self.progress_display is not None and final:
            self.progress_display.close()
            self.progress_display = None

        if not self.ended_with_interrupt:
            shutil.move(self.temp_file_path, self.final_file_path)
        else:
            self.movie_file_path = self.temp_file_path

    def get_subtitle_cues(self) -> list[tuple[float, float, str]]:
        """
        Subtitles for what every voice says, see SoundClip.transcript and Transcript.cues,
        timed on the movie, and none past its end.
        """
        options = self.subtitle_options or {}
        cues = []
        for clip in self.sound_clips:
            if not clip.voice or clip.is_null or clip.source is None:
                continue
            transcript = clip.transcript()
            transcript = transcript.until(clip.duration).shifted(clip.scene_start - self.audio_time_offset)
            cues.extend(transcript.cues(**options))
        end = self.output_time
        return sorted((a, min(b, end), text) for a, b, text in cues if a < end)

    def write_subtitles(self) -> None:
        """
        Writes the subtitles beside the movie, as an .srt and/or a .vtt of the same name, see
        subtitle_formats
        """
        if self.subtitle_options is None:
            return
        from datacut.scene.transcript import SUBTITLE_FORMATS
        cues = self.get_subtitle_cues()
        if not cues:
            log.warning("Subtitles were asked for, but nothing marked voice=True says anything")
            return
        stem = os.path.splitext(self.get_movie_file_path())[0]
        for name in getattr(self, "subtitle_formats", ("srt",)):
            path = f"{stem}.{name}"
            with open(path, "w", encoding="utf-8") as file:
                file.write(SUBTITLE_FORMATS[name](cues))
            self.print_file_ready_message(path)

    def apply_master_audio(self) -> None:
        """
        Puts the whole of the audio through master_audio, see Scene.set_master_audio, keeping
        its length, rate and sample width. Nothing is done to it where there is none.
        """
        if self.master_audio is None:
            return
        seg = self.audio_segment
        mixed = self.master_audio(Sound.from_segment(seg))
        if mixed.sample_rate != seg.frame_rate:
            mixed = mixed.resample(seg.frame_rate)
        self.audio_segment = mixed.to_segment(sample_width=seg.sample_width)

    def add_sound_to_video(self) -> None:
        self.apply_sound_clip_changes()
        movie_file_path = self.get_movie_file_path()
        stem, ext = os.path.splitext(movie_file_path)
        sound_file_path = stem + ".wav"

        # The audio timeline may extend beyond the rendered video after a
        # headless seek. The video duration is authoritative: trailing audio
        # must never extend the output movie.
        video_duration_ms = int(round(
            self.output_time * 1000
        ))
        if len(self.audio_segment) > video_duration_ms:
            self.audio_segment = self.audio_segment[:video_duration_ms]

        # Makes sure sound file length will match video file.
        self.add_audio_segment(AudioSegment.silent(0))
        self.apply_master_audio()
        self.audio_segment.export(
            sound_file_path,
            format="wav",
        )
        temp_file_path = stem + "_temp" + ext
        commands = [
            self.ffmpeg_bin,
            "-i", movie_file_path,
            "-i", sound_file_path,
            '-y',  # overwrite output file if it exists
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "320k",
            # select video stream from first file
            "-map", "0:v:0",
            # select audio stream from second file
            "-map", "1:a:0",
            '-loglevel', 'error',
            # "-shortest",
            *self.container_flags,
            temp_file_path,
        ]
        sp.call(commands)
        shutil.move(temp_file_path, movie_file_path)
        os.remove(sound_file_path)

    # Stretches and chapters

    def is_yuv(self) -> bool:
        return (self.pixel_format or "").startswith("yuv")

    def apply_quality(self, name: str) -> None:
        """Encodes as the named profile says, see QUALITY_PROFILES"""
        profile = QUALITY_PROFILES.get(name)
        if profile is None:
            raise ValueError(f"No quality named {name!r}; there are {', '.join(QUALITY_PROFILES)}")
        for key, value in profile.items():
            if key == "note":
                log.info(f"Quality {name}: {value}")
            else:
                setattr(self, key, value)

    def video_options(self) -> list[str]:
        """
        What ffmpeg is told of the video: its encoder, how hard it tries and how much it keeps,
        and its pixel format. H.264 is handed to the graphics card's encoder where there is one,
        see hardware_h264_encoder, crf and preset being turned into its own terms.
        """
        codec = self.video_codec
        options: list[str] = []
        hardware = None
        if codec == "libx264" and self.encoder in ("auto", "gpu"):
            if (self.pixel_format or "yuv420p") in HARDWARE_PIXEL_FORMATS:
                hardware = hardware_h264_encoder(self.ffmpeg_bin)
            if hardware is None and self.encoder == "gpu":
                log.warning("No graphics card encoder for H.264 here, so it is the processor's")
        if hardware is not None:
            codec = hardware
            options += ["-vcodec", codec] + hardware_quality_options(codec, self.crf, self.preset)
        elif codec:
            options += ["-vcodec", codec]
            if self.preset and codec in ("libx264", "libx264rgb", "libx265"):
                options += ["-preset", self.preset]
            if self.crf is not None:
                options += ["-crf", str(self.crf)]
        if self.pixel_format:
            options += ["-pix_fmt", self.pixel_format]
        self.encoder_used = codec
        return options + list(self.movie_flags) + list(self.container_flags)

    def _encode_options(self) -> list[str]:
        options = self.video_options()
        if self.is_yuv():
            options += COLOR_TAGS
        return options + ["-c:a", "aac", "-b:a", "320k"]

    def _cut(self, source: str, start: float, end: float, target: str) -> None:
        """From start to end of source, in seconds, encoded again so as to begin just there"""
        sp.call([
            self.ffmpeg_bin, "-y", "-loglevel", "error",
            "-ss", f"{start:.6f}", "-i", source, "-t", f"{max(end - start, 0.0):.6f}",
            # Picture and sound only, not the chapters the whole has
            "-map", "0:v", "-map", "0:a?", "-map_chapters", "-1",
            *self._encode_options(), target,
        ])

    def cut_to_time_range(self) -> None:
        """The movie cut down to time_range, see the --time_range flag"""
        start, end = self.time_range
        duration = self.output_time
        end = duration if end < 0 else min(end, duration)
        if start >= end:
            log.warning(f"Nothing of the scene is between {start:g}s and {end:g}s, so all of it is kept")
            return
        path = self.get_movie_file_path()
        stem, ext = os.path.splitext(path)
        temp = stem + "_cut" + ext
        self._cut(path, start, end, temp)
        shutil.move(temp, path)

    def chapter_list(self) -> list[tuple[float, float, str]]:
        """(start, end, name) of every chapter, as the movie has them, a cut accounted for"""
        duration = self.output_time
        offset, limit = 0.0, duration
        if self.time_range is not None:
            offset = self.time_range[0]
            end = self.time_range[1]
            limit = min(duration, end if end >= 0 else duration) - offset
        starts = []
        for time, name in getattr(self.scene, "chapters", []):
            t = time - offset
            if t < limit - 1e-6:
                if starts and t <= 1e-6:
                    starts = [(0.0, name)]
                else:
                    starts.append((max(t, 0.0), name))
        if not starts:
            return []
        if starts[0][0] > 1e-6:
            starts.insert(0, (0.0, ""))
        # Chapters which start together are one, named after the last
        merged = []
        for t, name in starts:
            if merged and abs(merged[-1][0] - t) < 1e-6:
                merged[-1] = (t, name)
            else:
                merged.append((t, name))
        ends = [t for t, _ in merged[1:]] + [limit]
        return [(t, e, name) for (t, name), e in zip(merged, ends) if e - t > 1e-6]

    def write_chapters(self) -> None:
        """
        Chapters marked in the movie, which players show and step through, and each written
        as a movie of its own, in a folder beside it, see the --chapters flag
        """
        chapters = self.chapter_list()
        if not chapters:
            return
        path = self.get_movie_file_path()
        stem, ext = os.path.splitext(path)
        lines = [";FFMETADATA1"]
        for start, end, name in chapters:
            lines += [
                "[CHAPTER]", "TIMEBASE=1/1000",
                f"START={int(round(start * 1000))}", f"END={int(round(end * 1000))}",
                "title=" + (name or "Start").replace("\\", "\\\\").replace("=", "\\=")
                .replace(";", "\\;").replace("#", "\\#").replace("\n", " "),
            ]
        meta_path = stem + "_chapters.txt"
        with open(meta_path, "w", encoding="utf-8") as file:
            file.write("\n".join(lines) + "\n")
        temp = stem + "_marked" + ext
        sp.call([
            self.ffmpeg_bin, "-y", "-loglevel", "error", "-i", path, "-i", meta_path,
            "-map", "0", "-map_metadata", "1", "-map_chapters", "1", "-c", "copy",
            *self.container_flags, temp,
        ])
        os.remove(meta_path)
        if os.path.exists(temp):
            shutil.move(temp, path)

        folder = stem + "_chapters"
        os.makedirs(folder, exist_ok=True)
        width = max(2, len(str(len(chapters))))
        for n, (start, end, name) in enumerate(chapters, start=1):
            target = os.path.join(folder, f"{n:0{width}d} {chapter_file_name(name or 'Start')}{ext}")
            self._cut(path, start, end, target)
        self.print_file_ready_message(folder)

    def youtube_chapter_list(self) -> list[tuple[float, float, str]]:
        """
        (start, end, name) of the chapters the scene names, as the movie has them, the first
        at 0, see datacut.scene.publishing
        """
        from datacut.scene.publishing import youtube_chapter_list
        return youtube_chapter_list(
            getattr(self.scene, "named_chapters", []), self.output_time,
            self.time_range, self.chapter_intro_name,
        )

    def write_youtube_chapters(self, path: str | None = None) -> str | None:
        """
        The chapters the scene names as YouTube timestamps, `00:00 Intro and so on, in
        <movie>.chapters.txt beside the movie, or at path. Nothing is written for a scene
        naming none. The path written to, or None.
        """
        from datacut.scene.publishing import warn_youtube_problems, youtube_chapters_text
        chapters = self.youtube_chapter_list()
        if not chapters:
            return None
        if path is None:
            path = os.path.splitext(self.get_movie_file_path())[0] + ".chapters.txt"
        warn_youtube_problems(chapters)
        with open(path, "w", encoding="utf-8") as file:
            file.write(youtube_chapters_text(chapters))
        self.print_file_ready_message(path)
        return path

    def save_thumbnail(self, image: Image, name: str | None = None,
                       resolution: tuple[int, int] | str | None = None) -> str:
        """image covering 
esolution, saved as <scene>_thumbnail[_name].png beside the movie"""
        from datacut.scene.publishing import cover_resize, parse_resolution, thumbnail_file_suffix
        resolution = parse_resolution(resolution or self.thumbnail_resolution)
        root = self.get_output_file_rootname()
        path = str(root.with_name(root.name + thumbnail_file_suffix(name)).with_suffix(".png"))
        image = cover_resize(image.convert("RGB" if self.png_mode == "RGB" else "RGBA"), resolution)
        image.save(path)
        self.thumbnail_paths.append(path)
        self.print_file_ready_message(path)
        return path

    def save_final_image(self, image: Image) -> None:
        file_path = self.get_image_file_path()
        image.save(file_path)
        self.print_file_ready_message(file_path)

    def print_file_ready_message(self, file_path: str) -> None:
        if not self.quiet:
            log.info(f"File ready at {file_path}")

    def should_open_file(self) -> bool:
        return any([
            self.show_file_location_upon_completion,
            self.open_file_upon_completion,
        ])

    def open_file(self) -> None:
        if self.quiet:
            curr_stdout = sys.stdout
            sys.stdout = open(os.devnull, "w")

        current_os = platform.system()
        file_paths = []

        if self.save_last_frame:
            file_paths.append(self.get_image_file_path())
        if self.write_to_movie:
            file_paths.append(self.get_movie_file_path())

        for file_path in file_paths:
            if current_os == "Windows":
                os.startfile(file_path)
            else:
                commands = []
                if current_os == "Linux":
                    commands.append("xdg-open")
                elif current_os.startswith("CYGWIN"):
                    commands.append("cygstart")
                else:  # Assume macOS
                    commands.append("open")

                if self.show_file_location_upon_completion:
                    commands.append("-R")

                commands.append(file_path)

                FNULL = open(os.devnull, 'w')
                sp.call(commands, stdout=FNULL, stderr=sp.STDOUT)
                FNULL.close()

        if self.quiet:
            sys.stdout.close()
            sys.stdout = curr_stdout
