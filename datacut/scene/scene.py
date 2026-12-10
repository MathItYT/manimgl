from __future__ import annotations

from collections import Counter, OrderedDict
import copy
import os
import platform
import random
import time
import subprocess
import sys
import inspect
from functools import wraps
from contextlib import contextmanager
from contextlib import ExitStack

import numpy as np
from tqdm.auto import tqdm as ProgressDisplay

from datacut.animation.animation import prepare_animation
from datacut.animation.animation import prepare_animation_async
from datacut.camera.camera import Camera
from datacut.camera.camera_frame import CameraFrame
from datacut.config import manim_config
from datacut.event_handler import EVENT_DISPATCHER
from datacut.event_handler.event_type import EventType
from datacut.event_handler.picking import mouse_event_data
from datacut.event_keys import Keys
from datacut.event_keys import Mods
from datacut.logger import log
from datacut.mobject.mobject import _AnimationBuilder
from datacut.mobject.mobject import Group
from datacut.mobject.mobject import Mobject
from datacut.mobject.mobject import Point
from datacut.mobject.types.vectorized_mobject import VGroup
from datacut.mobject.types.vectorized_mobject import VMobject
if sys.platform != "emscripten":
    from datacut.scene.scene_embed import InteractiveSceneEmbed
    from datacut.scene.scene_embed import CheckpointManager
from datacut.scene.scene_file_writer import SceneFileWriter
from datacut.scene.scene_task import BackgroundAnimation, ScheduledCall, SceneTask, run_tasks
from datacut.scene.timeline import PlayRecord, SceneTimeline, caller_source
from datacut.scene.recording import InteractionRecorder
from datacut.scene.performance import PerformanceMonitor
from datacut.scene.safe_zones import SafeZoneOverlay, apply_aspect_preset
from datacut.scene.sfx import sfx
from datacut.scene.sound import Sound
from datacut.scene.sound_clip import SoundClip
from datacut.utils.dict_ops import merge_dicts_recursively
from datacut.utils.family_ops import extract_mobject_family_members
from datacut.utils.family_ops import recursive_mobject_remove
from datacut.utils.sounds import play_sound
from datacut.utils.sounds import get_full_sound_file_path

if sys.platform == "emscripten":
    from datacut.utils.browser_audio import browser_audio
from datacut.utils.color import color_to_rgba
from datacut.window import Window

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable, Iterable, TypeVar, Optional
    from datacut.typing import Vect3

    T = TypeVar('T')

    from PIL.Image import Image

    from datacut.animation.animation import Animation


class Scene(object):
    random_seed: int = 0
    pan_sensitivity: float = 0.5
    scroll_sensitivity: float = 20
    drag_to_pan: bool = True
    max_num_saved_states: int = 50
    # Keep the scene's past, for a window to go back to any moment of, see
    # datacut.scene.timeline, and how many snapshots of it at most
    keep_timeline: bool = True
    # In a window, play back what was recorded in it, see datacut.scene.recording. A movie
    # written always plays it back. Shift + M changes it as the scene runs
    play_recordings_in_window: bool = True
    max_timeline_snapshots: int | None = 4000
    default_camera_config: dict = dict()
    default_file_writer_config: dict = dict()
    aspect_ratio: str | None = None
    safe_zones_preset: str | None = None
    samples = 0
    # Euler angles, in degrees
    default_frame_orientation = (0, 0)

    def __init__(
        self,
        window: Optional[Window] = None,
        camera_config: dict = dict(),
        file_writer_config: dict = dict(),
        skip_animations: bool = False,
        always_update_mobjects: bool = False,
        start_at_animation_number: int | None = None,
        end_at_animation_number: int | None = None,
        show_animation_progress: bool = False,
        leave_progress_bars: bool = False,
        preview_while_skipping: bool = True,
        presenter_mode: bool = False,
        default_wait_time: float = 1.0,
        invert_zoom_scroll: bool = False,
        hot_reload: bool = True,
        play_recordings_in_window: bool | None = None,
        resume_time: float | None = None,
        resume_view: float | None = None,
        safe_zones_preset: str | None = None,
        thumbnail_at: float | str | None = None,
    ):
        self.skip_animations = skip_animations
        self.always_update_mobjects = always_update_mobjects
        self.start_at_animation_number = start_at_animation_number
        self.end_at_animation_number = end_at_animation_number
        self.show_animation_progress = show_animation_progress
        self.leave_progress_bars = leave_progress_bars
        self.preview_while_skipping = preview_while_skipping
        self.presenter_mode = presenter_mode
        self.default_wait_time = default_wait_time
        self.invert_zoom_scroll = invert_zoom_scroll
        # Made again from its file when that is saved, see check_hot_reload, carrying on from
        # where the last one had got to: skipped through up to resume_time, then, if the past
        # was being looked at, at resume_view in it
        self.resume_time = resume_time
        self.resume_view = resume_view
        if play_recordings_in_window is not None:
            self.play_recordings_in_window = play_recordings_in_window

        self.camera_config = merge_dicts_recursively(
            manim_config.camera,         # Global default
            self.default_camera_config,  # Updated configuration that subclasses may specify
            camera_config,               # Updated configuration from instantiation
        )
        if self.aspect_ratio and "resolution" not in camera_config:
            self.camera_config["resolution"] = apply_aspect_preset(
                self.aspect_ratio,
                base_resolution=self.camera_config.get("resolution"),
            )
        self.file_writer_config = merge_dicts_recursively(
            manim_config.file_writer,
            self.default_file_writer_config,
            file_writer_config,
        )

        self.window = window
        if self.window:
            self.window.init_for_scene(self)
            # Make sure the camera and the window sync
            # self.camera_config["fps"] = 30

        # Core state of the scene
        self.camera: Camera = Camera(
            window=self.window,
            samples=self.samples,
            **self.camera_config
        )
        self.frame: CameraFrame = self.camera.frame
        # DataCut CSS's @media and vw/vh read the frame this scene has, a 9:16 one say
        try:
            from datacut.css.engine import set_default_viewport
            set_default_viewport(self.frame.get_width(), self.frame.get_height())
        except Exception:  # pragma: no cover - CSS is optional to a scene
            pass
        self.frame.reorient(*self.default_frame_orientation)
        self.frame.make_orientation_default()

        self.file_writer = SceneFileWriter(self, **self.file_writer_config)
        self.mobjects: list[Mobject] = [self.camera.frame]
        # When construct() returned, on the scene's clock: in the browser a scene goes on
        # running after it, live, and a video exported from the editor ends here
        self.construct_end_time: float | None = None
        # The whole scene's DataCut CSS stylesheet, see set_stylesheet
        self._scene_stylesheet = None
        self._scene_css_live: bool = True
        self._scene_css_roots: list[Mobject] = []
        self.id_to_mobject_map: dict[int, Mobject] = dict()
        self.num_plays: int = 0
        self.time: float = 0
        self.max_time: float = 0
        self.skip_time: float = 0
        self.original_skipping_status: bool = self.skip_animations
        self.undo_stack = []
        self.redo_stack = []
        self.timeline = SceneTimeline(self, self.max_timeline_snapshots)
        # What is done in the window, recorded and played back, see datacut.scene.recording
        self.recorder = InteractionRecorder(self)
        # Where each frame's time goes, see datacut.scene.performance
        self.performance = PerformanceMonitor(self)
        self.camera.performance = self.performance
        # Preview-only safe-zone guides (Shorts / Reels / TikTok / Broadcast)
        resolved_safe_zones = (
            safe_zones_preset
            if safe_zones_preset is not None
            else self.safe_zones_preset
        )
        self.safe_zones = SafeZoneOverlay(self, preset=resolved_safe_zones)
        # (time, name) of every play and wait, window or none, for the movie's chapters,
        # see SceneFileWriter.write_chapters
        self.chapters: list[tuple[float, str]] = []
        # (time, name) of those the scene names itself, play(name=...), wait(name=...) or
        # mark_chapter, which are the movie's YouTube chapters, see datacut.scene.publishing
        self.named_chapters: list[tuple[float, str]] = []
        # A frame to save as a thumbnail when written, see the --thumbnail flag: seconds, or
        # a chapter's name, for its last frame
        from datacut.scene.publishing import parse_thumbnail_target
        self._thumbnail_target = parse_thumbnail_target(thumbnail_at)
        self._thumbnail_taken = False
        self._current_chapter: str | None = None
        # Played without being drawn, its frames being taken from before, see
        # datacut.scene.incremental
        self.dry_run: bool = False

        if self.start_at_animation_number is not None:
            self.skip_animations = True
        if self.resume_time is not None:
            self.skip_animations = True

        self._reload_requested: bool = False
        self._reload_resume: dict = dict()
        self._embed = None
        self._watched: list | None = None
        if hot_reload and self.window is not None and sys.platform != "emscripten":
            path = manim_config.run.file_name
            if path and os.path.exists(path):
                # The file, when it was last changed, and when that was last looked at
                self._watched = [path, os.path.getmtime(path), 0.0]
        if self.file_writer.has_progress_display():
            self.show_animation_progress = False

        # Items associated with interaction
        self.mouse_point = Point()
        self.mouse_drag_point = Point()
        self.hold_on_wait = self.presenter_mode
        self.quit_interaction = False
        self._active_sound_processes: list[subprocess.Popen] = []
        self._interactive_sound_events: list[tuple[float, str, float]] = []
        self._browser_sound_clips: list[SoundClip] = []
        self._window_audio_mixer = None
        # Background animations and scheduled calls, see datacut.scene.scene_task
        self.tasks: list[SceneTask] = []
        self._in_task: bool = False

        # Much nicer to work with deterministic scenes
        if self.random_seed is not None:
            random.seed(self.random_seed)
            np.random.seed(self.random_seed)

        # Playback controls
        self.should_end_playing: bool = False
        self.paused: bool = False
        self._is_torn_down: bool = False
        self._stop_requested: bool = False

    def __str__(self) -> str:
        return self.__class__.__name__

    def get_window(self) -> Window | None:
        return self.window

    def run(self) -> None:
        """Run the scene on native platforms; browser scenes use build_async()."""
        if sys.platform == "emscripten":
            raise RuntimeError(
                "Use await run_scene_from_class(...) for Pyodide scenes"
            )
        self.build()
        self.playback()

    def _begin_build(self) -> None:
        self.virtual_animation_start_time = 0
        self.real_animation_start_time = time.time()
        self.file_writer.begin()
        self.setup()
        self.recorder.install()

    async def _begin_build_async(self) -> None:
        self.virtual_animation_start_time = 0
        self.real_animation_start_time = time.time()
        self.file_writer.begin()
        setup_res = self.setup()
        if inspect.isawaitable(setup_res):
            await setup_res
        self.recorder.install()

    def build(self):
        if sys.platform == "emscripten":
            raise RuntimeError("Use await build_async() in Pyodide")
        self._begin_build()
        try:
            self.construct()
            extra = self.recorder.extend_scene()
            if extra > 0:
                self.wait(extra, name="Recorded")
        except EndScene:
            pass
        except KeyboardInterrupt:
            print("", end="\r")
            self.file_writer.ended_with_interrupt = True
        if self._window_audio_mixer is not None:
            self._window_audio_mixer.finalize_open_loops(self.time)
        for clip in self._browser_sound_clips:
            if clip.loops_until_end and clip.loop_until is None:
                clip.loop_until = max(0.0, self.time - clip.scene_start)
        self.construct_end_time = self.time
        return self

    async def build_async(self):
        """Construct a browser scene without blocking the event loop."""
        if sys.platform != "emscripten":
            return self.build()
        await self._begin_build_async()
        try:
            result = self.construct()
            if inspect.isawaitable(result):
                await result
            extra = self.recorder.extend_scene()
            if extra > 0:
                await self.wait_async(extra, name="Recorded")
        except EndScene:
            pass
        except KeyboardInterrupt:
            print("", end="\r")
            self.file_writer.ended_with_interrupt = True
        except BaseException:
            browser_audio.stop_all()
            raise
        if self._window_audio_mixer is not None:
            self._window_audio_mixer.finalize_open_loops(self.time)
        for clip in self._browser_sound_clips:
            if clip.loops_until_end and clip.loop_until is None:
                clip.loop_until = max(0.0, self.time - clip.scene_start)
        self.construct_end_time = self.time
        if not self.live_scene_moves():
            browser_audio.stop_all()
        elif self._interactive_sound_events:
            browser_audio.sync(self.time, self._interactive_sound_events, self._browser_sound_clips)
        return self

    async def run_live(self):
        """Run a browser scene directly, keeping computation and rendering live."""
        if sys.platform != "emscripten":
            return self.run()

        await self._begin_build_async()

        try:
            result = self.construct()
            if inspect.isawaitable(result):
                await result
            extra = self.recorder.extend_scene()
            if extra > 0:
                await self.wait_async(extra, name="Recorded")
        except EndScene:
            pass
        except KeyboardInterrupt:
            print("", end="\r")
            self.file_writer.ended_with_interrupt = True
        except BaseException:
            browser_audio.stop_all()
            raise

        for clip in self._browser_sound_clips:
            if clip.loops_until_end and clip.loop_until is None:
                clip.loop_until = max(0.0, self.time - clip.scene_start)
        self.construct_end_time = self.time
        if not self.live_scene_moves():
            browser_audio.stop_all()
        elif self._interactive_sound_events:
            browser_audio.sync(self.time, self._interactive_sound_events, self._browser_sound_clips)
        self.arrive_at_resume()
        # Present the final live scene automatically. Explicit browser_present()
        # calls are no longer required from user scenes.
        await self.update_frame_async(force_draw=True)
        await self._poll_window_events_async()
        await self._browser_frame()
        await self.browser_interaction_loop()

    def playback(self) -> None:
        if sys.platform == "emscripten":
            raise RuntimeError("Use await run_scene_from_class(...) for Pyodide scenes")
        try:
            self.interact()
        except ReloadScene:
            # The window stays, for the scene made again from the file
            raise
        except BaseException:
            self.tear_down()
            raise
        else:
            self.tear_down()

    def setup(self) -> None:
        """
        This is meant to be implemented by any scenes which
        are commonly subclassed, and have some common setup
        involved before the construct method is called.
        """
        if sys.platform == "emscripten":
            return self.setup_async()
        pass

    async def setup_async(self) -> None:
        pass

    def construct(self) -> None:
        # Where all the animation happens
        # To be implemented in subclasses
        pass

    def _get_window_audio_mixer(self):
        if self._window_audio_mixer is None:
            from datacut.utils.window_audio import WindowAudioMixer
            self._window_audio_mixer = WindowAudioMixer(self)
        return self._window_audio_mixer

    def stop_sound_processes(self) -> None:
        if sys.platform == "emscripten":
            browser_audio.stop_all()
        if self._window_audio_mixer is not None:
            self._window_audio_mixer.stop()
        for process in self._active_sound_processes:
            if isinstance(process, subprocess.Popen) and process.poll() is None:
                process.terminate()
        self._active_sound_processes.clear()

    def replay_interactive_sounds(self, scene_time: float) -> None:
        if self.window is None:
            return
        if sys.platform == "emscripten":
            browser_audio.seek(scene_time, self._interactive_sound_events, self._browser_sound_clips)
            return

        if self._window_audio_mixer is not None and self._window_audio_mixer.has_clips():
            self._window_audio_mixer.play_from(scene_time)
            return

        for event_time, sound_file, duration in self._interactive_sound_events:
            elapsed = scene_time - event_time
            if elapsed >= duration or elapsed < 0:
                # Over, or still to come, which the scene's clock starts when it gets there
                continue
            process = play_sound(sound_file, max(0.0, elapsed))
            self._active_sound_processes.append(process)

    def tear_down(self) -> None:
        self._is_torn_down = True
        self._stop_requested = True
        self.hold_on_wait = False
        self.quit_interaction = True
        self.should_end_playing = True

        if self.recorder.recording:
            self.recorder.stop()
        self.stop_sound_processes()
        if self._window_audio_mixer is not None:
            self._window_audio_mixer.close()
            self._window_audio_mixer = None
        self.stop_skipping()
        self.clear_event_listeners()

        # Stop browser tasks owned by this scene
        build_task = getattr(self, "_build_task", None)
        if build_task is not None and not build_task.done():
            build_task.cancel()

        interaction_task = getattr(self, "_browser_interaction_task", None)
        if interaction_task is not None and not interaction_task.done():
            interaction_task.cancel()
        if self.window is not None:
            for task in tuple(getattr(self.window, "_browser_input_tasks", ())):
                task.cancel()

        self._end_chapter()
        self.file_writer.finish()
        if self.window:
            if getattr(self.window, "scene", None) is self:
                self.window.scene = None
            self.window.destroy()
            self.window = None

    def clear_event_listeners(self) -> None:
        # EventDispatcher is global, so listeners otherwise survive after this
        # scene is discarded and fire alongside listeners from the next run.
        seen = set()
        for mobject in self.mobjects:
            for member in mobject.get_family():
                if id(member) in seen:
                    continue
                seen.add(id(member))
                for listener in tuple(member.get_event_listners()):
                    EVENT_DISPATCHER.remove_listner(listener)
                member.event_listners.clear()
        if hasattr(EVENT_DISPATCHER, "clear"):
            EVENT_DISPATCHER.clear()
        else:
            for et in tuple(getattr(EVENT_DISPATCHER, "event_listners", {}).keys()):
                EVENT_DISPATCHER.event_listners[et].clear()
            EVENT_DISPATCHER.draggable_object_listners.clear()
            EVENT_DISPATCHER.pressed_keys.clear()

    def release_for_reload(self) -> None:
        """
        Lets go of what would outlive this scene once another is made from the same file in
        the same window, see check_hot_reload
        """
        if self.recorder.recording:
            self.recorder.stop()
        self.stop_sound_processes()
        if self._window_audio_mixer is not None:
            self._window_audio_mixer.close()
            self._window_audio_mixer = None
        self.clear_event_listeners()
        self.tasks.clear()

    # Hot reload

    def check_hot_reload(self) -> None:
        """
        Whether the scene's file has been saved since it was read, in which case the scene is
        made again from it, see datacut.__main__.run_scenes, carrying on from the moment it
        had got to, and from the moment of its past being looked at, if one was. A file which
        does not compile is left until it is saved again.

        Raises ReloadScene, from wherever the scene's clock is being moved: a play, a wait,
        a presenter's pause, the loop at the end. In the embed shell, the shell is ended first,
        see InteractiveSceneEmbed.enable_gui.
        """
        if self._reload_requested:
            if self._embed is None:
                raise ReloadScene(self, **self._reload_resume)
            return
        watched = self._watched
        if watched is None:
            return
        now = time.time()
        if now - watched[2] < 0.25:
            return
        watched[2] = now
        path = watched[0]
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return
        if mtime == watched[1]:
            return
        watched[1] = mtime
        try:
            with open(path, encoding="utf-8") as file:
                compile(file.read(), path, "exec")
        except SyntaxError as error:
            log.error(f"Not reloaded: {path}, line {error.lineno}: {error.msg}")
            return
        self.request_reload()

    def request_reload(self) -> None:
        timeline = self.timeline
        self._reload_resume = dict(
            resume_time=timeline.duration,
            resume_view=timeline.time if timeline.browsing else None,
        )
        self._reload_requested = True
        log.info("Reloading...")
        if self._embed is None:
            raise ReloadScene(self, **self._reload_resume)

    def arrive_at_resume(self, view: bool = True) -> None:
        """
        The scene made again on its file being saved has got as far as the last one had, or
        is not going any further: it goes on at its own pace, at the moment in the past being
        looked at if one was
        """
        if self.resume_time is not None:
            self.resume_time = None
            if not self.original_skipping_status:
                self.stop_skipping()
            self.replay_interactive_sounds(self.time)
        # The past is only gone to where the scene rests, the next play otherwise coming
        # straight back to now
        if view and self.resume_view is not None:
            view, self.resume_view = self.resume_view, None
            self.update_frame(force_draw=True)
            if view < self.timeline.duration:
                self.timeline.seek(view)

    def interact(self) -> None:
        """
        If there is a window, enter a loop which updates the frame, each of those
        pulling whatever events the window has to report
        """
        if self.window is None:
            return
        # In the browser, rendercanvas owns the event loop. Blocking here with a
        # Python while-loop would prevent requestAnimationFrame and DOM events from running.
        if sys.platform == "emscripten":
            return
        log.info(
            "\nTips: Using the keys `d`, `f`, or `z` " +
            "you can interact with the scene. " +
            "Press `command + q` or `esc` to quit"
        )
        self.arrive_at_resume()
        self.skip_animations = False
        while not self.is_window_closing():
            self.update_frame(1 / self.camera.fps)

    def embed(
        self,
        close_scene_on_exit: bool = True,
        show_animation_progress: bool = False,
    ) -> None:
        if not self.window:
            # Embed is only relevant for interactive development with a Window
            return
        self.show_animation_progress = show_animation_progress
        self.arrive_at_resume()
        self.stop_skipping()
        self.update_frame(force_draw=True)

        self._embed = InteractiveSceneEmbed(self)
        try:
            self._embed.launch()
        finally:
            self._embed = None
        if self._reload_requested:
            raise ReloadScene(self, **self._reload_resume)

        # End scene when exiting an embed
        if close_scene_on_exit:
            raise EndScene()

    # Only these methods should touch the camera

    def get_image(self) -> Image:
        if self.window is None:
            self.camera.capture(*self.mobjects)
            return self.camera.get_image()
        # A window has the camera drawing at its size, so the frame has to be drawn again
        # at the resolution an image of it is meant to come out at
        with self.camera.at_output_resolution():
            self.camera.capture(*self.mobjects)
            return self.camera.get_image()

    def show(self) -> None:
        self.update_frame(force_draw=True)
        self.get_image().show()

    def update_frame(self, dt: float = 0, force_draw: bool = False) -> None:
        self.check_hot_reload()
        if self.timeline.browsing:
            self._update_frame_in_past(dt, force_draw)
            return
        if not self.paused:
            self.increment_time(dt)
            self.update_mobjects(dt)
            self.timeline.note_frame(dt)
        self.draw_frame(dt, force_draw)

    def update_mobjects_in_steps(self, dt: float) -> None:
        if not self.should_update_mobjects():
            return
        remaining = max(0.0, float(dt))
        max_step = 1.0 / max(1.0, float(self.camera.fps))
        # Cap substeps per frame to prevent a frame-time death spiral when a frame runs slow
        max_substeps = 4
        if remaining > max_step * max_substeps:
            step = remaining / max_substeps
            for _ in range(max_substeps):
                self.update_mobjects(step)
            return
        while remaining > 1e-9:
            step = min(remaining, max_step)
            self.update_mobjects(step)
            remaining -= step

    async def update_mobjects_in_steps_async(self, dt: float) -> None:
        """Apply a possibly delayed browser time interval in safe updater steps.

        Browsers throttle requestAnimationFrame when a window/tab is hidden.
        On return, a single large dt can destabilize time-based updaters. Keep
        the full elapsed timeline interval, but subdivide updater calls and draw
        only after the caller has finished catching up.
        """
        if not self.should_update_mobjects():
            return
        if not any(mob.has_async_updaters() for mob in self.mobjects):
            self.update_mobjects_in_steps(dt)
            return
        remaining = max(0.0, float(dt))
        max_step = 1.0 / max(1.0, float(self.camera.fps))
        max_substeps = 4
        if remaining > max_step * max_substeps:
            step = remaining / max_substeps
            for _ in range(max_substeps):
                await self.update_mobjects_async(step)
            return
        while remaining > 1e-9:
            step = min(remaining, max_step)
            await self.update_mobjects_async(step)
            remaining -= step

    def _update_frame_in_past(self, dt: float, force_draw: bool) -> None:
        # In the past the scene's clock is the timeline's, which moves only while it plays,
        # but the window goes on answering, and a loop which counted on drawing to pace it
        # is paced here instead
        if self.timeline.playing:
            self.timeline.tick()
        else:
            self.draw_frame(0, force_draw)
        if dt > 0 and self.window is not None and sys.platform != "emscripten":
            time.sleep(dt)

    async def update_frame_async(self, dt: float = 0, force_draw: bool = False) -> None:
        if self.timeline.browsing:
            self._update_frame_in_past(dt, force_draw)
            return
        if not self.paused:
            self.increment_time(dt)
            stepped = sys.platform == "emscripten" and dt > 1.0 / max(1.0, float(self.camera.fps))
            if stepped:
                await self.update_mobjects_in_steps_async(dt)
            else:
                await self.update_mobjects_async(dt)
            self.timeline.note_frame(dt, stepped=stepped)
        from datacut.css import engine as _css_engine
        if _css_engine._FONT_TASKS:
            # Text restyled to another font is being built: draw it with its glyphs
            await _css_engine.css_fonts_ready()
        self.draw_frame(dt, force_draw)

    def draw_frame(self, dt: float = 0, force_draw: bool = False) -> None:
        if self.skip_animations and not force_draw:
            return

        if self.is_window_closing():
            raise EndScene()

        if self.window and dt == 0 and not self.window.has_undrawn_event() and not force_draw:
            # In this case, there's no need for new rendering, but we
            # shoudl still listen for new events
            self.window.poll_events()
            return

        if self.dry_run:
            return
        self.performance.frame_boundary()
        if self.file_writer.transparent:
            # Whatever background the scene sets, a movie with its alpha has none, and a clear
            # one, so that what is drawn over it is not tinted by a color never to be seen
            self.camera.background_rgba[:] = [0.0, 0.0, 0.0, 0.0]
            self._unpremultiply_frame()
        self.camera.renderer.post_processor.time = self.time
        self.camera.capture(
            *self.mobjects,
            *self.recorder.indicator(),
            *self.performance.overlay(),
            *self.safe_zones.overlay(),
        )

        if self.window and not self.skip_animations:
            vt = self.time - self.virtual_animation_start_time
            rt = time.time() - self.real_animation_start_time
            if sys.platform != "emscripten":
                with self.performance.measure("pause"):
                    time.sleep(max(vt - rt, 0))

    def _unpremultiply_frame(self) -> None:
        """
        Drawn over nothing, every pixel's color comes out multiplied by its alpha, and editors
        take a movie's alpha as straight: the last thing done to each frame is to divide it out
        """
        frame = self.camera.frame
        if any(getattr(e, "name", "") == "Unpremultiply" for e in getattr(frame, "_vfx_effects", [])):
            return
        from datacut.utils.vfx_presets import CustomVFX
        frame.add_vfx(CustomVFX(
            "if (color.a > 0.0) { return vec4f(clamp(color.rgb / color.a, vec3f(0.0), vec3f(1.0)), color.a); } "
            "return vec4f(0.0);",
            order=10 ** 6, name="Unpremultiply", allow_multiple=False,
        ))

    def emit_frame(self) -> None:
        if not self.skip_animations:
            with self.performance.measure("video"):
                self.file_writer.write_frame()
            target = self._thumbnail_target
            if (
                isinstance(target, float) and not self._thumbnail_taken
                and self.time >= target - 1e-9
            ):
                self._take_target_thumbnail()

    # Publishing: chapters, thumbnails, brand, see datacut.scene.publishing

    def _note_chapter(self, label: str, name: str | None = None) -> None:
        """A play or wait begins, `name` being what the scene called it, if anything"""
        self.chapters.append((self.time, label))
        if name:
            self.named_chapters.append((self.time, str(name)))
        self._current_chapter = label

    def _end_chapter(self) -> None:
        """
        The chapter playing is over: its last frame is the thumbnail when --thumbnail named
        it. Called before the next play or wait begins, and when the scene ends.
        """
        target = self._thumbnail_target
        current = self._current_chapter
        if (
            isinstance(target, str) and not self._thumbnail_taken and current is not None
            and current.strip().lower() == target.strip().lower()
        ):
            self._take_target_thumbnail()

    def _take_target_thumbnail(self) -> None:
        self._thumbnail_taken = True
        name = self._thumbnail_target if isinstance(self._thumbnail_target, str) else None
        self.thumbnail(name)

    def mark_chapter(self, name: str) -> Scene:
        """
        Starts a chapter called `name` here, without a play or wait to name, for the movie's
        YouTube chapters, see get_chapter_timestamps. `self.play(..., name=...)` and
        `self.wait(..., name=...)` name chapters as well.
        """
        self._end_chapter()
        self._note_chapter(str(name), str(name))
        return self

    def get_chapter_timestamps(self, intro_name: str | None = None) -> str:
        """
        The chapters the scene has named so far, as lines to paste in a YouTube
        description, `00:00 Intro` and so on; the first is put at 00:00, named `intro_name`
        when nothing is named there. Times are the scene's, a --time_range cut accounted for.
        """
        from datacut.scene.publishing import youtube_chapter_list, youtube_chapters_text
        writer = self.file_writer
        chapters = youtube_chapter_list(
            self.named_chapters, max(self.time, writer.output_time),
            writer.time_range, intro_name or writer.chapter_intro_name,
        )
        return youtube_chapters_text(chapters)

    def export_chapters(self, path: str, intro_name: str | None = None) -> str:
        """Writes get_chapter_timestamps to `path`, and hands `path` back"""
        text = self.get_chapter_timestamps(intro_name)
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)
        return path

    def thumbnail(
        self,
        name: str | None = None,
        resolution: tuple[int, int] | str | None = None,
        force: bool = False,
    ) -> str | None:
        """
        Saves the scene as it is now as a PNG, <Scene>_thumbnail.png beside the movie (or
        <Scene>_thumbnail_<name>.png), scaled and cropped to cover `resolution`, 1280x720
        unless file_writer.thumbnail_resolution says otherwise. Only while a movie or image
        is being written (-w or -s), so a preview in a window saves nothing, unless `force`.
        The path saved to, or None.
        """
        writer = self.file_writer
        if not (force or writer.write_to_movie or writer.save_last_frame):
            return None
        if sys.platform == "emscripten":
            log.warning("thumbnail() saves files on the desktop; in the editor, export a PNG instead")
            return None
        image = self.get_image()
        return writer.save_thumbnail(image, name, resolution)

    def fit_to_safe_zone(
        self,
        *mobjects: Mobject,
        preset: str | None = None,
        margin: float = 0.05,
    ):
        """
        Scale down (if needed) and center `mobjects` inside the active safe-zone preset
        (defaulting to `self.safe_zones_preset` or `"youtube_shorts"`).
        """
        from datacut.scene.safe_zones import fit_to_safe_zone as _fit_to_safe_zone
        from datacut.mobject.mobject import Group
        if not mobjects:
            return None
        target = mobjects[0] if len(mobjects) == 1 else Group(*mobjects)
        zone = preset or self.safe_zones_preset or "youtube_shorts"
        return _fit_to_safe_zone(
            target,
            preset=zone,
            frame_width=self.frame.get_width(),
            frame_height=self.frame.get_height(),
            margin=margin,
        )

    async def play_intro_async(self, title: str | None = None, subtitle: str | None = None,
                               clear: bool = True, **kwargs):
        """play_intro in the browser, which the editor's code transform calls, awaited"""
        from datacut.brand_components import BrandIntro
        animation = await BrandIntro.create(title=title, subtitle=subtitle, **kwargs)
        await self.play_async(animation, *self._clearing_animations(clear), name="Intro")

    async def play_outro_async(self, title: str | None = None, subtitle: str | None = None,
                               clear: bool = True, **kwargs):
        """play_outro in the browser, which the editor's code transform calls, awaited"""
        from datacut.brand_components import BrandOutro
        animation = await BrandOutro.create(title=title, subtitle=subtitle, **kwargs)
        await self.play_async(animation, *self._clearing_animations(clear), name="Outro")

    def _clearing_animations(self, clear: bool = True) -> list:
        """Fading out what is on screen, for a card to come in on a clear frame"""
        if not clear:
            return []
        from datacut.animation.fading import FadeOut
        return [FadeOut(m, run_time=0.6) for m in self.mobjects if m is not self.frame]

    @property
    def brand(self):
        """The project's Brand, from brand.yml, see datacut.brand"""
        from datacut.brand import Brand
        return Brand.current()

    def play_intro(self, title: str | None = None, subtitle: str | None = None,
                   clear: bool = True, **kwargs):
        """
        Plays the brand's intro card, see datacut.brand.BrandIntro, as a chapter called
        "Intro". Arguments left out come from brand.yml's intro.
        """
        from datacut.brand_components import BrandIntro
        if sys.platform == "emscripten":
            async def play_in_browser():
                animation = await BrandIntro.create(title=title, subtitle=subtitle, **kwargs)
                await self.play_async(animation, *self._clearing_animations(clear), name="Intro")
            return play_in_browser()
        return self.play(BrandIntro(title=title, subtitle=subtitle, **kwargs),
                         *self._clearing_animations(clear), name="Intro")

    def play_outro(self, title: str | None = None, subtitle: str | None = None,
                   clear: bool = True, **kwargs):
        """Plays the brand's outro card, see datacut.brand.BrandOutro, as a chapter called "Outro" """
        from datacut.brand_components import BrandOutro
        if sys.platform == "emscripten":
            async def play_in_browser():
                animation = await BrandOutro.create(title=title, subtitle=subtitle, **kwargs)
                await self.play_async(animation, *self._clearing_animations(clear), name="Outro")
            return play_in_browser()
        return self.play(BrandOutro(title=title, subtitle=subtitle, **kwargs),
                         *self._clearing_animations(clear), name="Outro")

    def set_safe_zones(self, preset: str | None) -> None:
        """Set or clear the preview-only safe-zone guide preset (e.g. 'youtube_shorts', 'tiktok', 'reels', 'title_safe')."""
        self.safe_zones.set_preset(preset)

    def toggle_safe_zones(self) -> bool:
        """Toggle visibility of the preview-only safe-zone guide overlay."""
        return self.safe_zones.toggle()

    # Related to updating

    def update_mobjects(self, dt: float) -> None:
        for mobject in self.mobjects:
            mobject.update(dt, frame_rate=self.camera.fps)

    async def update_mobjects_async(self, dt: float) -> None:
        if not any(mob.has_async_updaters() for mob in self.mobjects):
            self.update_mobjects(dt)
            return
        for mobject in self.mobjects:
            await mobject.update_async(dt, frame_rate=self.camera.fps)

    def should_update_mobjects(self) -> bool:
        return self.always_update_mobjects or any(
            mob.has_updaters() for mob in self.mobjects
        )

    def live_scene_moves(self) -> bool:
        """
        Whether the scene left running after construct changes by itself: as
        should_update_mobjects, plus any unfinished scheduled/async tasks or camera
        frame updaters, while leaving out mobjects that follow the clock with nothing
        more to show (is_idle), the subtitles once the narration is over say, so that
        the clock stops and a scene with subtitles is still once it is done.
        """
        if self.always_update_mobjects:
            return True
        if any(not getattr(task, "done", False) for task in getattr(self, "tasks", None) or ()):
            return True
        frame = getattr(self, "frame", None)
        if frame is not None and frame.has_updaters():
            return True
        for mob in self.mobjects:
            if not mob.has_updaters():
                continue
            is_idle = getattr(mob, "is_idle", None)
            try:
                if callable(is_idle) and is_idle():
                    continue
            except Exception:
                pass
            return True
        return False

    # Related to time
    def get_max_time(self) -> float:
        return self.max_time

    def get_time(self) -> float:
        return self.time

    def increment_time(self, dt: float) -> None:
        start = self.time
        self.time += dt
        self.max_time = max(self.max_time, self.time)
        if (
            self._window_audio_mixer is not None
            and not self.skip_animations
            and not self.paused
            and not self.timeline.browsing
        ):
            self._window_audio_mixer.sync_clock(self.time)
        if self.tasks and not self.timeline.browsing:
            timeline = self.timeline
            before = timeline.task_signature(self.tasks) if timeline.enabled else None
            run_tasks(self, self.tasks, start, self.time)
            if before is not None and before != timeline.task_signature(self.tasks):
                timeline.record(
                    "event", "scheduled", play=timeline.current_play,
                    pending_dt=self.time - start,
                )

    # Related to internal mobject organization

    def get_top_level_mobjects(self) -> list[Mobject]:
        # Return only those which are not in the family
        # of another mobject from the scene
        mobjects = self.get_mobjects()
        if len(mobjects) <= 1:
            return list(mobjects)

        counts = Counter()
        for m in mobjects:
            counts.update(set(m.get_family()))

        return [m for m in mobjects if counts[m] == 1]

    def get_mobject_family_members(self) -> list[Mobject]:
        return extract_mobject_family_members(self.mobjects)

    @staticmethod
    def affects_mobject_list(func: Callable[..., T]) -> Callable[..., T]:
        @wraps(func)
        def wrapper(self, *args, **kwargs):
            func(self, *args, **kwargs)
            return self
        return wrapper

    @affects_mobject_list
    def add(self, *new_mobjects: Mobject, at: float | None = None):
        """
        Mobjects will be displayed, from background to
        foreground in the order with which they are added.
        When `at` is given and lies ahead on the scene's clock, the mobjects
        are added at that time via `self.schedule` without blocking.
        """
        if at is not None and float(at) > self.get_time():
            self.schedule(float(at), lambda: self.add(*new_mobjects))
            return self
        self.remove(*new_mobjects)
        self.mobjects += new_mobjects
        # No reordering by z_index here: this list stays in the order things were added, and
        # the renderer settles what a z_index has to say about drawing order, see
        # Renderer.resolve
        self.id_to_mobject_map.update({
            id(sm): sm
            for m in new_mobjects
            for sm in m.get_family()
        })
        if getattr(self, "_scene_stylesheet", None) is not None:
            for m in new_mobjects:
                self._style_with_scene_sheet(m)
        return self

    def set_stylesheet(self, css, live: bool = True):
        """
        Styles the whole scene with a DataCut CSS stylesheet (a string or a StyleSheet):
        what is on screen now and everything that comes in later, through self.add or an
        animation, unless it already has a stylesheet of its own from apply_css. Calling it
        again swaps the sheet everywhere it was applied; None stops styling what comes next.

            CSS = "Text { color: #5EEAD4; }"
            self.set_stylesheet(CSS)
        """
        from datacut.css.engine import StyleSheet, restyle
        sheet = None if css is None else (css if isinstance(css, StyleSheet) else StyleSheet(css))
        self._scene_stylesheet = sheet
        self._scene_css_live = bool(live)
        if sheet is None:
            return self
        for root in list(self._scene_css_roots):
            binding = getattr(root, "_css_binding", None)
            if binding is not None and binding.sheet is not sheet:
                binding.sheet = sheet
                binding.live = self._scene_css_live
                restyle(root)
        for m in list(self.mobjects):
            self._style_with_scene_sheet(m)
        return self

    def get_stylesheet(self):
        """The StyleSheet set_stylesheet gave the scene, or None"""
        return getattr(self, "_scene_stylesheet", None)

    def _style_with_scene_sheet(self, mob: Mobject) -> None:
        """Binds the scene's stylesheet to `mob`, unless it is styled already"""
        sheet = getattr(self, "_scene_stylesheet", None)
        if sheet is None or mob is self.frame:
            return
        from datacut.css.engine import apply_css, find_css_root
        if find_css_root(mob) is not None:
            return
        apply_css(mob, sheet, live=self._scene_css_live)
        mob._css_scene_sheet = True
        self._scene_css_roots.append(mob)

    def add_mobjects_among(self, values: Iterable):
        """
        This is meant mostly for quick prototyping,
        e.g. to add all mobjects defined up to a point,
        call self.add_mobjects_among(locals().values())
        """
        self.add(*filter(
            lambda m: isinstance(m, Mobject),
            values
        ))
        return self

    @affects_mobject_list
    def replace(self, mobject: Mobject, *replacements: Mobject):
        if mobject in self.mobjects:
            index = self.mobjects.index(mobject)
            self.mobjects = [
                *self.mobjects[:index],
                *replacements,
                *self.mobjects[index + 1:]
            ]
        return self

    @affects_mobject_list
    def remove(self, *mobjects_to_remove: Mobject, at: float | None = None):
        """
        Removes anything in mobjects from scenes mobject list, but in the event that one
        of the items to be removed is a member of the family of an item in mobject_list,
        the other family members are added back into the list.

        For example, if the scene includes Group(m1, m2, m3), and we call scene.remove(m1),
        the desired behavior is for the scene to then include m2 and m3 (ungrouped).
        When `at` is given and lies ahead on the scene's clock, the removal happens
        at that time via `self.schedule` without blocking.
        """
        if at is not None and float(at) > self.get_time():
            self.schedule(float(at), lambda: self.remove(*mobjects_to_remove))
            return self
        to_remove = set(extract_mobject_family_members(mobjects_to_remove))
        new_mobjects, _ = recursive_mobject_remove(self.mobjects, to_remove)
        self.mobjects = new_mobjects

    @affects_mobject_list
    def remove_all_except(self, *mobjects_to_keep : Mobject):
        self.clear()
        self.add(*mobjects_to_keep)

    def bring_to_front(self, *mobjects: Mobject):
        self.add(*mobjects)
        return self

    @affects_mobject_list
    def bring_to_back(self, *mobjects: Mobject):
        self.remove(*mobjects)
        self.mobjects = list(mobjects) + self.mobjects
        return self

    @affects_mobject_list
    def clear(self):
        self.mobjects = []
        return self

    def get_mobjects(self) -> list[Mobject]:
        return list(self.mobjects)

    def get_mobject_copies(self) -> list[Mobject]:
        return [m.copy() for m in self.mobjects]

    def point_to_mobject(
        self,
        point: np.ndarray,
        search_set: Iterable[Mobject] | None = None,
        buff: float = 0
    ) -> Mobject | None:
        """
        E.g. if clicking on the scene, this returns the top layer mobject
        under a given point
        """
        if search_set is None:
            search_set = self.mobjects
        for mobject in reversed(search_set):
            if mobject.is_point_touching(point, buff=buff):
                return mobject
        return None

    def get_group(self, *mobjects):
        if all(isinstance(m, VMobject) for m in mobjects):
            return VGroup(*mobjects)
        else:
            return Group(*mobjects)

    def id_to_mobject(self, id_value):
        return self.id_to_mobject_map[id_value]

    def ids_to_group(self, *id_values):
        return self.get_group(*filter(
            lambda x: x is not None,
            map(self.id_to_mobject, id_values)
        ))

    def i2g(self, *id_values):
        return self.ids_to_group(*id_values)

    def i2m(self, id_value):
        return self.id_to_mobject(id_value)

    # Related to skipping

    def update_skipping_status(self) -> None:
        if self.resume_time is not None and self.time >= self.resume_time - 1e-6:
            self.arrive_at_resume(view=False)
        if self.start_at_animation_number is not None:
            if self.num_plays == self.start_at_animation_number:
                self.skip_time = self.time
                if not self.original_skipping_status:
                    self.stop_skipping()
        if self.end_at_animation_number is not None:
            if self.num_plays >= self.end_at_animation_number:
                raise EndScene()

    def stop_skipping(self) -> None:
        self.virtual_animation_start_time = self.time
        self.real_animation_start_time = time.time()
        self.skip_animations = False

    # Methods associated with running animations

    def get_time_progression(
        self,
        run_time: float,
        n_iterations: int | None = None,
        desc: str = "",
        override_skip_animations: bool = False
    ) -> list[float] | np.ndarray | ProgressDisplay:
        if self.skip_animations and not override_skip_animations:
            return [run_time]

        times = np.arange(0, run_time, 1 / self.camera.fps) + 1 / self.camera.fps

        self.file_writer.set_progress_display_description(sub_desc=desc)

        if self.show_animation_progress:
            return ProgressDisplay(
                times,
                total=n_iterations,
                leave=self.leave_progress_bars,
                ascii=True if platform.system() == 'Windows' else None,
                desc=desc,
                bar_format="{l_bar} {n_fmt:3}/{total_fmt:3} {rate_fmt}{postfix}",
            )
        else:
            return times

    def get_run_time(self, animations: Iterable[Animation]) -> float:
        return np.max([animation.get_run_time() for animation in animations])

    def get_animation_time_progression(
        self,
        animations: Iterable[Animation]
    ) -> list[float] | np.ndarray | ProgressDisplay:
        animations = list(animations)
        run_time = self.get_run_time(animations)
        description = f"{self.num_plays} {animations[0]}"
        if len(animations) > 1:
            description += ", etc."
        time_progression = self.get_time_progression(run_time, desc=description)
        return time_progression

    def get_wait_time_progression(
        self,
        duration: float,
        stop_condition: Callable[[], bool] | None = None
    ) -> list[float] | np.ndarray | ProgressDisplay:
        kw = {"desc": f"{self.num_plays} Waiting"}
        if stop_condition is not None:
            kw["n_iterations"] = -1  # So it doesn't show % progress
            kw["override_skip_animations"] = True
        return self.get_time_progression(duration, **kw)

    def pre_play(self):
        # Presenter pauses belong to play()/wait(), not this shared setup method.
        # Keeping a hold loop here makes wait() enter it twice on the first play.
        self.update_skipping_status()

        if not self.skip_animations:
            self.file_writer.begin_animation()

        if self.window:
            self.virtual_animation_start_time = self.time
            self.real_animation_start_time = time.time()

    def post_play(self):
        if not self.skip_animations:
            self.file_writer.end_animation()

        if self.preview_while_skipping and self.skip_animations and self.window is not None:
            # Show some quick frames along the way
            self.update_frame(dt=0, force_draw=True)

        self.num_plays += 1

    def begin_animations(self, animations: Iterable[Animation]) -> None:
        all_mobjects = set(self.get_mobject_family_members())
        for animation in animations:
            # What an animation brings in takes the scene's stylesheet before it starts, so
            # the animation runs towards the styled look rather than snapping to it after
            if getattr(self, "_scene_stylesheet", None) is not None:
                for attr in ("mobject", "target_mobject"):
                    mob = getattr(animation, attr, None)
                    if isinstance(mob, Mobject) and mob not in all_mobjects:
                        self._style_with_scene_sheet(mob)
            animation.begin()
            # Anything animated that's not already in the
            # scene gets added to the scene.  Note, for
            # animated mobjects that are in the family of
            # those on screen, this can result in a restructuring
            # of the scene.mobjects list, which is usually desired.
            # A group holding nothing but mobjects already on screen is
            # itself already on screen, though, and restructuring for its
            # sake would cost its ancestors whatever points they draw
            # themselves, so leave the scene as it is.
            family = animation.mobject.get_family()
            drawn = [mob for mob in family if mob.has_points()]
            shown_already = len(drawn) > 0 and all(mob in all_mobjects for mob in drawn)
            if animation.mobject not in all_mobjects and not shown_already:
                self.add(animation.mobject)
                all_mobjects = all_mobjects.union(family)

    def progress_through_animations(self, animations: Iterable[Animation], preserve_clock: bool = False) -> bool:
        with self.timeline.advancing_time():
            return self._progress_through_animations(animations, preserve_clock=preserve_clock)

    def _progress_through_animations(self, animations: Iterable[Animation], preserve_clock: bool = False) -> bool:
        last_t = 0
        for t in self.get_animation_time_progression(animations):
            self.check_hot_reload()
            if self.should_end_playing:
                self.should_end_playing = False
                return False
            dt = t - last_t
            last_t = t
            # The clock moves before anything else in the frame, so that time
            # based updaters are evaluated at the moment the frame stands for.
            if not preserve_clock:
                self.increment_time(dt)
                if sys.platform == "emscripten":
                    browser_audio.sync(self.time, self._interactive_sound_events, self._browser_sound_clips)
            for animation in animations:
                animation.update_reference_mobjects(dt, frame_rate=self.camera.fps)
                alpha = t / animation.run_time
                animation.interpolate(alpha)
            # Updaters on the mobjects themselves have the last word, applied
            # on top of whatever the animations just interpolated
            if not preserve_clock:
                self.update_mobjects(dt)
                self.timeline.note_frame(dt, t)
            self.draw_frame(dt, force_draw=preserve_clock)
            if not preserve_clock:
                self.emit_frame()
        return True

    def finish_animations(self, animations: Iterable[Animation]) -> None:
        for animation in animations:
            animation.finish()
            animation.clean_up_from_scene(self)
        # Note that the passage of time during the animation, including
        # for the case of skipped animations, is handled by
        # progress_through_animations
        self.update_mobjects(0)

    def pause(self) -> None:
        self.paused = True
        if sys.platform == "emscripten":
            browser_audio.stop_all()
        elif self._window_audio_mixer is not None:
            self._window_audio_mixer.stop()

    def resume(self) -> None:
        self.paused = False
        if sys.platform == "emscripten":
            if self._interactive_sound_events:
                browser_audio.seek(self.time, self._interactive_sound_events, self._browser_sound_clips)
        elif self._window_audio_mixer is not None and self._window_audio_mixer.has_clips():
            self._window_audio_mixer.play_from(self.time)

    def play(
        self,
        *proto_animations: Animation | _AnimationBuilder,
        run_time: float | None = None,
        rate_func: Callable[[float], float] | None = None,
        lag_ratio: float | None = None,
        register: bool = True,
        name: str | None = None,
    ) -> None:
        """
        `name` is what the play is called on the timeline's bar, see datacut.scene.timeline,
        rather than after its animations
        """
        if len(proto_animations) == 0:
            log.warning("Called Scene.play with no animations")
            return
        self._refuse_inside_task("play")
        animations = list(map(prepare_animation, proto_animations))
        for anim in animations:
            anim.update_rate_info(run_time, rate_func, lag_ratio)
        # Preserve the initial presenter pause for play(), without making wait()
        # enter the same hold loop twice through pre_play().
        if self.presenter_mode and self.num_plays == 0:
            self.hold_loop()
        if register:
            self.timeline.go_live()
        preserve_clock = not register and (self.timeline._in_input > 0 or self.timeline.browsing or self.paused)
        if preserve_clock:
            saved_time = self.time
            saved_num_plays = self.num_plays
        else:
            self.pre_play()
        before = self.timeline.state_before_play(animations) if register else None
        if register:
            self._end_chapter()
        self.begin_animations(animations)
        play_record = self._record_play(animations, register, before, name)
        try:
            no_interrupt = self.progress_through_animations(animations, preserve_clock=preserve_clock)
        finally:
            if register:
                self.timeline.current_play = None
            if preserve_clock:
                self.time = saved_time
                self.num_plays = saved_num_plays
                self.virtual_animation_start_time = saved_time
                self.real_animation_start_time = time.time()
        if not no_interrupt and register:
            return
        self.finish_animations(animations)
        if register:
            self.timeline.record("end", f"end of {play_record.label}" if play_record else "")
        if not preserve_clock:
            self.post_play()

    def _record_play(self, animations: list[Animation], register: bool, before=None, name=None):
        # Kept just after the animations have begun, so that any moment of the play can be
        # worked out from here, and with the scene as it was before they began, for erasing
        # the future from here, see datacut.scene.timeline
        record = PlayRecord(animations, self.time)
        record.label = name or self._animations_label(animations)
        if register:
            self.timeline.current_play = record
            self._note_chapter(record.label, name)
            self.file_writer.begin_chapter(animations)
            self.timeline.record(
                "play", record.label, play=record, before=before,
                source=caller_source() if self.timeline.enabled else None,
            )
        return record

    def _browser_now(self) -> float:
        """Current browser clock in seconds, matching requestAnimationFrame timestamps."""
        from js import performance
        return float(performance.now()) / 1000.0

    # In the browser, the clock moves by this many seconds a frame instead of by the time the
    # browser took to draw it, and no sound plays: what the editor runs a scene with before
    # exporting a video, for the timeline to keep a frame every 1/fps exactly, see
    # datacut.utils.visual_editor.set_browser_fixed_fps
    browser_fixed_dt: float | None = None

    def _fixed_dt(self) -> float | None:
        dt = getattr(self, "browser_fixed_dt", None)
        return float(dt) if dt else None

    async def _browser_yield(self) -> None:
        """Lets the page get on with its own work, without waiting for a frame"""
        import asyncio
        await asyncio.sleep(0)

    async def _browser_frame(self) -> float | None:
        """Yield to the browser and return the frame timestamp in seconds."""
        if sys.platform != "emscripten":
            return None
        from datacut.utils.browser_scheduler import next_animation_frame
        # Waiting on the browser for the next frame is no work of the scene's, see
        # datacut.scene.performance
        with self.performance.measure("pause"):
            return await next_animation_frame()

    async def play_async(
        self,
        *proto_animations: Animation | _AnimationBuilder,
        run_time: float | None = None,
        rate_func: Callable[[float], float] | None = None,
        lag_ratio: float | None = None,
        register: bool = True,
        name: str | None = None,
    ) -> None:
        """Play an animation without blocking the browser event loop."""
        if sys.platform != "emscripten":
            return self.play(*proto_animations, run_time=run_time, rate_func=rate_func,
                             lag_ratio=lag_ratio, register=register, name=name)
        if not proto_animations:
            log.warning("Called Scene.play_async with no animations")
            return
        animations = [await prepare_animation_async(anim) for anim in proto_animations]
        for anim in animations:
            anim.update_rate_info(run_time, rate_func, lag_ratio)
        if self.presenter_mode and self.num_plays == 0:
            await self.hold_loop_async()
        if register:
            self.timeline.go_live()
        preserve_clock = not register and (self.timeline._in_input > 0 or self.timeline.browsing or self.paused)
        if preserve_clock:
            saved_time = self.time
            saved_num_plays = self.num_plays
        else:
            self.pre_play()
        before = self.timeline.state_before_play(animations) if register else None
        if register:
            self._end_chapter()
        self.begin_animations(animations)
        play_record = self._record_play(animations, register, before, name)
        if self.skip_animations:
            # Skipped through in one go, as play does, see get_time_progression
            try:
                self.progress_through_animations(animations)
            finally:
                if register:
                    self.timeline.current_play = None
                if preserve_clock:
                    self.time = saved_time
                    self.num_plays = saved_num_plays
                    self.virtual_animation_start_time = saved_time
                    self.real_animation_start_time = time.time()
            self.finish_animations(animations)
            if register:
                self.timeline.record("end", f"end of {play_record.label}")
            if not preserve_clock:
                self.post_play()
            return
        duration = run_time or self.get_run_time(animations)
        # requestAnimationFrame is the browser clock. The configured render FPS
        # controls update granularity, not elapsed wall-clock time.
        last_frame_time = self._browser_now()
        elapsed = 0.0
        self.timeline._advancing += 1
        try:
            while elapsed < duration:
                if self.is_window_closing() or self.window is None:
                    break
                t_before_poll = self._browser_now()
                await self._poll_window_events_async()
                last_frame_time += max(0.0, self._browser_now() - t_before_poll)
                if self.should_end_playing:
                    self.should_end_playing = False
                    break
                if register and self.paused:
                    last_frame_time = await self._browser_frame()
                    self.draw_frame(0, force_draw=True)
                    continue
                if register and self.timeline.browsing:
                    self.timeline.go_live()
                fixed_dt = self._fixed_dt()
                if fixed_dt is not None:
                    await self._browser_yield()
                    dt = min(fixed_dt, max(0.0, duration - elapsed))
                else:
                    frame_time = await self._browser_frame()
                    wall_dt = max(0.0, float(frame_time - last_frame_time))
                    last_frame_time = frame_time
                    dt = min(wall_dt, max(0.0, duration - elapsed))
                if dt <= 0:
                    continue

                # Keep interactive animation time aligned with active scene audio.
                # can_advance_scene() ignores rejected play() promises, so blocked audio
                # cannot deadlock keyboard-triggered animations. If media is behind,
                # hold this frame until its clock catches up; if media is ahead, pause it.
                if fixed_dt is None and not browser_audio.can_advance_scene(
                    self.time, self.time + dt, self._interactive_sound_events, self._browser_sound_clips
                ):
                    continue

                elapsed += dt
                if not preserve_clock:
                    self.increment_time(dt)
                for animation in animations:
                    animation.update_reference_mobjects(dt, frame_rate=self.camera.fps)
                    animation.interpolate(float(elapsed) / animation.run_time)
                if not preserve_clock:
                    await self.update_mobjects_in_steps_async(dt)
                    self.timeline.note_frame(dt, elapsed, stepped=True)
                    if fixed_dt is None:
                        browser_audio.sync(self.time, self._interactive_sound_events, self._browser_sound_clips)
                self.draw_frame(dt, force_draw=True)
                if not preserve_clock:
                    self.emit_frame()
        finally:
            self.timeline._advancing -= 1
            if register:
                self.timeline.current_play = None
            if preserve_clock:
                self.time = saved_time
                self.num_plays = saved_num_plays
                self.virtual_animation_start_time = saved_time
                self.real_animation_start_time = time.time()
        self.finish_animations(animations)
        if register:
            self.timeline.record("end", f"end of {play_record.label}")
        if not preserve_clock:
            self.post_play()

    async def wait_async(
        self,
        duration: float | None = None,
        stop_condition: Callable[[], bool] | None = None,
        note: str | None = None,
        ignore_presenter_mode: bool = False,
        register: bool = True,
        name: str | None = None,
    ) -> None:
        """Wait asynchronously, using elapsed browser time as the clock."""
        if sys.platform != "emscripten":
            return self.wait(
                duration=duration,
                stop_condition=stop_condition,
                note=note,
                ignore_presenter_mode=ignore_presenter_mode,
                register=register,
                name=name,
            )

        duration = self.default_wait_time if duration is None else max(0.0, duration)
        if self.presenter_mode and self.num_plays == 0:
            await self.hold_loop_async()
        if register:
            self.timeline.go_live()
        self.pre_play()
        await self.update_mobjects_async(0)
        if register:
            self._end_chapter()
            self._note_chapter(name or self._wait_label(duration, stop_condition, note), name)
            # How long it is goes in its fingerprint, a wait otherwise looking like any other
            self.file_writer.begin_chapter([], extra=("wait", duration, stop_condition))
            self.timeline.record(
                "wait", name or self._wait_label(duration, stop_condition, note),
                source=caller_source() if self.timeline.enabled else None,
            )

        presenter_wait = (
            self.presenter_mode
            and not self.skip_animations
            and not ignore_presenter_mode
        )
        if self.skip_animations and not presenter_wait:
            # Skipped through in one go, as wait does
            await self.update_frame_async(duration)
            self.post_play()
            return
        if presenter_wait:
            if note:
                log.info(note)
            await self.hold_loop_async()
        else:
            # Do not advance by a fixed 1 / camera.fps per requestAnimationFrame:
            # the browser may deliver RAF callbacks at a different rate (e.g.
            # 60 Hz while camera.fps is 30), which made waits finish too early.
            last_frame_time = self._browser_now()
            elapsed = 0.0
            self.timeline._advancing += 1
            while elapsed < duration:
                if self.is_window_closing() or self.window is None:
                    break
                t_before_poll = self._browser_now()
                await self._poll_window_events_async()
                last_frame_time += max(0.0, self._browser_now() - t_before_poll)
                if self.should_end_playing and register:
                    self.should_end_playing = False
                    self.timeline._advancing -= 1
                    await self._browser_frame()
                    self.post_play()
                    return
                if register and self.paused:
                    last_frame_time = await self._browser_frame()
                    self.draw_frame(0, force_draw=True)
                    continue
                if register and self.timeline.browsing:
                    self.timeline.go_live()

                fixed_dt = self._fixed_dt()
                if fixed_dt is not None:
                    await self._browser_yield()
                    dt = min(fixed_dt, max(0.0, duration - elapsed))
                else:
                    frame_time = await self._browser_frame()
                    wall_dt = max(0.0, float(frame_time - last_frame_time))
                    last_frame_time = frame_time
                    dt = min(wall_dt, max(0.0, duration - elapsed))
                if dt <= 0:
                    continue

                if fixed_dt is None and not browser_audio.can_advance_scene(
                    self.time, self.time + dt, self._interactive_sound_events, self._browser_sound_clips
                ):
                    continue

                elapsed += dt
                await self.update_frame_async(dt, force_draw=True)
                if fixed_dt is None:
                    browser_audio.sync(self.time, self._interactive_sound_events, self._browser_sound_clips)
                self.emit_frame()
                if stop_condition is not None and stop_condition():
                    break
            self.timeline._advancing -= 1
        self.post_play()

    async def hold_loop_async(self) -> None:
        """Browser equivalent of hold_loop(), without blocking the event loop."""
        if sys.platform != "emscripten":
            return self.hold_loop()
        self.arrive_at_resume()
        last_frame_time = self._browser_now()
        while self.hold_on_wait and not self.is_window_closing():
            if self.window is None:
                break
            t_before_poll = self._browser_now()
            await self._poll_window_events_async()
            last_frame_time += max(0.0, self._browser_now() - t_before_poll)
            if self.is_window_closing():
                break
            frame_time = await self._browser_frame()
            dt = max(0.0, float(frame_time - last_frame_time))
            last_frame_time = frame_time
            if dt <= 0.0:
                continue
            if not browser_audio.can_advance_scene(
                self.time, self.time + dt, self._interactive_sound_events, self._browser_sound_clips
            ):
                continue
            await self.update_frame_async(dt=dt, force_draw=True)
            browser_audio.sync(self.time, self._interactive_sound_events, self._browser_sound_clips)
        self.hold_on_wait = True
        # The scene's code goes on from now
        self.timeline.go_live()

    def wait(
        self,
        duration: Optional[float] = None,
        stop_condition: Callable[[], bool] = None,
        note: str = None,
        ignore_presenter_mode: bool = False,
        register: bool = True,
        name: str | None = None,
    ):
        """`name` is what the wait is called on the timeline's bar, see datacut.scene.timeline"""
        self._refuse_inside_task("wait")
        if duration is None:
            duration = self.default_wait_time
        if duration <= 0 and stop_condition is None and not (self.presenter_mode and not self.skip_animations and not ignore_presenter_mode):
            return
        if register:
            self.timeline.go_live()
        self.pre_play()
        self.update_mobjects(dt=0)  # Any problems with this?
        if register:
            self._end_chapter()
            self._note_chapter(name or self._wait_label(duration, stop_condition, note), name)
            # How long it is goes in its fingerprint, a wait otherwise looking like any other
            self.file_writer.begin_chapter([], extra=("wait", duration, stop_condition))
            self.timeline.record(
                "wait", name or self._wait_label(duration, stop_condition, note),
                source=caller_source() if self.timeline.enabled else None,
            )
        if self.presenter_mode and not self.skip_animations and not ignore_presenter_mode:
            if note:
                log.info(note)
            self.hold_loop()
        else:
            time_progression = self.get_wait_time_progression(duration, stop_condition)
            last_t = 0
            with self.timeline.advancing_time():
                for t in time_progression:
                    if self.should_end_playing and register:
                        self.should_end_playing = False
                        return
                    dt = t - last_t
                    last_t = t
                    self.update_frame(dt)
                    self.emit_frame()
                    if stop_condition is not None and stop_condition():
                        break
        self.post_play()

    def _animations_label(self, animations: list[Animation]) -> str:
        first = animations[0]
        methods = getattr(first, "methods", None)
        if getattr(first, "has_given_name", False):
            label = first.name
        elif methods:
            # mob.animate.shift(...).scale(...) reads as Mesh3D.animate.shift.scale
            names = ".".join(getattr(m, "__name__", "?") for m in methods)
            label = f"{type(first.mobject).__name__}.animate.{names}"
        else:
            label = str(first)
        if len(animations) > 1:
            label += f" (+{len(animations) - 1})"
        return label

    def _wait_label(self, duration, stop_condition, note) -> str:
        if note:
            return f"Wait: {note}"
        if stop_condition is not None:
            return "Wait (until condition)"
        return f"Wait({duration:g})"

    def hold_loop(self):
        self.arrive_at_resume()
        while self.hold_on_wait:
            self.update_frame(dt=1 / self.camera.fps)
        self.hold_on_wait = True
        # The scene's code goes on from now
        self.timeline.go_live()

    def force_skipping(self):
        self.original_skipping_status = self.skip_animations
        self.skip_animations = True
        return self

    def revert_to_original_skipping_status(self):
        if hasattr(self, "original_skipping_status"):
            self.skip_animations = self.original_skipping_status
        return self

    def add_sound(
        self,
        sound_file: str | Sound | np.ndarray,
        time_offset: float = 0,
        gain: float | None = None,
        gain_to_background: float | None = None,
        fade_in: float = 0.0,
        fade_out: float = 0.0,
        voice: bool = False,
        duck: bool | float = False,
        loop: bool | int = False,
        sample_rate: int = 44100,
        at: float | None = None,
        transcript=None,
    ) -> SoundClip:
        """
        Plays a sound from now, or `time_offset` seconds from now, `gain` decibels louder.

        The sound is a file's name, a Sound (see datacut.scene.sound), which need never have
        been a file, a pydub AudioSegment, or samples as a numpy array, `sample_rate` a second.

        fade_in, fade_out: seconds it fades in from silence and out to it at its end
        voice: it is narration, which sounds asked to duck drop under
        duck: drop under narration while it plays, by 12 decibels, or by as many as given
        loop: play it over and over, until stopped or the scene ends for True, or that many
            times in all, fade_out then fading out the end of the whole
        at: when on the scene's clock it starts, as SoundClip.at hands back, over time_offset:
            add_sound("boom.wav", at=voice.at("clave"))
        transcript: what is said in it, a Transcript or a JSON file's name, used rather than
            transcribing it, see datacut.scene.transcript; one beside the sound file is
            found on its own

        Hands back the SoundClip, which can change its volume or stop it later on, see
        datacut.scene.sound_clip. All of this is in the movie written; a window or the browser
        plays the sound as it is, and while animations are skipped there is no sound at all, the
        clip handed back then taking the same calls and doing nothing with them.
        """
        time = self.get_time() + time_offset if at is None else float(at)
        transcription = getattr(self, "transcription_options", None)
        if isinstance(sound_file, np.ndarray):
            sound_file = Sound.from_array(sound_file, sample_rate)
        elif not isinstance(sound_file, (str, os.PathLike, Sound)):
            # A pydub AudioSegment
            sound_file = Sound.from_segment(sound_file)
        # What a clip handed back while nothing is written knows: enough to wait on its words
        quiet_clip = SoundClip(
            source=sound_file, scene_start=time, transcription=transcription,
            transcript=transcript,
        )
        if self.skip_animations and self.resume_time is None:
            return self._note_voice(quiet_clip, voice)

        if self.window is not None:
            event_time = time
            if sys.platform == "emscripten":
                # Register browser audio during scene construction. Playback starts
                # as the scene clock advances through each event's scheduled time.
                is_sound = isinstance(sound_file, Sound)
                if is_sound:
                    key = f"datacut-sound-{id(sound_file)}"
                    browser_audio.register_wav(key, sound_file.gain(gain or 0).to_wav_bytes())
                    event_sound_ref = key
                else:
                    browser_audio.register(sound_file)
                    event_sound_ref = sound_file
                self._interactive_sound_events.append((event_time, event_sound_ref, 0.0))
                browser_clip = SoundClip(
                    source=sound_file,
                    scene_start=event_time,
                    fade_in=fade_in,
                    fade_out=fade_out,
                    voice=voice,
                    duck=duck,
                    loop=loop,
                    transcription=transcription,
                    transcript=transcript,
                )
                browser_clip.browser_scene = self
                browser_clip.browser_event = self._interactive_sound_events[-1]
                browser_clip.browser_gain = gain or 0.0
                browser_clip.browser_gain_baked = is_sound
                browser_clip.browser_gain_to_background = gain_to_background
                self._browser_sound_clips.append(browser_clip)
                return self._note_voice(browser_clip, voice)
            else:
                from pydub import AudioSegment
                if isinstance(sound_file, Sound):
                    new_segment = sound_file.to_segment()
                    event_ref = ""
                else:
                    file_path = get_full_sound_file_path(sound_file)
                    new_segment = AudioSegment.from_file(file_path)
                    event_ref = str(sound_file)
                if gain:
                    new_segment = new_segment.apply_gain(gain)
                mixer = self._get_window_audio_mixer()
                clip = SoundClip(
                    None,
                    new_segment,
                    scene_start=event_time,
                    fade_in=fade_in,
                    fade_out=fade_out,
                    voice=voice,
                    duck=duck,
                    loop=loop,
                    source=sound_file,
                    transcription=transcription,
                    transcript=transcript,
                    window_mixer=mixer,
                )
                handle = mixer.add_clip(
                    clip,
                    gain_to_background=gain_to_background,
                    start_playback=not self.skip_animations,
                )
                self._active_sound_processes.append(handle)
                self._interactive_sound_events.append((event_time, event_ref, clip.duration))
                return self._note_voice(clip, voice)
            return self._note_voice(quiet_clip, voice)

        return self._note_voice(self.file_writer.add_sound(
            sound_file, time, gain, gain_to_background,
            fade_in=fade_in, fade_out=fade_out, voice=voice, duck=duck,
            scene_start=time, loop=loop, transcription=transcription, transcript=transcript,
        ), voice)

    def _note_voice(self, clip: SoundClip, voice: bool) -> SoundClip:
        """Keeps narration, for subtitles drawn in the video to follow, see add_subtitles"""
        if voice:
            clip.voice = True
            if not hasattr(self, "voice_clips"):
                self.voice_clips = []
            self.voice_clips.append(clip)
        return clip

    def add_sfx(
        self,
        name: str | Sound,
        time_offset: float = 0,
        gain: float | None = None,
        gain_to_background: float | None = None,
        fade_in: float = 0.0,
        fade_out: float = 0.0,
        loop: bool | int = False,
        at: float | None = None,
        **params,
    ) -> SoundClip:
        """
        Plays a sound effect from your library from now, or `time_offset` seconds from now:
        a sound file in your effects folder called by its name, one registered with
        register_sfx, or a Sound. See datacut.scene.sfx.

            self.add_sfx("click")                       # sfx/click.wav, say
            self.add_sfx("memes/fah", gain=-3)          # sfx/memes/fah.mp3
            self.add_sfx("boom", at=voice.at("clave"))  # right as it is said

        `params` go to an effect registered as a function.
        """
        sound = name if isinstance(name, Sound) else sfx(name, **params)
        return self.add_sound(
            sound, time_offset, gain, gain_to_background,
            fade_in=fade_in, fade_out=fade_out, loop=loop, at=at,
        )

    def wait_until(
        self,
        time: float | Callable[[], bool],
        max_time: float = 60,
        note: str | None = None,
    ) -> None:
        """
        Waits until `time` on the scene's clock, as handed back by SoundClip.at, to start
        something right as it is said:

            voice = self.add_sound("overview1.wav", voice=True)
            self.wait_until(voice.at("probabilidad"))
            self.play(Write(title))

        A time already past is not waited for, and said so if it is past by more than a frame.
        Handed a function instead, waits until it is true, for `max_time` seconds at most.
        """
        if callable(time):
            self.wait(max_time, stop_condition=time, note=note)
            return
        remaining = float(time) - self.get_time()
        if remaining > 1e-9:
            self.wait(remaining, note=note)
        elif remaining < -1.0 / self.camera.fps:
            log.warning(f"Asked to wait until {time:.2f}s, but the scene is already at {self.get_time():.2f}s")

    async def wait_until_async(
        self,
        time: float | Callable[[], bool],
        max_time: float = 60,
        note: str | None = None,
    ) -> None:
        """wait_until, without blocking the browser"""
        if callable(time):
            await self.wait_async(max_time, stop_condition=time, note=note)
            return
        remaining = float(time) - self.get_time()
        if remaining > 1e-9:
            await self.wait_async(remaining, note=note)
        elif remaining < -1.0 / self.camera.fps:
            log.warning(f"Asked to wait until {time:.2f}s, but the scene is already at {self.get_time():.2f}s")

    async def wait_for_word_async(
        self,
        phrase: str,
        clip: SoundClip | None = None,
        occurrence: int | None = None,
        end: bool = False,
        note: str | None = None,
    ) -> float:
        """wait_for_word, without blocking the browser"""
        time = self.time_of_word(phrase, clip, occurrence, end)
        await self.wait_until_async(time, note=note)
        self._word_waited_for = time
        return time

    def wait_for_word(
        self,
        phrase: str,
        clip: SoundClip | None = None,
        occurrence: int | None = None,
        end: bool = False,
        note: str | None = None,
    ) -> float:
        """
        Waits until `phrase` is said, the next time it is from now in any voice of the scene,
        see add_sound's voice=True, or in `clip`:

            voice = self.add_sound("overview1.wav", voice=True)
            self.play_background(Write(formula))
            self.wait_for_word("clave")
            self.play(Indicate(formula))

        `occurrence` picks which time it is said in `clip`, or in the latest voice, counting
        from 1, rather than the next; end=True waits until it has been said. Found regardless of
        case, accents and punctuation, see Transcript.find. Hands back the time waited until.
        """
        time = self.time_of_word(phrase, clip, occurrence, end)
        self.wait_until(time, note=note)
        # Asked again, the next time it is said, not this one the clock is now on
        self._word_waited_for = time
        return time

    def time_of_word(
        self,
        phrase: str,
        clip: SoundClip | None = None,
        occurrence: int | None = None,
        end: bool = False,
    ) -> float:
        """When on the scene's clock wait_for_word would wait until, see there"""
        clips = [clip] if clip is not None else list(getattr(self, "voice_clips", []))
        if not clips:
            raise ValueError(
                "No narration to listen to: add it with add_sound(..., voice=True), or hand "
                "wait_for_word the clip"
            )
        if occurrence is not None:
            return clips[-1].at(phrase, occurrence, end)
        now = self.get_time()
        after = max(now - 1e-6, getattr(self, "_word_waited_for", -1.0) + 1e-6)
        found = []
        for c in clips:
            try:
                found.append(c.at(phrase, end=end, after=after))
            except KeyError:
                pass
        if not found:
            raise KeyError(f"{phrase!r} is not said from {now:.2f}s on in the scene's narration")
        return min(found)

    def schedule(self, time: float, function: Callable[[], object]) -> ScheduledCall:
        """
        Calls `function` at `time` on the scene's clock, as handed back by SoundClip.at, while
        the scene plays and waits meanwhile, see datacut.scene.scene_task:

            self.schedule(voice.at("clave"), lambda: self.add_sfx("boom"))
            self.play(Write(formula), run_time=5)    # "clave" is said somewhere in here

        Made right away for a time already past. Hands back the task, which cancel() calls off.
        """
        task = ScheduledCall(self, max(float(time), self.get_time()), function)
        if task.start <= self.get_time():
            task.advance(task.start)
            return task
        self.tasks.append(task)
        return task

    def play_background(
        self,
        *proto_animations: Animation | _AnimationBuilder,
        run_time: float | None = None,
        rate_func: Callable[[float], float] | None = None,
        lag_ratio: float | None = None,
        at: float | None = None,
    ) -> BackgroundAnimation:
        """
        Plays animations while the scene goes on, rather than waiting for them to end as play
        does, from now or from `at` on the scene's clock, see datacut.scene.scene_task:

            gear_turning = self.play_background(Rotate(gear, TAU, run_time=8))
            self.play(Write(title))                     # the gear turns meanwhile
            self.play_background(Flash(dot), at=voice.at("clave"))
            gear_turning.wait()                         # until it is done

        Each animation runs as long as it is, and is finished and cleaned up from the scene at
        its own end, as play would. Hands back the task: wait() waits for it, finish() puts it
        at its end at once, cancel() stops it where it is.
        """
        animations = list(map(prepare_animation, proto_animations))
        for anim in animations:
            anim.update_rate_info(run_time, rate_func, lag_ratio)
        start = self.get_time() if at is None else max(float(at), self.get_time())
        task = BackgroundAnimation(self, start, animations)
        if start <= self.get_time():
            task.advance(start)
        if not task.done:
            self.tasks.append(task)
        return task

    def _refuse_inside_task(self, what: str) -> None:
        if self._in_task:
            raise RuntimeError(
                f"Scene.{what} can't be called from a scheduled call, the scene being in the "
                "middle of a frame: play in the background with play_background instead"
            )

    def set_transcription(self, **options) -> None:
        """
        How this scene's sounds are transcribed unless told otherwise, see
        datacut.scene.transcript.transcribe: language="es", model="large-v3-turbo" (the
        default), prompt=...
        For sounds added from then on.
        """
        self.transcription_options = dict(options)

    def enable_subtitles(self, format: str | Iterable[str] = "srt", **cue_options) -> None:
        """
        Writes subtitles of what every sound added with voice=True says beside the movie, as an
        .srt of the same name, a WebVTT .vtt with format="vtt", or both with
        format=("srt", "vtt"); see Transcript.cues for `cue_options`: max_chars, max_duration
        and max_gap. Each voice is transcribed once and kept, see datacut.scene.transcript.
        """
        from datacut.scene.transcript import parse_subtitle_formats
        self.file_writer.subtitle_formats = parse_subtitle_formats(format)
        self.file_writer.subtitle_options = dict(cue_options)

    def add_subtitles(self, *clips: SoundClip, **kwargs):
        """
        Draws subtitles of the narration in the video, the word being said lit up, see
        datacut.mobject.subtitles.Subtitles for the options:

            self.add_subtitles()
            self.add_subtitles(text=MyTypstText, text_config=dict(font_size=40))

        Of `clips` where given, otherwise of every sound added with voice=True, those added
        later included. Hands back the Subtitles, already added to the scene.
        """
        from datacut.mobject.subtitles import Subtitles
        if clips:
            followed = list(clips)
        else:
            if not hasattr(self, "voice_clips"):
                self.voice_clips = []
            followed = self.voice_clips
        subtitles = Subtitles(self, followed, **kwargs)
        self.add(subtitles)
        return subtitles

    def caption(
        self,
        text: str,
        duration: float = 2.0,
        at: float | None = None,
        fade: float = 0.25,
        **caption_options,
    ):
        """
        Shows a line of text of your own as a subtitle, see datacut.mobject.subtitles.Caption
        for the options (font_size, color, edge, background_opacity...): it fades in, stays
        `duration` seconds and fades out, in the background, from now or from `at` on the
        scene's clock, so the scene goes on meanwhile:

            self.caption("First, the sample space", duration=3)
            self.caption("¡Ojo!", at=voice.at("cuidado"), color=YELLOW)

        Hands back the Caption; its `task` is the background animation, see play_background.
        """
        from datacut.mobject.subtitles import Caption
        return self._show_caption(Caption(text, **caption_options), duration, at, fade)

    async def caption_async(self, text: str, duration: float = 2.0, at: float | None = None,
                            fade: float = 0.25, **caption_options):
        """caption in the browser, which the editor's code transform calls, awaited"""
        from datacut.mobject.subtitles import Caption
        return self._show_caption(await Caption.create(text, **caption_options), duration, at, fade)

    def _show_caption(self, caption, duration: float, at: float | None, fade: float):
        from datacut.animation.animation import Animation
        from datacut.animation.composition import Succession
        from datacut.animation.fading import FadeIn, FadeOut
        self._clear_subtitles(caption)
        fade = max(0.0, min(float(fade), float(duration) / 2))
        steps = []
        if fade > 0:
            steps.append(FadeIn(caption, run_time=fade))
        steps.append(Animation(caption, run_time=max(float(duration) - 2 * fade, 1e-3), remover=False))
        if fade > 0:
            steps.append(FadeOut(caption, run_time=fade))
        caption.task = self.play_background(Succession(*steps), at=at)
        return caption

    def _clear_subtitles(self, caption) -> None:
        """
        Moves a caption off the subtitles of the narration where both sit against the same edge,
        so the two never draw over each other: a line further in
        """
        from datacut.mobject.subtitles import Subtitles
        import numpy as np
        edge = getattr(caption, "edge", None)
        if edge is None:
            return
        for mob in self.mobjects:
            if isinstance(mob, Subtitles) and np.allclose(np.array(mob.edge, dtype=float), edge):
                caption.shift(-edge * (mob.line_height() + 0.3))
                return

    def set_master_audio(self, process: Callable[[Sound], Sound] | None) -> None:
        """
        Puts the whole of the movie's audio through `process` before it is written, as the
        master bus of a mixer:

            self.set_master_audio(lambda mix: mix.normalize_loudness(-14).limit(-1))

        None takes it off again. Only the movie written hears it.
        """
        self.file_writer.master_audio = process

    async def _poll_window_events_async(self) -> None:
        if self.window is None:
            return
        poll_async = getattr(self.window, "poll_events_async", None)
        if poll_async is not None:
            await poll_async()
        else:
            self.window.poll_events()

    async def browser_interaction_loop(self) -> None:
        """Keep browser input and mobject updaters alive after playback."""
        if sys.platform != "emscripten":
            raise RuntimeError("browser_interaction_loop() is only available in Pyodide")
        from datacut.utils.browser_scheduler import next_animation_frame
        from js import window

        previous_time = await next_animation_frame()
        # MotionBlur eases out over several rendered frames after input stops.
        # Keep drawing briefly after the last browser event so that release
        # frames are presented even when the scene has no active updaters.
        postprocess_settle_until = 0.0
        postprocess_settle_seconds = 0.5

        while not self.is_window_closing():
            if self.window is None:
                break
            with self.performance.measure("pause"):
                current_time = await next_animation_frame()
            if self.is_window_closing() or self.window is None:
                break
            dt = max(0.0, current_time - previous_time)
            previous_time = current_time

            if self.window is None:
                break
            t_before_poll = self._browser_now()
            await self._poll_window_events_async()
            previous_time += max(0.0, self._browser_now() - t_before_poll)
            has_undrawn_event = self.window.has_undrawn_event()

            # Keep the live canvas advancing while browser recording is active.
            # Otherwise a static scene draws only in response to input events,
            # so the recorder gets no frames throughout an idle interactive period.
            recording_active = bool(
                getattr(window, "__manimCaptureWebGPUFrame", None)
            )

            # requestAnimationFrame is the browser clock. Update animated scenes
            # as usual, and also draw every browser frame while recording so the
            # capture callback receives a continuous video timeline.
            if self.live_scene_moves() or recording_active or self.timeline.playing:
                await self.update_frame_async(dt=dt, force_draw=True)
                if (
                    self._interactive_sound_events
                    and not self.paused
                    and not self.timeline.browsing
                ):
                    browser_audio.sync(
                        self.time, self._interactive_sound_events, self._browser_sound_clips
                    )
            elif has_undrawn_event:
                postprocess_settle_until = (
                    current_time + postprocess_settle_seconds
                )
                await self.update_frame_async(force_draw=True)
            elif current_time < postprocess_settle_until:
                # Motion blur's temporal strength decays during these frames.
                await self.update_frame_async(dt=dt, force_draw=True)

    # Helpers for interactive development

    def get_state(
        self,
        ignore: list[Mobject] | None = None,
        previous: SceneState | None = None,
    ) -> SceneState:
        return SceneState(self, ignore=ignore, previous=previous)

    @affects_mobject_list
    def restore_state(self, scene_state: SceneState):
        scene_state.restore_scene(self)

    def save_state(self) -> None:
        state = self.get_state()
        if self.undo_stack and state.mobjects_match(self.undo_stack[-1]):
            return
        self.redo_stack = []
        self.undo_stack.append(state)
        if len(self.undo_stack) > self.max_num_saved_states:
            self.undo_stack.pop(0)

    def undo(self):
        if self.undo_stack:
            self.redo_stack.append(self.get_state())
            self.restore_state(self.undo_stack.pop())

    def redo(self):
        if self.redo_stack:
            self.undo_stack.append(self.get_state())
            self.restore_state(self.redo_stack.pop())

    @contextmanager
    def temp_skip(self):
        prev_status = self.skip_animations
        self.skip_animations = True
        try:
            yield
        finally:
            if not prev_status:
                self.stop_skipping()

    @contextmanager
    def temp_progress_bar(self):
        prev_progress = self.show_animation_progress
        self.show_animation_progress = True
        try:
            yield
        finally:
            self.show_animation_progress = prev_progress

    @contextmanager
    def temp_record(self):
        with self.camera.at_output_resolution():
            self.file_writer.begin_insert()
            try:
                yield
            finally:
                self.file_writer.end_insert()

    def temp_config_change(self, skip=False, record=False, progress_bar=False):
        stack = ExitStack()
        if skip:
            stack.enter_context(self.temp_skip())
        if record:
            stack.enter_context(self.temp_record())
        if progress_bar:
            stack.enter_context(self.temp_progress_bar())
        return stack

    def is_window_closing(self):
        if self.window is None:
            return False
        if getattr(self, "_is_torn_down", False) or getattr(self, "_stop_requested", False):
            return True
        return self.window.is_closing or self.quit_interaction

    # Event handling
    def set_floor_plane(self, plane: str = "xy"):
        if plane == "xy":
            self.frame.set_euler_axes("zxz")
        elif plane == "xz":
            self.frame.set_euler_axes("zxy")
        else:
            raise Exception("Only `xz` and `xy` are valid floor planes")

    def on_mouse_motion(
        self,
        point: Vect3,
        d_point: Vect3
    ) -> None:
        if sys.platform == "emscripten":
            return self.on_mouse_motion_async(point, d_point)
        if self.window is None:
            return
        self.mouse_point.move_to(point)

        event_data = {"point": point, "d_point": d_point, **mouse_event_data(self.frame, point)}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MouseMotionEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

        frame = self.camera.frame
        # Handle perspective changes
        if self.window.is_key_pressed(ord(manim_config.key_bindings.pan_3d)):
            ff_d_point = frame.to_fixed_frame_point(d_point, relative=True)
            ff_d_point *= self.pan_sensitivity
            frame.increment_theta(-ff_d_point[0])
            frame.increment_phi(ff_d_point[1])
        # Handle frame movements
        elif self.window.is_key_pressed(ord(manim_config.key_bindings.pan)):
            frame.shift(-d_point)


    async def on_mouse_motion_async(
        self,
        point: Vect3,
        d_point: Vect3
    ) -> None:
        if self.window is None:
            return
        self.mouse_point.move_to(point)

        event_data = {"point": point, "d_point": d_point, **mouse_event_data(self.frame, point)}
        propagate_event = await EVENT_DISPATCHER.dispatch_async(EventType.MouseMotionEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

        frame = self.camera.frame
        # Handle perspective changes
        if self.window.is_key_pressed(ord(manim_config.key_bindings.pan_3d)):
            ff_d_point = frame.to_fixed_frame_point(d_point, relative=True)
            ff_d_point *= self.pan_sensitivity
            frame.increment_theta(-ff_d_point[0])
            frame.increment_phi(ff_d_point[1])
        # Handle frame movements
        elif self.window.is_key_pressed(ord(manim_config.key_bindings.pan)):
            frame.shift(-d_point)

    def on_mouse_drag(
        self,
        point: Vect3,
        d_point: Vect3,
        buttons: int,
        modifiers: int
    ) -> None:
        if sys.platform == "emscripten":
            return self.on_mouse_drag_async(point, d_point, buttons, modifiers)
        self.mouse_drag_point.move_to(point)
        if self.drag_to_pan:
            self.frame.shift(-d_point)

        event_data = {"point": point, "d_point": d_point, "buttons": buttons, "modifiers": modifiers, **mouse_event_data(self.frame, point)}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MouseDragEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return


    async def on_mouse_drag_async(
        self,
        point: Vect3,
        d_point: Vect3,
        buttons: int,
        modifiers: int
    ) -> None:
        self.mouse_drag_point.move_to(point)
        if self.drag_to_pan:
            self.frame.shift(-d_point)

        event_data = {"point": point, "d_point": d_point, "buttons": buttons, "modifiers": modifiers, **mouse_event_data(self.frame, point)}
        propagate_event = await EVENT_DISPATCHER.dispatch_async(EventType.MouseDragEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return


    def on_mouse_press(
        self,
        point: Vect3,
        button: int,
        mods: int
    ) -> None:
        if sys.platform == "emscripten":
            return self.on_mouse_press_async(point, button, mods)
        self.mouse_drag_point.move_to(point)
        event_data = {"point": point, "button": button, "mods": mods, **mouse_event_data(self.frame, point)}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MousePressEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return


    async def on_mouse_press_async(
        self,
        point: Vect3,
        button: int,
        mods: int
    ) -> None:
        self.mouse_drag_point.move_to(point)
        event_data = {"point": point, "button": button, "mods": mods, **mouse_event_data(self.frame, point)}
        propagate_event = await EVENT_DISPATCHER.dispatch_async(EventType.MousePressEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return


    def on_mouse_release(
        self,
        point: Vect3,
        button: int,
        mods: int
    ) -> None:
        if sys.platform == "emscripten":
            return self.on_mouse_release_async(point, button, mods)
        event_data = {"point": point, "button": button, "mods": mods, **mouse_event_data(self.frame, point)}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MouseReleaseEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return


    async def on_mouse_release_async(
        self,
        point: Vect3,
        button: int,
        mods: int
    ) -> None:
        event_data = {"point": point, "button": button, "mods": mods, **mouse_event_data(self.frame, point)}
        propagate_event = await EVENT_DISPATCHER.dispatch_async(EventType.MouseReleaseEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return


    def on_mouse_scroll(
        self,
        point: Vect3,
        offset: Vect3,
        x_pixel_offset: float,
        y_pixel_offset: float
    ) -> None:
        if sys.platform == "emscripten":
            return self.on_mouse_scroll_async(point, offset, x_pixel_offset, y_pixel_offset)
        event_data = {"point": point, "offset": offset, **mouse_event_data(self.frame, point)}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.MouseScrollEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

        rel_offset = -y_pixel_offset / self.camera.get_pixel_height()
        if self.invert_zoom_scroll:
            rel_offset *= -1
        self.frame.scale(
            1 - self.scroll_sensitivity * rel_offset,
            about_point=point
        )


    async def on_mouse_scroll_async(
        self,
        point: Vect3,
        offset: Vect3,
        x_pixel_offset: float,
        y_pixel_offset: float
    ) -> None:
        event_data = {"point": point, "offset": offset, **mouse_event_data(self.frame, point)}
        propagate_event = await EVENT_DISPATCHER.dispatch_async(EventType.MouseScrollEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

        rel_offset = -y_pixel_offset / self.camera.get_pixel_height()
        if self.invert_zoom_scroll:
            rel_offset *= -1
        self.frame.scale(
            1 - self.scroll_sensitivity * rel_offset,
            about_point=point
        )


    def on_key_release(
        self,
        symbol: int,
        modifiers: int
    ) -> None:
        if sys.platform == "emscripten":
            return self.on_key_release_async(symbol, modifiers)
        event_data = {"symbol": symbol, "modifiers": modifiers}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.KeyReleaseEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return


    async def on_key_release_async(
        self,
        symbol: int,
        modifiers: int
    ) -> None:
        event_data = {"symbol": symbol, "modifiers": modifiers}
        propagate_event = await EVENT_DISPATCHER.dispatch_async(EventType.KeyReleaseEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return


    def on_key_press(
        self,
        symbol: int,
        modifiers: int
    ) -> None:
        if sys.platform == "emscripten":
            return self.on_key_press_async(symbol, modifiers)
        try:
            char = chr(symbol)
        except OverflowError:
            log.warning("The value of the pressed key is too large.")
            return

        event_data = {"symbol": symbol, "modifiers": modifiers}
        propagate_event = EVENT_DISPATCHER.dispatch(EventType.KeyPressEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

        if char == manim_config.key_bindings.reset:
            self.play(self.camera.frame.animate.to_default_state(), register=False)
        elif char == "z" and (modifiers & Mods.CTRL_OR_CMD) and (modifiers & Mods.SHIFT):
            self.redo()
        elif char == "z" and (modifiers & Mods.CTRL_OR_CMD):
            self.undo()
        elif char == "g" and (modifiers & Mods.SHIFT):
            self.toggle_safe_zones()
        # command + q
        elif char == manim_config.key_bindings.quit and (modifiers & Mods.CTRL_OR_CMD):
            self.quit_interaction = True
        # Space or right arrow
        elif char == " " or symbol == Keys.RIGHT:
            self.hold_on_wait = False


    async def on_key_press_async(
        self,
        symbol: int,
        modifiers: int
    ) -> None:
        try:
            char = chr(symbol)
        except OverflowError:
            log.warning("The value of the pressed key is too large.")
            return

        event_data = {"symbol": symbol, "modifiers": modifiers}
        propagate_event = await EVENT_DISPATCHER.dispatch_async(EventType.KeyPressEvent, **event_data)
        if propagate_event is not None and propagate_event is False:
            return

        if char == manim_config.key_bindings.reset:
            await self.play_async(
                self.camera.frame.animate.to_default_state(),
                register=False,
            )
        elif char == "z" and (modifiers & Mods.CTRL_OR_CMD) and (modifiers & Mods.SHIFT):
            self.redo()
        elif char == "z" and (modifiers & Mods.CTRL_OR_CMD):
            self.undo()
        elif char == "g" and (modifiers & Mods.SHIFT):
            self.toggle_safe_zones()
        # command + q
        elif char == manim_config.key_bindings.quit and (modifiers & Mods.CTRL_OR_CMD):
            self.quit_interaction = True
        # Space or right arrow
        elif char == " " or symbol == Keys.RIGHT:
            self.hold_on_wait = False


    def on_resize(self, width: int, height: int) -> None:
        if sys.platform == "emscripten":
            return self.on_resize_async(width, height)
        pass


    async def on_resize_async(self, width: int, height: int) -> None:
        pass


    def on_show(self) -> None:
        pass

    def on_hide(self) -> None:
        pass

    def on_close(self) -> None:
        if sys.platform == "emscripten":
            return self.on_close_async()
        pass


    async def on_close_async(self) -> None:
        pass


    def focus(self) -> None:
        """
        Puts focus on the DataCut window.
        """
        if not self.window:
            return
        self.window.focus()

    def set_shadow_map_size(self, size: int) -> Scene:
        """Sharper shadows over a big scene, see Camera.set_shadow_map_size"""
        self.camera.set_shadow_map_size(size)
        return self

    def set_environment(self, image=None, intensity: float = 1.0, rotation: float = 0.0) -> Scene:
        """
        Surroundings for Mesh3D to reflect and be lit by from all round, as an
        equirectangular image, the sky at the top and the ground at the bottom, see
        mobject.materials: a file, a PIL image or an array, or gradient_environment(...).
        Shiny and metallic meshes mirror it, blurred as they are rough; every mesh takes some
        of its light. None takes it away.

            self.set_environment("studio.hdr.png", intensity=1.2)
            self.set_environment(gradient_environment(zenith="#334466", ground="#221811"))
        """
        self.camera.set_environment(image, intensity, rotation)
        return self

    def set_background_color(self, background_color, background_opacity=1) -> None:
        self.camera.background_rgba = list(color_to_rgba(
            background_color, background_opacity
        ))

    # Full-frame post-processing effects (delegated to self.camera)
    def add_vfx(self, *effects) -> Scene:
        self.camera.add_vfx(*effects)
        return self

    def remove_vfx(self, effect_type_or_name=None) -> Scene:
        self.camera.remove_vfx(effect_type_or_name)
        return self

    def clear_vfx(self) -> Scene:
        self.camera.clear_vfx()
        return self

    def has_vfx(self) -> bool:
        return self.camera.has_vfx()

    def get_vfx_list(self) -> list:
        return self.camera.get_vfx_list()

    add_post_process = add_vfx
    remove_post_process = remove_vfx
    clear_post_process = clear_vfx
    has_post_process = has_vfx
    get_post_process_list = get_vfx_list

    def set_mask(
        self,
        mask: Mobject,
        invert: bool = False,
        use_luminance: bool = False,
        mode: str = "intersect",
    ) -> Scene:
        self.camera.set_mask(mask, invert=invert, use_luminance=use_luminance, mode=mode)
        return self

    def add_mask(
        self,
        mask: Mobject,
        invert: bool = False,
        use_luminance: bool = False,
        mode: str = "intersect",
    ) -> Scene:
        self.camera.add_mask(mask, invert=invert, use_luminance=use_luminance, mode=mode)
        return self

    def remove_mask(self, mask: Mobject | None = None) -> Scene:
        self.camera.remove_mask(mask)
        return self

    def set_gaussian_blur(self, radius: float = 12.0, downscale: float = 1.0) -> Scene:
        self.camera.set_gaussian_blur(radius=radius, downscale=downscale)
        return self

    def set_grain(self, intensity: float = 0.08, speed: float = 24.0, colored: bool = False) -> Scene:
        self.camera.set_grain(intensity=intensity, speed=speed, colored=colored)
        return self

    def set_vignette(
        self,
        radius: float = 0.5,
        softness: float = 0.45,
        intensity: float = 0.7,
        center=(0.5, 0.5),
        color=None,
        keep_circular: bool = True,
    ) -> Scene:
        self.camera.set_vignette(
            radius=radius, softness=softness, intensity=intensity,
            center=center, color=color, keep_circular=keep_circular,
        )
        return self

    def set_drop_shadow(
        self,
        offset=(6.0, -6.0),
        radius: float = 12.0,
        opacity: float = 0.75,
        color=None,
        shadow_only: bool = False,
    ) -> Scene:
        self.camera.set_drop_shadow(
            offset=offset, radius=radius, opacity=opacity,
            color=color, shadow_only=shadow_only,
        )
        return self

    def set_liquid_glass(self, **kwargs) -> Scene:
        self.camera.set_liquid_glass(**kwargs)
        return self

    def set_glow(
        self,
        radius: float = 30.0,
        intensity: float = 1.5,
        threshold: float = 0.0,
        softness: float = 0.5,
        color=None,
    ) -> Scene:
        self.camera.set_glow(
            radius=radius, intensity=intensity, threshold=threshold,
            softness=softness, color=color,
        )
        return self

    def set_glitch(
        self,
        intensity: float = 0.6,
        speed: float = 8.0,
        slice_height: float = 16.0,
    ) -> Scene:
        self.camera.set_glitch(intensity=intensity, speed=speed, slice_height=slice_height)
        return self

    def set_chromatic_aberration(self, offset: float = 0.02) -> Scene:
        self.camera.set_chromatic_aberration(offset=offset)
        return self

    def set_motion_blur(
        self,
        direction=None,
        strength: float = 1.0,
        auto_direction: bool | None = None,
        max_blur: float = 0.25,
    ) -> Scene:
        self.camera.set_motion_blur(
            direction=direction, strength=strength,
            auto_direction=auto_direction, max_blur=max_blur,
        )
        return self

    def set_zoom_blur(
        self,
        strength: float = 1.0,
        center=None,
        uv_center=None,
        decay: float = 0.98,
        mode: str = "auto",
        auto_scale: bool = True,
        max_blur: float = 0.45,
    ) -> Scene:
        self.camera.set_zoom_blur(
            strength=strength, center=center, uv_center=uv_center,
            decay=decay, mode=mode, auto_scale=auto_scale, max_blur=max_blur,
        )
        return self

    def set_custom_vfx(self, fragment_wgsl: str, uniforms=None, **kwargs) -> Scene:
        self.camera.set_custom_vfx(fragment_wgsl, uniforms=uniforms, **kwargs)
        return self


# The kinds of attribute SceneState compares and puts back beside a mobject's arrays
SIMPLE_ATTRIBUTE_TYPES = (bool, int, float, complex, str, tuple, np.ndarray, np.generic)
# Not state but what is worked out from it and kept, which putting back would leave out of step
# with what it was worked out from. Private attributes are left alone for the same reason.
DERIVED_ATTRIBUTES = {"view_matrix", "id4x4", "opaque", "opaque_version", "skip_box_interpolation"}


class SceneState():
    def __init__(
        self,
        scene: Scene,
        ignore: list[Mobject] | None = None,
        previous: SceneState | None = None,
    ):
        self.time = scene.time
        self.num_plays = scene.num_plays
        self.mobjects_to_copies = OrderedDict.fromkeys(scene.mobjects)
        if ignore:
            for mob in ignore:
                self.mobjects_to_copies.pop(mob, None)
        # Which submobjects each part of a mobject had, the objects themselves: a mobject
        # that later swaps its children for new ones (a chart redrawn with new data) gets
        # these back when the state is restored, since animations under way then hold
        # those objects, not the ones that replaced them
        self.structures = {
            mob: [(sm, list(sm.submobjects)) for sm in mob.get_family()]
            for mob in self.mobjects_to_copies
        }

        # A mobject unchanged since the previous state, the last undo unless another is
        # given, shares its copy rather than being copied again
        if previous is None and scene.undo_stack:
            previous = scene.undo_stack[-1]
        last_m2c = previous.mobjects_to_copies if previous is not None else dict()
        for mob in self.mobjects_to_copies:
            # If it hasn't changed since the last state, just point to the
            # same copy as before
            if mob in last_m2c:
                prev_copy = last_m2c[mob]
                if self.unchanged(mob, prev_copy):
                    self.mobjects_to_copies[mob] = prev_copy
                    continue
                shared = self._copy_sharing_data(mob, prev_copy)
                if shared is not None:
                    self.mobjects_to_copies[mob] = shared
                    continue
            mob_copy = mob.copy()
            self._tag_copy(mob, mob_copy)
            self.mobjects_to_copies[mob] = mob_copy

    def __eq__(self, state: SceneState):
        return all((
            self.time == state.time,
            self.num_plays == state.num_plays,
            self.mobjects_to_copies == state.mobjects_to_copies
        ))

    def mobjects_match(self, state: SceneState):
        return self.mobjects_to_copies == state.mobjects_to_copies

    def n_changes(self, state: SceneState):
        m2c = state.mobjects_to_copies
        return sum(
            1 - int(mob in m2c and mob.looks_identical(m2c[mob]))
            for mob in self.mobjects_to_copies
        )

    def restore_scene(self, scene: Scene):
        scene.time = self.time
        scene.num_plays = self.num_plays
        for mob in self.mobjects_to_copies:
            self._restore_structure(mob)
        scene.mobjects = [
            self.restore_mobject(mob, mob_copy)
            for mob, mob_copy in self.mobjects_to_copies.items()
        ]
        # What keeps a clock outside its arrays, the scene a VideoMobject plays, goes to
        # where the state has it
        for mob in scene.mobjects:
            for sm in mob.get_family():
                hook = getattr(sm, "_on_state_restored", None)
                if hook is not None:
                    hook()

    def _restore_structure(self, mob: Mobject) -> None:
        """mob's family made of the very objects it was made of in this state, again"""
        structure = getattr(self, "structures", {}).get(mob)
        if not structure:
            return
        for sm, submobjects in structure:
            current = sm.submobjects
            if len(current) != len(submobjects) or any(a is not b for a, b in zip(current, submobjects)):
                sm.set_submobjects(list(submobjects))

    @staticmethod
    def _simple_attributes(mob: Mobject) -> dict:
        """
        What a mobject holds of its own beside its arrays, and which become leaves alone: a
        light's intensity, a decimal number's number, a mesh's time, a tracker's value
        """
        return {
            key: value for key, value in mob.__dict__.items()
            if isinstance(value, SIMPLE_ATTRIBUTE_TYPES)
            and not key.startswith("_") and key not in DERIVED_ATTRIBUTES
        }

    @staticmethod
    def _tag_copy(mob: Mobject, mob_copy: Mobject) -> None:
        for sm, sm_copy in zip(mob.get_family(), mob_copy.get_family()):
            sm_copy._state_data_ver = (id(sm.data), sm.data.version)
            sm_copy._state_unif_ver = (id(sm.uniforms), sm.uniforms.version)
            sm_copy._state_built_key = getattr(sm, "_built_key", None)

    @staticmethod
    def _shareable_textures(mob: Mobject) -> bool:
        return all(src.copy() is src for src in mob.textures.values())

    @classmethod
    def _copy_sharing_data(cls, mob: Mobject, prev_copy: Mobject) -> Mobject | None:
        """
        Fast snapshot copy when a mobject's family structure is unchanged since `prev_copy`:
        each submobject whose vertex `data` has not changed (e.g. a heavy Mesh3D moved via
        `set_transform`) shares immutable `data`, `source`, and `textures`, while only
        submobjects whose points actually changed copy their `data`.
        """
        fam1 = mob.get_family()
        fam_prev = prev_copy.get_family()
        if len(fam1) != len(fam_prev):
            return None
        sentinel = object()
        for m1, mp in zip(fam1, fam_prev):
            if (
                type(m1) is not type(mp)
                or bool(getattr(m1, "_vfx_effects", None))
                or bool(getattr(mp, "_vfx_effects", None))
                or not cls._shareable_textures(m1)
                or getattr(m1, "_built_key", None) != getattr(mp, "_state_built_key", sentinel)
            ):
                return None

        clones = []
        for m1, mp in zip(fam1, fam_prev):
            c = copy.copy(m1)
            c.parents = []
            c.target = None
            c.saved_state = None
            same_data = (id(m1.data), m1.data.version) == getattr(mp, "_state_data_ver", None)
            c.data = mp.data if same_data else m1.data.copy()
            if not same_data and hasattr(m1, "source"):
                c.source = m1.source.copy()
            c.uniforms = m1.uniforms.copy()
            c.bounding_box = m1.bounding_box.copy()
            c.textures = mp.textures
            c.updaters = list(m1.updaters)
            for key, val in cls._simple_attributes(m1).items():
                if isinstance(val, np.ndarray):
                    setattr(c, key, val.copy())
            if hasattr(m1, "_transform") and m1._transform is not None:
                c._transform = m1._transform.copy()
            c._state_data_ver = (id(m1.data), m1.data.version)
            c._state_unif_ver = (id(m1.uniforms), m1.uniforms.version)
            c._state_built_key = getattr(m1, "_built_key", None)
            clones.append(c)

        id_to_clone = {id(m1): c for m1, c in zip(fam1, clones)}
        for m1, c in zip(fam1, clones):
            c.submobjects = [id_to_clone[id(sm)] for sm in m1.submobjects]
            for sm in c.submobjects:
                sm.parents = [c]
            c.family = [id_to_clone[id(sm)] for sm in m1.get_family()]
            for attr, val in m1.__dict__.items():
                if isinstance(val, Mobject) and val is not m1:
                    mapped = id_to_clone.get(id(val))
                    if mapped is not None:
                        setattr(c, attr, mapped)
            for vfx_attr in ("_vfx_group", "_vfx_local"):
                if hasattr(m1, vfx_attr):
                    val = getattr(m1, vfx_attr)
                    setattr(c, vfx_attr, id_to_clone.get(id(val), val))
        return clones[0]

    @classmethod
    def unchanged(cls, mob: Mobject, mob_copy: Mobject) -> bool:
        """Whether mob is still exactly as mob_copy has it"""
        fam1 = mob.get_family()
        fam2 = mob_copy.get_family()
        if len(fam1) != len(fam2):
            return False
        for m1, m2 in zip(fam1, fam2):
            if (
                type(m1) is not type(m2)
                or len(m1.updaters) != len(m2.updaters)
                or m1.updating_suspended != m2.updating_suspended
            ):
                return False
            if (id(m1.data), m1.data.version) != getattr(m2, "_state_data_ver", None):
                if m1.data.array.dtype != m2.data.array.dtype or not np.array_equal(m1.data.array, m2.data.array):
                    return False
            if (id(m1.uniforms), m1.uniforms.version) != getattr(m2, "_state_unif_ver", None):
                if m1.uniforms.array.dtype != m2.uniforms.array.dtype or not np.array_equal(m1.uniforms.array, m2.uniforms.array):
                    return False
            attrs1 = cls._simple_attributes(m1)
            attrs2 = cls._simple_attributes(m2)
            if attrs1.keys() != attrs2.keys():
                return False
            for key, v1 in attrs1.items():
                v2 = attrs2[key]
                if isinstance(v1, np.ndarray) or isinstance(v2, np.ndarray):
                    if not (isinstance(v1, np.ndarray) and isinstance(v2, np.ndarray)):
                        return False
                    if v1.shape != v2.shape or not np.array_equal(v1, v2):
                        return False
                elif type(v1) is not type(v2) or not bool(v1 == v2):
                    return False
        return True

    @classmethod
    def restore_mobject(cls, mob: Mobject, mob_copy: Mobject) -> Mobject:
        """Puts mob back as mob_copy has it, exactly"""
        if cls.unchanged(mob, mob_copy):
            return mob
        fam1 = mob.get_family()
        fam2 = mob_copy.get_family()
        sentinel = object()
        if len(fam1) == len(fam2) and all(
            type(m1) is type(m2)
            and not bool(getattr(m1, "_vfx_effects", None))
            and not bool(getattr(m2, "_vfx_effects", None))
            and cls._shareable_textures(m2)
            and getattr(m1, "_built_key", None) == getattr(m2, "_state_built_key", sentinel)
            for m1, m2 in zip(fam1, fam2)
        ):
            for sm, sm_copy in zip(fam1, fam2):
                if (id(sm.data), sm.data.version) != getattr(sm_copy, "_state_data_ver", None):
                    if (
                        len(sm.data) != len(sm_copy.data)
                        or sm.data.dtype != sm_copy.data.dtype
                        or not np.array_equal(sm.data.array, sm_copy.data.array)
                    ):
                        sm.set_data(sm_copy.data)
                        sm.data[:] = sm_copy.data.array
                    sm_copy._state_data_ver = (id(sm.data), sm.data.version)
                if (id(sm.uniforms), sm.uniforms.version) != getattr(sm_copy, "_state_unif_ver", None):
                    sm.set_uniforms(sm_copy.uniforms)
                    sm_copy._state_unif_ver = (id(sm.uniforms), sm.uniforms.version)
                sm.bounding_box[:] = sm_copy.bounding_box
                sm._needs_new_bounding_box = sm_copy._needs_new_bounding_box
                sm.pointlike_uniform_keys = sm_copy.pointlike_uniform_keys
                sm.shader_file = sm_copy.shader_file
                sm.texture_filter = sm_copy.texture_filter
                sm.depth_test = sm_copy.depth_test
                sm.updating_suspended = sm_copy.updating_suspended
                sm.updaters = list(sm_copy.updaters)
                for key, value in cls._simple_attributes(sm_copy).items():
                    setattr(sm, key, value.copy() if isinstance(value, np.ndarray) else value)
                if hasattr(sm_copy, "_transform"):
                    sm._transform = None if sm_copy._transform is None else sm_copy._transform.copy()
            return mob

        mob.become(mob_copy, match_updaters=True)
        for sm, sm_copy in zip(mob.get_family(), mob_copy.get_family()):
            for key, value in cls._simple_attributes(sm_copy).items():
                setattr(sm, key, value.copy() if isinstance(value, np.ndarray) else value)
            # Whether updaters were held off, as an animation under way holds off those of
            # what it moves, which become leaves as it was
            sm.updating_suspended = sm_copy.updating_suspended
            # Exactly the data kept, what become works out again from the points included:
            # a partly drawn path's subpath ranges are blended rather than found from its
            # points, see VMobject.set_subpath_range
            if len(sm.data) == len(sm_copy.data) and sm.data.dtype == sm_copy.data.dtype:
                if not np.array_equal(sm.data.array, sm_copy.data.array):
                    sm.data[:] = sm_copy.data.array
        cls._tag_copy(mob, mob_copy)
        return mob


class EndScene(Exception):
    pass


class ReloadScene(Exception):
    """
    The scene's file was saved: the scene is to be made again from it in the same window,
    carrying on from resume_time, and at resume_view in its past if that was being looked at,
    see Scene.check_hot_reload and datacut.__main__.run_scenes
    """

    def __init__(self, scene: Scene, resume_time: float | None = None, resume_view: float | None = None):
        super().__init__("reload")
        self.scene = scene
        self.resume_time = resume_time
        self.resume_view = resume_view


class ThreeDScene(Scene):
    samples = 4
    default_frame_orientation = (-30, 70)
    always_depth_test = True

    def add(self, *mobjects: Mobject, set_depth_test: bool = True, perp_stroke: bool = True, at: float | None = None):
        if at is not None and float(at) > self.get_time():
            self.schedule(
                float(at),
                lambda: self.add(*mobjects, set_depth_test=set_depth_test, perp_stroke=perp_stroke),
            )
            return self
        for mob in mobjects:
            # Asked of each member of the family in turn, rather than of what holds them.
            # A group has a say of its own on being fixed in frame, which is nothing to do
            # with what it holds, and animations wrap what they are given in a fresh one,
            # so text fixed in frame would otherwise find itself depth tested for the
            # length of a FadeTransform, and vanish behind whatever it was written over.
            if set_depth_test and self.always_depth_test:
                for sm in mob.get_family():
                    if not sm.is_fixed_in_frame():
                        sm.apply_depth_test(recurse=False)
            if isinstance(mob, VMobject) and mob.has_stroke() and perp_stroke:
                mob.set_flat_stroke(False)
        super().add(*mobjects)