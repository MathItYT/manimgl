"""
What is done to a scene in its window, recorded on the scene's clock and played back from then on:
in the window again, in the timeline's past, and in the movie written with -w.

    Shift + R        start recording, or stop and keep what was recorded
    Shift + O        turn what was recorded into code: smooth camera and mobject paths, copied
                     to the clipboard, see recording_to_code
    Shift + M        in a window, play back what was recorded or not, the scene being looked at
                     as its code alone has it; a movie written always plays it back

    class MyScene(Scene):
        play_recordings_in_window = False      # or scene.play_recordings_in_window in a config

Recorded is the camera, turned, panned and zoomed, and where things are dragged to, as keyframes:
the camera's frame in full, its points, orientation and field of view, and the center of each
mobject moved. Played back, each is put between its keyframes, the camera's orientation turned
the shortest way. What only input did is recorded, not what the scene's animations and updaters
do meanwhile, which is told apart by what changed while an input event was being handled, see
Window._dispatch_scene_event.

Recording is done while the scene's clock goes on: a wait, a presenter's pause, or the end of the
scene, where the clock goes on for as long as the window is open; the scene's movie then runs on
to the end of what was recorded. A recording over part of an earlier one takes its place for that
stretch. Kept beside the scene's file, as <file>.<Scene>.recording.json, which deleting forgets;
in the browser, for as long as the page is open.

A mobject is known again, the next time the scene is made, by where it stands among the scene's
mobjects and in its family, so a recording is for the scene as its code had it.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from manimlib.logger import log
from manimlib.scene.scene_task import SceneTask

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.mobject.mobject import Mobject
    from manimlib.scene.scene import Scene

FRAME = "frame"
# Recordings in the browser, which has no scene file to keep them beside, by scene's name
_BROWSER_RECORDINGS: dict[str, dict] = {}


def _slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + alpha * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(dot)
    return (np.sin((1 - alpha) * theta) * q0 + np.sin(alpha * theta) * q1) / np.sin(theta)


def frame_state(frame) -> list[float]:
    """The camera's frame as numbers: its five points, its orientation, its field of view"""
    return [
        *np.asarray(frame.get_points(), dtype=float).flatten().tolist(),
        *np.asarray(frame.uniforms["orientation"], dtype=float).tolist(),
        float(frame.uniforms["fovy"]),
    ]


def set_frame_state(frame, values) -> None:
    from scipy.spatial.transform import Rotation
    values = np.asarray(values, dtype=float)
    frame.set_points(values[:15].reshape(5, 3))
    frame.set_orientation(Rotation.from_quat(values[15:19]))
    frame.uniforms["fovy"] = values[19]


def interpolate_state(kind: str, a, b, alpha: float) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    result = a + alpha * (b - a)
    if kind == FRAME:
        result[15:19] = _slerp(a[15:19], b[15:19], alpha)
    return result


class Recording(object):
    """Keyframes for each thing recorded: a list of (time, values) by key, see target_key"""

    def __init__(self, tracks: dict[str, list] | None = None):
        self.tracks: dict[str, list[tuple[float, list[float]]]] = tracks or {}

    def __bool__(self) -> bool:
        return any(self.tracks.values())

    @property
    def start(self) -> float:
        return min((keys[0][0] for keys in self.tracks.values() if keys), default=0.0)

    @property
    def end(self) -> float:
        return max((keys[-1][0] for keys in self.tracks.values() if keys), default=0.0)

    def add(self, key: str, t: float, values) -> None:
        keys = self.tracks.setdefault(key, [])
        values = [float(v) for v in np.asarray(values, dtype=float).flatten()]
        if keys and abs(keys[-1][0] - t) < 1e-9:
            keys[-1] = (t, values)
        else:
            keys.append((float(t), values))

    def merged_over(self, older: Recording) -> Recording:
        """This, in place of whatever `older` had for the same things while this was recorded"""
        tracks = {key: list(keys) for key, keys in older.tracks.items()}
        for key, keys in self.tracks.items():
            if not keys:
                continue
            t0, t1 = keys[0][0], keys[-1][0]
            kept = [k for k in tracks.get(key, []) if k[0] < t0 - 1e-9 or k[0] > t1 + 1e-9]
            tracks[key] = sorted(kept + list(keys), key=lambda k: k[0])
        return Recording(tracks)

    def to_json(self) -> dict:
        return {"version": 1, "tracks": {k: [[t, v] for t, v in keys] for k, keys in self.tracks.items()}}

    @classmethod
    def from_json(cls, data: dict) -> Recording:
        return cls({
            key: [(float(t), list(v)) for t, v in keys]
            for key, keys in data.get("tracks", {}).items()
        })


def target_key(scene: Scene, mob: Mobject) -> str | None:
    """How a mobject is known again: where it stands among the scene's and in its family"""
    if mob is scene.frame:
        return FRAME
    for i, top in enumerate(scene.mobjects):
        family = top.get_family()
        for j, member in enumerate(family):
            if member is mob:
                return f"m:{i}:{j}:{type(mob).__name__}"
    return None


def resolve_key(scene: Scene, key: str):
    if key == FRAME:
        return scene.frame
    try:
        _, i, j, type_name = key.split(":", 3)
        member = scene.mobjects[int(i)].get_family()[int(j)]
    except (ValueError, IndexError):
        return None
    return member if type(member).__name__ == type_name else None


class RecordingTrack(SceneTask):
    """A recording played back on the scene's clock, see the module's docstring"""

    # Put where it should be at any moment, as the timeline does in going through the past,
    # see SceneTimeline._advance_frame
    replayable = True

    def __init__(self, scene: Scene, recording: Recording):
        super().__init__(scene, recording.start)
        self.recording = recording
        self.muted = False
        self._missing: set[str] = set()

    @property
    def end(self) -> float:
        return self.recording.end

    def pose(self, t: float) -> None:
        if self.muted:
            return
        for key, keys in self.recording.tracks.items():
            if not keys or t < keys[0][0] - 1e-9 or t > keys[-1][0] + 1e-9:
                continue
            target = resolve_key(self.scene, key)
            if target is None:
                if key not in self._missing:
                    self._missing.add(key)
                    log.warning(f"Recording: {key} is not in the scene as it was recorded")
                continue
            times = [k[0] for k in keys]
            n = int(np.searchsorted(times, t, side="right"))
            if n <= 0:
                values = keys[0][1]
            elif n >= len(keys):
                values = keys[-1][1]
            else:
                (t0, a), (t1, b) = keys[n - 1], keys[n]
                alpha = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
                values = interpolate_state(FRAME if key == FRAME else "point", a, b, alpha)
            if key == FRAME:
                set_frame_state(target, values)
            else:
                target.move_to(np.asarray(values, dtype=float))

    def advance(self, time: float) -> None:
        self.pose(time)
        if time >= self.end - 1e-9:
            self.done = True


class InteractionRecorder(object):
    """Records what input does to a scene, see the module's docstring"""

    def __init__(self, scene: Scene):
        self.scene = scene
        self.recording_now: Recording | None = None
        self.track: RecordingTrack | None = None
        # Whether what was recorded is played back. A movie being written always plays it, it
        # being part of the scene; a window as the scene says, see Scene.play_recordings_in_window
        self.playback: bool = True
        # Each family member's array versions as last seen, by id
        self._versions: dict[int, tuple] = {}

    @property
    def recording(self) -> bool:
        return self.recording_now is not None

    # Where recordings are kept

    def path(self) -> str | None:
        if sys.platform == "emscripten":
            return None
        from manimlib.config import manim_config
        file_name = getattr(manim_config.run, "file_name", None)
        if not file_name:
            return None
        stem = os.path.splitext(file_name)[0]
        return f"{stem}.{type(self.scene).__name__}.recording.json"

    def load(self) -> Recording:
        if sys.platform == "emscripten":
            data = _BROWSER_RECORDINGS.get(type(self.scene).__name__)
            return Recording.from_json(data) if data else Recording()
        path = self.path()
        if path is None or not os.path.exists(path):
            return Recording()
        try:
            with open(path, encoding="utf-8") as file:
                return Recording.from_json(json.load(file))
        except (OSError, ValueError) as error:
            log.warning(f"Recording: {path} could not be read ({error})")
            return Recording()

    def save(self, recording: Recording) -> None:
        if sys.platform == "emscripten":
            _BROWSER_RECORDINGS[type(self.scene).__name__] = recording.to_json()
            return
        path = self.path()
        if path is None:
            return
        with open(path, "w", encoding="utf-8") as file:
            json.dump(recording.to_json(), file)
        log.info(f"Recording kept in {path}")

    def install(self) -> None:
        """Plays back what was recorded before, from the scene's start"""
        scene = self.scene
        writing = getattr(scene.file_writer, "write_to_movie", False)
        if scene.window is not None and not writing:
            self.playback = bool(getattr(scene, "play_recordings_in_window", True))
        recording = self.load()
        if recording:
            self.track = RecordingTrack(scene, recording)
            self.track.muted = not self.playback
            scene.tasks.append(self.track)
            if not self.playback:
                log.info("Recording: not played back in the window (Shift + M to play it)")

    def set_playback(self, playback: bool) -> None:
        """Plays back what was recorded, or leaves the scene as its code alone has it"""
        self.playback = bool(playback)
        if self.track is not None and not self.recording:
            self.track.muted = not self.playback
        self.scene.timeline.forget_replayed()
        log.info("Recording: " + ("played back" if self.playback else "not played back"))

    def toggle_playback(self) -> None:
        self.set_playback(not self.playback)

    def extend_scene(self) -> float:
        """How much longer than its code the scene is to run, for all recorded to be played"""
        if self.track is None or self.recording or not self.playback:
            return 0.0
        return max(0.0, self.track.end - self.scene.time)

    # Recording

    def toggle(self) -> None:
        if self.recording:
            self.stop()
        else:
            self.start()

    def start(self) -> None:
        scene = self.scene
        if scene.timeline.browsing:
            log.warning("Recording: only now can be recorded; come back to now first (End)")
            return
        self.recording_now = Recording()
        if self.track is not None:
            # What was recorded before is not played over what is being recorded
            self.track.muted = True
        self._versions = self._all_versions()
        log.info(f"Recording from t = {scene.time:.2f}s (Shift + R to stop)")

    def stop(self) -> None:
        recording, self.recording_now = self.recording_now, None
        if recording is None:
            return
        scene = self.scene
        if not recording:
            log.info("Recording: nothing was done, nothing kept")
            if self.track is not None:
                self.track.muted = not self.playback
            return
        # Each thing holds still where it was left, to the end of the recording
        end = scene.time
        for key, keys in recording.tracks.items():
            if keys and keys[-1][0] < end:
                recording.add(key, end, keys[-1][1])
        merged = recording.merged_over(self.load())
        self.save(merged)
        if self.track is not None and self.track in scene.tasks:
            scene.tasks.remove(self.track)
        self.track = RecordingTrack(scene, merged)
        self.track.muted = not self.playback
        # Already done, live, for the stretch just recorded: played back from here on, and
        # in going back through the past
        self.track.done = scene.time >= self.track.end - 1e-9
        if not self.track.done:
            scene.tasks.append(self.track)
        scene.timeline.add_replayable(self.track)
        log.info(f"Recording stopped at t = {end:.2f}s")

    def _tops(self) -> list:
        """The scene's mobjects, and its camera's frame even when taken out of them"""
        tops = list(self.scene.mobjects)
        if self.scene.frame not in tops:
            tops.insert(0, self.scene.frame)
        return tops

    def _all_versions(self) -> dict[int, tuple]:
        versions = {}
        for top in self._tops():
            for member in top.get_family():
                versions[id(member)] = (member.data.version, member.uniforms.version)
        return versions

    def before_input(self) -> None:
        """
        Before an input event is handled: whatever changed since without input, through
        animations or updaters, is taken as it now is, so as not to be taken for input
        """
        if not self.recording:
            return
        self._versions = self._all_versions()

    def after_input(self) -> None:
        """After it: whatever it changed is a keyframe, now"""
        recording = self.recording_now
        if recording is None:
            return
        scene = self.scene
        t = scene.time
        frame = scene.frame
        for top in self._tops():
            for member in top.get_family():
                version = (member.data.version, member.uniforms.version)
                if self._versions.get(id(member)) == version:
                    continue
                self._versions[id(member)] = version
                if member is frame:
                    recording.add(FRAME, t, frame_state(frame))
                    continue
                if not member.has_points():
                    continue
                key = target_key(scene, member)
                if key is not None:
                    recording.add(key, t, member.get_center())

    def indicator(self) -> list:
        """A red dot in the corner while recording, drawn but never part of the scene"""
        if not self.recording or self.scene.window is None:
            return []
        if getattr(self, "_dot", None) is None:
            from manimlib.constants import FRAME_HEIGHT, FRAME_WIDTH
            from manimlib.mobject.geometry import Dot
            self._dot = Dot(radius=0.12, fill_color="#FF0033").set_stroke("#FFFFFF", width=2)
            self._dot.move_to([-FRAME_WIDTH / 2 + 0.4, FRAME_HEIGHT / 2 - 0.4, 0]).fix_in_frame()
        return [self._dot]


# Recordings as code

def _simplify(times: np.ndarray, values: np.ndarray, tolerance: float) -> list[int]:
    """
    Which keyframes to keep, Ramer, Douglas and Peucker's way: the fewest which leave every
    other within `tolerance` of the straight line between those either side of it
    """
    keep = {0, len(times) - 1}
    stack = [(0, len(times) - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        span = max(times[b] - times[a], 1e-9)
        worst, worst_i = 0.0, None
        for i in range(a + 1, b):
            s = (times[i] - times[a]) / span
            expected = values[a] + s * (values[b] - values[a])
            error = float(np.max(np.abs(values[i] - expected)))
            if error > worst:
                worst, worst_i = error, i
        if worst_i is not None and worst > tolerance:
            keep.add(worst_i)
            stack += [(a, worst_i), (worst_i, b)]
    return sorted(keep)


def _num(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".") if abs(x) >= 5e-4 else "0"


def recording_to_code(scene: Scene, recording: Recording, tolerance: float = 0.01) -> str:
    """
    A recording as code to put in a scene's construct: a CameraPath for the camera and a
    KeyframePath for each mobject moved, see manimlib.camera.cinematography, each with as few
    keyframes as stay within `tolerance` of what was recorded, and each scheduled for the
    moment it was recorded at, so that it may go anywhere in construct before then
    """
    from manimlib.camera.cinematography import quat_to_euler
    frame = scene.frame
    lines = []
    for key, keys in recording.tracks.items():
        if len(keys) < 2:
            continue
        times = np.array([k[0] for k in keys])
        start = times[0]
        values = np.array([k[1] for k in keys], dtype=float)
        if key == FRAME:
            points = values[:, :15].reshape(-1, 5, 3)
            centers = points[:, 0]
            heights = points[:, 4, 1] - points[:, 3, 1]
            eulers = np.array([quat_to_euler(frame, q) for q in values[:, 15:19]])
            # Unwound, so that a turn past 180 degrees is not taken for one back the other way
            eulers = np.degrees(np.unwrap(np.radians(eulers), axis=0))
            # A degree counted as much as a fiftieth of a unit
            shape = np.column_stack([centers, heights, eulers / 50])
            kept = _simplify(times, shape, tolerance)
            rows = [
                f"        ({_num(times[i] - start)}, ({', '.join(_num(c) for c in centers[i])}), "
                f"({', '.join(_num(e) for e in eulers[i])}), {_num(heights[i])}),"
                for i in kept
            ]
            lines += [
                f"# The camera, as recorded from {start:.2f}s to {times[-1]:.2f}s (Shift + R)",
                f"self.schedule({_num(start)}, lambda: self.play_background(CameraPath(self.frame, [",
                *rows,
                "])))",
                "",
            ]
        else:
            _, i, j, type_name = key.split(":", 3)
            kept = _simplify(times, values, tolerance)
            rows = [
                f"        ({_num(times[k] - start)}, ({', '.join(_num(c) for c in values[k])})),"
                for k in kept
            ]
            target = f"self.mobjects[{i}].get_family()[{j}]"
            lines += [
                f"# A {type_name} dragged, as recorded from {start:.2f}s to {times[-1]:.2f}s;",
                f"# {target} is where it stood then, which its own name reads better as",
                f"self.schedule({_num(start)}, lambda: self.play_background(KeyframePath({target}, [",
                *rows,
                "])))",
                "",
            ]
    return "\n".join(lines).rstrip() + "\n" if lines else ""


def _copy_to_clipboard(text: str) -> bool:
    if sys.platform == "emscripten":
        try:
            from js import navigator
            navigator.clipboard.writeText(text)
            return True
        except Exception:
            return False
    try:
        import pyperclip
        pyperclip.copy(text)
        return True
    except Exception:
        return False


def _export_code(self: InteractionRecorder) -> str | None:
    """
    What was recorded as code, copied to the clipboard and kept beside the scene's file, and
    the recording itself set aside, so that it is not played over the code once pasted.
    Shift + O, see the module's docstring
    """
    if self.recording:
        self.stop()
    recording = self.load()
    code = recording_to_code(self.scene, recording) if recording else ""
    if not code:
        log.info("Recording: nothing recorded to turn into code")
        return None
    copied = _copy_to_clipboard(code)
    path = self.path()
    if path is not None:
        code_path = path.replace(".recording.json", ".recording.py")
        with open(code_path, "w", encoding="utf-8") as file:
            file.write(code)
        # Kept, renamed, rather than lost, should the code not be pasted after all
        os.replace(path, path.replace(".recording.json", ".recording.converted.json"))
        where = f" and written to {code_path}"
    else:
        _BROWSER_RECORDINGS.pop(type(self.scene).__name__, None)
        where = ""
    if self.track is not None:
        self.track.muted = True
    log.info(
        "Recording turned into code, " + ("copied to the clipboard" if copied else "not copied")
        + where + "; paste it into construct, before the moment it was recorded at:\n" + code
    )
    return code


InteractionRecorder.export_code = _export_code
