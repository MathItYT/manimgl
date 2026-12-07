"""
The scene's timeline, see datacut/scene/timeline.py: snapshots of the scene's past, going to any
moment of it, frame for frame as it was played, playing it again with its sound, and the keys and
bar a window works it with. Scenes here have no window, so the timeline is turned on by hand.
"""
from __future__ import annotations

import numpy as np
import pytest

import datacut.scene.timeline as timeline_module
from datacut.animation.creation import ShowCreation
from datacut.animation.fading import FadeIn
from datacut.animation.transform import ApplyMethod
from datacut.constants import DOWN, RIGHT, UP
from datacut.event_keys import Keys, Mods
from datacut.mobject.geometry import Circle, Dot, Square
from datacut.scene.scene import Scene
from datacut.utils.rate_functions import linear

FPS = 10


def make_scene(skip: bool = False, enabled: bool = True) -> Scene:
    scene = Scene(
        window=None,
        camera_config={"resolution": (160, 90), "fps": FPS},
        file_writer_config={"write_to_movie": False, "quiet": True},
        show_animation_progress=False,
        skip_animations=skip,
    )
    scene.timeline.force_enabled = enabled
    return scene


@pytest.fixture(params=[False, True], ids=["frames", "skipping"])
def scene(request):
    return make_scene(request.param)


@pytest.fixture
def sounds(monkeypatch):
    """What the timeline would have played, as (file, offset), instead of playing it"""
    played = []

    class Process:
        def poll(self):
            return 0

    def fake_play_sound(sound_file, start_time=0.0):
        played.append((sound_file, round(start_time, 6)))
        return Process()

    monkeypatch.setattr(timeline_module, "play_sound", fake_play_sound)
    return played


def build(scene: Scene):
    """Three plays and a wait: a square drawn, a dot faded in, the square moved, a pause"""
    square = Square()
    dot = Dot()
    scene.play(ShowCreation(square))
    scene.play(FadeIn(dot))
    scene.play(ApplyMethod(square.shift, 2 * RIGHT), rate_func=linear)
    scene.wait(0.5)
    return square, dot


def record_frames(scene: Scene) -> dict[float, np.ndarray]:
    """Every frame the scene draws from here on, by when it was drawn"""
    frames = {}
    original = scene.emit_frame

    def emit_frame():
        frames[round(scene.time, 6)] = np.array(scene.get_image())
        original()

    scene.emit_frame = emit_frame
    return frames


# Checkpoints

def test_no_window_keeps_no_past():
    scene = make_scene(enabled=False)
    build(scene)
    assert len(scene.timeline) == 0 and scene.timeline.snapshots == []
    scene.timeline.step(-1)
    assert not scene.timeline.browsing


def test_a_checkpoint_at_the_start_of_each_play_and_wait(scene):
    build(scene)
    cps = scene.timeline.checkpoints
    assert [cp.index for cp in cps] == [0, 1, 2, 3]
    assert [cp.time for cp in cps] == pytest.approx([0, 1, 2, 3], abs=1e-6)
    assert cps[0].label.startswith("ShowCreation")
    assert cps[3].label == "Wait(0.5)"
    # And the end of each play
    assert [s.kind for s in scene.timeline.snapshots] == [
        "play", "end", "play", "end", "play", "end", "wait",
    ]


def test_unregistered_plays_keep_nothing(scene):
    scene.play(FadeIn(Dot()), register=False)
    assert scene.timeline.snapshots == []


def test_a_checkpoint_is_the_scene_as_its_animations_begin(scene):
    square, dot = build(scene)
    scene.timeline.go_to(0)
    assert scene.timeline.browsing
    assert scene.time == 0
    # Being drawn, not drawn yet
    assert square in scene.mobjects and dot not in scene.mobjects
    assert square.get_num_curves() == 0 or np.allclose(square.get_points(), square.get_points()[0])

    scene.timeline.go_to(2)
    assert dot in scene.mobjects
    assert square.get_center() == pytest.approx(np.zeros(3), abs=1e-6)
    assert scene.time == pytest.approx(2)
    assert scene.num_plays == 2


def test_coming_back_to_now_restores_it_exactly(scene):
    square, dot = build(scene)
    live_mobjects = list(scene.mobjects)
    live_time, live_plays = scene.time, scene.num_plays
    live_points = square.get_points().copy()

    scene.timeline.go_to(0)
    scene.timeline.seek(2.35)
    scene.timeline.go_live()

    assert not scene.timeline.browsing
    assert scene.mobjects == live_mobjects
    assert scene.time == live_time and scene.num_plays == live_plays
    assert np.array_equal(square.get_points(), live_points)


def test_what_is_done_in_the_past_does_not_stay(scene):
    square, dot = build(scene)
    scene.timeline.go_to(2)
    square.shift(3 * UP)
    extra = Circle()
    scene.add(extra)
    scene.timeline.go_live()
    assert square.get_center() == pytest.approx(2 * RIGHT, abs=1e-6)
    assert extra not in scene.mobjects


def test_step_goes_through_checkpoints_and_on_into_now(scene):
    build(scene)
    tl = scene.timeline
    tl.step(-1)
    assert tl.position == 3
    tl.step(-10)
    assert tl.position == 0
    tl.step(2)
    assert tl.position == 2
    tl.seek(2.5)
    tl.step(-1)
    assert tl.position == 2
    tl.seek(2.5)
    tl.step(1)
    assert tl.position == 3
    tl.step(1)
    assert not tl.browsing


def test_playing_from_the_past_goes_on_from_now(scene):
    square, dot = build(scene)
    scene.timeline.seek(1.5)
    scene.play(ApplyMethod(square.shift, UP))
    assert not scene.timeline.browsing
    assert square.get_center() == pytest.approx(2 * RIGHT + UP, abs=1e-6)
    assert scene.time == pytest.approx(4.5)
    assert len(scene.timeline) == 5
    assert scene.timeline.checkpoints[-1].time == pytest.approx(3.5)


def test_unchanged_mobjects_share_their_copy(scene):
    still = Circle()
    moving = Dot()
    scene.add(still, moving)
    scene.play(ApplyMethod(moving.shift, RIGHT))
    scene.play(ApplyMethod(moving.shift, RIGHT))
    first, second = (cp.state.mobjects_to_copies for cp in scene.timeline.checkpoints)
    assert first[still] is second[still]
    assert first[moving] is not second[moving]


def test_old_snapshots_are_dropped():
    scene = make_scene(skip=True)
    scene.timeline.max_snapshots = 3
    for _ in range(5):
        scene.wait(0.1)
    assert [cp.index for cp in scene.timeline.checkpoints] == [2, 3, 4]


# Any moment

def test_a_moment_in_the_middle_of_a_play(scene):
    square, dot = build(scene)
    scene.timeline.seek(2.25)
    assert scene.time == pytest.approx(2.2)  # The frame then, at 10 frames a second
    assert square.get_x() == pytest.approx(2 * 0.2, abs=1e-6)
    scene.timeline.seek(2.5)
    assert square.get_x() == pytest.approx(1.0, abs=1e-6)
    # Back again, from the snapshot or a moment kept since
    scene.timeline.seek(2.1)
    assert square.get_x() == pytest.approx(0.2, abs=1e-6)
    scene.timeline.seek(2.9)
    assert square.get_x() == pytest.approx(1.8, abs=1e-6)


def test_every_frame_is_drawn_as_it_was():
    scene = make_scene()
    frames = record_frames(scene)
    square = Square()
    dot = Dot().add_updater(lambda m, dt: m.shift(0.3 * dt * UP))
    scene.add(dot)
    scene.play(ShowCreation(square), run_time=1.2)
    scene.play(square.animate.scale(0.5).set_color("#ff0000"), FadeIn(Circle()))
    scene.wait(0.7)
    for t, image in sorted(frames.items()):
        if t >= scene.time - 1e-9:
            continue
        scene.timeline.seek(t)
        assert scene.time == pytest.approx(t), t
        assert np.array_equal(np.array(scene.get_image()), image), t


def test_updaters_as_they_ran():
    """Updaters on what is animated, on what an animation blends between, and held off"""
    scene = make_scene()
    centers = {}
    dot = Dot().add_updater(lambda m, dt: m.shift(dt * UP))
    held = Square().add_updater(lambda m, dt: m.rotate(dt))
    scene.add(dot, held)
    original = scene.emit_frame

    def emit_frame():
        centers[round(scene.time, 6)] = (dot.get_center().copy(), held.get_points().copy())
        original()

    scene.emit_frame = emit_frame
    scene.wait(1)
    scene.play(
        ApplyMethod(dot.shift, RIGHT, rate_func=linear),
        ApplyMethod(held.shift, RIGHT, suspend_mobject_updating=True),
    )
    scene.wait(1)
    for t, (center, points) in sorted(centers.items()):
        if t >= scene.time - 1e-9:
            continue
        scene.timeline.seek(t)
        assert dot.get_center() == pytest.approx(center, abs=1e-5), t
        assert np.allclose(held.get_points(), points, atol=1e-5), t


def test_what_happens_on_the_scenes_own_clock():
    # Played frame by frame: skipping, a wait is one jump, with nothing to see in between
    scene = make_scene()
    dot = Dot()
    star = Square().shift(UP)
    scene.play_background(ApplyMethod(dot.shift, 4 * RIGHT, run_time=4, rate_func=linear))
    scene.schedule(1.5, lambda: scene.add(star))
    scene.wait(3)
    scene.play(FadeIn(Circle()))
    tl = scene.timeline
    assert "event" in [s.kind for s in tl.snapshots]

    tl.seek(1.0)
    assert star not in scene.mobjects
    assert dot.get_x() == pytest.approx(1.0, abs=1e-6)
    tl.seek(2.0)
    assert star in scene.mobjects
    assert dot.get_x() == pytest.approx(2.0, abs=1e-6)
    tl.seek(3.5)
    assert dot.get_x() == pytest.approx(3.5, abs=1e-6)
    # In the past nothing more is done on the scene's clock
    scene.update_frame(dt=1)
    assert scene.time == pytest.approx(3.5)
    tl.go_live()
    assert dot.get_x() == pytest.approx(4.0, abs=1e-6)


def test_a_scheduled_call_made_during_a_play():
    scene = make_scene()
    square = Square()
    star = Dot().shift(UP)
    scene.schedule(0.55, lambda: scene.add(star))
    scene.play(ApplyMethod(square.shift, 2 * RIGHT), rate_func=linear)
    scene.timeline.seek(0.5)
    assert star not in scene.mobjects
    scene.timeline.seek(0.8)
    assert star in scene.mobjects
    assert square.get_x() == pytest.approx(1.6, abs=1e-6)


def test_stepping_frames(scene):
    square, dot = build(scene)
    tl = scene.timeline
    tl.step_frames(-1)
    assert tl.browsing and scene.time == pytest.approx(3.4)
    tl.step_frames(-5)
    assert scene.time == pytest.approx(2.9)
    assert square.get_x() == pytest.approx(1.8, abs=1e-6)
    tl.step_frames(1)
    assert scene.time == pytest.approx(3.0)
    tl.step_frames(10)
    assert not tl.browsing


# Playing the past

class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_playing_the_past_follows_the_wall_clock(scene, sounds):
    square, dot = build(scene)
    tl = scene.timeline
    tl.clock = clock = Clock()
    tl.seek(2.0)
    tl.play()
    clock.now += 0.5
    scene.update_frame(dt=0)
    assert scene.time == pytest.approx(2.5)
    assert square.get_x() == pytest.approx(1.0, abs=1e-6)
    tl.toggle_playback()
    clock.now += 5
    scene.update_frame(dt=0)
    assert scene.time == pytest.approx(2.5)
    tl.toggle_playback()
    clock.now += 2
    scene.update_frame(dt=0)
    # Played up to now, it is now
    assert not tl.browsing and not tl.playing
    assert scene.time == pytest.approx(3.5)


def test_sound_plays_with_the_past(scene, sounds):
    build(scene)
    scene._interactive_sound_events = [(1.0, "voice.wav", 2.0), (2.8, "click.wav", 0.2)]
    tl = scene.timeline
    tl.clock = clock = Clock()
    tl.seek(1.5)
    assert sounds == []
    tl.play()
    # The voice from where it is
    assert sounds == [("voice.wav", 0.5)]
    clock.now += 1.3
    scene.update_frame(dt=0)
    # The click, as the clock passes it
    assert sounds[-1] == ("click.wav", 0.0)
    assert len(sounds) == 2


def test_sounds_still_to_come_are_not_started_on_coming_back(monkeypatch):
    scene = make_scene()
    played = []
    monkeypatch.setattr("datacut.scene.scene.play_sound", lambda f, t=0: played.append((f, t)))
    scene.window = object()  # Only for replay_interactive_sounds to think there is one
    scene._interactive_sound_events = [(0.0, "a.wav", 5.0), (3.0, "b.wav", 1.0)]
    scene.replay_interactive_sounds(1.0)
    scene.window = None
    assert played == [("a.wav", 1.0)]


# Keys and the bar

def test_keys(scene):
    build(scene)
    tl = scene.timeline
    ctrl = Mods.CTRL
    assert tl.handle_input("on_key_press", Keys.LEFT, ctrl)
    assert tl.position == 3
    assert tl.handle_input("on_key_press", Keys.HOME, 0)
    assert tl.position == 0
    assert tl.handle_input("on_key_press", Keys.RIGHT, ctrl)
    assert tl.position == 1
    assert tl.handle_input("on_key_press", ord("."), 0)
    assert scene.time == pytest.approx(1.1)
    assert tl.handle_input("on_key_press", ord(","), 0)
    assert tl.position == 1
    assert tl.handle_input("on_key_press", Keys.SPACE, 0)
    assert tl.playing
    assert tl.handle_input("on_key_press", Keys.SPACE, 0)
    assert not tl.playing
    assert tl.handle_input("on_key_press", Keys.END, 0)
    assert not tl.browsing
    # Now, Space and arrows without Ctrl are left to the scene
    assert not tl.handle_input("on_key_press", Keys.SPACE, 0)
    assert not tl.handle_input("on_key_press", Keys.LEFT, 0)
    assert tl.handle_input("on_key_press", ord(","), 0)
    assert tl.browsing


def test_dragging_along_the_bar(scene):
    build(scene)
    tl = scene.timeline
    tl.force_overlay = True
    tl.go_to(0)
    assert tl.bar.group in scene.mobjects
    bar = tl.bar
    point = [bar.left + bar.width * 0.6, bar.y, 0]  # 60% of 3.5s
    assert tl.handle_input("on_mouse_press", np.array(point), 1, 0)
    assert scene.time == pytest.approx(2.1)
    point = [bar.left + bar.width * 0.2, bar.y, 0]
    assert tl.handle_input("on_mouse_drag", np.array(point), np.zeros(3), 1, 0)
    assert scene.time == pytest.approx(0.7)
    assert tl.handle_input("on_mouse_release", np.array(point), 1, 0)
    # Elsewhere, the scene's
    assert not tl.handle_input("on_mouse_press", np.zeros(3), 1, 0)
    tl.go_live()
    assert tl.bar.group not in scene.mobjects


def test_the_bar_is_not_kept_in_the_past(scene):
    build(scene)
    tl = scene.timeline
    tl.force_overlay = True
    tl.seek(2.5)
    tl.go_live()
    scene.wait(0.2)
    for snapshot in tl.snapshots:
        assert tl.bar.group not in snapshot.state.mobjects_to_copies


def test_what_comes_into_the_scene_later_is_as_it_first_came():
    """A value tracker read by an always_redraw, only added once something animates it"""
    from datacut.mobject.value_tracker import ValueTracker
    from datacut.mobject.mobject_update_utils import always_redraw
    scene = make_scene()
    frames = record_frames(scene)
    tracker = ValueTracker(0)
    square = Square()
    scene.add(always_redraw(lambda: Dot(square.get_corner(UP) + tracker.get_value() * RIGHT)))
    scene.play(ShowCreation(square))
    scene.play(tracker.animate.set_value(2))
    for t, image in sorted(frames.items()):
        if t >= scene.time - 1e-9:
            continue
        scene.timeline.seek(t)
        assert np.array_equal(np.array(scene.get_image()), image), t
    scene.timeline.go_live()
    assert tracker.get_value() == pytest.approx(2)


def test_what_has_left_the_scene_comes_back_to_now_as_it_is():
    from datacut.animation.fading import FadeOut
    scene = make_scene()
    square = Square()
    scene.play(FadeIn(square))
    scene.play(FadeOut(square))
    square.shift(3 * RIGHT)
    scene.timeline.seek(0.5)
    scene.timeline.go_live()
    assert square.get_center() == pytest.approx(3 * RIGHT, abs=1e-6)
    scene.play(FadeIn(square))
    assert square.get_center() == pytest.approx(3 * RIGHT, abs=1e-6)


def test_the_bars_button_and_hovering(scene):
    build(scene)
    tl = scene.timeline
    tl.force_overlay = True
    tl.seek(1.5)
    bar = tl.bar
    button = np.array([bar.left + 0.12, bar.controls_y, 0])
    assert tl.handle_input("on_mouse_press", button, 1, 0)
    assert tl.playing and bar.pause_icon.get_fill_opacity() == 1
    assert tl.handle_input("on_mouse_press", button, 1, 0)
    assert not tl.playing and bar.play_icon.get_fill_opacity() == 1
    # Over the track it thickens, away from it it does not; the scene still hears of it
    over = np.array([bar.left + 1, bar.y, 0])
    assert not tl.handle_input("on_mouse_motion", over, np.zeros(3))
    assert bar.active
    assert bar.track.submobjects[0].get_stroke_width() == pytest.approx(bar.track_width_active)
    assert not tl.handle_input("on_mouse_motion", np.zeros(3), np.zeros(3))
    assert not bar.active
    # One chapter for each play or wait
    assert len(bar.track.submobjects) == 4


def test_toggling_into_the_past_and_back(scene):
    square, dot = build(scene)
    tl = scene.timeline
    live_time = scene.time
    assert tl.handle_input("on_key_press", ord("p"), 0)
    # At the frame now is, which looks as now does
    assert tl.browsing and scene.time == pytest.approx(live_time)
    assert square.get_center() == pytest.approx(2 * RIGHT, abs=1e-6)
    tl.step_frames(-3)
    assert tl.handle_input("on_key_press", ord("p"), 0)
    assert not tl.browsing and scene.time == live_time


# Erasing the future

def test_erasing_the_future_makes_the_moment_shown_now(scene):
    square, dot = build(scene)
    tl = scene.timeline
    tl.seek(2.5)
    assert tl.erase_future()
    assert not tl.browsing
    assert scene.time == pytest.approx(2.5)
    # Cut in the middle of the move
    assert square.get_x() == pytest.approx(1.0, abs=1e-6)
    assert [cp.index for cp in tl.checkpoints] == [0, 1, 2]
    assert tl.duration == pytest.approx(2.5)
    # The scene goes on from there
    scene.play(ApplyMethod(square.shift, UP))
    assert square.get_center() == pytest.approx(RIGHT + UP, abs=1e-6)
    assert scene.time == pytest.approx(3.5)
    assert [cp.index for cp in tl.checkpoints] == [0, 1, 2, 2]
    # And its new past is there to go back to
    tl.seek(3.0)
    assert square.get_center() == pytest.approx(RIGHT + 0.5 * UP, abs=1e-6)


def test_erasing_from_a_plays_start_undoes_the_play():
    scene = make_scene()
    square = Square()
    scene.play(FadeIn(Dot()))
    scene.play(ShowCreation(square))
    scene.wait(1)
    scene.timeline.go_to(1)
    assert scene.timeline.erase_future()
    # As before the play: not in the scene, and whole again
    assert square not in scene.mobjects
    assert scene.time == pytest.approx(1.0)
    assert scene.num_plays == 1
    assert len(square.get_points()) == len(Square().get_points())
    scene.play(ShowCreation(square))
    assert square in scene.mobjects
    assert np.allclose(square.get_points(), Square().get_points())


def test_what_was_to_happen_on_the_scenes_clock_happens_again():
    scene = make_scene()
    dot = Dot()
    star = Square().shift(UP)
    scene.play_background(ApplyMethod(dot.shift, 4 * RIGHT, run_time=4, rate_func=linear))
    scene.schedule(2.5, lambda: scene.add(star))
    scene.wait(3)
    assert star in scene.mobjects and dot.get_x() == pytest.approx(3.0, abs=1e-6)
    scene.timeline.seek(1.0)
    scene.timeline.erase_future()
    assert star not in scene.mobjects
    assert dot.get_x() == pytest.approx(1.0, abs=1e-6)
    scene.wait(2)
    assert star in scene.mobjects
    assert dot.get_x() == pytest.approx(3.0, abs=1e-6)
    scene.wait(2)
    assert dot.get_x() == pytest.approx(4.0, abs=1e-6)
    assert scene.tasks == []


def test_sounds_added_in_the_future_are_forgotten():
    scene = make_scene()
    scene._interactive_sound_events.append((0.0, "early.wav", 1.0))
    scene.wait(1)
    scene._interactive_sound_events.append((1.0, "late.wav", 1.0))
    scene.wait(1)
    scene.timeline.seek(0.5)
    scene.timeline.erase_future()
    assert scene._interactive_sound_events == [(0.0, "early.wav", 1.0)]


def test_erasing_by_key_only_in_the_past(scene):
    build(scene)
    tl = scene.timeline
    assert not tl.handle_input("on_key_press", Keys.DELETE, Mods.SHIFT)
    tl.seek(1.5)
    assert not tl.handle_input("on_key_press", Keys.DELETE, 0)
    assert tl.browsing
    assert tl.handle_input("on_key_press", Keys.DELETE, Mods.SHIFT)
    assert not tl.browsing and scene.time == pytest.approx(1.5)
    tl.seek(0.5)
    assert tl.handle_input("on_key_press", Keys.BACKSPACE, Mods.SHIFT)
    assert scene.time == pytest.approx(0.5)


# Names and lines

def _line_of(text: str) -> int:
    import inspect
    source, start = inspect.getsourcelines(_named_scene)
    return start + next(i for i, line in enumerate(source) if text in line)


def _named_scene(scene: Scene):
    square = Square()
    scene.play(ShowCreation(square), name="Draw the square")  # line: draw
    scene.play(FadeIn(Dot(), name="Dot in"))  # line: dot
    for _ in range(2):
        scene.play(ApplyMethod(square.shift, RIGHT), run_time=0.5)  # line: loop
    scene.wait(0.5, name="Breathe")  # line: breathe
    return square


def test_plays_and_waits_are_named_and_know_their_line(scene):
    _named_scene(scene)
    cps = scene.timeline.checkpoints
    assert [cp.label for cp in cps][:2] == ["Draw the square", "Dot in"]
    assert cps[2].label.startswith("ApplyMethod") and cps[-1].label == "Breathe"
    assert [cp.source[1] for cp in cps] == [
        _line_of("# line: draw"), _line_of("# line: dot"),
        _line_of("# line: loop"), _line_of("# line: loop"), _line_of("# line: breathe"),
    ]
    assert all(cp.source[0] == __file__ for cp in cps)
    assert "Draw the square" in cps[0].description and ".py:" in cps[0].description


def test_going_to_a_line(scene):
    _named_scene(scene)
    tl = scene.timeline
    assert tl.go_to_line(_line_of("# line: dot")).label == "Dot in"
    assert scene.time == pytest.approx(1.0)
    # A line with no play: the next one after it
    assert tl.go_to_line(_line_of("for _ in range")).time == pytest.approx(2.0)
    # A line played from twice: one after the other
    loop = _line_of("# line: loop")
    assert tl.go_to_line(loop).time == pytest.approx(2.5)
    assert tl.go_to_line(loop).time == pytest.approx(2.0)
    assert tl.go_to_line(10 ** 6) is None
    assert tl.go_to_line(loop, file="elsewhere.py") is None


def test_changes_are_told(scene):
    _named_scene(scene)
    tl = scene.timeline
    told = []
    tl.on_change.append(told.append)
    tl.go_to_line(_line_of("# line: dot"))
    tl.seek(1.5)
    tl.go_live()
    assert told[0]["browsing"] and told[0]["label"] == "Dot in"
    assert told[0]["line"] == _line_of("# line: dot")
    # Moving within the chapter is told too, the time having changed
    assert told[1]["time"] == pytest.approx(1.5) and told[1]["label"] == "Dot in"
    assert told[-1]["browsing"] is False and told[-1]["line"] is None


def test_the_bar_names_the_chapter_and_what_is_under_the_mouse(scene):
    _named_scene(scene)
    tl = scene.timeline
    tl.force_overlay = True
    tl.seek(0.5)
    bar = tl.bar
    texts = bar.texts.submobjects
    assert len(texts) == 2 and bar._texts.get(tl.checkpoints[0].description) is texts[1]
    # Hovering over the dot's chapter
    over = np.array([bar.x_at(1.5, tl.duration), bar.y, 0])
    tl.handle_input("on_mouse_motion", over, np.zeros(3))
    assert len(bar.texts.submobjects) == 4
    assert bar.texts.submobjects[3] is bar._texts[tl.checkpoints[1].description]
    tl.handle_input("on_mouse_motion", np.zeros(3), np.zeros(3))
    assert len(bar.texts.submobjects) == 2


def test_interactive_3d_rotation_does_not_alter_timeline(scene):
    from datacut.scene.recording import frame_state

    sq = Square()
    initial_frame = frame_state(scene.frame)
    scene.play(ShowCreation(sq), run_time=0.5)

    # Simulate interactive 3D rotation via window input in the middle of execution
    tl = scene.timeline
    tl.before_input()
    scene.frame.increment_theta(0.6)
    scene.frame.increment_phi(0.4)
    tl.after_input()
    rotated_frame = frame_state(scene.frame)
    assert not np.allclose(rotated_frame, initial_frame)

    # Subsequent plays/waits must still snapshot the clean scripted camera frame
    scene.wait(0.5)
    scene.play(sq.animate.shift(RIGHT), run_time=0.5)

    # Rewinding to any point in the timeline must show the scripted orientation, not the user's rotation
    tl.seek(0.75)
    np.testing.assert_allclose(frame_state(scene.frame), initial_frame, atol=1e-6)
    tl.seek(1.25)
    np.testing.assert_allclose(frame_state(scene.frame), initial_frame, atol=1e-6)
    tl.go_live()

    # Scripted camera motion outside input must still be recorded normally
    scene.frame.reorient(30, 45)
    scripted_frame = frame_state(scene.frame)
    scene.wait(0.5)
    tl.seek(1.75)
    np.testing.assert_allclose(frame_state(scene.frame), scripted_frame, atol=1e-6)


def test_reset_key_during_play_leaves_no_timeline_gap(scene):
    from datacut.scene.recording import frame_state

    sq = Square()
    initial_frame = frame_state(scene.frame)
    tl = scene.timeline
    triggered = {"done": False}

    def trigger_reset_mid_play(_mob, _dt):
        if not triggered["done"] and scene.time >= 0.3:
            triggered["done"] = True
            tl.before_input()
            try:
                scene.frame.increment_theta(0.5)
                scene.on_key_press(ord("r"), 0)
            finally:
                tl.after_input()

    sq.add_updater(trigger_reset_mid_play)
    scene.play(ShowCreation(sq), run_time=1.0)
    sq.clear_updaters()

    # Pressing 'r' mid-play must not extend timeline duration or create an un-seekable gap
    assert tl.duration == pytest.approx(1.0, abs=0.15)
    for t in (0.1, 0.3, 0.5, 0.8):
        tl.seek(t)
        assert abs(scene.time - t) <= 0.15
        np.testing.assert_allclose(frame_state(scene.frame), initial_frame, atol=1e-6)


def test_reset_key_during_browser_play_async_has_no_dt_spike():
    from unittest.mock import patch
    from datacut.scene.recording import frame_state

    class _YieldOnce:
        def __await__(self):
            yield

    def _drive(coro):
        try:
            while True:
                coro.send(None)
        except StopIteration as stop:
            return stop.value

    scene = make_scene(skip=False, enabled=True)
    sq = Square()
    initial_frame = frame_state(scene.frame)
    tl = scene.timeline
    clock = {"now": 10.0}
    triggered = {"done": False}

    class FakeWindow:
        is_closing = False
        def has_undrawn_event(self):
            return False
        def poll_events(self):
            pass
        async def poll_events_async(self):
            if not triggered["done"] and scene.time >= 0.3:
                triggered["done"] = True
                tl.before_input()
                try:
                    scene.frame.increment_theta(0.5)
                    await scene.on_key_press_async(ord("r"), 0)
                finally:
                    tl.after_input()

    scene.window = FakeWindow()
    scene._browser_now = lambda: clock["now"]

    async def fake_browser_frame():
        await _YieldOnce()
        clock["now"] += 0.1
        return clock["now"]

    scene._browser_frame = fake_browser_frame
    scene.draw_frame = lambda *a, **kw: None
    scene.emit_frame = lambda *a, **kw: None

    from types import SimpleNamespace
    import datacut.scene.scene as scene_module

    fake_audio = SimpleNamespace(can_advance_scene=lambda *a: True, sync=lambda *a: None)
    with patch("sys.platform", "emscripten"), patch.object(scene_module, "browser_audio", fake_audio, create=True):
        _drive(scene.play_async(ShowCreation(sq), run_time=1.0))

    # Every recorded frame in the play snapshot must have normal dt (~0.1s), never a 1.0s spike
    scene.window = None
    play_snap = tl.snapshots[0]
    dts = [f[1] for f in play_snap.frames]
    assert len(dts) >= 9
    assert max(dts) <= 0.15
    assert tl.duration == pytest.approx(1.0, abs=0.15)
    for t in (0.1, 0.3, 0.5, 0.7, 0.9):
        tl.seek(t)
        assert abs(scene.time - t) <= 0.11
        np.testing.assert_allclose(frame_state(scene.frame), initial_frame, atol=1e-6)


def _assert_every_frame_as_it_was(scene, frames):
    for t, image in sorted(frames.items()):
        if t >= scene.time - 1e-9:
            continue
        scene.timeline.seek(t)
        assert np.array_equal(np.array(scene.get_image()), image), t


def test_a_mobject_that_swaps_its_children_goes_back_to_them():
    # Animations under way hold the children a mobject had then: going back must show
    # those, not the ones that replaced them later
    from datacut.mobject.types.vectorized_mobject import VGroup
    scene = make_scene()
    frames = record_frames(scene)
    group = VGroup(Square(), Circle().shift(2 * RIGHT))
    scene.play(ShowCreation(group), run_time=1)
    group.set_submobjects([Dot().shift(UP), Dot().shift(2 * UP), Dot().shift(3 * UP)])
    scene.play(group.animate.shift(RIGHT), run_time=0.5)
    scene.wait(0.3)
    _assert_every_frame_as_it_was(scene, frames)


def test_charts_redrawn_with_new_data_go_back_as_they_were():
    from datacut.mobject.charts import BarChart, DrawChart, LineChart
    scene = make_scene()
    frames = record_frames(scene)
    bars = BarChart({"A": 3, "B": 5, "C": 2}, sort=True, show_values=True)
    scene.play(DrawChart(bars), run_time=1)
    scene.play(bars.animate.update_data({"A": 8, "B": 1, "C": 4}), run_time=1)
    rows = [{"m": "Jan", "a": 3, "b": 5}, {"m": "Feb", "a": 6, "b": 2}]
    line = LineChart.from_data(rows, x="m", y=["a", "b"]).shift(DOWN)
    scene.play(DrawChart(line), run_time=0.5)
    scene.play(line.animate.update_data({"Jan": 9, "Feb": 1}, title="Changed"), run_time=0.5)
    scene.wait(0.2)
    _assert_every_frame_as_it_was(scene, frames)


def test_charts_over_time_go_back_as_they_were():
    # A race's numbers and period, a line's tip and a chart following a tracker are remade
    # as they change: going back must show them as they were, and coming back to now too
    from datacut.mobject.charts import BarChart, BarChartRace, DrawChart, GrowLineChart, LineChart
    from datacut.mobject.value_tracker import ValueTracker
    scene = make_scene()
    frames = record_frames(scene)
    data = {
        2000: {"A": 3, "B": 5, "C": 2, "D": 1},
        2010: {"A": 8, "B": 6, "C": 7, "D": 2},
        2020: {"A": 4, "B": 9, "C": 12, "D": 10},
    }
    race = BarChartRace(data, max_bars=3)
    scene.play(DrawChart(race), run_time=0.5)
    scene.play(race.race(time_per_period=0.6))
    line = LineChart([1, 4, 2, 6]).shift(DOWN)
    scene.play(GrowLineChart(line, run_time=1))
    year = ValueTracker(2000)
    bars = BarChart({"A": 1}, show_values=True).shift(UP)
    bars.follow(year, {2000: {"A": 2, "B": 4}, 2010: {"A": 6, "B": 1}})
    scene.add(bars)
    scene.play(year.animate.set_value(2010), rate_func=linear, run_time=0.6)
    scene.wait(0.2)
    now = (race.get_progress(), race.shown_values, bars.get_data())
    _assert_every_frame_as_it_was(scene, frames)
    scene.timeline.go_live()
    assert (race.get_progress(), race.shown_values, bars.get_data()) == now
