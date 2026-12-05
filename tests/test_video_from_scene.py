from __future__ import annotations

import unittest
import numpy as np

from manimlib import *
from manimlib.mobject.types.video_mobject import VideoSource


class MovingDotScene(Scene):
    def construct(self):
        dot = Dot(radius=0.5, color=RED).move_to(LEFT * 3)
        self.add(dot)
        self.play(dot.animate.move_to(RIGHT * 3), run_time=1.0)


class InteractiveInnerScene(Scene):
    def setup(self):
        self.events = []
        self.circle = Circle(radius=0.5, color=BLUE, fill_opacity=1.0)
        self.add(self.circle)

    def construct(self):
        self.wait(2.0)

    def on_mouse_press(self, point, button, mods):
        super().on_mouse_press(point, button, mods)
        self.events.append(("press", point.copy(), button, mods))
        self.circle.set_color(GREEN)

    def on_mouse_motion(self, point, d_point):
        super().on_mouse_motion(point, d_point)
        self.events.append(("motion", point.copy(), d_point.copy()))

    def on_mouse_drag(self, point, d_point, buttons, modifiers):
        super().on_mouse_drag(point, d_point, buttons, modifiers)
        self.events.append(("drag", point.copy(), d_point.copy(), buttons))
        self.circle.move_to(point)

    def on_mouse_release(self, point, button, mods):
        super().on_mouse_release(point, button, mods)
        self.events.append(("release", point.copy(), button))

    def on_mouse_scroll(self, point, offset, x_pixel_offset, y_pixel_offset):
        super().on_mouse_scroll(point, offset, x_pixel_offset, y_pixel_offset)
        self.events.append(("scroll", point.copy(), offset.copy()))

    def on_key_press(self, symbol, modifiers):
        super().on_key_press(symbol, modifiers)
        self.events.append(("key_press", symbol, modifiers))
        if symbol == ord("c"):
            self.circle.set_color(YELLOW)

    def on_key_release(self, symbol, modifiers):
        super().on_key_release(symbol, modifiers)
        self.events.append(("key_release", symbol, modifiers))


class TestVideoFromScene(unittest.TestCase):
    def tearDown(self):
        VideoSource.close_all()
        from manimlib.event_handler import EVENT_DISPATCHER
        for et in tuple(EVENT_DISPATCHER.event_listners.keys()):
            EVENT_DISPATCHER.event_listners[et].clear()
        EVENT_DISPATCHER.draggable_object_listners.clear()
        EVENT_DISPATCHER.pressed_keys.clear()

    def test_incremental_playback_and_loop(self):
        vid = VideoMobject.from_scene(
            MovingDotScene,
            height=4.0,
            loop=True,
            camera_config={"resolution": (160, 90), "fps": 30},
        )

        # Should NOT have rendered the whole scene upfront
        self.assertAlmostEqual(vid.get_time(), 0.0, places=5)
        frame_t0 = vid.get_pixels().copy()

        # Advance halfway via updater
        vid.update(0.5)
        self.assertAlmostEqual(vid.get_time(), 0.5, places=5)
        frame_t05 = vid.get_pixels().copy()
        self.assertFalse(np.array_equal(frame_t0, frame_t05))

        # Advance past end (1.0s) -> should loop to ~0.2s
        vid.update(0.7)
        self.assertAlmostEqual(vid.get_time(), 0.2, places=3)

    def test_no_loop_stops_at_end(self):
        vid = VideoMobject.from_scene(
            MovingDotScene,
            loop=False,
            camera_config={"resolution": (160, 90), "fps": 30},
        )
        vid.update(1.5)
        self.assertAlmostEqual(vid.get_time(), 1.0, places=5)
        frame_end = vid.get_pixels().copy()
        vid.update(0.5)
        self.assertAlmostEqual(vid.get_time(), 1.0, places=5)
        self.assertTrue(np.array_equal(frame_end, vid.get_pixels()))

    def test_removing_updater_pauses_scene(self):
        vid = VideoMobject.from_scene(
            MovingDotScene,
            camera_config={"resolution": (160, 90), "fps": 30},
        )
        self.assertFalse(vid.scene.paused)
        vid.update(0.3)
        self.assertAlmostEqual(vid.get_time(), 0.3, places=5)

        # Remove updater -> scene must be paused
        vid.clear_updaters()
        self.assertTrue(vid.scene.paused)
        vid.update(0.4)
        self.assertAlmostEqual(vid.get_time(), 0.3, places=5)

        # Resuming via play_from unpauses
        vid.play_from(vid.get_time())
        self.assertFalse(vid.scene.paused)
        vid.update(0.2)
        self.assertAlmostEqual(vid.get_time(), 0.5, places=5)

    def test_outer_scene_wait_drives_embedded_scene(self):
        outer = Scene(
            window=None,
            camera_config={"resolution": (160, 90), "fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
            show_animation_progress=False,
        )
        vid = VideoMobject.from_scene(
            MovingDotScene,
            height=4.0,
            camera_config={"resolution": (160, 90), "fps": 10},
        )
        outer.add(vid)
        outer.wait(0.5, register=False)
        self.assertAlmostEqual(vid.get_time(), 0.5, places=5)

    def test_two_scenes_of_a_file_play_side_by_side_and_go_back_with_a_saved_state(self):
        # Seeking the timeline puts saved states back: the scenes played go back with them
        outer = Scene(
            window=None,
            camera_config={"resolution": (160, 90), "fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
            show_animation_progress=False,
        )
        config = {"resolution": (160, 90), "fps": 10}
        a = VideoMobject.from_scene(MovingDotScene, height=3, camera_config=config).to_edge(LEFT)
        b = VideoMobject.from_scene(InteractiveInnerScene, height=3, camera_config=config).to_edge(RIGHT)
        outer.add(a, b)
        outer.wait(0.5, register=False)
        state = outer.get_state()
        frame_a = a.get_pixels().copy()
        outer.wait(0.4, register=False)
        self.assertAlmostEqual(a.get_time(), 0.9, places=5)
        self.assertAlmostEqual(b.get_time(), 0.9, places=5)
        self.assertIsNot(a.scene, b.scene)

        outer.restore_state(state)
        self.assertAlmostEqual(a.get_time(), 0.5, places=5)
        self.assertAlmostEqual(b.get_time(), 0.5, places=5)
        self.assertTrue(np.array_equal(frame_a, a.get_pixels()))
        dot = [m for m in a.scene.mobjects if isinstance(m, Dot)][0]
        self.assertAlmostEqual(dot.get_x(), 0.0, places=3)
        # And they play on from there
        outer.wait(0.2, register=False)
        self.assertAlmostEqual(a.get_time(), 0.7, places=5)

    def test_interactive_events_forwarded_and_mapped(self):
        from manimlib.mobject.types.video_mobject import _InnerWindowProxy

        outer = Scene(
            window=None,
            camera_config={"resolution": (320, 180), "fps": 10},
            file_writer_config={"write_to_movie": False, "quiet": True},
            show_animation_progress=False,
        )
        outer.window = _InnerWindowProxy(outer)
        vid = VideoMobject.from_scene(
            InteractiveInnerScene,
            height=4.0,
            camera_config={"resolution": (160, 90), "fps": 10},
        )
        # Shift and scale to test coordinate mapping
        vid.shift(LEFT * 2 + UP * 1)
        outer.add(vid)

        # Center of vid in outer space is (-2, 1, 0) -> should map to (0, 0, 0) in inner scene
        center_outer = np.array([-2.0, 1.0, 0.0])
        outer.on_mouse_motion(center_outer, np.array([0.1, 0.0, 0.0]))
        outer.on_mouse_press(center_outer, 1, 0)
        outer.on_mouse_drag(center_outer + RIGHT * 0.5, RIGHT * 0.5, 1, 0)
        outer.on_mouse_release(center_outer + RIGHT * 0.5, 1, 0)
        outer.on_mouse_scroll(center_outer, np.array([0.0, 0.1, 0.0]), 0.0, 1.0)
        # Inner camera frame SHOULD have zoomed on scroll, while outer frame stayed unchanged
        self.assertNotAlmostEqual(vid.scene.camera.frame.get_height(), FRAME_HEIGHT, places=3)
        self.assertAlmostEqual(outer.camera.frame.get_height(), FRAME_HEIGHT, places=5)
        outer.on_key_press(ord("c"), 0)
        outer.on_key_release(ord("c"), 0)
        # Pressing reset ('r') triggers Scene.play inside on_key_press, which checks window.is_closing
        outer.on_key_press(ord(manim_config.key_bindings.reset), 0)

        event_names = [e[0] for e in vid.scene.events]
        self.assertEqual(
            event_names,
            ["motion", "press", "drag", "release", "scroll", "key_press", "key_release", "key_press"],
        )

        press_event = [e for e in vid.scene.events if e[0] == "press"][0]
        np.testing.assert_allclose(press_event[1], np.array([0.0, 0.0, 0.0]), atol=1e-5)

        # Outer camera frame must NOT have been panned/zoomed while interacting with vid
        np.testing.assert_allclose(outer.camera.frame.get_center(), ORIGIN, atol=1e-5)
        self.assertAlmostEqual(outer.camera.frame.get_height(), FRAME_HEIGHT, places=5)

    def test_event_handler_play_is_updater_driven_and_non_blocking(self):
        class KeyScaleScene(Scene):
            def construct(self):
                self.c = None
                c = Circle()
                self.play(ShowCreation(c), run_time=1.0)
                self.c = c

            def on_key_press(self, symbol, modifiers):
                super().on_key_press(symbol, modifiers)
                if symbol == ord("s") and self.c is not None:
                    self.play(self.c.animate.scale(1.2), run_time=1.0)

        from manimlib.mobject.types.video_mobject import _InnerWindowProxy

        s = Scene(
            window=None,
            camera_config={"resolution": (320, 180), "fps": 30},
            file_writer_config={"write_to_movie": False, "quiet": True},
            show_animation_progress=False,
        )
        s.window = _InnerWindowProxy(s)
        s.build()
        mob = Sprite.from_scene(
            KeyScaleScene,
            height=8.0,
            camera_config={"resolution": (160, 90), "fps": 30},
        )
        s.add(mob)

        # Advance 1.1s so KeyScaleScene.construct() finishes ShowCreation(c) and sets self.c
        for _ in range(33):
            s.update_frame(1 / 30)
        self.assertIsNotNone(mob.scene.c)
        initial_width = mob.scene.c.get_width()

        # Pressing 's' triggers self.play(self.c.animate.scale(1.2)) non-blockingly
        s.on_key_press(ord("s"), 0)
        self.assertAlmostEqual(mob.scene.c.get_width(), initial_width, places=4)

        # Advancing halfway (~0.5s) scales partway
        for _ in range(15):
            s.update_frame(1 / 30)
        mid_width = mob.scene.c.get_width()
        self.assertGreater(mid_width, initial_width)
        self.assertLess(mid_width, initial_width * 1.2)

        # Advancing remaining ~0.6s completes scale(1.2)
        for _ in range(18):
            s.update_frame(1 / 30)
        self.assertAlmostEqual(mob.scene.c.get_width(), initial_width * 1.2, places=4)

    def test_vfx_glow_preserved_on_transparent_background(self):
        class TransparentGlowScene(Scene):
            def construct(self):
                self.camera.background_rgba = color_to_rgba(BLACK, 0)
                c = Circle(radius=1.0, color=RED)
                c.add_vfx(Glow(intensity=1.0, radius=15.0))
                self.add(c)

        vid = VideoMobject.from_scene(
            TransparentGlowScene,
            height=8.0,
            camera_config={"resolution": (160, 90), "fps": 30},
        )
        outer = Scene(
            window=None,
            camera_config={"resolution": (160, 90), "fps": 30},
            file_writer_config={"write_to_movie": False, "quiet": True},
            show_animation_progress=False,
        )
        outer.add(vid)
        outer.camera.capture(*outer.mobjects)
        outer_img = np.frombuffer(outer.camera.get_frame_bytes(), dtype=np.uint8).reshape((90, 160, 4))
        # Glow halo should be visible around the circle in the outer scene
        self.assertGreater(np.sum(outer_img[..., 0] > 10), 500)

    def test_interactive_selection_does_not_corrupt_inner_vmobjects(self):
        from manimlib.scene.interactive_scene import InteractiveScene

        class InnerBoxScene(Scene):
            def construct(self):
                self.camera.background_rgba = color_to_rgba(BLACK, 0)
                sq = Square(side_length=2.5, fill_color=BLUE, fill_opacity=1.0, stroke_width=0)
                sq.shift(LEFT * 2)
                self.add(sq)

        outer = InteractiveScene(
            window=None,
            camera_config={"resolution": (320, 180), "fps": 30},
            file_writer_config={"write_to_movie": False, "quiet": True},
            show_animation_progress=False,
        )
        outer.setup()
        vid = VideoMobject.from_scene(
            InnerBoxScene,
            height=8.0,
            camera_config={"resolution": (320, 180), "fps": 30},
        )
        outer.add(vid)
        outer.update_frame(1 / 30)
        before_inner = vid.get_pixels().copy()

        # Simulate holding 's' and moving the mouse (adds selection_rectangle & crosshair VMobjects)
        outer.on_key_press(ord("s"), 0)
        outer.on_mouse_motion(np.array([1.0, 1.0, 0.0]), np.array([0.0, 0.0, 0.0]))
        outer.update_frame(1 / 30)
        outer.on_mouse_motion(np.array([2.5, -1.0, 0.0]), np.array([1.5, -2.0, 0.0]))
        outer.update_frame(1 / 30)
        outer.on_key_release(ord("s"), 0)
        outer.update_frame(1 / 30)
        outer.update_frame(1 / 30)

        self.assertIn(vid, outer.selection)
        after_inner = vid.get_pixels()
        self.assertTrue(np.array_equal(before_inner, after_inner))


if __name__ == "__main__":
    unittest.main()
