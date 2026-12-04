import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from manimlib.window import Window


class BrowserWheelTrackingTests(unittest.TestCase):
    def test_dom_wheel_forwards_to_on_wheel_and_prevents_default(self):
        listeners = []

        class FakeCanvasElement:
            def addEventListener(self, event_type, callback, options=None):
                listeners.append((event_type, callback, options))

        fake_js = types.ModuleType("js")
        fake_js.Object = SimpleNamespace(fromEntries="fromEntries")
        fake_js.window = SimpleNamespace(devicePixelRatio=2.0)

        fake_pyodide = types.ModuleType("pyodide")
        fake_pyodide_ffi = types.ModuleType("pyodide.ffi")
        fake_pyodide_ffi.create_proxy = lambda fn: fn

        def fake_to_js(value, dict_converter=None):
            return {"value": value, "dict_converter": dict_converter}

        fake_pyodide_ffi.to_js = fake_to_js

        win = Window.__new__(Window)
        win.canvas = SimpleNamespace(_canvas_element=FakeCanvasElement())
        received = []
        win.on_wheel = lambda ev: received.append(ev)

        with patch.dict(
            sys.modules,
            {
                "js": fake_js,
                "pyodide": fake_pyodide,
                "pyodide.ffi": fake_pyodide_ffi,
            },
        ):
            win._install_browser_wheel_tracking()

            self.assertEqual(len(listeners), 1)
            event_type, callback, options = listeners[0]
            self.assertEqual(event_type, "wheel")
            self.assertEqual(options, {"value": {"passive": False}, "dict_converter": "fromEntries"})

            prevented = []
            callback(SimpleNamespace(
                altKey=False,
                deltaMode=0,
                offsetX=120.0,
                offsetY=80.0,
                deltaX=0.0,
                deltaY=-200.0,
                preventDefault=lambda: prevented.append(True),
            ))
            self.assertEqual(prevented, [True])
            self.assertEqual(len(received), 1)
            self.assertEqual(received[0]["x"], 120.0)
            self.assertEqual(received[0]["y"], 80.0)
            self.assertAlmostEqual(received[0]["dx"], 0.0)
            self.assertAlmostEqual(received[0]["dy"], -100.0)

            # Line delta mode with altKey pressed should not call preventDefault
            callback(SimpleNamespace(
                altKey=True,
                deltaMode=1,
                offsetX=10.0,
                offsetY=20.0,
                deltaX=1.0,
                deltaY=3.0,
                preventDefault=lambda: prevented.append(True),
            ))
            self.assertEqual(prevented, [True])
            self.assertEqual(len(received), 2)
            self.assertAlmostEqual(received[1]["dx"], 16.0)
            self.assertAlmostEqual(received[1]["dy"], 48.0)

    def test_on_wheel_dispatches_on_mouse_scroll(self):
        dispatched = []
        win = Window.__new__(Window)
        win.scene = object()
        win.undrawn_event = False
        win.event_point = lambda ev: np.array([1.0, 2.0, 0.0])
        win.pixel_coords_to_space_coords = lambda dx, dy, relative=False: np.array([dx * 0.1, dy * 0.1, 0.0])
        win._dispatch_scene_event = lambda name, *args: dispatched.append((name, args))

        win.on_wheel({"x": 50.0, "y": 60.0, "dx": 0.0, "dy": -100.0})

        self.assertTrue(win.undrawn_event)
        self.assertEqual(len(dispatched), 1)
        name, args = dispatched[0]
        self.assertEqual(name, "on_mouse_scroll")
        np.testing.assert_allclose(args[0], [1.0, 2.0, 0.0])
        np.testing.assert_allclose(args[1], [0.0, -0.1, 0.0])
        self.assertAlmostEqual(args[2], 0.0)
        self.assertAlmostEqual(args[3], -1.0)

    def test_emscripten_dispatch_awaits_result_without_create_task(self):
        import inspect
        from collections import deque

        log = []

        class _YieldOnce:
            def __await__(self):
                yield

        def _drive(coro):
            try:
                while True:
                    coro.send(None)
            except StopIteration as stop:
                return stop.value

        class FakeScene:
            def __init__(self, win):
                self.window = win
                self.timeline = None
                self.recorder = None

            async def on_key_press(self, key, mods):
                log.append(("start", key))
                await _YieldOnce()
                log.append(("end", key))
                return key

        win = Window.__new__(Window)
        win.scene = FakeScene(win)
        win.pressed_keys = set()
        win._pending_browser_events = deque()
        win._draining_browser_events = False
        win.undrawn_event = False

        with patch("sys.platform", "emscripten"), patch(
            "asyncio.create_task",
            side_effect=AssertionError("create_task must not be called"),
        ):
            coro = win._dispatch_scene_event("on_key_press", 115, 0)
            self.assertTrue(inspect.isawaitable(coro))
            res = _drive(coro)
            self.assertEqual(res, 115)
            self.assertEqual(log, [("start", 115), ("end", 115)])

            log.clear()
            win.on_key_down({"key": "a", "modifiers": ()})
            win.on_key_down({"key": "b", "modifiers": ()})
            _drive(win.drain_events_async())
            self.assertEqual(
                log,
                [("start", ord("a")), ("end", ord("a")), ("start", ord("b")), ("end", ord("b"))],
            )


if __name__ == "__main__":
    unittest.main()
