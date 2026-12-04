from __future__ import annotations

from collections import deque
import inspect
import sys

import numpy as np
import wgpu

if sys.platform == "emscripten":
    from rendercanvas.pyodide import PyodideRenderCanvas
else:
    import glfw
    from rendercanvas.glfw import RenderCanvas

from manimlib.constants import ASPECT_RATIO
from manimlib.constants import DEFAULT_RESOLUTION
from manimlib.constants import FRAME_SHAPE
from manimlib.event_keys import Keys
from manimlib.event_keys import Mods
from manimlib.renderer.gpu import Gpu
from manimlib.renderer.gpu import prefer_vulkan
from manimlib.renderer.shader_source import read_shader_file

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Optional, Sequence
    from manimlib.scene.scene import Scene


# The canvas names a key the way a browser does, manim names it after event_keys.py, and this
# is where the two meet. A key which types something needs no entry, being named by what it
# types in both.
KEY_NAMES: dict[str, int] = {
    "Backspace": Keys.BACKSPACE,
    "Tab": Keys.TAB,
    "Enter": Keys.ENTER,
    "Escape": Keys.ESCAPE,
    "Delete": Keys.DELETE,
    "ArrowLeft": Keys.LEFT,
    "ArrowRight": Keys.RIGHT,
    "ArrowUp": Keys.UP,
    "ArrowDown": Keys.DOWN,
    "Shift": Keys.SHIFT,
    "Control": Keys.CTRL,
    "Alt": Keys.ALT,
    "Meta": Keys.CMD,
    "Home": Keys.HOME,
    "End": Keys.END,
}
MOD_NAMES: dict[str, int] = {
    "Shift": Mods.SHIFT,
    "Control": Mods.CTRL,
    "Alt": Mods.ALT,
    "Meta": Mods.CMD,
}
# A wheel is reported in hundredths of a notch, where scroll_sensitivity expects whole ones
WHEEL_NOTCH = 100.0
# The shader which puts a finished frame on the surface, see Window.present
PRESENT_SHADER = "present.wgsl"
# Where the corner named by a position string sits along each edge of the monitor
POSITION_STEPS = {"L": 0.0, "U": 0.0, "O": 0.5, "R": 1.0, "D": 1.0}


def to_key(name: str) -> Optional[int]:
    """
    manim's name for a key, or None for one it has no name for, which is every key nothing
    can be bound to. A letter comes back the same whether or not shift was held, so that a
    binding tested while shift is down still matches.
    """
    if name in KEY_NAMES:
        return KEY_NAMES[name]
    return ord(name.lower()) if len(name) == 1 else None


def to_mods(names: Sequence[str]) -> int:
    return sum(MOD_NAMES.get(name, 0) for name in names)


class Window(object):
    """
    Where a scene is previewed: somewhere to show a finished frame, and where mouse and key
    events come from.

    manim drives its own loop, self.wait and self.embed being that loop, so a frame is asked
    for whenever the scene says rather than from a callback the canvas decides when to call.
    What the canvas is left to own is the surface, kept configured through resizes and whatever
    the display's scale factor is, and the presenting of a texture onto it.

    That canvas is rendercanvas's glfw one, over a glfw window this reaches for directly in the
    two places a canvas offers no say, see glfw_window.
    """

    def __init__(
        self,
        scene: Optional[Scene] = None,
        position_string: str = "UR",
        monitor_index: int = 1,
        full_screen: bool = False,
        size: Optional[tuple[int, int]] = None,
        position: Optional[tuple[int, int]] = None,
        canvas_id: str = "canvas",
        adapter=None,
        device=None,
    ):
        self.scene: Optional[Scene] = None
        # PyodideRenderCanvas accepts either an element id or the actual DOM canvas.
        self.canvas_id = canvas_id if isinstance(canvas_id, str) else "manim-canvas"
        self.frame_view = None
        self.pressed_keys: set[int] = set()
        self._pending_browser_events: deque[tuple[str, tuple]] = deque()
        self._draining_browser_events: bool = False
        self.pointer_position = np.zeros(2)
        self.undrawn_event = True
        self.render_size = DEFAULT_RESOLUTION if sys.platform == "emscripten" else None

        # In the browser, no size means the page sizes the canvas itself, see
        # follow_canvas_attributes
        self.follows_canvas_attributes = sys.platform == "emscripten" and size is None
        self.attribute_size: Optional[tuple[int, int]] = None

        if sys.platform == "emscripten":
            self.canvas = PyodideRenderCanvas(canvas_id, size=size, update_mode="manual")
            if self.follows_canvas_attributes:
                self.follow_canvas_attributes()
            self.canvas.request_draw(self.draw)
            self.context = self.canvas.get_context("wgpu")
            self.gpu = Gpu(adapter=adapter, device=device)
            self.configure()
            self._install_browser_pointer_tracking()
            self._install_browser_keyboard_tracking()
            self._install_browser_wheel_tracking()
        else:
            # Asking about monitors needs glfw started, which creating the canvas would otherwise
            # be what did
            glfw.init()
            # Before the canvas, whose context is what would otherwise create wgpu's instance
            prefer_vulkan()
            monitor = self.get_monitor(monitor_index)
            self.canvas = RenderCanvas(
                size=size or self.get_default_size(monitor, full_screen),
                update_mode="manual",
            )
            self.canvas.request_draw(self.draw)
            self.context = self.canvas.get_context("wgpu")
            self.gpu = Gpu()
            self.configure()
            glfw.set_window_attrib(self.glfw_window, glfw.AUTO_ICONIFY, glfw.FALSE)
            if full_screen:
                self.set_fullscreen(True, monitor=monitor)
            else:
                glfw.set_window_pos(self.glfw_window, *(
                    position or self.get_position(monitor, position_string)
                ))

        event_handlers = [
            ("pointer_move", self.on_pointer_move),
            ("pointer_down", self.on_pointer_down),
            ("pointer_up", self.on_pointer_up),
            ("key_down", self.on_key_down),
            ("key_up", self.on_key_up),
            ("resize", self.on_resize),
            ("close", self.on_close),
        ]
        if sys.platform != "emscripten":
            event_handlers.append(("wheel", self.on_wheel))
        for event_type, handler in event_handlers:
            self.canvas.add_event_handler(handler, event_type)

        if scene:
            self.init_for_scene(scene)

    @classmethod
    async def create_for_pyodide(cls, canvas_id: str = "canvas", **kwargs):
        if sys.platform != "emscripten":
            raise RuntimeError("create_for_pyodide() is only available in Pyodide.")

        from pyodide.ffi import jsnull

        adapter = kwargs.pop("adapter", None)
        if adapter is None:
            adapter = await wgpu.gpu.request_adapter_async(power_preference="high-performance")
            if adapter is None or adapter is jsnull:
                raise RuntimeError(
                    "WebGPU is not available in this browser. "
                    "A WebGPU-capable browser is required to run ManimGL."
                )

        device = kwargs.pop("device", None)
        if device is None:
            from manimlib.renderer.gpu import preferred_device_limits
            limits = preferred_device_limits(adapter)
            try:
                device = (
                    await adapter.request_device_async(required_limits=limits)
                    if limits
                    else await adapter.request_device_async()
                )
            except Exception:
                device = await adapter.request_device_async()
            if device is None or device is jsnull:
                raise RuntimeError(
                    "WebGPU could not create a device in this browser. "
                    "Check that WebGPU is enabled and that the device is supported."
                )

        return cls(canvas_id=canvas_id, adapter=adapter, device=device, **kwargs)

    @property
    def glfw_window(self):
        """
        The window itself, for the two things a canvas offers no way to say: where on which
        monitor it opens, and that it should take focus.
        """
        if sys.platform == "emscripten":
            raise AttributeError("Pyodide windows do not have a GLFW window.")
        return self.canvas._window

    def init_for_scene(self, scene: Scene) -> None:
        """
        Resets the state and updates the scene associated to this window.

        This is necessary when we want to reuse an *existing* window after a
        `scene.reload()` was requested, which will create new scene instances.
        """
        self.pressed_keys.clear()
        self._pending_browser_events.clear()
        self._draining_browser_events = False
        self.undrawn_event = True
        self.scene = scene
        self.canvas.set_title(str(scene))

    def configure(self) -> None:
        """
        Points the surface at the device whose frames it will be showing.

        A surface can be configured for one device only, and a window outlives the scenes
        shown in it, so the device belongs to the window rather than to any of them: a scene
        previewed here draws through this one, see Camera.init_renderer. A scene which is
        being written to file rather than shown brings its own.

        The plain form of whatever format the surface prefers, never the sRGB one. Writing to
        an sRGB target gamma encodes what the shader returned, and a frame here already holds
        the color it means: encoding again lightens everything and washes it out.
        """
        self.device = self.gpu.device
        preferred = self.context.get_preferred_format(self.gpu.adapter)
        self.format = preferred.removesuffix("-srgb")
        self.context.configure(device=self.device, format=self.format)
        self.init_present_resources()

    def _install_browser_keyboard_tracking(self) -> None:
        """Forward keyboard events from the detached popup canvas into ManimGL."""
        from pyodide.ffi import create_proxy, to_js

        canvas = getattr(self.canvas, "_canvas_element", None)
        if canvas is None:
            return

        def modifiers(event):
            result = []
            if event.shiftKey:
                result.append("Shift")
            if event.ctrlKey:
                result.append("Control")
            if event.altKey:
                result.append("Alt")
            if event.metaKey:
                result.append("Meta")
            return result

        def key_down(event):
            if event.key in ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", " ", "Tab"):
                event.preventDefault()
            self.on_key_down({"key": event.key, "modifiers": modifiers(event)})

        def key_up(event):
            self.on_key_up({"key": event.key, "modifiers": modifiers(event)})

        def focus_canvas(_event):
            try:
                canvas.focus(to_js({"preventScroll": True}))
            except Exception:
                canvas.focus()

        def focus_canvas_on_hover(event):
            if getattr(event, "buttons", 0):
                return
            doc = getattr(canvas, "ownerDocument", None)
            if doc is not None:
                backdrop = doc.getElementById("ui-modal-backdrop")
                if backdrop is not None and backdrop.classList.contains("open"):
                    return
            focus_canvas(event)

        def blur_canvas_on_leave(_event):
            doc = getattr(canvas, "ownerDocument", None)
            if doc is None or getattr(doc, "activeElement", None) == canvas:
                canvas.blur()

        def release_pressed_keys(_event):
            if not self.pressed_keys:
                return
            held = list(self.pressed_keys)
            self.pressed_keys.clear()
            if self.scene:
                for key in held:
                    self._queue_or_dispatch_scene_event("on_key_release", key, 0)

        # Keep the proxies alive for as long as the window exists. The canvas belongs
        # to the popup document, while Pyodide and rendercanvas were created by the opener.
        self._browser_key_down_proxy = create_proxy(key_down)
        self._browser_key_up_proxy = create_proxy(key_up)
        self._browser_canvas_focus_proxy = create_proxy(focus_canvas)
        self._browser_canvas_hover_focus_proxy = create_proxy(focus_canvas_on_hover)
        self._browser_canvas_leave_blur_proxy = create_proxy(blur_canvas_on_leave)
        self._browser_canvas_blur_proxy = create_proxy(release_pressed_keys)
        canvas.addEventListener("keydown", self._browser_key_down_proxy)
        canvas.addEventListener("keyup", self._browser_key_up_proxy)
        canvas.addEventListener("pointerdown", self._browser_canvas_focus_proxy, True)
        canvas.addEventListener("click", self._browser_canvas_focus_proxy, True)
        canvas.addEventListener("pointerenter", self._browser_canvas_hover_focus_proxy)
        canvas.addEventListener("pointerleave", self._browser_canvas_leave_blur_proxy)
        canvas.addEventListener("blur", self._browser_canvas_blur_proxy)

    def _install_browser_wheel_tracking(self) -> None:
        """Forward wheel events from the browser canvas directly into ManimGL.

        rendercanvas ignores wheel events unless its hidden internal input has
        DOM focus, which prevents scrolling when the canvas itself (or another
        element in the editor) holds focus. Listening on the canvas directly
        keeps on_mouse_scroll working whenever the pointer scrolls over it.
        """
        from js import Object, window as js_window
        from pyodide.ffi import create_proxy, to_js

        canvas = getattr(self.canvas, "_canvas_element", None)
        if canvas is None:
            return

        def on_dom_wheel(event):
            if not getattr(event, "altKey", False):
                event.preventDefault()

            dpr = float(getattr(js_window, "devicePixelRatio", 1.0) or 1.0)
            delta_mode = int(getattr(event, "deltaMode", 0) or 0)
            if delta_mode == 1:
                scale = 16.0
            elif delta_mode == 2:
                scale = 600.0
            else:
                scale = 1.0 / dpr

            self.on_wheel({
                "x": float(getattr(event, "offsetX", 0.0)),
                "y": float(getattr(event, "offsetY", 0.0)),
                "dx": float(getattr(event, "deltaX", 0.0)) * scale,
                "dy": float(getattr(event, "deltaY", 0.0)) * scale,
                "buttons": (),
                "modifiers": (),
            })

        self._browser_wheel_proxy = create_proxy(on_dom_wheel)
        canvas.addEventListener(
            "wheel",
            self._browser_wheel_proxy,
            to_js({"passive": False}, dict_converter=Object.fromEntries),
        )

    def _install_browser_pointer_tracking(self) -> None:
        """Track viewport pointer coordinates independently of rendercanvas's offsetX/Y."""
        from js import eval

        eval(
            """
            (() => {
                const canvas = window.__manimCanvasElement || document.getElementById(%r);
                if (!canvas || canvas.__manimPointerTrackingInstalled) {
                    return;
                }

                // Where the canvas is shown, measured afresh with every event rather than
                // kept: the page may resize or move it without the window resizing, as on
                // going full screen, where the canvas is refitted only after the window's
                // resize has come and gone, and a kept rectangle would then be the old one
                const update = (event) => {
                    const rect = canvas.getBoundingClientRect();
                    canvas.__manimPointer = {
                        clientX: event.clientX,
                        clientY: event.clientY,
                        left: rect.left,
                        top: rect.top,
                        width: rect.width,
                        height: rect.height,
                    };
                };

                for (const type of ["pointermove", "pointerdown", "pointerup", "wheel"]) {
                    canvas.addEventListener(type, update, true);
                }
                canvas.__manimPointerTrackingInstalled = true;
            })();
            """ % self.canvas_id
        )

    def get_size(self) -> tuple[int, int]:
        """How many pixels there are to draw, which is not the size in screen coordinates."""
        return self.canvas.get_physical_size()

    def show(self, frame_view) -> None:
        """
        Puts a finished frame on screen. The canvas presents whatever its draw function drew,
        so the frame is handed over and then asked for.
        """
        self.frame_view = frame_view
        self.sync_canvas_attributes()
        width, height = self.get_size()
        if width > 0 and height > 0:
            self.canvas.force_draw()
            if sys.platform == "emscripten":
                # Snapshot the completed WebGPU canvas as a VideoFrame after
                # rendercanvas has completed its draw/present cycle.
                from js import window
                capture_frame = getattr(window, "__manimCaptureWebGPUFrame", None)
                if capture_frame:
                    capture_frame()
        self.undrawn_event = False
        self.poll_events()

    def draw(self) -> None:
        width, height = self.get_size()
        if width <= 0 or height <= 0:
            return
        self.present(self.context.get_current_texture().create_view())

    def init_present_resources(self) -> None:
        """What a finished frame is read through on its way to the surface, made once"""
        self.present_layout = self.device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": wgpu.TextureSampleType.float}},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
             "sampler": {"type": wgpu.SamplerBindingType.filtering}},
        ])
        # Smoothly, since a window is rarely exactly the size of the frame drawn for it
        self.present_sampler = self.device.create_sampler(
            mag_filter=wgpu.FilterMode.linear, min_filter=wgpu.FilterMode.linear,
        )
        module = self.gpu.module(read_shader_file(PRESENT_SHADER))
        self.present_pipeline = self.device.create_render_pipeline(
            layout=self.device.create_pipeline_layout(
                bind_group_layouts=[self.present_layout],
            ),
            vertex={"module": module, "entry_point": "vs_main"},
            fragment={
                "module": module,
                "entry_point": "fs_main",
                "targets": [{"format": self.format}],
            },
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        self._present_bind_group = None
        self._present_frame_view = None

    def present(self, target_view) -> None:
        """
        Draws the finished frame onto what the surface gave us, stretched to fill it, see
        shaders/present.wgsl. A pass of its own, the two textures differing in size and format.
        """
        if self.frame_view is None:
            return
        if (
            getattr(self, "_present_bind_group", None) is None
            or getattr(self, "_present_frame_view", None) is not self.frame_view
        ):
            self._present_frame_view = self.frame_view
            self._present_bind_group = self.device.create_bind_group(
                layout=self.present_layout,
                entries=[
                    {"binding": 0, "resource": self.frame_view},
                    {"binding": 1, "resource": self.present_sampler},
                ],
            )
        bind_group = self._present_bind_group
        encoder = self.device.create_command_encoder()
        render_pass = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": wgpu.LoadOp.clear,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0.0, 0.0, 0.0, 1.0),
        }])
        render_pass.set_pipeline(self.present_pipeline)
        render_pass.set_bind_group(0, bind_group)
        render_pass.draw(3)
        render_pass.end()
        self.gpu.queue.submit([encoder.finish()])

    def poll_events(self) -> None:
        """
        Hands whatever the window has to say to the handlers below, and notices if it has been
        closed. A canvas would do this from its own loop, which manim does not run.
        """
        self.sync_canvas_attributes()
        self.canvas._process_events()

    async def drain_events_async(self) -> None:
        """Await queued browser scene input callbacks sequentially in FIFO order."""
        pending = getattr(self, "_pending_browser_events", None)
        if not pending or getattr(self, "_draining_browser_events", False):
            return
        self._draining_browser_events = True
        try:
            while pending:
                if self.scene is None or getattr(self.scene, "window", None) is None:
                    pending.clear()
                    break
                method_name, args = pending.popleft()
                result = self._dispatch_scene_event(method_name, *args)
                if inspect.isawaitable(result):
                    await result
        finally:
            self._draining_browser_events = False

    async def poll_events_async(self) -> None:
        """Poll canvas events and asynchronously await any queued browser scene callbacks."""
        self.poll_events()
        await self.drain_events_async()

    def follow_canvas_attributes(self) -> None:
        """
        Leaves the canvas's size to the page, which sets it through the element's width and
        height attributes, and draws that many pixels, displayed one to one.

        Left to itself, rendercanvas sizes the canvas from how large CSS lays it out, writing
        a width and height into its style where there are none, and sets the attributes from
        that. Here it is the other way about, so its watch over the layout is taken off, and
        it is told the size each time the attributes are found to have changed, see
        sync_canvas_attributes.
        """
        view = self.canvas._js_view
        view._resizeObserver.disconnect()
        # What the watch would have said on seeing a size, that the canvas has one, which
        # together with being on screen is what makes it count as visible
        view._updateVisibleBitmask(2, True)
        self.sync_canvas_attributes()

    def sync_canvas_attributes(self) -> None:
        """
        Where the page sizes the canvas, tells rendercanvas of any change to it. Changing
        either attribute clears what the canvas shows, so it also counts as something still to
        be drawn, see has_undrawn_event.
        """
        if not self.follows_canvas_attributes:
            return
        element = self.canvas._canvas_element
        if element is None:
            return
        size = (int(element.width), int(element.height))
        if size == self.attribute_size or 0 in size:
            return
        self.attribute_size = size
        self.canvas._on_resize(*size, 1.0)
        self.note_event()

    @property
    def is_closing(self) -> bool:
        return self.canvas.get_closed()

    def has_undrawn_event(self) -> bool:
        return self.undrawn_event

    def is_key_pressed(self, key: int) -> bool:
        return key in self.pressed_keys

    def focus(self) -> None:
        if sys.platform == "emscripten":
            return
        glfw.focus_window(self.glfw_window)

    def set_fullscreen(self, full_screen: bool = True, monitor=None, monitor_index: int = 0) -> None:
        if sys.platform == "emscripten":
            return
        win = self.glfw_window
        if monitor is None:
            monitor = self.get_monitor(monitor_index) or glfw.get_primary_monitor()
        if full_screen and monitor is not None:
            mx, my = glfw.get_monitor_pos(monitor)
            mode = glfw.get_video_mode(monitor)
            glfw.set_window_attrib(win, glfw.DECORATED, glfw.FALSE)
            glfw.set_window_attrib(win, glfw.AUTO_ICONIFY, glfw.FALSE)
            glfw.set_window_pos(win, mx, my)
            glfw.set_window_size(win, mode.size.width, mode.size.height)
        else:
            glfw.set_window_attrib(win, glfw.DECORATED, glfw.TRUE)

    def destroy(self) -> None:
        self.scene = None
        pending = getattr(self, "_pending_browser_events", None)
        if pending is not None:
            pending.clear()
        if sys.platform != "emscripten":
            self.canvas.close()

    # Where it opens

    def get_monitor(self, index: int):
        monitors = glfw.get_monitors()
        return monitors[min(index, len(monitors) - 1)] if monitors else None

    def get_monitor_area(self, monitor) -> tuple[int, int, int, int]:
        """Where the monitor's usable area is and how big it is, in screen coordinates"""
        if monitor is None:
            return (0, 0, 1920, 1080)
        return glfw.get_monitor_workarea(monitor)

    def get_default_size(self, monitor, full_screen: bool) -> tuple[int, int]:
        _, _, width, _ = self.get_monitor_area(monitor)
        if not full_screen:
            width //= 2
        return (width, int(width / ASPECT_RATIO))

    def get_position(self, monitor, position_string: str) -> tuple[int, int]:
        """
        Which corner of the monitor to open in, named by a pair of characters as in UR for
        upper right or OO for the middle, see the window section of default_config.yml.
        """
        left, top, width, height = self.get_monitor_area(monitor)
        size = self.canvas.get_logical_size()
        return (
            int(left + POSITION_STEPS[position_string[1]] * (width - size[0])),
            int(top + POSITION_STEPS[position_string[0]] * (height - size[1])),
        )

    # Events, translated and handed to the scene

    def note_event(self) -> None:
        self.undrawn_event = True

    def pixel_coords_to_space_coords(
        self,
        px: float,
        py: float,
        relative: bool = False
    ) -> np.ndarray:
        """
        Where in the scene a place in the window is, both measuring y upwards from the
        bottom, see event_position for where an event's own way round is undone.
        """
        if self.scene is None or not hasattr(self.scene, "frame"):
            return np.zeros(3)

        pixel_shape = np.array(
            self.render_size if sys.platform == "emscripten" else self.canvas.get_logical_size()
        )
        if np.any(pixel_shape <= 0):
            return np.zeros(3)
        frame = self.scene.frame
        frame_scale = max(float(frame.get_scale()), 1e-8)
        fixed_frame_shape = np.array([
            frame.get_width() / frame_scale,
            frame.get_height() / frame_scale,
        ])

        coords = np.zeros(3)
        coords[:2] = (fixed_frame_shape / pixel_shape) * np.array([px, py])
        if not relative:
            coords[:2] -= 0.5 * fixed_frame_shape
        return frame.from_fixed_frame_point(coords, relative)

    def event_position(self, event: dict) -> np.ndarray:
        """
        Convert browser pointer coordinates to Manim render-pixel coordinates.

        rendercanvas reports offsetX/offsetY. Keep its X/Y scale unchanged;
        browser-specific handling only accounts for the canvas's visual
        position.
        """
        if sys.platform == "emscripten":
            from js import document

            # The canvas may live in the detached popup document. Use the exact
            # element owned by rendercanvas instead of looking it up in the editor DOM.
            canvas = getattr(self.canvas, "_canvas_element", None)
            if canvas is None:
                canvas = document.getElementById(self.canvas_id)
            if canvas is not None:
                pointer = getattr(canvas, "__manimPointer", None)
                if pointer is not None:
                    try:
                        client_y = float(pointer.clientY)
                    except (AttributeError, TypeError, ValueError):
                        client_y = None

                    if client_y is not None:
                        width = float(getattr(pointer, "width", 0) or 0)
                        height = float(getattr(pointer, "height", 0) or 0)
                        if width <= 0 or height <= 0:
                            rect = canvas.getBoundingClientRect()
                            width, height = float(rect.width), float(rect.height)
                        render_width, render_height = self.render_size

                        if width > 0 and height > 0:
                            # Use the visual canvas position to establish the
                            # pointer's local Y coordinate. Keep the same
                            # render-pixel scale; do not derive a new Y scale
                            # from the CSS height.
                            y = (
                                float(event["y"])
                            ) * render_height / height

                            x = (
                                float(event["x"])
                                * render_width
                                / width
                            )
                            return np.array([x, render_height - y])
        _, height = self.canvas.get_logical_size()
        return np.array([event["x"], height - event["y"]])

    def event_point(self, event: dict) -> np.ndarray:
        return self.pixel_coords_to_space_coords(*self.event_position(event))

    def _queue_or_dispatch_scene_event(self, method_name: str, *args):
        """Queue scene events on Pyodide to be awaited sequentially, or dispatch immediately."""
        if sys.platform == "emscripten":
            pending = getattr(self, "_pending_browser_events", None)
            if pending is None:
                pending = self._pending_browser_events = deque()
            pending.append((method_name, args))
            return None
        return self._dispatch_scene_event(method_name, *args)

    def _dispatch_scene_event(self, method_name: str, *args):
        """Dispatch a scene input callback (returns a coroutine on Pyodide)."""
        if sys.platform == "emscripten":
            return self._dispatch_scene_event_async(method_name, *args)
        if self.scene is None or getattr(self.scene, "window", None) is None:
            return None
        # The scene's timeline has first say over its keys and its bar, whatever the scene
        # makes of keys and the mouse, see manimlib.scene.timeline
        timeline = getattr(self.scene, "timeline", None)
        if timeline is not None and timeline.handle_input(method_name, *args):
            self.note_event()
            return None
        # What the event does is told apart from what the scene does meanwhile, for a
        # recording of the window to keep only the former, see manimlib.scene.recording
        recorder = getattr(self.scene, "recorder", None)
        recording = recorder is not None and recorder.recording
        if timeline is not None:
            timeline.before_input()
        if recording:
            recorder.before_input()
        try:
            return getattr(self.scene, method_name)(*args)
        finally:
            if recording:
                recorder.after_input()
            if timeline is not None:
                timeline.after_input()

    async def _dispatch_scene_event_async(self, method_name: str, *args):
        """Dispatch a scene input callback and await its result if awaitable."""
        if self.scene is None or getattr(self.scene, "window", None) is None:
            return None
        timeline = getattr(self.scene, "timeline", None)
        if timeline is not None and timeline.handle_input(method_name, *args):
            self.note_event()
            return None
        recorder = getattr(self.scene, "recorder", None)
        recording = recorder is not None and recorder.recording
        if timeline is not None:
            timeline.before_input()
        if recording:
            recorder.before_input()
        try:
            result = getattr(self.scene, method_name)(*args)
            if inspect.isawaitable(result):
                result = await result
            return result
        finally:
            if recording:
                recorder.after_input()
            if timeline is not None:
                timeline.after_input()

    def on_pointer_move(self, event: dict) -> None:
        self.note_event()
        if self.scene is None:
            return
        position = self.event_position(event)
        movement = position - self.pointer_position
        self.pointer_position = position
        point = self.pixel_coords_to_space_coords(*position)
        d_point = self.pixel_coords_to_space_coords(*movement, relative=True)
        if event["buttons"]:
            # A move with a button held is what manim means by a drag; nothing but the
            # buttons distinguishes the two
            self._queue_or_dispatch_scene_event(
                "on_mouse_drag",
                point, d_point, event["buttons"], to_mods(event["modifiers"]),
            )
        else:
            self._queue_or_dispatch_scene_event("on_mouse_motion", point, d_point)

    def on_pointer_down(self, event: dict) -> None:
        self.note_event()
        if self.scene is None:
            return
        self.pointer_position = self.event_position(event)
        self._queue_or_dispatch_scene_event(
            "on_mouse_press",
            self.event_point(event), event["button"], to_mods(event["modifiers"]),
        )

    def on_pointer_up(self, event: dict) -> None:
        self.note_event()
        if self.scene is None:
            return
        self._queue_or_dispatch_scene_event(
            "on_mouse_release",
            self.event_point(event), event["button"], to_mods(event["modifiers"]),
        )

    def on_wheel(self, event: dict) -> None:
        self.note_event()
        if self.scene is None:
            return
        notches = np.array([event["dx"], event["dy"]]) / WHEEL_NOTCH
        self._queue_or_dispatch_scene_event(
            "on_mouse_scroll",
            self.event_point(event),
            self.pixel_coords_to_space_coords(*notches, relative=True),
            *notches,
        )

    def on_key_down(self, event: dict) -> None:
        self.note_event()
        key = to_key(event["key"])
        if key is None:
            return
        self.pressed_keys.add(key)
        if self.scene:
            self._queue_or_dispatch_scene_event("on_key_press", key, to_mods(event["modifiers"]))

    def on_key_up(self, event: dict) -> None:
        self.note_event()
        key = to_key(event["key"])
        if key is None:
            return
        self.pressed_keys.discard(key)
        if self.scene:
            self._queue_or_dispatch_scene_event("on_key_release", key, to_mods(event["modifiers"]))

    def on_resize(self, event: dict) -> None:
        self.note_event()
        if self.scene:
            self._queue_or_dispatch_scene_event("on_resize", event["width"], event["height"])

    def on_close(self, event: dict) -> None:
        self.note_event()
        if self.scene:
            self._queue_or_dispatch_scene_event("on_close")


if sys.platform == "emscripten":
    async def run_scene_from_class(
        scene_class: type[Scene],
        canvas_id: str,
        size: tuple[int, int] | None = (1920, 1080),
        window: Window | None = None,
        adapter=None,
        device=None,
        **scene_kwargs,
    ) -> Scene:
        """
        Build a Manim scene in an HTML canvas without blocking the caller.

        With a size, the canvas is laid out at that size. With none, the page sizes it itself,
        through its width and height attributes, and may change them while the scene runs,
        see Window.follow_canvas_attributes.
        """
        import asyncio

        if window is None:
            window = await Window.create_for_pyodide(
                canvas_id, size=size, adapter=adapter, device=device
            )
        else:
            previous_task = getattr(window, "_browser_interaction_task", None)
            if previous_task is not None and not previous_task.done():
                previous_task.cancel()
                try:
                    await previous_task
                except asyncio.CancelledError:
                    pass

        # resume_time and resume_view, from the editor running the scene again, carry on from
        # where the last run had got to, see Scene.arrive_at_resume
        scene = scene_class(window=window, **scene_kwargs)

        await scene.build_async()
        if not scene.is_window_closing():
            scene.arrive_at_resume()
            await scene.update_frame_async(force_draw=True)
            scene._browser_interaction_task = asyncio.create_task(
                scene.browser_interaction_loop()
            )
            window._browser_interaction_task = scene._browser_interaction_task
        return scene

