"""
Things a scene does on its own clock while the code that builds it goes on: animations played in
the background, and calls made at a given moment, a word of the narration say.

    voice = self.add_sound("overview1.wav", voice=True)
    spin = self.play_background(Rotate(gear, TAU, run_time=6))   # turns while the rest goes on
    self.play(Write(title))                                      # ...this plays meanwhile
    self.schedule(voice.at("clave"), lambda: self.add(star))     # in, right as it is said
    self.play_background(Flash(star), at=voice.at("clave"))      # same moment, an animation
    self.wait_for_word("clave")                                  # or wait for it, then go on
    spin.wait()                                                  # till the gear is done

Tasks move whenever the scene's clock does: during play, wait, and in a window while it is held.
Each frame, a background animation is put where it should be by then, before the animations
played in the foreground and the mobjects' updaters, which have the last word on whatever they
move too. A call is made at its very moment rather than at the frame after: the scene's clock
reads that moment while it runs, so that a sound it adds starts there, to the sample. A call
can add, remove and change mobjects, add sounds and play more in the background, but not play
or wait itself, the scene being in the middle of a frame.

When animations are skipped the clock jumps a whole animation at once, and everything due in
between happens at the jump, the calls still each at their own moment.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable
    from manimlib.animation.animation import Animation
    from manimlib.scene.scene import Scene

__all__ = ["SceneTask", "ScheduledCall", "BackgroundAnimation"]


class SceneTask(object):
    """
    Something the scene does on its own clock from `start`, see the module's docstring. A new
    kind of task says what it does in `advance`, which is handed where the clock now is,
    `start` or later, every time it moves until the task is done.
    """

    def __init__(self, scene: Scene, start: float):
        self.scene = scene
        self.start = float(start)
        self.done = False
        self.cancelled = False

    @property
    def end(self) -> float:
        """When it is over, on the scene's clock"""
        return self.start

    def advance(self, time: float) -> None:
        self.done = True

    def cancel(self) -> SceneTask:
        """Stops it where it is: what it has done stays done, nothing more happens"""
        self.cancelled = True
        self.done = True
        return self

    def wait(self, note: str | None = None) -> SceneTask:
        """Waits until it is over"""
        self.scene.wait_until(self.end, note=note)
        return self

    async def wait_async(self, note: str | None = None) -> SceneTask:
        """wait, without blocking the browser"""
        await self.scene.wait_until_async(self.end, note=note)
        return self

    def __repr__(self) -> str:
        state = "cancelled" if self.cancelled else "done" if self.done else "pending"
        return f"<{type(self).__name__} at {self.start:.3f}s, {state}>"


class ScheduledCall(SceneTask):
    """`function` called once, at `start`, see Scene.schedule"""

    def __init__(self, scene: Scene, start: float, function: Callable[[], object]):
        super().__init__(scene, start)
        self.function = function

    def advance(self, time: float) -> None:
        self.done = True
        self.function()


class BackgroundAnimation(SceneTask):
    """
    Animations played from `start` while the scene goes on, each as long as it is, see
    Scene.play_background. Each is begun at `start` and finished, cleaned up from the scene as
    play would, at its own end.
    """

    def __init__(self, scene: Scene, start: float, animations: list[Animation]):
        super().__init__(scene, start)
        self.animations = list(animations)
        self.begun = False
        self.finished: set[int] = set()
        self.last_time = self.start

    @property
    def end(self) -> float:
        return self.start + max((a.get_run_time() for a in self.animations), default=0.0)

    def advance(self, time: float) -> None:
        if not self.begun:
            self.scene.begin_animations(self.animations)
            self.begun = True
        dt = max(time - self.last_time, 0.0)
        self.last_time = time
        elapsed = time - self.start
        frame_rate = self.scene.camera.fps
        for i, animation in enumerate(self.animations):
            if i in self.finished:
                continue
            run_time = animation.get_run_time()
            if run_time <= 0 or elapsed >= run_time:
                animation.finish()
                animation.clean_up_from_scene(self.scene)
                self.finished.add(i)
                continue
            animation.update_reference_mobjects(dt, frame_rate=frame_rate)
            animation.interpolate(elapsed / run_time)
        if len(self.finished) == len(self.animations):
            self.done = True

    def finish(self) -> BackgroundAnimation:
        """Puts every animation at its end now, as if it had played out, and stops"""
        if not self.done:
            if not self.begun:
                self.scene.begin_animations(self.animations)
                self.begun = True
            for i, animation in enumerate(self.animations):
                if i not in self.finished:
                    animation.finish()
                    animation.clean_up_from_scene(self.scene)
                    self.finished.add(i)
            self.done = True
        return self


def run_tasks(scene: Scene, tasks: list[SceneTask], t0: float, t1: float) -> None:
    """
    Moves `tasks` on as the scene's clock goes from `t0` to `t1`: every call due by then made at
    its own moment, in order, the clock reading that moment while it is; then every animation
    put where it should be at `t1`. Tasks added meanwhile which are due by `t1` are run too.
    """
    ran: set[int] = set()
    try:
        while True:
            due = [
                task for task in tasks
                if not task.done and task.start <= t1 + 1e-9
                and (id(task) not in ran or not isinstance(task, ScheduledCall))
            ]
            calls = sorted(
                (task for task in due if isinstance(task, ScheduledCall)),
                key=lambda task: task.start,
            )
            if calls:
                task = calls[0]
                ran.add(id(task))
                scene.time = min(max(task.start, t0), t1)
                scene._in_task = True
                try:
                    task.advance(scene.time)
                finally:
                    scene._in_task = False
                continue
            others = [task for task in due if id(task) not in ran]
            if not others:
                break
            scene.time = t1
            for task in others:
                ran.add(id(task))
                if not task.done:
                    task.advance(t1)
    finally:
        scene.time = t1
        tasks[:] = [task for task in tasks if not task.done]
