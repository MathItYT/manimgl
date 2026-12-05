from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Composition'

from copy import deepcopy
import inspect

from manimlib.mobject.mobject import _AnimationBuilder
from manimlib.mobject.mobject import Mobject
from manimlib.utils.iterables import remove_list_redundancies
from manimlib.utils.rate_functions import smooth
from manimlib.utils.simple_functions import clip
from manimlib.typing import Duration, UnsignedInt

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Duration, Proportion, RateFunction
    from typing import Callable

    from manimlib.scene.scene import Scene


DEFAULT_ANIMATION_RUN_TIME = 1.0
DEFAULT_ANIMATION_LAG_RATIO = 0


class Animation(object):
    def __init__(
        self,
        mobject: Mobject,
        run_time: Duration = DEFAULT_ANIMATION_RUN_TIME,
        # Tuple of times, between which the animation will run
        time_span: tuple[float, float] | None = None,
        # If 0, the animation is applied to all submobjects at the same time
        # If 1, it is applied to each successively.
        # If 0 < lag_ratio < 1, its applied to each with lagged start times
        lag_ratio: Proportion = DEFAULT_ANIMATION_LAG_RATIO,
        rate_func: RateFunction = smooth,
        name: str = "",
        # Does this animation add or remove a mobject from the screen
        remover: bool = False,
        # What to enter into the update function upon completion
        final_alpha_value: float = 1.0,
        # If set to True, the mobject itself will have its internal updaters called,
        # but the start or target mobjects would not be suspended. To completely suspend
        # updating, call mobject.suspend_updating() before the animation
        suspend_mobject_updating: bool = False,
    ):
        self._validate_input_type(mobject)
        self.mobject = mobject
        self.run_time = run_time
        self.time_span = time_span
        self.rate_func = rate_func
        self.name = name or self.__class__.__name__ + str(self.mobject)
        # Named by whoever made it, rather than after its kind, which is what a scene's
        # timeline calls the play it is in, see Scene._animations_label
        self.has_given_name = bool(name)
        self.remover = remover
        self.final_alpha_value = final_alpha_value
        self.lag_ratio = lag_ratio
        self.suspend_mobject_updating = suspend_mobject_updating

    def _validate_input_type(self, mobject: Mobject) -> None:
        if not isinstance(mobject, Mobject):
            raise TypeError("Animation only works for Mobjects.")

    def __str__(self) -> str:
        return self.name

    @classmethod
    async def create(cls, *args, **kwargs):
        """Asynchronously construct an animation and any awaited arguments."""
        args = await resolve_async(args)
        kwargs = await resolve_async(kwargs)
        return cls(*args, **kwargs)

    def begin(self) -> None:
        # This is called right as an animation is being
        # played.  As much initialization as possible,
        # especially any mobject copying, should live in
        # this method
        if self.time_span is not None:
            start, end = self.time_span
            self.run_time = max(end, self.run_time)
        self.mobject.set_animating_status(True)
        self.starting_mobject = self.create_starting_mobject()
        if self.suspend_mobject_updating:
            self.mobject_was_updating = not self.mobject.updating_suspended
            self.mobject.suspend_updating()
        self.families = list(self.get_all_families_zipped())
        self.prepare_interpolation()
        self.interpolate(0)

    def prepare_interpolation(self) -> None:
        """
        Whatever holds of the two ends for the whole of the animation, settled here rather
        than found again in every blend, see Mobject.prepare_interpolation.

        One which changes its ends after they have been made says so by calling this again,
        see FadeTransform.
        """
        ends = self.get_interpolation_ends()
        if ends is not None:
            self.mobject.prepare_interpolation(*ends)
        # The alpha each family was last put at, see interpolate_mobject
        self.last_sub_alphas = [None] * len(self.families)

    def get_interpolation_ends(self) -> tuple[Mobject, Mobject] | None:
        """
        The two states every blend this animation makes runs between, in the order it blends
        them, or none where it makes no such blend and so has nothing to settle in advance.

        Saying so is the animation's to do rather than something read off the mobjects it
        gathers: those same three may be two ends with the mobject between them, or a mobject
        and two others put to some other use entirely.
        """
        return None

    def finish(self) -> None:
        self.interpolate(self.final_alpha_value)
        self.mobject.turn_off_interpolation_skip()
        self.mobject.set_animating_status(False)
        if self.suspend_mobject_updating and self.mobject_was_updating:
            self.mobject.resume_updating()

    def clean_up_from_scene(self, scene: Scene) -> None:
        if self.is_remover():
            for mob in self.mobject.get_family():
                if getattr(mob, "_sync_volume_with_opacity", False):
                    mob._record_audio_opacity(0.0)
            scene.remove(self.mobject)

    def create_starting_mobject(self) -> Mobject:
        # Keep track of where the mobject starts
        return self.mobject.copy()

    def get_all_mobjects(self) -> tuple[Mobject, Mobject]:
        """
        Ordering must match the ording of arguments to interpolate_submobject
        """
        return self.mobject, self.starting_mobject

    def get_all_families_zipped(self) -> zip[tuple[Mobject]]:
        return zip(*[
            mob.get_family()
            for mob in self.get_all_mobjects()
        ])

    def update_reference_mobjects(self, dt: float, frame_rate: float | None = None) -> None:
        """
        Updates things like starting_mobject, and (for
        Transforms) target_mobject.
        """
        for mob in self.get_reference_mobjects():
            mob.update(dt, frame_rate=frame_rate)

    def get_reference_mobjects(self) -> list[Mobject]:
        """
        Returns mobjects the Animation tracks other than
        self.mobject, e.g. the start and end points of
        interpolation.
        """
        # Remove redundancies for cases like Transform where target and target_copy
        # are the same, which happens when the already align.
        return remove_list_redundancies([
            mob for mob in self.get_all_mobjects()
            if mob is not self.mobject
        ])

    def copy(self):
        return deepcopy(self)

    def update_rate_info(
        self,
        run_time: Duration | None = None,
        rate_func: Callable[[float], float] | None = None,
        lag_ratio: float | None = None,
    ):
        self.run_time = run_time or self.run_time
        self.rate_func = rate_func or self.rate_func
        self.lag_ratio = lag_ratio or self.lag_ratio
        return self

    # Methods for interpolation, the mean of an Animation
    def interpolate(self, alpha: float) -> None:
        self.interpolate_mobject(alpha)

    def update(self, alpha: float) -> None:
        """
        This method shouldn't exist, but it's here to
        keep many old scenes from breaking
        """
        self.interpolate(alpha)

    def time_spanned_alpha(self, alpha: float) -> float:
        if self.time_span is not None:
            start, end = self.time_span
            return clip(alpha * self.run_time - start, 0, end - start) / (end - start)
        return alpha

    def interpolate_mobject(self, alpha: float) -> None:
        t_alpha = self.time_spanned_alpha(alpha)
        n_families = len(self.families)
        if self.lag_ratio == 0:
            sub_alpha = self.rate_func(clip(t_alpha, 0, 1))
            for mobs in self.families:
                self.interpolate_submobject(*mobs, sub_alpha)
        else:
            # A family put at the alpha it was already put at would be put back just where
            # it is: interpolate_submobject works out each from its two ends rather than from
            # where it last was. With a lag across many families, most are at one end or the
            # other most of the time, waiting to start or done, so this is most of them.
            # Only so long as nothing but this animation moves the mobject in between, which
            # an updater running on it would
            last = getattr(self, "last_sub_alphas", None)
            if self.mobject.has_updaters() and not self.suspend_mobject_updating:
                last = None
                self.last_sub_alphas = [None] * n_families
            elif last is None or len(last) != n_families:
                last = self.last_sub_alphas = [None] * n_families
            # Nor so long as another family of this animation moves it. The families are a
            # mobject's family in order, so each member's own family comes right after it,
            # and one putting its submobject in place may move all of those too, as become
            # and shift do. So every family after one put in place, up to the end of what
            # its submobject holds, is put in place again after it, as it would have been
            # with none of them passed over.
            spans = self.get_family_spans() if last is not None else None
            redo_through = -1
            for i, mobs in enumerate(self.families):
                sub_alpha = self.get_sub_alpha(t_alpha, i, n_families)
                if last is not None:
                    if last[i] == sub_alpha and i > redo_through:
                        continue
                    last[i] = sub_alpha
                    redo_through = max(redo_through, i + spans[i] - 1)
                self.interpolate_submobject(*mobs, sub_alpha)

    def get_family_spans(self) -> list[int]:
        """
        For each family, how many families from it on its submobject's own family reaches
        across, itself included, see interpolate_mobject. Worked out again whenever the
        families are made anew.
        """
        if getattr(self, "_spans_of", None) is not self.families:
            self._family_spans = [len(mobs[0].get_family()) for mobs in self.families]
            self._spans_of = self.families
        return self._family_spans

    def interpolate_submobject(
        self,
        submobject: Mobject,
        starting_submobject: Mobject,
        alpha: float
    ):
        # Typically ipmlemented by subclass
        pass

    def get_sub_alpha(
        self,
        alpha: float,
        index: int,
        num_submobjects: UnsignedInt
    ) -> float:
        lag_ratio = self.lag_ratio
        if lag_ratio == 0:
            return self.rate_func(clip(alpha, 0, 1))
        full_length = (num_submobjects - 1) * lag_ratio + 1
        value = alpha * full_length
        lower = index * lag_ratio
        raw_sub_alpha = clip((value - lower), 0, 1)
        return self.rate_func(raw_sub_alpha)

    # Getters and setters
    def set_run_time(self, run_time: Duration):
        self.run_time = run_time
        return self

    def get_run_time(self) -> float:
        if self.time_span:
            return max(self.run_time, self.time_span[1])
        return self.run_time

    def set_rate_func(self, rate_func: Callable[[float], float]):
        self.rate_func = rate_func
        return self

    def get_rate_func(self) -> Callable[[float], float]:
        return self.rate_func

    def set_name(self, name: str):
        self.name = name
        return self

    def is_remover(self) -> bool:
        return self.remover

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


async def resolve_async(value):
    """Recursively await async scene objects before constructing animations."""
    if inspect.isawaitable(value):
        return await resolve_async(await value)
    if isinstance(value, tuple):
        return tuple([await resolve_async(item) for item in value])
    if isinstance(value, list):
        return [await resolve_async(item) for item in value]
    if isinstance(value, dict):
        return {
            key: await resolve_async(item)
            for key, item in value.items()
        }
    return value


def prepare_animation(anim: Animation | _AnimationBuilder):
    if isinstance(anim, _AnimationBuilder):
        return anim.build()

    if isinstance(anim, Animation):
        return anim

    raise TypeError(f"Object {anim} cannot be converted to an animation")


async def prepare_animation_async(anim):
    anim = await resolve_async(anim)
    return prepare_animation(anim)
