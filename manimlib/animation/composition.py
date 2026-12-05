from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Composition'

from manimlib.animation.animation import Animation
from manimlib.animation.animation import prepare_animation
from manimlib.mobject.mobject import _AnimationBuilder
from manimlib.mobject.mobject import Group
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.utils.bezier import integer_interpolate
from manimlib.utils.bezier import interpolate
from manimlib.utils.iterables import remove_list_redundancies
from manimlib.utils.simple_functions import clip

from typing import TYPE_CHECKING, Union, Iterable
from manimlib.typing import Annotated, OneOf
AnimationType = Union[Animation, _AnimationBuilder]

if TYPE_CHECKING:
    from manimlib.typing import Duration, Proportion
    from typing import Callable, Optional

    from manimlib.mobject.mobject import Mobject
    from manimlib.scene.scene import Scene


DEFAULT_LAGGED_START_LAG_RATIO = 0.05


class AnimationGroup(Animation):
    def __init__(
        self,
        *args: AnimationType | Iterable[AnimationType],
        run_time: Optional[Duration] = None,  # If None, default to sum of inputed animation runtimes
        lag_ratio: Proportion = 0.0,
        group: Annotated[Mobject | None, OneOf("group")] = None,
        group_type: Annotated[type | None, OneOf("group")] = None,
        time_span: tuple[float, float] | None = None,
        **kwargs
    ):
        animations = args[0] if isinstance(args[0], Iterable) else args
        self.animations = [prepare_animation(anim) for anim in animations]
        self.build_animations_with_timings(lag_ratio)
        self.max_end_time = max((awt[2] for awt in self.anims_with_timings), default=0)
        self.run_time = self.max_end_time if run_time is None else run_time
        if time_span is not None:
            # The contents are laid out over their own natural stretch of time, and it is
            # time_spanned_alpha which fits that stretch into the span, see interpolate. So
            # the run_time here is what the scene plays for, which has to reach the span's end.
            self.run_time = max(self.run_time, time_span[1])
        self.lag_ratio = lag_ratio
        mobs = remove_list_redundancies([a.mobject for a in self.animations])
        if group is not None:
            self.group = group
        elif group_type is not None:
            self.group = group_type(*mobs)
        elif all(isinstance(anim.mobject, VMobject) for anim in animations):
            self.group = VGroup(*mobs)
        else:
            self.group = Group(*mobs)

        super().__init__(
            self.group,
            run_time=self.run_time,
            lag_ratio=lag_ratio,
            time_span=time_span,
            **kwargs
        )

    def get_all_mobjects(self) -> Mobject:
        return self.group

    def begin(self) -> None:
        self.group.set_animating_status(True)
        for anim in self.animations:
            anim.begin()
        # self.init_run_time()

    def finish(self) -> None:
        self.group.set_animating_status(False)
        for anim in self.animations:
            anim.finish()

    def clean_up_from_scene(self, scene: Scene) -> None:
        for anim in self.animations:
            anim.clean_up_from_scene(scene)

    def update_reference_mobjects(self, dt: float, frame_rate: float | None = None) -> None:
        for anim in self.animations:
            anim.update_reference_mobjects(dt, frame_rate)

    def build_animations_with_timings(self, lag_ratio: float) -> None:
        """
        Creates a list of triplets of the form
        (anim, start_time, end_time)
        """
        self.anims_with_timings = []
        curr_time = 0
        for anim in self.animations:
            start_time = curr_time
            end_time = start_time + anim.get_run_time()
            self.anims_with_timings.append(
                (anim, start_time, end_time)
            )
            # Start time of next animation is based on the lag_ratio
            curr_time = interpolate(
                start_time, end_time, lag_ratio
            )

    def interpolate(self, alpha: float) -> None:
        # Note, if the run_time of AnimationGroup has been
        # set to something other than its default, these
        # times might not correspond to actual times,
        # e.g. of the surrounding scene.  Instead they'd
        # be a rescaled version.  But that's okay!
        time = self.time_spanned_alpha(alpha) * self.max_end_time
        for anim, start_time, end_time in self.anims_with_timings:
            anim_time = end_time - start_time
            if anim_time == 0:
                sub_alpha = 0
            else:
                sub_alpha = clip((time - start_time) / anim_time, 0, 1)
            anim.interpolate(sub_alpha)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M7.6 9.2Q4.8 9.2 2.0 9.2Q2.0 12.0 2.0 14.8Q4.8 14.8 7.6 14.8Q7.6 12.0 7.6 9.2Z" fill="#58C4DD" fill-opacity="0.03" stroke="#C7E9F1" stroke-opacity="0.06" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.3 12.0Q11.3 12.0 11.2 11.9Q11.2 11.9 11.2 11.9Q11.2 11.8 11.1 11.8Q11.1 11.8 11.1 11.8Q11.0 11.8 11.0 11.8Q11.0 11.8 11.0 11.9Q10.9 11.9 10.9 11.9Q10.9 12.0 10.9 12.0Q10.9 12.0 10.9 12.1Q10.9 12.1 11.0 12.1Q11.0 12.2 11.0 12.2Q11.0 12.2 11.1 12.2Q11.1 12.2 11.1 12.2Q11.2 12.2 11.2 12.1Q11.2 12.1 11.2 12.1Q11.3 12.0 11.3 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M23.5 9.2Q20.7 9.2 17.9 9.2Q17.9 12.0 17.9 14.8Q20.7 14.8 23.5 14.8Q23.5 12.0 23.5 9.2Z" fill="#58C4DD" fill-opacity="0.36" stroke="#C7E9F1" stroke-opacity="0.59" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M28.8 12.0Q28.8 11.6 28.7 11.3Q28.5 10.9 28.3 10.7Q28.0 10.4 27.7 10.3Q27.3 10.1 27.0 10.1Q26.6 10.1 26.3 10.3Q25.9 10.4 25.7 10.7Q25.4 10.9 25.2 11.3Q25.1 11.6 25.1 12.0Q25.1 12.4 25.2 12.7Q25.4 13.1 25.7 13.3Q25.9 13.6 26.3 13.7Q26.6 13.9 27.0 13.9Q27.3 13.9 27.7 13.7Q28.0 13.6 28.3 13.3Q28.5 13.1 28.7 12.7Q28.8 12.4 28.8 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M39.4 9.2Q36.6 9.2 33.8 9.2Q33.8 12.0 33.8 14.8Q36.6 14.8 39.4 14.8Q39.4 12.0 39.4 9.2Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 12.0Q46.0 11.4 45.8 10.8Q45.5 10.2 45.1 9.8Q44.6 9.3 44.1 9.1Q43.5 8.9 42.9 8.9Q42.2 8.9 41.7 9.1Q41.1 9.3 40.6 9.8Q40.2 10.2 40.0 10.8Q39.7 11.4 39.7 12.0Q39.7 12.6 40.0 13.2Q40.2 13.8 40.6 14.2Q41.1 14.7 41.7 14.9Q42.2 15.1 42.9 15.1Q43.5 15.1 44.1 14.9Q44.6 14.7 45.1 14.2Q45.5 13.8 45.8 13.2Q46.0 12.6 46.0 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Succession(AnimationGroup):
    def __init__(
        self,
        *animations: Animation,
        lag_ratio: Proportion = 1.0,
        **kwargs
    ):
        super().__init__(*animations, lag_ratio=lag_ratio, **kwargs)

    def begin(self) -> None:
        assert len(self.animations) > 0
        self.active_index = 0
        self.active_animation = self.animations[0]
        self.active_animation.begin()

    def finish(self) -> None:
        self.active_animation.finish()

    def update_reference_mobjects(self, dt: float, frame_rate: float | None = None) -> None:
        # Only the active animation, since the rest are yet to begin, and so
        # have no starting_mobject or target to speak of
        self.active_animation.update_reference_mobjects(dt, frame_rate)

    def interpolate(self, alpha: float) -> None:
        if self.max_end_time == 0:
            index = len(self.animations) - 1
            subalpha = 1.0
        else:
            time = self.time_spanned_alpha(alpha) * self.max_end_time
            index = len(self.anims_with_timings) - 1
            subalpha = 1.0
            for i, (anim, start_time, end_time) in enumerate(self.anims_with_timings):
                if time < end_time or i == len(self.anims_with_timings) - 1:
                    index = i
                    anim_time = end_time - start_time
                    subalpha = 1.0 if anim_time == 0 else clip((time - start_time) / anim_time, 0, 1)
                    break

        if index != self.active_index:
            self.active_animation.finish()
            step = 1 if index > self.active_index else -1
            for i in range(self.active_index + step, index, step):
                skipped = self.animations[i]
                skipped.begin()
                skipped.interpolate(1.0 if step > 0 else 0.0)
                skipped.finish()
            self.active_index = index
            self.active_animation = self.animations[index]
            self.active_animation.begin()

        self.active_animation.interpolate(subalpha)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M7.6 9.2Q4.8 9.2 2.0 9.2Q2.0 12.0 2.0 14.8Q4.8 14.8 7.6 14.8Q7.6 12.0 7.6 9.2Z" fill="#58C4DD" fill-opacity="0.19" stroke="#C7E9F1" stroke-opacity="0.32" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.2 12.0Q14.2 11.4 14.0 10.8Q13.7 10.2 13.3 9.8Q12.9 9.3 12.3 9.1Q11.7 8.9 11.1 8.9Q10.5 8.9 9.9 9.1Q9.3 9.3 8.9 9.8Q8.4 10.2 8.2 10.8Q7.9 11.4 7.9 12.0Q7.9 12.6 8.2 13.2Q8.4 13.8 8.9 14.2Q9.3 14.7 9.9 14.9Q10.5 15.1 11.1 15.1Q11.7 15.1 12.3 14.9Q12.9 14.7 13.3 14.2Q13.7 13.8 14.0 13.2Q14.2 12.6 14.2 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M23.5 9.2Q20.7 9.2 17.9 9.2Q17.9 12.0 17.9 14.8Q20.7 14.8 23.5 14.8Q23.5 12.0 23.5 9.2Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M27.0 12.0Q27.0 12.0 27.0 12.0Q27.0 12.0 27.0 12.0Q27.0 12.0 27.0 12.0Q27.0 12.0 27.0 12.0Q27.0 12.0 27.0 12.0Q27.0 12.0 26.9 12.0Q26.9 12.0 26.9 12.0Q26.9 12.0 26.9 12.0Q26.9 12.0 26.9 12.0Q26.9 12.0 26.9 12.0Q27.0 12.0 27.0 12.0Q27.0 12.0 27.0 12.0Q27.0 12.0 27.0 12.0Q27.0 12.0 27.0 12.0Q27.0 12.0 27.0 12.0Q27.0 12.0 27.0 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M39.4 9.2Q36.6 9.2 33.8 9.2Q33.8 12.0 33.8 14.8Q36.6 14.8 39.4 14.8Q39.4 12.0 39.4 9.2Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 12.0Q46.0 11.4 45.8 10.8Q45.5 10.2 45.1 9.8Q44.6 9.3 44.1 9.1Q43.5 8.9 42.9 8.9Q42.2 8.9 41.7 9.1Q41.1 9.3 40.6 9.8Q40.2 10.2 40.0 10.8Q39.7 11.4 39.7 12.0Q39.7 12.6 40.0 13.2Q40.2 13.8 40.6 14.2Q41.1 14.7 41.7 14.9Q42.2 15.1 42.9 15.1Q43.5 15.1 44.1 14.9Q44.6 14.7 45.1 14.2Q45.5 13.8 45.8 13.2Q46.0 12.6 46.0 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class LaggedStart(AnimationGroup):
    def __init__(
        self,
        *animations,
        lag_ratio: Proportion = DEFAULT_LAGGED_START_LAG_RATIO,
        **kwargs
    ):
        super().__init__(*animations, lag_ratio=lag_ratio, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M7.6 9.2Q4.8 9.2 2.0 9.2Q2.0 12.0 2.0 14.8Q4.8 14.8 7.6 14.8Q7.6 12.0 7.6 9.2Z" fill="#58C4DD" fill-opacity="0.04" stroke="#C7E9F1" stroke-opacity="0.07" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.2 12.0Q11.2 12.0 11.2 12.0Q11.2 11.9 11.1 11.9Q11.1 11.9 11.1 11.9Q11.1 11.9 11.1 11.9Q11.1 11.9 11.0 11.9Q11.0 11.9 11.0 11.9Q11.0 11.9 11.0 12.0Q11.0 12.0 11.0 12.0Q11.0 12.0 11.0 12.0Q11.0 12.1 11.0 12.1Q11.0 12.1 11.0 12.1Q11.1 12.1 11.1 12.1Q11.1 12.1 11.1 12.1Q11.1 12.1 11.1 12.1Q11.2 12.1 11.2 12.0Q11.2 12.0 11.2 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M23.5 9.2Q20.7 9.2 17.9 9.2Q17.9 12.0 17.9 14.8Q20.7 14.8 23.5 14.8Q23.5 12.0 23.5 9.2Z" fill="#58C4DD" fill-opacity="0.39" stroke="#C7E9F1" stroke-opacity="0.64" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M28.7 12.0Q28.7 11.7 28.6 11.3Q28.4 11.0 28.2 10.8Q28.0 10.5 27.6 10.4Q27.3 10.3 27.0 10.3Q26.6 10.3 26.3 10.4Q26.0 10.5 25.7 10.8Q25.5 11.0 25.4 11.3Q25.2 11.7 25.2 12.0Q25.2 12.3 25.4 12.7Q25.5 13.0 25.7 13.2Q26.0 13.5 26.3 13.6Q26.6 13.7 27.0 13.7Q27.3 13.7 27.6 13.6Q28.0 13.5 28.2 13.2Q28.4 13.0 28.6 12.7Q28.7 12.3 28.7 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M39.4 9.2Q36.6 9.2 33.8 9.2Q33.8 12.0 33.8 14.8Q36.6 14.8 39.4 14.8Q39.4 12.0 39.4 9.2Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 12.0Q46.0 11.4 45.8 10.8Q45.5 10.2 45.1 9.8Q44.6 9.3 44.1 9.1Q43.5 8.9 42.9 8.9Q42.2 8.9 41.7 9.1Q41.1 9.3 40.6 9.8Q40.2 10.2 40.0 10.8Q39.7 11.4 39.7 12.0Q39.7 12.6 40.0 13.2Q40.2 13.8 40.6 14.2Q41.1 14.7 41.7 14.9Q42.2 15.1 42.9 15.1Q43.5 15.1 44.1 14.9Q44.6 14.7 45.1 14.2Q45.5 13.8 45.8 13.2Q46.0 12.6 46.0 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class LaggedStartMap(LaggedStart):
    def __init__(
        self,
        anim_func: Callable[[Mobject], Animation],
        group: Mobject,
        run_time: Optional[Duration] = None,
        lag_ratio: Proportion = DEFAULT_LAGGED_START_LAG_RATIO,
        time_span: tuple[float, float] | None = None,
        **kwargs
    ):
        # Named rather than left in kwargs, which are handed to each member rather than
        # to the group, and a span belongs to the group
        anim_kwargs = dict(kwargs)
        anim_kwargs.pop("lag_ratio", None)
        super().__init__(
            *(anim_func(submob, **anim_kwargs) for submob in group),
            run_time=run_time,
            lag_ratio=lag_ratio,
            group=group,
            time_span=time_span,
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M5.4 10.3Q3.7 10.3 2.0 10.3Q2.0 12.0 2.0 13.7Q3.7 13.7 5.4 13.7Q5.4 12.0 5.4 10.3Z" fill="#58C4DD" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.9 12.0Q9.9 11.6 9.8 11.3Q9.6 11.0 9.4 10.7Q9.1 10.4 8.8 10.3Q8.4 10.2 8.0 10.2Q7.7 10.2 7.3 10.3Q7.0 10.4 6.7 10.7Q6.5 11.0 6.3 11.3Q6.2 11.6 6.2 12.0Q6.2 12.4 6.3 12.7Q6.5 13.0 6.7 13.3Q7.0 13.6 7.3 13.7Q7.7 13.8 8.0 13.8Q8.4 13.8 8.8 13.7Q9.1 13.6 9.4 13.3Q9.6 13.0 9.8 12.7Q9.9 12.4 9.9 12.0Z" fill="#5CD0B3" fill-opacity="0.60" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12.5 10.5Q11.6 12.0 10.7 13.5Q12.5 13.5 14.2 13.5Q13.3 12.0 12.5 10.5Z" fill="#83C167" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M21.2 10.3Q19.6 10.3 17.9 10.3Q17.9 12.0 17.9 13.7Q19.6 13.7 21.2 13.7Q21.2 12.0 21.2 10.3Z" fill="#58C4DD" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M25.8 12.0Q25.8 11.6 25.6 11.3Q25.5 11.0 25.2 10.7Q25.0 10.4 24.6 10.3Q24.3 10.2 23.9 10.2Q23.6 10.2 23.2 10.3Q22.9 10.4 22.6 10.7Q22.4 11.0 22.2 11.3Q22.1 11.6 22.1 12.0Q22.1 12.4 22.2 12.7Q22.4 13.0 22.6 13.3Q22.9 13.6 23.2 13.7Q23.6 13.8 23.9 13.8Q24.3 13.8 24.6 13.7Q25.0 13.6 25.2 13.3Q25.5 13.0 25.6 12.7Q25.8 12.4 25.8 12.0Z" fill="#5CD0B3" fill-opacity="0.60" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M28.4 10.5Q27.5 12.0 26.6 13.5Q28.4 13.5 30.1 13.5Q29.2 12.0 28.4 10.5Z" fill="#83C167" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M37.1 10.3Q35.5 10.3 33.8 10.3Q33.8 12.0 33.8 13.7Q35.5 13.7 37.1 13.7Q37.1 12.0 37.1 10.3Z" fill="#58C4DD" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M41.7 12.0Q41.7 11.6 41.5 11.3Q41.4 11.0 41.1 10.7Q40.9 10.4 40.5 10.3Q40.2 10.2 39.8 10.2Q39.5 10.2 39.1 10.3Q38.8 10.4 38.5 10.7Q38.3 11.0 38.1 11.3Q38.0 11.6 38.0 12.0Q38.0 12.4 38.1 12.7Q38.3 13.0 38.5 13.3Q38.8 13.6 39.1 13.7Q39.5 13.8 39.8 13.8Q40.2 13.8 40.5 13.7Q40.9 13.6 41.1 13.3Q41.4 13.0 41.5 12.7Q41.7 12.4 41.7 12.0Z" fill="#5CD0B3" fill-opacity="0.60" stroke="#FC6255" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M44.3 10.5Q43.4 12.0 42.5 13.5Q44.3 13.5 46.0 13.5Q45.1 12.0 44.3 10.5Z" fill="#83C167" fill-opacity="0.60" stroke="#DDDDDD" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
