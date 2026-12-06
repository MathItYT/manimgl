from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Fading'

import numpy as np

from manimlib.animation.animation import Animation
from manimlib.animation.transform import Transform
from manimlib.constants import ORIGIN
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.mobject.mobject import Group
from manimlib.utils.bezier import interpolate
from manimlib.utils.rate_functions import there_and_back

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from manimlib.typing import RateFunction
    from typing import Callable
    from manimlib.mobject.mobject import Mobject
    from manimlib.scene.scene import Scene
    from manimlib.typing import Vect3


class Fade(Transform):
    def __init__(
        self,
        mobject: Mobject,
        shift: Vect3 = ORIGIN,
        scale: float = 1,
        **kwargs
    ):
        self.shift_vect = shift
        self.scale_factor = scale
        super().__init__(mobject, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="2" y="8" width="6" height="8" rx="1" fill="#58C4DD" fill-opacity="1.0"/>'
        '<rect x="9" y="8" width="6" height="8" rx="1" fill="#58C4DD" fill-opacity="0.5"/>'
        '<rect x="16" y="8" width="6" height="8" rx="1" fill="#58C4DD" fill-opacity="0.18"/>'
        '</svg>'
    )


class FadeIn(Fade):
    def create_target(self) -> Mobject:
        return self.mobject.copy()

    def create_starting_mobject(self) -> Mobject:
        start = super().create_starting_mobject()
        start.set_opacity(0)
        start.scale(1.0 / self.scale_factor)
        start.shift(-self.shift_vect)
        return start

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.03" stroke="#C7E9F1" stroke-opacity="0.06" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.36" stroke="#C7E9F1" stroke-opacity="0.59" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class FadeOut(Fade):
    def __init__(
        self,
        mobject: Mobject,
        shift: Vect3 = ORIGIN,
        remover: bool = True,
        final_alpha_value: float = 0.0,  # Put it back in original state when done,
        **kwargs
    ):
        super().__init__(
            mobject, shift,
            remover=remover,
            final_alpha_value=final_alpha_value,
            **kwargs
        )

    def create_target(self) -> Mobject:
        result = self.mobject.copy()
        result.set_opacity(0)
        result.shift(self.shift_vect)
        result.scale(self.scale_factor)
        return result

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.57" stroke="#C7E9F1" stroke-opacity="0.94" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.24" stroke="#C7E9F1" stroke-opacity="0.41" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="none" stroke="#58C4DD" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class FadeInFromPoint(FadeIn):
    def __init__(self, mobject: Mobject, point: Annotated[Vect3, Example('ORIGIN')], **kwargs):
        super().__init__(
            mobject,
            shift=mobject.get_center() - point,
            scale=np.inf,
            **kwargs,
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M8.5 11.6Q8.1 11.6 7.8 11.6Q7.8 12.0 7.8 12.4Q8.1 12.4 8.5 12.4Q8.5 12.0 8.5 11.6Z" fill="#58C4DD" fill-opacity="0.03" stroke="#C7E9F1" stroke-opacity="0.06" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M27.6 8.4Q24.0 8.4 20.4 8.4Q20.4 12.0 20.4 15.6Q24.0 15.6 27.6 15.6Q27.6 12.0 27.6 8.4Z" fill="#58C4DD" fill-opacity="0.36" stroke="#C7E9F1" stroke-opacity="0.59" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class FadeOutToPoint(FadeOut):
    def __init__(self, mobject: Mobject, point: Annotated[Vect3, Example('ORIGIN')], **kwargs):
        super().__init__(
            mobject,
            shift=point - mobject.get_center(),
            scale=0,
            **kwargs,
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.57" stroke="#C7E9F1" stroke-opacity="0.94" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M26.6 9.4Q24.0 9.4 21.4 9.4Q21.4 12.0 21.4 14.6Q24.0 14.6 26.6 14.6Q26.6 12.0 26.6 9.4Z" fill="#58C4DD" fill-opacity="0.24" stroke="#C7E9F1" stroke-opacity="0.41" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Z" fill="none" stroke="#58C4DD" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class FadeTransform(Transform):
    def __init__(
        self,
        mobject: Mobject,
        target_mobject: Mobject,
        stretch: bool = True,
        dim_to_match: int = 1,
        **kwargs
    ):
        self.to_add_on_completion = target_mobject
        self.stretch = stretch
        self.dim_to_match = dim_to_match

        mobject.save_state()
        super().__init__(Group(mobject, target_mobject.copy()), **kwargs)

    def begin(self) -> None:
        self.ending_mobject = self.mobject.copy()
        Animation.begin(self)
        # Both 'start' and 'end' consists of the source and target mobjects.
        # At the start, the traget should be faded replacing the source,
        # and at the end it should be the other way around.
        start, end = self.starting_mobject, self.ending_mobject
        for m0, m1 in ((start[1], start[0]), (end[0], end[1])):
            self.ghost_to(m0, m1)
        # The two ends only became what they are here, so what a blend between them comes to
        # has to be settled again, having been settled over what they held a moment ago
        self.prepare_interpolation()

    def ghost_to(self, source: Mobject, target: Mobject) -> None:
        source.replace(target, stretch=self.stretch, dim_to_match=self.dim_to_match)
        source.set_uniform(**target.get_uniforms())
        source.set_opacity(0)

    def get_all_mobjects(self) -> list[Mobject]:
        return [
            self.mobject,
            self.starting_mobject,
            self.ending_mobject,
        ]

    def get_all_families_zipped(self) -> zip[tuple[Mobject]]:
        return Animation.get_all_families_zipped(self)

    def get_interpolation_ends(self) -> tuple[Mobject, Mobject]:
        # Its own pair rather than Transform's, this one never having made a target_copy
        return self.starting_mobject, self.ending_mobject

    def clean_up_from_scene(self, scene: Scene) -> None:
        Animation.clean_up_from_scene(self, scene)
        scene.remove(self.mobject)
        self.mobject[0].restore()
        if not self.remover:
            scene.add(self.to_add_on_completion)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<g opacity="0.18">'
        '<path d="M22.3 3.1Q13.4 3.1 4.6 3.1Q4.6 12.0 4.6 20.9Q13.4 20.9 22.3 20.9Q22.3 12.0 22.3 3.1Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.3 12.0Q22.3 10.2 21.7 8.6Q21.0 7.0 19.7 5.7Q18.5 4.5 16.8 3.8Q15.2 3.1 13.4 3.1Q11.7 3.1 10.0 3.8Q8.4 4.5 7.2 5.7Q5.9 7.0 5.2 8.6Q4.6 10.2 4.6 12.0Q4.6 13.8 5.2 15.4Q5.9 17.0 7.2 18.3Q8.4 19.5 10.0 20.2Q11.7 20.9 13.4 20.9Q15.2 20.9 16.8 20.2Q18.5 19.5 19.7 18.3Q21.0 17.0 21.7 15.4Q22.3 13.8 22.3 12.0Z" fill="none" stroke="#58C4DD" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.32">'
        '<path d="M27.3 2.8Q18.1 2.8 9.0 2.8Q9.0 12.0 9.0 21.2Q18.1 21.2 27.3 21.2Q27.3 12.0 27.3 2.8Z" fill="#7FD2A9" fill-opacity="0.46" stroke="#C7E9F1" stroke-opacity="0.76" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M27.3 12.0Q27.3 10.2 26.6 8.5Q25.9 6.8 24.6 5.5Q23.3 4.2 21.6 3.5Q20.0 2.8 18.1 2.8Q16.3 2.8 14.6 3.5Q13.0 4.2 11.7 5.5Q10.4 6.8 9.7 8.5Q9.0 10.2 9.0 12.0Q9.0 13.8 9.7 15.5Q10.4 17.2 11.7 18.5Q13.0 19.8 14.6 20.5Q16.3 21.2 18.1 21.2Q20.0 21.2 21.6 20.5Q23.3 19.8 24.6 18.5Q25.9 17.2 26.6 15.5Q27.3 13.8 27.3 12.0Z" fill="#7FD2A9" fill-opacity="0.14" stroke="#FFF1B6" stroke-opacity="0.24" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.55">'
        '<path d="M40.0 2.2Q30.2 2.2 20.4 2.2Q20.4 12.0 20.4 21.8Q30.2 21.8 40.0 21.8Q40.0 12.0 40.0 2.2Z" fill="#E4F524" fill-opacity="0.10" stroke="#C7E9F1" stroke-opacity="0.16" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M40.0 12.0Q40.0 10.0 39.3 8.2Q38.5 6.4 37.1 5.1Q35.7 3.7 33.9 2.9Q32.1 2.2 30.2 2.2Q28.2 2.2 26.4 2.9Q24.6 3.7 23.2 5.1Q21.9 6.4 21.1 8.2Q20.4 10.0 20.4 12.0Q20.4 14.0 21.1 15.8Q21.9 17.6 23.2 18.9Q24.6 20.3 26.4 21.1Q28.2 21.8 30.2 21.8Q32.1 21.8 33.9 21.1Q35.7 20.3 37.1 18.9Q38.5 17.6 39.3 15.8Q40.0 14.0 40.0 12.0Z" fill="#E4F524" fill-opacity="0.50" stroke="#FFF1B6" stroke-opacity="0.84" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<path d="M43.4 2.0Q33.4 2.0 23.4 2.0Q23.4 12.0 23.4 22.0Q33.4 22.0 43.4 22.0Q43.4 12.0 43.4 2.0Z" fill="none" stroke="#FFFF00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M43.4 12.0Q43.4 10.0 42.7 8.2Q41.9 6.3 40.5 4.9Q39.1 3.5 37.3 2.8Q35.4 2.0 33.4 2.0Q31.5 2.0 29.6 2.8Q27.8 3.5 26.4 4.9Q25.0 6.3 24.2 8.2Q23.4 10.0 23.4 12.0Q23.4 14.0 24.2 15.8Q25.0 17.7 26.4 19.1Q27.8 20.5 29.6 21.2Q31.5 22.0 33.4 22.0Q35.4 22.0 37.3 21.2Q39.1 20.5 40.5 19.1Q41.9 17.7 42.7 15.8Q43.4 14.0 43.4 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class FadeTransformPieces(FadeTransform):
    def begin(self) -> None:
        self.mobject[0].align_family(self.mobject[1])
        super().begin()

    def ghost_to(self, source: Mobject, target: Mobject) -> None:
        for sm0, sm1 in zip(source.get_family(), target.get_family()):
            super().ghost_to(sm0, sm1)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<g opacity="0.18">'
        '<path d="M22.3 3.1Q13.4 3.1 4.6 3.1Q4.6 12.0 4.6 20.9Q13.4 20.9 22.3 20.9Q22.3 12.0 22.3 3.1Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.3 12.0Q22.3 10.2 21.7 8.6Q21.0 7.0 19.7 5.7Q18.5 4.5 16.8 3.8Q15.2 3.1 13.4 3.1Q11.7 3.1 10.0 3.8Q8.4 4.5 7.2 5.7Q5.9 7.0 5.2 8.6Q4.6 10.2 4.6 12.0Q4.6 13.8 5.2 15.4Q5.9 17.0 7.2 18.3Q8.4 19.5 10.0 20.2Q11.7 20.9 13.4 20.9Q15.2 20.9 16.8 20.2Q18.5 19.5 19.7 18.3Q21.0 17.0 21.7 15.4Q22.3 13.8 22.3 12.0Z" fill="none" stroke="#58C4DD" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.32">'
        '<path d="M27.3 2.8Q18.1 2.8 9.0 2.8Q9.0 12.0 9.0 21.2Q18.1 21.2 27.3 21.2Q27.3 12.0 27.3 2.8Z" fill="#7FD2A9" fill-opacity="0.46" stroke="#C7E9F1" stroke-opacity="0.76" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M27.3 12.0Q27.3 10.2 26.6 8.5Q25.9 6.8 24.6 5.5Q23.3 4.2 21.6 3.5Q20.0 2.8 18.1 2.8Q16.3 2.8 14.6 3.5Q13.0 4.2 11.7 5.5Q10.4 6.8 9.7 8.5Q9.0 10.2 9.0 12.0Q9.0 13.8 9.7 15.5Q10.4 17.2 11.7 18.5Q13.0 19.8 14.6 20.5Q16.3 21.2 18.1 21.2Q20.0 21.2 21.6 20.5Q23.3 19.8 24.6 18.5Q25.9 17.2 26.6 15.5Q27.3 13.8 27.3 12.0Z" fill="#7FD2A9" fill-opacity="0.14" stroke="#FFF1B6" stroke-opacity="0.24" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.55">'
        '<path d="M40.0 2.2Q30.2 2.2 20.4 2.2Q20.4 12.0 20.4 21.8Q30.2 21.8 40.0 21.8Q40.0 12.0 40.0 2.2Z" fill="#E4F524" fill-opacity="0.10" stroke="#C7E9F1" stroke-opacity="0.16" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M40.0 12.0Q40.0 10.0 39.3 8.2Q38.5 6.4 37.1 5.1Q35.7 3.7 33.9 2.9Q32.1 2.2 30.2 2.2Q28.2 2.2 26.4 2.9Q24.6 3.7 23.2 5.1Q21.9 6.4 21.1 8.2Q20.4 10.0 20.4 12.0Q20.4 14.0 21.1 15.8Q21.9 17.6 23.2 18.9Q24.6 20.3 26.4 21.1Q28.2 21.8 30.2 21.8Q32.1 21.8 33.9 21.1Q35.7 20.3 37.1 18.9Q38.5 17.6 39.3 15.8Q40.0 14.0 40.0 12.0Z" fill="#E4F524" fill-opacity="0.50" stroke="#FFF1B6" stroke-opacity="0.84" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<path d="M43.4 2.0Q33.4 2.0 23.4 2.0Q23.4 12.0 23.4 22.0Q33.4 22.0 43.4 22.0Q43.4 12.0 43.4 2.0Z" fill="none" stroke="#FFFF00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M43.4 12.0Q43.4 10.0 42.7 8.2Q41.9 6.3 40.5 4.9Q39.1 3.5 37.3 2.8Q35.4 2.0 33.4 2.0Q31.5 2.0 29.6 2.8Q27.8 3.5 26.4 4.9Q25.0 6.3 24.2 8.2Q23.4 10.0 23.4 12.0Q23.4 14.0 24.2 15.8Q25.0 17.7 26.4 19.1Q27.8 20.5 29.6 21.2Q31.5 22.0 33.4 22.0Q35.4 22.0 37.3 21.2Q39.1 20.5 40.5 19.1Q41.9 17.7 42.7 15.8Q43.4 14.0 43.4 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class VFadeIn(Animation):
    """
    VFadeIn and VFadeOut only work for VMobjects,
    """
    def __init__(self, vmobject: VMobject, suspend_mobject_updating: bool = False, **kwargs):
        super().__init__(
            vmobject,
            suspend_mobject_updating=suspend_mobject_updating,
            **kwargs
        )

    def interpolate_submobject(
        self,
        submob: VMobject,
        start: VMobject,
        alpha: float
    ) -> None:
        submob.set_stroke(
            opacity=interpolate(0, start.get_stroke_opacity(), alpha)
        )
        submob.set_fill(
            opacity=interpolate(0, start.get_fill_opacity(), alpha)
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.03" stroke="#C7E9F1" stroke-opacity="0.06" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.36" stroke="#C7E9F1" stroke-opacity="0.59" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class VFadeOut(VFadeIn):
    def __init__(
        self,
        vmobject: VMobject,
        remover: bool = True,
        final_alpha_value: float = 0.0,
        **kwargs
    ):
        super().__init__(
            vmobject,
            remover=remover,
            final_alpha_value=final_alpha_value,
            **kwargs
        )

    def interpolate_submobject(
        self,
        submob: VMobject,
        start: VMobject,
        alpha: float
    ) -> None:
        super().interpolate_submobject(submob, start, 1 - alpha)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.57" stroke="#C7E9F1" stroke-opacity="0.94" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.24" stroke="#C7E9F1" stroke-opacity="0.41" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="none" stroke="#58C4DD" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class VFadeInThenOut(VFadeIn):
    def __init__(
        self,
        vmobject: VMobject,
        rate_func: RateFunction = there_and_back,
        remover: bool = True,
        final_alpha_value: float = 0.5,
        **kwargs
    ):
        super().__init__(
            vmobject,
            rate_func=rate_func,
            remover=remover,
            final_alpha_value=final_alpha_value,
            **kwargs
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.19" stroke="#C7E9F1" stroke-opacity="0.32" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.59" stroke="#C7E9F1" stroke-opacity="0.99" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="none" stroke="#58C4DD" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
