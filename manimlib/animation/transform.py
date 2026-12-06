from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Transform'

import inspect

import numpy as np

from manimlib.animation.animation import Animation
from manimlib.constants import DEG
from manimlib.constants import OUT
from manimlib.mobject.mobject import Group
from manimlib.mobject.mobject import Mobject
from manimlib.utils.paths import path_along_arc
from manimlib.utils.paths import straight_path

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example, Range
    from manimlib.typing import Angle, Duration, Vect3
    from typing import Callable
    import numpy.typing as npt
    from manimlib.scene.scene import Scene
    from manimlib.typing import ManimColor


class Transform(Animation):
    replace_mobject_with_target_in_scene: bool = False

    def __init__(
        self,
        mobject: Mobject,
        target_mobject: Mobject | None = None,
        path_arc: Angle | Tuple[float, float] = 0.0,
        path_arc_axis: Vect3 = OUT,
        path_func: Callable | None = None,
        **kwargs
    ):
        self.target_mobject = target_mobject
        self.path_arc = path_arc
        self.path_arc_axis = path_arc_axis
        self.path_func = path_func
        super().__init__(mobject, **kwargs)
        self.init_path_func()

    def init_path_func(self) -> None:
        if self.path_func is not None:
            return
        elif isinstance(self.path_arc, float) and self.path_arc == 0:
            self.path_func = straight_path
        else:
            self.path_func = path_along_arc(
                self.path_arc,
                self.path_arc_axis,
            )

    def begin(self) -> None:
        self.target_mobject = self.create_target()
        self.check_target_mobject_validity()

        if self.mobject.is_aligned_with(self.target_mobject):
            # Nothing to align, so nothing is done to the target and it can stand as it is
            self.target_copy = self.target_mobject
        else:
            # Use a copy of target_mobject for the align_data_and_family
            # call so that the actual target_mobject stays
            # preserved, since calling align_data will potentially
            # change the structure of both arguments
            self.target_copy = self.target_mobject.copy()
            self.mobject.align_data_and_family(self.target_copy)
        super().begin()

    def create_target(self) -> Mobject:
        # Has no meaningful effect here, but may be useful
        # in subclasses
        return self.target_mobject

    def check_target_mobject_validity(self) -> None:
        if self.target_mobject is None:
            raise Exception(
                f"{self.__class__.__name__}.create_target not properly implemented"
            )

    def clean_up_from_scene(self, scene: Scene) -> None:
        super().clean_up_from_scene(scene)
        if self.replace_mobject_with_target_in_scene:
            scene.remove(self.mobject)
            scene.add(self.target_mobject)

    def update_config(self, **kwargs) -> None:
        Animation.update_config(self, **kwargs)
        if "path_arc" in kwargs:
            self.path_func = path_along_arc(
                kwargs["path_arc"],
                kwargs.get("path_arc_axis", OUT)
            )

    def get_all_mobjects(self) -> list[Mobject]:
        return [
            self.mobject,
            self.starting_mobject,
            self.target_mobject,
            self.target_copy,
        ]

    def get_all_families_zipped(self) -> zip[tuple[Mobject]]:
        return zip(*[
            mob.get_family()
            for mob in [
                self.mobject,
                self.starting_mobject,
                self.target_copy,
            ]
        ])

    def get_interpolation_ends(self) -> tuple[Mobject, Mobject]:
        return self.starting_mobject, self.target_copy

    def interpolate_submobject(
        self,
        submob: Mobject,
        start: Mobject,
        target_copy: Mobject,
        alpha: float
    ):
        submob.interpolate(start, target_copy, alpha, self.path_func)
        return self

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<g opacity="0.18">'
        '<path d="M22.3 3.1Q20.1 3.1 17.9 3.1Q15.7 3.1 13.4 3.1Q11.2 3.1 9.0 3.1Q6.8 3.1 4.6 3.1Q4.6 5.3 4.6 7.6Q4.6 9.8 4.6 12.0Q4.6 14.2 4.6 16.4Q4.6 18.7 4.6 20.9Q6.8 20.9 9.0 20.9Q11.2 20.9 13.4 20.9Q15.7 20.9 17.9 20.9Q20.1 20.9 22.3 20.9Q22.3 18.7 22.3 16.4Q22.3 14.2 22.3 12.0Q22.3 9.8 22.3 7.6Q22.3 5.3 22.3 3.1Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.32">'
        '<path d="M27.3 5.2Q25.6 4.7 23.7 4.3Q21.8 3.9 19.8 3.5Q17.8 3.2 15.6 3.0Q13.5 2.8 11.3 2.8Q10.9 4.5 10.4 6.4Q10.0 8.3 9.7 10.3Q9.4 12.4 9.2 14.5Q9.0 16.6 9.0 18.8Q10.7 19.3 12.6 19.7Q14.5 20.1 16.5 20.5Q18.5 20.8 20.6 21.0Q22.8 21.2 24.9 21.2Q25.4 19.5 25.8 17.6Q26.3 15.7 26.6 13.7Q26.9 11.6 27.1 9.5Q27.3 7.4 27.3 5.2Z" fill="#7FD2A9" fill-opacity="0.60" stroke="#D4EBE3" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.55">'
        '<path d="M40.0 10.6Q39.6 8.9 38.6 7.3Q37.6 5.8 36.1 4.6Q34.6 3.5 32.7 2.8Q30.8 2.2 28.7 2.2Q27.1 2.5 25.5 3.5Q24.0 4.5 22.8 6.1Q21.6 7.6 21.0 9.5Q20.4 11.4 20.4 13.4Q20.7 15.1 21.7 16.7Q22.7 18.2 24.3 19.4Q25.8 20.5 27.7 21.2Q29.6 21.8 31.6 21.8Q33.3 21.5 34.8 20.5Q36.4 19.5 37.6 17.9Q38.7 16.4 39.4 14.5Q40.0 12.6 40.0 10.6Z" fill="#E4F524" fill-opacity="0.60" stroke="#F6F0C0" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<path d="M43.4 12.0Q43.4 10.0 42.7 8.2Q41.9 6.3 40.5 4.9Q39.1 3.5 37.3 2.8Q35.4 2.0 33.4 2.0Q31.5 2.0 29.6 2.8Q27.8 3.5 26.4 4.9Q25.0 6.3 24.2 8.2Q23.4 10.0 23.4 12.0Q23.4 14.0 24.2 15.8Q25.0 17.7 26.4 19.1Q27.8 20.5 29.6 21.2Q31.5 22.0 33.4 22.0Q35.4 22.0 37.3 21.2Q39.1 20.5 40.5 19.1Q41.9 17.7 42.7 15.8Q43.4 14.0 43.4 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ReplacementTransform(Transform):
    replace_mobject_with_target_in_scene: bool = True

    def begin(self) -> None:
        if self.mobject is not self.target_mobject:
            self._pre_transform_mobject = self.mobject.copy()
        super().begin()

    def clean_up_from_scene(self, scene: Scene) -> None:
        super().clean_up_from_scene(scene)
        if self.mobject is not self.target_mobject and hasattr(self, "_pre_transform_mobject"):
            self.mobject.become(self._pre_transform_mobject)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<g opacity="0.18">'
        '<path d="M22.3 3.1Q20.1 3.1 17.9 3.1Q15.7 3.1 13.4 3.1Q11.2 3.1 9.0 3.1Q6.8 3.1 4.6 3.1Q4.6 5.3 4.6 7.6Q4.6 9.8 4.6 12.0Q4.6 14.2 4.6 16.4Q4.6 18.7 4.6 20.9Q6.8 20.9 9.0 20.9Q11.2 20.9 13.4 20.9Q15.7 20.9 17.9 20.9Q20.1 20.9 22.3 20.9Q22.3 18.7 22.3 16.4Q22.3 14.2 22.3 12.0Q22.3 9.8 22.3 7.6Q22.3 5.3 22.3 3.1Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.32">'
        '<path d="M27.3 5.2Q25.6 4.7 23.7 4.3Q21.8 3.9 19.8 3.5Q17.8 3.2 15.6 3.0Q13.5 2.8 11.3 2.8Q10.9 4.5 10.4 6.4Q10.0 8.3 9.7 10.3Q9.4 12.4 9.2 14.5Q9.0 16.6 9.0 18.8Q10.7 19.3 12.6 19.7Q14.5 20.1 16.5 20.5Q18.5 20.8 20.6 21.0Q22.8 21.2 24.9 21.2Q25.4 19.5 25.8 17.6Q26.3 15.7 26.6 13.7Q26.9 11.6 27.1 9.5Q27.3 7.4 27.3 5.2Z" fill="#7FD2A9" fill-opacity="0.60" stroke="#D4EBE3" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.55">'
        '<path d="M40.0 10.6Q39.6 8.9 38.6 7.3Q37.6 5.8 36.1 4.6Q34.6 3.5 32.7 2.8Q30.8 2.2 28.7 2.2Q27.1 2.5 25.5 3.5Q24.0 4.5 22.8 6.1Q21.6 7.6 21.0 9.5Q20.4 11.4 20.4 13.4Q20.7 15.1 21.7 16.7Q22.7 18.2 24.3 19.4Q25.8 20.5 27.7 21.2Q29.6 21.8 31.6 21.8Q33.3 21.5 34.8 20.5Q36.4 19.5 37.6 17.9Q38.7 16.4 39.4 14.5Q40.0 12.6 40.0 10.6Z" fill="#E4F524" fill-opacity="0.60" stroke="#F6F0C0" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<path d="M43.4 12.0Q43.4 10.0 42.7 8.2Q41.9 6.3 40.5 4.9Q39.1 3.5 37.3 2.8Q35.4 2.0 33.4 2.0Q31.5 2.0 29.6 2.8Q27.8 3.5 26.4 4.9Q25.0 6.3 24.2 8.2Q23.4 10.0 23.4 12.0Q23.4 14.0 24.2 15.8Q25.0 17.7 26.4 19.1Q27.8 20.5 29.6 21.2Q31.5 22.0 33.4 22.0Q35.4 22.0 37.3 21.2Q39.1 20.5 40.5 19.1Q41.9 17.7 42.7 15.8Q43.4 14.0 43.4 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class TransformFromCopy(Transform):
    replace_mobject_with_target_in_scene: bool = True

    def __init__(self, mobject: Mobject, target_mobject: Mobject, **kwargs):
        super().__init__(mobject.copy(), target_mobject, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<g opacity="0.18">'
        '<path d="M22.3 3.1Q20.1 3.1 17.9 3.1Q15.7 3.1 13.4 3.1Q11.2 3.1 9.0 3.1Q6.8 3.1 4.6 3.1Q4.6 5.3 4.6 7.6Q4.6 9.8 4.6 12.0Q4.6 14.2 4.6 16.4Q4.6 18.7 4.6 20.9Q6.8 20.9 9.0 20.9Q11.2 20.9 13.4 20.9Q15.7 20.9 17.9 20.9Q20.1 20.9 22.3 20.9Q22.3 18.7 22.3 16.4Q22.3 14.2 22.3 12.0Q22.3 9.8 22.3 7.6Q22.3 5.3 22.3 3.1Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.32">'
        '<path d="M27.3 5.2Q25.6 4.7 23.7 4.3Q21.8 3.9 19.8 3.5Q17.8 3.2 15.6 3.0Q13.5 2.8 11.3 2.8Q10.9 4.5 10.4 6.4Q10.0 8.3 9.7 10.3Q9.4 12.4 9.2 14.5Q9.0 16.6 9.0 18.8Q10.7 19.3 12.6 19.7Q14.5 20.1 16.5 20.5Q18.5 20.8 20.6 21.0Q22.8 21.2 24.9 21.2Q25.4 19.5 25.8 17.6Q26.3 15.7 26.6 13.7Q26.9 11.6 27.1 9.5Q27.3 7.4 27.3 5.2Z" fill="#7FD2A9" fill-opacity="0.60" stroke="#D4EBE3" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.55">'
        '<path d="M40.0 10.6Q39.6 8.9 38.6 7.3Q37.6 5.8 36.1 4.6Q34.6 3.5 32.7 2.8Q30.8 2.2 28.7 2.2Q27.1 2.5 25.5 3.5Q24.0 4.5 22.8 6.1Q21.6 7.6 21.0 9.5Q20.4 11.4 20.4 13.4Q20.7 15.1 21.7 16.7Q22.7 18.2 24.3 19.4Q25.8 20.5 27.7 21.2Q29.6 21.8 31.6 21.8Q33.3 21.5 34.8 20.5Q36.4 19.5 37.6 17.9Q38.7 16.4 39.4 14.5Q40.0 12.6 40.0 10.6Z" fill="#E4F524" fill-opacity="0.60" stroke="#F6F0C0" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<path d="M43.4 12.0Q43.4 10.0 42.7 8.2Q41.9 6.3 40.5 4.9Q39.1 3.5 37.3 2.8Q35.4 2.0 33.4 2.0Q31.5 2.0 29.6 2.8Q27.8 3.5 26.4 4.9Q25.0 6.3 24.2 8.2Q23.4 10.0 23.4 12.0Q23.4 14.0 24.2 15.8Q25.0 17.7 26.4 19.1Q27.8 20.5 29.6 21.2Q31.5 22.0 33.4 22.0Q35.4 22.0 37.3 21.2Q39.1 20.5 40.5 19.1Q41.9 17.7 42.7 15.8Q43.4 14.0 43.4 12.0Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFF1B6" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class MoveToTarget(Transform):
    def __init__(self, mobject: Mobject, **kwargs):
        self.check_validity_of_input(mobject)
        super().__init__(mobject, mobject.target, **kwargs)

    def check_validity_of_input(self, mobject: Mobject) -> None:
        if not hasattr(mobject, "target"):
            raise Exception(
                "MoveToTarget called on mobject without attribute 'target'"
            )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="2.5" y="8" width="7" height="7" rx="1" fill="#58C4DD"/>'
        '<rect x="14.5" y="8" width="7" height="7" rx="1" stroke="#DDDDDD" stroke-width="1.1" stroke-dasharray="1.8 1.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M10.5 11.5H12" stroke="#DDDDDD" stroke-width="1.2" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M13.8 11.5L12.1 12.5L12.1 10.5Z" fill="#DDDDDD"/>'
        '</svg>'
    )


class _MethodAnimation(MoveToTarget):
    def __init__(self, mobject: Mobject, methods: list[Callable], **kwargs):
        self.methods = methods
        super().__init__(mobject, **kwargs)


class ApplyMethod(Transform):
    def __init__(self, method: Annotated[Callable, Example("{selected}.scale, 0.5")], *args, **kwargs):
        """
        method is a method of Mobject, *args are arguments for
        that method.  Key word arguments should be passed in
        as the last arg, as a dict, since **kwargs is for
        configuration of the transform itself

        Relies on the fact that mobject methods return the mobject
        """
        self.check_validity_of_input(method)
        self.method = method
        self.method_args = args
        super().__init__(method.__self__, **kwargs)

    def check_validity_of_input(self, method: Callable) -> None:
        if not inspect.ismethod(method):
            raise Exception(
                "Whoops, looks like you accidentally invoked "
                "the method you want to animate"
            )
        assert isinstance(method.__self__, Mobject)

    def create_target(self) -> Mobject:
        method = self.method
        # Make sure it's a list so that args.pop() works
        args = list(self.method_args)

        if len(args) > 0 and isinstance(args[-1], dict):
            method_kwargs = args.pop()
        else:
            method_kwargs = {}
        target = method.__self__.copy()
        method.__func__(target, *args, **method_kwargs)
        return target

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M28.4 7.6Q24.0 7.6 19.6 7.6Q19.6 12.0 19.6 16.4Q24.0 16.4 28.4 16.4Q28.4 12.0 28.4 7.6Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M43.0 8.9Q39.9 8.9 36.7 8.9Q36.7 12.0 36.7 15.1Q39.9 15.1 43.0 15.1Q43.0 12.0 43.0 8.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ApplyPointwiseFunction(ApplyMethod):
    def __init__(
        self,
        function: Annotated[Callable[[np.ndarray], np.ndarray], Example('lambda p: p * 1.5')],
        mobject: Mobject,
        run_time: Duration = 3.0,
        **kwargs
    ):
        super().__init__(mobject.apply_function, function, run_time=run_time, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M12.3 7.8Q8.1 7.8 3.9 7.8Q3.9 12.0 3.9 16.2Q8.1 16.2 12.3 16.2Q12.3 12.0 12.3 7.8Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M29.3 6.7Q24.0 6.7 18.7 6.7Q18.7 12.0 18.7 17.3Q24.0 17.3 29.3 17.3Q29.3 12.0 29.3 6.7Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ApplyPointwiseFunctionToCenter(Transform):
    def __init__(
        self,
        function: Annotated[Callable[[np.ndarray], np.ndarray], Example('lambda p: p + UP')],
        mobject: Mobject,
        **kwargs
    ):
        self.function = function
        super().__init__(mobject, **kwargs)

    def create_target(self) -> Mobject:
        return self.mobject.copy().move_to(self.function(self.mobject.get_center()))

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<g opacity="0.18">'
        '<path d="M30.2 9.7Q24.0 9.7 17.8 9.7Q17.8 15.8 17.8 22.0Q24.0 22.0 30.2 22.0Q30.2 15.8 30.2 9.7Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.32">'
        '<path d="M30.2 7.9Q24.0 7.9 17.8 7.9Q17.8 14.0 17.8 20.2Q24.0 20.2 30.2 20.2Q30.2 14.0 30.2 7.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.55">'
        '<path d="M30.2 3.3Q24.0 3.3 17.8 3.3Q17.8 9.4 17.8 15.6Q24.0 15.6 30.2 15.6Q30.2 9.4 30.2 3.3Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<path d="M30.2 2.0Q24.0 2.0 17.8 2.0Q17.8 8.2 17.8 14.3Q24.0 14.3 30.2 14.3Q30.2 8.2 30.2 2.0Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class FadeToColor(ApplyMethod):
    def __init__(
        self,
        mobject: Mobject,
        color: Annotated[ManimColor, Example('YELLOW')],
        **kwargs
    ):
        super().__init__(mobject.set_color, color, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#62C7D0" fill-opacity="0.60" stroke="#CAEAE3" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#BBE75A" fill-opacity="0.60" stroke="#E8F662" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#FFFF00" fill-opacity="0.60" stroke="#FFFF00" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ScaleInPlace(ApplyMethod):
    def __init__(
        self,
        mobject: Mobject,
        scale_factor: Annotated[Annotated[float, Range(0.1, 4.0, 0.05)], Example('1.5')],
        **kwargs
    ):
        super().__init__(mobject.scale, scale_factor, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M12.3 7.8Q8.1 7.8 3.9 7.8Q3.9 12.0 3.9 16.2Q8.1 16.2 12.3 16.2Q12.3 12.0 12.3 7.8Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M29.3 6.7Q24.0 6.7 18.7 6.7Q18.7 12.0 18.7 17.3Q24.0 17.3 29.3 17.3Q29.3 12.0 29.3 6.7Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ShrinkToCenter(ScaleInPlace):
    def __init__(self, mobject: Mobject, **kwargs):
        super().__init__(mobject, 0, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M26.6 9.4Q24.0 9.4 21.4 9.4Q21.4 12.0 21.4 14.6Q24.0 14.6 26.6 14.6Q26.6 12.0 26.6 9.4Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Q39.9 12.0 39.9 12.0Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Restore(Transform):
    def __init__(self, mobject: Mobject, **kwargs):
        if not hasattr(mobject, "saved_state") or mobject.saved_state is None:
            raise Exception("Trying to restore without having saved")
        super().__init__(mobject, mobject.saved_state, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="8.5" y="8.5" width="7" height="7" rx="1" fill="#58C4DD"/>'
        '<path d="M5 15A7.5 7.5 0 1 0 6.2 7.2" stroke="#DDDDDD" stroke-width="1.4" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M5.4 6L8.4 6L6.9 8.6Z" fill="#DDDDDD"/>'
        '</svg>'
    )


class ApplyFunction(Transform):
    def __init__(
        self,
        function: Annotated[Callable[[Mobject], Mobject], Example('lambda m: m.shift(UP)')],
        mobject: Mobject,
        **kwargs
    ):
        self.function = function
        super().__init__(mobject, **kwargs)

    def create_target(self) -> Mobject:
        target = self.function(self.mobject.copy())
        if not isinstance(target, Mobject):
            raise Exception("Functions passed to ApplyFunction must return object of type Mobject")
        return target

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<g opacity="0.18">'
        '<path d="M30.2 9.7Q24.0 9.7 17.8 9.7Q17.8 15.8 17.8 22.0Q24.0 22.0 30.2 22.0Q30.2 15.8 30.2 9.7Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.32">'
        '<path d="M30.2 7.9Q24.0 7.9 17.8 7.9Q17.8 14.0 17.8 20.2Q24.0 20.2 30.2 20.2Q30.2 14.0 30.2 7.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<g opacity="0.55">'
        '<path d="M30.2 3.3Q24.0 3.3 17.8 3.3Q17.8 9.4 17.8 15.6Q24.0 15.6 30.2 15.6Q30.2 9.4 30.2 3.3Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</g>'
        '<path d="M30.2 2.0Q24.0 2.0 17.8 2.0Q17.8 8.2 17.8 14.3Q24.0 14.3 30.2 14.3Q30.2 8.2 30.2 2.0Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ApplyMatrix(ApplyPointwiseFunction):
    def __init__(
        self,
        matrix: Annotated[npt.ArrayLike, Example('[[0, -1], [1, 0]]')],
        mobject: Mobject,
        **kwargs
    ):
        matrix = self.initialize_matrix(matrix)

        def func(p):
            return np.dot(p, matrix.T)

        super().__init__(func, mobject, **kwargs)

    def initialize_matrix(self, matrix: npt.ArrayLike) -> np.ndarray:
        matrix = np.array(matrix)
        if matrix.shape == (2, 2):
            new_matrix = np.identity(3)
            new_matrix[:2, :2] = matrix
            matrix = new_matrix
        elif matrix.shape != (3, 3):
            raise Exception("Matrix has bad dimensions")
        return matrix

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M13.5 5.9Q7.8 6.2 2.0 6.6Q2.4 12.4 2.7 18.1Q8.5 17.8 14.2 17.4Q13.9 11.6 13.5 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M22.9 5.9Q20.4 9.5 17.9 13.1Q21.5 15.6 25.1 18.1Q27.6 14.5 30.1 10.9Q26.5 8.4 22.9 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Q39.9 5.9 33.8 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class ApplyComplexFunction(ApplyMethod):
    def __init__(
        self,
        function: Annotated[Callable[[complex], complex], Example('lambda z: z ** 2')],
        mobject: Mobject,
        **kwargs
    ):
        self.function = function
        method = mobject.apply_complex_function
        super().__init__(method, function, **kwargs)

    def init_path_func(self) -> None:
        func1 = self.function(complex(1))
        self.path_arc = np.log(func1).imag
        super().init_path_func()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.1 5.5Q7.9 6.1 2.3 6.7Q2.6 12.0 2.3 17.3Q7.9 17.9 14.1 18.5Q14.3 12.0 14.1 5.5Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M26.4 3.5Q20.9 9.5 21.3 15.4Q24.3 12.0 21.3 8.6Q20.9 14.5 26.4 20.5Q29.4 12.0 26.4 3.5Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M39.5 2.0Q34.5 12.0 39.5 22.0Q44.5 12.0 39.5 2.0Q34.5 12.0 39.5 22.0Q44.5 12.0 39.5 2.0Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )

###


class CyclicReplace(Transform):
    def __init__(self, *mobjects: Mobject, path_arc: Angle = 90 * DEG, **kwargs):
        super().__init__(Group(*mobjects), path_arc=path_arc, **kwargs)

    def create_target(self) -> Mobject:
        group = self.mobject
        target = group.copy()
        cycled_targets = [target[-1], *target[:-1]]
        for m1, m2 in zip(cycled_targets, group):
            m1.move_to(m2)
        return target

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class Swap(CyclicReplace):
    """Alternate name for CyclicReplace"""
    pass

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<path d="M14.2 5.9Q8.1 5.9 2.0 5.9Q2.0 12.0 2.0 18.1Q8.1 18.1 14.2 18.1Q14.2 12.0 14.2 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M30.1 5.9Q24.0 5.9 17.9 5.9Q17.9 12.0 17.9 18.1Q24.0 18.1 30.1 18.1Q30.1 12.0 30.1 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M46.0 5.9Q39.9 5.9 33.8 5.9Q33.8 12.0 33.8 18.1Q39.9 18.1 46.0 18.1Q46.0 12.0 46.0 5.9Z" fill="#58C4DD" fill-opacity="0.60" stroke="#C7E9F1" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
