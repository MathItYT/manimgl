from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Text & Math'

import sys
import math
import copy

import numpy as np

from manimlib.constants import DEFAULT_MOBJECT_TO_MOBJECT_BUFF, SMALL_BUFF
from manimlib.constants import DOWN, LEFT, ORIGIN, RIGHT, DL, DR, UL, UP
from manimlib.constants import PI
from manimlib.animation.composition import AnimationGroup
from manimlib.animation.fading import FadeIn
from manimlib.animation.growing import GrowFromCenter
from manimlib.mobject.svg.tex_mobject import Tex
from manimlib.mobject.svg.tex_mobject import TexText
from manimlib.mobject.svg.text_mobject import Text
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.types.vectorized_mobject import VMobject
from manimlib.utils.iterables import listify
from manimlib.utils.space_ops import get_norm
from manimlib.typing import UnsignedFloat

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Iterable

    from manimlib.animation.animation import Animation
    from manimlib.mobject.mobject import Mobject
    from manimlib.typing import Vect3


class Brace(Tex):
    def __init__(
        self,
        mobject: Mobject,
        direction: Vect3 = DOWN,
        buff: float = 0.2,
        tex_string: str = R"\underbrace{\qquad}",
        **kwargs
    ):
        super().__init__(tex_string, **kwargs)
        self._apply_brace_layout(mobject, direction, buff)

    def _apply_brace_layout(
        self,
        mobject: Mobject,
        direction: Vect3 = DOWN,
        buff: float = 0.2,
    ) -> None:
        points = self.get_all_points()
        if len(points) == 0:
            self.tip_point_index = 0
            return

        angle = -math.atan2(*direction[:2]) + PI
        mobject.rotate(-angle, about_point=ORIGIN)
        left = mobject.get_corner(DL)
        right = mobject.get_corner(DR)
        target_width = right[0] - left[0]

        self.tip_point_index = int(np.argmin(points[:, 1]))
        self.set_initial_width(target_width)
        self.shift(left - self.get_corner(UL) + buff * DOWN)
        for mob in mobject, self:
            mob.rotate(angle, about_point=ORIGIN)

    @classmethod
    async def create(
        cls,
        mobject: Mobject,
        direction: Vect3 = DOWN,
        buff: float = 0.2,
        tex_string: str = R"\underbrace{\qquad}",
        **kwargs
    ) -> Brace:
        if sys.platform != "emscripten":
            return cls(mobject, direction=direction, buff=buff, tex_string=tex_string, **kwargs)
        tex_mob = await Tex.create(tex_string, **kwargs)
        obj = cls.__new__(cls)
        obj.__dict__.update(tex_mob.__dict__)
        obj.set_submobjects(list(tex_mob.submobjects))
        obj._apply_brace_layout(mobject, direction, buff)
        return obj

    def set_initial_width(self, width: UnsignedFloat):
        width_diff = width - self.get_width()
        if width_diff > 0 and len(self) >= 6:
            for tip, rect, vect in [(self[0], self[1], RIGHT), (self[5], self[4], LEFT)]:
                rect.set_width(
                    width_diff / 2 + rect.get_width(),
                    about_edge=vect, stretch=True
                )
                tip.shift(-width_diff / 2 * vect)
        else:
            self.set_width(width, stretch=True)
        return self

    def put_at_tip(
        self,
        mob: Mobject,
        use_next_to: bool = True,
        **kwargs
    ):
        if use_next_to:
            mob.next_to(
                self.get_tip(),
                np.round(self.get_direction()),
                **kwargs
            )
        else:
            mob.move_to(self.get_tip())
            buff = kwargs.get("buff", DEFAULT_MOBJECT_TO_MOBJECT_BUFF)
            shift_distance = mob.get_width() / 2.0 + buff
            mob.shift(self.get_direction() * shift_distance)
        return self

    def get_text(self, text: str, **kwargs) -> Text:
        buff = kwargs.pop("buff", SMALL_BUFF)
        text_mob = Text(text, **kwargs)
        self.put_at_tip(text_mob, buff=buff)
        return text_mob

    async def get_text_async(self, text: str, **kwargs) -> Text:
        import inspect
        buff = kwargs.pop("buff", SMALL_BUFF)
        text_mob = Text.create(text, **kwargs)
        if inspect.isawaitable(text_mob):
            text_mob = await text_mob
        self.put_at_tip(text_mob, buff=buff)
        return text_mob

    def get_tex(self, *tex: str, **kwargs) -> Tex:
        buff = kwargs.pop("buff", SMALL_BUFF)
        tex_mob = Tex(*tex, **kwargs)
        self.put_at_tip(tex_mob, buff=buff)
        return tex_mob

    async def get_tex_async(self, *tex: str, **kwargs) -> Tex:
        import inspect
        buff = kwargs.pop("buff", SMALL_BUFF)
        tex_mob = Tex.create(*tex, **kwargs)
        if inspect.isawaitable(tex_mob):
            tex_mob = await tex_mob
        self.put_at_tip(tex_mob, buff=buff)
        return tex_mob

    def get_tip(self) -> np.ndarray:
        # Very specific to the LaTeX representation
        # of a brace, but it's the only way I can think
        # of to get the tip regardless of orientation.
        return self.get_all_points()[self.tip_point_index]

    def get_direction(self) -> np.ndarray:
        vect = self.get_tip() - self.get_center()
        return vect / get_norm(vect)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 11.3Q22.0 11.3 22.0 11.3Q22.0 11.3 22.0 11.3Q22.0 11.2 22.0 11.2Q21.9 11.2 21.9 11.2Q21.9 11.2 21.8 11.2Q21.8 11.2 21.8 11.2Q21.7 11.4 21.4 11.5Q21.1 11.6 20.6 11.7Q20.2 11.8 19.8 11.8Q19.5 11.8 19.1 11.8Q16.9 11.8 14.8 11.8Q14.4 11.8 14.0 11.9Q13.6 11.9 13.3 12.0Q12.8 12.1 12.5 12.2Q12.2 12.3 12.0 12.5Q11.8 12.3 11.5 12.2Q11.2 12.1 10.7 12.0Q10.4 11.9 10.0 11.9Q9.6 11.8 9.2 11.8Q7.1 11.8 4.9 11.8Q4.5 11.8 4.2 11.8Q3.8 11.8 3.4 11.7Q2.9 11.6 2.6 11.5Q2.3 11.4 2.2 11.2Q2.2 11.2 2.2 11.2Q2.1 11.2 2.1 11.2Q2.1 11.2 2.0 11.2Q2.0 11.2 2.0 11.3Q2.0 11.3 2.0 11.3Q2.0 11.3 2.0 11.3Q2.1 11.5 2.5 11.7Q2.8 11.8 3.2 12.0Q3.7 12.1 4.1 12.1Q4.5 12.2 4.9 12.2Q7.1 12.2 9.2 12.2Q9.8 12.2 10.2 12.2Q10.7 12.3 11.1 12.3Q11.5 12.4 11.7 12.5Q11.9 12.6 11.9 12.7Q11.9 12.8 11.9 12.8Q11.9 12.8 12.0 12.8Q12.1 12.8 12.1 12.8Q12.1 12.8 12.1 12.7Q12.1 12.6 12.3 12.5Q12.5 12.4 12.9 12.3Q13.3 12.3 13.8 12.2Q14.2 12.2 14.8 12.2Q16.9 12.2 19.1 12.2Q19.5 12.2 19.9 12.1Q20.3 12.1 20.8 12.0Q21.2 11.8 21.5 11.7Q21.9 11.5 22.0 11.3Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class BraceLabel(VMobject):
    label_constructor: type = Tex

    def __init__(
        self,
        obj: VMobject | list[VMobject],
        text: str | Iterable[str],
        brace_direction: Vect3 = DOWN,
        label_scale: float = 1.0,
        label_buff: float = DEFAULT_MOBJECT_TO_MOBJECT_BUFF,
        **kwargs
    ) -> None:
        super().__init__(**kwargs)
        self.brace_direction = brace_direction
        self.label_scale = label_scale
        self.label_buff = label_buff

        if isinstance(obj, list):
            obj = VGroup(*obj)
        self.brace = Brace(obj, brace_direction, **kwargs)

        self.label = self.label_constructor(*listify(text), **kwargs)
        self.label.scale(self.label_scale)

        self.brace.put_at_tip(self.label, buff=self.label_buff)
        self.set_submobjects([self.brace, self.label])

    @classmethod
    async def create(
        cls,
        obj: VMobject | list[VMobject],
        text: str | Iterable[str],
        brace_direction: np.ndarray = DOWN,
        label_scale: float = 1.0,
        label_buff: float = DEFAULT_MOBJECT_TO_MOBJECT_BUFF,
        **kwargs
    ) -> BraceLabel:
        import inspect
        if sys.platform != "emscripten":
            return cls(
                obj,
                text,
                brace_direction=brace_direction,
                label_scale=label_scale,
                label_buff=label_buff,
                **kwargs,
            )
        inst = cls.__new__(cls)
        VMobject.__init__(inst, **kwargs)
        inst.brace_direction = brace_direction
        inst.label_scale = label_scale
        inst.label_buff = label_buff

        if isinstance(obj, list):
            obj = VGroup(*obj)
        inst.brace = await Brace.create(obj, brace_direction, **kwargs)

        ctor = getattr(inst.label_constructor, "create", inst.label_constructor)
        label = ctor(*listify(text), **kwargs)
        if inspect.isawaitable(label):
            label = await label
        inst.label = label
        inst.label.scale(inst.label_scale)

        inst.brace.put_at_tip(inst.label, buff=inst.label_buff)
        inst.set_submobjects([inst.brace, inst.label])
        return inst

    def creation_anim(
        self,
        label_anim: Animation = FadeIn,
        brace_anim: Animation = GrowFromCenter
    ) -> AnimationGroup:
        return AnimationGroup(brace_anim(self.brace), label_anim(self.label))

    def shift_brace(self, obj: VMobject | list[VMobject], **kwargs):
        if isinstance(obj, list):
            obj = VMobject(*obj)
        self.brace = Brace(obj, self.brace_direction, **kwargs)
        self.brace.put_at_tip(self.label)
        self.submobjects[0] = self.brace
        return self

    async def shift_brace_async(self, obj: VMobject | list[VMobject], **kwargs):
        if isinstance(obj, list):
            obj = VMobject(*obj)
        self.brace = await Brace.create(obj, self.brace_direction, **kwargs)
        self.brace.put_at_tip(self.label)
        self.submobjects[0] = self.brace
        return self

    def change_label(self, *text: str, **kwargs):
        self.label = self.label_constructor(*text, **kwargs)
        if self.label_scale != 1:
            self.label.scale(self.label_scale)

        self.brace.put_at_tip(self.label)
        self.submobjects[1] = self.label
        return self

    async def change_label_async(self, *text: str, **kwargs):
        import inspect
        ctor = getattr(self.label_constructor, "create", self.label_constructor)
        label = ctor(*text, **kwargs)
        if inspect.isawaitable(label):
            label = await label
        self.label = label
        if self.label_scale != 1:
            self.label.scale(self.label_scale)

        self.brace.put_at_tip(self.label)
        self.submobjects[1] = self.label
        return self

    def change_brace_label(self, obj: VMobject | list[VMobject], *text: str):
        self.shift_brace(obj)
        self.change_label(*text)
        return self

    async def change_brace_label_async(self, obj: VMobject | list[VMobject], *text: str):
        await self.shift_brace_async(obj)
        await self.change_label_async(*text)
        return self

    def copy(self):
        copy_mobject = copy.copy(self)
        copy_mobject.brace = self.brace.copy()
        copy_mobject.label = self.label.copy()
        copy_mobject.set_submobjects([copy_mobject.brace, copy_mobject.label])

        return copy_mobject

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 8.5Q22.0 8.5 22.0 8.5Q22.0 8.5 22.0 8.5Q22.0 8.4 22.0 8.4Q21.9 8.4 21.9 8.4Q21.9 8.4 21.8 8.4Q21.8 8.4 21.8 8.4Q21.7 8.6 21.4 8.7Q21.1 8.8 20.6 8.9Q20.2 9.0 19.8 9.0Q19.5 9.0 19.1 9.0Q16.9 9.0 14.8 9.0Q14.4 9.0 14.0 9.1Q13.6 9.1 13.3 9.2Q12.8 9.3 12.5 9.4Q12.2 9.5 12.0 9.7Q11.8 9.5 11.5 9.4Q11.2 9.3 10.7 9.2Q10.4 9.1 10.0 9.1Q9.6 9.0 9.2 9.0Q7.1 9.0 4.9 9.0Q4.5 9.0 4.2 9.0Q3.8 9.0 3.4 8.9Q2.9 8.8 2.6 8.7Q2.3 8.6 2.2 8.4Q2.2 8.4 2.2 8.4Q2.1 8.4 2.1 8.4Q2.1 8.4 2.0 8.4Q2.0 8.4 2.0 8.5Q2.0 8.5 2.0 8.5Q2.0 8.5 2.0 8.5Q2.1 8.7 2.5 8.9Q2.8 9.0 3.2 9.2Q3.7 9.3 4.1 9.3Q4.5 9.4 4.9 9.4Q7.1 9.4 9.2 9.4Q9.8 9.4 10.2 9.4Q10.7 9.5 11.1 9.5Q11.5 9.6 11.7 9.7Q11.9 9.8 11.9 9.9Q11.9 10.0 11.9 10.0Q11.9 10.0 12.0 10.0Q12.1 10.0 12.1 10.0Q12.1 10.0 12.1 9.9Q12.1 9.8 12.3 9.7Q12.5 9.6 12.9 9.5Q13.3 9.5 13.8 9.4Q14.2 9.4 14.8 9.4Q16.9 9.4 19.1 9.4Q19.5 9.4 19.9 9.3Q20.3 9.3 20.8 9.2Q21.2 9.0 21.5 8.9Q21.9 8.7 22.0 8.5Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.4 13.5Q9.4 13.5 9.3 13.5Q9.3 13.4 9.2 13.4Q9.0 13.4 8.8 13.4Q8.9 13.1 9.0 12.9Q9.0 12.7 9.0 12.7Q9.0 12.6 9.0 12.5Q8.9 12.5 8.8 12.5Q8.8 12.5 8.7 12.6Q8.7 12.6 8.6 12.7Q8.5 13.1 8.5 13.4Q8.2 13.4 8.0 13.4Q7.9 13.4 7.9 13.5Q7.9 13.5 7.9 13.6Q7.9 13.6 7.9 13.6Q7.9 13.6 8.0 13.6Q8.2 13.6 8.4 13.6Q8.2 14.3 8.1 14.7Q8.1 15.1 8.1 15.1Q8.1 15.3 8.2 15.5Q8.3 15.6 8.5 15.6Q8.7 15.6 8.8 15.5Q8.9 15.5 9.0 15.3Q9.1 15.2 9.1 15.1Q9.2 15.0 9.2 14.9Q9.3 14.9 9.3 14.9Q9.3 14.8 9.3 14.8Q9.3 14.8 9.3 14.8Q9.2 14.8 9.2 14.8Q9.2 14.8 9.2 14.8Q9.1 14.8 9.1 14.8Q9.0 15.2 8.8 15.3Q8.7 15.4 8.5 15.4Q8.5 15.4 8.4 15.4Q8.4 15.3 8.4 15.3Q8.4 15.2 8.4 15.1Q8.4 15.1 8.4 15.0Q8.6 14.3 8.8 13.6Q9.0 13.6 9.2 13.6Q9.3 13.6 9.3 13.6Q9.4 13.6 9.4 13.5Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.1 14.9Q10.1 14.8 10.1 14.7Q10.1 14.6 10.2 14.4Q10.3 14.4 10.4 14.4Q10.7 14.4 10.8 14.4Q11.0 14.4 11.1 14.3Q11.3 14.3 11.3 14.2Q11.4 14.1 11.5 14.0Q11.5 14.0 11.5 13.9Q11.5 13.9 11.5 13.8Q11.5 13.6 11.4 13.5Q11.2 13.4 11.0 13.4Q10.9 13.4 10.7 13.4Q10.6 13.5 10.4 13.5Q10.1 13.7 9.9 14.0Q9.7 14.3 9.7 14.7Q9.7 15.1 9.9 15.3Q10.1 15.6 10.5 15.6Q10.7 15.6 10.9 15.5Q11.0 15.5 11.2 15.4Q11.3 15.3 11.4 15.3Q11.5 15.2 11.5 15.1Q11.6 15.1 11.6 15.0Q11.6 15.0 11.6 15.0Q11.6 15.0 11.6 15.0Q11.6 14.9 11.5 14.9Q11.5 14.9 11.5 14.9Q11.5 15.0 11.4 15.0Q11.3 15.1 11.2 15.3Q11.0 15.4 10.8 15.4Q10.7 15.4 10.7 15.4Q10.6 15.5 10.5 15.5Q10.3 15.5 10.2 15.3Q10.1 15.1 10.1 14.9ZM11.3 13.8Q11.3 14.1 11.1 14.2Q10.9 14.3 10.4 14.3Q10.3 14.3 10.2 14.3Q10.3 14.1 10.4 13.9Q10.5 13.7 10.6 13.7Q10.7 13.6 10.8 13.6Q10.9 13.5 11.0 13.5Q11.1 13.5 11.2 13.6Q11.3 13.7 11.3 13.8Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.3 13.7Q14.3 13.6 14.2 13.5Q14.1 13.4 13.9 13.4Q13.7 13.4 13.6 13.5Q13.5 13.6 13.4 13.7Q13.3 13.6 13.2 13.5Q13.0 13.4 12.8 13.4Q12.7 13.4 12.5 13.5Q12.4 13.6 12.3 13.7Q12.2 13.9 12.1 14.0Q12.1 14.1 12.1 14.2Q12.1 14.2 12.1 14.2Q12.1 14.2 12.1 14.2Q12.2 14.2 12.2 14.2Q12.2 14.2 12.2 14.2Q12.3 13.9 12.4 13.7Q12.6 13.5 12.8 13.5Q12.9 13.5 13.0 13.6Q13.1 13.7 13.1 13.8Q13.1 13.9 13.0 14.2Q12.9 14.5 12.8 15.0Q12.7 15.2 12.6 15.3Q12.5 15.5 12.4 15.5Q12.3 15.5 12.3 15.4Q12.2 15.4 12.2 15.4Q12.3 15.4 12.3 15.3Q12.4 15.2 12.4 15.2Q12.4 15.1 12.3 15.0Q12.3 15.0 12.2 15.0Q12.1 15.0 12.0 15.1Q11.9 15.1 11.9 15.3Q11.9 15.4 12.0 15.5Q12.2 15.6 12.4 15.6Q12.5 15.6 12.6 15.5Q12.8 15.4 12.9 15.3Q12.9 15.4 13.1 15.5Q13.2 15.6 13.4 15.6Q13.6 15.6 13.7 15.5Q13.9 15.4 14.0 15.3Q14.1 15.1 14.1 15.0Q14.2 14.9 14.2 14.8Q14.2 14.8 14.1 14.8Q14.1 14.8 14.1 14.8Q14.1 14.8 14.0 14.8Q14.0 14.8 14.0 14.8Q13.9 15.1 13.8 15.3Q13.6 15.5 13.4 15.5Q13.3 15.5 13.2 15.4Q13.2 15.3 13.2 15.2Q13.2 15.1 13.2 15.0Q13.2 14.9 13.2 14.7Q13.3 14.4 13.4 14.1Q13.5 13.8 13.6 13.7Q13.7 13.5 13.9 13.5Q13.9 13.5 13.9 13.6Q14.0 13.6 14.0 13.6Q13.9 13.6 13.9 13.7Q13.8 13.7 13.8 13.8Q13.8 13.9 13.9 14.0Q13.9 14.0 14.0 14.0Q14.2 14.0 14.2 13.9Q14.3 13.9 14.3 13.7Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M16.1 13.5Q16.1 13.5 16.1 13.5Q16.1 13.4 16.0 13.4Q15.8 13.4 15.6 13.4Q15.7 13.1 15.7 12.9Q15.8 12.7 15.8 12.7Q15.8 12.6 15.7 12.5Q15.7 12.5 15.6 12.5Q15.5 12.5 15.5 12.6Q15.4 12.6 15.4 12.7Q15.3 13.1 15.2 13.4Q15.0 13.4 14.8 13.4Q14.7 13.4 14.7 13.5Q14.6 13.5 14.6 13.6Q14.6 13.6 14.7 13.6Q14.7 13.6 14.8 13.6Q15.0 13.6 15.2 13.6Q15.0 14.3 14.9 14.7Q14.8 15.1 14.8 15.1Q14.8 15.3 15.0 15.5Q15.1 15.6 15.3 15.6Q15.4 15.6 15.6 15.5Q15.7 15.5 15.8 15.3Q15.9 15.2 15.9 15.1Q16.0 15.0 16.0 14.9Q16.0 14.9 16.0 14.9Q16.1 14.8 16.1 14.8Q16.1 14.8 16.0 14.8Q16.0 14.8 16.0 14.8Q16.0 14.8 15.9 14.8Q15.9 14.8 15.9 14.8Q15.8 15.2 15.6 15.3Q15.5 15.4 15.3 15.4Q15.2 15.4 15.2 15.4Q15.2 15.3 15.2 15.3Q15.2 15.2 15.2 15.1Q15.2 15.1 15.2 15.0Q15.4 14.3 15.5 13.6Q15.8 13.6 16.0 13.6Q16.1 13.6 16.1 13.6Q16.1 13.6 16.1 13.5Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class BraceText(BraceLabel):
    label_constructor: type = TexText

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 8.5Q22.0 8.5 22.0 8.5Q22.0 8.5 22.0 8.5Q22.0 8.5 22.0 8.4Q21.9 8.4 21.9 8.4Q21.9 8.4 21.8 8.4Q21.8 8.5 21.8 8.5Q21.7 8.6 21.4 8.7Q21.1 8.9 20.6 8.9Q20.2 9.0 19.8 9.0Q19.5 9.0 19.1 9.0Q16.9 9.0 14.8 9.0Q14.4 9.0 14.0 9.1Q13.6 9.1 13.3 9.2Q12.8 9.3 12.5 9.4Q12.2 9.6 12.0 9.7Q11.8 9.6 11.5 9.4Q11.2 9.3 10.7 9.2Q10.4 9.1 10.0 9.1Q9.6 9.0 9.2 9.0Q7.1 9.0 4.9 9.0Q4.5 9.0 4.2 9.0Q3.8 9.0 3.4 8.9Q2.9 8.9 2.6 8.7Q2.3 8.6 2.2 8.5Q2.2 8.5 2.2 8.4Q2.1 8.4 2.1 8.4Q2.1 8.4 2.0 8.4Q2.0 8.5 2.0 8.5Q2.0 8.5 2.0 8.5Q2.0 8.5 2.0 8.5Q2.1 8.7 2.5 8.9Q2.8 9.1 3.2 9.2Q3.7 9.3 4.1 9.4Q4.5 9.4 4.9 9.4Q7.1 9.4 9.2 9.4Q9.8 9.4 10.2 9.5Q10.7 9.5 11.1 9.6Q11.5 9.6 11.7 9.7Q11.9 9.8 11.9 10.0Q11.9 10.0 11.9 10.0Q11.9 10.0 12.0 10.0Q12.1 10.0 12.1 10.0Q12.1 10.0 12.1 10.0Q12.1 9.8 12.3 9.7Q12.5 9.6 12.9 9.6Q13.3 9.5 13.8 9.5Q14.2 9.4 14.8 9.4Q16.9 9.4 19.1 9.4Q19.5 9.4 19.9 9.4Q20.3 9.3 20.8 9.2Q21.2 9.1 21.5 8.9Q21.9 8.7 22.0 8.5Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M9.3 14.9Q9.3 15.1 9.3 15.3Q9.2 15.4 9.0 15.4Q8.8 15.4 8.8 15.3Q8.7 15.2 8.7 14.9Q8.7 14.3 8.7 13.6Q9.0 13.6 9.4 13.6Q9.4 13.5 9.4 13.4Q9.0 13.4 8.7 13.4Q8.7 13.0 8.7 12.5Q8.6 12.5 8.6 12.5Q8.6 12.9 8.4 13.2Q8.2 13.5 7.9 13.5Q7.9 13.5 7.9 13.6Q8.1 13.6 8.3 13.6Q8.3 14.2 8.3 14.9Q8.3 15.2 8.5 15.3Q8.6 15.6 8.9 15.6Q9.2 15.6 9.3 15.4Q9.5 15.2 9.5 14.9Q9.5 14.8 9.5 14.6Q9.4 14.6 9.3 14.6Q9.3 14.8 9.3 14.9Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11.6 15.0Q11.5 15.2 11.3 15.4Q11.1 15.4 11.0 15.4Q10.8 15.4 10.7 15.4Q10.7 15.4 10.6 15.3Q10.4 15.2 10.3 15.0Q10.3 14.8 10.3 14.5Q10.3 14.4 10.3 14.4Q11.0 14.4 11.7 14.4Q11.7 14.4 11.7 14.4Q11.7 14.4 11.7 14.3Q11.7 13.9 11.5 13.6Q11.3 13.3 10.9 13.3Q10.4 13.3 10.1 13.7Q9.9 14.0 9.9 14.4Q9.9 14.9 10.2 15.3Q10.5 15.6 10.9 15.6Q11.3 15.6 11.6 15.3Q11.7 15.1 11.7 14.9Q11.7 14.9 11.7 14.9Q11.7 14.9 11.7 14.9Q11.7 14.9 11.6 14.9Q11.6 14.9 11.6 15.0ZM10.9 13.5Q11.2 13.5 11.3 13.8Q11.4 14.0 11.4 14.3Q11.4 14.3 11.4 14.3Q10.8 14.3 10.3 14.3Q10.3 14.3 10.3 14.3Q10.3 13.8 10.5 13.6Q10.7 13.5 10.9 13.5Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.2 14.3Q13.0 14.0 12.8 13.8Q12.8 13.8 12.8 13.7Q12.8 13.7 12.8 13.7Q12.8 13.6 12.8 13.6Q12.9 13.6 12.9 13.6Q12.9 13.5 12.9 13.4Q12.9 13.4 12.7 13.4Q12.5 13.4 12.4 13.4Q12.3 13.4 12.0 13.4Q12.0 13.4 12.0 13.4Q12.0 13.5 12.0 13.6Q12.2 13.6 12.2 13.6Q12.3 13.6 12.4 13.7Q12.5 13.8 12.6 13.9Q12.9 14.3 13.0 14.5Q12.9 14.6 12.8 14.8Q12.7 14.9 12.6 15.0Q12.5 15.1 12.5 15.1Q12.4 15.2 12.3 15.3Q12.1 15.4 11.9 15.4Q11.9 15.4 11.9 15.5Q12.0 15.5 12.1 15.5Q12.3 15.5 12.4 15.5Q12.4 15.5 12.5 15.5Q12.7 15.5 12.8 15.5Q12.8 15.5 12.8 15.5Q12.8 15.5 12.8 15.5Q12.8 15.4 12.8 15.4Q12.7 15.4 12.7 15.3Q12.7 15.3 12.7 15.2Q12.7 15.2 12.7 15.1Q12.7 15.1 12.8 15.0Q12.9 14.8 13.1 14.6Q13.3 14.9 13.5 15.2Q13.6 15.2 13.6 15.2Q13.6 15.2 13.6 15.3Q13.6 15.3 13.5 15.3Q13.4 15.4 13.4 15.4Q13.4 15.4 13.4 15.5Q13.5 15.5 13.7 15.5Q13.9 15.5 13.9 15.5Q14.0 15.5 14.2 15.5Q14.3 15.5 14.4 15.5Q14.4 15.4 14.4 15.4Q14.2 15.4 14.1 15.3Q14.0 15.3 13.9 15.2Q13.8 15.0 13.6 14.8Q13.4 14.6 13.3 14.4Q13.5 14.1 13.6 13.9Q13.9 13.6 14.3 13.6Q14.3 13.6 14.3 13.6Q14.3 13.5 14.3 13.4Q14.3 13.4 14.3 13.4Q14.0 13.4 13.9 13.4Q13.8 13.4 13.5 13.4Q13.4 13.4 13.4 13.4Q13.4 13.5 13.4 13.6Q13.5 13.6 13.5 13.6Q13.6 13.7 13.6 13.7Q13.6 13.8 13.5 13.9Q13.5 13.9 13.2 14.3Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15.9 14.9Q15.9 15.1 15.8 15.3Q15.8 15.4 15.6 15.4Q15.4 15.4 15.3 15.3Q15.3 15.2 15.3 14.9Q15.3 14.3 15.3 13.6Q15.6 13.6 16.0 13.6Q16.0 13.5 16.0 13.4Q15.6 13.4 15.3 13.4Q15.3 13.0 15.3 12.5Q15.2 12.5 15.2 12.5Q15.2 12.9 15.0 13.2Q14.8 13.5 14.5 13.5Q14.5 13.5 14.5 13.6Q14.7 13.6 14.9 13.6Q14.9 14.2 14.9 14.9Q14.9 15.2 15.1 15.3Q15.2 15.6 15.5 15.6Q15.8 15.6 15.9 15.4Q16.0 15.2 16.0 14.9Q16.0 14.8 16.0 14.6Q16.0 14.6 15.9 14.6Q15.9 14.8 15.9 14.9Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class LineBrace(Brace):
    def __init__(self, line: Line, direction: Vect3 = UP, **kwargs):
        angle = line.get_angle()
        line.rotate(-angle)
        super().__init__(line, direction, **kwargs)
        line.rotate(angle)
        self.rotate(angle, about_point=line.get_center())

    @classmethod
    async def create(cls, line: Line, direction=UP, **kwargs) -> LineBrace:
        if sys.platform != "emscripten":
            return cls(line, direction=direction, **kwargs)
        angle = line.get_angle()
        line.rotate(-angle)
        brace = await super().create(line, direction, **kwargs)
        line.rotate(angle)
        brace.rotate(angle, about_point=line.get_center())
        return brace

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M2.0 12.7Q2.0 12.7 2.0 12.7Q2.0 12.7 2.0 12.7Q2.0 12.8 2.0 12.8Q2.1 12.8 2.1 12.8Q2.1 12.8 2.2 12.8Q2.2 12.8 2.2 12.8Q2.3 12.6 2.6 12.5Q2.9 12.4 3.4 12.3Q3.8 12.2 4.2 12.2Q4.5 12.2 4.9 12.2Q7.1 12.2 9.2 12.2Q9.6 12.2 10.0 12.1Q10.4 12.1 10.7 12.0Q11.2 11.9 11.5 11.8Q11.8 11.7 12.0 11.5Q12.2 11.7 12.5 11.8Q12.8 11.9 13.3 12.0Q13.6 12.1 14.0 12.1Q14.4 12.2 14.8 12.2Q16.9 12.2 19.1 12.2Q19.5 12.2 19.8 12.2Q20.2 12.2 20.6 12.3Q21.1 12.4 21.4 12.5Q21.7 12.6 21.8 12.8Q21.8 12.8 21.8 12.8Q21.9 12.8 21.9 12.8Q21.9 12.8 22.0 12.8Q22.0 12.8 22.0 12.7Q22.0 12.7 22.0 12.7Q22.0 12.7 22.0 12.7Q21.9 12.5 21.5 12.3Q21.2 12.2 20.8 12.0Q20.3 11.9 19.9 11.9Q19.5 11.8 19.1 11.8Q16.9 11.8 14.8 11.8Q14.2 11.8 13.8 11.8Q13.3 11.7 12.9 11.7Q12.5 11.6 12.3 11.5Q12.1 11.4 12.1 11.3Q12.1 11.2 12.1 11.2Q12.1 11.2 12.0 11.2Q11.9 11.2 11.9 11.2Q11.9 11.2 11.9 11.3Q11.9 11.4 11.7 11.5Q11.5 11.6 11.1 11.7Q10.7 11.7 10.2 11.8Q9.8 11.8 9.2 11.8Q7.1 11.8 4.9 11.8Q4.5 11.8 4.1 11.9Q3.7 11.9 3.2 12.0Q2.8 12.2 2.5 12.3Q2.1 12.5 2.0 12.7Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
