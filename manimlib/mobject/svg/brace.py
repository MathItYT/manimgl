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
    # Drawn 24px wide in the editor's shelf: what reads at that size
    editor_thumbnail_args = ('Square(side_length=0.5)',)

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
        '<path d="M22.0 9.2Q22.0 9.1 22.0 9.1Q22.0 9.1 22.0 9.0Q22.0 8.9 22.0 8.9Q21.9 8.8 21.9 8.8Q21.9 8.8 21.8 8.8Q21.8 8.9 21.8 8.9Q21.7 9.6 21.4 10.0Q21.1 10.5 20.6 10.8Q20.2 11.0 19.8 11.1Q19.5 11.3 19.1 11.3Q16.9 11.3 14.8 11.3Q14.4 11.3 14.0 11.4Q13.6 11.6 13.3 11.9Q12.8 12.3 12.5 12.8Q12.2 13.3 12.0 14.0Q11.8 13.3 11.5 12.8Q11.2 12.3 10.7 11.9Q10.4 11.6 10.0 11.4Q9.6 11.3 9.2 11.3Q7.1 11.3 4.9 11.3Q4.5 11.3 4.2 11.1Q3.8 11.0 3.4 10.8Q2.9 10.5 2.6 10.0Q2.3 9.6 2.2 8.9Q2.2 8.9 2.2 8.8Q2.1 8.8 2.1 8.8Q2.1 8.8 2.0 8.9Q2.0 8.9 2.0 9.0Q2.0 9.1 2.0 9.1Q2.0 9.1 2.0 9.2Q2.1 10.0 2.5 10.7Q2.8 11.3 3.2 11.9Q3.7 12.3 4.1 12.5Q4.5 12.8 4.9 12.8Q7.1 12.8 9.2 12.8Q9.8 12.8 10.2 12.9Q10.7 13.1 11.1 13.3Q11.5 13.6 11.7 14.0Q11.9 14.4 11.9 15.0Q11.9 15.1 11.9 15.1Q11.9 15.2 12.0 15.2Q12.1 15.2 12.1 15.1Q12.1 15.1 12.1 15.0Q12.1 14.4 12.3 14.0Q12.5 13.6 12.9 13.3Q13.3 13.1 13.8 12.9Q14.2 12.8 14.8 12.8Q16.9 12.8 19.1 12.8Q19.5 12.8 19.9 12.5Q20.3 12.3 20.8 11.9Q21.2 11.3 21.5 10.7Q21.9 10.0 22.0 9.2Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class BraceLabel(VMobject):
    # Drawn 24px wide in the editor's shelf: what reads at that size
    editor_thumbnail_args = ('Square(side_length=0.9)', 'r"x"')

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
        '<path d="M22.0 5.2Q22.0 5.2 22.0 5.2Q22.0 5.2 22.0 5.1Q22.0 5.1 22.0 5.0Q21.9 5.0 21.9 5.0Q21.9 5.0 21.8 5.0Q21.8 5.0 21.8 5.1Q21.7 5.4 21.4 5.7Q21.1 6.0 20.6 6.1Q20.2 6.3 19.8 6.3Q19.5 6.4 19.1 6.4Q16.9 6.4 14.8 6.4Q14.4 6.4 14.0 6.5Q13.6 6.5 13.3 6.7Q12.8 6.9 12.5 7.2Q12.2 7.5 12.0 7.9Q11.8 7.5 11.5 7.2Q11.2 6.9 10.7 6.7Q10.4 6.5 10.0 6.5Q9.6 6.4 9.2 6.4Q7.1 6.4 4.9 6.4Q4.5 6.4 4.2 6.3Q3.8 6.3 3.4 6.1Q2.9 6.0 2.6 5.7Q2.3 5.4 2.2 5.1Q2.2 5.0 2.2 5.0Q2.1 5.0 2.1 5.0Q2.1 5.0 2.0 5.0Q2.0 5.1 2.0 5.1Q2.0 5.2 2.0 5.2Q2.0 5.2 2.0 5.2Q2.1 5.7 2.5 6.0Q2.8 6.4 3.2 6.7Q3.7 7.0 4.1 7.1Q4.5 7.2 4.9 7.2Q7.1 7.2 9.2 7.2Q9.8 7.2 10.2 7.3Q10.7 7.4 11.1 7.5Q11.5 7.7 11.7 7.9Q11.9 8.1 11.9 8.4Q11.9 8.5 11.9 8.5Q11.9 8.6 12.0 8.6Q12.1 8.6 12.1 8.5Q12.1 8.5 12.1 8.4Q12.1 8.1 12.3 7.9Q12.5 7.7 12.9 7.5Q13.3 7.4 13.8 7.3Q14.2 7.2 14.8 7.2Q16.9 7.2 19.1 7.2Q19.5 7.2 19.9 7.1Q20.3 7.0 20.8 6.7Q21.2 6.4 21.5 6.0Q21.9 5.7 22.0 5.2Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14.8 14.9L14.5 14.3L13.8 14.1L12.7 14.9L12.2 14.3L10.8 14.3L10.2 14.9L9.9 15.4L9.8 15.9L9.9 15.9L10.1 15.8L10.6 14.9L11.9 14.6L12.0 15.1L11.9 15.9L11.1 18.4L10.5 18.7L10.1 18.6L10.4 18.4L10.5 18.0L10.0 17.6L9.6 17.8L9.7 18.8L10.5 19.0L11.6 18.3L12.0 18.8L12.7 19.0L14.0 18.3L14.3 17.7L14.4 17.2L14.3 17.2L14.2 17.2L13.6 18.2L12.7 18.7L12.2 18.0L12.2 17.7L12.7 15.6L13.1 14.7L13.7 14.4L14.2 14.5L13.8 14.7L13.8 15.4L14.2 15.5L14.8 14.9Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class BraceText(BraceLabel):
    # Drawn 24px wide in the editor's shelf: what reads at that size
    editor_thumbnail_args = ('Square(side_length=0.9)', '"ab"')

    label_constructor: type = TexText

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M22.0 3.8Q22.0 3.8 22.0 3.8Q22.0 3.8 22.0 3.8Q22.0 3.7 22.0 3.7Q21.9 3.6 21.9 3.6Q21.9 3.6 21.8 3.7Q21.8 3.7 21.8 3.7Q21.7 4.1 21.4 4.3Q21.1 4.6 20.6 4.8Q20.2 4.9 19.8 5.0Q19.5 5.0 19.1 5.0Q16.9 5.0 14.8 5.0Q14.4 5.0 14.0 5.1Q13.6 5.2 13.3 5.4Q12.8 5.6 12.5 5.9Q12.2 6.2 12.0 6.6Q11.8 6.2 11.5 5.9Q11.2 5.6 10.7 5.4Q10.4 5.2 10.0 5.1Q9.6 5.0 9.2 5.0Q7.1 5.0 4.9 5.0Q4.5 5.0 4.2 5.0Q3.8 4.9 3.4 4.8Q2.9 4.6 2.6 4.3Q2.3 4.1 2.2 3.7Q2.2 3.7 2.2 3.7Q2.1 3.6 2.1 3.6Q2.1 3.6 2.0 3.7Q2.0 3.7 2.0 3.8Q2.0 3.8 2.0 3.8Q2.0 3.8 2.0 3.8Q2.1 4.3 2.5 4.7Q2.8 5.1 3.2 5.4Q3.7 5.6 4.1 5.7Q4.5 5.9 4.9 5.9Q7.1 5.9 9.2 5.9Q9.8 5.9 10.2 5.9Q10.7 6.0 11.1 6.2Q11.5 6.3 11.7 6.6Q11.9 6.8 11.9 7.1Q11.9 7.1 11.9 7.2Q11.9 7.2 12.0 7.2Q12.1 7.2 12.1 7.2Q12.1 7.1 12.1 7.1Q12.1 6.8 12.3 6.6Q12.5 6.3 12.9 6.2Q13.3 6.0 13.8 5.9Q14.2 5.9 14.8 5.9Q16.9 5.9 19.1 5.9Q19.5 5.9 19.9 5.7Q20.3 5.6 20.8 5.4Q21.2 5.1 21.5 4.7Q21.9 4.3 22.0 3.8Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10.7 17.2L10.7 16.6L10.4 16.0L9.7 15.6L8.8 15.4L7.8 15.7L7.2 16.6L7.4 17.0L7.7 17.1L8.1 17.0L8.2 16.6L8.1 16.3L7.7 16.1L8.2 15.8L8.8 15.6L9.6 16.0L10.0 17.0L7.5 18.1L6.9 19.2L7.5 20.1L8.6 20.4L9.5 20.1L10.0 19.4L10.2 19.9L10.9 20.3L11.5 20.1L11.8 19.3L11.8 18.7L11.5 18.7L11.5 19.3L11.4 19.8L11.1 20.0L10.8 19.8L10.7 17.2ZM10.0 18.7Q10.0 19.4 9.5 19.8Q9.2 20.1 8.7 20.1Q8.3 20.1 8.0 19.8Q7.7 19.6 7.7 19.2Q7.7 18.7 8.2 18.3Q8.7 17.7 10.0 17.7Q10.0 18.2 10.0 18.7Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13.7 16.2Q13.7 14.5 13.7 12.8Q13.7 12.8 13.7 12.8Q13.6 12.8 12.9 12.8Q12.2 12.9 12.1 12.9Q12.1 13.0 12.1 13.2Q12.2 13.2 12.3 13.2Q12.6 13.2 12.8 13.3Q12.9 13.4 13.0 13.6Q13.0 13.6 13.0 16.4Q13.0 16.7 13.0 16.9Q13.0 18.6 13.0 20.2Q13.1 20.2 13.2 20.2Q13.4 19.9 13.6 19.6Q13.9 20.0 14.4 20.2Q14.7 20.4 15.1 20.4Q16.0 20.4 16.7 19.7Q17.4 19.0 17.4 17.9Q17.4 16.9 16.8 16.2Q16.1 15.5 15.2 15.5Q14.8 15.5 14.5 15.6Q14.0 15.8 13.7 16.2ZM15.0 20.1Q14.7 20.1 14.5 20.0Q14.2 19.9 13.9 19.5Q13.9 19.5 13.9 19.5Q13.7 19.3 13.7 19.1Q13.7 17.9 13.7 16.7Q13.7 16.4 14.1 16.1Q14.5 15.7 15.1 15.7Q15.6 15.7 16.0 16.1Q16.5 16.7 16.5 17.8Q16.5 18.3 16.5 18.7Q16.4 19.3 16.1 19.6Q15.9 19.8 15.6 20.0Q15.3 20.1 15.0 20.1Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )


class LineBrace(Brace):
    # Drawn 24px wide in the editor's shelf: what reads at that size
    editor_thumbnail_args = ('Line(LEFT * 0.25, RIGHT * 0.25)',)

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
        '<path d="M2.0 14.8Q2.0 14.9 2.0 14.9Q2.0 14.9 2.0 15.0Q2.0 15.1 2.0 15.1Q2.1 15.2 2.1 15.2Q2.1 15.2 2.2 15.2Q2.2 15.1 2.2 15.1Q2.3 14.4 2.6 14.0Q2.9 13.5 3.4 13.2Q3.8 13.0 4.2 12.9Q4.5 12.7 4.9 12.7Q7.1 12.7 9.2 12.7Q9.6 12.7 10.0 12.6Q10.4 12.4 10.7 12.1Q11.2 11.7 11.5 11.2Q11.8 10.7 12.0 10.0Q12.2 10.7 12.5 11.2Q12.8 11.7 13.3 12.1Q13.6 12.4 14.0 12.6Q14.4 12.7 14.8 12.7Q16.9 12.7 19.1 12.7Q19.5 12.7 19.8 12.9Q20.2 13.0 20.6 13.2Q21.1 13.5 21.4 14.0Q21.7 14.4 21.8 15.1Q21.8 15.1 21.8 15.2Q21.9 15.2 21.9 15.2Q21.9 15.2 22.0 15.1Q22.0 15.1 22.0 15.0Q22.0 14.9 22.0 14.9Q22.0 14.9 22.0 14.8Q21.9 14.0 21.5 13.3Q21.2 12.7 20.8 12.1Q20.3 11.7 19.9 11.5Q19.5 11.2 19.1 11.2Q16.9 11.2 14.8 11.2Q14.2 11.2 13.8 11.1Q13.3 10.9 12.9 10.7Q12.5 10.4 12.3 10.0Q12.1 9.6 12.1 9.0Q12.1 8.9 12.1 8.9Q12.1 8.8 12.0 8.8Q11.9 8.8 11.9 8.9Q11.9 8.9 11.9 9.0Q11.9 9.6 11.7 10.0Q11.5 10.4 11.1 10.7Q10.7 10.9 10.2 11.1Q9.8 11.2 9.2 11.2Q7.1 11.2 4.9 11.2Q4.5 11.2 4.1 11.5Q3.7 11.7 3.2 12.1Q2.8 12.7 2.5 13.3Q2.1 14.0 2.0 14.8Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
