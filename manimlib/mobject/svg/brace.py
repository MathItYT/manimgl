from __future__ import annotations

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

    def set_initial_width(self, width: float):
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


class BraceLabel(VMobject):
    label_constructor: type = Tex

    def __init__(
        self,
        obj: VMobject | list[VMobject],
        text: str | Iterable[str],
        brace_direction: np.ndarray = DOWN,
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


class BraceText(BraceLabel):
    label_constructor: type = TexText


class LineBrace(Brace):
    def __init__(self, line: Line, direction=UP, **kwargs):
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
