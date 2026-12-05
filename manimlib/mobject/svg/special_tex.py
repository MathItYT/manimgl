from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Text & Math'

from manimlib.constants import MED_SMALL_BUFF, DEFAULT_MOBJECT_COLOR, GREY_C
from manimlib.constants import DOWN, LEFT, RIGHT, UP
from manimlib.constants import FRAME_WIDTH
from manimlib.constants import MED_LARGE_BUFF, SMALL_BUFF
from manimlib.mobject.geometry import Line
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.mobject.svg.tex_mobject import TexText
from manimlib.typing import FontSize, UnsignedFloat


from typing import TYPE_CHECKING
from manimlib.typing import StrokeStyle

if TYPE_CHECKING:
    from manimlib.typing import Annotated, Example
    from manimlib.typing import CompilableText, FontSize
    from manimlib.typing import ManimColor, Vect3


class BulletedList(VGroup):
    def __init__(
        self,
        *items: Annotated[CompilableText, Example('"First item", "Second item"')],
        buff: float = MED_LARGE_BUFF,
        aligned_edge: Vect3 = LEFT,
        numbered: bool = False,
        **kwargs
    ):
        labelled_content = [R"\item " + item for item in items]
        enum_str = "enumerate" if numbered else "itemize"
        tex_string = "\n".join([
            fR"\begin{{{enum_str}}}",
            *labelled_content,
            fR"\end{{{enum_str}}}"
        ])
        tex_text = TexText(tex_string, isolate=labelled_content, **kwargs)
        lines = (tex_text.select_part(part) for part in labelled_content)

        super().__init__(*lines)

        self.arrange(DOWN, buff=buff, aligned_edge=aligned_edge)

    @classmethod
    async def create(
        cls,
        *items: str,
        buff: float = MED_LARGE_BUFF,
        aligned_edge: Vect3 = LEFT,
        numbered: bool = False,
        **kwargs
    ) -> BulletedList:
        import inspect, sys
        if sys.platform != "emscripten":
            return cls(*items, buff=buff, aligned_edge=aligned_edge, numbered=numbered, **kwargs)
        labelled_content = [R"\item " + item for item in items]
        enum_str = "enumerate" if numbered else "itemize"
        tex_string = "\n".join([
            fR"\begin{{{enum_str}}}",
            *labelled_content,
            fR"\end{{{enum_str}}}"
        ])
        tex_text = TexText.create(tex_string, isolate=labelled_content, **kwargs)
        if inspect.isawaitable(tex_text):
            tex_text = await tex_text
        lines = (tex_text.select_part(part) for part in labelled_content)
        inst = cls.__new__(cls)
        VGroup.__init__(inst, *lines)
        inst.arrange(DOWN, buff=buff, aligned_edge=aligned_edge)
        return inst

    def fade_all_but(self, index: int, opacity: float = 0.25, scale_factor=0.7) -> None:
        max_dot_height = max([item[0].get_height() for item in self.submobjects])
        for i, part in enumerate(self.submobjects):
            trg_dot_height = (1.0 if i == index else scale_factor) * max_dot_height
            part.set_fill(opacity=(1.0 if i == index else opacity))
            part.scale(trg_dot_height / part[0].get_height(), about_edge=LEFT)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<polygon points="2,10 7,10 7,10 15,10 18,10 18,10 18,9 18,8 18,8 12,7 4,7 2,7" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '<polygon points="2,17 2,17 3,17 18,17 22,17 22,16 22,15 22,15 21,15 15,14 13,14 4,14 4,14 3,14 2,14 2,14" fill="#FFFFFF" fill-opacity="0.70" stroke="#FFFFFF" stroke-width="0.8"/>'
        '</svg>'
    )


class TexTextFromPresetString(TexText):
    tex: str = ""
    default_color: ManimColor = DEFAULT_MOBJECT_COLOR

    def __init__(self, **kwargs):
        super().__init__(
            self.tex,
            color=kwargs.pop("color", self.default_color),
            **kwargs
        )

    @classmethod
    async def create(cls, **kwargs) -> TexTextFromPresetString:
        import inspect, sys
        if sys.platform != "emscripten":
            return cls(**kwargs)
        tex_mob = TexText.create(
            cls.tex,
            color=kwargs.pop("color", cls.default_color),
            **kwargs
        )
        if inspect.isawaitable(tex_mob):
            tex_mob = await tex_mob
        obj = cls.__new__(cls)
        obj.__dict__.update(tex_mob.__dict__)
        obj.set_submobjects(list(tex_mob.submobjects))
        return obj

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<text x="12" y="17" text-anchor="middle" fill="#F8FAFC" font-size="14" font-weight="700" font-family="sans-serif">T</text>'
        '</svg>'
    )


class Title(TexText):
    def __init__(
        self,
        *text_parts: Annotated[CompilableText, Example('"Scene Title"')],
        font_size: FontSize = 72,
        include_underline: bool = True,
        underline_width: UnsignedFloat = FRAME_WIDTH - 2,
        # This will override underline_width
        match_underline_width_to_text: bool = False,
        underline_buff: float = SMALL_BUFF,
        underline_style: StrokeStyle = dict(stroke_width=2, stroke_color=GREY_C),
        **kwargs
    ):
        super().__init__(*text_parts, font_size=font_size, **kwargs)
        self._apply_title_layout(
            include_underline=include_underline,
            underline_width=underline_width,
            match_underline_width_to_text=match_underline_width_to_text,
            underline_buff=underline_buff,
            underline_style=underline_style,
        )

    def _apply_title_layout(
        self,
        include_underline: bool = True,
        underline_width: UnsignedFloat = FRAME_WIDTH - 2,
        match_underline_width_to_text: bool = False,
        underline_buff: float = SMALL_BUFF,
        underline_style: StrokeStyle = dict(stroke_width=2, stroke_color=GREY_C),
    ) -> None:
        self.to_edge(UP, buff=MED_SMALL_BUFF)
        if include_underline:
            underline = Line(LEFT, RIGHT, **underline_style)
            underline.next_to(self, DOWN, buff=underline_buff)
            if match_underline_width_to_text:
                underline.match_width(self)
            else:
                underline.set_width(underline_width)
            self.add(underline)
            self.underline = underline

    @classmethod
    async def create(
        cls,
        *text_parts: str,
        font_size: FontSize = 72,
        include_underline: bool = True,
        underline_width: UnsignedFloat = FRAME_WIDTH - 2,
        match_underline_width_to_text: bool = False,
        underline_buff: float = SMALL_BUFF,
        underline_style: StrokeStyle = dict(stroke_width=2, stroke_color=GREY_C),
        **kwargs
    ) -> Title:
        import inspect, sys
        if sys.platform != "emscripten":
            return cls(
                *text_parts,
                font_size=font_size,
                include_underline=include_underline,
                underline_width=underline_width,
                match_underline_width_to_text=match_underline_width_to_text,
                underline_buff=underline_buff,
                underline_style=underline_style,
                **kwargs,
            )
        tex_mob = TexText.create(*text_parts, font_size=font_size, **kwargs)
        if inspect.isawaitable(tex_mob):
            tex_mob = await tex_mob
        obj = cls.__new__(cls)
        obj.__dict__.update(tex_mob.__dict__)
        obj.set_submobjects(list(tex_mob.submobjects))
        obj._apply_title_layout(
            include_underline=include_underline,
            underline_width=underline_width,
            match_underline_width_to_text=match_underline_width_to_text,
            underline_buff=underline_buff,
            underline_style=underline_style,
        )
        return obj

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 10 11Q10 11 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 11 9 11Q9 11 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Q9 12 9 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q10 12 10 12Q10 12 10 12Q10 12 10 12Q10 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12ZM11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 10 12Q10 12 10 12Q10 12 10 12Q11 12 11 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Q11 12 11 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12ZM12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 12 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 12 12Q12 12 12 12Q12 12 12 12Q12 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12ZM13 12Q13 12 13 12Q13 12 13 12Q13 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Q13 12 13 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M14 12Q14 12 14 11Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Q14 12 14 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 14 12Q14 12 14 12Q14 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12ZM15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Q15 12 15 12Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2 13Q12 13 22 13" fill="none" stroke="#888888" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
