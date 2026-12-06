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
    # Drawn 24px wide in the editor's shelf: what reads at that size
    editor_thumbnail_args = ('"Aa"',)
    editor_thumbnail_kwargs = {"match_underline_width_to_text": "True"}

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
        '<path d="M13.5 16.1Q12.7 16.1 12.4 16.0Q12.1 15.9 11.9 15.6Q10.1 10.4 8.4 5.2Q8.3 5.1 8.2 5.1Q8.1 5.0 8.0 5.0Q7.9 5.0 7.8 5.1Q7.7 5.1 7.7 5.2Q6.0 10.2 4.2 15.2Q4.0 15.6 3.6 15.8Q3.2 16.0 2.6 16.1Q2.6 16.1 2.5 16.1Q2.5 16.3 2.5 16.6Q2.5 16.6 2.5 16.6Q3.3 16.5 4.0 16.5Q4.4 16.5 5.1 16.5Q5.6 16.5 6.0 16.6Q6.0 16.3 6.0 16.1Q5.4 16.1 5.1 15.8Q4.8 15.6 4.8 15.2Q4.8 15.1 4.9 14.8Q5.0 14.5 5.6 12.9Q7.6 12.9 9.5 12.9Q9.6 13.2 9.9 13.8Q10.4 15.5 10.4 15.6Q10.4 15.9 10.0 16.0Q9.7 16.1 9.3 16.1Q9.2 16.1 9.1 16.1Q9.1 16.3 9.1 16.6Q9.5 16.5 10.1 16.5Q10.7 16.5 11.4 16.5Q11.8 16.5 12.7 16.5Q13.3 16.6 13.5 16.6Q13.5 16.3 13.5 16.1ZM9.4 12.4Q7.6 12.4 5.7 12.4Q6.2 11.0 7.2 8.2Q7.4 7.5 7.5 7.2Q7.6 7.2 7.6 7.2Q7.6 7.2 7.7 7.6Q8.3 9.4 9.4 12.4Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M20.4 12.0Q20.4 11.4 20.3 11.1Q20.2 10.6 19.9 10.3Q19.4 9.8 18.9 9.6Q18.3 9.4 17.5 9.4Q16.7 9.4 16.0 9.8Q15.2 10.3 15.2 11.2Q15.2 11.5 15.4 11.7Q15.6 11.9 16.0 11.9Q16.3 11.9 16.5 11.7Q16.7 11.5 16.7 11.2Q16.7 10.9 16.5 10.7Q16.3 10.5 15.9 10.5Q16.2 10.1 16.6 9.9Q17.1 9.7 17.6 9.7Q18.3 9.7 18.8 10.2Q19.3 10.8 19.3 11.7Q19.3 12.0 19.3 12.4Q16.9 12.4 15.7 13.3Q14.7 14.0 14.7 15.0Q14.7 15.9 15.6 16.4Q16.3 16.7 17.3 16.7Q18.0 16.7 18.6 16.4Q19.2 16.0 19.4 15.3Q19.4 15.7 19.7 16.1Q20.1 16.7 20.7 16.7Q21.2 16.7 21.5 16.3Q22.0 15.9 22.0 15.1Q22.0 14.7 22.0 14.2Q21.8 14.2 21.6 14.2Q21.6 14.7 21.6 15.1Q21.6 15.7 21.4 16.0Q21.2 16.2 21.0 16.2Q20.8 16.2 20.6 15.9Q20.4 15.7 20.4 15.0Q20.4 13.5 20.4 12.0ZM19.3 14.3Q19.3 15.3 18.7 15.9Q18.1 16.4 17.4 16.4Q16.8 16.4 16.4 16.0Q16.0 15.6 16.0 15.0Q16.0 14.2 16.6 13.6Q17.5 12.8 19.3 12.7Q19.3 13.5 19.3 14.3Z" fill="#FFFFFF" fill-opacity="1.00"  fill-rule="evenodd" stroke-linejoin="round"/>'
        '<path d="M2.0 19.0Q12.0 19.0 22.0 19.0" fill="none" stroke="#888888" stroke-opacity="1.00" stroke-width="1.3" fill-rule="evenodd" stroke-linejoin="round"/>'
        '</svg>'
    )
