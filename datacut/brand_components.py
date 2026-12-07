"""
Brand cards and their animations, in the colors, fonts and logo of the project's brand.yml,
see datacut.brand:

    card = BrandTitleCard("Probabilidad", "Episodio 1")
    self.play(BrandIntro(), name="Intro")       # brand.yml's intro: card
    self.play(BrandOutro(), name="Outro")       # brand.yml's outro: card, which stays
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Brand'

from datacut.animation.animation import Animation
from datacut.animation.composition import Succession
from datacut.animation.fading import FadeIn, FadeOut
from datacut.brand import Brand
from datacut.constants import DOWN, UP, ORIGIN
from datacut.logger import log
from datacut.mobject.mobject import Group
from datacut.typing import (
    Annotated, Duration, Example, FontName, Hidden, ImagePath, Label, ManimColor,
    PlainText, PositiveFloat,
)

from typing import Any

class BrandTitleCard(Group):
    """
    A title card in the brand's colors and fonts: the logo, a title, an accent bar and a
    subtitle, stacked and centered. What is not given comes from brand.yml.
    """
    editor_category = "Brand"
    # The widest the title or subtitle may be, as a fraction of the frame's width
    MAX_TEXT_WIDTH = 0.85

    def __init__(
        self,
        title: Annotated[PlainText, Example('"My Channel"')] = "",
        subtitle: PlainText = "",
        show_logo: bool = True,
        logo: Annotated[ImagePath | None, Label("Logo file")] = None,
        title_color: ManimColor = None,
        subtitle_color: ManimColor = None,
        accent_color: ManimColor = None,
        font: FontName | None = None,
        title_size: Annotated[PositiveFloat, Example("72")] = 72,
        subtitle_size: PositiveFloat = 36,
        logo_height: PositiveFloat = 1.6,
        buff: PositiveFloat = 0.3,
        brand: Annotated[Any, Hidden()] = None,
        **kwargs
    ):
        from datacut.mobject.svg.text_mobject import Text
        brand = brand if brand is not None else Brand.current()
        title_kw, subtitle_kw = self._text_specs(brand, title, subtitle, font, title_size, subtitle_size)
        self._assemble(
            brand,
            Text(*title_kw[0], **title_kw[1]) if title_kw else None,
            Text(*subtitle_kw[0], **subtitle_kw[1]) if subtitle_kw else None,
            show_logo, logo, title_color, subtitle_color, accent_color, logo_height, buff,
            **kwargs,
        )

    @classmethod
    async def create(
        cls,
        title: str = "",
        subtitle: str = "",
        show_logo: bool = True,
        logo: str | None = None,
        title_color=None,
        subtitle_color=None,
        accent_color=None,
        font: str | None = None,
        title_size: float = 72,
        subtitle_size: float = 36,
        logo_height: float = 1.6,
        buff: float = 0.3,
        brand: Any = None,
        **kwargs
    ) -> "BrandTitleCard":
        """The card made in the browser, where text is laid out by a worker and awaited"""
        import inspect
        import sys
        if sys.platform != "emscripten":
            return cls(title, subtitle, show_logo, logo, title_color, subtitle_color,
                       accent_color, font, title_size, subtitle_size, logo_height, buff,
                       brand, **kwargs)
        from datacut.mobject.svg.text_mobject import Text
        brand = brand if brand is not None else Brand.current()
        title_kw, subtitle_kw = cls._text_specs(brand, title, subtitle, font, title_size, subtitle_size)
        made = []
        for spec in (title_kw, subtitle_kw):
            mob = Text.create(*spec[0], **spec[1]) if spec else None
            if inspect.isawaitable(mob):
                mob = await mob
            made.append(mob)
        inst = cls.__new__(cls)
        inst._assemble(brand, made[0], made[1], show_logo, logo, title_color, subtitle_color,
                       accent_color, logo_height, buff, **kwargs)
        return inst

    @staticmethod
    def _text_specs(brand, title, subtitle, font, title_size, subtitle_size):
        """(args, kwargs) of the title's and the subtitle's Text, None for one not wanted"""
        heading = font or brand.font("heading")
        body = font or brand.font("body")
        title_kw = (((str(title),), dict(font_size=title_size, **({"font": heading} if heading else {})))
                    if title else None)
        subtitle_kw = (((str(subtitle),), dict(font_size=subtitle_size, **({"font": body} if body else {})))
                       if subtitle else None)
        return title_kw, subtitle_kw

    def _assemble(self, brand, title_mob, subtitle_mob, show_logo, logo, title_color,
                  subtitle_color, accent_color, logo_height, buff, **kwargs) -> None:
        from datacut.mobject.geometry import Line
        self.brand = brand
        parts: list = []
        logo = logo or (brand.logo if show_logo else None)
        self.logo = None
        if show_logo and logo:
            self.logo = _load_logo(logo, logo_height)
            if self.logo is not None:
                parts.append(self.logo)

        text_color = brand.text_color or "#FFFFFF"
        accent = accent_color or brand.color("primary") or brand.color("accent") or "#58C4DD"

        # A long title (or a 9:16 frame) must not run off the frame: text wider than
        # MAX_TEXT_WIDTH of the frame's width is scaled down to it
        from datacut.css.engine import get_default_viewport
        max_width = get_default_viewport()[0] * self.MAX_TEXT_WIDTH
        for mob in (title_mob, subtitle_mob):
            if mob is not None and mob.get_width() > max_width:
                mob.set_width(max_width)

        self.title = title_mob
        if title_mob is not None:
            title_mob.set_fill(title_color or text_color, 1).set_stroke(width=0)
            parts.append(title_mob)

        width = max((p.get_width() for p in parts), default=4.0)
        self.accent = Line(ORIGIN, (min(width, 6.0) * 0.6, 0, 0), stroke_width=6, color=accent)
        parts.append(self.accent)

        self.subtitle = subtitle_mob
        if subtitle_mob is not None:
            subtitle_mob.set_fill(subtitle_color or brand.color("secondary") or text_color, 1)
            subtitle_mob.set_stroke(width=0)
            parts.append(subtitle_mob)

        Group.__init__(self, *parts, **kwargs)
        self.arrange(DOWN, buff=buff)
        self.center()
    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<circle cx="12" cy="6" r="3.2" fill="#58C4DD" fill-opacity="0.80" stroke="#C7E9F1" stroke-width="1"/>'
        '<rect x="3.5" y="11" width="17" height="3" rx="0.8" fill="#DDDDDD" fill-opacity="0.90"/>'
        '<line x1="7" y1="16.5" x2="17" y2="16.5" stroke="#58C4DD" stroke-width="1.4" stroke-linecap="round"/>'
        '<rect x="6" y="18.5" width="12" height="2" rx="0.6" fill="#FC6255" fill-opacity="0.80"/>'
        '</svg>'
    )


def _load_logo(path: str, height: float):
    """An SVGMobject for .svg, an ImageMobject otherwise; None (warned of) when it cannot be read"""
    try:
        if str(path).lower().endswith(".svg"):
            from datacut.mobject.svg.svg_mobject import SVGMobject
            logo = SVGMobject(path)
        else:
            from datacut.mobject.types.image_mobject import ImageMobject
            logo = ImageMobject(path)
        logo.set_height(height)
        return logo
    except Exception as err:
        log.warning(f"Brand logo {path} could not be loaded: {err}")
        return None


class _Hold(Animation):
    """Leaves its mobject as it is for its run_time"""

    def interpolate_mobject(self, alpha: float) -> None:
        pass


class BrandIntro(Succession):
    """
    The brand's intro: its title card fades in, holds, and fades out. What is not given comes
    from brand.yml's `intro:` (title, subtitle, hold, fade). Play it as its own chapter:
    `self.play(BrandIntro(), name="Intro")`, or `self.play_intro()`.
    """
    editor_category = "Brand"
    which = "intro"
    default_fade_out = True
    default_hold = 1.5

    def __init__(
        self,
        card: Annotated[BrandTitleCard | None, Hidden()] = None,
        title: PlainText | None = None,
        subtitle: PlainText | None = None,
        fade_in: Annotated[Duration | None, Example("0.8")] = None,
        hold: Annotated[Duration | None, Example("1.5")] = None,
        fade_out: Annotated[Duration | None, Example("0.8")] = None,
        shift: Annotated[float, Label("Rise")] = 0.3,
        brand: Annotated[Any, Hidden()] = None,
        **kwargs
    ):
        brand = brand if brand is not None else Brand.current()
        spec = brand.intro if self.which == "intro" else brand.outro
        if card is None:
            card = brand.title_card(title, subtitle, which=self.which)
        self.card = card
        # Given here, else brand.yml's, else these
        defaults = dict(fade_in=0.8, hold=self.default_hold, fade_out=0.8 if self.default_fade_out else 0.0)
        fade_in, hold, fade_out = (
            float(value if value is not None else spec.get(key, defaults[key]) or 0.0)
            for key, value in (("fade_in", fade_in), ("hold", hold), ("fade_out", fade_out))
        )
        animations = [FadeIn(card, shift=shift * UP, run_time=max(fade_in, 1e-3))]
        if hold > 0:
            animations.append(_Hold(card, run_time=hold))
        if fade_out > 0:
            animations.append(FadeOut(card, shift=shift * UP, run_time=fade_out))
        super().__init__(*animations, **kwargs)

    @classmethod
    async def create(cls, card=None, title=None, subtitle=None, fade_in=None, hold=None,
                     fade_out=None, shift=0.3, brand=None, **kwargs):
        """Made in the browser, where its card's text is awaited, see BrandTitleCard.create"""
        import inspect
        import sys
        if sys.platform == "emscripten" and card is None:
            brand = brand if brand is not None else Brand.current()
            card = BrandTitleCard.create(**brand.title_card_kwargs(title, subtitle, which=cls.which))
            if inspect.isawaitable(card):
                card = await card
        return cls(card, title, subtitle, fade_in, hold, fade_out, shift, brand, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<rect x="2" y="8" width="12" height="8" rx="1" fill="#58C4DD" fill-opacity="0.20" stroke="#C7E9F1" stroke-opacity="0.35" stroke-width="1"/>'
        '<rect x="18" y="8" width="12" height="8" rx="1" fill="#58C4DD" fill-opacity="0.70" stroke="#C7E9F1" stroke-width="1"/>'
        '<line x1="21" y1="14" x2="27" y2="14" stroke="#FC6255" stroke-width="1.2"/>'
        '<rect x="34" y="8" width="12" height="8" rx="1" fill="#58C4DD" fill-opacity="0.20" stroke="#C7E9F1" stroke-opacity="0.35" stroke-width="1"/>'
        '</svg>'
    )


class BrandOutro(BrandIntro):
    """
    The brand's outro: its outro card fades in and stays, the movie ending on it, unless
    `fade_out` is given. brand.yml's `outro:` fills in what is not given.
    """
    editor_category = "Brand"
    which = "outro"
    default_fade_out = False
    default_hold = 3.0

    def __init__(
        self,
        card: Annotated[BrandTitleCard | None, Hidden()] = None,
        title: PlainText | None = None,
        subtitle: PlainText | None = None,
        fade_in: Annotated[Duration | None, Example("0.8")] = None,
        hold: Annotated[Duration | None, Example("3")] = None,
        fade_out: Annotated[Duration | None, Example("0")] = None,
        shift: Annotated[float, Label("Rise")] = 0.3,
        brand: Annotated[Any, Hidden()] = None,
        **kwargs
    ):
        super().__init__(card, title, subtitle, fade_in, hold, fade_out, shift, brand, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 48 24">'
        '<rect x="2" y="8" width="12" height="8" rx="1" fill="#58C4DD" fill-opacity="0.20" stroke="#C7E9F1" stroke-opacity="0.35" stroke-width="1"/>'
        '<rect x="18" y="8" width="12" height="8" rx="1" fill="#58C4DD" fill-opacity="0.55" stroke="#C7E9F1" stroke-width="1"/>'
        '<rect x="34" y="8" width="12" height="8" rx="1" fill="#58C4DD" fill-opacity="0.85" stroke="#C7E9F1" stroke-width="1"/>'
        '<line x1="37" y1="14" x2="43" y2="14" stroke="#FC6255" stroke-width="1.2"/>'
        '</svg>'
    )


__all__ = [
    "BrandTitleCard",
    "BrandIntro",
    "BrandOutro",
]
