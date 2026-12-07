"""
Subtitles drawn in the video, of what a scene's narration says, the word being said lit up,
and Caption, a line of text of your own shown the same way (see Scene.caption).

    voice = self.add_sound("overview1.wav", voice=True)
    self.add_subtitles()                                    # every voice of the scene, as Text
    self.add_subtitles(text=MyTypstText, text_config=dict(font_size=40), highlight_color=YELLOW)

Each line is what the .srt has, see Transcript.groups, drawn by `text` when its first word is
said and kept until a little after its last, and each word in it is lit up from when it is said
until the next one is. The narration is transcribed with faster-whisper, see
datacut.scene.transcript, once for each sound.

`text` is a class, Text, TypstText or one of your own, or a function making a mobject from a
line. A Typst class is handed the line with Typst's markup escaped, which narration is not
written in; a function is handed it as it is, escape_typst being there for one making Typst.

Which glyphs are which word is worked out by counting: the glyphs of a Text or TypstText come in
the order of the characters they draw, spaces left out. Where the count is off, a ligature
drawing two letters as one say, they are shared out between the words from left to right in
proportion to how long each is.
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Media & Shaders'

import re
from dataclasses import dataclass

import numpy as np

from datacut.constants import BLACK, DOWN, FRAME_WIDTH, WHITE, YELLOW
from datacut.typing import ManimColor as _ManimColor, Opacity as _Opacity, Vect3 as _Vect3
from datacut.mobject.types.vectorized_mobject import VGroup
from datacut.typing import Annotated, Example, FontName, PlainText, PositiveFloat, UnsignedFloat

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datacut.typing import Opacity
    from typing import Callable
    from datacut.mobject.types.vectorized_mobject import VMobject
    from datacut.scene.scene import Scene
    from datacut.scene.sound_clip import SoundClip
    from datacut.scene.transcript import Word
    from datacut.typing import ManimColor, Vect3

__all__ = ["Subtitles", "Caption", "escape_typst"]

# A clean sans serif, the way subtitles are set now, rather than the scene's monospaced default:
# Inter, which DataCut ships (see BUNDLED_FONT_FAMILIES in text_mobject) and the editor loads
SUBTITLE_FONT = "Inter"

# Characters Typst's markup gives a meaning to, which a backslash makes plain text again
_TYPST_SPECIAL = re.compile(r"([\\#$*_`<>@~=\-+/\[\]])")


def escape_typst(text: str) -> str:
    """`text` as Typst markup which shows it as it is"""
    return _TYPST_SPECIAL.sub(r"\\\1", text)


def _outline(mob: VMobject, width: float, color, opacity: float) -> None:
    """A soft outline drawn behind the letters, which keeps them legible on anything"""
    if width > 0 and opacity > 0:
        mob.set_stroke(color, width, opacity=opacity, behind=True)


def _pill(mob: VMobject, color, opacity: float, buff: float) -> VMobject:
    """A box with rounded ends behind `mob`, wider than tall, the way captions are drawn now"""
    from datacut.mobject.geometry import RoundedRectangle
    height = mob.get_height() + 2 * buff
    width = mob.get_width() + 2 * buff * 1.8
    box = RoundedRectangle(width=width, height=height, corner_radius=min(height * 0.32, 0.3))
    box.move_to(mob)
    box.set_fill(color, opacity=opacity)
    box.set_stroke(width=0)
    return box


@dataclass
class _Line:
    """One subtitle: its words, timed on the scene's clock"""
    start: float
    end: float
    words: list[Word]

    @property
    def text(self) -> str:
        return " ".join(w.text.strip() for w in self.words)


def word_glyphs(mob: VMobject, words: list[str]) -> list[list[VMobject]]:
    """
    For a mobject drawing `words` separated by spaces, which of its glyphs draw each word: by
    count where there are as many glyphs as characters other than spaces, otherwise shared out
    from left to right in proportion to each word's length, see the module's docstring.
    """
    glyphs = mob.family_members_with_points()
    counts = [len(re.sub(r"\s", "", w)) for w in words]
    total = sum(counts)
    out: list[list[VMobject]] = []
    if len(glyphs) == total:
        i = 0
        for n in counts:
            out.append(glyphs[i:i + n])
            i += n
        return out
    ordered = sorted(glyphs, key=lambda g: g.get_center()[0])
    bounds = np.round(np.cumsum([0] + counts) / max(total, 1) * len(ordered)).astype(int)
    return [ordered[a:b] for a, b in zip(bounds[:-1], bounds[1:])]


class Subtitles(VGroup):
    """
    Subtitles of what `clips` say, drawn as the scene's clock reaches them, see the module's
    docstring. Usually made with Scene.add_subtitles.

    scene: whose clock to follow
    clips: the narration, a list which sounds added later may still join, see
        Scene.add_subtitles
    text: a class or function making a line's mobject; bold sans serif Text at 27 points unless
        said otherwise
    text_config: keyword arguments for `text`, where it is a class
    highlight_color: what the word being said turns, None for no word to be lit up
    edge, buff: where the lines sit, against which edge of the frame and how far in
    max_width: how wide a line may be before it is shrunk to fit
    outline_width, outline_color, outline_opacity: the soft outline behind the letters which
        keeps them legible on anything, none at width 0
    background_opacity, background_color, background_buff: a box with rounded ends behind each
        line, none at 0 (the default: the outline is enough)
    linger: how long a line stays after its last word, unless the next one comes sooner
    upcoming_opacity: how opaque the words of the line not said yet are, 0.35 say for them to
        come up as they are said
    spoken_opacity: how opaque the words already said are, to fade out what has been said
    transcription: options for transcribing, over the scene's, see Scene.set_transcription
    group_options: max_chars, max_duration and max_gap, see Transcript.groups
    """

    def __init__(
        self,
        scene: Scene,
        clips: list[SoundClip],
        text: type | Callable[[str], VMobject] | None = None,
        text_config: dict | None = None,
        highlight_color: ManimColor | None = YELLOW,
        edge: Vect3 = DOWN,
        buff: float = 0.5,
        max_width: UnsignedFloat = FRAME_WIDTH - 1.0,
        background_opacity: Opacity = 0.0,
        background_color: ManimColor = BLACK,
        background_buff: float = 0.15,
        outline_width: float = 6.0,
        outline_color: ManimColor = BLACK,
        outline_opacity: Opacity = 0.75,
        linger: float = 0.4,
        upcoming_opacity: Opacity = 1.0,
        spoken_opacity: Opacity = 1.0,
        z_index: int = 100,
        transcription: dict | None = None,
        **group_options,
    ):
        super().__init__()
        self.scene = scene
        self.clips = clips
        self.make_line = self._line_maker(text, text_config or {})
        self.highlight_color = highlight_color
        self.edge = edge
        self.buff = buff
        self.max_width = max_width
        self.background_opacity = background_opacity
        self.background_color = background_color
        self.background_buff = background_buff
        self.outline_width = outline_width
        self.outline_color = outline_color
        self.outline_opacity = outline_opacity
        self.linger = linger
        self.upcoming_opacity = upcoming_opacity
        self.spoken_opacity = spoken_opacity
        self.line_z_index = z_index
        self.transcription = dict(transcription or {})
        self.group_options = group_options
        # Each clip's lines, worked out the first time it is followed
        self._lines: dict[int, list[_Line]] = {}
        self._shown: _Line | None = None
        self._lit: int | None = None
        self._glyphs: list[list[VMobject]] = []
        self._pristine: list[list[VMobject]] = []
        self._line_height: float | None = None
        self.fix_in_frame()
        self.add_updater(lambda m: m.follow())

    @staticmethod
    def _line_maker(text, config: dict) -> Callable[[str], VMobject]:
        if text is None:
            from datacut.mobject.svg.text_mobject import Text
            # Its default size is proportional even with legacy_font_scaling on
            return lambda line: Text(line, **{
                "font_size": 27, "weight": "BOLD", "font": SUBTITLE_FONT,
                "_linear_font_size": "font_size" not in config, **config,
            })
        if isinstance(text, type):
            from datacut.mobject.svg.typst_mobject import SingleStringTypst
            if issubclass(text, SingleStringTypst):
                return lambda line: text(escape_typst(line), **config)
            return lambda line: text(line, **config)
        return text

    # Following the clock

    def lines(self) -> list[_Line]:
        """Every line of every clip followed, timed on the scene's clock, in order"""
        out = []
        for clip in list(self.clips):
            key = id(clip)
            if key not in self._lines:
                transcript = clip.transcript(**self.transcription)
                self._lines[key] = [
                    _Line(g[0].start + clip.scene_start, g[-1].end + clip.scene_start, [
                        type(w)(w.text, w.start + clip.scene_start, w.end + clip.scene_start, w.probability)
                        for w in g
                    ])
                    for g in transcript.groups(**self.group_options)
                ]
            out.extend(self._lines[key])
        return sorted(out, key=lambda line: line.start)

    def line_at(self, time: float) -> _Line | None:
        """The line showing at `time`: the last one begun, until it lingers no more"""
        shown = None
        for line in self.lines():
            if line.start > time:
                break
            shown = line
        if shown is not None and time >= shown.end + self.linger:
            return None
        return shown

    @staticmethod
    def word_at(line: _Line, time: float) -> int | None:
        """Which word of `line` is being said at `time`: the last begun, held until the next"""
        lit = None
        for i, word in enumerate(line.words):
            if word.start <= time:
                lit = i
        return lit

    def follow(self) -> Subtitles:
        """Shows the line and lights up the word the scene's clock is at"""
        time = float(self.scene.get_time())
        line = self.line_at(time)
        if line is not self._shown:
            self.show(line)
        if line is not None and (self.highlight_color is not None or self._fades_words()):
            self.light(self.word_at(line, time))
        return self

    # Drawing

    def show(self, line: _Line | None) -> None:
        self._shown = line
        self._lit = None
        if line is None:
            self._glyphs = []
            self._pristine = []
            self.set_submobjects([])
            return
        mob = self.make_line(line.text)
        if mob.get_width() > self.max_width:
            mob.set_width(self.max_width)
        mob.to_edge(self.edge, buff=self.buff)
        self._line_height = mob.get_height()
        _outline(mob, self.outline_width, self.outline_color, self.outline_opacity)
        words = [w.text.strip() for w in line.words]
        self._glyphs = word_glyphs(mob, words)
        pristine = mob.copy()
        self._pristine = word_glyphs(pristine, words)
        parts = []
        if self.background_opacity > 0:
            parts.append(_pill(mob, self.background_color, self.background_opacity, self.background_buff))
        parts.append(mob)
        self.set_submobjects(parts)
        self.set_z_index(self.line_z_index)
        self.fix_in_frame()

    def is_idle(self) -> bool:
        """
        Nothing left to show: past every line of the narration, so that following the clock
        changes nothing (the editor then takes the scene for still)
        """
        try:
            lines = self.lines()
        except Exception:
            return False
        time = float(self.scene.get_time())
        return self._shown is None and all(time >= line.end + self.linger for line in lines)

    def line_height(self) -> float:
        """How tall a line is, the last one shown, or about that of 27 point text before any"""
        return self._line_height if self._line_height else 0.45

    def _fades_words(self) -> bool:
        return self.upcoming_opacity < 1.0 or self.spoken_opacity < 1.0

    def light(self, index: int | None) -> None:
        """
        Lights up word `index`, putting back the one lit before, and sets each word's opacity:
        upcoming_opacity for those not said yet, spoken_opacity for those already said
        """
        if index == self._lit and not (self._fades_words() and self._lit is None):
            return
        if self._lit is not None and self._lit < len(self._glyphs):
            for glyph, original in zip(self._glyphs[self._lit], self._pristine[self._lit]):
                glyph.match_style(original)
        if self._fades_words():
            for i, (word, pristine) in enumerate(zip(self._glyphs, self._pristine)):
                if index is None or i > index:
                    factor = self.upcoming_opacity
                elif i < index:
                    factor = self.spoken_opacity
                else:
                    factor = 1.0
                for glyph, original in zip(word, pristine):
                    glyph.set_fill(opacity=original.get_fill_opacity() * factor)
                    glyph.set_stroke(opacity=original.get_stroke_opacity() * factor)
        if index is not None and index < len(self._glyphs) and self.highlight_color is not None:
            # The fill only: the outline behind stays dark
            for glyph in self._glyphs[index]:
                glyph.set_fill(self.highlight_color)
        self._lit = index

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="2" y="4" width="20" height="16" rx="1.5" fill="#1E293B" stroke="#94A3B8" stroke-width="1.2"/>'
        '<path d="M6 14.5H18M8.5 17.5H15.5" stroke="#FFFF00" stroke-width="1.6" fill="none" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class Caption(VGroup):
    """
    A line of text of your own shown as a subtitle: against an edge of the frame (the bottom by
    default), bold with a soft outline the way subtitles are drawn now, shrunk to fit the frame's width, fixed in the frame so the camera
    never moves it. Scene.caption shows one for a while:

        self.caption("Hello, world!", duration=2.5)     # fades in, stays 2.5s, fades out

    text: what it says; "\n" starts a new line
    font_size, color, font, weight: how the text looks
    edge, buff: which edge of the frame it sits against, and how far in
    max_width: how wide it may be before it is shrunk to fit
    background_opacity, background_color, background_buff: a box with rounded ends behind it,
        none at 0 (the default)
    outline_width, outline_color, outline_opacity: the outline behind the letters, none at 0
    """
    editor_category = "Media & Shaders"

    def __init__(
        self,
        text: Annotated[PlainText, Example('"Hello, world!"')] = "",
        font_size: PositiveFloat = 32,
        color: _ManimColor = WHITE,
        font: FontName | None = None,
        edge: _Vect3 = DOWN,
        buff: UnsignedFloat = 0.5,
        max_width: UnsignedFloat = FRAME_WIDTH - 1.0,
        background_opacity: _Opacity = 0.0,
        background_color: _ManimColor = BLACK,
        background_buff: UnsignedFloat = 0.15,
        z_index: int = 100,
        weight: str = "BOLD",
        outline_width: UnsignedFloat = 6.0,
        outline_color: _ManimColor = BLACK,
        outline_opacity: _Opacity = 0.75,
        **kwargs
    ):
        from datacut.mobject.svg.text_mobject import Text
        super().__init__(**kwargs)
        self._assemble(Text(text, **self._text_kwargs(font_size, color, font, weight)), edge, buff,
                       max_width, background_opacity, background_color, background_buff, z_index,
                       (outline_width, outline_color, outline_opacity))

    @staticmethod
    def _text_kwargs(font_size, color, font, weight="BOLD") -> dict:
        kw = {"font_size": font_size, "color": color, "weight": weight, "font": font or SUBTITLE_FONT}
        return kw

    @classmethod
    async def create(
        cls,
        text: str = "",
        font_size: float = 32,
        color=WHITE,
        font: str | None = None,
        edge=DOWN,
        buff: float = 0.5,
        max_width: float = FRAME_WIDTH - 1.0,
        background_opacity: float = 0.0,
        background_color=BLACK,
        background_buff: float = 0.15,
        z_index: int = 100,
        weight: str = "BOLD",
        outline_width: float = 6.0,
        outline_color=BLACK,
        outline_opacity: float = 0.75,
        **kwargs
    ) -> "Caption":
        """The caption made in the browser, where text is laid out by a worker and awaited"""
        import inspect
        import sys
        if sys.platform != "emscripten":
            return cls(text, font_size, color, font, edge, buff, max_width, background_opacity,
                       background_color, background_buff, z_index, weight, outline_width,
                       outline_color, outline_opacity, **kwargs)
        from datacut.mobject.svg.text_mobject import Text
        mob = Text.create(text, **cls._text_kwargs(font_size, color, font, weight))
        if inspect.isawaitable(mob):
            mob = await mob
        inst = cls.__new__(cls)
        VGroup.__init__(inst, **kwargs)
        inst._assemble(mob, edge, buff, max_width, background_opacity, background_color,
                       background_buff, z_index, (outline_width, outline_color, outline_opacity))
        return inst

    def _assemble(self, mob, edge, buff, max_width, background_opacity, background_color,
                  background_buff, z_index, outline=(6.0, BLACK, 0.75)) -> None:
        self.text = mob
        self.edge = np.array(edge, dtype=float)
        if max_width and mob.get_width() > max_width:
            mob.set_width(max_width)
        _outline(mob, *outline)
        parts = []
        self.box = None
        if background_opacity > 0:
            self.box = _pill(mob, background_color, background_opacity, background_buff)
            parts.append(self.box)
        parts.append(mob)
        self.add(*parts)
        self.to_edge(edge, buff=buff)
        self.set_z_index(z_index)
        self.fix_in_frame()

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="3" y="5" width="18" height="14" rx="2" fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M10 9l5 3-5 3z" fill="#94A3B8"/>'
        '</svg>'
    )
