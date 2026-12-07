"""
Subtitles drawn in the video, see datacut/mobject/subtitles.py: which line shows when, which
word is lit up, and which glyphs are which word, for Text and TypstText alike. Narration is
written out by hand rather than transcribed.
"""
from __future__ import annotations

import numpy as np
import pytest

from datacut.constants import WHITE, YELLOW
from datacut.mobject.subtitles import Subtitles, escape_typst, word_glyphs
from datacut.mobject.svg.text_mobject import Text
from datacut.mobject.svg.typst_mobject import TypstText
from datacut.scene.sound_clip import SoundClip
from datacut.scene.transcript import Transcript, Word
from datacut.utils.color import color_to_rgb


def make(*spec) -> Transcript:
    return Transcript([Word(t, s, e) for t, s, e in spec], "es", spec[-1][2])


SAID = make(
    (" la", 0.0, 0.2), (" matemática", 0.2, 0.8), (" más", 0.8, 1.0), (" densa.", 1.0, 1.5),
    (" Vamos", 3.0, 3.3), (" a", 3.3, 3.4), (" ver", 3.4, 3.7),
)


class Clock:
    def __init__(self):
        self.time = 0.0

    def get_time(self):
        return self.time


@pytest.fixture
def narration(monkeypatch):
    monkeypatch.setattr("datacut.scene.transcript.transcribe", lambda source, **o: SAID)
    clock = Clock()
    clip = SoundClip(source="x.wav", scene_start=10.0)
    return clock, clip


def colors(glyphs):
    return [tuple(np.round(color_to_rgb(g.get_fill_color()), 3)) for g in glyphs]


def test_lines_show_when_said_and_linger(narration):
    clock, clip = narration
    subs = Subtitles(clock, [clip])
    assert subs.line_at(9.9) is None
    assert subs.line_at(10.0).text == "la matemática más densa."
    # Lingers 0.4s after its last word
    assert subs.line_at(11.8).text == "la matemática más densa."
    assert subs.line_at(12.0) is None
    assert subs.line_at(13.1).text == "Vamos a ver"


def test_the_next_line_cuts_lingering_short(monkeypatch):
    close = make((" uno", 0.0, 0.5), (" dos.", 0.5, 1.0), (" tres", 1.1, 1.5))
    monkeypatch.setattr("datacut.scene.transcript.transcribe", lambda source, **o: close)
    subs = Subtitles(Clock(), [SoundClip(source="x.wav")], max_chars=6)
    assert [line.text for line in subs.lines()] == ["uno", "dos.", "tres"]
    # "dos." lingers past its end at 1.0, until "tres" comes in at 1.1
    assert subs.line_at(1.05).text == "dos."
    assert subs.line_at(1.1).text == "tres"


def test_follow_draws_and_lights_the_word_being_said(narration):
    clock, clip = narration
    subs = Subtitles(clock, [clip], highlight_color=YELLOW)
    clock.time = 10.5
    subs.follow()
    assert len(subs.submobjects) == 1
    glyphs = subs._glyphs
    yellow, white = tuple(np.round(color_to_rgb(YELLOW), 3)), tuple(np.round(color_to_rgb(WHITE), 3))
    assert set(colors(glyphs[1])) == {yellow}             # "matemática"
    assert set(colors(glyphs[0] + glyphs[2] + glyphs[3])) == {white}
    clock.time = 10.85
    subs.follow()
    assert set(colors(glyphs[1])) == {white}              # put back
    assert set(colors(glyphs[2])) == {yellow}             # "más"
    # Between lines, nothing
    clock.time = 12.5
    subs.follow()
    assert subs.submobjects == []
    clock.time = 13.35
    subs.follow()
    assert set(colors(subs._glyphs[1])) == {yellow}       # "a"


def test_no_highlight(narration):
    clock, clip = narration
    subs = Subtitles(clock, [clip], highlight_color=None)
    clock.time = 10.5
    subs.follow()
    assert len(set(colors(subs.family_members_with_points()))) == 1


def test_sits_at_the_bottom_fixed_in_frame_with_a_box(narration):
    clock, clip = narration
    subs = Subtitles(clock, [clip], background_opacity=0.6)
    clock.time = 10.1
    subs.follow()
    box, line = subs.submobjects
    assert box.get_fill_opacity() == pytest.approx(0.6)
    assert line.get_bottom()[1] == pytest.approx(-4.0 + 0.5, abs=1e-3)
    assert all(m.uniforms["is_fixed_in_frame"] for m in subs.get_family())


def test_clips_added_later_join(narration):
    clock, clip = narration
    followed = [clip]
    subs = Subtitles(clock, followed)
    later = SoundClip(source="y.wav", scene_start=30.0)
    followed.append(later)
    assert subs.line_at(30.1).text == "la matemática más densa."


def test_typst_classes_are_handed_escaped_markup(narration, monkeypatch):
    seen = []

    class Recording(TypstText):
        def __init__(self, text, **kwargs):
            seen.append((text, kwargs))
            super().__init__(text, **kwargs)

    weird = make((" 50%", 0.0, 0.3), (" *ok*", 0.3, 0.6), (" #1", 0.6, 0.9))
    monkeypatch.setattr("datacut.scene.transcript.transcribe", lambda source, **o: weird)
    clock = Clock()
    subs = Subtitles(clock, [SoundClip(source="x.wav")], text=Recording, text_config=dict(font_size=30))
    clock.time = 0.1
    subs.follow()
    assert seen == [(r"50% \*ok\* \#1", {"font_size": 30})]
    assert [len(g) for g in subs._glyphs] == [3, 4, 2]


def test_a_function_is_handed_the_line_as_it_is(narration):
    clock, clip = narration
    seen = []
    subs = Subtitles(clock, [clip], text=lambda line: seen.append(line) or Text(line))
    clock.time = 10.1
    subs.follow()
    assert seen == ["la matemática más densa."]


def test_escape_typst():
    assert escape_typst("a*b_c #x $y @z") == r"a\*b\_c \#x \$y \@z"


def test_word_glyphs_by_count_and_by_position():
    line = "la matemática más"
    for mob in (Text(line), TypstText(line)):
        assert [len(g) for g in word_glyphs(mob, line.split())] == [2, 10, 3]
    # A count that is off is shared out left to right by length
    mob = Text("ab cdef")
    groups = word_glyphs(mob, ["abc", "defgh"])
    assert sum(len(g) for g in groups) == 6
    xs = [g.get_center()[0] for group in groups for g in group]
    assert xs == sorted(xs)


# Caption: a line of your own, shown as a subtitle

def test_caption_sits_at_the_bottom_outlined_with_no_box():
    from datacut.constants import FRAME_HEIGHT
    from datacut.mobject.subtitles import Caption
    cap = Caption("Hello, world!")
    assert cap.box is None and cap.text.get_width() > 0
    glyph = cap.text.family_members_with_points()[0]
    assert glyph.get_stroke_width() > 0 and glyph.stroke_behind
    assert cap.get_bottom()[1] == pytest.approx(-FRAME_HEIGHT / 2 + 0.5, abs=1e-3)
    assert cap.is_fixed_in_frame()
    top = Caption("Arriba", edge=np.array([0, 1, 0]), background_opacity=0.5)
    assert top.box is not None and top.get_top()[1] > 0
    # A rounded box, wider than the text on each side
    assert top.box.get_width() > top.text.get_width()


def test_highlighting_a_word_keeps_its_outline_dark(narration):
    clock, clip = narration
    subs = Subtitles(clock, [clip], highlight_color=YELLOW)
    clock.time = 10.5
    subs.follow()
    lit = subs._glyphs[1][0]
    assert tuple(np.round(color_to_rgb(lit.get_fill_color()), 3)) == tuple(np.round(color_to_rgb(YELLOW), 3))
    assert tuple(np.round(color_to_rgb(lit.get_stroke_color()), 3)) == (0.0, 0.0, 0.0)
    assert lit.get_stroke_width() > 0 and lit.stroke_behind


def test_a_long_caption_is_shrunk_to_fit():
    from datacut.mobject.subtitles import Caption
    cap = Caption("word " * 60, max_width=6)
    assert cap.text.get_width() <= 6 + 1e-6


def test_scene_caption_shows_for_its_duration():
    from tests.test_timeline import make_scene
    scene = make_scene()
    cap = scene.caption("Hola", duration=1.0, fade=0.2)
    assert cap.task is not None
    shown = lambda: any(cap in m.get_family() for m in scene.mobjects)
    scene.wait(0.5)
    assert shown() and max(m.get_fill_opacity() for m in cap.text.family_members_with_points()) > 0.5
    scene.wait(1.0)
    assert not shown()


def test_words_not_said_yet_and_said_can_be_dimmed(narration):
    clock, clip = narration
    subs = Subtitles(clock, [clip], highlight_color=None, upcoming_opacity=0.3, spoken_opacity=0.6)
    clock.time = 10.5
    subs.follow()
    opacity = lambda word: {round(g.get_fill_opacity(), 2) for g in subs._glyphs[word]}
    assert opacity(0) == {0.6}      # "la", said
    assert opacity(1) == {1.0}      # "matemática", being said
    assert opacity(2) == {0.3} and opacity(3) == {0.3}
    clock.time = 10.85
    subs.follow()
    assert opacity(1) == {0.6} and opacity(2) == {1.0} and opacity(3) == {0.3}


def test_a_caption_sits_above_the_subtitles_at_the_same_edge(narration):
    from tests.test_timeline import make_scene
    scene = make_scene()
    plain = scene.caption("Sola", duration=1)
    scene.add_subtitles()
    above = scene.caption("Encima", duration=1)
    assert above.get_bottom()[1] > plain.get_bottom()[1] + 0.4
    top = scene.caption("Arriba", duration=1, edge=np.array([0.0, 1.0, 0.0]))
    assert top.get_top()[1] == pytest.approx(4.0 - 0.5, abs=1e-3)


def test_subtitles_are_idle_once_the_narration_is_over(narration):
    clock, clip = narration
    subs = Subtitles(clock, [clip])
    clock.time = 10.5
    subs.follow()
    assert not subs.is_idle()
    clock.time = 60.0
    subs.follow()
    assert subs.is_idle()
