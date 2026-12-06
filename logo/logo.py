"""
The DataCut logo, drawn with DataCut.

The mark is a "D" sliced along a diagonal, its two pieces slid apart along the cut.

    datacut logo/logo.py DataCutIcon -s -w -t -r 1024x1024 --file_name icon
    datacut logo/logo.py DataCutLogo -s -w --aspect 3:1 -r 2400x800 --file_name logo
"""
from pathlib import Path

from datacut import *

BACKGROUND = "#0E1220"
BLUE = "#5C92FF"
VIOLET = "#8B5CF6"
CYAN = "#22D3EE"
WORD = "#F8FAFC"

INTER_BOLD = Path(__file__).resolve().parent.parent / "editor" / "fonts" / "files" / "Inter-Bold.otf"


def d_outline(left: float, radius: float, stem: float = 0.0) -> VMobject:
    """A "D": a straight left side at x=left, then a half circle of `radius` around (stem, 0)."""
    arc = Arc(start_angle=PI / 2, angle=-PI, radius=radius, arc_center=stem * RIGHT, n_components=24)
    d = VMobject()
    d.start_new_path(np.array([left, -radius, 0]))
    d.add_line_to(np.array([left, radius, 0]))
    d.add_line_to(np.array([stem, radius, 0]))
    d.append_points(arc.get_points()[1:])
    d.add_line_to(np.array([left, -radius, 0]))
    return d


def datacut_mark() -> VGroup:
    outer = d_outline(-1.05, 1.25, stem=-0.05)
    inner = d_outline(-0.42, 0.62, stem=-0.05)
    letter = Difference(outer, inner)

    # The cut: a line tilted 62 degrees, just right of the letter's middle so that it
    # clears the counter's corners
    direction = rotate_vector(RIGHT, 62 * DEGREES)
    through = 0.14 * RIGHT
    normal = rotate_vector(direction, PI / 2)
    big = 10

    def half(sign: float) -> VMobject:
        corners = [
            -big * direction, big * direction,
            big * direction + sign * big * normal, -big * direction + sign * big * normal,
        ]
        return Polygon(*(through + c for c in corners))

    gap = 0.07
    slide = 0.16
    left_piece = Intersection(letter, half(+1)).shift(gap * normal - slide * direction)
    right_piece = Intersection(letter, half(-1)).shift(-gap * normal + slide * direction)

    for piece in (left_piece, right_piece):
        piece.set_stroke(width=0)
    left_piece.set_fill([BLUE, VIOLET], 1, gradient_direction=DOWN)
    right_piece.set_fill([CYAN, BLUE], 1, gradient_direction=DOWN)
    return VGroup(left_piece, right_piece)


def datacut_icon() -> VGroup:
    tile = RoundedRectangle(width=3.6, height=3.6, corner_radius=0.82)
    tile.set_fill(BACKGROUND, 1).set_stroke(width=0)
    mark = datacut_mark().set_height(2.3).move_to(tile)
    return VGroup(tile, mark)


class DataCutIcon(Scene):
    """The icon alone, on a transparent background (render with -t)."""

    def construct(self):
        icon = datacut_icon()
        icon.set_height(self.frame.get_height() * 0.98)
        self.add(icon)


class DataCutLogo(Scene):
    """The icon and the wordmark, on the dark brand background (for 3:1 renders)."""

    def construct(self):
        self.set_background_color(BACKGROUND)
        icon = datacut_icon()
        with register_font(str(INTER_BOLD)):
            word = Text("DataCut", font="Inter", weight=BOLD, font_size=150)
        word.set_fill(WORD, 1).set_stroke(width=0)
        icon.set_height(word.get_height() * 2.0)
        group = VGroup(icon, word).arrange(RIGHT, buff=0.8)
        group.set_width(self.frame.get_width() * 0.76).center()
        self.add(group)
