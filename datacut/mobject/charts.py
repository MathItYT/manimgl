"""
Charts drawn from data: BarChart, LineChart, ScatterPlot, AreaChart, Histogram, PieChart,
DonutChart, Heatmap and Table.

Every chart takes its data as it comes, a list of numbers, a dict, a list of dicts, a dict of
lists, a pandas or polars DataFrame or the path of a CSV, TSV or JSON file, with `x` and `y`
naming the columns to plot (`y` a list for several series):

    sales = BarChart.from_csv("ventas.csv", x="mes", y="total", number_format="currency")
    self.play(DrawChart(sales))
    self.play(sales.animate.update_data("ventas_2025.csv"))

Axes are scaled to round numbers by themselves; `number_format` says how values are written
("auto", "percent", "currency", "compact", a format spec or a function). A chart given a
reactive State or Computed as its data redraws itself whenever it changes; `chart.follow(tracker,
{2000: data_2000, 2020: data_2020})` makes it follow a ValueTracker, blending the data between.

Data over time: BarChartRace races bars through periods (`self.play(race.race())`), and
GrowLineChart draws a LineChart from left to right with the value written at its tip.

A chart is built in its own coordinates, its plot area's lower left corner at the origin,
and then centered; update_data rebuilds it where it now is, at the size it now has.
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = "Charts"

import contextvars
import inspect
import math
import sys
from abc import ABCMeta, abstractmethod
from typing import Any, Callable, Optional, Sequence

import numpy as np

from datacut.animation.animation import Animation
from datacut.animation.composition import AnimationGroup, LaggedStart
from datacut.animation.creation import ShowCreation
from datacut.animation.fading import FadeIn
from datacut.animation.growing import GrowFromPoint
from datacut.animation.transform import Transform
from datacut.constants import DOWN, LEFT, ORIGIN, PI, RIGHT, TAU, UP
from datacut.constants import BOLD, GREY_B, NORMAL, WHITE
from datacut.mobject.geometry import AnnularSector, Dot, Line, Polygon, Rectangle, Square
from datacut.mobject.mobject import override_animate
from datacut.mobject.svg.text_mobject import Text
from datacut.mobject.types.vectorized_mobject import VGroup, VMobject, VectorizedPoint
from datacut.reactive.signals import Computed, Effect, State, untrack
from datacut.utils.bezier import bezier
from datacut.utils.color import color_gradient, color_to_rgb, interpolate_color
from datacut.utils.rate_functions import linear
from datacut.utils.data_source import (
    DataTable, format_number, load_table, nice_range, nice_ticks, to_number,
)
# Read at runtime by the Visual Editor, which resolves these annotations
from datacut.typing import (  # noqa: F401
    HIDDEN, Annotated, Duration, Example, FontSize, Label, Length, Literal, ManimColor,
    Opacity, PlainText, PositiveFloat, PositiveInt, Proportion, Range, StrokeWidth,
    UnsignedFloat, UnsignedInt, Widget, editor_method, init_redirect,
)

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from datacut.typing import Self


__all__ = [
    "ChartBase", "CartesianChart",
    "BarChart", "LineChart", "AreaChart", "ScatterPlot", "Histogram",
    "PieChart", "DonutChart", "Heatmap", "Table",
    "BarChartRace", "Race", "GrowLineChart",
    "DrawChart", "ChartTransition",
    "interpolate_data",
    "DataTable", "load_table", "format_number", "nice_range",
    "DEFAULT_CHART_COLORS",
]


DEFAULT_CHART_COLORS = [
    "#58C4DD", "#F0AC5F", "#83C167", "#FC6255", "#9A72AC",
    "#5CD0B3", "#E8C11C", "#D147BD", "#C55F73", "#A6CF8C",
]
DEFAULT_HEATMAP_COLORS = ["#1C2541", "#3A7CA5", "#58C4DD", "#FFE873"]

# What may be given as data: a table of any kind, a file, or a State to follow
ChartData = Annotated[Any, Widget("code")]
ChartFile = Annotated[str, Widget("file", accept=".csv,.tsv,.json,.jsonl,.txt")]
NumberFormat = Annotated[Any, Widget("code"), Example('"auto"')]
ColumnName = Annotated[Optional[str], Widget("text")]


# ---------------------------------------------------------------------------
# Labels: Text, cached, and collected ahead of time in the browser
# ---------------------------------------------------------------------------

_COLLECTING: contextvars.ContextVar = contextvars.ContextVar("datacut_chart_labels", default=None)
_LABEL_CACHE: dict[tuple[str, float, str], VMobject] = {}
_LABEL_CACHE_MAX = 4096
_BASE_FONT_SIZE = 48.0


def _label(text: Any, font_size: float, color: ManimColor = WHITE, weight: str = NORMAL) -> VMobject:
    """A Text for a chart, from the cache when it was made before."""
    text = str(text)
    if not text.strip():
        return VectorizedPoint()
    # Made at one size and scaled, so a label's size is in proportion to font_size
    key = (text, float(_BASE_FONT_SIZE), str(weight))
    collecting = _COLLECTING.get()
    if collecting is not None and key not in _LABEL_CACHE:
        # A dry run in the browser: note the label, stand in a box its size
        collecting.add(key)
        h = font_size / 48 * 0.4
        return Rectangle(width=max(0.5 * h * len(text), 0.01), height=h, stroke_width=0, fill_opacity=0)
    mob = _LABEL_CACHE.get(key)
    if mob is None:
        kw = {"font_size": _BASE_FONT_SIZE}
        if weight != NORMAL:
            kw["weight"] = weight
        mob = Text(text, **kw)
        if len(_LABEL_CACHE) >= _LABEL_CACHE_MAX:
            _LABEL_CACHE.clear()
        _LABEL_CACHE[key] = mob
    out = mob.copy()
    out.scale(float(font_size) / _BASE_FONT_SIZE)
    out.set_color(color)
    return out


async def _preload_labels(keys) -> None:
    for text, font_size, weight in keys:
        if (text, font_size, weight) in _LABEL_CACHE:
            continue
        kw = {"font_size": font_size}
        if weight != NORMAL:
            kw["weight"] = weight
        mob = Text.create(text, **kw)
        if inspect.isawaitable(mob):
            mob = await mob
        _LABEL_CACHE[(text, font_size, weight)] = mob


# Numbers that change every frame (a race's values counting up, the value at a line's tip)
# are set from one glyph per character, made once: a Text for every value would be too slow,
# and in the browser could not be made without awaiting Pango. Each glyph is cut from "8"
# followed by it, which says where it sits on the baseline.
_GLYPHS: dict[tuple[str, str], tuple[VMobject, float]] = {}
_NUMBER_CHARS = "0123456789.,-+%$k"


def _glyph(char: str, weight: str = NORMAL) -> tuple[VMobject, float] | None:
    """(the glyph at the base font size, its left edge at x 0 and the baseline at y 0, its advance)"""
    key = (char, str(weight))
    if key in _GLYPHS:
        return _GLYPHS[key]
    pair = _label("8" + char, _BASE_FONT_SIZE, WHITE, weight)
    if (("8" + char), float(_BASE_FONT_SIZE), str(weight)) not in _LABEL_CACHE:
        return None  # A dry run in the browser: noted, to be made before the real build
    eight = pair.submobjects[0] if pair.submobjects else pair
    width8 = eight.get_width()
    baseline = eight.get_bottom()[1]
    if char == " " or len(pair.submobjects) < 2:
        glyph, advance = VectorizedPoint(), 0.45 * width8
    else:
        glyph = VGroup(*(sm.copy() for sm in pair.submobjects[1:]))
        glyph.shift([-glyph.get_left()[0], -baseline, 0])
        if char.isdigit():
            # Digits all as wide, so a number counting up does not shake
            glyph.shift([(width8 - glyph.get_width()) / 2, 0, 0])
            advance = width8 * 1.08
        else:
            advance = glyph.get_width() + 0.08 * width8
    _GLYPHS[key] = (glyph, advance)
    return _GLYPHS[key]


def _number_text(text: str, font_size: float, color: ManimColor = WHITE, weight: str = NORMAL) -> VGroup:
    """
    `text` set from cached glyphs: its baseline at y 0 and its left edge at x 0. Fast enough
    to make every frame, and made in the browser from glyphs loaded once.
    """
    out = VGroup()
    x = 0.0
    k = float(font_size) / _BASE_FONT_SIZE
    for char in str(text):
        g = _glyph(char, weight)
        if g is None:
            continue
        glyph, advance = g
        if glyph.has_points() or glyph.submobjects:
            mob = glyph.copy().scale(k, about_point=ORIGIN).shift([x, 0, 0])
            out.add(mob)
        x += advance * k
    if not out.submobjects:
        out.add(VectorizedPoint())
    out.set_fill(color, 1).set_stroke(width=0)
    return out


def _anchored_number(text: str, font_size: float, color: ManimColor = WHITE, weight: str = NORMAL) -> list:
    """The parts of a number written at the origin, the first a point where its baseline starts."""
    return [VectorizedPoint(ORIGIN), *_number_text(text, font_size, color, weight).submobjects]


def _digit_height(font_size: float) -> float:
    g = _glyph("8")
    if g is None:
        return 0.4 * font_size / 48 * 0.7
    return g[0].get_height() * float(font_size) / _BASE_FONT_SIZE


def _collect_number_glyphs(number_format: Any, samples: Sequence[float] = ()) -> None:
    """In a dry run, notes the glyphs any number of this format may need."""
    if _COLLECTING.get() is None:
        return
    chars = set(_NUMBER_CHARS) | {" "}
    for v in (0, -1234567.891, 0.5, *samples):
        try:
            chars |= set(format_number(v, number_format))
        except Exception:
            pass
    for c in sorted(chars):
        _glyph(c)


def _is_reactive(data: Any) -> bool:
    return isinstance(data, (State, Computed))


# ---------------------------------------------------------------------------
# Data between two moments
# ---------------------------------------------------------------------------

def interpolate_data(a: Any, b: Any, alpha: float) -> Any:
    """
    Data part way from `a` to `b`: numbers blended, text taken from the nearer end. Works on
    numbers, dicts (keys missing from one side count as 0), lists, and tables (lists of dicts,
    dicts of lists, DataFrames) of the same rows.
    """
    alpha = float(alpha)
    if hasattr(a, "columns") or hasattr(b, "columns"):
        a = load_table(a).rows if hasattr(a, "columns") else a
        b = load_table(b).rows if hasattr(b, "columns") else b
    na, nb = _plain_number(a), _plain_number(b)
    if na is not None or nb is not None:
        if na is not None and nb is not None:
            return na + (nb - na) * alpha
        if a is None or b is None:
            return (na or 0.0) + ((nb or 0.0) - (na or 0.0)) * alpha
        return a if alpha < 0.5 else b
    if isinstance(a, dict) and isinstance(b, dict):
        keys = list(dict.fromkeys([*a.keys(), *b.keys()]))
        out = {}
        for k in keys:
            va, vb = a.get(k), b.get(k)
            if va is None and _plain_number(vb) is not None:
                va = 0.0
            if vb is None and _plain_number(va) is not None:
                vb = 0.0
            out[k] = interpolate_data(va, vb, alpha)
        return out
    if (
        isinstance(a, (list, tuple)) and isinstance(b, (list, tuple))
        or hasattr(a, "tolist") and hasattr(b, "tolist")
    ):
        la = list(a.tolist() if hasattr(a, "tolist") else a)
        lb = list(b.tolist() if hasattr(b, "tolist") else b)
        n = max(len(la), len(lb))
        return [
            interpolate_data(la[i] if i < len(la) else None, lb[i] if i < len(lb) else None, alpha)
            for i in range(n)
        ]
    return a if alpha < 0.5 else b


def _plain_number(v: Any) -> float | None:
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return None
    if isinstance(v, (int, float, np.integer, np.floating)):
        f = float(v)
        return f if math.isfinite(f) else None
    return None


def _data_from_value(data: Any) -> Callable[[Any], Any] | None:
    """What makes data from a followed value: `data` itself if a function, or a blend of keyframes."""
    if data is None:
        return None
    if callable(data):
        return data
    if isinstance(data, dict):
        keys = list(data.keys())
        if not keys or not all(_plain_number(k) is not None for k in keys):
            raise TypeError("follow's data dict must have numbers as keys (years, say)")
        frames = sorted(((float(k), data[k]) for k in keys), key=lambda kv: kv[0])
    elif isinstance(data, (list, tuple)):
        if not data:
            raise ValueError("follow's data list is empty")
        frames = [(float(i), d) for i, d in enumerate(data)]
    else:
        raise TypeError(f"follow cannot make data from a {type(data).__name__}")

    positions = [p for p, _ in frames]

    def at(value: Any) -> Any:
        v = float(np.real(value)) if np.ndim(value) == 0 else float(np.real(np.ravel(value)[0]))
        if v <= positions[0]:
            return frames[0][1]
        if v >= positions[-1]:
            return frames[-1][1]
        i = int(np.searchsorted(positions, v, side="right")) - 1
        (p0, d0), (p1, d1) = frames[i], frames[i + 1]
        if math.isclose(v, p0):
            return d0
        return interpolate_data(d0, d1, (v - p0) / (p1 - p0))

    return at


def _is_flat_numbers(data: Any) -> bool:
    if isinstance(data, (str, dict)) or not hasattr(data, "__iter__"):
        return False
    if hasattr(data, "ndim"):
        return data.ndim == 1
    if hasattr(data, "columns"):
        return False
    try:
        items = list(data)
    except TypeError:
        return False
    return bool(items) and all(
        x is None or (not isinstance(x, (str, bool, dict, list, tuple)) and to_number(x) is not None)
        for x in items
    )


def _category_text(c: Any) -> str:
    if isinstance(c, float) and c.is_integer():
        return str(int(c))
    if isinstance(c, float):
        return format_number(c, "auto")
    return str(c)


def _pt(x: float, y: float) -> np.ndarray:
    return np.array([float(x), float(y), 0.0])


def _box(x0: float, x1: float, y0: float, y1: float) -> Rectangle:
    """A rectangle spanning [x0, x1] x [y0, y1], never quite flat."""
    rect = Rectangle(width=max(abs(x1 - x0), 1e-4), height=max(abs(y1 - y0), 1e-4))
    rect.move_to(_pt((x0 + x1) / 2, (y0 + y1) / 2))
    return rect


def _color_list(colors: Any, n: int) -> list:
    colors = list(colors) if colors else list(DEFAULT_CHART_COLORS)
    return [colors[i % len(colors)] for i in range(n)]


def _lagged(animations: list, lag_ratio: float):
    """A LaggedStart of the animations, or a stand-in when there are none."""
    if not animations:
        return FadeIn(VGroup())
    return LaggedStart(*animations, lag_ratio=lag_ratio)


def _has_points(mob) -> bool:
    """Whether anything of a mobject is drawn: a Text's points are its glyphs'."""
    return any(sm.has_points() for sm in mob.get_family())


def _luminance(color: ManimColor) -> float:
    r, g, b = color_to_rgb(color)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


# ---------------------------------------------------------------------------
# The base of all charts
# ---------------------------------------------------------------------------

class ChartBase(VGroup, metaclass=ABCMeta):
    """
    What every chart shares: data from anywhere (or a State to follow), update_data to change
    it, animatable with .animate, and a build in the chart's own coordinates.
    """
    # The name of the first parameter, the data
    data_param: str = "data"

    def _init_chart(self, data: Any, options: dict[str, Any]) -> None:
        for key, value in options.items():
            setattr(self, key, value)
        self._option_names = tuple(options)
        self._local_ref = None
        self._data_effect = None
        self._raw = None
        if _is_reactive(data) or (callable(data) and not isinstance(data, type)):
            self._follow(data)
        else:
            self._raw = data
            self._rebuild()
        self.center()

    def _follow(self, source: Any) -> None:
        if self._data_effect is not None:
            self._data_effect.dispose()

        def sync() -> None:
            value = source.get() if _is_reactive(source) else source()
            with untrack():
                self._raw = value
                self._rebuild()

        self._data_source = source
        self._data_effect = Effect(sync, name=f"{type(self).__name__}.data")

    # -- data ---------------------------------------------------------------

    def get_data(self) -> Any:
        """The data the chart now shows, as it was given."""
        return self._raw

    def get_table(self) -> DataTable:
        """The chart's data as a DataTable."""
        return load_table(self._raw) if self._raw is not None else DataTable([], [])

    @editor_method(category="Data")
    def update_data(
        self,
        data: Annotated[Any, Widget("code"), Example("[2, 6, 4, 8]")] = None,
        **options,
    ) -> Self:
        """
        Changes the chart's data, and any of its options (x, y, sort, colors...), redrawing it
        where it is. As `self.play(chart.animate.update_data(new))` it moves there smoothly.
        """
        unknown = sorted(set(options) - set(self._option_names))
        if unknown:
            raise TypeError(f"{type(self).__name__}.update_data got unknown options {unknown}")
        for key, value in options.items():
            setattr(self, key, value)
        if data is not None:
            if _is_reactive(data):
                self._follow(data)
                return self
            self._raw = data
            self._forget_missing_columns(set(options))
        self._rebuild()
        return self

    # Options that name columns of the data
    _COLUMN_OPTIONS = ("x", "y", "value", "size", "color_by", "columns")

    def _forget_missing_columns(self, given: set[str]) -> None:
        """
        Data of another shape (a plain dict after a table, say) does not have the columns the
        chart was told to read: the column options it was not just given, and whose columns
        the new data lacks, go back to their defaults, so the chart finds its columns again.
        """
        import inspect
        try:
            have = set(load_table(self._raw).columns)
        except Exception:
            return
        params = inspect.signature(type(self).__init__).parameters
        for name in self._COLUMN_OPTIONS:
            if name in given or name not in params or name not in self._option_names:
                continue
            current = getattr(self, name, None)
            if current is None:
                continue
            wanted = [current] if isinstance(current, str) else (
                list(current) if isinstance(current, (list, tuple)) else [])
            if any(isinstance(c, str) and c not in have for c in wanted):
                default = params[name].default
                setattr(self, name, None if default is inspect.Parameter.empty else default)

    @override_animate(update_data)
    def _update_data_animation(self, data: Any = None, **kwargs) -> "ChartTransition":
        options = {k: kwargs.pop(k) for k in list(kwargs) if k in self._option_names}
        return ChartTransition(self, data, options=options, **kwargs)

    def dispose(self) -> None:
        """Stops following a reactive data source."""
        if self._data_effect is not None:
            self._data_effect.dispose()
            self._data_effect = None

    # -- following a value ----------------------------------------------------

    @editor_method(category="Data", animatable=False)
    def follow(
        self,
        source: Annotated[Any, Widget("code"), Example("ValueTracker(0)")],
        data: Annotated[Any, Widget("code")] = None,
    ) -> Self:
        """
        Redraws the chart whenever `source` changes: a ValueTracker (checked every frame), a
        State or Computed, or a function of no arguments reading States. `data` makes the
        chart's data from the source's value: a function of it, a dict of value -> data
        (years, say) or a list of data, between whose entries the numbers are blended, so
        animating a tracker from 2000 to 2020 moves the chart smoothly through the years.
        Without `data`, the value itself is the chart's data.

            year = ValueTracker(2000)
            chart.follow(year, {2000: {"A": 3, "B": 5}, 2020: {"A": 8, "B": 4}})
            self.play(year.animate.set_value(2020), run_time=4)
        """
        self.unfollow()
        to_data = _data_from_value(data)
        if hasattr(source, "get_value") and hasattr(source, "add_updater"):
            tracker = source

            def follow_tracker(chart: ChartBase) -> None:
                value = tracker.get_value()
                last = getattr(chart, "followed_value", None)
                # Kept as a public attribute, which the timeline puts back with the chart
                if last is not None and np.shape(last) == np.shape(value) and np.array_equal(last, value):
                    return
                chart.followed_value = value.copy() if isinstance(value, np.ndarray) else float(np.real(value))
                with untrack():
                    chart._show_followed(to_data(value) if to_data else value, to_data is None)

            self.followed_value = float("nan")
            self._follow_updater = follow_tracker
            self.add_updater(follow_tracker)
            follow_tracker(self)
            return self
        if _is_reactive(source) or callable(source):
            def sync() -> None:
                value = source.get() if _is_reactive(source) else source()
                with untrack():
                    self._show_followed(to_data(value) if to_data else value, to_data is None)

            self._data_source = source
            self._data_effect = Effect(sync, name=f"{type(self).__name__}.follow")
            return self
        raise TypeError(
            f"{type(self).__name__}.follow takes a ValueTracker, a State or Computed, or a "
            f"function, not a {type(source).__name__}"
        )

    def unfollow(self) -> Self:
        """Stops following what follow, or a State given as data, made the chart follow."""
        updater = getattr(self, "_follow_updater", None)
        if updater is not None:
            self.remove_updater(updater)
            self._follow_updater = None
        self.dispose()
        return self

    def _show_followed(self, value: Any, raw: bool) -> None:
        """What following does with each new value: here, takes it as the chart's data."""
        self.update_data(value)

    # -- building -----------------------------------------------------------

    @abstractmethod
    def _build(self) -> tuple[list[VMobject], tuple[float, float]]:
        """
        The chart's parts, in its own coordinates, and a reference vector (the plot area's
        upper right corner, say) by which a rebuild finds where the chart is and how big.
        """

    def _rebuild(self) -> None:
        placed = None
        anchors = getattr(self, "anchor_points", None)
        if (
            anchors is not None
            and self._local_ref is not None
            and any(sm is anchors for sm in self.submobjects)
        ):
            p0 = anchors[0].get_center()
            p1 = anchors[1].get_center()
            ref_len = float(np.linalg.norm(self._local_ref))
            scale = float(np.linalg.norm(p1 - p0)) / ref_len if ref_len > 0 else 1.0
            placed = (p0, scale)
        with untrack():
            parts, ref = self._build()
        ref_vec = _pt(*ref)
        if np.linalg.norm(ref_vec) == 0:
            ref_vec = _pt(1, 1)
        anchor = VGroup(VectorizedPoint(ORIGIN), VectorizedPoint(ref_vec))
        self.set_submobjects([anchor, *parts])
        self.anchor_points = anchor
        self._local_ref = ref_vec
        if placed is not None:
            if abs(placed[1] - 1.0) > 1e-9:
                self.scale(placed[1], about_point=ORIGIN)
            self.shift(placed[0])

    def _creation_animations(self) -> list:
        return [FadeIn(self)]

    def _placement(self) -> tuple[np.ndarray, float]:
        """Where the chart's own origin is now, and how much it is scaled."""
        anchors = getattr(self, "anchor_points", None)
        if anchors is None or self._local_ref is None or not any(sm is anchors for sm in self.submobjects):
            return np.zeros(3), 1.0
        p0 = anchors[0].get_center()
        ref_len = float(np.linalg.norm(self._local_ref))
        scale = float(np.linalg.norm(anchors[1].get_center() - p0)) / ref_len if ref_len > 0 else 1.0
        return p0, scale

    def _scale(self) -> float:
        return self._placement()[1]

    # -- construction from data, and in the browser ---------------------------

    @classmethod
    def from_data(
        cls,
        data: Annotated[Any, Widget("code"), Example('[{"name": "A", "value": 3}, {"name": "B", "value": 5}]')],
        x: ColumnName = None,
        y: Annotated[Any, Widget("code")] = None,
        **kwargs,
    ):
        """A chart of `data`: a file, DataFrame, list of dicts, dict of lists... `x` and `y` name columns."""
        if x is not None:
            kwargs["x"] = x
        if y is not None:
            kwargs["y"] = y
        return cls(data, **kwargs)

    @classmethod
    def from_csv(
        cls,
        path: Annotated[ChartFile, Example('"data.csv"')],
        x: ColumnName = None,
        y: Annotated[Any, Widget("code")] = None,
        **kwargs,
    ):
        """A chart of a CSV, TSV or JSON file's columns `x` and `y`."""
        return cls.from_data(path, x=x, y=y, **kwargs)

    @classmethod
    def create(cls, *args, **kwargs):
        # Native callers get the chart itself; in Pyodide, its labels are made by Pango's
        # worker first, awaited, and the chart is then built from them.
        if sys.platform != "emscripten":
            return cls(*args, **kwargs)
        return cls._create_browser(*args, **kwargs)

    @classmethod
    async def _create_browser(cls, *args, **kwargs):
        needed: set = set()
        token = _COLLECTING.set(needed)
        try:
            dry = cls(*args, **kwargs)
            dry.dispose()
        except Exception:
            pass
        finally:
            _COLLECTING.reset(token)
        await _preload_labels(needed)
        return cls(*args, **kwargs)

    @classmethod
    async def from_data_async(cls, data, x=None, y=None, **kwargs):
        if x is not None:
            kwargs["x"] = x
        if y is not None:
            kwargs["y"] = y
        chart = cls.create(data, **kwargs)
        return await chart if inspect.isawaitable(chart) else chart

    @classmethod
    async def from_csv_async(cls, path, x=None, y=None, **kwargs):
        return await cls.from_data_async(path, x=x, y=y, **kwargs)


def _options(frame_locals: dict[str, Any], data_name: str) -> dict[str, Any]:
    return {
        k: v for k, v in frame_locals.items()
        if k not in ("self", "kwargs", "__class__", data_name)
    }


# ---------------------------------------------------------------------------
# Charts on axes
# ---------------------------------------------------------------------------

class CartesianChart(ChartBase):
    """Charts on a pair of axes: their grid, tick labels, titles and legend."""

    # -- series from data ---------------------------------------------------

    def _series(self, numeric_x: bool = False) -> tuple[list, list[tuple[str, list]]]:
        """(x values, [(series name, y values)]) of the chart's data and its x and y."""
        raw = self._raw
        if raw is None:
            return [], []
        if _is_flat_numbers(raw) and self.x is None:
            vals = [to_number(v) for v in raw]
            return list(range(len(vals))), [(str(self.y) if isinstance(self.y, str) else "", vals)]
        table = load_table(raw)
        if not table.columns:
            return [], []
        numeric = table.numeric_columns()
        xcol = self.x
        if xcol is None:
            if len(table.columns) == 1:
                xs = list(range(len(table)))
                return xs, [(table.columns[0], [to_number(v) for v in table.column(0)])]
            text_cols = [c for c in table.columns if c not in numeric]
            xcol = text_cols[0] if (text_cols and not numeric_x) else table.columns[0]
        ycols = self.y
        if ycols is None:
            ycols = [c for c in numeric if c != xcol]
            if not ycols:
                raise ValueError(f"No numeric column to plot in {table.columns!r}")
        elif isinstance(ycols, str):
            ycols = [ycols]
        xs = table.column(xcol)
        return xs, [(str(c), [to_number(v) for v in table.column(c)]) for c in ycols]

    def _value_scale(self, low: float, high: float, include_zero: bool) -> tuple[float, float, list[float]]:
        """(start, end, ticks) of the value axis, honoring min_value and max_value."""
        if not np.isfinite(low) or not np.isfinite(high):
            low, high = 0.0, 1.0
        if self.min_value is not None or self.max_value is not None:
            start = self.min_value if self.min_value is not None else min(low, 0.0) if include_zero else low
            end = self.max_value if self.max_value is not None else high
            if self.min_value is None or self.max_value is None:
                s2, e2, _ = nice_range(start, end, self.n_ticks, include_zero=False)
                start = start if self.min_value is not None else s2
                end = end if self.max_value is not None else e2
            if end <= start:
                end = start + 1.0
            ticks = [float(t) for t in np.linspace(start, end, max(int(self.n_ticks), 1) + 1)]
            return float(start), float(end), ticks
        start, end, step = nice_range(low, high, self.n_ticks, include_zero=include_zero)
        return start, end, nice_ticks(start, end, step)

    # -- the frame ------------------------------------------------------------

    def _frame(
        self,
        W: float,
        H: float,
        x_ticks: list[tuple[float, str]],
        y_ticks: list[tuple[float, str]],
        x_axis_at: float = 0.0,
        y_axis_at: float = 0.0,
        grid: str = "y",
    ) -> list[VMobject]:
        fs = self.font_size
        grid_lines = VGroup()
        if self.show_grid:
            if grid in ("y", "both"):
                for y, _ in y_ticks:
                    if abs(y - x_axis_at) > 1e-6:
                        grid_lines.add(Line(_pt(0, y), _pt(W, y)))
            if grid in ("x", "both"):
                for x, _ in x_ticks:
                    if abs(x - y_axis_at) > 1e-6:
                        grid_lines.add(Line(_pt(x, 0), _pt(x, H)))
            grid_lines.set_stroke(self.axis_color, width=1, opacity=0.3)
        x_axis = Line(_pt(0, x_axis_at), _pt(W, x_axis_at)).set_stroke(self.axis_color, width=2)
        y_axis = Line(_pt(y_axis_at, 0), _pt(y_axis_at, H)).set_stroke(self.axis_color, width=2)

        x_labels = VGroup()
        for x, text in x_ticks:
            lab = _label(text, fs, self.text_color)
            lab.next_to(_pt(x, 0), DOWN, buff=0.15)
            x_labels.add(lab)
        if len(x_ticks) > 1:
            gaps = np.diff(sorted(x for x, _ in x_ticks))
            widest = max(lab.get_width() for lab in x_labels)
            if widest > 0.95 * float(np.min(gaps)):
                for lab, (x, _) in zip(x_labels, x_ticks):
                    lab.rotate(PI / 4)
                    lab.move_to(_pt(x, -0.12), aligned_edge=UP + RIGHT)
        y_labels = VGroup()
        for y, text in y_ticks:
            lab = _label(text, fs, self.text_color)
            lab.next_to(_pt(0, y), LEFT, buff=0.15)
            y_labels.add(lab)

        self.grid = grid_lines
        self.x_axis = x_axis
        self.y_axis = y_axis
        self.x_tick_labels = x_labels
        self.y_tick_labels = y_labels
        return [grid_lines, x_axis, y_axis, x_labels, y_labels]

    def _decorations(self, W: float, H: float, legend: list[tuple[str, Any]]) -> list[VMobject]:
        fs = self.font_size
        bottom = min([H * 0, *(m.get_bottom()[1] for m in self.x_tick_labels if _has_points(m))])
        left = min([0.0, *(m.get_left()[0] for m in self.y_tick_labels if _has_points(m))])

        title = _label(self.title, fs * 1.4, self.text_color, BOLD) if self.title else VGroup()
        if self.title:
            title.move_to(_pt(W / 2, H + 0.25), aligned_edge=DOWN)
        x_title = _label(self.x_label, fs, self.text_color) if self.x_label else VGroup()
        if self.x_label:
            x_title.move_to(_pt(W / 2, bottom - 0.15), aligned_edge=UP)
        y_title = _label(self.y_label, fs, self.text_color) if self.y_label else VGroup()
        if self.y_label:
            y_title.rotate(PI / 2)
            y_title.move_to(_pt(left - 0.15, H / 2), aligned_edge=RIGHT)

        legend_mob = VGroup()
        if self.show_legend and len(legend) > 1:
            side = fs / 48 * 0.4
            for name, color in legend:
                swatch = Square(side_length=side).set_fill(color, 1).set_stroke(width=0)
                text = _label(name, fs, self.text_color)
                legend_mob.add(VGroup(swatch, text.next_to(swatch, RIGHT, buff=0.12)))
            legend_mob.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            legend_mob.move_to(_pt(W + 0.35, H), aligned_edge=UP + LEFT)

        self.title_label = title
        self.x_axis_label = x_title
        self.y_axis_label = y_title
        self.legend = legend_mob
        return [title, x_title, y_title, legend_mob]

    def _frame_parts(self) -> VGroup:
        return VGroup(
            self.grid, self.x_axis, self.y_axis, self.x_tick_labels, self.y_tick_labels,
            self.title_label, self.x_axis_label, self.y_axis_label, self.legend,
        )

    def _frame_animation(self):
        return AnimationGroup(
            ShowCreation(VGroup(self.x_axis, self.y_axis)),
            FadeIn(VGroup(self.grid, self.x_tick_labels, self.y_tick_labels,
                          self.title_label, self.x_axis_label, self.y_axis_label, self.legend)),
        )


_LEGACY = Annotated[Any, HIDDEN]


@init_redirect("BarChart.from_data", label="From data", arg_map={"values": "data"})
@init_redirect("BarChart.from_csv", label="From a CSV file", arg_map={"values": "path"})
class BarChart(CartesianChart):
    """
    Bars for categories: one series, several side by side, or stacked. `sort` ranks them
    and `max_bars` keeps the top ones, so update_data over time makes a bar chart race.
    """
    data_param = "values"

    def __init__(
        self,
        values: Annotated[ChartData, Example("[3, 7, 5, 9]")],
        x: ColumnName = None,
        y: Annotated[Any, Widget("code")] = None,
        height: Length = 4,
        width: Length = 6,
        orientation: Literal["vertical", "horizontal"] = "vertical",
        stacked: bool = False,
        sort: Annotated[Any, Widget("code")] = None,
        max_bars: Optional[PositiveInt] = None,
        bar_names: Annotated[Sequence[str], Widget("code")] = (),
        colors: Annotated[Optional[Sequence[ManimColor]], Widget("code")] = None,
        bar_colors: Annotated[Optional[Sequence[ManimColor]], Widget("code")] = None,
        bar_width_ratio: Proportion = 0.7,
        bar_fill_opacity: Opacity = 0.9,
        bar_stroke_width: StrokeWidth = 0,
        show_values: bool = False,
        number_format: NumberFormat = "auto",
        n_ticks: PositiveInt = 4,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        title: Optional[PlainText] = None,
        x_label: Optional[PlainText] = None,
        y_label: Optional[PlainText] = None,
        show_grid: bool = True,
        show_legend: bool = True,
        label_y_axis: bool = True,
        font_size: FontSize = 20,
        axis_color: ManimColor = GREY_B,
        text_color: ManimColor = WHITE,
        include_x_ticks: _LEGACY = False,
        tick_width: _LEGACY = 0.2,
        tick_height: _LEGACY = 0.15,
        y_axis_label_height: _LEGACY = None,
        bar_label_scale_val: _LEGACY = None,
        **kwargs
    ):
        options = _options(locals(), "values")
        super().__init__(**kwargs)
        self._category_order = ()
        self._init_chart(values, options)

    def _categories_and_series(self):
        xs, series = self._series()
        cats = [_category_text(c) for c in xs]
        if self.bar_names:
            names = [str(n) for n in self.bar_names]
            cats = [names[i] if i < len(names) else c for i, c in enumerate(cats)]
        return cats, series

    def _build(self):
        W, H = float(self.width), float(self.height)
        horizontal = self.orientation == "horizontal"
        cats, series = self._categories_and_series()
        # Categories keep the slot they had in submobjects, so a re-sorted chart moves its bars
        order = [c for c in self._category_order if c in cats] + [
            c for c in dict.fromkeys(cats) if c not in self._category_order
        ]
        self._category_order = tuple(order)
        index_of = {c: i for i, c in enumerate(cats)}
        n, m = len(order), max(len(series), 1)
        vals = np.zeros((n, m))
        for k, c in enumerate(order):
            i = index_of[c]
            for j, (_, ys) in enumerate(series):
                v = ys[i] if i < len(ys) else None
                vals[k, j] = 0.0 if v is None else v

        if n == 0:
            lo, hi = 0.0, 1.0
        elif self.stacked:
            lo = float(np.min(np.where(vals < 0, vals, 0).sum(axis=1)))
            hi = float(np.max(np.where(vals > 0, vals, 0).sum(axis=1)))
        else:
            lo, hi = float(vals.min()), float(vals.max())
        start, end, ticks = self._value_scale(lo, hi, include_zero=True)
        L_val, L_cat = (W, H) if horizontal else (H, W)

        def v2l(v: float) -> float:
            return (float(np.clip(v, start, end)) - start) / (end - start) * L_val

        # Ranks: by total, when sorted
        totals = vals.sum(axis=1) if n else np.zeros(0)
        ranks = list(range(n))
        if self.sort:
            desc = self.sort is True or str(self.sort).lower().startswith("desc")
            sorted_idx = sorted(range(n), key=lambda k: (-totals[k] if desc else totals[k], k))
            ranks = [0] * n
            for r, k in enumerate(sorted_idx):
                ranks[k] = r
        n_slots = min(n, int(self.max_bars)) if self.max_bars else n
        slot = L_cat / max(n_slots, 1)

        def cat_center(rank: int) -> float:
            return L_cat - (rank + 0.5) * slot if horizontal else (rank + 0.5) * slot

        def place(c: float, a: float, b: float, thickness: float) -> Rectangle:
            if horizontal:
                return _box(a, b, c - thickness / 2, c + thickness / 2)
            return _box(c - thickness / 2, c + thickness / 2, a, b)

        given = self.colors or self.bar_colors
        if m > 1:
            series_colors = _color_list(given, m)
            cat_colors = None
        elif given:
            given = list(given)
            cat_colors = given[:n] if len(given) >= n else (color_gradient(given, n) if n > 1 else given[:1])
        elif self.sort:
            cat_colors = _color_list(None, n)
        else:
            cat_colors = [DEFAULT_CHART_COLORS[0]] * n

        baseline = v2l(0.0)
        group_w = slot * float(self.bar_width_ratio)
        bars = VGroup()
        value_labels = VGroup()
        cat_labels = VGroup()
        fs = self.font_size
        for k, cat in enumerate(order):
            rank = ranks[k]
            hidden = self.max_bars is not None and rank >= n_slots
            c = cat_center(min(rank, n_slots))
            pos_acc, neg_acc = 0.0, 0.0
            for j in range(m):
                v = vals[k, j]
                if self.stacked:
                    a = pos_acc if v >= 0 else neg_acc
                    b = a + v
                    if v >= 0:
                        pos_acc = b
                    else:
                        neg_acc = b
                    bar = place(c, v2l(a), v2l(b), group_w)
                else:
                    w = group_w / m
                    offset = (j - (m - 1) / 2) * w
                    cc = c - offset if horizontal else c + offset
                    bar = place(cc, baseline, v2l(v), w * 0.92 if m > 1 else w)
                color = series_colors[j] if m > 1 else cat_colors[k]
                bar.set_fill(color, float(self.bar_fill_opacity))
                bar.set_stroke(color, width=float(self.bar_stroke_width))
                if hidden:
                    bar.set_opacity(0)
                bars.add(bar)
            label = _label(cat, fs, self.text_color)
            if horizontal:
                label.next_to(_pt(0, c), LEFT, buff=0.15)
            else:
                label.next_to(_pt(c, 0), DOWN, buff=0.15)
            if hidden:
                label.set_opacity(0)
            cat_labels.add(label)
            if self.show_values:
                total = float(vals[k].sum()) if (self.stacked or m == 1) else None
                group_vals = [total] if total is not None else list(vals[k])
                for j, v in enumerate(group_vals):
                    lab = _label(format_number(v, self.number_format), fs * 0.9, self.text_color)
                    bar = bars[-(len(group_vals) - j)] if total is None else bars[-1]
                    end_pt = v2l(v)
                    if horizontal:
                        cy = bar.get_center()[1] if total is None else c
                        lab.next_to(_pt(end_pt, cy), RIGHT if v >= 0 else LEFT, buff=0.1)
                    else:
                        cx = bar.get_center()[0] if total is None else c
                        lab.next_to(_pt(cx, end_pt), UP if v >= 0 else DOWN, buff=0.1)
                    if hidden:
                        lab.set_opacity(0)
                    value_labels.add(lab)

        value_ticks = [(v2l(t), format_number(t, self.number_format)) for t in ticks]
        if not self.label_y_axis:
            value_ticks = [(p, "") for p, _ in value_ticks]
        if horizontal:
            frame = self._frame(W, H, value_ticks, [], x_axis_at=0, y_axis_at=baseline, grid="x")
        else:
            frame = self._frame(W, H, [], value_ticks, x_axis_at=baseline, grid="y")
        # Category labels stand for the tick labels of the category axis
        if horizontal:
            self.y_tick_labels = cat_labels
        else:
            self.x_tick_labels = cat_labels
            if n > 1:
                widest = max((lab.get_width() for lab in cat_labels), default=0)
                if widest > 0.95 * slot:
                    for lab, k in zip(cat_labels, range(n)):
                        c = cat_center(min(ranks[k], n_slots))
                        lab.rotate(PI / 4)
                        lab.move_to(_pt(c, -0.12), aligned_edge=UP + RIGHT)
        frame[3 if not horizontal else 4] = cat_labels
        legend = [(name, color) for (name, _), color in zip(series, _color_list(given, m))] if m > 1 else []
        deco = self._decorations(W, H, legend)

        self.bars = bars
        self.bar_labels = cat_labels
        self.value_labels = value_labels
        self.y_axis_labels = self.x_tick_labels if horizontal else self.y_tick_labels
        self.value_range = (start, end)
        return [*frame, bars, value_labels, *deco], (W, H)

    def get_bar(self, category: str | int, series: int = 0) -> Rectangle:
        """The bar of a category (by name, or its position in the data) and series."""
        m = max(len(self._series()[1]), 1)
        if isinstance(category, int):
            category = self._categories_and_series()[0][category]
        k = list(self._category_order).index(str(category))
        return self.bars[k * m + series]

    def change_bar_values(self, values: Sequence[float]) -> Self:
        """The bars' values changed, their names and colors kept."""
        cats, _ = self._categories_and_series()
        if self.bar_names or _is_flat_numbers(self._raw):
            return self.update_data(list(values))
        return self.update_data({c: v for c, v in zip(cats, values)}, x=None, y=None)

    def _creation_animations(self) -> list:
        horizontal = self.orientation == "horizontal"
        baseline = self.y_axis.get_center() if horizontal else self.x_axis.get_center()
        grows = []
        for bar in self.bars:
            c = bar.get_center()
            p = np.array([baseline[0], c[1], c[2]]) if horizontal else np.array([c[0], baseline[1], c[2]])
            grows.append(GrowFromPoint(bar, p))
        return [
            self._frame_animation(),
            _lagged(grows, 0.1),
            FadeIn(self.value_labels),
        ]

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 3V21H21" fill="none" stroke="#BBBBBB" stroke-width="1.3" stroke-linecap="round"/>'
        '<rect x="5.5" y="12" width="3" height="8" fill="#58C4DD"/>'
        '<rect x="10.5" y="6" width="3" height="14" fill="#58C4DD"/>'
        '<rect x="15.5" y="9" width="3" height="11" fill="#58C4DD"/>'
        '</svg>'
    )


@init_redirect("LineChart.from_data", label="From data")
@init_redirect("LineChart.from_csv", label="From a CSV file", arg_map={"data": "path"})
class LineChart(CartesianChart):
    """Lines through values, one per series, over numbers, dates as text, or categories."""

    def __init__(
        self,
        data: Annotated[ChartData, Example("[3, 5, 4, 7, 6, 9]")],
        x: ColumnName = None,
        y: Annotated[Any, Widget("code")] = None,
        width: Length = 6,
        height: Length = 4,
        colors: Annotated[Optional[Sequence[ManimColor]], Widget("code")] = None,
        line_width: StrokeWidth = 4,
        smooth: bool = False,
        show_dots: bool = True,
        dot_radius: Length = 0.06,
        include_zero: bool = False,
        number_format: NumberFormat = "auto",
        x_number_format: NumberFormat = "plain",
        n_ticks: PositiveInt = 5,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        title: Optional[PlainText] = None,
        x_label: Optional[PlainText] = None,
        y_label: Optional[PlainText] = None,
        show_grid: bool = True,
        show_legend: bool = True,
        font_size: FontSize = 20,
        axis_color: ManimColor = GREY_B,
        text_color: ManimColor = WHITE,
        **kwargs
    ):
        options = _options(locals(), "data")
        super().__init__(**kwargs)
        self._init_chart(data, options)

    # Overridden by AreaChart
    stacked = False
    area_opacity = 0.0

    def _layout(self):
        """x positions, x ticks, series values (stacked when so) and the value scale."""
        W, H = float(self.width), float(self.height)
        xs, series = self._series(numeric_x=True)
        numeric = bool(xs) and all(
            not isinstance(v, str) and to_number(v) is not None for v in xs
        )
        if numeric:
            xv = [float(to_number(v)) for v in xs]
            lo, hi = min(xv), max(xv)
            if math.isclose(lo, hi):
                lo, hi = lo - 0.5, hi + 0.5
            s, e, step = nice_range(lo, hi, 6, include_zero=False)
            x_ticks_v = [t for t in nice_ticks(s, e, step) if lo - 1e-9 <= t <= hi + 1e-9]
            xpos = [(v - lo) / (hi - lo) * W for v in xv]
            x_ticks = [((t - lo) / (hi - lo) * W, format_number(t, self.x_number_format)) for t in x_ticks_v]
        else:
            n = len(xs)
            xpos = [(i + 0.5) * W / max(n, 1) for i in range(n)]
            every = max(1, math.ceil(n / 12))
            x_ticks = [(xpos[i], _category_text(xs[i])) for i in range(0, n, every)]
        ys = [[(v if v is not None else None) for v in vals] for _, vals in series]
        if self.stacked:
            acc = [0.0] * len(xpos)
            stacked = []
            for vals in ys:
                acc = [a + (v or 0.0) for a, v in zip(acc, vals)]
                stacked.append(list(acc))
            ys = stacked
        flat = [v for vals in ys for v in vals if v is not None]
        lo, hi = (min(flat), max(flat)) if flat else (0.0, 1.0)
        start, end, ticks = self._value_scale(lo, hi, include_zero=self.include_zero)
        return W, H, xpos, x_ticks, series, ys, start, end, ticks

    def _build(self):
        W, H, xpos, x_ticks, series, ys, start, end, ticks = self._layout()
        # In the browser, the glyphs GrowLineChart writes the value at a line's tip with
        _collect_number_glyphs(self.number_format, [v for vals in ys for v in vals if v is not None][:50])

        def v2l(v: float) -> float:
            return (float(np.clip(v, start, end)) - start) / (end - start) * H

        colors = _color_list(self.colors, len(series))
        lines, dots, areas = VGroup(), VGroup(), VGroup()
        base = v2l(max(start, min(0.0, end)))
        prev = None
        for j, vals in enumerate(ys):
            pts = [_pt(x, v2l(v)) for x, v in zip(xpos, vals) if v is not None]
            line = VMobject()
            if len(pts) >= 2:
                line.set_points_as_corners(pts)
                if self.smooth:
                    line.make_smooth()
            elif pts:
                line.set_points_as_corners([pts[0], pts[0]])
            line.set_stroke(colors[j], width=float(self.line_width))
            line.set_fill(opacity=0)
            lines.add(line)
            if self.area_opacity > 0 and pts:
                if self.stacked and prev is not None:
                    lower = prev[::-1]
                else:
                    lower = [_pt(pts[-1][0], base), _pt(pts[0][0], base)]
                area = Polygon(*pts, *lower)
                area.set_fill(colors[j], float(self.area_opacity)).set_stroke(width=0)
                areas.add(area)
                prev = pts
            series_dots = VGroup()
            if self.show_dots:
                for p in pts:
                    series_dots.add(Dot(p, radius=float(self.dot_radius), fill_color=colors[j]))
            dots.add(series_dots)

        frame = self._frame(W, H, x_ticks, [(v2l(t), format_number(t, self.number_format)) for t in ticks],
                            x_axis_at=0.0, grid="y")
        legend = [(name or f"Series {j + 1}", colors[j]) for j, (name, _) in enumerate(series)]
        deco = self._decorations(W, H, legend)
        self.lines = lines
        self.dots = dots
        self.areas = areas
        self.value_range = (start, end)
        return [*frame, areas, lines, dots, *deco], (W, H)

    def _creation_animations(self) -> list:
        return [
            self._frame_animation(),
            AnimationGroup(
                FadeIn(self.areas),
                *(ShowCreation(line) for line in self.lines),
            ),
            _lagged([FadeIn(d, scale=0.5) for d in self.dots.family_members_with_points()], 0.02),
        ]

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 3V21H21" fill="none" stroke="#BBBBBB" stroke-width="1.3" stroke-linecap="round"/>'
        '<path d="M5 17L9 12L13 14L19 6" fill="none" stroke="#58C4DD" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>'
        '<circle cx="9" cy="12" r="1.3" fill="#58C4DD"/><circle cx="13" cy="14" r="1.3" fill="#58C4DD"/>'
        '</svg>'
    )


@init_redirect("AreaChart.from_data", label="From data")
@init_redirect("AreaChart.from_csv", label="From a CSV file", arg_map={"data": "path"})
class AreaChart(LineChart):
    """Filled areas under lines, stacked one on another when `stacked`."""

    def __init__(
        self,
        data: Annotated[ChartData, Example("[3, 5, 4, 7, 6, 9]")],
        x: ColumnName = None,
        y: Annotated[Any, Widget("code")] = None,
        width: Length = 6,
        height: Length = 4,
        stacked: bool = False,
        area_opacity: Opacity = 0.5,
        colors: Annotated[Optional[Sequence[ManimColor]], Widget("code")] = None,
        line_width: StrokeWidth = 3,
        smooth: bool = False,
        show_dots: bool = False,
        dot_radius: Length = 0.05,
        include_zero: bool = True,
        number_format: NumberFormat = "auto",
        x_number_format: NumberFormat = "plain",
        n_ticks: PositiveInt = 5,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        title: Optional[PlainText] = None,
        x_label: Optional[PlainText] = None,
        y_label: Optional[PlainText] = None,
        show_grid: bool = True,
        show_legend: bool = True,
        font_size: FontSize = 20,
        axis_color: ManimColor = GREY_B,
        text_color: ManimColor = WHITE,
        **kwargs
    ):
        options = _options(locals(), "data")
        VGroup.__init__(self, **kwargs)
        self._init_chart(data, options)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 3V21H21" fill="none" stroke="#BBBBBB" stroke-width="1.3" stroke-linecap="round"/>'
        '<path d="M4 20L4 15L9 11L13 13L20 6L20 20Z" fill="#58C4DD" fill-opacity="0.5"/>'
        '<path d="M4 15L9 11L13 13L20 6" fill="none" stroke="#58C4DD" stroke-width="1.6" stroke-linejoin="round"/>'
        '</svg>'
    )


@init_redirect("ScatterPlot.from_data", label="From data")
@init_redirect("ScatterPlot.from_csv", label="From a CSV file", arg_map={"data": "path"})
class ScatterPlot(CartesianChart):
    """
    Dots at (x, y), sized by a `size` column and colored by a `color_by` one if given,
    with a least-squares `trendline` if asked for.
    """

    def __init__(
        self,
        data: Annotated[ChartData, Example("[(1, 2), (2, 3.5), (3, 3), (4, 5.5), (5, 5)]")],
        x: ColumnName = None,
        y: ColumnName = None,
        size: ColumnName = None,
        color_by: ColumnName = None,
        width: Length = 6,
        height: Length = 4,
        colors: Annotated[Optional[Sequence[ManimColor]], Widget("code")] = None,
        dot_radius: Length = 0.08,
        max_dot_radius: Length = 0.3,
        dot_opacity: Opacity = 0.85,
        trendline: bool = False,
        include_zero: bool = False,
        number_format: NumberFormat = "auto",
        x_number_format: NumberFormat = "auto",
        n_ticks: PositiveInt = 5,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        title: Optional[PlainText] = None,
        x_label: Optional[PlainText] = None,
        y_label: Optional[PlainText] = None,
        show_grid: bool = True,
        show_legend: bool = True,
        font_size: FontSize = 20,
        axis_color: ManimColor = GREY_B,
        text_color: ManimColor = WHITE,
        **kwargs
    ):
        options = _options(locals(), "data")
        super().__init__(**kwargs)
        self._init_chart(data, options)

    def _points(self):
        table = load_table(self._raw) if self._raw is not None else DataTable([], [])
        numeric = table.numeric_columns()
        xcol = self.x or (numeric[0] if numeric else None)
        ycol = self.y or next((c for c in numeric if c != xcol), None)
        if xcol is None or ycol is None:
            return [], [], [], []
        xs = [to_number(v) for v in table.column(xcol)]
        ys = [to_number(v) for v in table.column(ycol)]
        sizes = [to_number(v) for v in table.column(self.size)] if self.size else [None] * len(xs)
        groups = [str(v) for v in table.column(self.color_by)] if self.color_by else [""] * len(xs)
        keep = [i for i in range(len(xs)) if xs[i] is not None and ys[i] is not None]
        return [xs[i] for i in keep], [ys[i] for i in keep], [sizes[i] for i in keep], [groups[i] for i in keep]

    def _build(self):
        W, H = float(self.width), float(self.height)
        xs, ys, sizes, groups = self._points()
        if xs:
            # A margin, so no dot sits on an axis
            xpad = 0.05 * ((max(xs) - min(xs)) or 1.0)
            ypad = 0.05 * ((max(ys) - min(ys)) or 1.0)
            xs0, xs1, xstep = nice_range(min(xs) - xpad, max(xs) + xpad, 6, include_zero=self.include_zero)
            ys0, ys1, yticks = self._value_scale(min(ys) - ypad, max(ys) + ypad, include_zero=self.include_zero)
        else:
            xs0, xs1, xstep = 0.0, 1.0, 0.2
            ys0, ys1, yticks = 0.0, 1.0, [0.0, 0.5, 1.0]

        def x2l(v): return (v - xs0) / (xs1 - xs0) * W
        def y2l(v): return (float(np.clip(v, ys0, ys1)) - ys0) / (ys1 - ys0) * H

        names = list(dict.fromkeys(groups))
        colors = dict(zip(names, _color_list(self.colors, len(names))))
        known = [s for s in sizes if s is not None]
        smin, smax = (min(known), max(known)) if known else (0, 0)
        dots = VGroup()
        for x, y, s, g in zip(xs, ys, sizes, groups):
            r = float(self.dot_radius)
            if s is not None and smax > smin:
                t = math.sqrt((s - smin) / (smax - smin))
                r = r + t * (float(self.max_dot_radius) - r)
            dot = Dot(_pt(x2l(x), y2l(y)), radius=r, fill_color=colors[g])
            dot.set_fill(opacity=float(self.dot_opacity))
            dots.add(dot)
        trend = VGroup()
        if self.trendline and len(xs) >= 2 and len(set(xs)) > 1:
            slope, intercept = np.polyfit(xs, ys, 1)
            a, b = xs0, xs1
            trend = Line(_pt(x2l(a), y2l(slope * a + intercept)), _pt(x2l(b), y2l(slope * b + intercept)))
            trend.set_stroke(self.text_color, width=2, opacity=0.7)
            self.trend = (float(slope), float(intercept))
        x_ticks = [(x2l(t), format_number(t, self.x_number_format)) for t in nice_ticks(xs0, xs1, xstep)]
        y_ticks = [(y2l(t), format_number(t, self.number_format)) for t in yticks]
        frame = self._frame(W, H, x_ticks, y_ticks, grid="both")
        deco = self._decorations(W, H, [(n, colors[n]) for n in names] if self.color_by else [])
        self.dots = dots
        self.trendline_mob = trend
        return [*frame, dots, trend, *deco], (W, H)

    def _creation_animations(self) -> list:
        return [
            self._frame_animation(),
            _lagged([FadeIn(d, scale=0.3) for d in self.dots], 0.03),
            ShowCreation(self.trendline_mob) if _has_points(self.trendline_mob) else FadeIn(self.trendline_mob),
        ]

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 3V21H21" fill="none" stroke="#BBBBBB" stroke-width="1.3" stroke-linecap="round"/>'
        '<circle cx="7" cy="16" r="1.5" fill="#58C4DD"/><circle cx="10" cy="13" r="1.5" fill="#58C4DD"/>'
        '<circle cx="12" cy="15" r="1.5" fill="#58C4DD"/><circle cx="15" cy="9" r="1.5" fill="#58C4DD"/>'
        '<circle cx="18" cy="7" r="1.5" fill="#58C4DD"/><circle cx="17" cy="11" r="1.5" fill="#58C4DD"/>'
        '</svg>'
    )


@init_redirect("Histogram.from_data", label="From data")
@init_redirect("Histogram.from_csv", label="From a CSV file", arg_map={"data": "path"})
class Histogram(CartesianChart):
    """How many values fall in each bin: `bins` a count, or the bins' edges."""

    def __init__(
        self,
        data: Annotated[ChartData, Example("[1, 2, 2, 3, 3, 3, 4, 4, 5, 6]")],
        x: ColumnName = None,
        bins: Annotated[Any, Widget("code")] = 10,
        density: bool = False,
        width: Length = 6,
        height: Length = 4,
        bar_color: ManimColor = DEFAULT_CHART_COLORS[0],
        bar_fill_opacity: Opacity = 0.85,
        bar_gap: Length = 0.02,
        show_values: bool = False,
        number_format: NumberFormat = "auto",
        x_number_format: NumberFormat = "auto",
        n_ticks: PositiveInt = 4,
        min_value: Optional[float] = None,
        max_value: Optional[float] = None,
        title: Optional[PlainText] = None,
        x_label: Optional[PlainText] = None,
        y_label: Optional[PlainText] = None,
        show_grid: bool = True,
        font_size: FontSize = 20,
        axis_color: ManimColor = GREY_B,
        text_color: ManimColor = WHITE,
        **kwargs
    ):
        options = _options(locals(), "data")
        super().__init__(**kwargs)
        self.show_legend = False
        self._init_chart(data, options)

    def _values(self) -> list[float]:
        raw = self._raw
        if raw is None:
            return []
        if _is_flat_numbers(raw):
            vals = [to_number(v) for v in raw]
        else:
            table = load_table(raw)
            col = self.x or next(iter(table.numeric_columns()), None)
            vals = [to_number(v) for v in table.column(col)] if col else []
        return [v for v in vals if v is not None]

    def _build(self):
        W, H = float(self.width), float(self.height)
        values = self._values()
        if values:
            counts, edges = np.histogram(values, bins=self.bins, density=self.density)
        else:
            counts, edges = np.zeros(1), np.array([0.0, 1.0])
        self.counts = counts.astype(float)
        self.bin_edges = edges.astype(float)
        lo_e, hi_e = float(edges[0]), float(edges[-1])
        if math.isclose(lo_e, hi_e):
            hi_e = lo_e + 1.0
        start, end, ticks = self._value_scale(0.0, float(counts.max()) if len(counts) else 1.0, include_zero=True)

        def x2l(v): return (v - lo_e) / (hi_e - lo_e) * W
        def y2l(v): return (float(np.clip(v, start, end)) - start) / (end - start) * H

        bars, value_labels = VGroup(), VGroup()
        gap = float(self.bar_gap)
        for c, a, b in zip(counts, edges[:-1], edges[1:]):
            bar = _box(x2l(a) + gap / 2, x2l(b) - gap / 2, y2l(0), y2l(c))
            bar.set_fill(self.bar_color, float(self.bar_fill_opacity)).set_stroke(width=0)
            bars.add(bar)
            if self.show_values:
                lab = _label(format_number(c, self.number_format), self.font_size * 0.9, self.text_color)
                lab.next_to(_pt((x2l(a) + x2l(b)) / 2, y2l(c)), UP, buff=0.1)
                value_labels.add(lab)
        xs0, xs1, xstep = nice_range(lo_e, hi_e, 6, include_zero=False)
        x_ticks = [(x2l(t), format_number(t, self.x_number_format))
                   for t in nice_ticks(xs0, xs1, xstep) if lo_e - 1e-9 <= t <= hi_e + 1e-9]
        y_ticks = [(y2l(t), format_number(t, self.number_format)) for t in ticks]
        frame = self._frame(W, H, x_ticks, y_ticks, grid="y")
        deco = self._decorations(W, H, [])
        self.bars = bars
        self.value_labels = value_labels
        return [*frame, bars, value_labels, *deco], (W, H)

    def _creation_animations(self) -> list:
        base = self.x_axis.get_center()[1]
        return [
            self._frame_animation(),
            _lagged([GrowFromPoint(b, np.array([b.get_center()[0], base, 0])) for b in self.bars], 0.05),
            FadeIn(self.value_labels),
        ]

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 3V21H21" fill="none" stroke="#BBBBBB" stroke-width="1.3" stroke-linecap="round"/>'
        '<path d="M4.5 20V16H7.5V11H10.5V6H13.5V9H16.5V14H19.5V20Z" fill="#58C4DD" stroke="#1C2541" stroke-width="0.6"/>'
        '</svg>'
    )


# ---------------------------------------------------------------------------
# Pies and donuts
# ---------------------------------------------------------------------------

@init_redirect("PieChart.from_data", label="From data")
@init_redirect("PieChart.from_csv", label="From a CSV file", arg_map={"data": "path"})
class PieChart(ChartBase):
    """Slices of a whole, clockwise from the top. `x` names the labels' column, `y` the values'."""

    def __init__(
        self,
        data: Annotated[ChartData, Example('{"A": 3, "B": 5, "C": 2}')],
        x: ColumnName = None,
        y: ColumnName = None,
        radius: Length = 2,
        inner_radius: Length = 0,
        names: Annotated[Sequence[str], Widget("code")] = (),
        colors: Annotated[Optional[Sequence[ManimColor]], Widget("code")] = None,
        label_mode: Literal["percent", "value", "name", "name_percent", "none"] = "percent",
        number_format: NumberFormat = "auto",
        start_angle: Annotated[float, Widget("angle")] = PI / 2,
        clockwise: bool = True,
        slice_gap: StrokeWidth = 2,
        gap_color: ManimColor = "#000000",
        title: Optional[PlainText] = None,
        center_text: Optional[PlainText] = None,
        show_legend: bool = True,
        font_size: FontSize = 20,
        text_color: ManimColor = WHITE,
        **kwargs
    ):
        options = _options(locals(), "data")
        super().__init__(**kwargs)
        self._init_chart(data, options)

    def _slices_data(self) -> tuple[list[str], list[float]]:
        raw = self._raw
        if raw is None:
            return [], []
        if _is_flat_numbers(raw):
            vals = [to_number(v) or 0.0 for v in raw]
            names = [str(n) for n in self.names] or [str(i + 1) for i in range(len(vals))]
            names += [str(i + 1) for i in range(len(names), len(vals))]
            return names[:len(vals)], vals
        table = load_table(raw)
        numeric = table.numeric_columns()
        ycol = self.y or (numeric[-1] if numeric else None)
        xcol = self.x or next((c for c in table.columns if c != ycol), None)
        vals = [to_number(v) or 0.0 for v in table.column(ycol)] if ycol else []
        names = [_category_text(v) for v in table.column(xcol)] if xcol else [str(i + 1) for i in range(len(vals))]
        if self.names:
            names = [str(n) for n in self.names] + names[len(self.names):]
        return names, vals

    def _build(self):
        R = float(self.radius)
        inner = float(min(self.inner_radius, R * 0.98))
        center = _pt(R, R)
        names, vals = self._slices_data()
        vals = [max(v, 0.0) for v in vals]
        total = sum(vals) or 1.0
        colors = _color_list(self.colors, len(vals))
        sign = -1 if self.clockwise else 1
        slices, labels = VGroup(), VGroup()
        acc = 0.0
        fs = self.font_size
        for name, v, color in zip(names, vals, colors):
            frac = v / total
            angle = max(frac * TAU, 1e-4)
            start = float(self.start_angle) + sign * acc * TAU
            piece = AnnularSector(
                angle=sign * angle, start_angle=start, inner_radius=inner, outer_radius=R,
                arc_center=center, fill_color=color, fill_opacity=1.0,
            )
            piece.set_stroke(self.gap_color, width=float(self.slice_gap))
            slices.add(piece)
            text = {
                "percent": format_number(frac, "percent"),
                "value": format_number(v, self.number_format),
                "name": name,
                "name_percent": f"{name} {format_number(frac, 'percent')}",
                "none": "",
            }.get(self.label_mode, "")
            mid = start + sign * frac * TAU / 2
            direction = np.array([math.cos(mid), math.sin(mid), 0.0])
            if frac >= 0.06:
                lab = _label(text, fs, WHITE if _luminance(color) < 0.6 else "#111111")
                lab.move_to(center + direction * (inner + R) / 2)
            else:
                lab = _label(text, fs * 0.85, self.text_color)
                lab.move_to(center + direction * (R + 0.3))
            if frac == 0:
                lab.set_opacity(0)
            labels.add(lab)
            acc += frac

        title = _label(self.title, fs * 1.4, self.text_color, BOLD) if self.title else VGroup()
        if self.title:
            title.move_to(_pt(R, 2 * R + 0.25), aligned_edge=DOWN)
        middle = _label(self.center_text, fs * 1.3, self.text_color) if self.center_text else VGroup()
        if self.center_text:
            middle.move_to(center)
        legend = VGroup()
        if self.show_legend and len(names) > 1:
            side = fs / 48 * 0.4
            for name, color in zip(names, colors):
                swatch = Square(side_length=side).set_fill(color, 1).set_stroke(width=0)
                legend.add(VGroup(swatch, _label(name, fs, self.text_color).next_to(swatch, RIGHT, buff=0.12)))
            legend.arrange(DOWN, aligned_edge=LEFT, buff=0.12)
            legend.move_to(_pt(2 * R + 0.5, R), aligned_edge=LEFT)
        self.slices = slices
        self.slice_labels = labels
        self.title_label = title
        self.center_label = middle
        self.legend = legend
        self.fractions = [v / total for v in vals]
        self.pie_center = VectorizedPoint(center)
        return [self.pie_center, slices, labels, middle, title, legend], (2 * R, 2 * R)

    def get_center_point(self) -> np.ndarray:
        """The pie's center, wherever the chart now is."""
        return self.pie_center.get_center()

    def _creation_animations(self) -> list:
        c = self.get_center_point()
        return [
            _lagged([GrowFromPoint(s, c) for s in self.slices], 0.15),
            FadeIn(VGroup(self.slice_labels, self.center_label, self.title_label, self.legend)),
        ]

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M12 12L12 3A9 9 0 0 1 20.6 14.8Z" fill="#58C4DD" stroke="#000000" stroke-width="0.6"/>'
        '<path d="M12 12L20.6 14.8A9 9 0 0 1 5.6 18.4Z" fill="#F0AC5F" stroke="#000000" stroke-width="0.6"/>'
        '<path d="M12 12L5.6 18.4A9 9 0 0 1 12 3Z" fill="#83C167" stroke="#000000" stroke-width="0.6"/>'
        '</svg>'
    )


@init_redirect("DonutChart.from_data", label="From data")
@init_redirect("DonutChart.from_csv", label="From a CSV file", arg_map={"data": "path"})
class DonutChart(PieChart):
    """A pie with a hole, `hole` its share of the radius, and room for `center_text`."""

    def __init__(
        self,
        data: Annotated[ChartData, Example('{"A": 3, "B": 5, "C": 2}')],
        x: ColumnName = None,
        y: ColumnName = None,
        radius: Length = 2,
        hole: Proportion = 0.6,
        names: Annotated[Sequence[str], Widget("code")] = (),
        colors: Annotated[Optional[Sequence[ManimColor]], Widget("code")] = None,
        label_mode: Literal["percent", "value", "name", "name_percent", "none"] = "percent",
        number_format: NumberFormat = "auto",
        start_angle: Annotated[float, Widget("angle")] = PI / 2,
        clockwise: bool = True,
        slice_gap: StrokeWidth = 2,
        gap_color: ManimColor = "#000000",
        title: Optional[PlainText] = None,
        center_text: Optional[PlainText] = None,
        show_legend: bool = True,
        font_size: FontSize = 20,
        text_color: ManimColor = WHITE,
        **kwargs
    ):
        options = _options(locals(), "data")
        VGroup.__init__(self, **kwargs)
        options["inner_radius"] = float(radius) * float(hole)
        self._init_chart(data, options)

    def update_data(self, data: Any = None, **options) -> Self:
        if "hole" in options or "radius" in options:
            r = options.get("radius", self.radius)
            options["inner_radius"] = float(r) * float(options.get("hole", self.hole))
        return super().update_data(data, **options)

    # update_data is redefined here, so its animation is declared again
    @override_animate(update_data)
    def _update_data_animation(self, data: Any = None, **kwargs) -> "ChartTransition":
        options = {k: kwargs.pop(k) for k in list(kwargs) if k in self._option_names}
        return ChartTransition(self, data, options=options, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M12 3A9 9 0 0 1 20.6 14.8L16.8 13.6A5 5 0 0 0 12 7Z" fill="#58C4DD"/>'
        '<path d="M20.6 14.8A9 9 0 0 1 5.6 18.4L8.5 15.5A5 5 0 0 0 16.8 13.6Z" fill="#F0AC5F"/>'
        '<path d="M5.6 18.4A9 9 0 0 1 12 3L12 7A5 5 0 0 0 8.5 15.5Z" fill="#83C167"/>'
        '</svg>'
    )


# ---------------------------------------------------------------------------
# Heatmaps
# ---------------------------------------------------------------------------

@init_redirect("Heatmap.from_data", label="From data")
@init_redirect("Heatmap.from_csv", label="From a CSV file", arg_map={"data": "path"})
class Heatmap(ChartBase):
    """
    A grid of cells colored by value: from a matrix, a wide table (row labels in its first
    column), or a long one with `x`, `y` and `value` columns.
    """

    def __init__(
        self,
        data: Annotated[ChartData, Example("[[1, 3, 2], [4, 6, 5], [2, 1, 3]]")],
        x: ColumnName = None,
        y: ColumnName = None,
        value: ColumnName = None,
        width: Length = 5,
        height: Length = 4,
        row_labels: Annotated[Sequence[str], Widget("code")] = (),
        col_labels: Annotated[Sequence[str], Widget("code")] = (),
        colors: Annotated[Optional[Sequence[ManimColor]], Widget("code")] = None,
        value_range: Annotated[Optional[tuple], Widget("code")] = None,
        show_values: Optional[bool] = None,
        number_format: NumberFormat = "auto",
        cell_gap: Length = 0.04,
        title: Optional[PlainText] = None,
        font_size: FontSize = 18,
        text_color: ManimColor = WHITE,
        **kwargs
    ):
        options = _options(locals(), "data")
        super().__init__(**kwargs)
        self._init_chart(data, options)

    def _matrix(self) -> tuple[list[list[Optional[float]]], list[str], list[str]]:
        raw = self._raw
        if raw is None:
            return [], [], []
        if hasattr(raw, "ndim") and not hasattr(raw, "columns") and raw.ndim == 2:
            raw = raw.tolist()
        if isinstance(raw, (list, tuple)) and raw and all(
            isinstance(r, (list, tuple)) and all(v is None or to_number(v) is not None and not isinstance(v, str) for v in r)
            for r in raw
        ):
            mat = [[to_number(v) for v in r] for r in raw]
            return mat, [str(i + 1) for i in range(len(mat))], [str(j + 1) for j in range(max(len(r) for r in mat))]
        table = load_table(raw)
        if self.x and self.y:
            vcol = self.value or next(c for c in table.numeric_columns() if c not in (self.x, self.y))
            cols = list(dict.fromkeys(_category_text(v) for v in table.column(self.x)))
            rows = list(dict.fromkeys(_category_text(v) for v in table.column(self.y)))
            mat = [[None] * len(cols) for _ in rows]
            for r in table.rows:
                mat[rows.index(_category_text(r.get(self.y)))][cols.index(_category_text(r.get(self.x)))] = to_number(r.get(vcol))
            return mat, rows, cols
        numeric = table.numeric_columns()
        label_col = next((c for c in table.columns if c not in numeric), None)
        cols = [c for c in table.columns if c != label_col and c in numeric]
        mat = [[to_number(r.get(c)) for c in cols] for r in table.rows]
        rows = [_category_text(r.get(label_col)) for r in table.rows] if label_col else [str(i + 1) for i in range(len(mat))]
        return mat, rows, cols

    def _build(self):
        W, H = float(self.width), float(self.height)
        mat, rows, cols = self._matrix()
        if self.row_labels:
            rows = [str(r) for r in self.row_labels] + rows[len(self.row_labels):]
        if self.col_labels:
            cols = [str(c) for c in self.col_labels] + cols[len(self.col_labels):]
        n_rows, n_cols = len(mat), max((len(r) for r in mat), default=0)
        flat = [v for r in mat for v in r if v is not None]
        lo, hi = self.value_range if self.value_range else ((min(flat), max(flat)) if flat else (0.0, 1.0))
        if hi <= lo:
            hi = lo + 1.0
        palette = list(self.colors or DEFAULT_HEATMAP_COLORS)
        show_values = self.show_values if self.show_values is not None else n_rows * n_cols <= 100
        cw, ch = W / max(n_cols, 1), H / max(n_rows, 1)
        gap = float(self.cell_gap)
        cells, value_labels, row_mobs, col_mobs = VGroup(), VGroup(), VGroup(), VGroup()
        fs = self.font_size
        for i in range(n_rows):
            for j in range(n_cols):
                v = mat[i][j] if j < len(mat[i]) else None
                x0, y1 = j * cw, H - i * ch
                cell = _box(x0 + gap / 2, x0 + cw - gap / 2, y1 - ch + gap / 2, y1 - gap / 2)
                if v is None:
                    cell.set_fill("#333333", 0.4).set_stroke(width=0)
                else:
                    color = self.color_at(v, lo, hi, palette)
                    cell.set_fill(color, 1.0).set_stroke(width=0)
                    if show_values:
                        lab = _label(format_number(v, self.number_format), fs,
                                     "#111111" if _luminance(color) > 0.55 else WHITE)
                        if lab.get_width() > cw * 0.9:
                            lab.set_width(cw * 0.9)
                        lab.move_to(cell)
                        value_labels.add(lab)
                cells.add(cell)
        for i, name in enumerate(rows[:n_rows]):
            row_mobs.add(_label(name, fs, self.text_color).next_to(_pt(0, H - (i + 0.5) * ch), LEFT, buff=0.15))
        for j, name in enumerate(cols[:n_cols]):
            lab = _label(name, fs, self.text_color).next_to(_pt((j + 0.5) * cw, H), UP, buff=0.15)
            col_mobs.add(lab)
        top = max([H, *(m.get_top()[1] for m in col_mobs if _has_points(m))])
        title = _label(self.title, fs * 1.4, self.text_color, BOLD) if self.title else VGroup()
        if self.title:
            title.move_to(_pt(W / 2, top + 0.2), aligned_edge=DOWN)
        self.cells = cells
        self.value_labels = value_labels
        self.row_label_mobs = row_mobs
        self.col_label_mobs = col_mobs
        self.title_label = title
        self.shape = (n_rows, n_cols)
        self.value_range_used = (lo, hi)
        return [cells, value_labels, row_mobs, col_mobs, title], (W, H)

    @staticmethod
    def color_at(value: float, low: float, high: float, colors: Sequence[ManimColor]) -> str:
        """The color a value has on a scale from `low` to `high` through `colors`."""
        t = float(np.clip((value - low) / (high - low), 0, 1)) if high > low else 0.0
        if len(colors) == 1:
            return colors[0]
        pos = t * (len(colors) - 1)
        k = min(int(pos), len(colors) - 2)
        return interpolate_color(colors[k], colors[k + 1], pos - k)

    def get_cell(self, row: int, col: int) -> Rectangle:
        return self.cells[row * self.shape[1] + col]

    def _creation_animations(self) -> list:
        return [
            FadeIn(VGroup(self.row_label_mobs, self.col_label_mobs, self.title_label)),
            _lagged([FadeIn(c, scale=0.6) for c in self.cells], 0.02),
            FadeIn(self.value_labels),
        ]

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="3" y="3" width="5.6" height="5.6" fill="#1C2541"/><rect x="9.2" y="3" width="5.6" height="5.6" fill="#58C4DD"/><rect x="15.4" y="3" width="5.6" height="5.6" fill="#3A7CA5"/>'
        '<rect x="3" y="9.2" width="5.6" height="5.6" fill="#FFE873"/><rect x="9.2" y="9.2" width="5.6" height="5.6" fill="#3A7CA5"/><rect x="15.4" y="9.2" width="5.6" height="5.6" fill="#58C4DD"/>'
        '<rect x="3" y="15.4" width="5.6" height="5.6" fill="#58C4DD"/><rect x="9.2" y="15.4" width="5.6" height="5.6" fill="#1C2541"/><rect x="15.4" y="15.4" width="5.6" height="5.6" fill="#FFE873"/>'
        '</svg>'
    )


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

@init_redirect("Table.from_data", label="From data")
@init_redirect("Table.from_csv", label="From a CSV file", arg_map={"data": "path"})
class Table(ChartBase):
    """
    Rows and columns of text from data: numbers right-aligned and written with
    `number_format`, a bold header, striped rows.
    """

    def __init__(
        self,
        data: Annotated[ChartData, Example('[["Name", "Score"], ["Ana", 9.5], ["Luis", 8]]')],
        columns: Annotated[Optional[Sequence[str]], Widget("code")] = None,
        col_labels: Annotated[Sequence[str], Widget("code")] = (),
        include_header: bool = True,
        max_rows: Optional[PositiveInt] = None,
        number_format: NumberFormat = "auto",
        font_size: FontSize = 22,
        cell_padding: Length = 0.18,
        max_width: Optional[Length] = None,
        text_color: ManimColor = WHITE,
        header_color: ManimColor = "#2A3B57",
        stripe_color: ManimColor = "#FFFFFF",
        stripe_opacity: Opacity = 0.05,
        line_color: ManimColor = GREY_B,
        **kwargs
    ):
        options = _options(locals(), "data")
        super().__init__(**kwargs)
        self._init_chart(data, options)

    @classmethod
    def from_data(
        cls,
        data: Annotated[Any, Widget("code"), Example('[{"name": "Ana", "score": 9.5}, {"name": "Luis", "score": 8}]')],
        columns: Annotated[Optional[Sequence[str]], Widget("code")] = None,
        **kwargs,
    ):
        """A table of `data`'s `columns` (all of them if not given)."""
        return cls(data, columns=columns, **kwargs)

    @classmethod
    def from_csv(
        cls,
        path: Annotated[ChartFile, Example('"data.csv"')],
        columns: Annotated[Optional[Sequence[str]], Widget("code")] = None,
        **kwargs,
    ):
        """A table of a CSV, TSV or JSON file's `columns`."""
        return cls(path, columns=columns, **kwargs)

    @classmethod
    async def from_data_async(cls, data, columns=None, **kwargs):
        chart = cls.create(data, columns=columns, **kwargs)
        return await chart if inspect.isawaitable(chart) else chart

    @classmethod
    async def from_csv_async(cls, path, columns=None, **kwargs):
        return await cls.from_data_async(path, columns=columns, **kwargs)

    def _cells(self) -> tuple[list[str], list[list[Any]]]:
        raw = self._raw
        if raw is None:
            return [], []
        if _is_flat_numbers(raw):
            table = DataTable(["value"], [{"value": v} for v in raw])
        else:
            table = load_table(raw)
        cols = [str(c) for c in (self.columns or table.columns)]
        rows = [[r.get(c) for c in cols] for r in table.rows]
        if self.max_rows:
            rows = rows[: int(self.max_rows)]
        header = [str(c) for c in self.col_labels] + cols[len(self.col_labels):] if self.col_labels else cols
        return header, rows

    def _build(self):
        header, rows = self._cells()
        fs = self.font_size
        pad = float(self.cell_padding)
        n_cols = len(header)
        numeric_col = [
            all(v is None or (to_number(v) is not None and not isinstance(v, str)) for v in (r[j] for r in rows))
            and any(v is not None for v in (r[j] for r in rows))
            for j in range(n_cols)
        ]
        head_mobs = VGroup(*(_label(h, fs, self.text_color, BOLD) for h in header)) if self.include_header else VGroup()
        row_mobs = VGroup()
        for r in rows:
            cells = VGroup()
            for j, v in enumerate(r):
                text = format_number(v, self.number_format) if numeric_col[j] and v is not None else ("" if v is None else _category_text(v))
                cells.add(_label(text, fs, self.text_color))
            row_mobs.add(cells)
        all_rows = ([head_mobs] if self.include_header else []) + list(row_mobs)
        col_w = [
            max([0.3, *(row[j].get_width() for row in all_rows if j < len(row) and _has_points(row[j]))]) + 2 * pad
            for j in range(n_cols)
        ]
        row_h = max([fs / 48 * 0.5, *(m.get_height() for row in all_rows for m in row if _has_points(m))]) + 2 * pad
        W = sum(col_w)
        H = row_h * len(all_rows)
        xs = np.cumsum([0.0, *col_w])
        for i, row in enumerate(all_rows):
            y = -(i + 0.5) * row_h
            for j, m in enumerate(row):
                if not _has_points(m):
                    m.move_to(_pt(xs[j] + pad, y))
                elif numeric_col[j] and not (self.include_header and i == 0):
                    m.move_to(_pt(xs[j + 1] - pad, y), aligned_edge=RIGHT)
                elif numeric_col[j]:
                    m.move_to(_pt(xs[j + 1] - pad, y), aligned_edge=RIGHT)
                else:
                    m.move_to(_pt(xs[j] + pad, y), aligned_edge=LEFT)
        backgrounds = VGroup()
        lines = VGroup()
        first_body = 1 if self.include_header else 0
        if self.include_header:
            backgrounds.add(_box(0, W, -row_h, 0).set_fill(self.header_color, 1).set_stroke(width=0))
            lines.add(Line(_pt(0, -row_h), _pt(W, -row_h)).set_stroke(self.line_color, width=1.5))
        for i in range(first_body, len(all_rows)):
            if (i - first_body) % 2 == 1:
                backgrounds.add(_box(0, W, -(i + 1) * row_h, -i * row_h)
                                .set_fill(self.stripe_color, float(self.stripe_opacity)).set_stroke(width=0))
        lines.add(Line(_pt(0, -H), _pt(W, -H)).set_stroke(self.line_color, width=1.5))
        parts = [backgrounds, lines, head_mobs, row_mobs]
        if self.max_width and W > float(self.max_width):
            f = float(self.max_width) / W
            for p in parts:
                p.scale(f, about_point=ORIGIN)
            W, H = W * f, H * f
        self.backgrounds = backgrounds
        self.rules = lines
        self.header = head_mobs
        self.rows = row_mobs
        self.shape = (len(rows), n_cols)
        return parts, (W, -H)

    def get_cell(self, row: int, col: int) -> VMobject:
        """The text of a body cell, rows counted from 0 below the header."""
        return self.rows[row][col]

    def get_row(self, row: int) -> VGroup:
        return self.rows[row]

    def get_column(self, col: int, include_header: bool = False) -> VGroup:
        cells = [r[col] for r in self.rows]
        if include_header and len(self.header):
            cells.insert(0, self.header[col])
        return VGroup(*cells)

    def _creation_animations(self) -> list:
        return [
            FadeIn(VGroup(self.backgrounds, self.rules)),
            FadeIn(self.header, shift=0.1 * DOWN),
            _lagged([FadeIn(r, shift=0.1 * UP) for r in self.rows], 0.1),
        ]

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<rect x="2" y="4" width="20" height="4" fill="#2A3B57"/>'
        '<rect x="2" y="12" width="20" height="4" fill="#FFFFFF" fill-opacity="0.12"/>'
        '<path d="M2 8H22M2 20H22M9 4V20" stroke="#BBBBBB" stroke-width="0.8"/>'
        '<path d="M3.5 6H7.5M10.5 6H17M3.5 10H6.5M15 10H20.5M3.5 14H7M16 14H20.5M3.5 18H6M14.5 18H20.5" stroke="#FFFFFF" stroke-width="1.2" stroke-linecap="round"/>'
        '</svg>'
    )


# ---------------------------------------------------------------------------
# Data over time: a bar chart race
# ---------------------------------------------------------------------------

def _race_frames(raw: Any, time: Any, category: Any, value: Any) -> tuple[list, list[str], np.ndarray]:
    """(periods, categories, values[period, category]) of long or wide data over time."""
    if raw is None:
        return [], [], np.zeros((0, 0))
    if isinstance(raw, dict) and raw and all(isinstance(v, dict) for v in raw.values()):
        # {period: {category: value}}
        periods = list(raw.keys())
        cats = list(dict.fromkeys(_category_text(c) for v in raw.values() for c in v))
        cells = {(p, _category_text(c)): to_number(x) for p, v in raw.items() for c, x in v.items()}
    else:
        table = load_table(raw)
        if not table.columns:
            return [], [], np.zeros((0, 0))
        tcol = time if time is not None else table.columns[0]
        if tcol not in table.columns:
            raise ValueError(f"No time column {tcol!r} in {table.columns!r}")
        others = [c for c in table.columns if c != tcol]
        numeric = set(table.numeric_columns())
        long = category is not None or value is not None or not all(c in numeric for c in others)
        periods = list(dict.fromkeys(table.column(tcol)))
        cells: dict = {}
        if long:
            ccol = category if category is not None else next((c for c in others if c not in numeric), None)
            vcol = value if value is not None else next(
                (c for c in others if c in numeric and c != ccol), None)
            if ccol is None or vcol is None:
                raise ValueError(
                    f"Cannot tell the category and value columns of {table.columns!r}: "
                    "give category= and value="
                )
            for col in (ccol, vcol):
                if col not in table.columns:
                    raise ValueError(f"No column {col!r} in {table.columns!r}")
            cats = list(dict.fromkeys(_category_text(c) for c in table.column(ccol)))
            for row in table.rows:
                key = (row.get(tcol), _category_text(row.get(ccol)))
                v = to_number(row.get(vcol))
                if v is not None:
                    cells[key] = (cells.get(key) or 0.0) + v
        else:
            cats = [str(c) for c in others]
            for row in table.rows:
                for c in others:
                    v = to_number(row.get(c))
                    if v is not None:
                        cells[(row.get(tcol), str(c))] = v
    if periods and all(_plain_number(to_number(p)) is not None and not isinstance(p, str) for p in periods):
        periods = sorted(periods, key=lambda p: float(to_number(p)))
    values = np.full((len(periods), len(cats)), np.nan)
    for i, p in enumerate(periods):
        for j, c in enumerate(cats):
            v = cells.get((p, c))
            if v is not None:
                values[i, j] = float(v)
    # A value missing at some period holds the one before it, or 0 before the first
    for j in range(len(cats)):
        last = 0.0
        for i in range(len(periods)):
            if np.isnan(values[i, j]):
                values[i, j] = last
            else:
                last = values[i, j]
    return periods, cats, values


@init_redirect("BarChartRace.from_data", label="From data")
@init_redirect("BarChartRace.from_csv", label="From a CSV file", arg_map={"data": "path"})
class BarChartRace(ChartBase):
    """
    Horizontal bars that race through time: each period's values (years, months...), the
    bars growing, shrinking and changing places as their ranks change, only the top
    `max_bars` shown, values counting and the period written large in a corner. The data
    is long (a row per period and category: `time`, `category` and `value` columns) or wide
    (a row per period, a column per category), or a dict of period -> {category: value}.

        race = BarChartRace.from_csv("population.csv", time="year", category="country",
                                     value="people", max_bars=8)
        self.play(DrawChart(race))
        self.play(race.race(time_per_period=0.5))

    `set_progress(t)` shows any moment, t counting periods from 0 and blending between them;
    `set_period(2005)` shows the moment of a period's value; `follow(tracker)` follows a
    ValueTracker holding the period.
    """

    def __init__(
        self,
        data: Annotated[ChartData, Example('{2000: {"A": 3, "B": 5, "C": 2}, 2010: {"A": 8, "B": 6, "C": 7}}')],
        time: ColumnName = None,
        category: ColumnName = None,
        value: ColumnName = None,
        max_bars: PositiveInt = 8,
        progress: UnsignedFloat = 0.0,
        width: Length = 7,
        height: Length = 4.5,
        colors: Annotated[Any, Widget("code")] = None,
        bar_width_ratio: Proportion = 0.8,
        bar_fill_opacity: Opacity = 0.9,
        number_format: NumberFormat = "integer",
        show_values: bool = True,
        show_period: bool = True,
        period_font_size: Optional[FontSize] = None,
        fixed_scale: bool = False,
        title: Optional[PlainText] = None,
        font_size: FontSize = 20,
        axis_color: ManimColor = GREY_B,
        text_color: ManimColor = WHITE,
        **kwargs
    ):
        options = _options(locals(), "data")
        super().__init__(**kwargs)
        self._frames_key = None
        self._init_chart(data, options)

    @classmethod
    def from_data(
        cls,
        data: Annotated[Any, Widget("code"), Example('[{"year": 2000, "name": "A", "value": 3}, {"year": 2010, "name": "A", "value": 8}]')],
        time: ColumnName = None,
        category: ColumnName = None,
        value: ColumnName = None,
        **kwargs,
    ):
        """A race of `data`: `time`, `category` and `value` name its columns (long data), or
        `time` alone with a column per category (wide data)."""
        return cls(data, time=time, category=category, value=value, **kwargs)

    @classmethod
    def from_csv(
        cls,
        path: Annotated[ChartFile, Example('"data.csv"')],
        time: ColumnName = None,
        category: ColumnName = None,
        value: ColumnName = None,
        **kwargs,
    ):
        """A race of a CSV, TSV or JSON file's columns."""
        return cls.from_data(path, time=time, category=category, value=value, **kwargs)

    @classmethod
    async def from_data_async(cls, data, time=None, category=None, value=None, **kwargs):
        chart = cls.create(data, time=time, category=category, value=value, **kwargs)
        return await chart if inspect.isawaitable(chart) else chart

    @classmethod
    async def from_csv_async(cls, path, time=None, category=None, value=None, **kwargs):
        return await cls.from_data_async(path, time=time, category=category, value=value, **kwargs)

    # -- the data, by period -------------------------------------------------

    def _frames(self) -> tuple[list, list[str], np.ndarray, np.ndarray]:
        """(periods, categories, values, ranks), worked out again only when the data changes."""
        key = (id(self._raw), self.time, self.category, self.value)
        if self._frames_key != key:
            periods, cats, values = _race_frames(self._raw, self.time, self.category, self.value)
            ranks = np.zeros(values.shape)
            for i in range(len(periods)):
                order = sorted(range(len(cats)), key=lambda j: (-values[i, j], j))
                for r, j in enumerate(order):
                    ranks[i, j] = r
            self._frames_cache = (periods, cats, values, ranks)
            self._frames_key = key
        return self._frames_cache

    def get_periods(self) -> list:
        """The periods of the data, in order."""
        return list(self._frames()[0])

    def get_categories(self) -> list[str]:
        """Every category of the data, in the order they first appear."""
        return list(self._frames()[1])

    def get_progress(self) -> float:
        """The moment shown, in periods from the first (1.5 is half way from the second to the third)."""
        return float(self.progress)

    def _numeric_periods(self) -> list[float] | None:
        periods = self._frames()[0]
        if periods and all(not isinstance(p, str) and to_number(p) is not None for p in periods):
            return [float(to_number(p)) for p in periods]
        return None

    def progress_of(self, period: Any) -> float:
        """The progress at which `period` is shown: its index, blended between numeric periods."""
        periods = self._frames()[0]
        nums = self._numeric_periods()
        if nums is not None and _plain_number(to_number(period)) is not None and not isinstance(period, str):
            return float(np.interp(float(to_number(period)), nums, np.arange(len(nums))))
        if period in periods:
            return float(periods.index(period))
        texts = [_category_text(p) for p in periods]
        if str(period) in texts:
            return float(texts.index(str(period)))
        raise ValueError(f"No period {period!r} in {periods!r}")

    def get_period(self) -> Any:
        """The period shown now (the last one passed)."""
        periods = self._frames()[0]
        if not periods:
            return None
        return periods[int(np.clip(math.floor(self.progress + 1e-9), 0, len(periods) - 1))]

    def values_at(self, progress: float) -> dict[str, float]:
        """Every category's value at a moment, blended between periods."""
        vals, _ = self._state_at(progress)
        return dict(zip(self._frames()[1], (float(v) for v in vals)))

    def _state_at(self, progress: float) -> tuple[np.ndarray, np.ndarray]:
        """(values, ranks) at a moment, each blended between the periods either side of it."""
        periods, cats, values, ranks = self._frames()
        n = len(periods)
        if n == 0:
            return np.zeros(len(cats)), np.zeros(len(cats))
        t = float(np.clip(progress, 0, n - 1))
        i = min(int(math.floor(t)), n - 1)
        f = t - i
        if i + 1 >= n or f < 1e-9:
            return values[i].copy(), ranks[i].copy()
        return (
            values[i] + (values[i + 1] - values[i]) * f,
            ranks[i] + (ranks[i + 1] - ranks[i]) * f,
        )

    def _colors(self, cats: list[str]) -> list:
        given = self.colors
        if isinstance(given, dict):
            fallback = _color_list(None, len(cats))
            named = {str(k): c for k, c in given.items()}
            return [named.get(c, fallback[i]) for i, c in enumerate(cats)]
        return _color_list(given, len(cats))

    def _period_text(self, progress: float) -> tuple[str, bool]:
        """(the period as written, whether it is a number to set from glyphs)"""
        periods = self._frames()[0]
        if not periods:
            return "", True
        nums = self._numeric_periods()
        if nums is not None and all(float(x).is_integer() for x in nums):
            # Whole numbers (years) count through those between them
            v = float(np.interp(self.progress, np.arange(len(nums)), nums))
            return str(int(math.floor(v + 1e-6))), True
        k = int(np.clip(math.floor(self.progress + 0.5), 0, len(periods) - 1))
        return _category_text(periods[k]), False

    # -- building, and showing a moment ---------------------------------------

    def _build(self):
        W, H = float(self.width), float(self.height)
        self._frames_key = None   # Rebuilt: the data may have been changed in place
        periods, cats, values, _ = self._frames()
        fs = float(self.font_size)
        colors = self._colors(cats)
        collecting = _COLLECTING.get() is not None
        if collecting:
            # Everything the race will write, made before in the browser
            _collect_number_glyphs(self.number_format, [float(v) for v in values.ravel()[:50]])
            for p in periods:
                _label(_category_text(p), self._period_size(), self.text_color, BOLD)
            for c in "0123456789-.":
                _glyph(c, BOLD)

        axis = Line(_pt(0, 0), _pt(0, H)).set_stroke(self.axis_color, width=2)
        bars = VGroup()
        names = VGroup()
        numbers = VGroup()
        for j, cat in enumerate(cats):
            bar = Rectangle(width=1, height=1)
            bar.set_fill(colors[j], float(self.bar_fill_opacity)).set_stroke(width=0)
            bars.add(bar)
            names.add(_label(cat, fs, self.text_color))
            numbers.add(VGroup(VectorizedPoint()))
        period = VGroup(VectorizedPoint())
        title = _label(self.title, fs * 1.4, self.text_color, BOLD) if self.title else VGroup()
        if self.title:
            title.move_to(_pt(W / 2, H + 0.25), aligned_edge=DOWN)

        self.axis = axis
        self.bars = bars
        self.bar_labels = names
        self.value_labels = numbers
        self.period_label = period
        self.title_label = title
        self.shown_period = ""
        self.shown_values = ()
        self._place_parts(identity=True)
        # The period first, so the bars go over it
        return [period, axis, bars, names, numbers, title], (W, H)

    def _period_size(self) -> float:
        return float(self.period_font_size) if self.period_font_size else 3.2 * float(self.font_size)

    @editor_method(category="Data", animatable=False)
    def set_progress(self, progress: Annotated[UnsignedFloat, Example("1.5")]) -> Self:
        """Shows the moment `progress` periods after the first, blended between periods."""
        self.progress = float(progress)
        self._place_parts()
        return self

    @editor_method(category="Data", animatable=False)
    def set_period(self, period: Annotated[Any, Widget("code"), Example("2005")]) -> Self:
        """Shows the moment of a period: one of the data's, or a number between two numeric ones."""
        return self.set_progress(self.progress_of(period))

    def race(
        self,
        start: Any = None,
        end: Any = None,
        time_per_period: float = 1.0,
        run_time: Optional[float] = None,
        **kwargs
    ) -> "Race":
        """The race played from period `start` to `end` (the first and last when not given)."""
        return Race(self, start=start, end=end, time_per_period=time_per_period, run_time=run_time, **kwargs)

    def _show_followed(self, value: Any, raw: bool) -> None:
        if raw:
            self.set_period(value)
        else:
            self.update_data(value)

    def _place_parts(self, identity: bool = False) -> None:
        """Puts every bar, name and number where the moment `self.progress` has them."""
        periods, cats, _, _ = self._frames()
        if not hasattr(self, "bars") or len(self.bars) != len(cats):
            return
        origin, k = (np.zeros(3), 1.0) if identity else self._placement()

        def world(x: float, y: float) -> np.ndarray:
            return origin + k * _pt(x, y)

        W, H = float(self.width), float(self.height)
        fs = float(self.font_size)
        n_slots = max(min(int(self.max_bars), len(cats)), 1)
        slot = H / n_slots
        thickness = slot * float(self.bar_width_ratio)
        vals, ranks = self._state_at(self.progress)
        if self.fixed_scale:
            top = float(np.max(self._frames()[2])) if len(cats) else 1.0
        else:
            top = float(np.max(vals)) if len(vals) else 1.0
        top = top if top > 0 else 1.0
        # Room for the leader's number after its bar
        length = W * (0.84 if self.show_values else 0.98)
        digit_h = _digit_height(fs)
        texts = []
        for j in range(len(cats)):
            v = float(vals[j])
            r = float(ranks[j])
            # Seen in full within the top max_bars, fading out on the way past the last of them
            seen = float(np.clip(n_slots - r, 0.0, 1.0))
            # Those out of the top wait just below the last place, to slide in from there
            y = H - (min(r, n_slots) + 0.5) * slot
            x1 = max(v, 0.0) / top * length
            x1 = max(x1, 1e-4)
            bar = self.bars[j]
            corners = [(x1, y + thickness / 2), (0, y + thickness / 2), (0, y - thickness / 2),
                       (x1, y - thickness / 2), (x1, y + thickness / 2)]
            bar.set_points_as_corners([world(*c) for c in corners])
            bar.set_fill(opacity=float(self.bar_fill_opacity) * seen)

            name = self.bar_labels[j]
            name.move_to(world(-0.15, y), aligned_edge=RIGHT)
            name.set_opacity(seen)

            text = format_number(v, self.number_format) if self.show_values else ""
            texts.append(text)
            number = self.value_labels[j]
            old = self.shown_values[j] if j < len(self.shown_values) else None
            if text != old:
                number.set_submobjects(_anchored_number(text, 0.9 * fs * k, self.text_color))
            # Its first part marks where its baseline starts
            target = world(x1 + 0.12, y) - np.array([0.0, k * 0.9 * digit_h / 2, 0.0])
            number.shift(target - number[0].get_center())
            number.set_opacity(seen)
        self.shown_values = tuple(texts)

        if self.show_period and periods:
            text, numeric = self._period_text(self.progress)
            if text != self.shown_period:
                size = self._period_size() * k
                if numeric:
                    parts = _anchored_number(text, size, self.text_color, BOLD)
                else:
                    parts = [VectorizedPoint(), _label(text, size, self.text_color, BOLD)]
                    parts[0].move_to(parts[1].get_corner(DOWN + LEFT))
                self.period_label.set_submobjects(parts)
                self.shown_period = text
            # By where its baseline starts, so a number counting does not jiggle
            label = self.period_label
            width = label.get_right()[0] - label[0].get_center()[0]
            label.shift(world(W, 0.06 * H) - np.array([width, 0.0, 0.0]) - label[0].get_center())
            label.set_opacity(0.55)
        else:
            self.period_label.set_submobjects([VectorizedPoint(world(W, 0)), VectorizedPoint(world(W, 0))])
            self.shown_period = ""

    def _creation_animations(self) -> list:
        grows = [
            GrowFromPoint(bar, np.array([self.axis.get_x(), bar.get_y(), 0.0]))
            for bar in self.bars
        ]
        return [
            AnimationGroup(ShowCreation(self.axis), FadeIn(self.title_label)),
            _lagged(grows, 0.05),
            FadeIn(VGroup(self.bar_labels, self.value_labels, self.period_label)),
        ]

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M4 3V20" fill="none" stroke="#BBBBBB" stroke-width="1.3" stroke-linecap="round"/>'
        '<rect x="4.6" y="4" width="15" height="3.2" fill="#83C167"/>'
        '<rect x="4.6" y="9" width="11" height="3.2" fill="#F0AC5F"/>'
        '<rect x="4.6" y="14" width="6.5" height="3.2" fill="#58C4DD"/>'
        '<path d="M14 19.5H21" fill="none" stroke="#FFFFFF" stroke-opacity="0.55" stroke-width="2" stroke-linecap="round"/>'
        '</svg>'
    )


# ---------------------------------------------------------------------------
# Animations
# ---------------------------------------------------------------------------

class DrawChart(AnimationGroup):
    """
    Draws a chart in as suits it: axes first, then bars growing from their baseline,
    lines traced, slices swept out, cells and rows faded in.
    """

    def __init__(
        self,
        chart: ChartBase,
        run_time: Duration = 2.0,
        lag_ratio: Proportion = 0.3,
        **kwargs
    ):
        super().__init__(
            *chart._creation_animations(),
            run_time=run_time,
            lag_ratio=lag_ratio,
            group=chart,
            **kwargs,
        )

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 3V21H21" fill="none" stroke="#BBBBBB" stroke-width="1.3" stroke-linecap="round"/>'
        '<rect x="5.5" y="15" width="3" height="5" fill="#58C4DD"/>'
        '<rect x="10.5" y="9" width="3" height="11" fill="#58C4DD" fill-opacity="0.7"/>'
        '<rect x="15.5" y="17" width="3" height="3" fill="#58C4DD" fill-opacity="0.4"/>'
        '<path d="M17 13V8M15 10L17 8L19 10" fill="none" stroke="#FFFFFF" stroke-width="1.1" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class ChartTransition(AnimationGroup):
    """
    Moves a chart to new data (and options): what `chart.animate.update_data(...)` plays.
    Bars, lines and slices morph into their new shapes, a bar keeping its category so a
    re-sorted chart races; labels whose words change fade from the old to the new.
    """

    def __init__(
        self,
        chart: ChartBase,
        data: Annotated[Any, Widget("code"), Example("[2, 6, 4, 8]")],
        options: Annotated[Optional[dict], Widget("code")] = None,
        run_time: Duration = 1.0,
        **kwargs
    ):
        self.chart = chart
        self.new_data = data
        self.options = dict(options or {})
        target = chart.copy()
        target._data_effect = None
        target.update_data(data, **self.options)
        self.target_chart = target
        self._incoming: list[VMobject] = []
        animations: list = []
        for old, new in zip(chart.submobjects, target.submobjects):
            self._pair(old, new, animations)
        for new in target.submobjects[len(chart.submobjects):]:
            self._appear(new, animations)
        if not animations:
            animations.append(FadeIn(VGroup()))
        super().__init__(*animations, run_time=run_time, group=chart, **kwargs)

    @staticmethod
    def _is_text(mob: VMobject) -> bool:
        return hasattr(mob, "string") or hasattr(mob, "text") and isinstance(getattr(mob, "text"), str)

    @staticmethod
    def _words(mob: VMobject) -> str | None:
        return getattr(mob, "string", None) or getattr(mob, "text", None)

    def _pair(self, old: VMobject, new: VMobject, out: list) -> None:
        if self._is_text(old) or self._is_text(new):
            same = self._is_text(old) and self._is_text(new) and self._words(old) == self._words(new)
            if same:
                out.append(Transform(old, new))
            else:
                self._vanish(old, new, out)
                self._appear(new, out, start=old)
            return
        if old.submobjects and new.submobjects and not old.has_points() and not new.has_points():
            for o, n in zip(old.submobjects, new.submobjects):
                self._pair(o, n, out)
            for o in old.submobjects[len(new.submobjects):]:
                self._vanish(o, None, out)
            for n in new.submobjects[len(old.submobjects):]:
                self._appear(n, out)
            return
        if not _has_points(old) and not _has_points(new):
            return
        out.append(Transform(old, new))

    def _vanish(self, old: VMobject, toward: VMobject | None, out: list) -> None:
        if not _has_points(old):
            return
        gone = old.copy().set_opacity(0)
        if toward is not None and _has_points(toward):
            gone.move_to(toward)
        out.append(Transform(old, gone))

    def _appear(self, new: VMobject, out: list, start: VMobject | None = None) -> None:
        if not _has_points(new):
            return
        self._incoming.append(new)
        # From where what it replaces was, as a number rides along with its bar
        shift = new.get_center() - start.get_center() if start is not None and _has_points(start) else ORIGIN
        out.append(FadeIn(new, shift=shift))

    def begin(self) -> None:
        # What appears is drawn as part of the chart while it moves; the rebuild at the
        # end puts the chart's own parts in place of all of it
        if self._incoming:
            self.chart.add(*self._incoming)
        super().begin()

    def finish(self) -> None:
        super().finish()
        # The chart becomes what it was moved to, parts and all, not just its looks
        self.chart.update_data(self.new_data, **self.options)
    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 3V21H21" fill="none" stroke="#BBBBBB" stroke-width="1.3" stroke-linecap="round"/>'
        '<rect x="5.5" y="9" width="3" height="11" fill="#58C4DD" fill-opacity="0.35"/>'
        '<rect x="5.5" y="14" width="3" height="6" fill="#58C4DD"/>'
        '<rect x="10.5" y="13" width="3" height="7" fill="#58C4DD" fill-opacity="0.35"/>'
        '<rect x="10.5" y="6" width="3" height="14" fill="#58C4DD"/>'
        '<rect x="15.5" y="10" width="3" height="10" fill="#58C4DD"/>'
        '</svg>'
    )


class Race(Animation):
    """
    Plays a BarChartRace through its periods: bars growing and changing places, values
    counting, the period counting in its corner. From `start` to `end` (periods of the
    data, the first and last when not given), `time_per_period` seconds each unless
    `run_time` says otherwise. What `race.race(...)` plays.
    """

    def __init__(
        self,
        chart: BarChartRace,
        start: Annotated[Any, Widget("code")] = None,
        end: Annotated[Any, Widget("code")] = None,
        time_per_period: Duration = 1.0,
        run_time: Optional[Duration] = None,
        rate_func: Callable[[float], float] = linear,
        **kwargs
    ):
        self.chart = chart
        periods = chart.get_periods()
        self.start_progress = chart.progress_of(start) if start is not None else 0.0
        self.end_progress = chart.progress_of(end) if end is not None else float(max(len(periods) - 1, 0))
        if run_time is None:
            run_time = max(abs(self.end_progress - self.start_progress) * float(time_per_period), 1e-3)
        super().__init__(chart, run_time=run_time, rate_func=rate_func, **kwargs)

    def create_starting_mobject(self):
        # Every frame is worked out from the data: nothing to blend from
        return self.mobject

    def interpolate_mobject(self, alpha: float) -> None:
        a = self.rate_func(self.time_spanned_alpha(alpha))
        self.chart.set_progress(self.start_progress + (self.end_progress - self.start_progress) * a)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M4 3V21" fill="none" stroke="#BBBBBB" stroke-width="1.3" stroke-linecap="round"/>'
        '<rect x="4.6" y="5" width="9" height="4" fill="#F0AC5F"/>'
        '<rect x="4.6" y="14" width="14" height="4" fill="#83C167"/>'
        '<path d="M19 12.5V5.5M17 7.5L19 5.5L21 7.5" fill="none" stroke="#FFFFFF" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M15.5 10.5V13M14.3 11.8L15.5 13L16.7 11.8" fill="none" stroke="#FFFFFF" stroke-opacity="0.6" stroke-width="1" stroke-linecap="round" stroke-linejoin="round"/>'
        '</svg>'
    )


class GrowLineChart(AnimationGroup):
    """
    Draws a LineChart (or AreaChart) from left to right, as time goes by: its axes first,
    then each line traced to the right with a dot at its tip and the value there written
    beside it, counting. The dots of the points it passes pop in on the way.
    """

    def __init__(
        self,
        chart: LineChart,
        run_time: Duration = 4.0,
        draw_frame: bool = True,
        show_tip: bool = True,
        show_value: bool = True,
        keep_tip: bool = True,
        tip_radius: Length = 0.08,
        rate_func: Callable[[float], float] = linear,
        **kwargs
    ):
        trace = _TraceLines(chart, show_tip=show_tip, show_value=show_value, keep_tip=keep_tip,
                            tip_radius=tip_radius, rate_func=rate_func)
        animations = [trace]
        if draw_frame:
            frame = chart._frame_animation()
            frame.run_time = 0.2
            trace.run_time = 0.8
            animations = [frame, trace]
        else:
            trace.run_time = 1.0
        super().__init__(*animations, lag_ratio=1.0, run_time=run_time, group=chart, **kwargs)

    editor_thumbnail = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<path d="M3 3V21H21" fill="none" stroke="#BBBBBB" stroke-width="1.3" stroke-linecap="round"/>'
        '<path d="M5 17L9 12L13 14" fill="none" stroke="#58C4DD" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"/>'
        '<path d="M13 14L19 6" fill="none" stroke="#58C4DD" stroke-opacity="0.35" stroke-width="1.4" stroke-dasharray="1.5 1.5" stroke-linecap="round"/>'
        '<circle cx="13" cy="14" r="1.8" fill="#58C4DD"/>'
        '<path d="M15.5 11.5H19.5" fill="none" stroke="#FFFFFF" stroke-width="1.4" stroke-linecap="round"/>'
        '</svg>'
    )


class _TraceLines(Animation):
    """The lines of a LineChart drawn up to a moving x, a dot and a number at each tip."""

    def __init__(self, chart: LineChart, show_tip: bool, show_value: bool, keep_tip: bool,
                 tip_radius: float, rate_func: Callable[[float], float], **kwargs):
        self.chart = chart
        self.show_tip = show_tip
        self.show_value = show_value
        self.keep_tip = keep_tip
        self.tip_radius = tip_radius
        super().__init__(chart, rate_func=rate_func, **kwargs)

    def create_starting_mobject(self):
        return self.mobject

    def begin(self) -> None:
        chart = self.chart
        self.full_lines = [line.copy() for line in chart.lines]
        self.areas = [area.copy() for area in chart.areas]
        ends = [(line.get_start()[0], line.get_end()[0]) for line in self.full_lines if line.get_num_curves() > 0]
        self.x_range = (min(a for a, _ in ends), max(b for _, b in ends)) if ends else (0.0, 1.0)
        colors = _color_list(chart.colors, len(self.full_lines))
        k = chart._scale()
        tips = VGroup()
        if self.show_tip or self.show_value:
            for line, color in zip(self.full_lines, colors):
                dot = Dot(radius=float(self.tip_radius) * k, fill_color=color)
                if not self.show_tip:
                    dot.set_opacity(0)
                number = VGroup(VectorizedPoint())
                number.shown_text = ""
                tips.add(VGroup(dot, number))
        self.tips = tips
        self.number_color = colors
        chart.tips = tips
        chart.add(tips)
        super().begin()

    def _cut(self, line: VMobject, x: float) -> tuple[float, np.ndarray] | None:
        """How much of a line, in proportion of its curves, lies left of x, and the point there."""
        n = line.get_num_curves()
        if n == 0:
            return None
        if x <= line.get_start()[0]:
            return None
        for i in range(n):
            pts = line.get_nth_curve_points(i)
            if pts[-1][0] >= x - 1e-12 or i == n - 1:
                lo, hi = 0.0, 1.0
                for _ in range(30):
                    mid = (lo + hi) / 2
                    if bezier(pts)(mid)[0] < x:
                        lo = mid
                    else:
                        hi = mid
                t = float(np.clip((lo + hi) / 2, 0, 1))
                return (i + t) / n, bezier(pts)(t)
        return None

    def interpolate_mobject(self, alpha: float) -> None:
        chart = self.chart
        a = self.rate_func(self.time_spanned_alpha(alpha))
        x0, x1 = self.x_range
        x = x0 + (x1 - x0) * a
        origin, k = chart._placement()
        start, end = chart.value_range
        H = float(chart.height)
        fs = float(chart.font_size)
        for j, (line, full) in enumerate(zip(chart.lines, self.full_lines)):
            cut = self._cut(full, x) if a > 0 else None
            if a >= 1:
                line.set_points(full.get_points())
                tip_point = full.get_end()
            elif cut is None:
                line.pointwise_become_partial(full, 0, 0)
                tip_point = None
            else:
                line.pointwise_become_partial(full, 0, cut[0])
                tip_point = cut[1]
            if j < len(chart.dots):
                for d in chart.dots[j]:
                    d.set_opacity(1.0 if a > 0 and d.get_center()[0] <= x + 1e-6 else 0.0)
            if j < len(self.tips):
                dot, number = self.tips[j]
                if tip_point is None:
                    dot.set_opacity(0)
                    number.set_opacity(0)
                    continue
                dot.move_to(tip_point)
                dot.set_opacity(1.0 if self.show_tip else 0.0)
                if self.show_value:
                    y_local = (tip_point[1] - origin[1]) / k if k else 0.0
                    value = start + y_local / H * (end - start)
                    text = format_number(value, chart.number_format)
                    if text != number.shown_text:
                        number.set_submobjects(_anchored_number(text, 0.9 * fs * k, self.number_color[j]))
                        number.shown_text = text
                    target = tip_point + np.array([0.15 * k, -_digit_height(0.9 * fs * k) / 2, 0.0])
                    number.shift(target - number[0].get_center())
                    number.set_opacity(1.0)
        for area, full in zip(chart.areas, self.areas):
            area.set_fill(opacity=full.get_fill_opacity() * a)

    def finish(self) -> None:
        super().finish()
        if not self.keep_tip:
            self.chart.remove(self.tips)
