"""
The parsed form of an SVG document, as datacut reads it: the elements svgelements' SVG.parse
would make, by the same names and with the same values, worked out natively by
datacut_native.parse_svg, see native/src/svg.

Only what datacut reads of svgelements' objects is here: the kinds of elements and the order
elements() hands them over in, their ids, styles and transforms, the geometry of shapes, and
for paths their segments and d(). Every number is the one svgelements would have computed,
to the last bit; tests/test_svg_parse.py holds the two against each other.
"""
from __future__ import annotations

import math

try:
    import datacut_native as _native
except ImportError as e:
    raise ImportError(
        "datacut parses SVG (and so Typst, LaTeX and text) with its native extension, "
        "datacut_native, which is not installed: `pip install datacut-native`, or build it "
        "from native/ (see native/README.md)"
    ) from e

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Any, Iterator


class Point(object):
    __slots__ = ("x", "y")

    def __init__(self, x: float, y: float):
        self.x = x
        self.y = y

    def __iter__(self) -> Iterator[float]:
        yield self.x
        yield self.y

    def __getitem__(self, i: int) -> float:
        return (self.x, self.y)[i]

    def __len__(self) -> int:
        return 2

    def __repr__(self) -> str:
        return f"Point({self.x!r},{self.y!r})"

    def __imul__(self, matrix: Matrix) -> Point:
        self.x, self.y = _native.point_times((self.x, self.y), matrix.tuple())
        return self


def _point(p: tuple | None) -> Point | None:
    return None if p is None else Point(*p)


class Angle(float):
    @property
    def as_radians(self) -> float:
        return float(self)

    @property
    def as_degrees(self) -> float:
        return self * 360.0 / math.tau


class Matrix(object):
    def __init__(self, *components):
        self.a, self.b, self.c, self.d, self.e, self.f = 1.0, 0.0, 0.0, 1.0, 0.0, 0.0
        if len(components) == 1 and isinstance(components[0], str):
            if components[0]:
                self.a, self.b, self.c, self.d, self.e, self.f = _native.parse_transform(components[0])
        elif len(components) == 1:
            self.a, self.b, self.c, self.d, self.e, self.f = components[0]
        elif len(components) == 6:
            self.a, self.b, self.c, self.d, self.e, self.f = components

    def tuple(self) -> tuple:
        return (self.a, self.b, self.c, self.d, self.e, self.f)

    @property
    def determinant(self) -> float:
        return self.a * self.d - self.c * self.b

    def inverse(self) -> Matrix:
        self.a, self.b, self.c, self.d, self.e, self.f = _native.matrix_inverse(self.tuple())
        return self

    def is_identity(self) -> bool:
        return self.tuple() == (1, 0, 0, 1, 0, 0)

    def __repr__(self) -> str:
        return "Matrix(%r, %r, %r, %r, %r, %r)" % self.tuple()


class Color(object):
    def __init__(self, hexrgb: str | None, opacity: float | None):
        self.hexrgb = hexrgb
        self.opacity = opacity

    @property
    def value(self):
        return None if self.hexrgb is None else self.hexrgb


# Elements --------------------------------------------------------------------------------

class SVGElement(object):
    def __init__(self):
        self.id = None
        self.values = {}


class Transformable(object):
    pass


class GraphicObject(object):
    pass


class Group(SVGElement, Transformable, list):
    def __init__(self):
        SVGElement.__init__(self)
        list.__init__(self)


class Use(SVGElement, Transformable, list):
    def __init__(self):
        SVGElement.__init__(self)
        list.__init__(self)


class Desc(SVGElement):
    pass


class Title(SVGElement):
    pass


class _Hidden(SVGElement, list):
    pass


class Shape(SVGElement, GraphicObject, Transformable):
    def _set_style(self, style: tuple) -> None:
        if len(style) >= 8:
            id_, transform, apply, fill, stroke, stroke_width, values_transform, fill_url = style[:8]
        else:
            id_, transform, apply, fill, stroke, stroke_width, values_transform = style
            fill_url = None
        self.id = id_
        self.transform = Matrix(transform)
        self.apply = apply
        self.fill = None if fill is None else Color(*fill)
        self.stroke = None if stroke is None else Color(*stroke)
        self.stroke_width = stroke_width
        self.fill_url = fill_url
        self.values = {} if values_transform is None else {"transform": values_transform}


class Text(SVGElement, GraphicObject, Transformable):
    pass


class Image(SVGElement, GraphicObject, Transformable):
    pass


# Path segments -----------------------------------------------------------------------------

class PathSegment(object):
    def __init__(self, start, end, relative, smooth):
        self.start = _point(start)
        self.end = _point(end)
        self.relative = relative
        self.smooth = smooth


class Move(PathSegment):
    pass


class Linear(PathSegment):
    pass


class Close(Linear):
    pass


class Line(Linear):
    pass


class Curve(PathSegment):
    pass


class QuadraticBezier(Curve):
    def __init__(self, start, end, relative, smooth, control):
        super().__init__(start, end, relative, smooth)
        self.control = _point(control)


class CubicBezier(Curve):
    def __init__(self, start, end, relative, smooth, control1, control2):
        super().__init__(start, end, relative, smooth)
        self.control1 = _point(control1)
        self.control2 = _point(control2)


class Arc(Curve):
    def __init__(self, start, end, relative, smooth, arc):
        super().__init__(start, end, relative, smooth)
        center, prx, pry, sweep = arc
        self.center = Point(*center)
        self.prx = Point(*prx)
        self.pry = Point(*pry)
        self.sweep = sweep
        self._owner = None

    def _measures(self) -> tuple:
        return _native.arc_measures(
            tuple(self.center), tuple(self.prx), tuple(self.pry), tuple(self.start)
        )

    def get_start_t(self) -> float:
        return self._measures()[0]

    @property
    def rx(self) -> float:
        return self._measures()[1]

    @property
    def ry(self) -> float:
        return self._measures()[2]

    def get_rotation(self) -> Angle:
        return Angle(self._measures()[3])

    def __imul__(self, matrix: Matrix) -> Arc:
        for p in (self.start, self.center, self.end, self.prx, self.pry):
            if p is not None:
                p *= matrix
        if matrix.determinant < 0:
            self.sweep = -self.sweep
        if self._owner is not None:
            self._owner._d = None
        return self

    def _tuple(self) -> tuple:
        return (5, self.relative, self.smooth, tuple(self.start), tuple(self.end), None, None,
                (tuple(self.center), tuple(self.prx), tuple(self.pry), self.sweep))


def _segment(t: tuple) -> PathSegment:
    code, relative, smooth, start, end, c1, c2, arc = t
    if code == 0:
        return Move(start, end, relative, smooth)
    if code == 1:
        return Close(start, end, relative, smooth)
    if code == 2:
        return Line(start, end, relative, smooth)
    if code == 3:
        return QuadraticBezier(start, end, relative, smooth, c1)
    if code == 4:
        return CubicBezier(start, end, relative, smooth, c1, c2)
    return Arc(start, end, relative, smooth, arc)


class Path(Shape):
    """
    A path's segments, made only if something walks them, see native_trace_input; and d(),
    worked out again where something moved one of its arcs, as svgelements would
    """

    def __init__(self, style: tuple, segments: list, d: str, trace: tuple | None):
        Shape.__init__(self)
        self._set_style(style)
        self._raw = segments
        self._segments = None
        self._d = d
        self.native_trace_input = trace

    def _built(self) -> list:
        if self._segments is None:
            self._segments = [_segment(t) for t in self._raw]
            for s in self._segments:
                if isinstance(s, Arc):
                    s._owner = self
        return self._segments

    def __iter__(self):
        return iter(self._built())

    def __len__(self) -> int:
        return len(self._raw)

    def __getitem__(self, i):
        return self._built()[i]

    def d(self) -> str:
        if self._d is None:
            self._d = _native.svg_d_of([_seg_tuple(s) for s in self._built()])
        return self._d


def _seg_tuple(s: PathSegment) -> tuple:
    if isinstance(s, Arc):
        return s._tuple()
    t = lambda p: None if p is None else tuple(p)
    code = {Move: 0, Close: 1, Line: 2, QuadraticBezier: 3, CubicBezier: 4}[type(s)]
    c1 = getattr(s, "control", None) or getattr(s, "control1", None)
    c2 = getattr(s, "control2", None)
    return (code, s.relative, s.smooth, t(s.start), t(s.end), t(c1), t(c2), None)


class Rect(Shape):
    def __init__(self, style, fields):
        Shape.__init__(self)
        self._set_style(style)
        self.x, self.y, self.width, self.height, self.rx, self.ry = fields


class _RoundShape(Shape):
    def __init__(self, style, fields):
        Shape.__init__(self)
        self._set_style(style)
        self.cx, self.cy, self.rx, self.ry = fields


class Ellipse(_RoundShape):
    pass


class Circle(_RoundShape):
    pass


class SimpleLine(Shape):
    def __init__(self, style, fields):
        Shape.__init__(self)
        self._set_style(style)
        self.x1, self.y1, self.x2, self.y2 = fields


class _Polyshape(Shape):
    def __init__(self, style, points):
        Shape.__init__(self)
        self._set_style(style)
        self.points = [Point(*p) for p in points]

    def __iter__(self):
        return iter(self.points)

    def __len__(self) -> int:
        return len(self.points)


class Polyline(_Polyshape):
    pass


class Polygon(_Polyshape):
    pass


_BARE = {
    "svg": None,  # filled in below, SVG being defined after
    "group": Group,
    "use": Use,
    "hidden": _Hidden,
    "element": SVGElement,
    "text": Text,
    "image": Image,
    "desc": Desc,
    "title": Title,
}
_SHAPES = {
    "rect": Rect,
    "circle": Circle,
    "ellipse": Ellipse,
    "line": SimpleLine,
    "polyline": Polyline,
    "polygon": Polygon,
}


class SVG(Group):
    def __init__(self):
        Group.__init__(self)
        self.objects = {}
        self.gradients = {}
        self._order = []
        self._text = ""

    def elements(self):
        return iter(self._order)

    def bbox(self):
        return _native.svg_bbox(self._text)

    @staticmethod
    def parse(source) -> SVG:
        data = source.read() if hasattr(source, "read") else source
        if isinstance(data, bytes):
            data = data.decode("utf-8")
        parsed = _native.parse_svg(data)
        if len(parsed) >= 4:
            raw, order, objects, raw_gradients = parsed[:4]
        else:
            raw, order, objects = parsed
            raw_gradients = []
        made = []
        for t in raw:
            kind = t[0]
            if kind == "path":
                made.append(Path(t[1], t[2], t[3], t[4]))
            elif kind in _SHAPES:
                made.append(_SHAPES[kind](t[1], t[2]))
            else:
                element = SVG() if kind == "svg" else _BARE[kind]()
                element.id = t[1]
                made.append(element)
        if not order:
            raise ValueError("svg without a root element")
        root = made[order[0]]
        if isinstance(root, SVG):
            root._text = data
            root._order = [made[i] for i in order]
            root.objects = {key: (None if i is None else made[i]) for key, i in objects}
            root.gradients = {g[0]: g for g in raw_gradients}
        return root
