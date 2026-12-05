"""
Types used across manimlib, and what the Visual Editor reads from them.

Every alias here exists at runtime, so a parameter's annotation is enough for the
Visual Editor (manimlib.utils.editor_signatures) to know how to show, edit and
preview it: there is no list of parameters kept anywhere else. An annotation
can carry editor metadata with `Annotated`:

    def __init__(
        self,
        text: CompilableText,                              # compiled, previewed live
        color: ManimColor = WHITE,                         # palette + picker
        fill_opacity: Opacity = 0.0,                       # slider over [0, 1]
        radius: Annotated[float, Range(0, 120, 1)] = 30,   # slider over a range of its own
        mode: Literal["auto", "inward"] = "auto",          # a choice
        points: Annotated[Sequence[Vect3], Example("[LEFT, UP, RIGHT]")] = ...,
    ): ...

`init_redirect` declares the other ways a class is built, ax.get_graph for a
FunctionGraph or load_model for a Mesh3D, and `editor_method` the methods the
editor offers on a mobject.

Annotations in manimlib modules stay strings (from __future__ import annotations)
and are imported for type checkers only, as before:

    if TYPE_CHECKING:
        from manimlib.typing import ManimColor, Opacity
"""
from __future__ import annotations

import re
from typing import Annotated, Any, Callable, Dict, Iterable, Literal, Sequence, Tuple, Union

import numpy as np

try:
    from typing import Self
except ImportError:  # Python < 3.11
    try:
        from typing_extensions import Self
    except ImportError:
        Self = Any  # type: ignore

try:
    from colour import Color
except ImportError:  # pragma: no cover
    Color = str  # type: ignore


# ---------------------------------------------------------------------------
# Editor metadata, for Annotated[...]
# ---------------------------------------------------------------------------

class EditorHint:
    """Base of what an annotation can say to the Visual Editor."""
    __slots__ = ()

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={getattr(self, k)!r}" for k in self.__slots__)
        return f"{type(self).__name__}({fields})"

    def __eq__(self, other: object) -> bool:
        return type(self) is type(other) and all(
            getattr(self, k) == getattr(other, k) for k in self.__slots__
        )

    def __hash__(self) -> int:
        return hash((type(self), tuple(repr(getattr(self, k)) for k in self.__slots__)))


class Widget(EditorHint):
    """
    How a value is edited: "color", "point2", "point3", "angle", "compilable_text",
    "text", "font", "file", "rate_func", "range", "mobject", "code"...
    `options` are passed on to it, e.g. Widget("file", accept=".glb,.gltf,.obj").
    """
    __slots__ = ("kind", "options")

    def __init__(self, kind: str, **options: Any):
        self.kind = kind
        self.options = options


class Range(EditorHint):
    """
    The span a slider covers. Values outside it can still be typed in unless
    `strict`, as a radius of 200 is no error just because the slider stops at 120.
    """
    __slots__ = ("min", "max", "step", "strict")

    def __init__(
        self,
        min: float | None = None,
        max: float | None = None,
        step: float | None = None,
        strict: bool = False,
    ):
        self.min = min
        self.max = max
        self.step = step
        self.strict = strict


class Bounds(EditorHint):
    """
    Limits a value may never cross, unlike a Range's slider span: a radius is not
    negative, however far its slider goes. Either end may be left open (None);
    `exclusive` keeps the limits themselves out, as a font size of 0 is no size.
    The editor clamps what is typed to them and does not preview what crosses them.
    """
    __slots__ = ("lower", "upper", "exclusive")

    def __init__(self, lower: float | None = None, upper: float | None = None, exclusive: bool = False):
        self.lower = lower
        self.upper = upper
        self.exclusive = exclusive


class OneOf(EditorHint):
    """
    Parameters that cannot be set together: those of one signature sharing a group are
    either/or, file_name and svg_string say, or names of one thing (t2c and text2color).
    Setting one in the editor drops the others, and a call setting two is not previewed.
    """
    __slots__ = ("group",)

    def __init__(self, group: str):
        self.group = group


class Kwargs(EditorHint):
    """
    A dict of keyword arguments handed on to `target`, a class or a function, given as
    itself or by its dotted path ("manimlib.mobject.number_line.NumberLine"): its keys
    are `target`'s parameters, typed as there, so the editor shows each with its own
    widget. `exclude` leaves out those the receiver passes itself, which would arrive
    twice (Axes gives each NumberLine its x_range and width); `include` keeps only some.
    """
    __slots__ = ("target", "exclude", "include")

    def __init__(self, target: Any, exclude: Iterable[str] = (), include: Iterable[str] | None = None):
        self.target = target
        self.exclude = tuple(exclude)
        self.include = tuple(include) if include is not None else None


class Example(EditorHint):
    """Python source the editor writes for a required value when one is inserted."""
    __slots__ = ("source",)

    def __init__(self, source: str):
        self.source = source


class Hidden(EditorHint):
    """A parameter the editor does not show: internal plumbing, not a look."""
    __slots__ = ()


class Label(EditorHint):
    """What the editor calls a parameter, if not its name."""
    __slots__ = ("text",)

    def __init__(self, text: str):
        self.text = text


HIDDEN = Hidden()


# ---------------------------------------------------------------------------
# Construction redirects and editor methods
# ---------------------------------------------------------------------------

class InitRedirect:
    """
    Another way a class is built than calling it, which the editor offers as a
    choice and recognizes in code.

    via: "Receiver.method" for a method of a mobject in the scene, as
        "CoordinateSystem.get_graph" builds a FunctionGraph on axes; or the name of a
        function in manimlib, as "load_model".
    label: what the choice is called
    arg_map: {class parameter: redirect parameter}, for what is the same value under
        another name, as a Mesh3D's source is load_model's path
    exclude: parameters of the class that the redirect sets itself, and so cannot be
        passed through its **kwargs
    kwargs_to: the class the redirect's **kwargs are passed on to, the decorated one
        unless given
    """
    __slots__ = ("via", "label", "arg_map", "exclude", "kwargs_to", "owner")

    def __init__(
        self,
        via: str,
        label: str = "",
        arg_map: dict[str, str] | None = None,
        exclude: Iterable[str] = (),
        kwargs_to: str | None = None,
    ):
        self.via = via
        self.label = label or via
        self.arg_map = dict(arg_map or {})
        self.exclude = tuple(exclude)
        self.kwargs_to = kwargs_to
        self.owner: str | None = None

    @property
    def receiver(self) -> str | None:
        """The class whose instances have the method, None for a function."""
        return self.via.rsplit(".", 1)[0] if "." in self.via else None

    @property
    def callable_name(self) -> str:
        return self.via.rsplit(".", 1)[-1]

    def __repr__(self) -> str:
        return f"InitRedirect({self.via!r}, owner={self.owner!r})"


def init_redirect(
    via: str,
    label: str = "",
    arg_map: dict[str, str] | None = None,
    exclude: Iterable[str] = (),
    kwargs_to: str | None = None,
) -> Callable[[type], type]:
    """
    Class decorator declaring an InitRedirect, see there. Stacks, and is not
    inherited: a subclass of FunctionGraph is not what ax.get_graph builds.
    """
    def decorate(cls: type) -> type:
        redirect = InitRedirect(via, label, arg_map, exclude, kwargs_to)
        redirect.owner = cls.__name__
        own = list(cls.__dict__.get("__init_redirects__", ()))
        own.insert(0, redirect)
        cls.__init_redirects__ = tuple(own)
        return cls
    return decorate


def editor_method(
    func: Callable | None = None,
    *,
    category: str = "Methods",
    animatable: bool = True,
    label: str = "",
) -> Callable:
    """
    Marks a mobject method the editor offers, built from its signature: applied
    at once, previewed live, or as `mob.animate.method(...)` when `animatable`.
    """
    def mark(f: Callable) -> Callable:
        f.__editor_method__ = {
            "category": category,
            "animatable": animatable,
            "label": label or f.__name__,
        }
        return f
    if func is not None:
        return mark(func)
    return mark


def editor_factory(kind: str, category: str = "", **flags: Any) -> Callable[[Callable], Callable]:
    """
    Marks a function that stands for a class the editor lists, its parameters
    read from the function's signature: DepthOfField makes its class on first use,
    the VFX module being heavy to import. `kind` is "mobject", "animation" or
    "vfx"; `flags` are what the class itself would say, frame_only=True say.
    """
    def mark(f: Callable) -> Callable:
        f.__editor_factory__ = {"kind": kind, "category": category, **flags}
        return f
    return mark


# ---------------------------------------------------------------------------
# Arrays
# ---------------------------------------------------------------------------

# These are various alternate names for np.ndarray meant to specify certain
# shapes. Nothing checks those shapes at runtime; the names are there for
# readability, type checkers and the editor.
try:
    FloatArray = np.ndarray[int, np.dtype[np.float64]]
except TypeError:  # pragma: no cover, older numpy
    FloatArray = np.ndarray

Vect2 = Annotated[FloatArray, Literal[2], Widget("point2")]
Vect3 = Annotated[FloatArray, Literal[3], Widget("point3")]
Vect4 = Annotated[FloatArray, Literal[4], Widget("code")]
VectN = Annotated[FloatArray, Literal["N"], Widget("code")]
Matrix3x3 = Annotated[FloatArray, Literal[3, 3], Widget("code")]
VectArray = Annotated[FloatArray, Literal["N", 1], Widget("code")]
Vect2Array = Annotated[FloatArray, Literal["N", 2], Widget("code")]
Vect3Array = Annotated[FloatArray, Literal["N", 3], Widget("code")]
Vect4Array = Annotated[FloatArray, Literal["N", 4], Widget("code")]
VectNArray = Annotated[FloatArray, Literal["N", "M"], Widget("code")]

# A point as written in a scene: an array, a list, or ORIGIN + 2 * UP
Point2D = Annotated[Union[FloatArray, Sequence[float]], Widget("point2")]
Point3D = Annotated[Union[FloatArray, Sequence[float]], Widget("point3")]
# A direction, UP, DL or OUT, as much as a point
Direction = Annotated[Union[FloatArray, Sequence[float]], Widget("point3", directions=True)]


# ---------------------------------------------------------------------------
# Values with a meaning
# ---------------------------------------------------------------------------

ManimColor = Annotated[Union[str, Color, None], Widget("color")]
# An RGB(A) triple of floats in [0, 1], or anything a ManimColor is
RGBColor = Annotated[Union[Sequence[float], str, Color, None], Widget("color", rgb=True)]

# Radians; the editor shows degrees and writes `x * DEG`
Angle = Annotated[float, Widget("angle")]
Opacity = Annotated[float, Bounds(0.0, 1.0), Range(0.0, 1.0, 0.01, strict=True)]
# Numbers that cannot be negative: radii, widths, heights, depths, counts...
UnsignedFloat = Annotated[float, Bounds(0.0)]
UnsignedInt = Annotated[int, Bounds(0)]
# ...and those that cannot be zero either
PositiveFloat = Annotated[float, Bounds(0.0, exclusive=True)]
PositiveInt = Annotated[int, Bounds(1), Range(1, 64, 1)]
# A part of a whole, as a lag_ratio or a proportion along a path
Proportion = Annotated[float, Bounds(0.0), Range(0.0, 1.0, 0.01)]
# A size in scene units
Length = Annotated[float, Bounds(0.0), Range(0.0, 8.0, 0.05)]
StrokeWidth = Annotated[float, Bounds(0.0), Range(0.0, 16.0, 0.25)]
FontSize = Annotated[float, Bounds(0.0, exclusive=True), Range(6.0, 144.0, 1.0)]
# Seconds
Duration = Annotated[float, Bounds(0.0), Range(0.0, 10.0, 0.05)]

# Source a mobject compiles, Typst, LaTeX, Pango markup or code; the editor
# previews it live when it compiles and keeps what was there when it does not
CompilableText = Annotated[str, Widget("compilable_text")]
# Words shown as they are
PlainText = Annotated[str, Widget("text")]
FontName = Annotated[str, Widget("font")]
FilePath = Annotated[str, Widget("file")]
ImagePath = Annotated[str, Widget("file", accept=".png,.jpg,.jpeg,.webp,.gif")]
VideoPath = Annotated[str, Widget("file", accept=".mp4,.webm,.mov,.gif")]
SVGPath = Annotated[str, Widget("file", accept=".svg")]
ModelPath = Annotated[str, Widget("file", accept=".glb,.gltf,.obj,.stl,.ply")]

RateFunction = Annotated[Callable[[float], float], Widget("rate_func")]
PathFunction = Annotated[Callable[..., Any], Widget("code")]

# Abbreviations for common types
RangeSpecifier = Annotated[
    Union[Tuple[float, float, float], Tuple[float, float]],
    Widget("range"),
]

Span = tuple[int, int]
SingleSelector = Union[
    str,
    re.Pattern,
    tuple[Union[int, None], Union[int, None]],
]
Selector = Annotated[Union[SingleSelector, Iterable[SingleSelector]], Widget("code")]

UniformDict = Dict[str, Union[float, bool, np.ndarray, tuple]]

# A node of a path drawn as with a pen tool: an anchor alone, a corner; or the anchor with the
# handles of the curves meeting there, (anchor, handle_in, handle_out), None keeping a side straight
PathNode = Union[
    Sequence[float],
    Tuple[Sequence[float], Union[Sequence[float], None], Union[Sequence[float], None]],
]

# A Scene class (not an instance), such as another scene of the same file a VideoMobject plays
SceneClass = Annotated[type, Widget("scene_class"), Example("OtherScene")]

# Configs: keyword arguments for what a mobject builds of its parts, typed by that part's
# own signature (see Kwargs)
_NUMBER_LINE = "manimlib.mobject.number_line.NumberLine"
# For one axis of an Axes, which hands each NumberLine its range and length itself
AxisConfig = Annotated[Dict[str, Any], Kwargs(_NUMBER_LINE, exclude=("x_range", "width"))]
# For every axis of an Axes at once, which also sets unit_size from its own parameter
AxesConfig = Annotated[Dict[str, Any], Kwargs(_NUMBER_LINE, exclude=("x_range", "width", "unit_size"))]
NumberLineConfig = Annotated[Dict[str, Any], Kwargs(_NUMBER_LINE)]
ArrowTipConfig = Annotated[Dict[str, Any], Kwargs("manimlib.mobject.geometry.ArrowTip")]
# A number made by something that gives it its value itself
DecimalNumberConfig = Annotated[Dict[str, Any], Kwargs("manimlib.mobject.numbers.DecimalNumber", exclude=("number",))]
# How lines are stroked, as VMobject.set_stroke takes it
StrokeStyle = Annotated[Dict[str, Any], Kwargs(
    "manimlib.mobject.types.vectorized_mobject.VMobject.set_style",
    include=("stroke_color", "stroke_width", "stroke_opacity"),
)]


__all__ = [
    # editor metadata
    "EditorHint", "Widget", "Range", "Bounds", "OneOf", "Kwargs", "Example", "Hidden", "HIDDEN", "Label",
    "InitRedirect", "init_redirect", "editor_method", "editor_factory",
    # typing re-exports used in annotations
    "Annotated", "Literal", "Self",
    # arrays
    "FloatArray", "Vect2", "Vect3", "Vect4", "VectN", "Matrix3x3",
    "VectArray", "Vect2Array", "Vect3Array", "Vect4Array", "VectNArray",
    "Point2D", "Point3D", "Direction",
    # values
    "ManimColor", "RGBColor", "Angle", "Opacity", "Proportion", "Length",
    "StrokeWidth", "FontSize", "Duration", "PositiveInt", "PositiveFloat", "UnsignedInt", "UnsignedFloat",
    "CompilableText", "PlainText", "FontName", "FilePath", "ImagePath",
    "VideoPath", "SVGPath", "ModelPath", "RateFunction", "PathFunction",
    "RangeSpecifier", "Span", "SingleSelector", "Selector", "UniformDict",
    "PathNode", "SceneClass",
    # configs
    "AxisConfig", "AxesConfig", "NumberLineConfig", "ArrowTipConfig", "DecimalNumberConfig", "StrokeStyle",
]
