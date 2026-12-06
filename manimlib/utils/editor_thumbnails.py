"""
Thumbnails for the Visual Editor's shelf: every mobject, animation and VFX says how it looks
with its own `editor_thumbnail` class attribute, SVG markup (a VFX made by a function, as a
function attribute). A project's classes do the same to be shown their way.

What is in those attributes is drawn from the things themselves, here: a class is built as
the editor would insert it (its required arguments from their Examples, see
editor_signatures, or the arguments its own `editor_thumbnail_args` / `editor_thumbnail_kwargs`
give, for what its Examples make too small to read at 24 pixels), and its curves are traced into a small SVG,
in its own colors. A 3D one
is seen from above and aside, a surface as the grid it samples, anything without curves (a
mesh, a cloud of dots) as the outline of its points. An animation is shown as frames of it
playing, a VFX rendered on a few shapes.

examples/scripts/generate_thumbnails.py draws those manimlib's classes lack and writes them
into their source, and exports them all to examples/docs/mobject_thumbnails.json for the
shelf. A project's class without one is drawn when the editor first shows it.
"""
from __future__ import annotations

import asyncio
import json
import math
from typing import Any

import numpy as np

SIZE = 24
PAD = 2.0
# The most a dot or a point is magnified (pixels per unit in a 24 pixel box): a dot of 0.16
# units is drawn a few pixels wide, as a dot, not blown up to the size of a circle
DOT_MAX_SCALE = 36.0
# Seen as a ThreeDScene sees by default, about
_PHI = 70 * math.pi / 180
_THETA = -55 * math.pi / 180


def _rotation() -> np.ndarray:
    ct, st = math.cos(_THETA), math.sin(_THETA)
    cp, sp = math.cos(_PHI), math.sin(_PHI)
    rz = np.array([[ct, -st, 0], [st, ct, 0], [0, 0, 1]])
    # The camera tilts back by phi, so the scene turns by -phi: up (+z) stays up on the screen
    rx = np.array([[1, 0, 0], [0, cp, sp], [0, -sp, cp]])
    return rx @ rz


def _is_3d(mob: Any) -> bool:
    from manimlib.mobject.types.vectorized_mobject import VMobject
    pts = [sm.get_points() for sm in mob.get_family() if len(sm.get_points())]
    if not pts:
        return False
    allp = np.vstack(pts)
    depth = float(np.ptp(allp[:, 2]))
    span = float(max(np.ptp(allp[:, 0]), np.ptp(allp[:, 1]), 1e-6))
    non_v = any(not isinstance(sm, VMobject) and len(sm.get_points()) for sm in mob.get_family())
    return depth > 0.05 * span or (non_v and depth > 1e-6)


def _hex_and_opacity(color: Any, opacity: Any = 1.0) -> tuple[str, float]:
    from manimlib.utils.color import color_to_hex
    try:
        hex_ = color_to_hex(color) if not isinstance(color, str) or not color.startswith("#") else color
    except Exception:
        hex_ = "#FFFFFF"
    try:
        op = float(np.atleast_1d(opacity)[0])
    except Exception:
        op = 1.0
    return str(hex_)[:7], max(0.0, min(1.0, op))


def _hull(points: np.ndarray) -> np.ndarray:
    """Convex hull of 2D points, counterclockwise (Andrew's monotone chain)."""
    pts = sorted({(round(float(x), 4), round(float(y), 4)) for x, y in points})
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _shapes(mob: Any, project, every: int = 1) -> list[dict[str, Any]]:
    """
    What to draw, in scene units projected to 2D: paths, polylines and outlines; of each
    `every`-th part only, when there are too many to draw them all small.
    """
    from manimlib.mobject.types.vectorized_mobject import VMobject
    from manimlib.mobject.types.surface import Surface
    shapes: list[dict[str, Any]] = []
    family = mob.get_family() if every <= 1 else [
        sm for part in [mob.copy().set_submobjects([]), *mob.submobjects[::every]] for sm in part.get_family()
    ]
    for sm in family:
        pts = sm.get_points()
        if not len(pts):
            continue
        if isinstance(sm, VMobject):
            fill, fop = _hex_and_opacity(sm.get_fill_color(), sm.get_fill_opacity())
            stroke, sop = _hex_and_opacity(sm.get_stroke_color(), sm.get_stroke_opacity())
            width = float(np.atleast_1d(sm.get_stroke_width())[0]) if len(np.atleast_1d(sm.get_stroke_width())) else 0.0
            subpaths = []
            for sp in sm.get_subpaths():
                if len(sp) < 3:
                    continue
                subpaths.append((project(sp), bool(np.allclose(sp[0], sp[-1], atol=1e-6))))
            if subpaths:
                shapes.append({"kind": "path", "subpaths": subpaths, "fill": fill, "fill_opacity": fop,
                               "stroke": stroke, "stroke_opacity": sop if width > 0 else 0.0,
                               "stroke_width": width})
        elif isinstance(sm, Surface):
            res = tuple(int(r) for r in np.atleast_1d(getattr(sm, "initial_resolution", (0, 0)))[:2])
            color, op = _hex_and_opacity(sm.get_color() if hasattr(sm, "get_color") else "#FFFFFF",
                                         sm.get_opacity() if hasattr(sm, "get_opacity") else 1.0)
            if len(res) == 2 and res[0] * res[1] == len(pts):
                grid = project(pts).reshape(res[0], res[1], 2)
                seen = _facing(pts, res, getattr(project, "rotation", None))
                shapes.append({"kind": "outline", "points": _hull(grid.reshape(-1, 2)), "fill": color, "fill_opacity": 0.35 * max(op, 0.3)})
                for i in np.linspace(0, res[0] - 1, 7).astype(int):
                    shapes += _visible_runs(grid[i, :, :], seen[i, :], color)
                for j in np.linspace(0, res[1] - 1, 7).astype(int):
                    shapes += _visible_runs(grid[:, j, :], seen[:, j], color)
            else:
                shapes.append({"kind": "outline", "points": _hull(project(pts)), "fill": color, "fill_opacity": 0.6})
        else:
            from manimlib.mobject.types.dot_cloud import DotCloud
            try:
                color, op = _hex_and_opacity(sm.get_color(), sm.get_opacity())
            except Exception:
                color, op = "#94A3B8", 1.0
            p2 = project(pts)
            hull = _hull(p2) if len(p2) >= 3 and not isinstance(sm, DotCloud) else []
            if len(hull) >= 3:
                # A few vertices of a mesh: the shape they span
                shapes.append({"kind": "outline", "points": hull, "fill": color, "fill_opacity": max(op, 0.6)})
            elif len(p2) <= 12:
                radius = float(getattr(sm, "radius", 0.08) or 0.08)
                for p in p2:
                    shapes.append({"kind": "dot", "point": p, "radius": radius, "fill": color})
            else:
                shapes.append({"kind": "outline", "points": _hull(p2), "fill": color, "fill_opacity": max(op, 0.35)})
    return shapes


def _facing(pts: np.ndarray, res: tuple[int, int], rot: np.ndarray | None) -> np.ndarray:
    """
    Which samples of a surface grid face the viewer: of a closed one (a sphere, a torus) the
    near side only, so its far side's lines do not cross the near side's; an open one (a sheet)
    is seen whole.
    """
    g = np.asarray(pts, dtype=float)
    if rot is not None:
        g = g @ rot.T
    g = g.reshape(res[0], res[1], 3)
    if min(res) < 3:
        return np.ones(res, dtype=bool)
    normal = np.cross(np.gradient(g, axis=0), np.gradient(g, axis=1))
    length = np.linalg.norm(normal, axis=-1)
    nz = np.where(length > 1e-9, normal[..., 2] / np.maximum(length, 1e-9), 0.0)
    # Which way is out: the side the normals point away from the middle to
    outward = np.sign(float(((normal * (g - g.reshape(-1, 3).mean(0))).sum(-1)).sum())) or 1.0
    facing = nz * outward > -0.02
    turned_away = float(np.mean(nz * outward < -0.02))
    if turned_away < 0.25:
        return np.ones(res, dtype=bool)  # open, or seen nearly face on: all of it shows
    return facing | (length <= 1e-9)


def _visible_runs(points: np.ndarray, seen: np.ndarray, color: str) -> list[dict[str, Any]]:
    """A grid line as the stretches of it that face the viewer."""
    out, start = [], None
    for k, ok in enumerate(list(seen) + [False]):
        if ok and start is None:
            start = k
        elif not ok and start is not None:
            if k - start >= 2:
                out.append({"kind": "line", "points": points[start:k], "stroke": color})
            start = None
    return out


# Past this, a thumbnail is drawn coarser, then as outlines: it is drawn at 24 pixels
MAX_CHARS = 6000


def own_thumbnail(cls: Any) -> str | None:
    """
    The `editor_thumbnail` a class (or VFX function) sets itself: not one it inherits, as a
    subclass looks otherwise.
    """
    own = getattr(cls, "__dict__", {}).get("editor_thumbnail")
    return own if isinstance(own, str) and own else None


def thumbnail_svg(mob: Any, size: int = SIZE, use_own: bool = True) -> str:
    """An SVG of `mob`, fitted to a size x size box, within MAX_CHARS where it can be."""
    own = own_thumbnail(type(mob)) if use_own else None
    if own:
        return str(own)
    attempts = [(1, False, 1), (0, False, 1)]
    n = len(mob.submobjects)
    if n > 24:
        attempts.append((0, False, -(-n // 24)))
    attempts.append((0, True, 1))
    tried = []
    for decimals, outlines, every in attempts:
        svg = _render(mob, size, decimals, outlines, every)
        if len(svg) <= MAX_CHARS:
            return svg
        tried.append(svg)
    drawn = [t for t in tried if "<path" in t or "<poly" in t or "<circle" in t]
    return min(drawn or tried, key=len)


def _render(mob: Any, size: int, decimals: int, outlines: bool, every: int = 1) -> str:
    from manimlib.mobject.geometry import Dot
    from manimlib.mobject.mobject import Point
    from manimlib.mobject.types.dot_cloud import DotCloud
    project = _projector(mob)
    dot = isinstance(mob, (Dot, DotCloud, Point))
    return _compose([(_frame_shapes(mob, project, outlines, every), 1.0)], size, decimals,
                    max_scale=DOT_MAX_SCALE if dot else None)


def _projector(mob: Any):
    rot = _rotation() if _is_3d(mob) else None

    def project(pts: np.ndarray) -> np.ndarray:
        p = np.asarray(pts, dtype=float)
        if rot is not None:
            p = p @ rot.T
        return p[:, :2]

    project.rotation = rot  # the turn it makes, for what needs depth (a surface's hidden side)
    return project


def _frame_shapes(mob: Any, project, outlines: bool = False, every: int = 1) -> list[dict[str, Any]]:
    if not outlines:
        return _shapes(mob, project, every)
    # Each part as the outline of its points: a piano by its keys, not their every curve
    shapes = []
    for part in (mob.submobjects or [mob]):
        pts = [m.get_points() for m in part.get_family() if len(m.get_points())]
        if not pts:
            continue
        try:
            color, op = _hex_and_opacity(part.get_color(), 0.7)
        except Exception:
            color, op = "#94A3B8", 0.7
        shapes.append({"kind": "outline", "points": _hull(project(np.vstack(pts))), "fill": color, "fill_opacity": op})
    return shapes


def _compose(groups: list[tuple[list[dict[str, Any]], float]], size: int, decimals: int,
             height: int | None = None, max_scale: float | None = None) -> str:
    """Shapes in groups, each drawn at its own opacity, fitted together to the box (size wide, height tall)."""
    width, height = size, (height or size)
    allpts = []
    for shapes, _ in groups:
        for s in shapes:
            if s["kind"] == "path":
                allpts += [sp for sp, _ in s["subpaths"]]
            elif s["kind"] == "dot":
                r = s["radius"]
                allpts.append(np.array([s["point"] - r, s["point"] + r]))
            elif len(s["points"]):
                allpts.append(np.asarray(s["points"]))
    if not allpts:
        return ""
    allp = np.vstack(allpts)
    lo, hi = allp.min(0), allp.max(0)
    scale = min((width - 2 * PAD) / float(max(hi[0] - lo[0], 1e-6)),
                (height - 2 * PAD) / float(max(hi[1] - lo[1], 1e-6)),
                (max_scale or math.inf) * height / SIZE)
    center = (lo + hi) / 2

    def xy(p) -> str:
        x = (p[0] - center[0]) * scale + width / 2
        y = height / 2 - (p[1] - center[1]) * scale
        return f"{x:.{decimals}f} {y:.{decimals}f}"

    out = []
    stroke_w = 1.3
    for shapes, opacity in groups:
        parts = []
        for s in shapes:
            if s["kind"] == "path":
                d = []
                for sp, closed in s["subpaths"]:
                    seg = [f"M{xy(sp[0])}"]
                    n_curves = (len(sp) - 1) // 2
                    length_px = float(np.linalg.norm(np.diff(sp[::2], axis=0), axis=1).sum()) * scale
                    if n_curves > max(6, length_px / 0.8):
                        # More curves than pixels to draw them in: lines through about one
                        # point every 0.8 pixel, the corners kept where they are
                        anchors = sp[::2]
                        keep = np.unique(np.linspace(0, len(anchors) - 1, max(4, int(length_px / 0.8) + 1)).astype(int))
                        seg.extend(f"L{xy(anchors[i])}" for i in keep[1:])
                        if closed:
                            seg.append("Z")
                        d.append("".join(seg))
                        continue
                    for i in range(1, len(sp) - 1, 2):
                        seg.append(f"Q{xy(sp[i])} {xy(sp[i + 1])}")
                    if closed:
                        seg.append("Z")
                    d.append("".join(seg))
                fill = f'fill="{s["fill"]}" fill-opacity="{s["fill_opacity"]:.2f}"' if s["fill_opacity"] > 0.01 else 'fill="none"'
                # As thick as it is drawn, within what shows at 24 pixels: a mesh's hairlines
                # thin, a circle's default outline (4) at 1.3
                w = s.get("stroke_width")
                sw = stroke_w if w is None else round(min(stroke_w, max(0.6, 0.33 * float(w))), 2)
                stroke = (f'stroke="{s["stroke"]}" stroke-opacity="{s["stroke_opacity"]:.2f}" stroke-width="{sw}"'
                          if s["stroke_opacity"] > 0.01 else "")
                if fill == 'fill="none"' and not stroke:
                    stroke = f'stroke="{s["fill"]}" stroke-width="{stroke_w}"'
                parts.append(f'<path d="{"".join(d)}" {fill} {stroke} fill-rule="evenodd" stroke-linejoin="round"/>')
            elif s["kind"] == "line":
                # A dozen points draw a line 24 pixels long: the ends kept
                line = np.asarray(s["points"])
                keep = np.unique(np.linspace(0, len(line) - 1, min(len(line), 12)).astype(int))
                pts = " ".join(xy(p).replace(" ", ",") for p in line[keep])
                parts.append(f'<polyline points="{pts}" fill="none" stroke="{s["stroke"]}" stroke-width="0.7" stroke-opacity="0.85"/>')
            elif s["kind"] == "outline":
                if len(s["points"]) >= 3:
                    ring = np.asarray(s["points"])
                    if len(ring) > 40:
                        # A silhouette's hundreds of points: forty go round it at 24 pixels
                        ring = ring[np.unique(np.linspace(0, len(ring) - 1, 40).astype(int))]
                    pts = " ".join(xy(p).replace(" ", ",") for p in ring)
                    parts.append(f'<polygon points="{pts}" fill="{s["fill"]}" fill-opacity="{s["fill_opacity"]:.2f}" stroke="{s["fill"]}" stroke-width="0.8"/>')
            elif s["kind"] == "dot":
                x, y = xy(s["point"]).split()
                parts.append(f'<circle cx="{x}" cy="{y}" r="{max(1.2, s["radius"] * scale):.1f}" fill="{s["fill"]}"/>')
        if not parts:
            continue
        body = "".join(parts)
        out.append(body if opacity >= 0.999 else f'<g opacity="{opacity:.2f}">{body}</g>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}">{"".join(out)}</svg>'


# What a group of mobjects is shown holding, and what a boolean operation is shown combining
_SAMPLE_CHILDREN = (
    "Square(side_length=1, fill_opacity=0.5), Circle(radius=0.55, fill_opacity=0.5), "
    "Triangle(fill_opacity=0.5).scale(0.6)"
)
_OVERLAPPING_PAIR = (
    "Circle(radius=1, fill_opacity=0.6).shift(LEFT * 0.5), "
    "Square(side_length=1.6, fill_opacity=0.6).shift(RIGHT * 0.5)"
)


async def _sample_of(base: str, env: dict[str, Any], depth: int) -> Any:
    """
    A mobject a parameter typed `base` can take, a Line for LineBrace say: `base` built as
    the editor would, else the first catalog class deriving from it that builds so.
    """
    from manimlib.utils import editor_signatures as es
    from manimlib.utils.visual_editor import get_visual_catalog
    cls = env.get(base) if isinstance(env.get(base), type) else es.find_class(base)
    if not isinstance(cls, type):
        raise NameError(base)
    try:
        mob = await build_example_async(cls, env, depth + 1)
        if mob is not None and len(mob.get_family()) and any(len(m.get_points()) for m in mob.get_family()):
            return mob
    except Exception:
        pass
    for entry in get_visual_catalog()["mobjects"]:
        sub = es.find_class(entry["name"])
        if isinstance(sub, type) and sub is not cls and issubclass(sub, cls):
            try:
                return await build_example_async(sub, env, depth + 1)
            except Exception:
                continue
    raise NameError(f"no {base} to show it with")


async def build_example_async(cls: Any, env: dict[str, Any] | None = None, depth: int = 0) -> Any:
    """
    `cls` built as the editor inserts it, its required arguments from their Examples; a
    mobject one needs is a sample of the type it asks for, and a group holds a few shapes.
    """
    from manimlib.utils import editor_signatures as es
    from manimlib.utils.visual_editor import _build_from_call, _preview_env
    if depth > 2:
        raise RecursionError("samples nest too deep")
    env = dict(env) if env is not None else _preview_env(None, None)
    env[cls.__name__] = cls
    # A class can say what it is drawn with for its thumbnail: what reads at 24 pixels
    # (two letters, not a sentence) rather than its Examples
    own_args = getattr(cls, "__dict__", {}).get("editor_thumbnail_args")
    own_kwargs = getattr(cls, "__dict__", {}).get("editor_thumbnail_kwargs")
    if own_args or own_kwargs:
        return await _build_from_call(
            cls.__name__, [str(a) for a in (own_args or ())],
            {str(k): str(v) for k, v in (own_kwargs or {}).items()}, None, env)
    # An Example may name the selected mobject inside an expression, `{selected}.get_center`
    env.setdefault("__thumb_selected", _eval_sample("Circle(radius=1, fill_opacity=0.6)", env))
    args: list[str] = []
    n_samples = 0
    for i, s in enumerate(es.param_specs(cls)):
        if s["kind"] == "var_positional":
            if s.get("example"):
                args.append(s["example"])
            elif s["widget"] == "mobject" or s.get("accepts_mobject"):
                pair = cls.__module__.endswith("boolean_ops")
                args.append(_OVERLAPPING_PAIR if pair else _SAMPLE_CHILDREN)
            continue
        if s["kind"] != "positional" or not s["required"]:
            continue
        if s.get("example"):
            args.append(s["example"])
        elif s["widget"] == "mobject" and s.get("mobject_base"):
            name = f"__thumb_sample_{depth}_{i}"
            n_samples += 1
            if s["mobject_base"] in ("Mobject", "VMobject"):
                # Any shape will do: a curve for the first, an overlapping square for a second
                env[name] = _eval_sample(
                    "Circle(radius=1, fill_opacity=0.6)" if n_samples == 1
                    else "Square(side_length=1.6, fill_opacity=0.6).shift(RIGHT * 0.8)", env)
            else:
                env[name] = await _sample_of(s["mobject_base"], env, depth)
            args.append(name)
        else:
            args.append(s.get("placeholder") or s["name"])
    args = [a.replace("{selected}", "__thumb_selected").replace("{other}", "__thumb_selected") for a in args]
    return await _build_from_call(cls.__name__, args, {}, None, env)


def _eval_sample(src: str, env: dict[str, Any]) -> Any:
    return eval(src, env)


# For what cannot be drawn from itself (a tracker, a light, a file it has to read): a glyph
# of the kind of thing it is, by the category its module gives it
_G = 'fill="none" stroke="#94A3B8" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"'
CATEGORY_GLYPHS: dict[str, str] = {
    "Trackers": f'<line x1="3" y1="12" x2="21" y2="12" {_G}/><circle cx="14" cy="12" r="3" fill="#58C4DD"/>',
    "Media & Shaders": f'<rect x="3" y="5" width="18" height="14" rx="2" {_G}/><path d="M10 9l5 3-5 3z" fill="#94A3B8"/>',
    "3D & Meshes": f'<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9z M12 12l8-4.5 M12 12v9 M12 12L4 7.5" {_G}/>',
    "Lights": f'<circle cx="12" cy="12" r="4" fill="#FDE047"/><path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M5.6 18.4l2.1-2.1M16.3 7.7l2.1-2.1" {_G}/>',
    "Drawings": f'<path d="M4 20l4-1 11-11-3-3L5 16z M14 7l3 3" {_G}/>',
    "Fractals": '<path d="M19.9 12.0 L19.9 12.0 L20.1 12.0 L20.3 11.8 L20.5 11.6 L20.8 11.3 L21.0 10.9 L21.1 10.4 L21.2 9.7 L21.1 9.0 L20.9 8.2 L20.5 7.5 L19.9 6.7 L19.1 6.1 L18.2 5.6 L17.1 5.3 L15.9 5.2 L14.7 5.3 L13.5 5.6 L12.4 6.3 L11.4 7.1 L10.5 8.1 L9.9 9.3 L9.5 10.6 L9.4 12.0 L9.5 13.4 L9.9 14.7 L10.5 15.9 L11.4 16.9 L12.4 17.7 L13.5 18.4 L14.7 18.7 L15.9 18.8 L17.1 18.7 L18.2 18.4 L19.1 17.9 L19.9 17.3 L20.5 16.5 L20.9 15.8 L21.1 15.0 L21.2 14.3 L21.1 13.6 L21.0 13.1 L20.8 12.7 L20.5 12.4 L20.3 12.2 L20.1 12.0 L19.9 12.0ZM9.4 12.0 A2.6 2.6 0 1 0 4.1 12.0 A2.6 2.6 0 1 0 9.4 12.0ZM4.1 12.0 A0.7 0.7 0 1 0 2.8 12.0 A0.7 0.7 0 1 0 4.1 12.0ZM16.9 4.2 A1.0 1.0 0 1 0 15.0 4.2 A1.0 1.0 0 1 0 16.9 4.2ZM16.9 19.8 A1.0 1.0 0 1 0 15.0 19.8 A1.0 1.0 0 1 0 16.9 19.8Z" fill="#1E3A8A" stroke="#58C4DD" stroke-width="1" stroke-linejoin="round"/>',
    "Text & Math": '<text x="12" y="17" text-anchor="middle" fill="#F8FAFC" font-size="14" font-weight="700" font-family="sans-serif">T</text>',
    "Layout & CSS": f'<rect x="3" y="7" width="5" height="10" rx="1" {_G}/><rect x="9.5" y="7" width="5" height="10" rx="1" {_G}/><rect x="16" y="7" width="5" height="10" rx="1" {_G}/>',
}
# What these show is not in their points (where a light is, the quad an image or a shader is
# painted on): they are shown by the glyph of their kind
GLYPH_CATEGORIES = {"Lights", "Media & Shaders", "Fractals"}
DEFAULT_GLYPH = f'<rect x="4" y="4" width="16" height="16" rx="2" {_G} stroke-dasharray="3 2"/>'


def category_glyph(cls: Any) -> str:
    from manimlib.utils import editor_signatures as es
    try:
        cat = es._category_of(cls)
    except Exception:
        cat = ""
    inner = CATEGORY_GLYPHS.get(cat, DEFAULT_GLYPH)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SIZE} {SIZE}">{inner}</svg>'


async def class_thumbnail_async(cls: Any, env: dict[str, Any] | None = None, fallback: bool = True,
                                use_own: bool = True) -> str | None:
    """
    The thumbnail of a mobject class: its own editor_thumbnail (unless not `use_own`), else
    drawn from it built bare, else (with fallback) the glyph of its category.
    """
    own = own_thumbnail(cls) if use_own else None
    if own:
        return str(own)
    svg = ""
    from manimlib.utils import editor_signatures as es
    from manimlib.mobject.types.dot_cloud import DotCloud
    try:
        # Dots share their category with images and shaders, but are drawn as the dots they are
        glyph_only = es._category_of(cls) in GLYPH_CATEGORIES and not issubclass(cls, DotCloud)
    except Exception:
        glyph_only = False
    if not glyph_only:
        try:
            mob = await build_example_async(cls, env)
            svg = thumbnail_svg(mob, use_own=False)
        except Exception:
            svg = ""
    if (not svg or glyph_only) and fallback:
        svg = category_glyph(cls)
    return svg or None


async def any_thumbnail_async(cls: Any, env: dict[str, Any] | None = None, use_own: bool = True) -> str:
    """The thumbnail of a mobject, animation or VFX class, as its kind is drawn; a glyph at worst."""
    from manimlib.utils import editor_signatures as es
    own = own_thumbnail(cls) if use_own else None
    if own:
        return own
    kind = es._kind_of(cls) if isinstance(cls, type) else "vfx"
    svg = None
    try:
        if kind == "animation":
            svg = await animation_thumbnail_async(cls, env, use_own=False)
        elif kind == "vfx":
            frame_only = bool(getattr(cls, "__editor_factory__", {}).get("frame_only"))
            svg = vfx_thumbnail(cls, frame_only, use_own=False)
        else:
            svg = await class_thumbnail_async(cls, env, fallback=False, use_own=False)
    except Exception:
        svg = None
    return svg or category_glyph(cls)


async def thumbnails_json_async(class_names: list[str], scene: Any = None) -> str:
    """
    {class: svg} for classes the shelf has none for, a project's own: their editor_thumbnail,
    or drawn when they set none. Looked up as a preview would, in manimlib and the scene's module.
    """
    from manimlib.utils import editor_signatures as es
    from manimlib.utils.visual_editor import _preview_env
    env = _preview_env(scene, None)
    out: dict[str, str] = {}
    for name in class_names:
        cls = env.get(name) or es.find_class(name)
        if cls is None:
            continue
        out[name] = await any_thumbnail_async(cls, env)
    return json.dumps(out)


# The catalog's sections, by the kind of what they list
CATALOG_SECTIONS = {"mobjects": "mobjects", "animations": "animations", "vfx": "vfx"}


def catalog_classes() -> dict[str, dict[str, Any]]:
    """{section: {name: class or VFX function}} of everything the editor's catalog lists."""
    from manimlib.utils import editor_signatures as es
    from manimlib.utils.visual_editor import get_visual_catalog
    catalog = get_visual_catalog()
    out: dict[str, dict[str, Any]] = {}
    for section, key in CATALOG_SECTIONS.items():
        found = {}
        for entry in catalog[key]:
            if entry["name"].startswith("animate."):
                continue
            cls = es.find_class(entry["name"])
            if cls is not None:
                found[entry["name"]] = cls
        out[section] = found
    return out


def draw_thumbnail(cls: Any) -> str:
    """A thumbnail drawn from the class itself, whatever editor_thumbnail it has now."""
    return asyncio.run(any_thumbnail_async(cls, use_own=False))


# ---------------------------------------------------------------------------
# Animations: a few of their frames over each other, the last one solid
# ---------------------------------------------------------------------------

# Animation thumbnails are wide, a strip of time
ANIMATION_BOX = (48, 24)
# When the frames are taken, and how strongly each is drawn: an onion skin of the motion
ANIMATION_ALPHAS = (0.0, 0.35, 0.7, 1.0)
ANIMATION_WEIGHTS = (0.18, 0.32, 0.55, 1.0)
# One that stays in place (a fade, a draw, a grow) would pile its frames up unseen: those go
# side by side instead, each as it is, its own opacity showing the fade
STRIP_ALPHAS = (0.2, 0.55, 1.0)
# How far, against its size, the thing must travel for the onion skin
TRAVEL_FOR_ONION = 0.35


def _animation_sample(env: dict[str, Any]) -> tuple[Any, Any]:
    """What an animation is shown playing on, and what one turning it into something is shown aiming at."""
    mob = eval("Square(side_length=1.6, fill_opacity=0.6, fill_color=BLUE, stroke_color=BLUE_A)", env)
    other = eval("Circle(radius=0.9, fill_opacity=0.6, fill_color=YELLOW, stroke_color=YELLOW_A).shift(RIGHT * 1.8)", env)
    return mob, other


async def animation_thumbnail_async(cls: Any, env: dict[str, Any] | None = None, use_own: bool = True) -> str | None:
    """
    An animation seen as it plays on a sample mobject: frames along its course drawn over
    each other, faint early and solid at its end. None when it cannot play on one bare.
    """
    from manimlib.utils import editor_signatures as es
    from manimlib.utils.visual_editor import _build_from_call, _preview_env
    own = own_thumbnail(cls) if use_own else None
    if own:
        return str(own)
    env = dict(env) if env is not None else _preview_env(None, None)
    entry = es.class_entry(cls, "animation")
    target = entry.get("target")
    if target == "frame":
        return None  # the camera frame: nothing of its own to draw
    env[cls.__name__] = cls
    base = (es.param_specs(cls) or [{}])[0].get("mobject_base") if target == "mob" else None
    frames = None
    for sample in ("shape", "group", "typed"):
        mob, other = _animation_sample(env)
        if sample == "group":
            mob = eval("VGroup(Square(side_length=1, fill_opacity=0.6, fill_color=BLUE), "
                       "Circle(radius=0.55, fill_opacity=0.6, fill_color=TEAL), "
                       "Triangle(fill_opacity=0.6, fill_color=GREEN).scale(0.6)).arrange(RIGHT)", env)
        elif sample == "typed":
            if not base or base in ("Mobject", "VMobject"):
                break
            try:
                mob = await _sample_of(base, env, 0)
                other = (await _sample_of(base, env, 0)).shift(RIGHT * 2)
            except Exception:
                break
        env.update({"__anim_mob": mob, "__anim_other": other})
        if target == "mob":
            args = ["__anim_mob"]
        elif target == "point":
            args = ["ORIGIN"]
        elif target == "mobs":
            args = ["FadeIn(__anim_mob), GrowFromCenter(__anim_other)"]
        else:
            args = []
        for a in entry.get("extra_args") or []:
            args.append(a.replace("{other}", "__anim_other").replace("{selected}", "__anim_mob"))
        try:
            anim = await _build_from_call(cls.__name__, args, {}, None, env)
            anim.begin()
            frames = {}
            for alpha in sorted(set(ANIMATION_ALPHAS) | set(STRIP_ALPHAS)):
                anim.interpolate(alpha)
                frames[alpha] = anim.mobject.copy()
            try:
                anim.finish()
            except Exception:
                pass
            break
        except Exception:
            frames = None
    if not frames:
        return None
    project = _projector(frames[1.0])
    shapes = {a: _frame_shapes(f, project) for a, f in frames.items()}
    boxes = {a: _bounds(sh) for a, sh in shapes.items()}
    start, end = boxes[ANIMATION_ALPHAS[0]], boxes[1.0]
    travels = False
    if start is not None and end is not None:
        start_span, end_span = float(np.max(start[1] - start[0])), float(np.max(end[1] - end[0]))
        span = max(start_span, end_span, 1e-6)
        # Something that draws or grows from nothing has moved its middle without traveling
        same_size = min(start_span, end_span) > 0.5 * span
        travels = same_size and float(np.linalg.norm((start[0] + start[1] - end[0] - end[1]) / 2)) > TRAVEL_FOR_ONION * span
    if travels:
        groups = [(shapes[a], w) for a, w in zip(ANIMATION_ALPHAS, ANIMATION_WEIGHTS)]
    else:
        known = [b for a, b in boxes.items() if b is not None and a in STRIP_ALPHAS]
        if not known:
            return None
        lo = np.min([b[0] for b in known], axis=0)
        hi = np.max([b[1] for b in known], axis=0)
        step = float(hi[0] - lo[0]) * 1.3 + 1e-6
        groups = [(_translated(shapes[a], i * step), 1.0) for i, a in enumerate(STRIP_ALPHAS)]
        # The empty space of a frame not yet (or no longer) seen still keeps its place
        groups.append(([{"kind": "outline", "points": np.array([lo, [lo[0] + 2 * step + hi[0] - lo[0], hi[1]]]),
                         "fill": "none", "fill_opacity": 0.0}], 1.0))
    width, height = ANIMATION_BOX
    for decimals in (1, 0):
        svg = _compose(groups, width, decimals, height)
        if len(svg) <= MAX_CHARS:
            break
    return svg or None


def _bounds(shapes: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray] | None:
    pts = []
    for s in shapes:
        if s["kind"] == "path":
            pts += [sp for sp, _ in s["subpaths"]]
        elif s["kind"] == "dot":
            pts.append(np.array([s["point"] - s["radius"], s["point"] + s["radius"]]))
        elif len(s["points"]):
            pts.append(np.asarray(s["points"]))
    if not pts:
        return None
    allp = np.vstack(pts)
    return allp.min(0), allp.max(0)


def _translated(shapes: list[dict[str, Any]], dx: float) -> list[dict[str, Any]]:
    d = np.array([dx, 0.0])
    out = []
    for s in shapes:
        s = dict(s)
        if s["kind"] == "path":
            s["subpaths"] = [(np.asarray(sp) + d, closed) for sp, closed in s["subpaths"]]
        elif s["kind"] == "dot":
            s["point"] = np.asarray(s["point"]) + d
        else:
            s["points"] = np.asarray(s["points"]) + d
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# VFX: rendered for real, on a small scene, since they work on pixels
# ---------------------------------------------------------------------------

VFX_RESOLUTION = (96, 54)


def _vfx_scene() -> Any:
    from manimlib.scene.scene import Scene
    return Scene(
        window=None,
        camera_config={"resolution": VFX_RESOLUTION, "fps": 10},
        file_writer_config={"write_to_movie": False, "quiet": True},
        show_animation_progress=False,
        skip_animations=True,
    )


def vfx_thumbnail(cls: Any, frame_only: bool = False, use_own: bool = True) -> str | None:
    """
    A VFX as it looks: a few bright shapes rendered with it, as a PNG inside the SVG.
    None where nothing renders (no gpu here, or it needs what cannot be made bare).
    """
    import base64
    import io
    import manimlib
    from manimlib.utils import editor_signatures as es
    own = own_thumbnail(cls) if use_own else None
    if own:
        return str(own)
    try:
        env = dict(vars(manimlib), np=np)
        args = [eval(s.get("example") or s.get("placeholder") or "None", env)
                for s in es.param_specs(cls) if s["required"] and s["kind"] == "positional"]
        effect = cls(*args)
        scene = _vfx_scene()
        scene.camera.frame.set_width(8.6)  # the shapes, not the empty frame around them
        shapes = eval(
            "VGroup(Circle(radius=1.1, fill_opacity=1, fill_color=BLUE, stroke_color=WHITE, stroke_width=3).shift(LEFT * 2.6),"
            " Square(side_length=2, fill_opacity=1, fill_color=YELLOW, stroke_width=0),"
            " Triangle(fill_opacity=1, fill_color=RED, stroke_width=0).scale(1.2).shift(RIGHT * 2.6))", env)
        scene.add(shapes)
        if frame_only:
            scene.camera.add_vfx(effect)
        else:
            shapes.add_vfx(effect)
        scene.update_frame(force_draw=True)
        image = scene.get_image().convert("RGB")
        buf = io.BytesIO()
        image.save(buf, format="PNG", optimize=True)
    except Exception:
        return None
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    w, h = VFX_RESOLUTION
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}">'
        f'<image href="data:image/png;base64,{data}" x="0" y="0" width="{w}" height="{h}"/></svg>'
    )
