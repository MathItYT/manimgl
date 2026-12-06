"""
What the Visual Editor reads from manimlib's code (manimlib/utils/editor_signatures.py): parameters
from signatures and manimlib.typing annotations, construction redirects, editor methods; and the
live previews of inspector parameters in manimlib/utils/visual_editor.py.
"""
from __future__ import annotations

import asyncio
import json

import numpy as np

import manimlib
from manimlib.scene.scene import Scene
from manimlib.utils import editor_signatures as es
from manimlib.utils.visual_editor import (
    apply_visual_operation,
    forget_live_previews,
    get_visual_catalog,
    parse_scene_visual_model,
    preview_live_object_method,
    preview_live_object_params_async,
    preview_live_vfx_params,
    revert_live_previews,
)


def _spec(cls, name):
    return next(s for s in es.param_specs(cls) if s["name"] == name)


def _scene() -> Scene:
    return Scene(
        window=None,
        camera_config={"resolution": (160, 90), "fps": 10},
        file_writer_config={"write_to_movie": False, "quiet": True},
        show_animation_progress=False,
        skip_animations=True,
    )


def test_params_come_from_signatures_up_the_mro():
    names = [s["name"] for s in es.param_specs(manimlib.Square)]
    # Square's own, then what it passes on through **kwargs; Rectangle's width and height it
    # sets itself, and so are not offered
    assert names[0] == "side_length"
    assert "fill_opacity" in names and "stroke_width" in names and "color" in names
    assert "width" not in names and "height" not in names
    assert _spec(manimlib.Square, "side_length")["owner"] == "Square"
    assert _spec(manimlib.Square, "fill_opacity")["owner"] == "VMobject"


def test_widgets_from_semantic_types():
    assert _spec(manimlib.Circle, "color")["widget"] == "color"
    assert _spec(manimlib.Arc, "angle")["widget"] == "angle"
    op = _spec(manimlib.Circle, "fill_opacity")
    assert (op["min"], op["max"], op["strict"]) == (0.0, 1.0, True)
    assert _spec(manimlib.Text, "text")["widget"] == "compilable_text"
    assert _spec(manimlib.Typst, "typst_strings")["widget"] == "compilable_text"
    assert _spec(manimlib.Text, "font")["widget"] == "font"
    assert _spec(manimlib.Arc, "arc_center")["widget"] == "point3"
    assert _spec(manimlib.ImageMobject, "filename")["widget"] == "file"
    glow = _spec(manimlib.Glow, "radius")
    assert (glow["widget"], glow["min"], glow["max"]) == ("float", 0.0, 120.0)
    assert _spec(manimlib.ZoomBlur, "mode")["enum"] == ["'auto'", "'outward'", "'inward'", "'both'"]
    assert _spec(manimlib.Animation, "rate_func")["widget"] == "rate_func"


def test_unannotated_params_take_their_name_and_default():
    hint = es._hint_from_name_and_default("stroke_color", "RED")
    assert hint.widget == "color"
    assert es._hint_from_name_and_default("count", "3").widget == "int"
    assert es._hint_from_name_and_default("direction", "UP").widget == "point3"


def test_catalog_is_built_from_code_and_lists_bases():
    cat = get_visual_catalog()
    mobs = {m["name"]: m for m in cat["mobjects"]}
    # A null layer and an empty path are useful, so bases are listed
    assert {"Mobject", "VMobject", "Group", "VGroup"} <= set(mobs)
    # What cannot be made at all is not
    assert "StringMobject" not in mobs and "CoordinateSystem" not in mobs
    assert mobs["Text"]["positional"] == ['"Hello ManimGL"']
    assert mobs["SurroundingRectangle"]["positional"] == ["{selected}"]
    assert mobs["Circle"]["category"] == "2D Geometry"
    vfx = {v["name"]: v for v in cat["vfx"]}
    assert vfx["DepthOfField"]["frame_only"] is True
    assert "PostProcessEffect" not in vfx
    anims = {a["name"]: a for a in cat["animations"]}
    assert anims["animate.shift"]["extra_args"] == ["RIGHT"]
    assert anims["GrowFromEdge"]["extra_args"] == ["DOWN"]


def test_redirects_and_their_params():
    redirects = es.redirect_specs(manimlib.FunctionGraph)
    assert redirects[0]["via"] == "CoordinateSystem.get_graph"
    names = [p["name"] for p in redirects[0]["params"]]
    assert names[:3] == ["function", "x_range", "bind"]
    # Passed on to ParametricCurve, less what get_graph makes itself
    assert "stroke_width" in names and "t_range" not in names and "t_func" not in names
    assert es.redirect_specs(manimlib.FunctionGraph, "ThreeDAxes")[0]["returns"] == "ParametricSurface"
    mesh = es.redirect_specs(manimlib.Mesh3D)[0]
    assert mesh["via"] == "load_model" and mesh["returns"] == "Model3D"
    assert "smooth_angle" in [p["name"] for p in mesh["params"]]
    assert es.redirect_owner("load_model", is_method=False) == "Mesh3D"
    assert es.redirect_owner("get_graph", "Axes", is_method=True) == "FunctionGraph"
    assert es.redirect_owner("get_graph", "Circle", is_method=True) is None


def test_remap_between_ways_of_building():
    args, kwargs, dropped = es.remap_call_args(
        "FunctionGraph", "CoordinateSystem.get_graph", None,
        ["lambda x: x**2"], {"color": "RED", "bind": "True"},
    )
    assert args == ["lambda x: x**2"] and kwargs == {"color": "RED"} and dropped == ["bind"]
    args, kwargs, _ = es.remap_call_args("Mesh3D", None, "load_model", ['"car.glb"'], {"smooth_angle": "PI / 4"})
    assert args == ['"car.glb"'] and kwargs == {"smooth_angle": "PI / 4"}


def test_editor_methods_keep_parent_types_in_overrides():
    methods = {m["name"]: m for m in es.method_specs(manimlib.Circle)}
    assert {"shift", "move_to", "scale", "rotate", "set_color", "set_opacity", "set_fill"} <= set(methods)
    # VMobject.rotate says `angle: float`; Mobject.rotate's Angle still holds
    assert methods["rotate"]["params"][0]["widget"] == "angle"
    assert methods["set_opacity"]["params"][0]["max"] == 1.0


def test_parser_recognizes_redirects_and_live_class():
    src = '''from manimlib import *

class S(Scene):
    def construct(self):
        ax = Axes()
        g = ax.get_graph(lambda x: x**2, color=RED).set_stroke(width=6)
        car = load_model("car.glb", height=2)
        self.add(ax, g, car)
'''
    objs = {o["var"]: o for o in parse_scene_visual_model(src)["objects"]}
    assert objs["g"]["class_name"] == "FunctionGraph"
    assert objs["g"]["constructor"]["receiver"] == "ax"
    assert objs["g"]["live_class"] == "ParametricCurve"
    assert objs["g"]["parent_axis"] == "ax"
    assert objs["car"]["class_name"] == "Mesh3D"
    assert objs["car"]["live_class"] == "Model3D"


def test_update_args_keeps_callee_and_chain():
    src = '''from manimlib import *

class S(Scene):
    def construct(self):
        ax = Axes()
        g = ax.get_graph(lambda x: x**2, color=RED).set_stroke(width=6)
        self.add(ax, g)
'''
    g = next(o for o in parse_scene_visual_model(src)["objects"] if o["var"] == "g")
    res = apply_visual_operation(src, {
        "op": "update_object_args", "lineno": g["lineno"], "end_lineno": g["end_lineno"],
        "var": "g", "class_name": "FunctionGraph",
        "args": ["lambda x: x**3"], "kwargs": {"color": "BLUE"},
    })
    assert res["ok"], res
    assert "g = ax.get_graph(lambda x: x**3, color=BLUE).set_stroke(width=6)" in res["source"]

    res2 = apply_visual_operation(res["source"], {
        "op": "set_constructor", "lineno": g["lineno"], "end_lineno": g["end_lineno"],
        "var": "g", "class_name": "FunctionGraph", "via": "", "from_via": "CoordinateSystem.get_graph",
        "args": ["lambda x: x**3"], "kwargs": {"color": "BLUE"},
    })
    assert res2["ok"], res2
    assert "g = FunctionGraph(lambda x: x**3, color=BLUE).set_stroke(width=6)" in res2["source"]


def test_function_graph_uses_its_color():
    assert manimlib.FunctionGraph(lambda x: x).get_stroke_color().upper() == manimlib.YELLOW.upper()


def test_implicit_curve_on_axes():
    ax = manimlib.Axes(x_range=(-3, 3), y_range=(-3, 3), width=6, height=3)
    curve = ax.get_implicit_curve(lambda x, y: x**2 + y**2 - 4)
    # A circle of radius 2 in coordinates: an ellipse on axes twice as wide as high
    assert abs(curve.get_width() - 4.0) < 0.2
    assert abs(curve.get_height() - 2.0) < 0.2


def test_live_param_preview_swaps_and_reverts():
    scene = _scene()
    circle = manimlib.Circle(radius=1).shift(manimlib.RIGHT * 2)
    scene.add(circle)
    i = scene.mobjects.index(circle)
    res = asyncio.run(preview_live_object_params_async(scene, {
        "mob_ref": [i], "class_name": "Circle",
        "args": [], "kwargs": {"radius": "2", "color": "RED"},
        "original_args": [], "original_kwargs": {"radius": "1"},
    }))
    assert res["ok"], res
    shown = scene.mobjects[i]
    assert shown is not circle
    # Where the scene moved it, at its new size
    assert np.allclose(shown.get_center(), [2, 0, 0], atol=1e-6)
    assert abs(shown.get_width() - 4.0) < 1e-3
    # A failing build shows what was there
    bad = asyncio.run(preview_live_object_params_async(scene, {
        "mob_ref": [i], "class_name": "Circle",
        "args": [], "kwargs": {"radius": "undefined_name"},
        "original_args": [], "original_kwargs": {"radius": "1"},
    }))
    assert bad["ok"] is False and scene.mobjects[i] is circle
    assert revert_live_previews(scene) is False


def test_live_text_preview_reverts_on_compile_error():
    scene = _scene()
    text = manimlib.MarkupText("<b>Hi</b>")
    scene.add(text)
    i = scene.mobjects.index(text)
    payload = {"mob_ref": i, "class_name": "MarkupText", "original_args": ['"<b>Hi</b>"'], "original_kwargs": {}}
    ok = asyncio.run(preview_live_object_params_async(scene, dict(payload, args=['"<i>Bye</i>"'], kwargs={})))
    assert ok["ok"] and scene.mobjects[i] is not text
    bad = asyncio.run(preview_live_object_params_async(scene, dict(payload, args=['"<b>unclosed"'], kwargs={})))
    assert bad["ok"] is False and scene.mobjects[i] is text


def test_live_method_and_vfx_previews():
    scene = _scene()
    square = manimlib.Square()
    square.add_vfx(manimlib.Glow(radius=10))
    scene.add(square)
    i = scene.mobjects.index(square)
    res = preview_live_object_method(scene, {"mob_ref": [i], "method": "set_opacity", "args": ["0.25"], "kwargs": {}})
    assert res["ok"] and scene.mobjects[i] is not square
    assert square.get_fill_opacity() == 0.0  # untouched
    revert_live_previews(scene)
    assert scene.mobjects[i] is square

    glow_before = square._vfx_effects[0]
    res = preview_live_vfx_params(scene, {"target_ref": [i], "preset": "Glow", "kwargs": {"radius": "50"}})
    assert res["ok"], res
    assert square._vfx_effects[0].radius == 50.0
    revert_live_previews(scene)
    assert square._vfx_effects[0] is glow_before
    forget_live_previews()


def test_describe_class_json_round_trips():
    data = json.loads(es.describe_class_json("FunctionGraph"))
    assert data["ok"] and data["redirects"] and data["methods"]
    assert data["params"][0]["example"] == "lambda x: np.sin(x)"


PROJECT_SHAPES = '''from manimlib import *
from manimlib.typing import Annotated, Example, ManimColor, Opacity, PositiveInt, editor_method

__all__ = ["Star5", "Badge"]
__editor_category__ = "My Shapes"


class Star5(VMobject):
    """A five-pointed star."""
    def __init__(self, n_points: PositiveInt = 5, inner: Annotated[float, Example("0.4")] = 0.4,
                 color: ManimColor = YELLOW, **kwargs):
        super().__init__(color=color, **kwargs)

    @editor_method(category="Star")
    def twinkle(self, amount: Opacity = 0.5):
        return self.set_opacity(amount)


class Badge(Star5):
    editor_category = "Badges"

    def __init__(self, label: Annotated[str, Example('"NEW"')], **kwargs):
        super().__init__(**kwargs)


class Helper(Circle):
    pass
'''


def test_typed_project_classes_join_the_catalog():
    from manimlib.utils.visual_editor import describe_visual_class_json, discover_custom_classes
    found = discover_custom_classes({"main.py": "from shapes import *\n", "shapes.py": PROJECT_SHAPES})
    mobs = {m["name"]: m for m in found["mobjects"]}
    # Exposed through __all__; Helper is not
    assert set(mobs) == {"Star5", "Badge"}
    assert mobs["Star5"]["category"] == "My Shapes"
    assert mobs["Badge"]["category"] == "Badges"
    assert mobs["Badge"]["positional"] == ['"NEW"']
    assert mobs["Star5"]["import_from"] == "shapes"

    star = json.loads(describe_visual_class_json("Star5", None, json.dumps(mobs["Star5"])))
    assert star["ok"], star
    params = {p["name"]: p for p in star["params"]}
    assert params["n_points"]["widget"] == "int"
    assert params["color"]["widget"] == "color"
    # What VMobject takes through **kwargs is offered too
    assert "fill_opacity" in params and "stroke_width" in params
    methods = {m["name"]: m for m in star["methods"]}
    assert methods["twinkle"]["params"][0]["max"] == 1.0
    assert "shift" in methods

    badge = json.loads(describe_visual_class_json("Badge", None, json.dumps(mobs["Badge"])))
    names = [p["name"] for p in badge["params"]]
    assert names[0] == "label" and "n_points" in names and "fill_opacity" in names
    assert "twinkle" in {m["name"] for m in badge["methods"]}


class ProjectDot(manimlib.Dot):
    def __init__(self, size: float = 0.1, **kwargs):
        super().__init__(radius=size, **kwargs)


class ProjectScene(Scene):
    pass


def test_previews_build_classes_from_the_scene_module():
    scene = ProjectScene(
        window=None,
        camera_config={"resolution": (160, 90), "fps": 10},
        file_writer_config={"write_to_movie": False, "quiet": True},
        show_animation_progress=False,
        skip_animations=True,
    )
    dot = ProjectDot()
    scene.add(dot)
    i = scene.mobjects.index(dot)
    res = asyncio.run(preview_live_object_params_async(scene, {
        "mob_ref": [i], "class_name": "ProjectDot", "args": [], "kwargs": {"size": "0.5"},
        "original_args": [], "original_kwargs": {},
    }))
    assert res["ok"], res
    assert isinstance(scene.mobjects[i], ProjectDot) and scene.mobjects[i] is not dot
    revert_live_previews(scene)
    assert scene.mobjects[i] is dot


def test_params_a_parent_call_would_get_twice_are_not_offered():
    # **kwargs goes to CoordinateSystem.__init__ too, which takes no colors
    axes = [s["name"] for s in es.param_specs(manimlib.Axes)]
    assert "color" not in axes and "stroke_width" not in axes
    assert "num_sampled_graph_points_per_tick" in axes
    # ...and to Point.__init__ as well as VMobject.__init__
    assert "artificial_width" not in [s["name"] for s in es.param_specs(manimlib.VectorizedPoint)]
    # Tex, its label, sets stroke_width itself
    assert "stroke_width" not in [s["name"] for s in es.param_specs(manimlib.BraceLabel)]


PROJECT_DUPES = '''from manimlib import *


class Filled(VMobject):
    def __init__(self, **kwargs):
        style = dict(fill_opacity=1.0)
        kwargs["stroke_width"] = 0
        super().__init__(**style, **kwargs)


class Marker(VMobject):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.add(Dot(**kwargs))


class Spread(Polygon):
    def __init__(self, *points, **kwargs):
        super().__init__(*points, color=RED, **kwargs)
'''


def test_project_classes_leave_out_what_they_set():
    from manimlib.utils.visual_editor import describe_visual_class_json, discover_custom_classes
    found = {m["name"]: m for m in discover_custom_classes({"main.py": PROJECT_DUPES})["mobjects"]}

    def names(cls_name):
        d = json.loads(describe_visual_class_json(cls_name, None, json.dumps(found[cls_name])))
        return [p["name"] for p in d["params"]]

    filled = names("Filled")
    assert "fill_opacity" not in filled and "stroke_width" not in filled and "color" in filled
    # What both VMobject and Dot take
    marker = names("Marker")
    assert "fill_opacity" in marker and "flat_stroke" in marker
    assert "radius" not in marker
    assert "color" not in names("Spread")


def test_no_listed_class_is_offered_a_param_that_breaks_it():
    import re
    env = dict(vars(manimlib), np=np)
    bad = re.compile(r"multiple values|unexpected keyword")
    for name in ("Axes", "NumberPlane", "VectorizedPoint", "BraceLabel", "Square", "Arrow", "DashedLine", "Brace"):
        cls = getattr(manimlib, name)
        specs = es.param_specs(cls)
        args = [manimlib.Square() if a == "{selected}" else eval(a, env) for a in es._required_args(specs)]
        kw = {}
        for s in specs:
            if s["kind"] == "keyword" and not s["required"] and s["default"] and not s["hidden"]:
                try:
                    kw[s["name"]] = eval(s["default"], env)
                except Exception:
                    pass
        try:
            cls(*args, **kw)
        except TypeError as exc:
            assert not bad.search(str(exc)), (name, str(exc))


def test_unsigned_and_positive_bounds():
    radius = _spec(manimlib.Circle, "radius")
    assert (radius["lower"], radius["exclusive"]) == (0.0, True)
    assert radius["min"] > 0  # the slider never sits on the forbidden 0
    assert _spec(manimlib.Torus, "r1")["lower"] == 0.0 and not _spec(manimlib.Torus, "r1")["exclusive"]
    assert _spec(manimlib.Piano, "n_white_keys")["lower"] == 1
    assert _spec(manimlib.RegularPolygon, "n")["lower"] == 3
    assert _spec(manimlib.Circle, "stroke_width")["lower"] == 0.0
    assert _spec(manimlib.Circle, "fill_opacity")["upper"] == 1.0
    # An unannotated or loosely annotated size still takes its name's bound
    assert es._hint_from_name_and_default("corner_radius", "0.5").lower == 0.0
    assert es.bound_violation(radius, -1) == "radius must be > 0"
    assert es.bound_violation(radius, 0) == "radius must be > 0"
    assert es.bound_violation(radius, 0.5) is None


def test_previews_refuse_values_past_their_bounds():
    scene = _scene()
    circle = manimlib.Circle()
    scene.add(circle)
    i = scene.mobjects.index(circle)
    res = asyncio.run(preview_live_object_params_async(scene, {
        "mob_ref": [i], "class_name": "Circle", "args": [], "kwargs": {"radius": "-1"},
        "original_args": [], "original_kwargs": {},
    }))
    assert res == {"ok": False, "error": "radius must be > 0"} and scene.mobjects[i] is circle
    res = preview_live_object_method(scene, {"mob_ref": [i], "method": "set_opacity", "args": ["1.5"], "kwargs": {}})
    assert res["ok"] is False and scene.mobjects[i] is circle


def test_parameters_that_cannot_be_set_together():
    svg = {s["name"]: s for s in es.param_specs(manimlib.SVGMobject)}
    assert svg["file_name"]["one_of"] == svg["svg_string"]["one_of"] == "source"
    assert svg["svg_string"]["widget"] == "compilable_text"
    text = {s["name"]: s for s in es.param_specs(manimlib.Text)}
    assert text["t2c"]["one_of"] == text["text2color"]["one_of"]
    assert es.call_conflict(list(svg.values()), 0, ["file_name", "svg_string"]) == "file_name and svg_string cannot be set together"
    # Positionally given counts as set
    assert es.call_conflict(list(svg.values()), 1, ["svg_string"]) is not None
    assert es.call_conflict(list(svg.values()), 0, ["svg_string", "height"]) is None


SQUARE_SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10"><rect width="10" height="10"/></svg>'


def test_svg_string_previews_when_it_parses():
    scene = _scene()
    mob = manimlib.SVGMobject(svg_string=SQUARE_SVG)
    scene.add(mob)
    i = scene.mobjects.index(mob)
    payload = {"mob_ref": [i], "class_name": "SVGMobject", "args": [], "original_args": [],
               "original_kwargs": {"svg_string": repr(SQUARE_SVG)}}
    both = asyncio.run(preview_live_object_params_async(scene, dict(payload, kwargs={"svg_string": repr(SQUARE_SVG), "file_name": '"x.svg"'})))
    assert both["ok"] is False and "cannot be set together" in both["error"] and scene.mobjects[i] is mob
    circle_svg = SQUARE_SVG.replace('<rect width="10" height="10"/>', '<circle cx="5" cy="5" r="5"/>')
    ok = asyncio.run(preview_live_object_params_async(scene, dict(payload, kwargs={"svg_string": repr(circle_svg)})))
    assert ok["ok"], ok
    bad = asyncio.run(preview_live_object_params_async(scene, dict(payload, kwargs={"svg_string": '"<svg><rect"'})))
    assert bad["ok"] is False and scene.mobjects[i] is mob


def test_shader_code_previews_only_when_it_compiles():
    scene = _scene()
    body = "return vec4f(uv * 0.5 + 0.5, 0.5, 1.0);"
    mob = manimlib.ShaderMobject(body)
    scene.add(mob)
    i = scene.mobjects.index(mob)
    payload = {"mob_ref": [i], "class_name": "ShaderMobject", "kwargs": {}, "original_args": [repr(body)], "original_kwargs": {}}
    ok = asyncio.run(preview_live_object_params_async(scene, dict(payload, args=[repr("return vec4f(uv.x, uv.y, 0.0, 1.0);")])))
    assert ok["ok"], ok
    bad = asyncio.run(preview_live_object_params_async(scene, dict(payload, args=[repr("return vec4f(uv.x + , 1.0);")])))
    assert bad["ok"] is False and scene.mobjects[i] is mob
    assert bad["error"].startswith("WGSL: expected expression"), bad["error"]
    assert "uv.x + ," in bad["error"]


def test_catalog_stand_ins_become_scene_mobjects():
    src = (
        "from manimlib import *\n\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        sq = Square()\n"
        "        c = Circle()\n"
        "        self.add(sq, c)\n"
    )
    res = apply_visual_operation(src, {"op": "add_animation", "target": "sq", "animation": "Transform", "args": ["{other}"]})
    assert res["ok"], res
    assert "Transform(sq, c)" in res["source"]
    res = apply_visual_operation(src, {"op": "add_animation", "target": "sq", "animation": "ApplyMethod",
                                       "args": ["{selected}.scale, 0.5"], "anim_kwargs": {}})
    assert res["ok"], res
    assert "{selected}" not in res["source"] and "sq.scale, 0.5" in res["source"]
    res = apply_visual_operation(src, {"op": "add_animation", "target": "sq", "animation": "ApplyFunction",
                                       "args": ["lambda m: m.shift(UP)", "{selected}"]})
    assert res["ok"], res
    assert "ApplyFunction(lambda m: m.shift(UP), sq)" in res["source"]
    alone = src.replace("        c = Circle()\n", "").replace("self.add(sq, c)", "self.add(sq)")
    res = apply_visual_operation(alone, {"op": "add_animation", "target": "sq", "animation": "Transform", "args": ["{other}"]})
    assert res["ok"], res
    assert "Transform(sq, sq.copy().shift(RIGHT * 2))" in res["source"]


def test_every_catalog_class_has_its_own_thumbnail():
    from pathlib import Path
    from manimlib.utils.editor_thumbnails import catalog_classes, own_thumbnail
    path = Path(__file__).resolve().parents[1] / "examples" / "docs" / "mobject_thumbnails.json"
    shipped = json.loads(path.read_text(encoding="utf-8"))
    run = "run python examples/scripts/generate_thumbnails.py"
    for section, found in catalog_classes().items():
        missing = sorted(n for n, c in found.items() if not own_thumbnail(c))
        assert not missing, f"{section} without an editor_thumbnail of their own ({run}): {missing}"
        assert all(own_thumbnail(c).startswith("<svg") for c in found.values())
        # The shelf's copy is what the classes say
        stale = sorted(n for n, c in found.items() if shipped[section].get(n) != own_thumbnail(c))
        assert not stale, f"{section} whose exported thumbnail is stale ({run}): {stale}"


def test_the_deploys_export_of_thumbnails_matches_the_classes():
    # Pages regenerates the shelf's JSON with export_thumbnails.py, which reads the source
    # without importing manimlib: it must find what the classes hold, in the same sections
    import importlib.util
    from pathlib import Path
    from manimlib.utils.editor_thumbnails import catalog_classes, own_thumbnail
    script = Path(__file__).resolve().parents[1] / "examples" / "scripts" / "export_thumbnails.py"
    spec = importlib.util.spec_from_file_location("export_thumbnails", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    exported = mod.collect()
    for section, found in catalog_classes().items():
        wrong = sorted(n for n, c in found.items() if exported[section].get(n) != own_thumbnail(c))
        assert not wrong, f"{section} export_thumbnails.py gets wrong: {wrong}"


def test_a_project_class_is_shown_by_its_own_thumbnail():
    from manimlib.utils.editor_thumbnails import thumbnails_json_async

    class Badge(manimlib.Circle):
        editor_thumbnail = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/></svg>'

    class Plain(manimlib.Square):
        def __init__(self, **kwargs):
            super().__init__(color=manimlib.RED, **kwargs)

    scene = Scene(file_writer_config={"write_to_movie": False, "quiet": True})
    import sys
    module = sys.modules[scene.__class__.__module__]
    module.Badge, module.Plain = Badge, Plain
    try:
        got = json.loads(asyncio.run(thumbnails_json_async(["Badge", "Plain"], scene)))
    finally:
        del module.Badge, module.Plain
    assert got["Badge"] == Badge.editor_thumbnail
    # Without one of its own it is drawn, not shown as its parent
    assert got["Plain"].startswith("<svg") and got["Plain"] != manimlib.Square.editor_thumbnail


def test_config_dicts_are_typed_by_what_they_configure():
    axis = _spec(manimlib.Axes, "axis_config")
    assert axis["widget"] == "kwargs"
    names = {f["name"] for f in axis["fields"]}
    # Axes hands each NumberLine its range and length, and every axis its unit_size
    assert "color" in names and "include_tip" in names
    assert not names & {"x_range", "width", "unit_size"}
    one = {f["name"] for f in _spec(manimlib.Axes, "x_axis_config")["fields"]}
    assert "unit_size" in one and not one & {"x_range", "width"}
    lines = {f["name"] for f in _spec(manimlib.NumberPlane, "background_line_style")["fields"]}
    assert lines == {"stroke_color", "stroke_width", "stroke_opacity"}
    tip = _spec(manimlib.NumberLine, "tip_config")
    assert {"width", "length"} <= {f["name"] for f in tip["fields"]}
    assert all(not f["required"] for f in tip["fields"])
    # What the fields say builds: an axis colored through its config
    ax = manimlib.Axes(axis_config=dict(color=manimlib.RED), y_axis_config=dict(unit_size=0.5))
    assert ax.x_axis.get_color().lower() == manimlib.RED.lower()


def test_checkmark_and_exmark_are_filled_paths():
    for cls, color in ((manimlib.Checkmark, manimlib.GREEN), (manimlib.Exmark, manimlib.RED)):
        mark = cls()
        assert isinstance(mark, manimlib.VMobject) and mark.has_points()
        assert mark.get_fill_opacity() == 1.0 and mark.get_fill_color().lower() == color.lower()
        assert abs(mark.get_height() - 0.4) < 1e-6


def test_bubble_bodies_are_one_filled_outline():
    for cls in (manimlib.Bubble, manimlib.SpeechBubble):
        assert len(cls().body.get_subpaths()) == 1


def test_pen_path_from_nodes():
    path = manimlib.PenPath([(-2, -1), ((0, 1.5), (-1, 1.5), (1, 1.5)), (2, -1)], closed=True)
    assert path.is_closed()
    assert np.allclose(path.get_start(), [-2, -1, 0])
    # Corners join by lines, the smooth anchor by curves through it
    assert abs(path.get_top()[1] - 1.5) < 0.05
    spec = _spec(manimlib.PenPath, "nodes")
    assert spec["widget"] == "path_nodes" and spec["required"] and spec["example"]


def test_a_scene_played_in_another_is_a_video_mobject():
    from manimlib.utils.editor_signatures import redirect_specs
    from manimlib.utils.visual_editor import parse_scene_visual_model
    src = (
        "from manimlib import *\n\n"
        "class InnerA(Scene):\n    def construct(self):\n        self.add(Square())\n\n"
        "class InnerB(Scene):\n    def construct(self):\n        self.add(Circle())\n\n"
        "class Main(Scene):\n    def construct(self):\n"
        "        a = VideoMobject.from_scene(InnerA, height=3).to_edge(LEFT)\n"
        "        b = VideoMobject.from_scene(InnerB, loop=True)\n"
        "        self.add(a, b)\n"
    )
    model = parse_scene_visual_model(src, "Main")
    objs = {o["var"]: o for o in model["objects"]}
    for var, scene in (("a", "InnerA"), ("b", "InnerB")):
        assert objs[var]["class_name"] == "VideoMobject" and not objs[var]["is_external"]
        assert objs[var]["constructor"]["via"] == "VideoMobject.from_scene"
        assert objs[var]["args"] == [scene]
    (redirect,) = [r for r in redirect_specs(manimlib.VideoMobject) if r["via"] == "VideoMobject.from_scene"]
    params = {s["name"]: s for s in redirect["params"]}
    # The scene is picked among the file's other scenes; no capture-device options for a scene
    assert params["scene"]["widget"] == "scene_class" and params["scene"]["required"]
    assert not {"live", "device_format", "preload", "filename"} & set(params)
    # Built on the class itself, not on an instance of a scene's object
    assert redirect["static"]
    (graph,) = [r for r in redirect_specs(manimlib.FunctionGraph) if r["callable"] == "get_graph"]
    assert not graph["static"]
