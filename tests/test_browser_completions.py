import json
import unittest

from datacut.utils.browser_completions import (
    complete_python_source,
    hover_python_source,
    signature_help_python_source,
)


def _complete(source: str, line: int | None = None, column: int | None = None) -> dict:
    lines = source.splitlines()
    if line is None:
        line = len(lines)
    if column is None:
        column = len(lines[line - 1]) + 1
    return json.loads(complete_python_source(source, line, column))


def _labels(result: dict) -> set[str]:
    return {item["label"] for item in result["items"]}


class BrowserCompletionsTests(unittest.TestCase):
    def test_star_import_datacut_exposes_all_symbols(self):
        source = "from datacut import *\n"
        result = _complete(source, line=2, column=1)
        self.assertEqual(result["mode"], "global")
        names = _labels(result)
        # Previously missing from the hardcoded list
        for expected in ("Typst", "TypstText", "StringMobject", "VideoMobject", "Sprite", "Mesh3D", "CameraPath"):
            self.assertIn(expected, names)
        self.assertGreater(len(names), 500)

    def test_star_import_any_library(self):
        source = "from math import *\nhyp"
        result = _complete(source)
        self.assertEqual(result["mode"], "global")
        names = _labels(result)
        self.assertIn("hypot", names)

        source2 = "from statistics import *\nstd"
        result2 = _complete(source2)
        self.assertIn("stdev", _labels(result2))

    def test_manual_typing_variable_and_param(self):
        source = """from datacut import *

class Demo(Scene):
    def construct(self):
        x: StringMobject
        x.
"""
        result = _complete(source, line=6, column=11)
        self.assertEqual(result["mode"], "member")
        self.assertTrue(result["resolved"])
        names = _labels(result)
        self.assertIn("get_string", names)
        self.assertIn("select_parts", names)
        self.assertIn("set_color", names)

    def test_manual_typing_param_and_optional_and_qualified(self):
        source = """import datacut
from typing import Optional

def inspect_mob(a: Optional[datacut.StringMobject], b: datacut.Typst | None):
    a.
"""
        result = _complete(source, line=5, column=7)
        self.assertTrue(result["resolved"])
        names = _labels(result)
        self.assertIn("get_string", names)
        self.assertIn("select_parts", names)

        source_b = source.replace("    a.", "    b.")
        result_b = _complete(source_b, line=5, column=7)
        self.assertTrue(result_b["resolved"])
        self.assertIn("get_string", _labels(result_b))

    def test_automatic_typing_from_annotated_return(self):
        source = """from datacut import *

def get_fancy_typst(text: str) -> Typst:
    return Typst(text)

x = get_fancy_typst("x^2")
x.
"""
        result = _complete(source, line=7, column=3)
        self.assertTrue(result["resolved"])
        names = _labels(result)
        self.assertIn("get_string", names)
        self.assertIn("select_parts", names)
        self.assertIn("set_color", names)

    def test_automatic_typing_inferred_from_function_body(self):
        source = """from datacut import *

def get_fancy_typst(text):
    t = Typst(text)
    t.set_color(RED)
    return t

x = get_fancy_typst("x^2")
x.
"""
        result = _complete(source, line=9, column=3)
        self.assertTrue(result["resolved"])
        names = _labels(result)
        self.assertIn("get_string", names)
        self.assertIn("select_parts", names)
        self.assertIn("set_color", names)

    def test_direct_call_and_fluent_chaining(self):
        source = """from datacut import *

def get_fancy_typst(text):
    return Typst(text).set_color(BLUE).scale(1.5)

get_fancy_typst("a").
"""
        result = _complete(source, line=6, column=22)
        self.assertTrue(result["resolved"])
        names = _labels(result)
        self.assertIn("get_string", names)
        self.assertIn("shift", names)

    def test_container_subscript_and_for_loop_inference(self):
        source = """from datacut import *

items: list[Typst] = []
items[0].
"""
        result = _complete(source, line=4, column=10)
        self.assertTrue(result["resolved"])
        self.assertIn("get_string", _labels(result))

        source_loop = """from datacut import *

items = [Typst("a"), Typst("b")]
for item in items:
    item.
"""
        result_loop = _complete(source_loop, line=5, column=10)
        self.assertTrue(result_loop["resolved"])
        self.assertIn("get_string", _labels(result_loop))

    def test_user_class_self_and_inheritance(self):
        source = """from datacut import *

class CustomScene(Scene):
    label: Typst

    def helper(self):
        self.my_text = Text("hi")

    def construct(self):
        self.label.
"""
        result = _complete(source, line=10, column=20)
        self.assertTrue(result["resolved"])
        self.assertIn("get_string", _labels(result))

        source_self = source.replace("self.label.", "self.")
        result_self = _complete(source_self, line=10, column=14)
        self.assertTrue(result_self["resolved"])
        names_self = _labels(result_self)
        self.assertIn("helper", names_self)
        self.assertIn("my_text", names_self)
        self.assertIn("label", names_self)
        self.assertIn("play", names_self)
        self.assertIn("wait", names_self)

    def test_animate_proxy_completes_mobject_methods(self):
        source = """from datacut import *

t = Typst("hello")
t.animate.
"""
        result = _complete(source, line=4, column=11)
        self.assertTrue(result["resolved"])
        names = _labels(result)
        self.assertIn("shift", names)
        self.assertIn("set_color", names)

    def test_qualified_module_completion(self):
        source = """import datacut as ml

x = ml.Typst("hi")
x.
"""
        result = _complete(source, line=4, column=3)
        self.assertTrue(result["resolved"])
        self.assertIn("get_string", _labels(result))

        source_mod = """import datacut as ml

ml.Typ
"""
        result_mod = _complete(source_mod, line=3, column=7)
        self.assertTrue(result_mod["resolved"])
        self.assertIn("Typst", _labels(result_mod))

    def test_hover_scene_play_method_signature_and_doc(self):
        source = """from datacut import *

class Demo(Scene):
    def construct(self):
        self.play(FadeOut(Circle()))
"""
        # Hover over `play` on line 5 (1-based col 14..17)
        raw = hover_python_source(source, line=5, column=15)
        result = json.loads(raw)
        self.assertIsNotNone(result)
        self.assertIn("(method) def play(", result["signature"])
        self.assertIn("run_time", result["signature"])
        self.assertIn("name", result["signature"])
        self.assertNotIn("self,", result["signature"])
        self.assertIn("timeline", result["doc"])
        self.assertEqual(result["startColumn"], 14)
        self.assertEqual(result["endColumn"], 18)

    def test_hover_class_variable_and_user_function(self):
        source = """from datacut import *

def get_fancy_typst(text: str):
    \"\"\"Build a fancy Typst mobject.\"\"\"
    t = Typst(text)
    return t

x = get_fancy_typst("hi")
x.set_color(RED)
"""
        # Hover over `get_fancy_typst` on line 8
        fn_hover = json.loads(hover_python_source(source, line=8, column=8))
        self.assertEqual(fn_hover["signature"], "(function) def get_fancy_typst(text: str) -> Typst")
        self.assertIn("Build a fancy Typst mobject.", fn_hover["doc"])

        # Hover over `x` on line 9
        var_hover = json.loads(hover_python_source(source, line=9, column=1))
        self.assertEqual(var_hover["signature"], "(variable) x: Typst")

        # Hover over `set_color` on line 9
        meth_hover = json.loads(hover_python_source(source, line=9, column=5))
        self.assertIn("(method) def set_color(", meth_hover["signature"])

        # Hover over `Typst` class on line 5
        cls_hover = json.loads(hover_python_source(source, line=5, column=10))
        self.assertIn("(class) Typst(", cls_hover["signature"])

    def test_signature_help_active_parameter_for_varargs_and_kwargs(self):
        source = """from datacut import *

class Demo(Scene):
    def construct(self):
        self.play(FadeOut(Circle()), FadeIn(Square()), run_time=2)
"""
        # Inside 1st arg -> *proto_animations (index 0)
        res0 = json.loads(signature_help_python_source(source, line=5, column=20))
        self.assertIsNotNone(res0)
        self.assertEqual(res0["activeParameter"], 0)
        s0, e0 = res0["parameters"][0]["label"]
        self.assertIn("*proto_animations", res0["label"][s0:e0])
        self.assertIn("timeline", res0["doc"])

        # Inside 2nd positional arg -> still *proto_animations (index 0)
        res1 = json.loads(signature_help_python_source(source, line=5, column=40))
        self.assertEqual(res1["activeParameter"], 0)

        # Inside keyword arg `run_time=2` -> highlights `run_time`
        res_kw = json.loads(signature_help_python_source(source, line=5, column=65))
        s_kw, e_kw = res_kw["parameters"][res_kw["activeParameter"]]["label"]
        self.assertTrue(res_kw["label"][s_kw:e_kw].startswith("run_time"))

    def test_signature_help_positional_user_function(self):
        source = """from datacut import *

def move_obj(mob: Mobject, dx: float, dy: float = 0.0) -> Mobject:
    \"\"\"Move a mobject.\"\"\"
    return mob

move_obj(Circle(), 1.5, 2.0)
"""
        # 2nd arg (dx) -> index 1
        res = json.loads(signature_help_python_source(source, line=7, column=21))
        self.assertEqual(res["activeParameter"], 1)
        s, e = res["parameters"][1]["label"]
        self.assertEqual(res["label"][s:e], "dx: float")
        self.assertIn("Move a mobject.", res["doc"])

        # 3rd arg (dy) -> index 2
        res2 = json.loads(signature_help_python_source(source, line=7, column=26))
        self.assertEqual(res2["activeParameter"], 2)
        s2, e2 = res2["parameters"][2]["label"]
        self.assertEqual(res2["label"][s2:e2], "dy: float = 0.0")

    # Editor metadata from datacut.typing (Annotated[..., Example, Range, Label])

    def test_hover_on_datacut_class_lists_editor_metadata(self):
        source = 'from datacut import *\nt = Text("hi")\n'
        res = json.loads(hover_python_source(source, line=2, column=6))
        self.assertIn("**Parameters**", res["doc"])
        # Example("...") on `text`, Range of FontSize on `font_size`
        self.assertIn('e.g. `"Hello DataCut"`', res["doc"])
        self.assertIn("`font_size` = `48`: range 6–144 (step 1)", res["doc"])

    def test_hover_keeps_class_docstring_before_parameters(self):
        source = "from datacut import *\nc = Circle()\n"
        res = json.loads(hover_python_source(source, line=2, column=6))
        self.assertIn("Creates a circle.", res["doc"])
        self.assertLess(res["doc"].index("Creates a circle."), res["doc"].index("**Parameters**"))

    def test_hover_shows_label_metadata(self):
        from datacut.utils.browser_completions import _param_meta_summary
        summary = _param_meta_summary({
            "name": "radius", "label": "Radius", "min": 0, "max": 120, "step": 1,
            "lower": None, "upper": None, "widget": "float", "example": None,
        })
        self.assertEqual(summary, "*Radius* · range 0–120 (step 1)")

    def test_hover_on_user_class_has_no_editor_parameters(self):
        source = "from datacut import *\n\nclass Thing:\n    \"\"\"Mine.\"\"\"\n\nThing()\n"
        res = json.loads(hover_python_source(source, line=6, column=2))
        self.assertEqual(res["doc"], "Mine.")

    def test_signature_help_parameters_carry_editor_metadata(self):
        source = 'from datacut import *\nText("hi", '
        res = json.loads(signature_help_python_source(source, line=2, column=12))
        text_param = res["parameters"][0]
        self.assertIn('e.g. `"Hello DataCut"`', text_param["documentation"]["value"])

    def test_signature_help_kwargs_keyword_shows_its_metadata(self):
        # fill_opacity is not in Circle.__init__'s own signature, it reaches VMobject via **kwargs
        source = "from datacut import *\nCircle(fill_opacity="
        res = json.loads(signature_help_python_source(source, line=2, column=21))
        self.assertTrue(res["doc"].startswith("`fill_opacity` = `0.0`"))
        self.assertIn("range 0–1 (step 0.01)", res["doc"])

    def test_keyword_argument_completions_inside_a_datacut_call(self):
        source = "from datacut import *\nCircle(rad"
        result = _complete(source)
        item = next(i for i in result["items"] if i["label"] == "radius=")
        self.assertEqual(item["kind"], "Property")
        self.assertEqual(item["insertText"], "radius=")
        self.assertIn("range", item["documentation"])
        # Keyword arguments come before other names
        self.assertEqual(result["items"][0]["label"], "radius=")

    def test_keyword_argument_completions_need_an_argument_position(self):
        result = _complete("from datacut import *\nx = rad")
        self.assertNotIn("radius=", _labels(result))
        result = _complete("from datacut import *\nCircle(radius=1, color=RE")
        self.assertNotIn("radius=", _labels(result))


if __name__ == "__main__":
    unittest.main()
