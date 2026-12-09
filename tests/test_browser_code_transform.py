import ast
import asyncio
import inspect
import unittest

from datacut.utils.browser_code_transform import transform_browser_source


class BrowserCodeTransformTests(unittest.TestCase):
    def test_key_listener_callback_transformed_to_async(self):
        source = """
class Handler:
    def __init__(self, catcher):
        catcher.add_key_press_listner(self._key)

    def _key(self, mob, data):
        return False
"""
        transformed = transform_browser_source(source)
        self.assertIn("async def _key(self, mob, data):", transformed)

    def test_variable_call_in_async_func_bare_expr(self):
        source = """
class Handler:
    def __init__(self, catcher):
        catcher.add_key_press_listner(self._key)

    def _key(self, mob, data):
        fn = self.keys.get('r')
        if fn is None:
            return None
        fn()
        return False
"""
        transformed = transform_browser_source(source)
        self.assertIn("async def _key(self, mob, data):", transformed)
        self.assertIn("_res = fn()", transformed)
        self.assertIn("if inspect.iscoroutine(_res):", transformed)
        self.assertIn("_res = await _res", transformed)
        self.assertIn("import inspect", transformed)

    def test_variable_call_in_async_func_assignment(self):
        source = """
async def run_callback(callback):
    result = callback()
    return result
"""
        transformed = transform_browser_source(source)
        self.assertIn("result = callback()", transformed)
        self.assertIn("if inspect.iscoroutine(result):", transformed)
        self.assertIn("result = await result", transformed)

    def test_variable_call_in_async_func_return(self):
        source = """
async def run_callback(callback):
    return callback()
"""
        transformed = transform_browser_source(source)
        self.assertIn("_res = callback()", transformed)
        self.assertIn("if inspect.iscoroutine(_res):", transformed)
        self.assertIn("_res = await _res", transformed)
        self.assertIn("return _res", transformed)

    def test_builtins_and_methods_not_treated_as_variable_calls(self):
        source = """
async def handler(data):
    ch = chr(data['symbol'])
    length = len(data)
    print(ch, length)
    items = list(range(10))
    return items
"""
        transformed = transform_browser_source(source)
        # Builtins should not be wrapped with inspect checks
        self.assertNotIn("iscoroutine", transformed)
        self.assertIn("chr(data['symbol'])", transformed)
        self.assertIn("len(data)", transformed)
        self.assertIn("print(ch, length)", transformed)

    def test_runtime_execution_with_sync_and_async_callbacks(self):
        source = """
class Handler:
    def __init__(self, catcher):
        self.keys = {}
        catcher.add_key_press_listner(self._key)

    def _key(self, mob, data):
        fn = self.keys.get(data['char'])
        if fn is None:
            return None
        fn()
        return False
"""
        transformed = transform_browser_source(source)
        scope = {}
        exec(transformed, scope)
        HandlerClass = scope["Handler"]

        class FakeCatcher:
            def add_key_press_listner(self, cb):
                self.cb = cb

        catcher = FakeCatcher()
        handler = HandlerClass(catcher)

        # 1. Test synchronous callback
        sync_called = False

        def sync_fn():
            nonlocal sync_called
            sync_called = True

        handler.keys["s"] = sync_fn
        res_sync = asyncio.run(catcher.cb(None, {"char": "s"}))
        self.assertTrue(sync_called)
        self.assertEqual(res_sync, False)

        # 2. Test asynchronous callback (coroutine function)
        async_called = False

        async def async_fn():
            nonlocal async_called
            await asyncio.sleep(0.01)
            async_called = True

        handler.keys["a"] = async_fn
        res_async = asyncio.run(catcher.cb(None, {"char": "a"}))
        self.assertTrue(async_called)
        self.assertEqual(res_async, False)

    def test_scene_setup_transformed_to_async(self):
        source = """
class MyScene(Scene):
    def setup(self):
        super().setup()
        self.val = 42

    def construct(self):
        self.wait(1)
"""
        transformed = transform_browser_source(source)
        self.assertIn("async def setup(self):", transformed)
        self.assertIn("await super().setup()", transformed)
        self.assertIn("async def construct(self):", transformed)

    def test_non_scene_sync_methods_not_awaited_when_scene_has_same_name(self):
        source = """
class LiveValue:
    def reset(self, notify=True):
        return self

class MyScene(Scene):
    def reset(self):
        for v in self.lives:
            v.reset(notify=False)
        self.wait(1)
"""
        transformed = transform_browser_source(source)
        self.assertIn("def reset(self, notify=True):", transformed)
        self.assertIn("async def reset(self):", transformed)
        self.assertIn("v.reset(notify=False)", transformed)
        self.assertNotIn("await v.reset", transformed)

    def test_runtime_execution_livevalue_reset_no_cant_be_awaited_error(self):
        source = """
class LiveValue:
    def __init__(self, val):
        self.initial = val
        self.val = val

    def reset(self, notify=True):
        self.val = self.initial
        return self

class DummyScene(Scene):
    def __init__(self):
        self.lives = [LiveValue(10), LiveValue(20)]
        self.waited = False

    async def wait_async(self, t):
        self.waited = True

    def reset(self):
        for v in self.lives:
            v.reset(notify=False)
        self.wait(1)
"""
        transformed = transform_browser_source(source)
        scope = {"Scene": object}
        exec(transformed, scope)
        DummySceneClass = scope["DummyScene"]

        scene = DummySceneClass()
        scene.lives[0].val = 99
        scene.lives[1].val = 88

        # Calling reset should succeed and NOT raise "LiveValue object can't be awaited"
        asyncio.run(scene.reset())

        self.assertEqual(scene.lives[0].val, 10)
        self.assertEqual(scene.lives[1].val, 20)
        self.assertTrue(scene.waited)

    def test_import_datacut_qualified_mobjects_transformed(self):
        source = """
import datacut

class MyScene(datacut.Scene):
    def make_label(self):
        return datacut.Typst("x^2")

    def construct(self):
        title = datacut.Text("Hello")
        formula = self.make_label()
        explicit = datacut.Typst.create("y^2")
        line = datacut.NumberLine(include_numbers=True)
        self.play(datacut.Write(title))
        self.wait(1)
"""
        transformed = transform_browser_source(source)
        compile(transformed, "<string>", "exec")
        self.assertIn("async def make_label(self):", transformed)
        self.assertIn("return await datacut.Typst.create('x^2')", transformed)
        self.assertIn("async def construct(self):", transformed)
        self.assertIn("title = await datacut.Text.create('Hello')", transformed)
        self.assertIn("formula = await self.make_label()", transformed)
        self.assertIn("explicit = await datacut.Typst.create('y^2')", transformed)
        self.assertIn(
            "line = await _browser_add_number_line_numbers(datacut.NumberLine(include_numbers=False))",
            transformed,
        )
        self.assertIn("await self.play_async(datacut.Write(title))", transformed)
        self.assertIn("await self.wait_async(1)", transformed)

    def test_import_datacut_aliases_and_submodules(self):
        source = """
import datacut as ml
import datacut.mobject.svg.typst_mobject as tm
from datacut import Typst as MyTypst, NumberLine as NL, Scene as Base

class Demo(Base):
    def construct(self):
        a = ml.Typst("a")
        b = tm.Typst("b")
        c = MyTypst("c")
        d = ml.mobject.svg.typst_mobject.Typst("d")
        e = NL(include_numbers=True)
        other = unrelated.Typst("keep")
"""
        transformed = transform_browser_source(source)
        compile(transformed, "<string>", "exec")
        self.assertIn("async def construct(self):", transformed)
        self.assertIn("a = await ml.Typst.create('a')", transformed)
        self.assertIn("b = await tm.Typst.create('b')", transformed)
        self.assertIn("c = await MyTypst.create('c')", transformed)
        self.assertIn("d = await ml.mobject.svg.typst_mobject.Typst.create('d')", transformed)
        self.assertIn(
            "e = await _browser_add_number_line_numbers(NL(include_numbers=False))",
            transformed,
        )
        self.assertIn("other = unrelated.Typst('keep')", transformed)
        self.assertNotIn("unrelated.Typst.create", transformed)

    def test_local_imported_module_transformed_and_awaited(self):
        import importlib
        import os
        import sys
        import tempfile
        from datacut.utils.browser_code_transform import install_browser_import_hook

        with tempfile.TemporaryDirectory() as tmpdir:
            utils_dir = os.path.join(tmpdir, "utils")
            os.makedirs(utils_dir)
            tarjetas_path = os.path.join(utils_dir, "tarjetas.py")
            with open(tarjetas_path, "w", encoding="utf-8") as f:
                f.write(
                    "def crear_tarjeta(titulo, formula):\n"
                    "    etiqueta = Text(titulo)\n"
                    "    ecuacion = Typst(formula)\n"
                    "    return (etiqueta, ecuacion)\n"
                )

            main_source = (
                "from utils.tarjetas import crear_tarjeta\n"
                "class ProyectoModular(Scene):\n"
                "    def construct(self):\n"
                "        t1 = crear_tarjeta('Euler', 'e^(i pi) + 1 = 0')\n"
            )

            old_cwd = os.getcwd()
            old_meta = list(sys.meta_path)
            try:
                os.chdir(tmpdir)
                transformed = transform_browser_source(main_source)
                self.assertIn("t1 = await crear_tarjeta('Euler', 'e^(i pi) + 1 = 0')", transformed)

                # Also verify the import hook compiles utils.tarjetas into an async function
                install_browser_import_hook(tmpdir)
                for k in list(sys.modules):
                    if k == "utils" or k.startswith("utils."):
                        sys.modules.pop(k, None)
                mod = importlib.import_module("utils.tarjetas")
                self.assertTrue(inspect.iscoroutinefunction(mod.crear_tarjeta))
            finally:
                os.chdir(old_cwd)
                sys.meta_path[:] = old_meta
                for k in list(sys.modules):
                    if k == "utils" or k.startswith("utils."):
                        sys.modules.pop(k, None)

    def test_brace_matrix_and_browser_mobject_methods_transformed(self):
        source = (
            "from datacut import *\n"
            "class Demo(Scene):\n"
            "    def construct(self):\n"
            "        sq = Square()\n"
            "        b = Brace(sq, DOWN)\n"
            "        lbl1 = b.get_text('hola')\n"
            "        lbl2 = b.get_tex('x^2')\n"
            "        bl = BraceLabel(sq, 'y')\n"
            "        bl.change_label('z')\n"
            "        m = Matrix([[1, 2], [3, 4]])\n"
            "        t = Title('Titulo')\n"
            "        axes = Axes()\n"
            "        gl = axes.get_graph_label(axes.get_graph(lambda x: x), 'x')\n"
            "        eq = Tex('x = 1.0')\n"
            "        dec = eq.make_number_changeable('1.0')\n"
            "        idx = index_labels(eq)\n"
            "        nl = NumberLine(include_numbers=True)\n"
            "        ui = UnitInterval(include_numbers=True)\n"
        )
        transformed = transform_browser_source(source)
        self.assertIn("b = await Brace.create(sq, DOWN)", transformed)
        self.assertIn("lbl1 = await _browser_call_async(b, 'get_text', 'hola')", transformed)
        self.assertIn("lbl2 = await _browser_call_async(b, 'get_tex', 'x^2')", transformed)
        self.assertIn("bl = await BraceLabel.create(sq, 'y')", transformed)
        self.assertIn("await bl.change_label_async('z')", transformed)
        self.assertIn("m = await Matrix.create([[1, 2], [3, 4]])", transformed)
        self.assertIn("t = await Title.create('Titulo')", transformed)
        self.assertIn("gl = await axes.get_graph_label_async(", transformed)
        self.assertIn("dec = await eq.make_number_changeable_async('1.0')", transformed)
        self.assertIn("idx = await index_labels_async(eq)", transformed)
        self.assertIn("nl = await _browser_add_number_line_numbers(NumberLine(include_numbers=False))", transformed)
        self.assertIn("ui = await _browser_add_number_line_numbers(UnitInterval(include_numbers=False))", transformed)
        # Ensure helper was injected
        self.assertIn("async def _browser_call_async(", transformed)

    def test_browser_call_async_dispatches_sync_and_async_safely(self):
        import asyncio
        from datacut.utils.browser_code_transform import _browser_call_async

        class SyncObj:
            def get_tex(self):
                return "x^2"

        class AsyncObj:
            def get_tex(self, s):
                raise AssertionError("sync method should not be called")

            async def get_tex_async(self, s):
                return f"async:{s}"

        # Drive coroutines manually without asyncio.run (sandbox-safe)
        coro1 = _browser_call_async(SyncObj(), "get_tex")
        try:
            coro1.send(None)
        except StopIteration as e:
            self.assertEqual(e.value, "x^2")

        coro2 = _browser_call_async(AsyncObj(), "get_tex", "y")
        try:
            coro2.send(None)
        except StopIteration as e:
            self.assertEqual(e.value, "async:y")

    def test_custom_class_with_async_init_automatically_promoted(self):
        source = """
from datacut import *

class MyCard(VGroup):
    def __init__(self, title):
        super().__init__()
        self.label = Text(title)
        self.add(self.label)

class Deck(VGroup):
    def __init__(self, items):
        super().__init__()
        for item in items:
            self.add(MyCard(item))

class Demo(Scene):
    def construct(self):
        d = Deck(["A", "B"])
        self.add(d)
"""
        transformed = transform_browser_source(source)
        compile(transformed, "<string>", "exec")
        self.assertIn("async def create(cls, title):", transformed)
        self.assertIn("self.label = await Text.create(title)", transformed)
        self.assertIn("async def create(cls, items):", transformed)
        self.assertIn("self.add(await MyCard.create(item))", transformed)
        self.assertIn("d = await Deck.create(['A', 'B'])", transformed)

    def test_imported_plugin_class_automatically_promoted_and_awaited(self):
        import importlib
        import os
        import sys
        import tempfile
        from datacut.utils.browser_code_transform import install_browser_import_hook

        with tempfile.TemporaryDirectory() as tmpdir:
            plugin_path = os.path.join(tmpdir, "my_plugin_mod.py")
            with open(plugin_path, "w", encoding="utf-8") as f:
                f.write(
                    "class CustomBadge:\n"
                    "    def __init__(self, label):\n"
                    "        self.t = Text(label)\n"
                )

            main_source = (
                "from my_plugin_mod import CustomBadge\n"
                "class PluginDemo(Scene):\n"
                "    def construct(self):\n"
                "        b = CustomBadge('Hi')\n"
            )

            old_cwd = os.getcwd()
            old_meta = list(sys.meta_path)
            old_path = list(sys.path)
            try:
                os.chdir(tmpdir)
                sys.path.insert(0, tmpdir)
                transformed = transform_browser_source(main_source)
                self.assertIn("b = await CustomBadge.create('Hi')", transformed)

                install_browser_import_hook(tmpdir)
                sys.modules.pop("my_plugin_mod", None)
                mod = importlib.import_module("my_plugin_mod")
                self.assertTrue(hasattr(mod.CustomBadge, "create"))
                self.assertTrue(inspect.iscoroutinefunction(mod.CustomBadge.create))
            finally:
                os.chdir(old_cwd)
                sys.meta_path[:] = old_meta
                sys.path[:] = old_path
                sys.modules.pop("my_plugin_mod", None)


if __name__ == "__main__":
    unittest.main()

