from __future__ import annotations

import ast
import copy

SYNC_CREATE_MOBJECTS = {'Text', 'MarkupText', 'Code'}
ASYNC_CREATE_MOBJECTS = {
    'SingleStringTypst', 'Typst', 'TypstText', 'SingleStringTex', 'Tex', 'TexText',
    'DecimalNumber', 'Integer',
    'VideoMobject', 'Sprite',
    'Brace', 'LineBrace', 'BraceLabel', 'BraceText',
    'Matrix', 'DecimalMatrix', 'IntegerMatrix', 'TexMatrix', 'MobjectMatrix',
    'BulletedList', 'TexTextFromPresetString', 'Checkmark', 'Exmark', 'Title',
    'BarChart', 'Speedometer', 'Bubble', 'SpeechBubble', 'ThoughtBubble',
    'Slider', 'Textbox', 'ControlPanel',
    'Button', 'Badge', 'Toast', 'Avatar',
    'LineChart', 'AreaChart', 'ScatterPlot', 'Histogram', 'PieChart', 'DonutChart',
    'Heatmap', 'Table', 'BarChartRace',
    'BrandTitleCard', 'BrandIntro', 'BrandOutro',
    'Caption',
}

DIRECT_ASYNC_METHODS = {
    'add_numbers', 'add_coordinates', 'add_coordinate_labels',
    'add_axis_labels', 'get_axis_labels',
    'get_axis_label', 'get_x_axis_label', 'get_y_axis_label',
    'get_graph_label', 'get_number_mobject',
    'make_number_changeable', 'swap_entries_for_ellipses',
    'shift_brace', 'change_label', 'change_brace_label',
    'add_title',
    'get_subdivision_braces_and_labels',
    'get_side_braces_and_labels',
    'get_top_braces_and_labels',
    'get_bottom_braces_and_labels',
    'from_scene',
}

MAYBE_ASYNC_METHODS = {
    'get_text', 'get_tex', 'write',
    # Charts built from data: in the browser their labels come from Pango's worker
    'from_data', 'from_csv',
}

SCENE_ASYNC_OVERRIDE_METHODS = {
    'setup',
    'play', 'wait', 'wait_until', 'wait_for_word',
    'play_intro', 'play_outro', 'caption', 'hold_loop',
    'update_frame', 'update_mobjects', 'update_mobjects_in_steps',
    'on_mouse_motion', 'on_mouse_drag', 'on_mouse_press',
    'on_mouse_release', 'on_mouse_scroll',
    'on_key_press', 'on_key_release', 'on_resize', 'on_close',
    # InteractiveScene & PresentationScene
    'get_information_label', 'paste_selection',
    'go_to_slide', 'next_slide', 'previous_slide',
    'run_forward', 'run_backward',
}

NON_SCENE_ASYNC_OVERRIDE_METHODS = (
    DIRECT_ASYNC_METHODS
    | MAYBE_ASYNC_METHODS
    | {
        # Animation
        'prepare_animation', 'resolve',
        # Mobject subclasses (DecimalNumber, Matrix, Interactive, Video)
        'set_value', 'set_submobjects_from_number', 'init_glyph_cache',
        'element_to_mobject', 'create_brackets', 'create_mobject_matrix',
        'update_text', 'advance', 'increment_time',
    }
)

ASYNC_HELPER_FUNCTIONS = {
    'index_labels': 'index_labels_async',
}

SYNCHRONOUS_MOBJECT_METHODS = {
    'move_to', 'next_to', 'shift', 'scale', 'rotate', 'align_to', 'to_edge', 'to_corner',
    'set_color', 'set_stroke', 'set_fill', 'add', 'remove', 'become', 'match_x', 'match_y',
    'match_z', 'match_width', 'match_height', 'match_depth', 'set_width', 'set_height',
    'fix_in_frame', 'center', 'arrange', 'add_updater', 'remove_updater', 'update',
    'get_center', 'get_width', 'get_height', 'get_start', 'get_end', 'point_from_proportion'
}

SUPER_SYNC_ONLY_METHODS = SYNCHRONOUS_MOBJECT_METHODS - {'update'}


def _is_true_constant(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _browser_schedule_task(coro_or_val):
    import asyncio
    import inspect
    if inspect.isawaitable(coro_or_val):
        return asyncio.create_task(coro_or_val)
    return coro_or_val


async def _browser_call_async(obj, method_name: str, *args, **kwargs):
    import inspect
    async_method = getattr(obj, f'{method_name}_async', None)
    if async_method is not None:
        return await async_method(*args, **kwargs)
    res = getattr(obj, method_name)(*args, **kwargs)
    if inspect.isawaitable(res):
        return await res
    return res


def _dotted_attr_name(node: ast.AST) -> str | None:
    parts: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        parts.reverse()
        return '.'.join(parts)
    return None


class _BrowserTransformer(ast.NodeTransformer):
    def __init__(self, _visited_files: set[str] | None = None, _current_file: str | None = None):
        super().__init__()
        self.changed = False
        self.in_await = False
        self.in_lambda = False
        self.in_init = False
        self.in_async_func = False
        self.used_schedule_helper = False
        self.used_call_async_helper = False
        self.used_super_create_helper = False
        self.used_inspect = False
        self.async_create_mobjects = set(ASYNC_CREATE_MOBJECTS)
        self.sync_create_mobjects = set(SYNC_CREATE_MOBJECTS)
        self.async_helper_functions = dict(ASYNC_HELPER_FUNCTIONS)
        self.number_line_names = {'NumberLine', 'UnitInterval'}
        self.manim_module_aliases = {'datacut'}
        self.scene_base_aliases = {'Scene'}
        self.imported_module_async_classes: dict[str, set[str]] = {}
        self._visited_files = set(_visited_files) if _visited_files else set()
        self._current_file = _current_file
        self._exported_async_funcs: set[str] = set()
        self._exported_async_classes: set[str] = set()

    def _collect_manim_imports(self, tree: ast.AST) -> None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == 'datacut' or alias.name.startswith('datacut.'):
                        if alias.asname:
                            self.manim_module_aliases.add(alias.asname)
                        else:
                            self.manim_module_aliases.add(alias.name.split('.')[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module and (node.module == 'datacut' or node.module.startswith('datacut.')):
                    for alias in node.names:
                        if alias.name == '*':
                            continue
                        local_name = alias.asname or alias.name
                        if alias.name in ASYNC_CREATE_MOBJECTS:
                            self.async_create_mobjects.add(local_name)
                        elif alias.name in SYNC_CREATE_MOBJECTS:
                            self.sync_create_mobjects.add(local_name)
                        elif alias.name in ASYNC_HELPER_FUNCTIONS:
                            self.async_helper_functions[local_name] = ASYNC_HELPER_FUNCTIONS[alias.name]
                        elif alias.name in ('NumberLine', 'UnitInterval'):
                            self.number_line_names.add(local_name)
                        elif alias.name == 'Scene' or alias.name.endswith('Scene'):
                            self.scene_base_aliases.add(local_name)
                        elif alias.name[:1].islower():
                            self.manim_module_aliases.add(local_name)

        # Propagate simple module aliases like `ml = datacut`
        changed = True
        while changed:
            changed = False
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and self._is_manim_module_expr(node.value):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id not in self.manim_module_aliases:
                            self.manim_module_aliases.add(target.id)
                            changed = True

    def _resolve_local_module_file(self, mod_name: str | None, level: int = 0) -> str | None:
        import os
        import sys
        if level > 0:
            if not self._current_file:
                return None
            base_dir = os.path.dirname(os.path.abspath(self._current_file))
            for _ in range(level - 1):
                base_dir = os.path.dirname(base_dir)
            parts = mod_name.split('.') if mod_name else []
            if parts:
                candidate = os.path.join(base_dir, *parts) + '.py'
                if os.path.isfile(candidate):
                    return os.path.abspath(candidate)
                pkg_init = os.path.join(base_dir, *parts, '__init__.py')
                if os.path.isfile(pkg_init):
                    return os.path.abspath(pkg_init)
            else:
                pkg_init = os.path.join(base_dir, '__init__.py')
                if os.path.isfile(pkg_init):
                    return os.path.abspath(pkg_init)
            return None
        if not mod_name or mod_name == 'datacut' or mod_name.startswith('datacut.'):
            return None
        parts = mod_name.split('.')
        search_roots: list[str] = []
        if self._current_file:
            cur_dir = os.path.dirname(os.path.abspath(self._current_file))
            if os.path.isdir(cur_dir):
                search_roots.append(cur_dir)
        for candidate_root in ('/assets', '/assets/_datacut_plugins', os.getcwd()):
            if candidate_root and candidate_root not in search_roots and os.path.isdir(candidate_root):
                search_roots.append(candidate_root)
        # Also include user/plugin directories on sys.path (skipping stdlib / site-packages)
        for p in list(sys.path):
            if not p or p in search_roots or not os.path.isdir(p):
                continue
            low = p.replace('\\', '/').lower().rstrip('/')
            if 'site-packages' in low or 'lib/python' in low or low.endswith('/lib') or low.endswith('/dlls'):
                continue
            search_roots.append(p)
        for root in search_roots:
            candidate = os.path.join(root, *parts) + '.py'
            if os.path.isfile(candidate):
                return os.path.abspath(candidate)
            pkg_init = os.path.join(root, *parts, '__init__.py')
            if os.path.isfile(pkg_init):
                return os.path.abspath(pkg_init)
        return None

    def _discover_local_async_exports(
        self, tree: ast.AST
    ) -> tuple[set[str], dict[str, set[str]], set[str], dict[str, set[str]], set[str]]:
        """Inspect local project and plugin `.py` modules imported by `tree` to find:
        - top-level functions that become `async def`,
        - classes that gain an `@classmethod async def create(...)` (or inherit one), and
        - async methods defined on imported classes.
        """
        imported_async_names: set[str] = set()
        imported_module_async_funcs: dict[str, set[str]] = {}
        imported_async_classes: set[str] = set()
        imported_module_async_classes: dict[str, set[str]] = {}
        imported_async_methods: set[str] = set()
        file_async_cache: dict[str, tuple[set[str], set[str], set[str]]] = {}

        def _async_exports_in_file(filepath: str) -> tuple[set[str], set[str], set[str]]:
            if filepath in file_async_cache:
                return file_async_cache[filepath]
            if filepath in self._visited_files:
                return set(), set(), set()
            next_visited = set(self._visited_files)
            next_visited.add(filepath)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    mod_source = f.read()
                mod_tree = ast.parse(mod_source, filepath)
                mod_transformer = _BrowserTransformer(_visited_files=next_visited, _current_file=filepath)
                mod_tree = mod_transformer.transform(mod_tree)
                funcs: set[str] = set(mod_transformer._exported_async_funcs)
                classes: set[str] = set(mod_transformer._exported_async_classes)
                methods: set[str] = set()
                for n in getattr(mod_tree, 'body', []):
                    if isinstance(n, ast.AsyncFunctionDef):
                        funcs.add(n.name)
                    elif isinstance(n, ast.ClassDef):
                        if n.name in mod_transformer.async_create_mobjects:
                            classes.add(n.name)
                        for item in n.body:
                            if isinstance(item, ast.AsyncFunctionDef):
                                if item.name == 'create':
                                    classes.add(n.name)
                                elif item.name not in ('construct', 'setup', '__init__'):
                                    methods.add(item.name)
                    elif isinstance(n, ast.ImportFrom):
                        for al in n.names:
                            if al.name == '*':
                                continue
                            lname = al.asname or al.name
                            if lname in mod_transformer.async_create_mobjects:
                                classes.add(lname)
            except Exception:
                funcs, classes, methods = set(), set(), set()
            file_async_cache[filepath] = (funcs, classes, methods)
            return funcs, classes, methods

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and (node.module or node.level > 0):
                filepath = self._resolve_local_module_file(node.module, level=node.level)
                mod_funcs: set[str] = set()
                mod_classes: set[str] = set()
                mod_methods: set[str] = set()
                if filepath:
                    mod_funcs, mod_classes, mod_methods = _async_exports_in_file(filepath)
                    imported_async_methods.update(mod_methods)
                for alias in node.names:
                    if alias.name == '*':
                        imported_async_names.update(mod_funcs)
                        imported_async_classes.update(mod_classes)
                    else:
                        local_name = alias.asname or alias.name
                        if alias.name in mod_funcs:
                            imported_async_names.add(local_name)
                        if alias.name in mod_classes:
                            imported_async_classes.add(local_name)
                        if alias.name not in mod_funcs and alias.name not in mod_classes:
                            sub_mod = f'{node.module}.{alias.name}' if node.module else alias.name
                            sub_path = self._resolve_local_module_file(sub_mod, level=node.level)
                            if sub_path:
                                sub_funcs, sub_classes, sub_methods = _async_exports_in_file(sub_path)
                                imported_async_methods.update(sub_methods)
                                if sub_funcs:
                                    imported_module_async_funcs.setdefault(local_name, set()).update(sub_funcs)
                                if sub_classes:
                                    imported_module_async_classes.setdefault(local_name, set()).update(sub_classes)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    filepath = self._resolve_local_module_file(alias.name)
                    if not filepath:
                        continue
                    mod_funcs, mod_classes, mod_methods = _async_exports_in_file(filepath)
                    imported_async_methods.update(mod_methods)
                    local_alias = alias.asname or alias.name
                    if mod_funcs:
                        imported_module_async_funcs.setdefault(local_alias, set()).update(mod_funcs)
                    if mod_classes:
                        imported_module_async_classes.setdefault(local_alias, set()).update(mod_classes)

        return (
            imported_async_names,
            imported_module_async_funcs,
            imported_async_classes,
            imported_module_async_classes,
            imported_async_methods,
        )

    def _is_manim_module_expr(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in self.manim_module_aliases
        if isinstance(node, ast.Attribute):
            return self._is_manim_module_expr(node.value)
        return False

    def _is_create_mobject_expr(self, node: ast.AST) -> bool:
        create_names = self.async_create_mobjects | self.sync_create_mobjects
        if isinstance(node, ast.Name):
            return node.id in create_names
        if isinstance(node, ast.Attribute):
            dotted = _dotted_attr_name(node.value)
            if dotted and node.attr in self.imported_module_async_classes.get(dotted, ()):
                return True
            return node.attr in create_names and self._is_manim_module_expr(node.value)
        return False

    def _is_number_line_expr(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in self.number_line_names
        if isinstance(node, ast.Attribute):
            return node.attr in self.number_line_names and self._is_manim_module_expr(node.value)
        return False

    def transform(self, tree: ast.AST) -> ast.AST:
        self._collect_manim_imports(tree)

        # Discover async functions, async-creatable classes, and async methods from imported local/plugin modules
        (
            imported_async_names,
            imported_module_async_funcs,
            imported_async_classes,
            imported_module_async_classes,
            imported_async_methods,
        ) = self._discover_local_async_exports(tree)
        self.async_create_mobjects.update(imported_async_classes)
        self.imported_module_async_classes = imported_module_async_classes
        self._exported_async_funcs.update(imported_async_names)
        self._exported_async_classes.update(imported_async_classes)

        # Phase 0: Transform custom DecimalNumber/Integer subclasses (e.g. LiveNumber(DecimalNumber))
        # into browser-safe classes with def __init__(self, **kwargs): pass and async def create(cls, ...)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                is_async_subclass = any(
                    (isinstance(b, ast.Name) and b.id in ('DecimalNumber', 'Integer')) or
                    (isinstance(b, ast.Attribute) and b.attr in ('DecimalNumber', 'Integer'))
                    for b in node.bases
                )
                if is_async_subclass:
                    self.async_create_mobjects.add(node.name)
                    init_node = next((m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == '__init__'), None)
                    if init_node:
                        create_args = copy.deepcopy(init_node.args)
                        if create_args.args:
                            create_args.args[0].arg = 'cls'

                        create_body = []
                        if create_args.kwarg:
                            create_body.append(ast.parse(f'self = cls(**{create_args.kwarg.arg})').body[0])
                        else:
                            create_body.append(ast.parse('self = cls()').body[0])

                        for stmt in init_node.body:
                            is_super_init = False
                            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                                call = stmt.value
                                if isinstance(call.func, ast.Attribute) and call.func.attr == '__init__':
                                    if (
                                        (isinstance(call.func.value, ast.Call) and isinstance(call.func.value.func, ast.Name) and call.func.value.func.id == 'super') or
                                        (isinstance(call.func.value, ast.Name) and call.func.value.id in ('super', 'DecimalNumber', 'Integer')) or
                                        (isinstance(call.func.value, ast.Attribute) and call.func.value.attr in ('DecimalNumber', 'Integer') and self._is_manim_module_expr(call.func.value.value))
                                    ):
                                        is_super_init = True
                                        call.func.value = ast.Call(
                                            func=ast.Name(id='super', ctx=ast.Load()),
                                            args=[ast.Name(id='cls', ctx=ast.Load()), ast.Name(id='self', ctx=ast.Load())],
                                            keywords=[]
                                        )
                                        call.keywords = [kw for kw in call.keywords if kw.arg != '_skip_text_render']
                                        call.keywords.append(ast.keyword(arg='_skip_text_render', value=ast.Constant(value=True)))
                                        create_body.append(stmt)

                                        first_arg = call.args[0] if call.args else ast.Constant(value=0)
                                        cache_logic = ast.parse('''
try:
    font_key = (self.get_font_size(), tuple(sorted(((k, str(v)) for k, v in self.text_config.items()))))
except Exception:
    font_key = self.get_font_size()
if not hasattr(cls, '_glyph_cache_by_font'):
    cls._glyph_cache_by_font = {}
if font_key not in cls._glyph_cache_by_font:
    from datacut.mobject.svg.typst_mobject import Typst
    from datacut.mobject.types.vectorized_mobject import VGroup, VMobject
    chars = '0123456789.-+–, i'
    t = await Typst.create(chars, isolate=tuple(chars), font_size=self.get_font_size(), **self.text_config)
    cache = {}
    for idx, ch in enumerate(chars):
        indices = t.find_submobject_indices_by_span((idx, idx + 1))
        if indices:
            mob = VGroup(*(t.submobjects[i].copy() for i in indices))
            mob.font_size = self.get_font_size()
            cache[ch] = mob
    blank = VMobject()
    blank.font_size = self.get_font_size()
    cache[' '] = blank
    cls._glyph_cache_by_font[font_key] = cache
self._glyph_cache = cls._glyph_cache_by_font[font_key]
''').body
                                        create_body.extend(cache_logic)
                                        render = ast.Expr(value=ast.Call(
                                            func=ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()), attr='set_submobjects_from_number', ctx=ast.Load()),
                                            args=[first_arg],
                                            keywords=[]
                                        ))
                                        init_colors = ast.Expr(value=ast.Call(
                                            func=ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()), attr='init_colors', ctx=ast.Load()),
                                            args=[],
                                            keywords=[]
                                        ))
                                        draw_fills = ast.Expr(value=ast.Call(
                                            func=ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()), attr='draw_fills_together_if_disjoint', ctx=ast.Load()),
                                            args=[],
                                            keywords=[]
                                        ))
                                        create_body.append(render)
                                        create_body.append(init_colors)
                                        create_body.append(draw_fills)
                            if not is_super_init:
                                create_body.append(stmt)

                        create_body.append(ast.Return(value=ast.Name(id='self', ctx=ast.Load())))

                        create_def = ast.AsyncFunctionDef(
                            name='create',
                            args=create_args,
                            body=create_body,
                            decorator_list=[ast.Name(id='classmethod', ctx=ast.Load())],
                            returns=None
                        )

                        init_node.args = ast.arguments(
                            posonlyargs=[],
                            args=[ast.arg(arg='self')],
                            vararg=None,
                            kwonlyargs=[],
                            kw_defaults=[],
                            kwarg=ast.arg(arg='kwargs'),
                            defaults=[]
                        )
                        init_node.body = [ast.Pass()]
                        node.body.append(create_def)

                        char_to_mob_node = ast.parse('''
def char_to_mob(self, char: str):
    cache = getattr(self, '_glyph_cache', None)
    if cache and char in cache:
        return cache[char].copy()
    return super().char_to_mob(char)
''').body[0]
                        if not any(isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == 'char_to_mob' for m in node.body):
                            node.body.append(char_to_mob_node)

        # Phase 0.5: Transform functions registered via add_key_press_listner (and listener methods) into async
        key_listener_methods = {
            'add_key_press_listner', 'add_key_press_listener',
            'add_key_release_listner', 'add_key_release_listener',
        }

        for cls_node in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)):
            for method in cls_node.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for sub in ast.walk(method):
                        if isinstance(sub, ast.Call):
                            attr = None
                            if isinstance(sub.func, ast.Attribute):
                                attr = sub.func.attr
                            elif isinstance(sub.func, ast.Name):
                                attr = sub.func.id
                            if attr in key_listener_methods:
                                callback_arg = sub.args[0] if sub.args else next((k.value for k in sub.keywords if k.arg in ('callback', 'fn', 'func')), None)
                                if callback_arg is not None:
                                    if isinstance(callback_arg, ast.Attribute) and isinstance(callback_arg.value, ast.Name) and callback_arg.value.id == 'self':
                                        target = next((m for m in cls_node.body if isinstance(m, ast.FunctionDef) and m.name == callback_arg.attr), None)
                                        if target:
                                            target.__class__ = ast.AsyncFunctionDef
                                    elif isinstance(callback_arg, ast.Name):
                                        target = next((m for m in cls_node.body if isinstance(m, ast.FunctionDef) and m.name == callback_arg.id), None)
                                        if target:
                                            target.__class__ = ast.AsyncFunctionDef

        for sub in ast.walk(tree):
            if isinstance(sub, ast.Call):
                attr = None
                if isinstance(sub.func, ast.Attribute):
                    attr = sub.func.attr
                elif isinstance(sub.func, ast.Name):
                    attr = sub.func.id
                if attr in key_listener_methods:
                    callback_arg = sub.args[0] if sub.args else next((k.value for k in sub.keywords if k.arg in ('callback', 'fn', 'func')), None)
                    if callback_arg is not None:
                        target_name = None
                        if isinstance(callback_arg, ast.Attribute):
                            target_name = callback_arg.attr
                        elif isinstance(callback_arg, ast.Name):
                            target_name = callback_arg.id
                        if target_name:
                            for fn_node in ast.walk(tree):
                                if isinstance(fn_node, ast.FunctionDef) and fn_node.name == target_name:
                                    fn_node.__class__ = ast.AsyncFunctionDef

        # Phase 0.6: Transform construct and setup methods in Scene classes into async
        scene_class_names = set(self.scene_base_aliases)
        changed_scene = True
        while changed_scene:
            changed_scene = False
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and node.name not in scene_class_names:
                    if any(
                        (isinstance(b, ast.Name) and (b.id == 'Scene' or b.id.endswith('Scene') or b.id in scene_class_names)) or
                        (isinstance(b, ast.Attribute) and (b.attr == 'Scene' or b.attr.endswith('Scene') or b.attr in scene_class_names))
                        for b in node.bases
                    ):
                        scene_class_names.add(node.name)
                        changed_scene = True

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and (
                node.name in scene_class_names or any(
                    (isinstance(b, ast.Name) and (b.id == 'Scene' or b.id.endswith('Scene') or b.id in scene_class_names)) or
                    (isinstance(b, ast.Attribute) and (b.attr == 'Scene' or b.attr.endswith('Scene') or b.attr in scene_class_names))
                    for b in node.bases
                )
            ):
                for child in node.body:
                    if isinstance(child, ast.FunctionDef) and child.name in ('construct', 'setup'):
                        child.__class__ = ast.AsyncFunctionDef

        # Phase 0b: Automatically promote ANY custom/plugin class whose __init__ uses async operations
        # (Text, Typst, Table, async helpers, or other async classes) by synthesizing
        # `@classmethod async def create(cls, ...)` — no hardcoded class list required!
        class _SuperInitRewriter(ast.NodeTransformer):
            def visit_Call(self, call_node: ast.Call):
                self.generic_visit(call_node)
                if (
                    isinstance(call_node.func, ast.Attribute)
                    and call_node.func.attr == '__init__'
                    and isinstance(call_node.func.value, ast.Call)
                    and isinstance(call_node.func.value.func, ast.Name)
                    and call_node.func.value.func.id == 'super'
                    and not call_node.func.value.args
                ):
                    call_node.func.value.args = [
                        ast.Name(id='cls', ctx=ast.Load()),
                        ast.Name(id='self', ctx=ast.Load()),
                    ]
                return call_node

        def _is_scene_class(cls_node: ast.ClassDef) -> bool:
            return any(
                (isinstance(b, ast.Name) and (b.id == 'Scene' or b.id.endswith('Scene') or b.id in self.scene_base_aliases))
                or (isinstance(b, ast.Attribute) and (b.attr == 'Scene' or b.attr.endswith('Scene')))
                for b in cls_node.bases
            )

        local_async_funcs: set[str] = set()

        def _body_uses_async(fn_node: ast.FunctionDef) -> bool:
            def _walk_no_nested(node: ast.AST):
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                        continue
                    yield child
                    yield from _walk_no_nested(child)

            for sub in _walk_no_nested(fn_node):
                if isinstance(sub, ast.Await):
                    return True
                if isinstance(sub, ast.Call):
                    fn = sub.func
                    if self._is_create_mobject_expr(fn):
                        return True
                    if isinstance(fn, ast.Name) and (
                        fn.id in imported_async_names
                        or fn.id in self.async_helper_functions
                        or fn.id in local_async_funcs
                    ):
                        return True
                    if isinstance(fn, ast.Attribute):
                        if fn.attr in DIRECT_ASYNC_METHODS or fn.attr in imported_async_methods:
                            return True
                        if fn.attr in ('add_numbers', 'add_coordinates'):
                            return True
                        dotted = _dotted_attr_name(fn.value)
                        if dotted and fn.attr in imported_module_async_funcs.get(dotted, ()):
                            return True
            return False

        promoted_classes: set[str] = set()
        while True:
            promoted_any = False
            # Also track module-level helper functions that use async primitives so classes
            # calling them inside __init__ get promoted to `@classmethod async def create(...)`.
            for top_node in getattr(tree, 'body', ()):
                if isinstance(top_node, ast.AsyncFunctionDef):
                    if top_node.name not in local_async_funcs:
                        local_async_funcs.add(top_node.name)
                        promoted_any = True
                elif isinstance(top_node, ast.FunctionDef) and top_node.name not in local_async_funcs:
                    if _body_uses_async(top_node):
                        local_async_funcs.add(top_node.name)
                        promoted_any = True

            for node in ast.walk(tree):
                if not isinstance(node, ast.ClassDef):
                    continue
                if node.name in promoted_classes or node.name in self.async_create_mobjects or _is_scene_class(node):
                    continue
                has_create = any(
                    isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name == 'create'
                    for m in node.body
                )
                if has_create:
                    if any(isinstance(m, ast.AsyncFunctionDef) and m.name == 'create' for m in node.body):
                        self.async_create_mobjects.add(node.name)
                        promoted_classes.add(node.name)
                        promoted_any = True
                    continue
                init_node = next((m for m in node.body if isinstance(m, ast.FunctionDef) and m.name == '__init__'), None)
                inherits_async_create = any(self._is_create_mobject_expr(b) for b in node.bases)
                if not inherits_async_create and (init_node is None or not _body_uses_async(init_node)):
                    continue

                self.async_create_mobjects.add(node.name)
                promoted_classes.add(node.name)
                promoted_any = True

                if init_node is None:
                    # Subclass of an async-create mobject without its own __init__:
                    # inherits parent's `create`, just needs to be in `self.async_create_mobjects`.
                    continue

                create_args = copy.deepcopy(init_node.args)
                if create_args.args:
                    create_args.args[0].arg = 'cls'
                else:
                    create_args.args.insert(0, ast.arg(arg='cls'))

                alloc_stmt = ast.parse('self = cls.__new__(cls)').body[0]
                if inherits_async_create:
                    class _SuperCreateStmtRewriter(ast.NodeTransformer):
                        def __init__(self, parent_transformer):
                            self.parent = parent_transformer

                        def visit_FunctionDef(self, fn):
                            return fn

                        def visit_AsyncFunctionDef(self, fn):
                            return fn

                        def visit_ClassDef(self, cls_n):
                            return cls_n

                        def visit_Expr(self, expr_node):
                            if (
                                isinstance(expr_node.value, ast.Call)
                                and isinstance(expr_node.value.func, ast.Attribute)
                                and expr_node.value.func.attr == '__init__'
                                and isinstance(expr_node.value.func.value, ast.Call)
                                and isinstance(expr_node.value.func.value.func, ast.Name)
                                and expr_node.value.func.value.func.id == 'super'
                            ):
                                self.parent.used_super_create_helper = True
                                call_node = expr_node.value
                                super_create_call = ast.Call(
                                    func=ast.Name(id='_browser_super_create', ctx=ast.Load()),
                                    args=[
                                        ast.Name(id='cls', ctx=ast.Load()),
                                        ast.Name(id='self', ctx=ast.Load()),
                                        *call_node.args,
                                    ],
                                    keywords=call_node.keywords,
                                )
                                assign_self = ast.Assign(
                                    targets=[ast.Name(id='self', ctx=ast.Store())],
                                    value=ast.Await(value=super_create_call),
                                )
                                ast.copy_location(assign_self, expr_node)
                                return assign_self
                            return self.generic_visit(expr_node)

                    stmt_rewriter = _SuperCreateStmtRewriter(self)
                    copied_body = [
                        _SuperInitRewriter().visit(stmt_rewriter.visit(copy.deepcopy(raw_st)))
                        for raw_st in init_node.body
                    ]
                else:
                    copied_body = [
                        _SuperInitRewriter().visit(copy.deepcopy(raw_st))
                        for raw_st in init_node.body
                    ]
                ret_stmt = ast.Return(value=ast.Name(id='self', ctx=ast.Load()))
                create_fn = ast.AsyncFunctionDef(
                    name='create',
                    args=create_args,
                    body=[alloc_stmt, *copied_body, ret_stmt],
                    decorator_list=[ast.Name(id='classmethod', ctx=ast.Load())],
                    returns=None,
                )
                ast.copy_location(create_fn, init_node)
                ast.fix_missing_locations(create_fn)
                node.body.append(create_fn)
                self.changed = True
            if not promoted_any:
                break

        # Phase 1: Transform built-in async primitives (Text.create, play_async, wait_async, etc.)
        tree = self.visit(tree)

        # Phase 2: Iteratively find all functions that contain `await` and propagate to their callers
        # until a fixed point is reached.
        while True:
            all_funcs = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    all_funcs.append(node)

            async_func_names = set(imported_async_names)
            newly_marked_async = False

            for func in all_funcs:
                if func.name == '__init__':
                    continue

                has_direct_await = False
                for stmt in func.body:
                    for child in ast.walk(stmt):
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                            continue
                        if isinstance(child, ast.Await):
                            has_direct_await = True
                            break
                    if has_direct_await:
                        break

                if has_direct_await or isinstance(func, ast.AsyncFunctionDef):
                    if isinstance(func, ast.FunctionDef):
                        func.__class__ = ast.AsyncFunctionDef
                        newly_marked_async = True
                    async_func_names.add(func.name)

            # Propagate to variable aliases (e.g. _goldenlib_mathtex = mathtex)
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    if isinstance(node.value, ast.Name) and node.value.id in async_func_names:
                        for target in node.targets:
                            if isinstance(target, ast.Name):
                                async_func_names.add(target.id)

            # Build map from function node to its enclosing ClassDef (if any)
            func_to_class = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    for item in node.body:
                        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            func_to_class[item] = node

            # Classify methods by class type
            scene_class_names = set(self.scene_base_aliases)
            changed_scene = True
            while changed_scene:
                changed_scene = False
                for node in ast.walk(tree):
                    if isinstance(node, ast.ClassDef) and node.name not in scene_class_names:
                        if any(
                            (isinstance(b, ast.Name) and (b.id == 'Scene' or b.id.endswith('Scene') or b.id in scene_class_names)) or
                            (isinstance(b, ast.Attribute) and (b.attr == 'Scene' or b.attr.endswith('Scene') or b.attr in scene_class_names))
                            for b in node.bases
                        ):
                            scene_class_names.add(node.name)
                            changed_scene = True

            scene_async_methods = set()
            non_scene_async_methods = set(imported_async_methods)
            non_scene_sync_methods = set()

            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    is_sc = node.name in scene_class_names or any(
                        (isinstance(b, ast.Name) and (b.id == 'Scene' or b.id.endswith('Scene') or b.id in scene_class_names)) or
                        (isinstance(b, ast.Attribute) and (b.attr == 'Scene' or b.attr.endswith('Scene') or b.attr in scene_class_names))
                        for b in node.bases
                    )
                    for item in node.body:
                        if isinstance(item, ast.AsyncFunctionDef):
                            if is_sc:
                                scene_async_methods.add(item.name)
                            else:
                                non_scene_async_methods.add(item.name)
                        elif isinstance(item, ast.FunctionDef):
                            if not is_sc:
                                non_scene_sync_methods.add(item.name)

            non_scene_sync_methods -= non_scene_async_methods

            await_added = False
            transformer = self

            class AwaitCallTransformer(ast.NodeTransformer):
                def __init__(self, async_names, scene_async_methods, non_scene_async_methods, non_scene_sync_methods, scene_class_names):
                    super().__init__()
                    self.async_names = async_names
                    self.scene_async_methods = scene_async_methods
                    self.non_scene_async_methods = non_scene_async_methods
                    self.non_scene_sync_methods = non_scene_sync_methods
                    self.scene_class_names = scene_class_names
                    self.current_class = None
                    self.await_added = False
                    self.in_await = False
                    self.in_lambda = False
                    self.in_init = False

                def visit_ClassDef(self, node):
                    prev_class = self.current_class
                    self.current_class = node
                    node = self.generic_visit(node)
                    self.current_class = prev_class
                    return node

                def visit_FunctionDef(self, node):
                    prev_init = self.in_init
                    if node.name == '__init__':
                        self.in_init = True
                    node = self.generic_visit(node)
                    self.in_init = prev_init
                    return node

                def visit_AsyncFunctionDef(self, node):
                    prev_init = self.in_init
                    if node.name == '__init__':
                        self.in_init = True
                    node = self.generic_visit(node)
                    self.in_init = prev_init
                    return node

                def visit_Lambda(self, node):
                    prev_lambda = self.in_lambda
                    self.in_lambda = True
                    node = self.generic_visit(node)
                    self.in_lambda = prev_lambda
                    return node

                def visit_Await(self, node):
                    prev = self.in_await
                    self.in_await = True
                    node.value = self.visit(node.value)
                    self.in_await = prev
                    return node

                def visit_Call(self, node):
                    prev = self.in_await
                    self.in_await = False
                    node = self.generic_visit(node)
                    self.in_await = prev

                    if self.in_await:
                        return node

                    func_name = None
                    is_attr = False
                    if isinstance(node.func, ast.Name):
                        func_name = node.func.id
                    elif isinstance(node.func, ast.Attribute):
                        func_name = node.func.attr
                        is_attr = True

                    if func_name == '__init__':
                        return node

                    if is_attr and func_name in SYNCHRONOUS_MOBJECT_METHODS:
                        return node

                    should_await = False
                    if not is_attr:
                        if func_name in self.async_names and func_name != 'construct':
                            should_await = True
                    else:
                        val = node.func.value
                        is_self_or_super = False
                        if isinstance(val, ast.Name) and val.id in ('self', 'cls', 'scene'):
                            is_self_or_super = True
                        elif isinstance(val, ast.Call):
                            if (isinstance(val.func, ast.Name) and val.func.id == 'super') or \
                               (isinstance(val.func, ast.Attribute) and val.func.attr == 'super'):
                                is_self_or_super = True
                        elif isinstance(val, ast.Attribute) and isinstance(val.value, ast.Name) and val.value.id == 'self' and val.attr == 'scene':
                            is_self_or_super = True

                        if is_self_or_super:
                            if isinstance(val, ast.Name) and val.id in ('self', 'cls') and self.current_class is not None:
                                current_is_scene = (
                                    self.current_class.name in self.scene_class_names or
                                    any(
                                        (isinstance(b, ast.Name) and (b.id == 'Scene' or b.id.endswith('Scene') or b.id in self.scene_class_names)) or
                                        (isinstance(b, ast.Attribute) and (b.attr == 'Scene' or b.attr.endswith('Scene') or b.attr in self.scene_class_names))
                                        for b in self.current_class.bases
                                    )
                                )
                                current_class_async = {
                                    m.name for m in self.current_class.body if isinstance(m, ast.AsyncFunctionDef)
                                }
                                current_class_sync = {
                                    m.name for m in self.current_class.body if isinstance(m, ast.FunctionDef)
                                }
                                if func_name in current_class_sync:
                                    should_await = False
                                elif func_name in current_class_async and func_name != 'construct':
                                    should_await = True
                                elif current_is_scene and (func_name in self.scene_async_methods or func_name in self.async_names) and func_name != 'construct':
                                    should_await = True
                                elif not current_is_scene and func_name in self.non_scene_async_methods and func_name != 'construct':
                                    should_await = True
                            else:
                                if func_name in self.async_names and func_name != 'construct':
                                    should_await = True
                        else:
                            if func_name == 'create' and transformer._is_create_mobject_expr(val):
                                should_await = True
                            elif func_name in imported_module_async_funcs.get(_dotted_attr_name(val) or '', ()):
                                should_await = True
                            elif func_name in self.non_scene_async_methods:
                                should_await = True
                            elif func_name in self.non_scene_sync_methods:
                                should_await = False
                            elif func_name in self.scene_async_methods:
                                should_await = False
                            else:
                                should_await = False

                    if should_await:
                        if self.in_init:
                            return node
                        if self.in_lambda:
                            transformer.used_schedule_helper = True
                            return ast.copy_location(
                                ast.Call(
                                    func=ast.Name(id='_browser_schedule_task', ctx=ast.Load()),
                                    args=[node],
                                    keywords=[]
                                ),
                                node
                            )
                        else:
                            self.await_added = True
                            return ast.copy_location(ast.Await(value=node), node)

                    return node

                def visit_Starred(self, node):
                    node = self.generic_visit(node)
                    if isinstance(node.value, ast.GeneratorExp):
                        if any(isinstance(c, ast.Await) for c in ast.walk(node.value)):
                            node.value = ast.ListComp(
                                elt=node.value.elt,
                                generators=node.value.generators
                            )
                    return node

            caller_transformer = AwaitCallTransformer(
                async_func_names,
                scene_async_methods=scene_async_methods,
                non_scene_async_methods=non_scene_async_methods,
                non_scene_sync_methods=non_scene_sync_methods,
                scene_class_names=scene_class_names,
            )
            for func in all_funcs:
                prev_init = caller_transformer.in_init
                if func.name == '__init__':
                    caller_transformer.in_init = True
                caller_transformer.current_class = func_to_class.get(func)
                new_body = []
                for stmt in func.body:
                    res = caller_transformer.visit(stmt)
                    if isinstance(res, list):
                        new_body.extend(res)
                    else:
                        new_body.append(res)
                func.body = new_body
                caller_transformer.in_init = prev_init

            if caller_transformer.await_added:
                await_added = True

            if not newly_marked_async and not await_added:
                break

        # Ensure any Scene construct or setup method is AsyncFunctionDef
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                is_scene = (
                    node.name in scene_class_names or
                    any(
                        (isinstance(b, ast.Name) and (b.id == 'Scene' or b.id.endswith('Scene') or b.id in scene_class_names)) or
                        (isinstance(b, ast.Attribute) and (b.attr == 'Scene' or b.attr.endswith('Scene') or b.attr in scene_class_names))
                        for b in node.bases
                    )
                )
                if is_scene:
                    for child in node.body:
                        if isinstance(child, ast.FunctionDef) and child.name in ('construct', 'setup'):
                            child.__class__ = ast.AsyncFunctionDef

                existing_methods = {
                    m.name for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))
                }
                for base_name in ('play', 'wait', 'hold_loop'):
                    async_name = f'{base_name}_async'
                    if base_name in existing_methods and async_name not in existing_methods:
                        assign_node = ast.Assign(
                            targets=[ast.Name(id=async_name, ctx=ast.Store())],
                            value=ast.Name(id=base_name, ctx=ast.Load())
                        )
                        ast.copy_location(assign_node, node)
                        node.body.append(assign_node)

        # Phase 2.5: Transform calls to variable functions in async functions
        import builtins
        import importlib
        try:
            import datacut
            _manim_symbols = set(dir(datacut))
        except Exception:
            _manim_symbols = set()

        _builtin_names = set(dir(builtins))
        top_level_names = {
            n.name for n in getattr(tree, 'body', [])
            if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
        }
        imported_names = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                for alias in n.names:
                    imported_names.add(alias.asname or alias.name.split('.')[0])
            elif isinstance(n, ast.ImportFrom):
                if n.module and any(alias.name == '*' for alias in n.names):
                    try:
                        _star_mod = importlib.import_module(n.module)
                        _star_all = getattr(_star_mod, '__all__', None)
                        if isinstance(_star_all, (list, tuple, set)) and len(_star_all) > 0:
                            imported_names.update(x for x in _star_all if isinstance(x, str))
                        else:
                            imported_names.update(x for x in dir(_star_mod) if not x.startswith('_'))
                    except Exception:
                        pass
                for alias in n.names:
                    if alias.name != '*':
                        imported_names.add(alias.asname or alias.name)

        known_globals = (
            _builtin_names
            | _manim_symbols
            | top_level_names
            | imported_names
            | {'self', 'super', 'cls'}
            | self.async_create_mobjects
            | self.sync_create_mobjects
            | self.number_line_names
            | self.manim_module_aliases
        )

        def is_variable_call(call_node: ast.Call) -> bool:
            if not isinstance(call_node.func, ast.Name):
                return False
            if call_node.func.id in known_globals:
                return False
            return True

        def transform_statement_list(stmts: list[ast.stmt]) -> list[ast.stmt]:
            new_stmts = []
            for stmt in stmts:
                if isinstance(stmt, ast.If):
                    stmt.body = transform_statement_list(stmt.body)
                    stmt.orelse = transform_statement_list(stmt.orelse)
                    new_stmts.append(stmt)
                elif isinstance(stmt, (ast.For, ast.While)):
                    stmt.body = transform_statement_list(stmt.body)
                    stmt.orelse = transform_statement_list(stmt.orelse)
                    new_stmts.append(stmt)
                elif isinstance(stmt, ast.Try):
                    stmt.body = transform_statement_list(stmt.body)
                    for h in stmt.handlers:
                        h.body = transform_statement_list(h.body)
                    stmt.orelse = transform_statement_list(stmt.orelse)
                    stmt.finalbody = transform_statement_list(stmt.finalbody)
                    new_stmts.append(stmt)
                elif isinstance(stmt, ast.With):
                    stmt.body = transform_statement_list(stmt.body)
                    new_stmts.append(stmt)
                elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    new_stmts.append(stmt)
                elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and is_variable_call(stmt.value):
                    self.used_inspect = True
                    temp_var = '_res'
                    assign_node = ast.Assign(
                        targets=[ast.Name(id=temp_var, ctx=ast.Store())],
                        value=stmt.value
                    )
                    ast.copy_location(assign_node, stmt)
                    check_node = ast.If(
                        test=ast.Call(
                            func=ast.Attribute(
                                value=ast.Name(id='inspect', ctx=ast.Load()),
                                attr='iscoroutine',
                                ctx=ast.Load()
                            ),
                            args=[ast.Name(id=temp_var, ctx=ast.Load())],
                            keywords=[]
                        ),
                        body=[
                            ast.Assign(
                                targets=[ast.Name(id=temp_var, ctx=ast.Store())],
                                value=ast.Await(value=ast.Name(id=temp_var, ctx=ast.Load()))
                            )
                        ],
                        orelse=[]
                    )
                    ast.copy_location(check_node, stmt)
                    ast.copy_location(check_node.body[0], stmt)
                    new_stmts.extend([assign_node, check_node])
                elif isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call) and is_variable_call(stmt.value):
                    self.used_inspect = True
                    if len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                        var_name = stmt.targets[0].id
                        new_stmts.append(stmt)
                        check_node = ast.If(
                            test=ast.Call(
                                func=ast.Attribute(
                                    value=ast.Name(id='inspect', ctx=ast.Load()),
                                    attr='iscoroutine',
                                    ctx=ast.Load()
                                ),
                                args=[ast.Name(id=var_name, ctx=ast.Load())],
                                keywords=[]
                            ),
                            body=[
                                ast.Assign(
                                    targets=[ast.Name(id=var_name, ctx=ast.Store())],
                                    value=ast.Await(value=ast.Name(id=var_name, ctx=ast.Load()))
                                )
                            ],
                            orelse=[]
                        )
                        ast.copy_location(check_node, stmt)
                        ast.copy_location(check_node.body[0], stmt)
                        new_stmts.append(check_node)
                    else:
                        temp_var = '_res'
                        assign_node = ast.Assign(
                            targets=[ast.Name(id=temp_var, ctx=ast.Store())],
                            value=stmt.value
                        )
                        ast.copy_location(assign_node, stmt)
                        check_node = ast.If(
                            test=ast.Call(
                                func=ast.Attribute(
                                    value=ast.Name(id='inspect', ctx=ast.Load()),
                                    attr='iscoroutine',
                                    ctx=ast.Load()
                                ),
                                args=[ast.Name(id=temp_var, ctx=ast.Load())],
                                keywords=[]
                            ),
                            body=[
                                ast.Assign(
                                    targets=[ast.Name(id=temp_var, ctx=ast.Store())],
                                    value=ast.Await(value=ast.Name(id=temp_var, ctx=ast.Load()))
                                )
                            ],
                            orelse=[]
                        )
                        ast.copy_location(check_node, stmt)
                        ast.copy_location(check_node.body[0], stmt)
                        final_assign = ast.Assign(
                            targets=stmt.targets,
                            value=ast.Name(id=temp_var, ctx=ast.Load())
                        )
                        ast.copy_location(final_assign, stmt)
                        new_stmts.extend([assign_node, check_node, final_assign])
                elif isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Call) and is_variable_call(stmt.value):
                    self.used_inspect = True
                    temp_var = '_res'
                    assign_node = ast.Assign(
                        targets=[ast.Name(id=temp_var, ctx=ast.Store())],
                        value=stmt.value
                    )
                    ast.copy_location(assign_node, stmt)
                    check_node = ast.If(
                        test=ast.Call(
                            func=ast.Attribute(
                                value=ast.Name(id='inspect', ctx=ast.Load()),
                                attr='iscoroutine',
                                ctx=ast.Load()
                            ),
                            args=[ast.Name(id=temp_var, ctx=ast.Load())],
                            keywords=[]
                        ),
                        body=[
                            ast.Assign(
                                targets=[ast.Name(id=temp_var, ctx=ast.Store())],
                                value=ast.Await(value=ast.Name(id=temp_var, ctx=ast.Load()))
                            )
                        ],
                        orelse=[]
                    )
                    ast.copy_location(check_node, stmt)
                    ast.copy_location(check_node.body[0], stmt)
                    ret_node = ast.Return(value=ast.Name(id=temp_var, ctx=ast.Load()))
                    ast.copy_location(ret_node, stmt)
                    new_stmts.extend([assign_node, check_node, ret_node])
                else:
                    new_stmts.append(stmt)
            return new_stmts

        for node in ast.walk(tree):
            if isinstance(node, ast.AsyncFunctionDef):
                node.body = transform_statement_list(node.body)

        if self.used_inspect:
            has_inspect = any(
                isinstance(n, ast.Import) and any(alias.name == 'inspect' for alias in n.names)
                for n in getattr(tree, 'body', [])
            )
            if not has_inspect:
                idx = 0
                while idx < len(tree.body):
                    item = tree.body[idx]
                    if isinstance(item, ast.Expr) and isinstance(item.value, ast.Constant) and isinstance(item.value.value, str):
                        idx += 1
                    elif isinstance(item, ast.ImportFrom) and item.module == '__future__':
                        idx += 1
                    else:
                        break
                tree.body.insert(idx, ast.Import(names=[ast.alias(name='inspect', asname=None)]))

        if self.used_super_create_helper:
            has_super_create_helper = any(
                isinstance(n, ast.AsyncFunctionDef) and n.name == '_browser_super_create'
                for n in getattr(tree, 'body', [])
            )
            if not has_super_create_helper:
                super_create_code = (
                    "async def _browser_super_create(cls, prev_self, *args, **kwargs):\n"
                    "    import inspect\n"
                    "    pre_attrs = dict(getattr(prev_self, '__dict__', ()))\n"
                    "    create_fn = None\n"
                    "    for base in cls.__mro__[1:]:\n"
                    "        if 'create' in base.__dict__:\n"
                    "            target_cls = next((c for c in cls.__mro__[1:] if issubclass(c, base)), base)\n"
                    "            raw_create = base.__dict__['create']\n"
                    "            if isinstance(raw_create, classmethod):\n"
                    "                create_fn = raw_create.__get__(None, target_cls)\n"
                    "            else:\n"
                    "                create_fn = getattr(target_cls, 'create')\n"
                    "            break\n"
                    "    if create_fn is not None:\n"
                    "        res = create_fn(*args, **kwargs)\n"
                    "        if inspect.isawaitable(res):\n"
                    "            res = await res\n"
                    "        if type(res) is not cls:\n"
                    "            try:\n"
                    "                res.__class__ = cls\n"
                    "            except TypeError:\n"
                    "                pass\n"
                    "        for _k, _v in pre_attrs.items():\n"
                    "            if _k not in res.__dict__:\n"
                    "                res.__dict__[_k] = _v\n"
                    "        return res\n"
                    "    super(cls, prev_self).__init__(*args, **kwargs)\n"
                    "    return prev_self\n"
                )
                tree.body = ast.parse(super_create_code).body + tree.body

        if self.used_call_async_helper:
            has_call_helper = any(
                isinstance(n, ast.AsyncFunctionDef) and n.name == '_browser_call_async'
                for n in getattr(tree, 'body', [])
            )
            if not has_call_helper:
                call_helper_code = (
                    "async def _browser_call_async(obj, method_name, *args, **kwargs):\n"
                    "    import inspect\n"
                    "    async_method = getattr(obj, f'{method_name}_async', None)\n"
                    "    if async_method is not None:\n"
                    "        return await async_method(*args, **kwargs)\n"
                    "    res = getattr(obj, method_name)(*args, **kwargs)\n"
                    "    if inspect.isawaitable(res):\n"
                    "        return await res\n"
                    "    return res\n"
                )
                tree.body = ast.parse(call_helper_code).body + tree.body

        if self.used_schedule_helper:
            has_helper = any(
                isinstance(n, ast.FunctionDef) and n.name == '_browser_schedule_task'
                for n in getattr(tree, 'body', [])
            )
            if not has_helper:
                helper_code = (
                    "def _browser_schedule_task(coro_or_val):\n"
                    "    import asyncio\n"
                    "    import inspect\n"
                    "    if inspect.isawaitable(coro_or_val):\n"
                    "        return asyncio.create_task(coro_or_val)\n"
                    "    return coro_or_val\n"
                )
                tree.body = ast.parse(helper_code).body + tree.body

        return tree

    def visit_FunctionDef(self, node):
        prev_init = self.in_init
        prev_async = self.in_async_func
        if node.name == '__init__':
            self.in_init = True
        self.in_async_func = False
        node = self.generic_visit(node)
        self.in_init = prev_init
        self.in_async_func = prev_async
        return node

    def visit_AsyncFunctionDef(self, node):
        prev_init = self.in_init
        prev_async = self.in_async_func
        if node.name == '__init__':
            self.in_init = True
        self.in_async_func = True
        node = self.generic_visit(node)
        self.in_init = prev_init
        self.in_async_func = prev_async
        return node

    def visit_Lambda(self, node):
        prev = self.in_lambda
        self.in_lambda = True
        node = self.generic_visit(node)
        self.in_lambda = prev
        return node

    def visit_Await(self, node):
        previous = self.in_await
        self.in_await = True
        node.value = self.visit(node.value)
        self.in_await = previous
        return node

    def visit_ClassDef(self, node):
        is_scene_class = any(
            (
                isinstance(base, ast.Name)
                and (base.id == 'Scene' or base.id.endswith('Scene') or base.id in self.scene_base_aliases)
            )
            or (
                isinstance(base, ast.Attribute)
                and (base.attr == 'Scene' or base.attr.endswith('Scene'))
            )
            for base in node.bases
        )
        if is_scene_class:
            self.scene_base_aliases.add(node.name)

        existing_names = {
            child.name
            for child in node.body
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
        }

        if is_scene_class:
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if child.name == 'construct':
                        if isinstance(child, ast.FunctionDef):
                            child.__class__ = ast.AsyncFunctionDef
                            self.changed = True
                    elif child.name in SCENE_ASYNC_OVERRIDE_METHODS and f'{child.name}_async' not in existing_names:
                        child.__class__ = ast.AsyncFunctionDef
                        child.name = f'{child.name}_async'
                        existing_names.add(child.name)
                        self.changed = True
        else:
            for child in node.body:
                if (
                    isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and child.name in NON_SCENE_ASYNC_OVERRIDE_METHODS
                    and f'{child.name}_async' not in existing_names
                ):
                    child.__class__ = ast.AsyncFunctionDef
                    child.name = f'{child.name}_async'
                    existing_names.add(child.name)
                    self.changed = True

        node = self.generic_visit(node)
        return node

    def visit_Call(self, node):
        prev_await = self.in_await
        self.in_await = False
        node = self.generic_visit(node)
        self.in_await = prev_await

        if self.in_init:
            return node

        if (
            not self.in_await
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'create'
            and self._is_create_mobject_expr(node.func.value)
        ):
            self.changed = True
            if self.in_lambda:
                self.used_schedule_helper = True
                return ast.copy_location(
                    ast.Call(func=ast.Name(id='_browser_schedule_task', ctx=ast.Load()), args=[node], keywords=[]),
                    node
                )
            return ast.copy_location(ast.Await(node), node)

        if not self.in_await and self._is_create_mobject_expr(node.func):
            node.func = ast.Attribute(node.func, 'create', ast.Load())
            self.changed = True
            if self.in_lambda:
                self.used_schedule_helper = True
                return ast.copy_location(
                    ast.Call(func=ast.Name(id='_browser_schedule_task', ctx=ast.Load()), args=[node], keywords=[]),
                    node
                )
            return ast.copy_location(ast.Await(node), node)

        if not self.in_await and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            # Rewrite `super().<method>(...)` inside async methods to `_browser_call_async(super(), '<method>', ...)`
            # so overrides across Scene, Animation, Mobject, and user subclasses invoke the parent's
            # `*_async` version (or await an async parent override) without infinite recursion.
            if (
                self.in_async_func
                and attr != '__init__'
                and attr not in SUPER_SYNC_ONLY_METHODS
                and isinstance(node.func.value, ast.Call)
                and isinstance(node.func.value.func, ast.Name)
                and node.func.value.func.id == 'super'
            ):
                self.changed = True
                self.used_call_async_helper = True
                helper_call = ast.copy_location(
                    ast.Call(
                        func=ast.Name(id='_browser_call_async', ctx=ast.Load()),
                        args=[node.func.value, ast.Constant(value=attr), *node.args],
                        keywords=node.keywords,
                    ),
                    node,
                )
                if self.in_lambda:
                    self.used_schedule_helper = True
                    return ast.copy_location(
                        ast.Call(func=ast.Name(id='_browser_schedule_task', ctx=ast.Load()), args=[helper_call], keywords=[]),
                        node
                    )
                return ast.copy_location(ast.Await(helper_call), node)

            if attr in ('play', 'wait', 'wait_until', 'wait_for_word', 'play_intro', 'play_outro', 'caption'):
                node.func.attr = f'{attr}_async'
                self.changed = True
                if self.in_lambda:
                    self.used_schedule_helper = True
                    return ast.copy_location(
                        ast.Call(func=ast.Name(id='_browser_schedule_task', ctx=ast.Load()), args=[node], keywords=[]),
                        node
                    )
                return ast.copy_location(ast.Await(node), node)

            if attr == 'hold_loop':
                node.func.attr = 'hold_loop_async'
                self.changed = True
                if self.in_lambda:
                    self.used_schedule_helper = True
                    return ast.copy_location(
                        ast.Call(func=ast.Name(id='_browser_schedule_task', ctx=ast.Load()), args=[node], keywords=[]),
                        node
                    )
                return ast.copy_location(ast.Await(node), node)

            if attr in DIRECT_ASYNC_METHODS:
                node.func.attr = f'{attr}_async'
                self.changed = True
                if self.in_lambda:
                    self.used_schedule_helper = True
                    return ast.copy_location(
                        ast.Call(func=ast.Name(id='_browser_schedule_task', ctx=ast.Load()), args=[node], keywords=[]),
                        node
                    )
                return ast.copy_location(ast.Await(node), node)

            if attr in MAYBE_ASYNC_METHODS:
                self.changed = True
                self.used_call_async_helper = True
                helper_call = ast.copy_location(
                    ast.Call(
                        func=ast.Name(id='_browser_call_async', ctx=ast.Load()),
                        args=[node.func.value, ast.Constant(value=attr), *node.args],
                        keywords=node.keywords,
                    ),
                    node,
                )
                if self.in_lambda:
                    self.used_schedule_helper = True
                    return ast.copy_location(
                        ast.Call(func=ast.Name(id='_browser_schedule_task', ctx=ast.Load()), args=[helper_call], keywords=[]),
                        node
                    )
                return ast.copy_location(ast.Await(helper_call), node)

        if not self.in_await:
            if isinstance(node.func, ast.Name) and node.func.id in self.async_helper_functions:
                node.func.id = self.async_helper_functions[node.func.id]
                self.changed = True
                if self.in_lambda:
                    self.used_schedule_helper = True
                    return ast.copy_location(
                        ast.Call(func=ast.Name(id='_browser_schedule_task', ctx=ast.Load()), args=[node], keywords=[]),
                        node
                    )
                return ast.copy_location(ast.Await(node), node)
            if (
                isinstance(node.func, ast.Attribute)
                and node.func.attr in ASYNC_HELPER_FUNCTIONS
                and self._is_manim_module_expr(node.func.value)
            ):
                node.func.attr = ASYNC_HELPER_FUNCTIONS[node.func.attr]
                self.changed = True
                if self.in_lambda:
                    self.used_schedule_helper = True
                    return ast.copy_location(
                        ast.Call(func=ast.Name(id='_browser_schedule_task', ctx=ast.Load()), args=[node], keywords=[]),
                        node
                    )
                return ast.copy_location(ast.Await(node), node)

        if not self.in_await and self._is_number_line_expr(node.func):
            for keyword in node.keywords:
                if keyword.arg == 'include_numbers' and _is_true_constant(keyword.value):
                    keyword.value = ast.Constant(value=False)
                    helper = ast.Call(ast.Name(id='_browser_add_number_line_numbers', ctx=ast.Load()), [node], [])
                    self.changed = True
                    if self.in_lambda:
                        self.used_schedule_helper = True
                        return ast.copy_location(
                            ast.Call(func=ast.Name(id='_browser_schedule_task', ctx=ast.Load()), args=[helper], keywords=[]),
                            node
                        )
                    return ast.copy_location(ast.Await(helper), node)

        return node

    def visit_Starred(self, node):
        node = self.generic_visit(node)
        if isinstance(node.value, ast.GeneratorExp):
            if any(isinstance(c, ast.Await) for c in ast.walk(node.value)):
                node.value = ast.ListComp(
                    elt=node.value.elt,
                    generators=node.value.generators
                )
        return node


def transform_browser_source(source: str) -> str:
    tree = ast.parse(source)
    tree = _BrowserTransformer().transform(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree)


def compile_browser_source(source: str, filename: str = "<editor>", top_level_await: bool = False):
    """
    The same transform, compiled straight from the tree rather than from the code written back
    out of it, so that every line keeps its number in `source`: an error says where it is in
    what was written, and the scene's timeline knows which line each play was called from, see
    datacut.scene.timeline. The source is kept where tracebacks look for lines.

    With `top_level_await`, module-level code may await (the transform makes `Text(...)` and
    the like awaited wherever they are, so a plain script outside any Scene needs it). Running
    such code with `eval(code, namespace)` then gives a coroutine to await.
    """
    import linecache
    import os
    tree = ast.parse(source, filename)
    current_file = os.path.abspath(filename) if filename and os.path.isfile(filename) else None
    tree = _BrowserTransformer(_current_file=current_file).transform(tree)
    ast.fix_missing_locations(tree)
    flags = ast.PyCF_ALLOW_TOP_LEVEL_AWAIT if top_level_await else 0
    try:
        code = compile(tree, filename, "exec", flags=flags)
    except (SyntaxError, TypeError, ValueError):
        # A tree the transform left unfit to compile as it stands: through its text, the
        # lines' numbers being lost
        code = compile(ast.unparse(tree), filename, "exec", flags=flags)
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    return code


async def _browser_add_number_line_numbers(line):
    await line.add_numbers_async(excluding=line.numbers_to_exclude)
    return line


class _BrowserAssetsLoader:
    """Loads local `.py` modules under `/assets` through `compile_browser_source`."""

    def __init__(self, fullname: str, origin: str):
        self.fullname = fullname
        self.origin = origin

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        with open(self.origin, "r", encoding="utf-8") as f:
            source = f.read()
        module.__dict__.setdefault("_browser_schedule_task", _browser_schedule_task)
        module.__dict__.setdefault("_browser_call_async", _browser_call_async)
        module.__dict__.setdefault("_browser_add_number_line_numbers", _browser_add_number_line_numbers)
        code = compile_browser_source(source, self.origin)
        exec(code, module.__dict__, module.__dict__)


class _BrowserAssetsFinder:
    """MetaPathFinder that transforms local project `.py` files on import in Pyodide."""

    def __init__(self, root_dir: str = "/assets"):
        import os
        self.root_dir = os.path.abspath(root_dir)

    def find_spec(self, fullname: str, path=None, target=None):
        import importlib.machinery
        import os

        if not fullname or fullname == "datacut" or fullname.startswith("datacut."):
            return None
        if not os.path.isdir(self.root_dir):
            return None

        parts = fullname.split(".")
        search_dirs = [self.root_dir]
        plugins_dir = os.path.join(self.root_dir, "_datacut_plugins")
        if os.path.isdir(plugins_dir):
            search_dirs.append(plugins_dir)

        for base_dir in search_dirs:
            py_file = os.path.join(base_dir, *parts) + ".py"
            if os.path.isfile(py_file):
                loader = _BrowserAssetsLoader(fullname, py_file)
                return importlib.machinery.ModuleSpec(fullname, loader, origin=py_file)

            pkg_dir = os.path.join(base_dir, *parts)
            if os.path.isdir(pkg_dir):
                pkg_init = os.path.join(pkg_dir, "__init__.py")
                if os.path.isfile(pkg_init):
                    loader = _BrowserAssetsLoader(fullname, pkg_init)
                    spec = importlib.machinery.ModuleSpec(fullname, loader, origin=pkg_init, is_package=True)
                    spec.submodule_search_locations = [pkg_dir]
                    return spec
                # Namespace package (directory without __init__.py, e.g. `utils/tarjetas.py`)
                spec = importlib.machinery.ModuleSpec(fullname, None, is_package=True)
                spec.submodule_search_locations = [pkg_dir]
                return spec

        return None


def install_browser_import_hook(root_dir: str = "/assets") -> None:
    """Ensure local project modules under `root_dir` are browser-transformed when imported."""
    import os
    import sys

    abs_root = os.path.abspath(root_dir)
    for finder in sys.meta_path:
        if isinstance(finder, _BrowserAssetsFinder) and finder.root_dir == abs_root:
            return
    sys.meta_path.insert(0, _BrowserAssetsFinder(abs_root))


__all__ = [
    'SYNC_CREATE_MOBJECTS', 'ASYNC_CREATE_MOBJECTS', 'DIRECT_ASYNC_METHODS',
    'MAYBE_ASYNC_METHODS', 'ASYNC_HELPER_FUNCTIONS', '_browser_schedule_task',
    '_browser_call_async', '_browser_add_number_line_numbers',
    'install_browser_import_hook', 'transform_browser_source',
    'compile_browser_source',
]
