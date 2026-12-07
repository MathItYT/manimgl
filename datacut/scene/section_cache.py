"""
Writing a long movie again after an edit, only what follows the edit is drawn again: every play
and wait, a chapter on the timeline, is kept as a piece of its own, and the pieces before the
first one which could have changed are taken from the last time and joined, not encoded again.

    datacut scene.py MyScene -w --cache_sections

or `cache_sections: True` under `file_writer:` in custom_config.yml.

It is datacut.scene.incremental's fingerprint of each chapter, the scene's state as it begins
(every mobject, its updaters' code, the animations, random state, clock, how the movie is
written), made stricter, for correctness over speed:

- Chained. A piece's key holds the key of the piece before it, so once one piece is drawn again
  every piece after it is too; a piece is never taken from before when anything before it was
  not (--incremental, by contrast, takes any piece whose own fingerprint is unchanged).
- The code which has run. Each key holds the scene's source file as it stands up to the play or
  wait being keyed: all of it but what is still to run of the functions under way (the rest of
  construct after the current statement, say). Changing a constant at the top of the file, a
  helper method, or another class draws everything again; changing the end of construct does
  not touch the chapters before it.
- The inputs. The run's key holds the size and modification time of every file in the scene's
  folder (other Python files, images, data, custom_config.yml, brand.yml...), in the asset
  folders the configuration names, and in the working directory when it is the scene's folder or
  the one above; DataCut's version and Python's; the animations skipped with -n; the scene class.
  Any of these changed, everything is drawn again. Hidden folders, __pycache__, virtual
  environments and the output folder are left out. Past 20000 files nothing is taken from
  before, the inputs being too many to vouch for.
- Checked. Every piece kept is listed in a manifest with its number of frames; a piece is only
  taken when listed, and one which, played again without being drawn, comes to a different
  number of frames makes the movie be left unwritten, with an error, and is deleted, so that
  writing again draws it.

A piece taken from before is still played, every animation and updater, only nothing is drawn,
so the next begins where it would have. What is not seen: files read from elsewhere than the
folders above, the network, the wall clock read by an updater while it plays, and the code of
installed packages other than DataCut's version. For those, write the movie whole.

Pieces are kept beside the movie in .sections/<Scene>/; deleting the folder starts over.
"""
from __future__ import annotations

import ast
import hashlib
import os
import sys

from datacut.logger import log

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from types import FrameType
    from datacut.scene.scene_file_writer import SceneFileWriter


KEY_VERSION = "sections-v1"
MAX_INPUT_FILES = 20000
# Folders never inputs: what tools keep, virtual environments, and DataCut's own pieces
SKIPPED_FOLDERS = {"__pycache__", "node_modules", "site-packages", "venv", "env"}


def _norm(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


class SceneSource(object):
    """The scene's source file, for keying the code run so far, see code_key"""

    def __init__(self, path: str):
        self.path = _norm(path)
        with open(path, "rb") as file:
            data = file.read()
        self.lines = data.splitlines(keepends=True)
        self.functions: dict[int, ast.AST] = {}
        try:
            tree = ast.parse(data)
        except SyntaxError:
            tree = None
        if tree is not None:
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    # A function's code starts on its first decorator's line
                    for line in [node.lineno, *(d.lineno for d in node.decorator_list)]:
                        self.functions.setdefault(line, node)
        self._filenames: dict[str, bool] = {}

    def is_this_file(self, filename: str) -> bool:
        known = self._filenames.get(filename)
        if known is None:
            known = self._filenames[filename] = _norm(filename) == self.path
        return known

    def still_to_run(self, frame: FrameType) -> tuple[int, int] | None:
        """
        Lines (first, last), counted from 1, of the function the frame runs which come after
        the statement under way, at its top level: what has not run yet. None when that cannot
        be told, a lambda say, or module level code, of which nothing is left out.
        """
        node = self.functions.get(frame.f_code.co_firstlineno)
        if node is None or node.name != frame.f_code.co_name:
            return None
        line = frame.f_lineno
        for statement in node.body:
            if statement.lineno <= line <= (statement.end_lineno or statement.lineno):
                first, last = (statement.end_lineno or statement.lineno) + 1, node.end_lineno
                return (first, last) if first <= last else None
        return None

    def code_key(self, frame: FrameType | None) -> str:
        """
        The file but for what is still to run of every function of it under way from `frame`
        up the stack. With none of it under way, the whole file.
        """
        left_out: list[tuple[int, int]] = []
        while frame is not None:
            if self.is_this_file(frame.f_code.co_filename):
                span = self.still_to_run(frame)
                if span is not None:
                    left_out.append(span)
            frame = frame.f_back
        digest = hashlib.sha256()
        for number, line in enumerate(self.lines, 1):
            if any(first <= number <= last for first, last in left_out):
                continue
            digest.update(line)
        return digest.hexdigest()


def find_scene_file(scene) -> str | None:
    """The file the scene's class is written in, whose construct is, or None"""
    import inspect
    # Its construct's own file: a module loaded from a file by the datacut command is not
    # in sys.modules, where inspect looks for a class's
    for klass in type(scene).__mro__:
        construct = klass.__dict__.get("construct")
        code = getattr(construct, "__code__", None)
        if code is not None:
            if os.path.isfile(code.co_filename):
                return code.co_filename
            break
    try:
        path = inspect.getsourcefile(type(scene))
    except (TypeError, OSError):
        return None
    if path and os.path.isfile(path):
        return path
    return None


def input_roots(scene_file: str, output_directory: str | None) -> tuple[list[str], list[str]]:
    """The folders whose files are inputs, and those inside them left out"""
    from datacut.config import manim_config
    scene_dir = os.path.dirname(_norm(scene_file))
    roots = [scene_dir]
    cwd = _norm(os.getcwd())
    if cwd in (scene_dir, os.path.dirname(scene_dir)):
        roots.append(cwd)
    directories = manim_config.get("directories", {}) or {}
    for name in ("raster_images", "vector_images", "three_d_models", "sounds", "sfx", "data"):
        folder = directories.get(name)
        if folder and os.path.isdir(folder):
            roots.append(_norm(folder))
    skipped = []
    for folder in (output_directory, directories.get("output"), directories.get("cache"),
                   directories.get("latex_cache"), directories.get("downloads")):
        if folder:
            skipped.append(_norm(folder))
    # One root inside another is walked with it
    roots = sorted(set(roots))
    roots = [r for r in roots if not any(r != o and r.startswith(o + os.sep) for o in roots)]
    return roots, skipped


def inputs_key(roots: list[str], skipped: list[str], scene_file: str) -> str | None:
    """
    The size and modification time of every file under `roots`, the scene's file aside, see
    the module's docstring; None when they are too many to vouch for
    """
    digest = hashlib.sha256()
    scene_file = _norm(scene_file)
    count = 0
    for root in roots:
        for folder, subfolders, files in os.walk(root):
            subfolders[:] = sorted(
                d for d in subfolders
                if not d.startswith(".") and d not in SKIPPED_FOLDERS
                and _norm(os.path.join(folder, d)) not in skipped
                and not os.path.exists(os.path.join(folder, d, "pyvenv.cfg"))
            )
            for name in sorted(files):
                path = os.path.join(folder, name)
                if _norm(path) == scene_file or name.endswith((".pyc", ".pyo")):
                    continue
                try:
                    stat = os.stat(path)
                except OSError:
                    continue
                count += 1
                if count > MAX_INPUT_FILES:
                    return None
                digest.update(f"{os.path.relpath(path, root)}\x1f{stat.st_size}\x1f{stat.st_mtime_ns}\x1e".encode("utf-8", "replace"))
    return digest.hexdigest()


class SectionCache(object):
    """
    The chain of keys of a movie written with cache_sections, see the module's docstring.
    `usable` is False when nothing can be taken from before: the scene's file not found, or its
    inputs too many.
    """

    def __init__(self, writer: SceneFileWriter):
        self.writer = writer
        self.usable = True
        self.chain: str | None = None
        scene_file = find_scene_file(writer.scene)
        if scene_file is None:
            log.warning("--cache_sections: the scene's source file was not found, so every chapter is drawn")
            self.usable = False
            self.source = None
            return
        self.scene_file = scene_file
        self.source = SceneSource(scene_file)

    def run_key(self) -> str:
        """What every piece of this movie depends on, see the module's docstring"""
        from datacut import __version__
        scene = self.writer.scene
        if self.source is None:
            # Nothing to vouch for the code by: a key of its own, never met again
            return os.urandom(16).hex()
        roots, skipped = input_roots(self.scene_file, self.writer.output_directory)
        inputs = inputs_key(roots, skipped, self.scene_file)
        if inputs is None:
            log.warning(
                f"--cache_sections: more than {MAX_INPUT_FILES} files beside the scene, too "
                "many to tell whether they changed, so every chapter is drawn"
            )
            self.usable = False
            inputs = os.urandom(16).hex()
        digest = hashlib.sha256()
        for part in (
            KEY_VERSION, __version__, sys.version, type(scene).__qualname__,
            scene.start_at_animation_number, scene.end_at_animation_number,
            repr(self.writer.piece_settings()), inputs,
        ):
            digest.update(repr(part).encode("utf-8", "replace") + b"\x1f")
        return digest.hexdigest()

    def next_key(self, chapter_key: str, frame: FrameType | None) -> str:
        """The key of the piece about to begin: the one before's, its chapter's, the code run"""
        if self.chain is None:
            self.chain = self.run_key()
        code = self.source.code_key(frame) if self.source is not None else ""
        digest = hashlib.sha256()
        for part in (self.chain, chapter_key, code):
            digest.update(part.encode("utf-8") + b"\x1f")
        self.chain = digest.hexdigest()
        return self.chain
