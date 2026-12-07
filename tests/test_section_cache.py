"""
Movies written again drawing only from the first chapter whose code or inputs changed, see
datacut/scene/section_cache.py. Scenes are written to files of their own, edited between
renders as a user would, written for real, as exact rgb, and their frames compared.
"""
from __future__ import annotations

import importlib.util
import itertools
import json
import os
import shutil
import subprocess as sp
import sys
import textwrap

import pytest

from datacut.scene.scene_file_writer import PieceMismatch
from datacut.scene.section_cache import SceneSource, inputs_key

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

_counter = itertools.count()


SCENE = '''
from datacut import *

SPEED = {speed}


class Long(Scene):
    def construct(self):
        dot = Dot().shift(3 * DOWN)
        dot.add_updater(lambda m, dt: m.shift(SPEED * dt * RIGHT))
        self.add(dot)
        square = Square().set_fill("{first}", 0.7)
        self.play(FadeIn(square), run_time=0.5, name="One")
        self.wait(0.3)
        circle = Circle(radius=0.5).set_fill("#22AA44", 1)
        self.play(ShowCreation(circle), run_time=0.5, name="Two")
        self.play(circle.animate.shift({shift} * RIGHT), run_time=0.5, name="Three")
        self.wait({last_wait})
'''


def render(folder, scene_dir, cache_sections=True, incremental=False, **values):
    """Writes the scene with `values` filled in to scene_dir/scene.py and renders it"""
    params = dict(speed=0.6, first="#3366FF", shift=1, last_wait=0.3)
    params.update(values)
    path = scene_dir / "scene.py"
    path.write_text(SCENE.format(**params), encoding="utf-8")
    # Edits of the same length within a second would otherwise run the bytecode cached of
    # the last one
    shutil.rmtree(scene_dir / "__pycache__", ignore_errors=True)
    name =f"section_cache_scene_{next(_counter)}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    scene = module.Long(
        camera_config={"resolution": (160, 90), "fps": 10},
        file_writer_config=dict(
            write_to_movie=True, quiet=True, output_directory=str(folder),
            file_name="movie", quality="lossless",
            cache_sections=cache_sections, incremental=incremental,
        ),
    )
    scene.run()
    return scene


def frames(path) -> list[str]:
    out = sp.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v", "-f", "framemd5", "-"],
                 capture_output=True, text=True).stdout
    return [line.split(",")[-1].strip() for line in out.splitlines() if not line.startswith("#")]


def taken(scene) -> list[bool]:
    """Of each piece with frames, whether it was taken from before"""
    return [bool(p[2]) for p in scene.file_writer.pieces if p[1] > 0]


@pytest.fixture
def project(tmp_path):
    scene_dir = tmp_path / "project"
    scene_dir.mkdir()
    (scene_dir / "data.csv").write_text("a,b\n1,2\n")
    return scene_dir, scene_dir / "videos", tmp_path / "whole"


def same_as_whole(out, whole, scene_dir, **values):
    render(whole, scene_dir, cache_sections=False, **values)
    return frames(out / "movie.mp4") == frames(whole / "movie.mp4")


def test_written_again_unchanged_takes_every_piece(project):
    scene_dir, out, whole = project
    first = render(out, scene_dir)
    assert taken(first) == [False] * 5
    again = render(out, scene_dir)
    assert taken(again) == [True] * 5
    assert (out / ".sections" / "movie" / "manifest.json").exists()
    assert same_as_whole(out, whole, scene_dir)


def test_an_edit_late_in_construct_draws_only_from_there(project):
    scene_dir, out, whole = project
    render(out, scene_dir)
    changed = render(out, scene_dir, shift=2)
    # One, the wait and Two are as they were; Three and what follows are drawn
    assert taken(changed) == [True, True, True, False, False]
    assert same_as_whole(out, whole, scene_dir, shift=2)


def test_an_edit_early_draws_everything_after_it(project):
    scene_dir, out, whole = project
    render(out, scene_dir)
    changed = render(out, scene_dir, first="#FF8800")
    # The square is on screen throughout, but even chapters which would look the same would
    # be drawn: nothing after a change is taken
    assert taken(changed) == [False] * 5
    assert same_as_whole(out, whole, scene_dir, first="#FF8800")


def test_a_global_an_updater_reads_draws_everything_again(project):
    # The updater's code is unchanged, and only the module's global it reads differs: the
    # fingerprint alone, as --incremental has it, cannot see that
    scene_dir, out, whole = project
    render(out, scene_dir)
    changed = render(out, scene_dir, speed=1.2)
    assert taken(changed) == [False] * 5
    assert same_as_whole(out, whole, scene_dir, speed=1.2)


def test_a_changed_input_file_draws_everything_again(project):
    scene_dir, out, _ = project
    render(out, scene_dir)
    data = scene_dir / "data.csv"
    data.write_text("a,b\n1,3\n")
    stat = os.stat(data)
    os.utime(data, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10 ** 9))
    assert taken(render(out, scene_dir)) == [False] * 5
    # The movies written in the output folder are not inputs
    assert taken(render(out, scene_dir)) == [True] * 5


def test_a_waits_duration_is_part_of_its_key(project):
    scene_dir, out, whole = project
    render(out, scene_dir, incremental=True, cache_sections=False)
    changed = render(out, scene_dir, incremental=True, cache_sections=False, last_wait=0.6)
    assert taken(changed) == [True, True, True, True, False]
    assert same_as_whole(out, whole, scene_dir, last_wait=0.6)


def test_a_piece_whose_frames_do_not_match_is_never_used(project):
    scene_dir, out, _ = project
    render(out, scene_dir)
    manifest_path = out / ".sections" / "movie" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    piece = sorted(manifest["pieces"])[0]
    manifest["pieces"][piece] += 1
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(PieceMismatch):
        render(out, scene_dir)
    assert not (out / "movie.mp4").exists()
    assert piece not in json.loads(manifest_path.read_text())["pieces"]
    # Written again, it is drawn, and the movie is whole
    scene = render(out, scene_dir)
    assert (out / "movie.mp4").exists()
    assert not all(taken(scene))


def test_unlisted_pieces_are_not_taken(project):
    scene_dir, out, _ = project
    render(out, scene_dir)
    (out / ".sections" / "movie" / "manifest.json").unlink()
    assert taken(render(out, scene_dir)) == [False] * 5


# The code run so far

def test_code_key_leaves_out_only_what_is_still_to_run(tmp_path):
    source = textwrap.dedent('''
        X = 1

        def helper():
            return probe()

        def construct():
            a = 1
            key = helper()
            b = 2
            return key
    ''')
    path = tmp_path / "mod.py"

    def key_with(text):
        path.write_text(text, encoding="utf-8")
        spec = importlib.util.spec_from_file_location(f"code_key_{next(_counter)}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        src = SceneSource(str(path))
        module.probe = lambda: src.code_key(sys._getframe(1))
        return module.construct()

    base = key_with(source)
    assert key_with(source) == base
    # After the statement under way in construct: not run yet
    assert key_with(source.replace("b = 2", "b = 3")) == base
    # Before it, in the global, or in the line itself: run
    assert key_with(source.replace("a = 1", "a = 2")) != base
    assert key_with(source.replace("X = 1", "X = 2")) != base
    assert key_with(source.replace("key = helper()", "key = helper() or 0")) != base


def test_inputs_key_sees_files_and_skips_outputs(tmp_path):
    (tmp_path / "scene.py").write_text("")
    (tmp_path / "img.png").write_bytes(b"1")
    (tmp_path / "videos").mkdir()
    (tmp_path / ".hidden").mkdir()
    scene = str(tmp_path / "scene.py")
    skipped = [os.path.normcase(os.path.abspath(tmp_path / "videos"))]
    base = inputs_key([str(tmp_path)], skipped, scene)
    (tmp_path / "videos" / "movie.mp4").write_bytes(b"x")
    (tmp_path / ".hidden" / "x").write_bytes(b"x")
    (tmp_path / "scene.py").write_text("changed")
    assert inputs_key([str(tmp_path)], skipped, scene) == base
    (tmp_path / "img.png").write_bytes(b"22")
    assert inputs_key([str(tmp_path)], skipped, scene) != base


def test_scene_file_found_for_a_module_loaded_as_the_datacut_command_does(tmp_path):
    from datacut.scene.section_cache import find_scene_file
    path = tmp_path / "loose.py"
    path.write_text("from datacut import Scene\nclass Loose(Scene):\n    def construct(self):\n        pass\n")
    # Loaded from its file, not put in sys.modules, see datacut.module_loader
    spec = importlib.util.spec_from_file_location("loose", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    scene = object.__new__(module.Loose)
    assert os.path.samefile(find_scene_file(scene), path)


@pytest.mark.parametrize("flag", ["--cache_sections", "--cache-sections"])
def test_the_flag_turns_it_on(flag):
    from datacut.config import initialize_manim_config
    assert initialize_manim_config(["scene.py", "-w", flag]).file_writer.cache_sections is True
    assert initialize_manim_config(["scene.py", "-w"]).file_writer.cache_sections is False
