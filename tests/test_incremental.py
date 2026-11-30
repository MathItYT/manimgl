"""
Movies written again drawing only what could have changed, see manimlib/scene/incremental.py.
Small scenes are written for real, as exact rgb, and their frames compared.
"""
from __future__ import annotations

import os
import random
import subprocess as sp

import pytest

from manimlib.animation.creation import ShowCreation
from manimlib.animation.fading import FadeIn
from manimlib.animation.transform import ApplyMethod
from manimlib.constants import DOWN, RIGHT, UP
from manimlib.mobject.geometry import Circle, Dot, Square
from manimlib.mobject.types.vectorized_mobject import VGroup
from manimlib.scene.incremental import Fingerprint, chapter_key
from manimlib.scene.scene import Scene


class Small(Scene):
    color = "#3366FF"

    def construct(self):
        dot = Dot().shift(3 * DOWN)
        dot.add_updater(lambda m, dt: m.shift(0.6 * dt * RIGHT))
        self.add(dot)
        circles = VGroup(*(Circle(radius=0.3).move_to([random.uniform(-4, 4), random.uniform(-2, 2), 0]) for _ in range(4)))
        self.play(ShowCreation(circles), run_time=0.5)
        square = Square().set_fill(self.color, 0.7)
        self.play(FadeIn(square), run_time=0.5)
        self.play_background(ApplyMethod(square.shift, UP, run_time=0.8))
        self.play(circles.animate.shift(DOWN), run_time=0.5)
        self.wait(0.3)


class Changed(Small):
    color = "#FF8800"


def write(scene_class, folder, incremental: bool):
    scene = scene_class(
        camera_config={"resolution": (160, 90), "fps": 10},
        file_writer_config=dict(
            write_to_movie=True, quiet=True, output_directory=str(folder),
            file_name="movie", quality="lossless", incremental=incremental,
        ),
    )
    scene.run()
    return scene


def frames(path) -> list[str]:
    out = sp.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v", "-f", "framemd5", "-"],
                 capture_output=True, text=True).stdout
    return [line.split(",")[-1].strip() for line in out.splitlines() if not line.startswith("#")]


def drawn_and_reused(scene) -> tuple[int, int]:
    used = [p for p in scene.file_writer.pieces if p[1] > 0]
    return sum(1 for p in used if not p[2]), sum(1 for p in used if p[2])


@pytest.fixture
def folders(tmp_path):
    return tmp_path / "whole", tmp_path / "pieces"


def test_pieces_make_the_same_movie_and_are_taken_again(folders):
    whole, pieces = folders
    write(Small, whole, incremental=False)
    first = write(Small, pieces, incremental=True)
    assert drawn_and_reused(first) == (4, 0)
    assert frames(pieces / "movie.mp4") == frames(whole / "movie.mp4")
    again = write(Small, pieces, incremental=True)
    assert drawn_and_reused(again) == (0, 4)
    assert frames(pieces / "movie.mp4") == frames(whole / "movie.mp4")


def test_only_what_a_change_touches_is_drawn_again(folders):
    whole, pieces = folders
    write(Small, pieces, incremental=True)
    changed = write(Changed, pieces, incremental=True)
    # The circles drawn first are as they were; everything with the square in it is not
    assert drawn_and_reused(changed) == (3, 1)
    write(Changed, whole, incremental=False)
    assert frames(pieces / "movie.mp4") == frames(whole / "movie.mp4")
    # Pieces no longer of the scene are let go
    kept = [n for n in os.listdir(pieces / ".incremental" / "movie") if n.endswith(".mp4")]
    assert len(kept) == 4


def test_fingerprints_see_what_matters():
    def key(**changes):
        random.seed(0)
        scene = Scene(window=None, camera_config={"resolution": (160, 90), "fps": 10},
                      file_writer_config={"write_to_movie": False, "quiet": True})
        square = Square()
        if changes.get("shift"):
            square.shift(RIGHT * 1e-3)
        if changes.get("updater"):
            square.add_updater(lambda m, dt: m.rotate(dt * changes["updater"]))
        scene.add(square)
        if changes.get("random"):
            random.random()
        return chapter_key(scene, [], ("settings",))

    base = key()
    assert key() == base
    assert key(shift=True) != base
    assert key(random=True) != base
    assert key(updater=1) != key(updater=2)


def test_the_same_thing_twice_is_fingerprinted_the_same_however_python_hashes_strings():
    fp1, fp2 = Fingerprint(), Fingerprint()
    fp1.add(frozenset({"alpha", "beta", "gamma", "delta"}))
    fp2.add(frozenset({"delta", "gamma", "beta", "alpha"}))
    assert fp1.hash.hexdigest() == fp2.hash.hexdigest()
