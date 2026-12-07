"""
What a written movie is published with, see datacut/scene/publishing.py: YouTube chapter
timestamps, thumbnails, aspect variants, and the CLI flags for them. None of it needs a
window or the GPU, except the render at the end, skipped where there is no ffmpeg.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from addict import Dict
from PIL import Image

from datacut.scene.publishing import (
    cover_resize,
    format_timestamp,
    parse_resolution,
    parse_thumbnail_target,
    parse_variants,
    thumbnail_file_suffix,
    variant_suffix,
    youtube_chapter_list,
    youtube_chapter_problems,
    youtube_chapters_text,
)


# Timestamps

@pytest.mark.parametrize("seconds, text", [
    (0, "00:00"), (9.99, "00:09"), (65, "01:05"), (599.5, "09:59"), (3600, "1:00:00"),
    (3725, "1:02:05"),
])
def test_format_timestamp(seconds, text):
    assert format_timestamp(seconds) == text


def test_format_timestamp_forced_hours():
    assert format_timestamp(65, hours=True) == "0:01:05"


# Chapters

def test_first_chapter_is_put_at_zero_as_intro():
    chapters = youtube_chapter_list([(12.0, "Sample space"), (40.0, "Events")], 90.0)
    assert chapters == [(0.0, 12.0, "Intro"), (12.0, 40.0, "Sample space"), (40.0, 90.0, "Events")]
    assert youtube_chapters_text(chapters) == "00:00 Intro\n00:12 Sample space\n00:40 Events\n"


def test_a_chapter_at_zero_keeps_its_name():
    chapters = youtube_chapter_list([(0.0, "Hook"), (30.0, "Body")], 60.0, intro_name="X")
    assert [name for _, _, name in chapters] == ["Hook", "Body"]


def test_chapters_together_merge_under_the_last_name_and_past_the_end_drop():
    chapters = youtube_chapter_list([(0, "A"), (10, "B"), (10, "C"), (70, "Late")], 60.0)
    assert chapters == [(0.0, 10.0, "A"), (10.0, 60.0, "C")]


def test_time_range_shifts_chapters():
    named = [(0, "A"), (20, "B"), (50, "C")]
    chapters = youtube_chapter_list(named, 100.0, time_range=(15.0, 45.0))
    # Before the cut, A is the cut's first chapter; C is after it
    assert chapters == [(0.0, 5.0, "A"), (5.0, 30.0, "B")]


def test_hours_used_on_every_line_once_needed():
    chapters = youtube_chapter_list([(0, "A"), (3700, "B")], 4000.0)
    assert youtube_chapters_text(chapters) == "0:00:00 A\n1:01:40 B\n"


def test_youtube_problems():
    assert youtube_chapter_problems([(0, 5, "A"), (5, 30, "B")])  # too few, and A too short
    ok = [(0, 10, "A"), (10, 20, "B"), (20, 40, "C")]
    assert youtube_chapter_problems(ok) == []


def test_names_are_put_on_one_line():
    chapters = youtube_chapter_list([(0, "Two\n  lines")], 30.0)
    assert chapters[0][2] == "Two lines"


# Thumbnails

def test_parse_resolution():
    assert parse_resolution("1280x720") == (1280, 720)
    assert parse_resolution("(1920, 1080)") == (1920, 1080)
    assert parse_resolution((640, 360)) == (640, 360)
    with pytest.raises(ValueError):
        parse_resolution((0, 10))


def test_cover_resize_crops_to_fill():
    image = Image.new("RGB", (1080, 1920), "red")
    out = cover_resize(image, (1280, 720))
    assert out.size == (1280, 720)


@pytest.mark.parametrize("text, target", [
    ("12.5", 12.5), ("1:05", 65.0), ("1:02:03", 3723.0), ("Results", "Results"), (None, None),
    (3, 3.0),
])
def test_parse_thumbnail_target(text, target):
    assert parse_thumbnail_target(text) == target


def test_thumbnail_file_suffix():
    assert thumbnail_file_suffix(None) == "_thumbnail"
    assert thumbnail_file_suffix("The end?") == "_thumbnail_The_end"


# Variants

def test_parse_variants():
    assert parse_variants("16:9, 9:16,16:9") == ["16:9", "9:16"]
    assert parse_variants(["1:1"]) == ["1:1"]
    assert parse_variants(None) == []


def test_variant_suffix():
    assert variant_suffix("9:16") == "_9x16"
    assert variant_suffix("shorts") == "_shorts"


def test_variant_scene_config():
    from datacut.__main__ import variant_scene_config
    config = variant_scene_config(Dict(camera_config={}, file_writer_config={}), "9:16")
    w, h = config.camera_config["resolution"]
    assert h > w and w % 2 == 0
    assert config.file_writer_config["file_name_suffix"] == "_9x16"


# The scene's side, with a stand-in scene

class FakeWriter:
    time_range = None
    output_time = 0.0
    chapter_intro_name = "Intro"


def test_scene_chapter_timestamps(tmp_path):
    from datacut.scene.scene import Scene
    scene = Scene.__new__(Scene)
    scene.time = 75.0
    scene.file_writer = FakeWriter()
    scene.named_chapters = [(10.0, "Definition"), (40.0, "Example")]
    text = Scene.get_chapter_timestamps(scene)
    assert text == "00:00 Intro\n00:10 Definition\n00:40 Example\n"
    path = Scene.export_chapters(scene, str(tmp_path / "c.txt"))
    assert Path(path).read_text(encoding="utf-8") == text


# The CLI

def test_subcommand_detection(tmp_path, monkeypatch):
    from datacut.config import running_a_subcommand
    monkeypatch.chdir(tmp_path)
    assert running_a_subcommand(["datacut", "new", "video"]) == "new"
    assert running_a_subcommand(["datacut", "scene.py", "Main"]) is None
    assert running_a_subcommand(["datacut"]) is None
    # A file called new is a scene file, as ever
    (tmp_path / "new").write_text("")
    assert running_a_subcommand(["datacut", "new", "Main"]) is None


ROOT = Path(__file__).resolve().parents[1]


def run_cli(args, cwd):
    return subprocess.run(
        [sys.executable, "-c", "import sys; from datacut.__main__ import main; sys.argv[0]='datacut'; main()", *args],
        cwd=cwd, capture_output=True, text=True, timeout=600,
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT)},
    )


def test_new_from_the_cli(tmp_path):
    result = run_cli(["new", "my_video", "--template", "explainer"], tmp_path)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "my_video" / "scenes" / "main.py").exists()
    again = run_cli(["new", "my_video"], tmp_path)
    assert again.returncode == 1 and "not empty" in again.stdout


SCENE = '''
from datacut import *

class Pub(Scene):
    def construct(self):
        sq = Square()
        self.play(ShowCreation(sq), name="Start", run_time=0.5)
        self.wait(0.5, name="Middle")
        self.thumbnail("mine")
        self.play(sq.animate.shift(RIGHT), run_time=0.5)
        self.mark_chapter("End")
        self.wait(0.5)
'''


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_render_writes_chapters_and_thumbnails(tmp_path):
    (tmp_path / "pub.py").write_text(SCENE, encoding="utf-8")
    result = run_cli([
        "pub.py", "Pub", "-w", "-l", "--fps", "15", "--thumbnail", "Middle",
        "--video_dir", str(tmp_path / "out"),
    ], tmp_path)
    if result.returncode != 0 and ("adapter" in result.stderr.lower() or "wgpu" in result.stderr.lower()):
        pytest.skip("no GPU adapter here: " + result.stderr[-300:])
    assert result.returncode == 0, result.stdout + result.stderr
    out = tmp_path / "out"
    assert (out / "Pub.mp4").exists()
    chapters = (out / "Pub.chapters.txt").read_text(encoding="utf-8").splitlines()
    assert chapters == ["00:00 Start", "00:00 Middle", "00:01 End"]
    for name in ("Pub_thumbnail_mine.png", "Pub_thumbnail_Middle.png"):
        with Image.open(out / name) as image:
            assert image.size == (1280, 720)


# DataCut CSS follows the frame's aspect

def test_css_viewport_follows_the_frame():
    from datacut.css.engine import (
        DEFAULT_VIEWPORT, CSSBinding, StyleSheet, get_default_viewport, set_default_viewport,
    )
    try:
        assert set_default_viewport(8.0 * 854 / 480, 8.0) is DEFAULT_VIEWPORT
        assert set_default_viewport(4.5, 8.0) == (4.5, 8.0)
        assert CSSBinding(StyleSheet(""), DEFAULT_VIEWPORT).viewport == (4.5, 8.0)
        # One given on purpose is kept
        assert CSSBinding(StyleSheet(""), (10.0, 5.0)).viewport == (10.0, 5.0)
    finally:
        set_default_viewport(*DEFAULT_VIEWPORT)
    assert get_default_viewport() is DEFAULT_VIEWPORT


# Vertical export (Shorts / Reels / TikTok)

def test_vertical_camera_framing_modes():
    from datacut.scene.safe_zones import get_safe_zone_bounds, vertical_camera_framing

    crop = vertical_camera_framing(aspect="9:16", safe_zone="youtube_shorts", fit="crop")
    assert crop["frame_height"] == pytest.approx(8.0)
    assert crop["frame_width"] == pytest.approx(4.5)
    assert crop["center_x"] == 0.0 and crop["center_y"] == 0.0

    contain = vertical_camera_framing(aspect="9:16", safe_zone="youtube_shorts", fit="contain")
    assert contain["frame_width"] == pytest.approx(8.0 * 16.0 / 9.0, rel=1e-4)
    assert contain["frame_height"] > contain["frame_width"]

    safe = vertical_camera_framing(aspect="9:16", safe_zone="youtube_shorts", fit="safe_zone")
    bounds = get_safe_zone_bounds("youtube_shorts", safe["frame_width"], safe["frame_height"])
    # Full 16:9 landscape width must fit inside the Shorts safe zone width
    assert bounds["width"] >= 8.0 * 16.0 / 9.0 - 1e-4
    assert bounds["height"] >= 8.0 - 1e-4
    # Shifting the camera by (center_x, center_y) puts world (0, 0) at the safe zone center
    assert safe["center_x"] == pytest.approx(-bounds["center_x"])
    assert safe["center_y"] == pytest.approx(-bounds["center_y"])

    with pytest.raises(ValueError):
        vertical_camera_framing(fit="unknown")


def test_fit_to_safe_zone_scales_and_centers():
    from datacut.mobject.geometry import Rectangle
    from datacut.scene.safe_zones import fit_to_safe_zone, get_safe_zone_bounds

    rect = Rectangle(width=10.0, height=5.0)
    fit_to_safe_zone(rect, preset="youtube_shorts", frame_width=4.5, frame_height=8.0, margin=0.1)
    bounds = get_safe_zone_bounds("youtube_shorts", 4.5, 8.0)
    assert rect.get_width() <= bounds["width"] - 0.2 + 1e-4
    assert rect.get_height() <= bounds["height"] - 0.2 + 1e-4
    assert rect.get_center()[0] == pytest.approx(bounds["center_x"], abs=1e-4)
    assert rect.get_center()[1] == pytest.approx(bounds["center_y"], abs=1e-4)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_export_vertical_writes_movie_chapters_and_thumbnail(tmp_path):
    from datacut import Circle, FadeIn, Scene, export_vertical

    class VerticalDemo(Scene):
        def construct(self):
            c = Circle(radius=1.0)
            self.play(FadeIn(c), run_time=0.25, name="Hook")
            self.wait(0.25, name="Payoff")

    res = export_vertical(
        VerticalDemo,
        platform="youtube_shorts",
        fit="safe_zone",
        resolution=(270, 480),
        fps=10,
        output_dir=str(tmp_path),
        chapters=True,
        thumbnail=True,
    )
    assert res.resolution == (270, 480)
    assert Path(res.movie_path).exists()
    assert res.chapters_path is not None and Path(res.chapters_path).exists()
    assert "00:00 Hook" in Path(res.chapters_path).read_text(encoding="utf-8")
    assert res.thumbnail_path is not None and Path(res.thumbnail_path).exists()
    with Image.open(res.thumbnail_path) as img:
        assert img.size == (270, 480)
