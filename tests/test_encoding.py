"""
How movies are encoded, see manimlib/scene/scene_file_writer.py: the graphics card's H.264 encoder
where there is one, named quality profiles, and where each frame's time goes, see
manimlib/scene/performance.py. Nothing here runs ffmpeg: what it would be told is looked at.
"""
from __future__ import annotations

import pytest

import manimlib.scene.scene_file_writer as writer_module
from manimlib.event_keys import Mods
from manimlib.scene.performance import PerformanceMonitor
from manimlib.scene.scene import Scene


def make_scene(**file_writer_config) -> Scene:
    return Scene(
        window=None,
        camera_config={"resolution": (160, 90), "fps": 10},
        file_writer_config={"write_to_movie": False, "quiet": True, **file_writer_config},
    )


@pytest.fixture
def nvenc(monkeypatch):
    monkeypatch.setattr(writer_module, "hardware_h264_encoder", lambda ffmpeg_bin="ffmpeg": "h264_nvenc")


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(writer_module, "hardware_h264_encoder", lambda ffmpeg_bin="ffmpeg": None)


def after(options: list[str], flag: str) -> str:
    return options[options.index(flag) + 1]


def test_h264_goes_to_the_graphics_card_with_crf_as_its_quality(nvenc):
    fw = make_scene().file_writer
    fw.crf, fw.preset = 16, "slow"
    options = fw.video_options()
    assert after(options, "-vcodec") == "h264_nvenc" and fw.encoder_used == "h264_nvenc"
    assert after(options, "-cq") == "16" and after(options, "-preset") == "p6"
    assert after(options, "-b:v") == "0" and "-crf" not in options
    assert after(options, "-pix_fmt") == "yuv420p"


def test_crf_zero_is_lossless_on_the_card_too(nvenc):
    fw = make_scene().file_writer
    fw.crf = 0
    assert after(fw.video_options(), "-tune") == "lossless"


def test_the_processor_when_asked_or_when_there_is_no_card(nvenc, monkeypatch):
    fw = make_scene(encoder="cpu").file_writer
    fw.crf = 18
    options = fw.video_options()
    assert after(options, "-vcodec") == "libx264" and after(options, "-crf") == "18"
    monkeypatch.setattr(writer_module, "hardware_h264_encoder", lambda ffmpeg_bin="ffmpeg": None)
    fw = make_scene().file_writer
    assert after(fw.video_options(), "-vcodec") == "libx264"


def test_what_the_card_cannot_encode_stays_on_the_processor(nvenc):
    fw = make_scene(pixel_format="yuv422p").file_writer
    assert after(fw.video_options(), "-vcodec") == "libx264"
    fw = make_scene(video_codec="libx264rgb", pixel_format="rgb24").file_writer
    assert after(fw.video_options(), "-vcodec") == "libx264rgb"


@pytest.mark.parametrize("quality, codec, pixel_format, extension", [
    ("preview", "h264_nvenc", "yuv420p", ".mp4"),
    ("youtube", "h264_nvenc", "yuv420p", ".mp4"),
    ("master", "prores_ks", "yuv422p10le", ".mov"),
    ("lossless", "libx264rgb", "rgb24", ".mp4"),
])
def test_quality_profiles(nvenc, quality, codec, pixel_format, extension):
    fw = make_scene(quality=quality).file_writer
    options = fw.video_options()
    assert after(options, "-vcodec") == codec
    assert after(options, "-pix_fmt") == pixel_format
    assert fw.movie_file_extension == extension
    if quality == "youtube":
        assert fw.container_flags == ["-movflags", "+faststart"]


def test_an_unknown_quality_says_which_there_are():
    with pytest.raises(ValueError, match="preview"):
        make_scene(quality="cinema")


def test_what_the_scene_sets_has_the_last_word(no_gpu):
    fw = make_scene(quality="preview").file_writer
    # As a scene's construct would, before the first frame opens the movie
    fw.crf = 3
    assert after(fw.video_options(), "-crf") == "3"


# Where the time goes

def test_frames_are_split_into_stages():
    scene = make_scene()
    perf = PerformanceMonitor(scene)
    clock = iter([0.0, 0.010, 0.020, 0.030])
    import manimlib.scene.performance as performance_module
    real = performance_module.time.perf_counter
    performance_module.time.perf_counter = lambda: next(clock)
    try:
        perf.frame_boundary()
        perf.add("draw", 4.0)
        perf.add("video", 5.0)
        perf.frame_boundary()
        perf.add("draw", 2.0)
        perf.add("present", 7.0)
        perf.frame_boundary()
    finally:
        performance_module.time.perf_counter = real
    stats = perf.stats(span=10)
    assert stats["fps"] == pytest.approx(100)
    assert stats["stages"]["draw"] == pytest.approx(3.0)
    # What is not accounted for is the scene's own
    assert stats["stages"]["scene"] == pytest.approx(((10 - 9) + (10 - 9)) / 2)
    assert perf.bottleneck(stats["stages"]) in ("video", "present")
    assert "100 fps" in perf.summary()


def test_frames_drawn_are_measured():
    scene = make_scene()
    for _ in range(5):
        scene.update_frame(0.1, force_draw=True)
    assert scene.performance.total_frames == 4
    assert scene.performance.total_stages["draw"] > 0


def test_shift_p_shows_it_only_in_a_window():
    scene = make_scene()
    scene.timeline.force_enabled = True
    assert scene.timeline.handle_input("on_key_press", ord("p"), Mods.SHIFT)
    assert scene.performance.visible
    # With no window there is nowhere to show it, and nothing is drawn over the scene
    assert scene.performance.overlay() == []
