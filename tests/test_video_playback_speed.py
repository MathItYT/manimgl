import os
import tempfile
import unittest
from fractions import Fraction
from unittest.mock import MagicMock, patch

import av
import numpy as np
from pydub import AudioSegment

from manimlib.mobject.geometry import Square
from manimlib.mobject.types.video_mobject import (
    SceneVideoSource,
    Sprite,
    VideoMobject,
    VideoSource,
    _scale_audio_segment_speed,
)
from manimlib.scene.scene import Scene


def _make_test_video(path: str, num_frames: int = 30, fps: int = 30, with_audio: bool = False) -> str:
    container = av.open(path, mode="w")
    stream = container.add_stream("libx264", rate=fps)
    stream.width = 16
    stream.height = 16
    stream.pix_fmt = "yuv420p"

    audio_stream = None
    if with_audio:
        audio_stream = container.add_stream("aac", rate=44100)

    for i in range(num_frames):
        arr = np.full((16, 16, 3), min(255, i * 8), dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)

    for packet in stream.encode():
        container.mux(packet)

    if audio_stream is not None:
        sr = 44100
        total_samples = int(sr * (num_frames / fps))
        t = np.linspace(0, num_frames / fps, total_samples, endpoint=False)
        samples = (np.sin(2 * np.pi * 440 * t) * 12000).astype(np.int16)
        chunk = 1024
        for offset in range(0, total_samples, chunk):
            seg = samples[offset : offset + chunk]
            if len(seg) < chunk:
                seg = np.pad(seg, (0, chunk - len(seg)))
            aframe = av.AudioFrame.from_ndarray(seg[None, :], format="s16", layout="mono")
            aframe.sample_rate = sr
            aframe.pts = offset
            for packet in audio_stream.encode(aframe):
                container.mux(packet)
        for packet in audio_stream.encode():
            container.mux(packet)

    container.close()
    return path


class SimpleTestScene(Scene):
    def construct(self):
        sq = Square()
        self.add(sq)
        self.wait(2.0)


class VideoPlaybackSpeedTests(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory()
        self.video_path = os.path.join(self._tmpdir.name, "test.mp4")
        _make_test_video(self.video_path, num_frames=60, fps=30)

    def tearDown(self):
        VideoSource.close_all()
        self._tmpdir.cleanup()

    def test_local_file_positive_zero_negative_speeds(self):
        vid = VideoMobject(self.video_path, playback_speed=2.0)
        self.assertEqual(vid.playback_speed, 2.0)
        vid.increment_time(0.5)
        self.assertAlmostEqual(vid.get_time(), 1.0, places=3)

        # 0x speed pauses
        vid.set_playback_speed(0.0)
        vid.increment_time(0.5)
        self.assertAlmostEqual(vid.get_time(), 1.0, places=3)

        # Negative speed plays in reverse
        vid.set_playback_speed(-1.0)
        vid.increment_time(0.5)
        self.assertAlmostEqual(vid.get_time(), 0.5, places=3)

        # Clamps at 0 when loop=False
        vid.increment_time(2.0)
        self.assertAlmostEqual(vid.get_time(), 0.0, places=3)

    def test_local_file_loop_reverse_and_play_from(self):
        vid = VideoMobject(self.video_path, loop=True, preload=False)
        vid.play_from(0.2, playback_speed=-2.0)
        self.assertEqual(vid.playback_speed, -2.0)
        vid.update(0.2)
        self.assertAlmostEqual(vid.get_time(), -0.2, places=3)
        self.assertGreaterEqual(vid.frame_index, 0)
        self.assertLess(vid.frame_index, vid.get_num_frames())

    def test_animate_set_time_and_interpolate(self):
        from manimlib.animation.animation import prepare_animation
        vid = VideoMobject(self.video_path, playback_speed=2.0)
        anim = prepare_animation(vid.animate_set_time(1.0))
        self.assertAlmostEqual(anim.run_time, 0.5, places=5)

        m1 = VideoMobject(self.video_path, playback_speed=1.0)
        m2 = VideoMobject(self.video_path, playback_speed=3.0)
        out = m1.copy()
        out.interpolate(m1, m2, 0.5)
        self.assertAlmostEqual(out.playback_speed, 2.0, places=5)

    def test_sprite_inherits_playback_speed(self):
        sprite = Sprite(self.video_path, playback_speed=1.5)
        self.assertEqual(sprite.playback_speed, 1.5)
        sprite.increment_time(0.4)
        self.assertAlmostEqual(sprite.get_time(), 0.6, places=3)

    def test_audio_speed_scaling(self):
        sr = 44100
        t = np.linspace(0, 1.0, sr, endpoint=False)
        samples = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16)
        seg = AudioSegment(samples.tobytes(), frame_rate=sr, sample_width=2, channels=1)

        self.assertIsNone(_scale_audio_segment_speed(seg, 0.0))
        fast = _scale_audio_segment_speed(seg, 2.0)
        self.assertAlmostEqual(len(fast), 500, delta=5)
        slow = _scale_audio_segment_speed(seg, 0.5)
        self.assertAlmostEqual(len(slow), 2000, delta=10)
        rev = _scale_audio_segment_speed(seg, -2.0)
        self.assertAlmostEqual(len(rev), 500, delta=5)

    def test_local_video_with_audio_speed(self):
        av_path = os.path.join(self._tmpdir.name, "test_audio.mp4")
        _make_test_video(av_path, num_frames=60, fps=30, with_audio=True)
        vid = VideoMobject(av_path, playback_speed=2.0)
        scaled, _ = vid._get_audio_segment_from(0.0)
        self.assertIsNotNone(scaled)
        self.assertAlmostEqual(scaled.duration_seconds, 1.0, delta=0.15)

        vid.set_playback_speed(0.0)
        paused_seg, _ = vid._get_audio_segment_from(0.0)
        self.assertIsNone(paused_seg)

    def test_from_scene_playback_speed(self):
        vid = VideoMobject.from_scene(
            SimpleTestScene,
            playback_speed=2.0,
            camera_config={"resolution": (64, 64), "fps": 30},
        )
        self.addCleanup(vid._scene_source.close)
        self.assertEqual(vid.playback_speed, 2.0)
        self.assertEqual(vid._scene_source.playback_speed, 2.0)

        vid.increment_time(0.25)
        self.assertAlmostEqual(vid.get_time(), 0.5, places=3)

        # Pause at 0x
        vid.set_playback_speed(0.0)
        vid.increment_time(0.25)
        self.assertAlmostEqual(vid.get_time(), 0.5, places=3)

        # Reverse rewinds the scene
        vid.set_playback_speed(-1.0)
        vid.increment_time(0.25)
        self.assertAlmostEqual(vid.get_time(), 0.25, places=3)

    def test_live_device_playback_speed(self):
        fake_source = MagicMock(spec=VideoSource)
        fake_source.path = "fake_cam"
        fake_source.live = True
        fake_source.preloaded = False
        fake_source.browser_video = None
        fake_source.width = 16
        fake_source.height = 16
        fake_source.frame_rate = Fraction(30, 1)
        fake_source.num_frames = 1
        fake_source.duration = float("inf")
        fake_source.latest_index = 1
        fake_source.blank_frame.return_value = np.zeros((16, 16, 4), dtype=np.uint8)
        fake_source.get_frame.return_value = np.full((16, 16, 4), 255, dtype=np.uint8)

        with patch.object(VideoSource, "get", return_value=fake_source):
            vid = VideoMobject("fake_cam", live=True, playback_speed=1.0)

        # 1.0x updates when latest_index advances
        fake_source.latest_index = 2
        vid.increment_time(1.0 / 30.0)
        self.assertEqual(vid.frames.loaded, 2)

        # 0.0x freezes
        vid.set_playback_speed(0.0)
        fake_source.latest_index = 3
        vid.increment_time(1.0 / 30.0)
        self.assertEqual(vid.frames.loaded, 2)

        # 0.5x throttles to half frame rate
        vid.set_playback_speed(0.5)
        vid.increment_time(1.0 / 30.0)
        self.assertEqual(vid.frames.loaded, 2)
        vid.increment_time(1.0 / 30.0)
        self.assertEqual(vid.frames.loaded, 3)

    def test_browser_video_playback_speed(self):
        browser_el = MagicMock()
        browser_el.videoWidth = 16
        browser_el.videoHeight = 16
        browser_el.duration = 4.0
        browser_el.currentTime = 0.0
        browser_el.playbackRate = 1.0

        mock_js = MagicMock()
        mock_canvas = MagicMock()
        mock_js.document.createElement.return_value = mock_canvas
        with patch.dict("sys.modules", {"js": mock_js}):
            source = VideoSource("browser.mp4", preload=False, browser_video=browser_el)

        with patch.object(source, "request_frame"):
            vid = VideoMobject(self.video_path, _browser_source=source, playback_speed=2.0)
            vid.play_from(0.5)
            self.assertEqual(browser_el.playbackRate, 2.0)
            browser_el.play.assert_called()

            vid.set_playback_speed(0.5)
            self.assertEqual(browser_el.playbackRate, 0.5)

            vid.set_playback_speed(0.0)
            browser_el.pause.assert_called()

            # Negative speed steps set_time manually
            browser_el.currentTime = 2.0
            vid.set_playback_speed(-1.5)
            vid.increment_time(0.5)
            source.request_frame.assert_called()


if __name__ == "__main__":
    unittest.main()
