"""
The Visual Editor's narration tools (datacut/utils/visual_editor.py): sounds with their
transcripts on the timeline, chapters, and steps synced to a word of the narration.
"""
from __future__ import annotations

import json
import wave

import pytest

from datacut.utils.visual_editor import apply_visual_operation, parse_scene_visual_model

WORDS = [
    [" Welcome", 0.42, 0.66, 1], [" to", 0.66, 0.82, 1], [" DataCut.", 0.82, 1.68, 1],
    [" Today", 2.36, 2.62, 1], [" we", 2.62, 2.94, 1], [" explore", 3.36, 3.52, 1],
    [" the", 3.52, 3.76, 1], [" densest", 3.76, 4.32, 1], [" mathematics", 4.32, 4.9, 1],
    [" with", 4.9, 5.36, 1], [" beautiful", 5.36, 5.66, 1], [" animations.", 5.66, 6.26, 1],
]

SCENE = '''from datacut import *


class Demo(Scene):
    def construct(self):
        title = Text("Hi")
        voice = self.add_sound("voice.wav", voice=True)
        self.mark_chapter("Intro")
        self.play(Write(title), run_time=1)
        self.wait_until(voice.at("densest mathematics"))
        self.play(FadeOut(title), name="Outro")
        self.wait_for_word("beautiful")
        self.enable_subtitles()
'''


@pytest.fixture
def narration(tmp_path, monkeypatch):
    with wave.open(str(tmp_path / "voice.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(bytes(2 * 16000 * 7))
    (tmp_path / "voice.transcript.json").write_text(
        json.dumps({"language": "en", "duration": 7.0, "words": WORDS}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def steps_of(model, kind):
    return [s for s in model["steps"] if s["kind"] == kind]


def test_sounds_and_their_words_are_on_the_timeline(narration):
    model = parse_scene_visual_model(SCENE, "Demo")
    (sound,) = model["sounds"]
    assert sound["var"] == "voice" and sound["voice"] and sound["has_transcript"]
    assert sound["duration"] == pytest.approx(7.0)
    assert sound["words"][7][0] == " densest"
    audio = steps_of(model, "audio")[0]
    assert audio["is_background"] and audio["path"] == "voice.wav"


def test_waiting_for_words_takes_until_they_are_said(narration):
    model = parse_scene_visual_model(SCENE, "Demo")
    first, second = steps_of(model, "word_sync")
    assert first["phrase"] == "densest mathematics" and first["sound_var"] == "voice"
    assert first["resolved_time"] == pytest.approx(3.76)
    assert first["end_time"] == pytest.approx(3.76)
    # wait_for_word looks in every voice, from the time it is waited for
    assert second["form"] == "wait_for_word" and second["resolved_time"] == pytest.approx(5.36)
    outro = [s for s in model["steps"] if s.get("name")][0]
    assert outro["start_time"] == pytest.approx(3.76)


def test_without_a_transcript_word_waits_are_unresolved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = parse_scene_visual_model(SCENE, "Demo")
    assert model["sounds"][0]["has_transcript"] is False
    assert all(s["unresolved"] for s in steps_of(model, "word_sync"))


def test_chapters_are_listed_with_their_times(narration):
    model = parse_scene_visual_model(SCENE, "Demo")
    chapters = model["chapters"]
    assert [(c["title"], c["form"]) for c in chapters] == [("Intro", "mark"), ("Outro", "name")]
    assert chapters[1]["time"] == pytest.approx(3.76)


def test_add_and_rename_a_chapter(narration):
    res = apply_visual_operation(SCENE, {"op": "add_chapter", "title": "Results", "scene_name": "Demo",
                                         "after_lineno": 11})
    assert res["ok"], res
    assert '        self.mark_chapter("Results")' in res["source"].splitlines()
    line = next(c for c in res["model"]["chapters"] if c["title"] == "Results")["lineno"]
    res2 = apply_visual_operation(res["source"], {"op": "rename_chapter", "lineno": line, "title": "Resultados «finales»",
                                                  "scene_name": "Demo"})
    assert res2["ok"], res2
    assert 'self.mark_chapter("Resultados «finales»")' in res2["source"]
    # A play's name= is a chapter too
    res3 = apply_visual_operation(SCENE, {"op": "rename_chapter", "lineno": 11, "title": "End", "scene_name": "Demo"})
    assert 'self.play(FadeOut(title), name="End")' in res3["source"]


def test_sync_a_step_to_a_word_inserts_a_wait(narration):
    res = apply_visual_operation(SCENE, {"op": "sync_to_word", "lineno": 9, "sound_var": "voice",
                                         "phrase": "Today", "scene_name": "Demo"})
    assert res["ok"], res
    lines = res["source"].splitlines()
    assert lines[8] == '        self.wait_until(voice.at("Today"))'
    assert lines[9].strip().startswith("self.play(Write(title)")


def test_sync_again_replaces_the_wait_before_it(narration):
    res = apply_visual_operation(SCENE, {"op": "sync_to_word", "lineno": 11, "sound_var": "voice",
                                         "phrase": "with", "occurrence": 1, "scene_name": "Demo"})
    assert res["ok"], res
    assert 'self.wait_until(voice.at("with"))' in res["source"]
    assert "densest mathematics" not in res["source"]


def test_sync_a_word_wait_to_another_word(narration):
    res = apply_visual_operation(SCENE, {"op": "sync_to_word", "lineno": 12, "sound_var": "voice",
                                         "phrase": "animations", "end": True, "scene_name": "Demo"})
    assert res["ok"], res
    assert 'self.wait_until(voice.at("animations", end=True))' in res["source"]
    assert "wait_for_word" not in res["source"]


def test_background_steps_start_at_the_word(narration):
    src = SCENE.replace('        self.enable_subtitles()\n',
                        '        task = self.play_background(FadeIn(title))\n')
    res = apply_visual_operation(src, {"op": "sync_to_word", "lineno": 13, "sound_var": "voice",
                                       "phrase": "Welcome", "scene_name": "Demo"})
    assert res["ok"], res
    assert 'task = self.play_background(FadeIn(title), at=voice.at("Welcome"))' in res["source"]


def test_an_unnamed_sound_is_named_to_sync_to_it(narration):
    src = SCENE.replace('voice = self.add_sound("voice.wav", voice=True)', 'self.add_sound("voice.wav")')
    res = apply_visual_operation(src, {"op": "sync_to_word", "lineno": 9, "sound_lineno": 7,
                                       "phrase": "Today", "scene_name": "Demo"})
    assert res["ok"], res
    assert 'voice_2 = self.add_sound("voice.wav", voice=True)' in res["source"] or \
        'voice = self.add_sound("voice.wav", voice=True)' in res["source"]
    assert ".at(\"Today\")" in res["source"]


def test_a_step_before_the_sound_cannot_wait_for_it(narration):
    res = apply_visual_operation(SCENE, {"op": "sync_to_word", "lineno": 6, "sound_lineno": 7,
                                         "phrase": "Today", "scene_name": "Demo"})
    assert not res["ok"]


def test_recorded_narration_is_added_with_a_name(narration):
    res = apply_visual_operation(SCENE, {"op": "add_audio", "args": ['"take.wav"'], "kwargs": {"voice": "True"},
                                         "assign_var": "voice", "after_lineno": 6, "scene_name": "Demo"})
    assert res["ok"], res
    assert 'voice_2 = self.add_sound("take.wav", voice=True)' in res["source"]


def test_subtitles_on_and_off(narration):
    src = SCENE.replace("        self.enable_subtitles()\n", "")
    res = apply_visual_operation(src, {"op": "set_subtitles", "srt": True, "on_screen": True, "scene_name": "Demo",
                                       "options": {"highlight_color": "YELLOW", "edge": "DOWN", "font_size": "36",
                                                   "background_opacity": "0.6", "max_chars": "42"}})
    assert res["ok"], res
    lines = res["source"].splitlines()
    voice_at = next(i for i, l in enumerate(lines) if "self.add_sound" in l)
    assert lines[voice_at + 1].strip() == "self.enable_subtitles()"
    assert lines[voice_at + 2].strip() == ("self.add_subtitles(highlight_color=YELLOW, edge=DOWN, background_opacity=0.6, "
                                           "max_chars=42, text_config=dict(font_size=36))")
    kinds = [s["kind"] for s in res["model"]["steps"]]
    assert kinds.count("subtitles") == 2
    # Changed in place, keeping options the editor does not offer
    src2 = res["source"].replace("max_chars=42,", "max_chars=42, linger=0.8,")
    res2 = apply_visual_operation(src2, {"op": "set_subtitles", "srt": False, "on_screen": True, "scene_name": "Demo",
                                         "options": {"highlight_color": "BLUE"}})
    assert res2["ok"], res2
    assert "enable_subtitles" not in res2["source"]
    assert "self.add_subtitles(highlight_color=BLUE, text_config=dict(font_size=36), linger=0.8)" in res2["source"]
    res3 = apply_visual_operation(res2["source"], {"op": "set_subtitles", "srt": False, "on_screen": False,
                                                   "scene_name": "Demo"})
    assert "subtitles" not in res3["source"]


def test_captions_are_background_clips(narration):
    src = SCENE.replace("        self.enable_subtitles()\n",
                        '        self.caption("¡Hola!", duration=1.5, at=voice.at("Today"))\n')
    model = parse_scene_visual_model(src, "Demo")
    (cap,) = steps_of(model, "caption")
    assert cap["text"] == "¡Hola!" and cap["is_background"]
    assert cap["start_time"] == pytest.approx(5.36) and cap["duration"] == pytest.approx(1.5)



def _wav(path, seconds):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(bytes(int(8000 * seconds) * 2))


@pytest.mark.parametrize("playhead", [0.0, 1.0, 3.0, 9.0])
def test_a_new_sound_starts_at_the_playhead(tmp_path, monkeypatch, playhead):
    monkeypatch.chdir(tmp_path)
    _wav(tmp_path / "first.wav", 3.0)
    _wav(tmp_path / "second.wav", 1.0)
    src = (
        "from datacut import *\n\n"
        "class S(Scene):\n"
        "    def construct(self):\n"
        "        voice = self.add_sound(\"first.wav\", voice=True)\n"
        "        self.wait(1)\n"
        "        self.wait(4)\n"
    )
    res = apply_visual_operation(src, {
        "op": "add_audio", "method": "self.add_sound", "args": ['"second.wav"'],
        "kwargs": {"voice": "True"}, "assign_var": "voice", "insert_at_time": playhead,
    })
    assert res["ok"], res
    model = parse_scene_visual_model(res["source"])
    second = next(s for s in model["sounds"] if s["path"].endswith("second.wav"))
    assert second["start_time"] == pytest.approx(playhead, abs=0.02)
    assert second["var"] == "voice_2"
    # The scene lasts until the sound is over
    assert model["total_duration"] >= playhead + 1.0 - 0.02
