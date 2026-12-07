"""Text's font_size: proportional since 0.2.0, quadratic as before with legacy_font_scaling"""
import pytest

from datacut import Code, MarkupText, Text
from datacut.config import manim_config
from datacut.mobject.svg import text_mobject
from datacut.mobject.svg.text_mobject import font_size_scale, legacy_font_scaling, set_legacy_font_scaling


@pytest.fixture
def legacy():
    before = manim_config.text.get("legacy_font_scaling", False)
    text_mobject._warned_legacy_font_scaling = False
    set_legacy_font_scaling(True)
    try:
        yield
    finally:
        set_legacy_font_scaling(before)


def ratio(cls, small, big, text="Hello"):
    return cls(text, font_size=small).get_height() / cls(text, font_size=big).get_height()


def test_off_by_default():
    assert manim_config.text.legacy_font_scaling is False
    assert legacy_font_scaling() is False
    assert font_size_scale(24) == 1.0


@pytest.mark.parametrize("cls", [Text, MarkupText])
def test_proportional_by_default(cls):
    assert ratio(cls, 24, 48) == pytest.approx(0.5, rel=0.03)


@pytest.mark.parametrize("cls", [Text, MarkupText])
def test_legacy_is_quadratic(legacy, cls):
    assert legacy_font_scaling() is True
    assert ratio(cls, 24, 48) == pytest.approx(0.25, rel=0.03)


def test_size_48_looks_the_same_either_way(legacy):
    with_legacy = Text("Hello", font_size=48).get_height()
    set_legacy_font_scaling(False)
    assert Text("Hello", font_size=48).get_height() == pytest.approx(with_legacy)


def test_code_follows_the_switch(legacy):
    legacy_height = Code("x = 1").get_height()
    set_legacy_font_scaling(False)
    height = Code("x = 1").get_height()
    # Code defaults to 24: a quarter as tall as 48 before 0.2.0, half since
    assert legacy_height / height == pytest.approx(0.5, rel=0.03)


def test_legacy_warns_once(legacy, caplog):
    Text("a", font_size=24)
    Text("b", font_size=24)
    warnings = [r for r in caplog.records if "legacy_font_scaling" in r.getMessage()]
    assert len(warnings) == 1


def test_engine_labels_keep_their_look(legacy):
    # Their sizes were set for proportional sizing, so the switch leaves them be
    label = Text("Hi", font_size=14.08, _linear_font_size=True).get_height()
    set_legacy_font_scaling(False)
    assert Text("Hi", font_size=14.08).get_height() == pytest.approx(label)


def test_config_key_from_a_config_file(tmp_path):
    import os
    import subprocess
    import sys
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    (tmp_path / "custom_config.yml").write_text("text:\n  legacy_font_scaling: True\n")
    env = {**os.environ, "PYTHONPATH": root}
    env.pop("DATACUT_ARGS", None)
    result = subprocess.run(
        [sys.executable, "-c",
         "from datacut.mobject.svg.text_mobject import legacy_font_scaling; print(legacy_font_scaling())"],
        cwd=tmp_path, capture_output=True, text=True, env=env, timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "True"
