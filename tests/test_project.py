"""
`datacut new`, see datacut/project.py, and brand kits, see datacut/brand.py and
datacut/brand_components.py.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest
import yaml
from addict import Dict

from datacut.brand import Brand, find_brand_path
from datacut.project import ASSET_DIRS, TEMPLATES, main as new_main, scaffold


# Scaffolding

@pytest.mark.parametrize("template", TEMPLATES)
def test_scaffold_lays_the_project_out(tmp_path, template):
    root = tmp_path / "my_video"
    written = scaffold(root, template)
    assert written
    for sub in ASSET_DIRS:
        assert (root / "assets" / sub).is_dir()
    for name in ("custom_config.yml", "brand.yml", "brand.css", ".gitignore", "README.md"):
        assert (root / name).is_file()
    # The scene compiles, and its title is the folder's
    source = (root / "scenes" / "main.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert "class Main(Scene)" in source
    config = yaml.safe_load((root / "custom_config.yml").read_text(encoding="utf-8"))
    assert config["directories"]["subdirs"]["sounds"] == "assets/audio"
    assert config["brand"] == "brand.yml"
    brand = yaml.safe_load((root / "brand.yml").read_text(encoding="utf-8"))
    assert brand["name"] == "My Video"
    assert "videos/" in (root / ".gitignore").read_text(encoding="utf-8")


def test_shorts_is_vertical(tmp_path):
    scaffold(tmp_path / "s", "shorts")
    config = yaml.safe_load((tmp_path / "s" / "custom_config.yml").read_text(encoding="utf-8"))
    assert config["camera"]["resolution"] == "(1080, 1920)"


def test_a_folder_with_files_is_refused_unless_forced(tmp_path):
    root = tmp_path / "busy"
    root.mkdir()
    (root / "notes.txt").write_text("mine")
    (root / "README.md").write_text("my own readme")
    with pytest.raises(FileExistsError):
        scaffold(root)
    scaffold(root, force=True)
    # Nothing that was there is overwritten
    assert (root / "README.md").read_text() == "my own readme"
    assert (root / "notes.txt").read_text() == "mine"
    assert (root / "scenes" / "main.py").exists()


def test_unknown_template(tmp_path):
    with pytest.raises(ValueError):
        scaffold(tmp_path / "x", "nope")


def test_new_main_returns_codes(tmp_path, capsys):
    assert new_main([str(tmp_path / "a"), "--template", "data", "--title", "Ventas"]) == 0
    assert "Ventas" in (tmp_path / "a" / "brand.yml").read_text(encoding="utf-8")
    assert new_main([str(tmp_path / "a")]) == 1


# Brand kits

BRAND = """
name: Probabilidad
colors:
  primary: "#58C4DD"
  secondary: "#FC6255"
  background: "#111318"
  text: "#FFFFFF"
fonts:
  heading: Inter
  body: Roboto
logo: assets/img/logo.png
intro:
  title: Hola
  hold: 2
"""


def make_brand(tmp_path, css: str | None = ".title { color: var(--brand-primary); }") -> Path:
    path = tmp_path / "brand.yml"
    path.write_text(BRAND, encoding="utf-8")
    if css is not None:
        (tmp_path / "brand.css").write_text(css, encoding="utf-8")
    return path


def test_brand_loads(tmp_path):
    brand = Brand.load(make_brand(tmp_path))
    assert brand.name == "Probabilidad"
    assert brand.color("primary") == "#58C4DD"
    assert brand.color("missing", "#000") == "#000"
    assert brand.font("heading") == "Inter" and brand.font("code") is None
    assert brand.palette == ["#58C4DD", "#FC6255"]
    assert brand.logo == str(tmp_path / "assets" / "img" / "logo.png")
    # brand.css beside it is part of it
    assert ".title" in brand.css
    css = brand.stylesheet_text()
    assert css.startswith(":root {") and "--brand-primary: #58C4DD;" in css
    assert "--brand-font-heading: Inter;" in css
    assert brand.stylesheet() is not None


def test_brand_css_inline_or_from_a_file(tmp_path):
    (tmp_path / "other.css").write_text(".x { opacity: 0.5; }")
    assert Brand({"css": "other.css"}, root=tmp_path).css == ".x { opacity: 0.5; }"
    assert Brand({"css": ".y { opacity: 1; }"}).css == ".y { opacity: 1; }"
    assert Brand.load(tmp_path / "other.css").css == ".x { opacity: 0.5; }"


def test_empty_brand_is_falsy():
    assert not Brand()
    assert Brand().css_variables() == ""


def test_brand_into_config(tmp_path):
    brand = Brand.load(make_brand(tmp_path))
    config = {"camera": {"background_color": "#333333"}, "text": {"font": "Consolas"}}
    brand.apply_to_config(config)
    assert config["camera"]["background_color"] == "#111318"
    assert config["text"]["font"] == "Roboto"


def test_find_brand_path(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert find_brand_path({}) is None
    make_brand(tmp_path)
    assert find_brand_path({}) == str((tmp_path / "brand.yml").resolve())
    assert find_brand_path({"brand": False}) is None
    other = tmp_path / "kits"
    other.mkdir()
    (other / "brand.yml").write_text("name: Other")
    assert find_brand_path({"brand": str(other / "brand.yml")}) == str((other / "brand.yml").resolve())
    # Beside a --config_file
    assert find_brand_path({}, str(other / "custom_config.yml")) == str((other / "brand.yml").resolve())


def test_update_brand_config(tmp_path, monkeypatch):
    from datacut.config import update_brand_config
    monkeypatch.chdir(tmp_path)
    make_brand(tmp_path)
    config = Dict(brand="", camera=dict(background_color="#333333"), text=dict(font="Consolas"))
    args = Dict(brand=None, config_file=None)
    update_brand_config(config, args)
    assert config.brand.path == str((tmp_path / "brand.yml").resolve())
    assert config.camera.background_color == "#111318"
    config = Dict(brand="", camera=dict(background_color="#333333"))
    update_brand_config(config, Dict(brand="none", config_file=None))
    assert config.brand.path is None and config.camera.background_color == "#333333"


def test_brand_current_follows_the_config(tmp_path):
    from datacut.config import manim_config
    saved = manim_config.get("brand")
    try:
        manim_config.brand = Dict(path=str(make_brand(tmp_path)))
        assert Brand.current().name == "Probabilidad"
        manim_config.brand = Dict(path=None)
        assert not Brand.current()
    finally:
        manim_config.brand = saved
        Brand._current = None


def test_title_card_and_intro(tmp_path):
    from datacut.brand_components import BrandIntro, BrandOutro, BrandTitleCard
    brand = Brand.load(make_brand(tmp_path))
    card = BrandTitleCard("Title", "Sub", brand=brand, show_logo=False)
    assert card.title is not None and card.subtitle is not None
    assert card.logo is None
    intro = BrandIntro(brand=brand)
    # brand.yml's hold, the default fades
    assert intro.get_run_time() == pytest.approx(0.8 + 2 + 0.8)
    assert intro.card.title is not None
    # Given here wins over brand.yml
    assert BrandIntro(brand=brand, hold=0.5, fade_out=0).get_run_time() == pytest.approx(1.3)
    outro = BrandOutro(brand=brand, title="Bye")
    assert outro.get_run_time() == pytest.approx(0.8 + 3.0)


def test_editor_annotations_have_examples():
    """Every parameter the Visual Editor shows is typed, and required ones have an Example"""
    import inspect
    from datacut.brand_components import BrandIntro, BrandOutro, BrandTitleCard
    for cls in (BrandTitleCard, BrandIntro, BrandOutro):
        assert cls.__dict__.get("editor_category") == "Brand"
        assert cls.__dict__.get("editor_thumbnail", "").startswith("<svg")
        for name, param in inspect.signature(cls.__init__).parameters.items():
            if name in ("self", "kwargs"):
                continue
            assert param.annotation is not inspect.Parameter.empty, (cls, name)
            assert param.default is not inspect.Parameter.empty, (cls, name)


@pytest.mark.parametrize("viewport", [(14.222, 8.0), (4.5, 8.0)])
def test_title_card_fits_the_frame(viewport):
    from datacut.brand_components import BrandTitleCard
    from datacut.css.engine import get_default_viewport, set_default_viewport
    before = get_default_viewport()
    width, _ = set_default_viewport(*viewport)
    try:
        card = BrandTitleCard("A title much too long to fit on one frame", "And a subtitle",
                              brand=Brand({"name": "X"}))
        limit = width * BrandTitleCard.MAX_TEXT_WIDTH + 1e-6
        assert card.title.get_width() <= limit
        assert card.subtitle.get_width() <= limit
    finally:
        set_default_viewport(*before)
