"""
Brand kits: a channel's colors, fonts, logo, DataCut CSS and intro/outro cards, kept in one
brand.yml that every project of the channel can share.

    # brand.yml, beside custom_config.yml (or named by `brand:` in it)
    name: Probabilidad Fácil
    colors:
      primary: "#58C4DD"
      secondary: "#FC6255"
      accent: "#FFFF00"
      background: "#111318"
      text: "#FFFFFF"
    fonts:
      heading: "Inter"
      body: "Inter"
      code: "Consolas"
    logo: assets/img/logo.png
    css: brand.css            # a file, or DataCut CSS written right here
    intro:
      title: "Probabilidad Fácil"
      subtitle: "Episodio 1"
      hold: 1.5
    outro:
      title: "¡Gracias por ver!"
      subtitle: "Suscríbete"

Found, it is applied when DataCut starts: the camera's background becomes colors.background
and Text's font fonts.body (a -c/--color flag still wins). In a scene:

    self.brand.color("primary")         # "#58C4DD"
    self.brand.apply(layout)            # the brand's CSS, with --brand-* variables
    self.play_intro()                   # BrandIntro, a chapter named "Intro"
    self.play(BrandOutro(), name="Outro")

The CSS has every color and font as a variable on :root, `var(--brand-primary)`,
`var(--brand-font-heading)`, before the brand's own rules.
"""
from __future__ import annotations

# What the Visual Editor files this module's classes under
__editor_category__ = 'Brand'

import os
from pathlib import Path

import yaml

# Read while the configuration is being made, so nothing here may import datacut.config or
# what does at import; the cards and their animations are in datacut.brand_components
from datacut.logger import log

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from datacut.css.engine import StyleSheet
    from datacut.mobject.mobject import Mobject
    from datacut.brand_components import BrandTitleCard


BRAND_FILE_NAMES = ("brand.yml", "brand.yaml")

# Keys of `colors` which are not meant to be cycled through as the palette
_NON_PALETTE = {"background", "text", "muted", "surface"}


class Brand(object):
    """A brand kit, see the module's docstring. Build one from a dict, or load brand.yml."""

    # The brand found for this run, see current(); None until looked for
    _current: "Brand | None" = None
    _current_key: object = object()

    def __init__(self, data: dict | None = None, root: str | os.PathLike | None = None):
        data = dict(data or {})
        self.data = data
        # Where the brand's files are, which its paths are relative to
        self.root = Path(root) if root is not None else Path.cwd()
        self.name: str = str(data.get("name") or "")
        self.colors: dict[str, str] = {str(k): str(v) for k, v in (data.get("colors") or {}).items()}
        self.fonts: dict[str, str] = {str(k): str(v) for k, v in (data.get("fonts") or {}).items()}
        logo = data.get("logo")
        self.logo: str | None = self._resolve(logo) if logo else None
        self.intro: dict[str, Any] = dict(data.get("intro") or {})
        self.outro: dict[str, Any] = dict(data.get("outro") or {})
        self.css: str = self._load_css(data.get("css"))

    # Loading

    @classmethod
    def load(cls, path: str | os.PathLike) -> "Brand":
        """A brand from a brand.yml, or from a brand.css alone (colors and fonts then empty)"""
        path = Path(path)
        if path.suffix.lower() == ".css":
            brand = cls({}, root=path.parent)
            brand.css = path.read_text(encoding="utf-8")
            return brand
        with open(path, "r", encoding="utf-8") as file:
            data = yaml.safe_load(file) or {}
        if not isinstance(data, dict):
            raise ValueError(f"{path} should hold a mapping of brand settings")
        brand = cls(data, root=path.parent)
        # A brand.css beside brand.yml is part of it, unless css says otherwise
        if "css" not in data:
            css_path = path.parent / "brand.css"
            if css_path.exists():
                brand.css = css_path.read_text(encoding="utf-8")
        return brand

    @staticmethod
    def find(directory: str | os.PathLike | None = None) -> Path | None:
        """brand.yml (or brand.yaml, or brand.css alone) in `directory`, the working one by default"""
        directory = Path(directory) if directory is not None else Path.cwd()
        for name in (*BRAND_FILE_NAMES, "brand.css"):
            candidate = directory / name
            if candidate.is_file():
                return candidate
        return None

    @classmethod
    def current(cls) -> "Brand":
        """
        The brand of this run: what manim_config.brand points at (set from custom_config.yml's
        `brand:` or found beside it), or an empty brand when there is none.
        """
        from datacut.config import manim_config
        path = (manim_config.get("brand") or {}).get("path") if hasattr(manim_config, "get") else None
        key = path or None
        if cls._current is None or cls._current_key != key:
            brand = None
            if path:
                try:
                    brand = cls.load(path)
                except Exception as err:
                    log.warning(f"Brand at {path} could not be read: {err}")
            cls._current = brand or cls()
            cls._current_key = key
        return cls._current

    @classmethod
    def set_current(cls, brand: "Brand | str | os.PathLike | None") -> "Brand":
        """Uses `brand` (or the brand at that path) for this run, see current()"""
        from datacut.config import manim_config
        if brand is None:
            brand = cls()
        elif not isinstance(brand, Brand):
            path = str(brand)
            brand = cls.load(path)
            manim_config.brand = {"path": path}
        cls._current = brand
        cls._current_key = (manim_config.get("brand") or {}).get("path") or None
        return brand

    def _resolve(self, path: str) -> str:
        p = Path(os.path.expanduser(str(path)))
        return str(p if p.is_absolute() else self.root / p)

    def _load_css(self, css: Any) -> str:
        if not css:
            return ""
        css = str(css)
        if "{" not in css and css.strip().lower().endswith(".css"):
            path = Path(self._resolve(css.strip()))
            if path.exists():
                return path.read_text(encoding="utf-8")
            log.warning(f"Brand CSS file not found: {path}")
            return ""
        return css

    # Values

    def __bool__(self) -> bool:
        return bool(self.data or self.css)

    def __repr__(self) -> str:
        return f"Brand({self.name or 'unnamed'!r}, colors={list(self.colors)}, fonts={self.fonts})"

    def color(self, key: str, default: str | None = None) -> str | None:
        """A color of the brand by name, `default` if it has none so named"""
        return self.colors.get(key, default)

    def font(self, role: str = "body", default: str | None = None) -> str | None:
        """The font for `role`, heading, body or code; body stands in for heading"""
        if role in self.fonts:
            return self.fonts[role]
        if role == "heading" and "body" in self.fonts:
            return self.fonts["body"]
        return default

    @property
    def palette(self) -> list[str]:
        """The brand's colors to cycle through, in brand.yml's order, background and text left out"""
        explicit = self.data.get("palette")
        if explicit:
            return [str(c) for c in explicit]
        return [v for k, v in self.colors.items() if k not in _NON_PALETTE]

    @property
    def background(self) -> str | None:
        return self.colors.get("background")

    @property
    def text_color(self) -> str | None:
        return self.colors.get("text")

    # CSS

    def css_variables(self) -> str:
        """Every color and font as a custom property on :root, --brand-primary and so on"""
        lines = [f"  --brand-{k.replace('_', '-')}: {v};" for k, v in self.colors.items()]
        lines += [f"  --brand-font-{k.replace('_', '-')}: {v};" for k, v in self.fonts.items()]
        if not lines:
            return ""
        return ":root {\n" + "\n".join(lines) + "\n}\n"

    def stylesheet_text(self, extra: str = "") -> str:
        return self.css_variables() + (self.css or "") + ("\n" + extra if extra else "")

    def stylesheet(self, extra: str = "") -> "StyleSheet":
        """The brand's DataCut CSS, its variables first, and `extra` after"""
        from datacut.css.engine import StyleSheet
        return StyleSheet(self.stylesheet_text(extra))

    def apply(self, mobject: "Mobject", extra: str = "", viewport=None) -> "Mobject":
        """Styles `mobject` and its family with the brand's CSS, see datacut.css.apply_css"""
        from datacut.css.engine import apply_css, get_default_viewport
        return apply_css(mobject, self.stylesheet(extra), viewport=viewport or get_default_viewport())

    # Into the configuration

    def apply_to_config(self, config: dict) -> None:
        """Background color and Text's font, from the brand, in a manim_config-like dict"""
        if self.background:
            config.setdefault("camera", {})["background_color"] = self.background
        body = self.font("body")
        if body:
            config.setdefault("text", {})["font"] = body
        if self.text_color:
            config.setdefault("mobject", {})["default_mobject_color"] = self.text_color

    def title_card_kwargs(self, title: str | None = None, subtitle: str | None = None,
                          which: str = "intro", **kwargs) -> dict:
        """What BrandTitleCard is given for this brand's intro (or outro), see title_card"""
        spec = self.intro if which == "intro" else self.outro
        default_title = self.name if which == "intro" else ""
        return dict(
            title=title if title is not None else str(spec.get("title", default_title) or ""),
            subtitle=subtitle if subtitle is not None else str(spec.get("subtitle", "") or ""),
            show_logo=kwargs.pop("show_logo", bool(spec.get("logo", True))),
            brand=self,
            **kwargs,
        )

    def title_card(self, title: str | None = None, subtitle: str | None = None,
                   which: str = "intro", **kwargs) -> "BrandTitleCard":
        """A BrandTitleCard with this brand's intro (or outro) settings filling what is left out"""
        from datacut.brand_components import BrandTitleCard
        return BrandTitleCard(**self.title_card_kwargs(title, subtitle, which, **kwargs))

def find_brand_path(config: dict, config_file: str | None = None) -> str | None:
    """
    Where this run's brand is: custom_config.yml's `brand:` (a path, or a mapping with
    `path`), else brand.yml beside the config file given with --config_file, else in the
    working directory. None when there is none, or `brand: false`.
    """
    setting = config.get("brand", None)
    if setting is False:
        return None
    if isinstance(setting, dict):
        setting = setting.get("path")
    if isinstance(setting, str) and setting.strip():
        return os.path.abspath(os.path.expanduser(setting.strip()))
    dirs = []
    if config_file:
        dirs.append(Path(config_file).resolve().parent)
    dirs.append(Path.cwd())
    for directory in dirs:
        found = Brand.find(directory)
        if found is not None:
            return str(found.resolve())
    return None


__all__ = ["Brand", "find_brand_path"]
