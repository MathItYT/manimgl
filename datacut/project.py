"""
`datacut new`: a project laid out for making videos, rather than scenes and assets mixed in
one folder.

    datacut new my_video                       # the basic template
    datacut new my_video --template explainer  # basic, explainer, data or shorts
    datacut new . --force                      # into a folder that already has files

    my_video/
        assets/audio/  assets/img/  assets/video/  assets/fonts/  assets/models/  assets/data/
        scenes/main.py         a scene to start from
        custom_config.yml      asset folders pointed at assets/, videos written to videos/
        brand.yml              the channel's colors, fonts, logo and intro/outro, see datacut.brand
        brand.css              its DataCut CSS
        .gitignore  README.md

Then, from inside it:

    datacut scenes/main.py Main -w
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path


TEMPLATES = ("basic", "explainer", "data", "shorts")

ASSET_DIRS = ("audio", "img", "video", "fonts", "models", "data")


CUSTOM_CONFIG = """\
# DataCut's configuration for this project, read when datacut runs from this folder.
# Everything datacut/default_config.yml has can be changed here.
directories:
  base: ""
  subdirs:
    output: "videos"
    raster_images: "assets/img"
    vector_images: "assets/img"
    three_d_models: "assets/models"
    sounds: "assets/audio"
    sfx: "assets/audio/sfx"
    data: "assets/data"
    downloads: "downloads"
    latex_cache: ".cache/latex"
camera:
  resolution: {resolution}
  fps: 30
file_writer:
  quality: "youtube"
  # The chapters scenes name, as YouTube timestamps beside each movie
  youtube_chapters: True
  # How big self.thumbnail() and --thumbnail save frames
  thumbnail_resolution: "{thumbnail}"
# The brand kit beside this file, see brand.yml
brand: "brand.yml"
# Every movie written also written in these aspect ratios, e.g. ["16:9", "9:16"]
variants: {variants}
"""

BRAND_YML = """\
# The channel's look, applied to every scene of this project, see datacut/brand.py.
# The background and the body font are applied on their own; the rest is used by
# BrandTitleCard, BrandIntro, BrandOutro and self.brand in a scene.
name: "{title}"
colors:
  primary: "#58C4DD"
  secondary: "#FC6255"
  accent: "#FFFF00"
  background: "#111318"
  text: "#FFFFFF"
fonts:
  heading: "Arial"
  body: "Arial"
  code: "Consolas"
# logo: assets/img/logo.png
css: brand.css
intro:
  title: "{title}"
  subtitle: ""
  hold: 1.5
outro:
  title: "Thanks for watching"
  subtitle: ""
  hold: 3
"""

BRAND_CSS = """\
/* DataCut CSS for this project's layouts, applied with self.brand.apply(layout).
   Every color and font of brand.yml is a variable: var(--brand-primary),
   var(--brand-font-heading) and so on. */
.title {
  color: var(--brand-text);
  font-family: var(--brand-font-heading);
}
.highlight {
  color: var(--brand-accent);
}
.card {
  background: var(--brand-primary);
  border-radius: 16px;
  padding: 24px;
}
@media (orientation: portrait) {
  .title { font-size: 40px; }
}
"""

GITIGNORE = """\
videos/
downloads/
.cache/
__pycache__/
*.pyc
*_temp.*
"""

README = """\
# {title}

A video made with [DataCut](https://github.com/MathItYT/datacut).

```sh
datacut scenes/main.py Main          # preview in a window
datacut scenes/main.py Main -w       # write videos/Main.mp4, Main.chapters.txt and the thumbnail
```

- `scenes/`: the scenes, one module per part of the video.
- `assets/`: audio, images, video, fonts, 3D models and data the scenes use.
- `brand.yml`, `brand.css`: the channel's colors, fonts, logo and intro/outro.
- `custom_config.yml`: DataCut's settings for this project.
"""


SCENES = {
    "basic": '''\
from datacut import *


class Main(Scene):
    def construct(self):
        self.play_intro()

        title = Text("{title}", font_size=72)
        circle = Circle(color=self.brand.color("primary", BLUE)).next_to(title, DOWN)
        self.play(Write(title), name="Title")
        self.play(ShowCreation(circle))
        self.wait()

        self.thumbnail()        # videos/Main_thumbnail.png, when written with -w
        self.play_outro()
''',
    "explainer": '''\
from datacut import *


class Main(Scene):
    """An explainer in chapters: each name= becomes a YouTube chapter in Main.chapters.txt"""

    def construct(self):
        self.play_intro()

        question = Text("What is a random experiment?", font_size=56)
        self.play(Write(question), name="The question")
        self.wait(2)
        self.play(FadeOut(question))

        die = Square(side_length=2, color=self.brand.color("primary", BLUE))
        dots = VGroup(*(Dot() for _ in range(3))).arrange(DR, buff=0.4).move_to(die)
        self.play(ShowCreation(die), FadeIn(dots), name="An example")
        self.thumbnail()
        self.wait(2)

        outcomes = VGroup(*(Text(str(n), font_size=48) for n in range(1, 7)))
        outcomes.arrange(RIGHT, buff=0.6).to_edge(DOWN)
        self.play(LaggedStartMap(FadeIn, outcomes), name="Its outcomes")
        self.wait(2)

        self.play_outro()
''',
    "data": '''\
from datacut import *

# Values to chart; put CSV files in assets/data and read them here
SALES = {"Jan": 0.3, "Feb": 0.45, "Mar": 0.4, "Apr": 0.7, "May": 0.85}


class Main(Scene):
    def construct(self):
        self.play_intro()

        title = Text("Sales by month", font_size=56).to_edge(UP)
        chart = BarChart(
            list(SALES.values()),
            max_value=1,
            label_y_axis=False,
            bar_colors=self.brand.palette or [BLUE, YELLOW],
        ).next_to(title, DOWN, buff=0.6)
        labels = VGroup(*(
            Text(month, font_size=28).next_to(bar, DOWN, buff=0.2)
            for month, bar in zip(SALES, chart.bars)
        ))
        self.play(Write(title), name="The data")
        self.play(ShowCreation(chart), FadeIn(labels), run_time=2)
        self.thumbnail()
        self.wait(2)

        self.play_outro()
''',
    "shorts": '''\
from datacut import *


class Main(Scene):
    """Vertical, 9:16: keep what matters inside the safe zone (Shift + G in the window)"""
    safe_zones_preset = "youtube_shorts"

    def construct(self):
        title = Text("{title}", font_size=64)
        title.set_max_width(self.frame.get_width() * 0.8)
        self.play(Write(title), name="Hook")
        self.wait()
        self.thumbnail()
        dot = Dot(radius=0.3, color=self.brand.color("accent", YELLOW))
        self.play(FadeIn(dot, scale=3), name="Point")
        self.play(dot.animate.shift(2 * DOWN))
        self.wait()
''',
}


def project_title(path: Path) -> str:
    name = path.resolve().name
    words = re.split(r"[_\-\s]+", name)
    return " ".join(w[:1].upper() + w[1:] for w in words if w) or "My Video"


def scaffold(
    path: str | os.PathLike,
    template: str = "basic",
    force: bool = False,
    title: str | None = None,
) -> list[Path]:
    """
    Lays a project out at `path`, see the module's docstring, and hands back the files
    written. A folder that already has anything in it is refused unless `force`, and then
    only files that are not there yet are written: nothing is ever overwritten.
    """
    if template not in TEMPLATES:
        raise ValueError(f"No template {template!r}; there are {', '.join(TEMPLATES)}")
    root = Path(path)
    if root.exists() and not root.is_dir():
        raise FileExistsError(f"{root} is a file")
    if root.exists() and any(root.iterdir()) and not force:
        raise FileExistsError(f"{root} is not empty; pass --force to add the project's files to it")
    root.mkdir(parents=True, exist_ok=True)
    title = title or project_title(root)
    safe_title = title.replace('"', "'").replace("\\", "/")

    vertical = template == "shorts"
    files = {
        "custom_config.yml": CUSTOM_CONFIG.format(
            resolution="(1080, 1920)" if vertical else "(1920, 1080)",
            variants="[]",
            thumbnail="(1080, 1920)" if vertical else "(1280, 720)",
        ),
        "brand.yml": BRAND_YML.format(title=safe_title),
        "brand.css": BRAND_CSS,
        ".gitignore": GITIGNORE,
        "README.md": README.format(title=title),
        "scenes/main.py": SCENES[template].replace("{title}", safe_title),
    }
    for sub in ASSET_DIRS:
        (root / "assets" / sub).mkdir(parents=True, exist_ok=True)
    (root / "assets" / "audio" / "sfx").mkdir(parents=True, exist_ok=True)

    written = []
    for rel, text in files.items():
        target = root / rel
        if target.exists():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        written.append(target)
    for sub in ASSET_DIRS:
        keep = root / "assets" / sub / ".gitkeep"
        if not any((root / "assets" / sub).iterdir()):
            keep.write_text("", encoding="utf-8")
    return written


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="datacut new",
        description="Lay out a new DataCut video project",
    )
    parser.add_argument("path", help="Folder to create the project in")
    parser.add_argument(
        "-t", "--template", choices=TEMPLATES, default="basic",
        help="What the project starts from: basic, explainer (chapters), data (a chart), " +
             "shorts (vertical 9:16)",
    )
    parser.add_argument("--title", help="The video's title, the folder's name by default")
    parser.add_argument(
        "-f", "--force", action="store_true",
        help="Add the project's files to a folder that is not empty, never overwriting any",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        written = scaffold(args.path, args.template, args.force, args.title)
    except (FileExistsError, ValueError) as err:
        print(f"datacut new: {err}")
        return 1
    root = Path(args.path)
    print(f"Created {root} from the {args.template} template ({len(written)} files)")
    print("Next:")
    if str(args.path) not in (".", ""):
        print(f"  cd {args.path}")
    print("  datacut scenes/main.py Main          # preview")
    print("  datacut scenes/main.py Main -w       # write the video")
    return 0


__all__ = ["scaffold", "TEMPLATES"]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
