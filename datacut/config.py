from __future__ import annotations

import argparse
import colour
import importlib
import inspect
import os
import shlex
import sys
import yaml
from pathlib import Path
from ast import literal_eval
from addict import Dict

from datacut.logger import log
from datacut.utils.dict_ops import merge_dicts_recursively

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from argparse import Namespace
    from typing import Optional


def initialize_manim_config(argv: list[str] | None = None) -> Dict:
    """
    Return default configuration for various classes in manim, such as
    Scene, Window, Camera, and SceneFileWriter, as well as configuration
    determining how the scene is run (e.g. written to file or previewed in window).

    The result is initially on the contents of default_config.yml in the datacut directory,
    which can be further updated by a custom configuration file custom_config.yml.
    It is further updated based on command line arguments: argv, the arguments after the
    program name, or the process's own (sys.argv) only when it is the datacut command, see
    invoked_as_cli. Importing datacut from anything else, pytest or a script, never reads them.
    """
    args = parse_cli(argv)
    global_defaults_file = os.path.join(get_manim_dir(), "datacut", "default_config.yml")
    config = Dict(merge_dicts_recursively(
        load_yaml(global_defaults_file),
        load_yaml("custom_config.yml"),  # From current working directory
        load_yaml(args.config_file) if args.config_file else dict(),
    ))

    log.setLevel(args.log_level or config["log_level"])

    update_brand_config(config, args)
    update_directory_config(config)
    update_window_config(config, args)
    update_camera_config(config, args)
    update_file_writer_config(config, args)
    update_scene_config(config, args)
    update_run_config(config, args)
    update_embed_config(config, args)

    return config


# Modules of datacut run with python -m which take arguments of their own
_TOOLS_WITH_THEIR_OWN_ARGUMENTS = {"datacut.transcribe"}


def _running_a_tool() -> bool:
    argv = getattr(sys, "orig_argv", [])
    return any(
        flag == "-m" and module in _TOOLS_WITH_THEIR_OWN_ARGUMENTS
        for flag, module in zip(argv, argv[1:])
    ) or running_a_subcommand()


# Commands of the datacut CLI which are not scenes to run, `datacut new my_video`, whose
# arguments are their own, see datacut.project
SUBCOMMANDS = {"new"}


def running_a_subcommand(argv: list[str] | None = None) -> str | None:
    """
    The subcommand `datacut <command> ...` runs, or None. A file of that name in the working
    directory is a scene to run, as it always was, so `datacut new` with a file called new
    still runs it.
    """
    argv = sys.argv if argv is None else argv
    if len(argv) < 2 or argv[1] not in SUBCOMMANDS:
        return None
    if os.path.exists(argv[1]):
        return None
    return argv[1]


def invoked_as_cli() -> bool:
    """
    Whether this process is the datacut command line: the `datacut` console script, or
    `python -m datacut`. Only then are the process's arguments DataCut's to parse; when
    datacut is imported by pytest, a script or the browser, they belong to someone else.
    """
    if sys.platform == "emscripten":
        return False
    argv = getattr(sys, "orig_argv", None) or []
    for flag, module in zip(argv, argv[1:]):
        if flag == "-m":
            return module in ("datacut", "datacut.__main__")
    if not sys.argv:
        return False
    name = os.path.basename(sys.argv[0]).lower()
    for ending in (".exe", "-script.pyw", "-script.py"):
        if name.endswith(ending):
            name = name[:-len(ending)]
    return name == "datacut"


def parse_cli(argv: list[str] | None = None):
    """
    The command line arguments: argv (without the program name) when given, otherwise the
    process's own when it is the datacut command (see invoked_as_cli), otherwise those in
    the DATACUT_ARGS environment variable, if any, so a script importing datacut can still
    give it flags (DATACUT_ARGS="-w --hd"), otherwise none, so every default.
    """
    global parsed_process_argv
    try:
        parser = argparse.ArgumentParser()
        module_location = parser.add_mutually_exclusive_group()
        module_location.add_argument(
            "file",
            nargs="?",
            help="Path to file holding the python code for the scene",
        )
        parser.add_argument(
            "scene_names",
            nargs="*",
            help="Name of the Scene class you want to see",
        )
        parser.add_argument(
            "-w", "--write_file",
            action="store_true",
            help="Render the scene as a movie file",
        )
        parser.add_argument(
            "-s", "--skip_animations",
            action="store_true",
            help="Save the last frame",
        )
        parser.add_argument(
            "-l", "--low_quality",
            action="store_true",
            help="Render at 480p",
        )
        parser.add_argument(
            "-m", "--medium_quality",
            action="store_true",
            help="Render at 720p",
        )
        parser.add_argument(
            "--hd",
            action="store_true",
            help="Render at a 1080p",
        )
        parser.add_argument(
            "--uhd",
            action="store_true",
            help="Render at a 4k",
        )
        parser.add_argument(
            "-f", "--full_screen",
            action="store_true",
            help="Show window in full screen",
        )
        parser.add_argument(
            "-p", "--presenter_mode",
            action="store_true",
            help="Scene will stay paused during wait calls until " + \
                 "space bar or right arrow is hit, like a slide show"
        )
        parser.add_argument(
            "-i", "--gif",
            action="store_true",
            help="Save the video as gif",
        )
        parser.add_argument(
            "-t", "--transparent",
            action="store_true",
            help="Render to a movie file with an alpha channel",
        )
        parser.add_argument(
            "--vcodec",
            help="Video codec to use with ffmpeg",
        )
        parser.add_argument(
            "--pix_fmt",
            help="Pixel format to use for the output of ffmpeg, defaults to `yuv420p`",
        )
        parser.add_argument(
            "-q", "--quiet",
            action="store_true",
            help="",
        )
        parser.add_argument(
            "-a", "--write_all",
            action="store_true",
            help="Write all the scenes from a file",
        )
        parser.add_argument(
            "-o", "--open",
            action="store_true",
            help="Automatically open the saved file once its done",
        )
        parser.add_argument(
            "--finder",
            action="store_true",
            help="Show the output file in finder",
        )
        parser.add_argument(
            "--subdivide",
            action="store_true",
            help="Divide the output animation into individual movie files " +
                 "for each animation",
        )
        parser.add_argument(
            "--file_name",
            help="Name for the movie or image file",
        )
        parser.add_argument(
            "-n", "--start_at_animation_number",
            help="Start rendering not from the first animation, but " + \
                 "from another, specified by its index.  If you pass " + \
                 "in two comma separated values, e.g. \"3,6\", it will end " + \
                 "the rendering at the second value",
        )
        parser.add_argument(
            "--quality",
            choices=["preview", "youtube", "master", "alpha", "lossless"],
            help="How the movie is encoded: preview, quick and small; youtube, for uploading; " +
                 "master, ProRes for editing; alpha, ProRes 4444 with a transparent " +
                 "background; lossless, exact rgb",
        )
        parser.add_argument(
            "--encoder",
            choices=["auto", "gpu", "cpu"],
            help="Where H.264 is encoded: on the graphics card where it can be (auto, the " +
                 "default), always there (gpu), or on the processor (cpu)",
        )
        parser.add_argument(
            "--incremental",
            action="store_true",
            help="Draw again only the chapters, plays and waits, which could have changed " +
                 "since the movie was last written, taking the rest from then",
        )
        parser.add_argument(
            "--cache_sections", "--cache-sections",
            dest="cache_sections",
            action="store_true",
            help="Draw again only from the first chapter, play or wait, whose code or inputs " +
                 "changed since the movie was last written, joining the ones before from " +
                 "then; stricter than --incremental, see datacut.scene.section_cache",
        )
        parser.add_argument(
            "--chapters",
            action="store_true",
            help="Mark every play and wait as a chapter of the movie, and write each as a " +
                 "movie of its own beside it, named after it",
        )
        parser.add_argument(
            "--time_range",
            metavar="START,END",
            help="Write only this stretch of the scene, in seconds, e.g. \"12.5,20\". The " +
                 "whole scene is played, for its sound to be as it was, then cut. An END " +
                 "below zero is the scene's end",
        )
        parser.add_argument(
            "-e", "--embed",
            metavar="LINE_NUMBER",
            help="Adds a breakpoint at the inputted file dropping into an " + \
                 "interactive iPython session at that point of the code."
        )
        parser.add_argument(
            "-r", "--resolution",
            help="Resolution, passed as \"WxH\", e.g. \"1920x1080\"",
        )
        parser.add_argument(
            "--aspect",
            help="Aspect ratio preset or 'W:H' (e.g. 9:16, shorts, reels, tiktok, 1:1, 4:5, 21:9, 16:9)",
        )
        parser.add_argument(
            "--safe_zones",
            help="Preview-only safe-zone overlay preset (youtube_shorts, tiktok, reels, title_safe, none)",
        )
        parser.add_argument(
            "--variants",
            metavar="ASPECTS",
            help="Write the scene once per aspect ratio, e.g. \"16:9,9:16,1:1\", each movie " +
                 "named after its own (Scene_9x16.mp4). Layouts styled with @media adapt",
        )
        parser.add_argument(
            "--thumbnail",
            metavar="TIME_OR_CHAPTER",
            help="Save a PNG thumbnail (1280x720) of the frame at this time, in seconds or " +
                 "m:ss, or of the last frame of the chapter so named",
        )
        parser.add_argument(
            "--thumbnail_resolution",
            metavar="WxH",
            help="Size of thumbnails, \"1280x720\" by default",
        )
        parser.add_argument(
            "--no_youtube_chapters",
            action="store_true",
            help="Do not write <movie>.chapters.txt, the named chapters as YouTube timestamps",
        )
        parser.add_argument(
            "--brand",
            metavar="BRAND_YML",
            help="The brand kit to use, a brand.yml or brand.css; found beside " +
                 "custom_config.yml when not given. \"none\" for none",
        )
        parser.add_argument(
            "--fps",
            help="Frame rate, as an integer",
            type=int,
        )
        parser.add_argument(
            "-c", "--color",
            help="Background color",
        )
        parser.add_argument(
            "--leave_progress_bars",
            action="store_true",
            help="Leave progress bars displayed in terminal",
        )
        parser.add_argument(
            "--show_animation_progress",
            action="store_true",
            help="Show progress bar for each animation",
        )
        parser.add_argument(
            "--prerun",
            action="store_true",
            help="Calculate total framecount, to display in a progress bar, by doing " + \
                 "an initial run of the scene which skips animations."
        )
        parser.add_argument(
            "--video_dir",
            help="Directory to write video",
        )
        parser.add_argument(
            "--config_file",
            help="Path to the custom configuration file",
        )
        parser.add_argument(
            "-v", "--version",
            action="store_true",
            help="Display the version of DataCut"
        )
        parser.add_argument(
            "--log-level",
            help="Level of messages to Display, can be DEBUG / INFO / WARNING / ERROR / CRITICAL"
        )
        parser.add_argument(
            "--clear-cache",
            action="store_true",
            help="Erase the cache used for Tex and Text Mobjects"
        )
        parser.add_argument(
            "--autoreload",
            action="store_true",
            help="Automatically reload Python modules to pick up code changes " +
                 "across different files",
        )
        if argv is not None:
            args = parser.parse_args(argv)
        elif _running_a_tool():
            # Run as `datacut new ...` or python -m datacut.transcribe, whose arguments are
            # not these
            args = parser.parse_args([])
        elif not invoked_as_cli():
            # Imported by pytest, a script or the browser: their arguments are their own
            args = parser.parse_args(shlex.split(os.environ.get("DATACUT_ARGS", "")))
        else:
            args = parser.parse_args()
            parsed_process_argv = True
        args.write_file = any([args.write_file, args.open, args.finder])
        return args
    except argparse.ArgumentError as err:
        log.error(str(err))
        sys.exit(2)


def update_directory_config(config: Dict):
    dir_config = config.directories
    base = dir_config.base
    for key, subdir in dir_config.subdirs.items():
        dir_config[key] = os.path.join(base, subdir)


def update_window_config(config: Dict, args: Namespace):
    window_config = config.window
    for key in "position", "size":
        if window_config.get(key):
            window_config[key] = literal_eval(window_config[key])
    if args.full_screen:
        window_config.full_screen = True


def update_camera_config(config: Dict, args: Namespace):
    camera_config = config.camera
    arg_resolution = get_resolution_from_args(args, config.resolution_options)
    resolution = arg_resolution or literal_eval(camera_config.resolution)
    if args.aspect and not args.resolution:
        from datacut.scene.safe_zones import apply_aspect_preset
        resolution = apply_aspect_preset(args.aspect, base_resolution=resolution)
    camera_config.resolution = resolution
    if args.fps:
        camera_config.fps = args.fps
    if args.color:
        try:
            camera_config.background_color = colour.Color(args.color)
        except Exception as err:
            log.error("Please use a valid color")
            log.error(err)
            sys.exit(2)
    if args.transparent:
        camera_config.background_opacity = 0.0


def parse_time_range(text: str | None) -> tuple[float, float] | None:
    if not text:
        return None
    try:
        start, end = (float(part) for part in text.split(","))
    except ValueError:
        log.error("--time_range is two numbers of seconds, START,END, e.g. 12.5,20")
        sys.exit(2)
    return (max(start, 0.0), end)


def update_file_writer_config(config: Dict, args: Namespace):
    file_writer_config = config.file_writer
    file_writer_config.update(
        write_to_movie=(not args.skip_animations and args.write_file),
        subdivide_output=args.subdivide,
        save_last_frame=(args.skip_animations and args.write_file),
        png_mode=("RGBA" if args.transparent else "RGB"),
        movie_file_extension=(get_file_ext(args)),
        output_directory=get_output_directory(args, config),
        file_name=args.file_name,
        open_file_upon_completion=args.open,
        show_file_location_upon_completion=args.finder,
        quiet=args.quiet,
        chapters=args.chapters,
        incremental=args.incremental,
        time_range=parse_time_range(args.time_range),
    )
    if args.cache_sections:
        file_writer_config.cache_sections = True
    if args.no_youtube_chapters:
        file_writer_config.youtube_chapters = False
    if args.thumbnail_resolution:
        file_writer_config.thumbnail_resolution = args.thumbnail_resolution
    elif isinstance(file_writer_config.get("thumbnail_resolution"), str):
        file_writer_config.thumbnail_resolution = literal_eval(file_writer_config.thumbnail_resolution)
    if args.quality:
        file_writer_config.quality = args.quality
    if args.encoder:
        file_writer_config.encoder = args.encoder

    if args.vcodec:
        file_writer_config.video_codec = args.vcodec
    elif args.transparent and not args.quality:
        # ProRes 4444 with its alpha, which plain ProRes has none of
        file_writer_config.quality = "alpha"
    elif args.gif:
        file_writer_config.video_codec = ''

    if args.pix_fmt:
        file_writer_config.pixel_format = args.pix_fmt


def update_scene_config(config: Dict, args: Namespace):
    scene_config = config.scene
    start, end = get_animations_numbers(args)
    scene_config.update(
        # Note, Scene.__init__ makes use of both datacut.camera and
        # datacut.file_writer below, so the arguments here are just for
        # any future specifications beyond what the global configuration holds
        camera_config=dict(),
        file_writer_config=dict(),
        skip_animations=args.skip_animations,
        start_at_animation_number=start,
        end_at_animation_number=end,
        presenter_mode=args.presenter_mode,
    )
    if args.leave_progress_bars:
        scene_config.leave_progress_bars = True
    if args.show_animation_progress:
        scene_config.show_animation_progress = True
    if args.safe_zones is not None:
        scene_config.safe_zones_preset = args.safe_zones
    if args.thumbnail:
        scene_config.thumbnail_at = args.thumbnail


def update_run_config(config: Dict, args: Namespace):
    config.run = Dict(
        file_name=args.file,
        embed_line=(int(args.embed) if args.embed is not None else None),
        is_reload=False,
        prerun=args.prerun,
        scene_names=args.scene_names,
        quiet=args.quiet or args.write_all,
        write_all=args.write_all,
        show_in_window=not args.write_file,
        variants=parse_variants_arg(args.variants, config),
    )


def parse_variants_arg(text: str | None, config: Dict) -> list[str]:
    """--variants, or `variants:` in the configuration, as a list of aspect ratios"""
    from datacut.scene.publishing import parse_variants
    variants = parse_variants(text or config.get("variants") or [])
    if variants:
        from datacut.scene.safe_zones import parse_aspect_ratio
        for aspect in variants:
            try:
                parse_aspect_ratio(aspect)
            except ValueError as err:
                log.error(str(err))
                sys.exit(2)
    return variants


def update_brand_config(config: Dict, args: Namespace):
    """
    The brand kit, brand.yml, found beside custom_config.yml (or named by `brand:` in it or
    by --brand), applied to the configuration: the camera's background and Text's font, see
    datacut.brand. Its path is kept as config.brand.path.
    """
    from datacut.brand import Brand, find_brand_path
    setting = config.get("brand", None)
    if args.brand:
        setting = False if args.brand.strip().lower() in ("none", "off", "false") else args.brand
        config.brand = setting
    try:
        path = find_brand_path({"brand": setting}, args.config_file)
    except Exception as err:
        log.warning(f"Brand not found: {err}")
        path = None
    config.brand = Dict(path=path)
    if not path:
        return
    try:
        brand = Brand.load(path)
    except Exception as err:
        log.warning(f"Brand at {path} could not be read: {err}")
        config.brand = Dict(path=None)
        return
    brand.apply_to_config(config)


def update_embed_config(config: Dict, args: Namespace):
    if args.autoreload:
        config.embed.autoreload = True


# Helpers for the functions above


def load_yaml(file_path: str):
    try:
        with open(file_path, "r") as file:
            return yaml.safe_load(file) or {}
    except FileNotFoundError:
        return {}


def get_manim_dir():
    datacut_module = importlib.import_module("datacut")
    datacut_dir = os.path.dirname(inspect.getabsfile(datacut_module))
    return os.path.abspath(os.path.join(datacut_dir, ".."))


def get_resolution_from_args(args: Optional[Namespace], resolution_options: dict) -> Optional[tuple[int, int]]:
    if args.resolution:
        return tuple(map(int, args.resolution.split("x")))
    if args.low_quality:
        return literal_eval(resolution_options["low"])
    if args.medium_quality:
        return literal_eval(resolution_options["med"])
    if args.hd:
        return literal_eval(resolution_options["high"])
    if args.uhd:
        return literal_eval(resolution_options["4k"])
    return None


def get_file_ext(args: Namespace) -> str:
    if args.transparent:
        file_ext = ".mov"
    elif args.gif:
        file_ext = ".gif"
    else:
        file_ext = ".mp4"
    return file_ext


def get_animations_numbers(args: Namespace) -> tuple[int | None, int | None]:
    stan = args.start_at_animation_number
    if stan is None:
        return (None, None)
    elif "," in stan:
        return tuple(map(int, stan.split(",")))
    else:
        return int(stan), None


def get_output_directory(args: Namespace, config: Dict) -> str:
    dir_config = config.directories
    out_dir = args.video_dir or dir_config.output
    if dir_config.mirror_module_path and args.file:
        file_path = Path(args.file).absolute()
        if str(file_path).startswith(dir_config.removed_mirror_prefix):
            rel_path = file_path.relative_to(dir_config.removed_mirror_prefix)
            rel_path = Path(str(rel_path).lstrip("_"))
        else:
            rel_path = file_path.stem
        out_dir = Path(out_dir, rel_path).with_suffix("")
    return out_dir


def reload_manim_config(argv: list[str]) -> Dict:
    """
    manim_config made again, in place, from the command line arguments argv (without the
    program name), for datacut.__main__.main called when importing datacut did not read
    them. Values other modules took from it on import, the frame's size in
    datacut.constants among them, stay as they were.
    """
    config = initialize_manim_config(argv)
    manim_config.clear()
    manim_config.update(config)
    return manim_config


# Whether manim_config was made from the process's own arguments, see parse_cli
parsed_process_argv: bool = False

# Create global configuration
manim_config: Dict = initialize_manim_config()
