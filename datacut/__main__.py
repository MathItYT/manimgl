#!/usr/bin/env python
from addict import Dict

from datacut import __version__
import datacut.config
from datacut.config import manim_config
from datacut.config import parse_cli
from datacut.config import reload_manim_config
from datacut.config import running_a_subcommand
import datacut.extract_scene
from datacut.utils.cache import clear_cache
from datacut.window import Window


from IPython.terminal.embed import KillEmbedded

import os
import sys
import time
import traceback

from datacut.logger import log
from datacut.scene.scene import ReloadScene

sys.path.insert(0, os.getcwd())

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from argparse import Namespace


def run_scenes():
    """
    Runs the scenes in a loop and detects when a scene reload is requested.
    """
    # Create a new dict to be able to upate without
    # altering global configuration
    scene_config = Dict(manim_config.scene)
    run_config = manim_config.run

    if run_config.show_in_window:
        # Create a reusable window
        window = Window(**manim_config.window)
        scene_config.update(window=window)

    variants = run_config.get("variants") or []
    if variants:
        if run_config.show_in_window:
            log.warning("--variants writes movies, so it needs -w; previewing as usual")
        else:
            run_variants(scene_config, run_config, variants)
            return

    scene = None
    while True:
        try:
            # Blocking call since a scene may init an IPython shell()
            scenes = datacut.extract_scene.main(scene_config, run_config)
            for scene in scenes:
                scene.run()
            return
        except KillEmbedded:
            # Requested via the `exit_raise` IPython runline magic
            # by means of the reload_scene() command, which starts over
            scene_config.update(resume_time=None, resume_view=None)
        except ReloadScene as reload:
            # The scene's file was saved, see Scene.check_hot_reload: made again, carrying on
            # from where this one had got to
            reload.scene.release_for_reload()
            run_config.is_reload = True
            scene_config.update(resume_time=reload.resume_time, resume_view=reload.resume_view)
        except KeyboardInterrupt:
            break
        except Exception:
            # A scene made again from its file which fails is shown as failing, and made
            # again when the file is next saved, rather than closing the window
            if scene_config.get("resume_time") is None or scene_config.get("window") is None:
                raise
            traceback.print_exc()
            log.error("The scene failed. Fix it and save: it is made again then")
            if scene is not None:
                scene.release_for_reload()
            if not wait_for_change(scene_config.window, run_config.file_name):
                return
            run_config.is_reload = True


def variant_scene_config(scene_config: Dict, aspect: str) -> Dict:
    """scene_config for writing the scene in `aspect`, its movie named after it, see --variants"""
    from datacut.scene.publishing import variant_suffix
    from datacut.scene.safe_zones import apply_aspect_preset
    from ast import literal_eval
    base = manim_config.camera.resolution
    if isinstance(base, str):
        base = literal_eval(base)
    config = Dict(scene_config)
    config.camera_config = dict(scene_config.get("camera_config") or {})
    config.camera_config["resolution"] = apply_aspect_preset(aspect, base_resolution=tuple(base))
    config.file_writer_config = dict(scene_config.get("file_writer_config") or {})
    config.file_writer_config["file_name_suffix"] = variant_suffix(aspect)
    return config


def run_variants(scene_config: Dict, run_config: Dict, variants: list[str]) -> None:
    """Writes the scenes once per aspect ratio, see --variants"""
    for aspect in variants:
        config = variant_scene_config(scene_config, aspect)
        log.info(f"Variant {aspect}: {config.camera_config['resolution'][0]}x"
                 f"{config.camera_config['resolution'][1]}")
        for scene in datacut.extract_scene.main(config, run_config):
            scene.run()


def run_subcommand(command: str, argv: list[str]) -> int:
    """`datacut new ...` and the like, see datacut.config.SUBCOMMANDS"""
    if command == "new":
        from datacut.project import main as new_project
        return new_project(argv)
    raise ValueError(f"No command {command!r}")


def wait_for_change(window: Window, path: str) -> bool:
    """
    Keeps the window answering until the file is saved again so as to compile, True then,
    or until the window is closed, False
    """
    try:
        mtime = os.path.getmtime(path)
    except OSError:
        return False
    while not window.is_closing:
        window.poll_events()
        time.sleep(0.1)
        try:
            new_mtime = os.path.getmtime(path)
        except OSError:
            continue
        if new_mtime == mtime:
            continue
        mtime = new_mtime
        try:
            with open(path, encoding="utf-8") as file:
                compile(file.read(), path, "exec")
        except SyntaxError as error:
            log.error(f"Not reloaded: {path}, line {error.lineno}: {error.msg}")
            continue
        return True
    return False


def main():
    """
    Main entry point for DataCut.
    """
    print(f"DataCut \033[32mv{__version__}\033[0m")

    command = running_a_subcommand()
    if command:
        sys.exit(run_subcommand(command, sys.argv[2:]))

    argv = sys.argv[1:]
    if not datacut.config.parsed_process_argv:
        # main() called by a script rather than as the datacut command: importing datacut
        # read no arguments, see datacut.config.invoked_as_cli
        reload_manim_config(argv)
    args = parse_cli(argv)
    if args.version and args.file is None:
        return
    if args.clear_cache:
        clear_cache()

    run_scenes()


if __name__ == "__main__":
    main()
