#!/usr/bin/env python
from addict import Dict

from manimlib import __version__
from manimlib.config import manim_config
from manimlib.config import parse_cli
import manimlib.extract_scene
from manimlib.utils.cache import clear_cache
from manimlib.window import Window


from IPython.terminal.embed import KillEmbedded

import os
import sys
import time
import traceback

from manimlib.logger import log
from manimlib.scene.scene import ReloadScene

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

    scene = None
    while True:
        try:
            # Blocking call since a scene may init an IPython shell()
            scenes = manimlib.extract_scene.main(scene_config, run_config)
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
    Main entry point for ManimGL.
    """
    print(f"ManimGL \033[32mv{__version__}\033[0m")

    args = parse_cli()
    if args.version and args.file is None:
        return
    if args.clear_cache:
        clear_cache()

    run_scenes()


if __name__ == "__main__":
    main()
