"""
Sound effects from your own library: sound files in a folder, each called by its name.

    sfx/
        click.wav
        whoosh.mp3
        memes/
            fah.mp3

    self.add_sfx("click")
    self.add_sfx("whoosh", time_offset=-0.2, gain=-3)
    self.add_sfx("memes/fah")

The folder is `directories.subdirs.sfx` in the config, "sfx" under the base directory unless set
otherwise, and add_sfx_directory adds more, a library shared between projects say. An effect is
found by its path within one of them without its extension, in the order the folders were
added, the configured one last, and read from its file once.

register_sfx names an effect directly: a file anywhere, a Sound, or a function making one from
keyword arguments add_sfx passes on. A registered name comes before any file of that name.
"""
from __future__ import annotations

import os

from manimlib.scene.sound import Sound

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from typing import Callable

__all__ = ["sfx", "register_sfx", "add_sfx_directory", "sfx_names", "SfxNotFound"]


class SfxNotFound(KeyError):
    """An effect add_sfx was asked for which is in no folder and was never registered"""

    def __str__(self) -> str:
        # KeyError shows its message as a repr, doubling every backslash of a Windows path
        return str(self.args[0]) if self.args else ""

AUDIO_EXTENSIONS = (".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aac", ".aiff", ".aif")

_REGISTRY: dict[str, Callable[..., Sound]] = {}
_DIRECTORIES: list[str] = []
# Sounds read from files, by path, with the time each file was changed when it was read, so
# that an effect edited while working is read again
_FILE_CACHE: dict[str, tuple[float, Sound]] = {}


def sfx_directories() -> list[str]:
    """The folders effects are looked for in, in the order they are looked in"""
    dirs = list(_DIRECTORIES)
    try:
        from manimlib.utils.directories import get_sfx_dir
        configured = get_sfx_dir()
    except Exception:
        configured = None
    if configured:
        configured = os.path.abspath(configured)
        if configured not in dirs:
            dirs.append(configured)
    return dirs


def add_sfx_directory(path: str) -> None:
    """Looks for effects in `path` too, before the folders already known"""
    path = os.path.abspath(path)
    if path in _DIRECTORIES:
        _DIRECTORIES.remove(path)
    _DIRECTORIES.insert(0, path)


def register_sfx(name: str, source: str | Sound | Callable[..., Sound]) -> None:
    """
    Makes `name` an effect: a sound file, found as add_sound finds them and read the first time
    it is asked for, a Sound, or a function making one from whatever keyword arguments
    add_sfx is given beyond its own.
    """
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        _REGISTRY[name] = lambda: _read(path)
    elif isinstance(source, Sound):
        _REGISTRY[name] = lambda: source
    elif callable(source):
        _REGISTRY[name] = source
    else:
        raise TypeError("An effect is a file, a Sound, or a function making a Sound")


def sfx(name: str, **params) -> Sound:
    """
    The effect called `name`, see the module's docstring. `params` go to an effect registered
    as a function; a file takes none.
    """
    if name in _REGISTRY:
        maker = _REGISTRY[name]
        return maker(**params) if params else maker()
    path = _find(name)
    if path is None:
        raise SfxNotFound(_not_found_message(name))
    if params:
        raise TypeError(
            f"The effect {name!r} is a file, which takes no {', '.join(params)}; "
            "change it with add_sfx's gain and fades, or register a function"
        )
    return _read(path)


def sfx_names() -> list[str]:
    """Every effect there is: registered, and every sound file in the folders"""
    names = set(_REGISTRY)
    for root in sfx_directories():
        if not os.path.isdir(root):
            continue
        for folder, _, files in os.walk(root):
            for file in files:
                stem, ext = os.path.splitext(file)
                if ext.lower() in AUDIO_EXTENSIONS:
                    rel = os.path.relpath(os.path.join(folder, stem), root)
                    names.add(rel.replace(os.sep, "/"))
    return sorted(names)


def _find(name: str) -> str | None:
    rel = name.replace("/", os.sep)
    for root in sfx_directories():
        base = os.path.join(root, rel)
        if os.path.splitext(base)[1].lower() in AUDIO_EXTENSIONS and os.path.isfile(base):
            return base
        for ext in AUDIO_EXTENSIONS:
            for candidate in (base + ext, base + ext.upper()):
                if os.path.isfile(candidate):
                    return candidate
    return None


def _read(path: str) -> Sound:
    if os.path.isfile(path):
        full = path
    else:
        from manimlib.utils.sounds import get_full_sound_file_path
        full = get_full_sound_file_path(path)
    changed = os.path.getmtime(full)
    cached = _FILE_CACHE.get(full)
    if cached is None or cached[0] != changed:
        cached = (changed, Sound.from_file(full))
        _FILE_CACHE[full] = cached
    return cached[1]


def _not_found_message(name: str) -> str:
    dirs = sfx_directories()
    names = sfx_names()
    where = ", ".join(dirs) if dirs else "no folder"
    if names:
        have = "; there are " + ", ".join(names)
    else:
        have = "; there are none yet"
    return (
        f"No sound effect called {name!r}: put a sound file named {name} (.wav, .mp3...) "
        f"in your effects folder, or register_sfx it. Looked in {where}{have}"
    )
