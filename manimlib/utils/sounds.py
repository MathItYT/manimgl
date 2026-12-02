from __future__ import annotations

import platform
import shutil
import subprocess

from manimlib.utils.directories import get_sound_dir
from manimlib.utils.file_ops import find_file


def get_full_sound_file_path(sound_file_name: str) -> str:
    return find_file(
        sound_file_name,
        directories=[get_sound_dir()],
        extensions=[".wav", ".mp3", ".ogg", ".m4a", ".aac", ".flac", ""]
    )


def play_sound(sound_file: str, start_time: float = 0.0) -> subprocess.Popen:
    """Play a sound file from start_time and return its process handle."""
    full_path = get_full_sound_file_path(sound_file)

    if start_time > 0 or shutil.which("ffplay") is not None:
        cmd = ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]
        if start_time > 0:
            cmd += ["-ss", str(start_time)]
        cmd.append(full_path)
        return subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    system = platform.system()
    if system == "Windows":
        return subprocess.Popen(
            ["powershell", "-NoProfile", "-c", f"(New-Object Media.SoundPlayer '{full_path}').PlaySync()"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    elif system == "Darwin":
        return subprocess.Popen(["afplay", full_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    else:
        return subprocess.Popen(["aplay", full_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
