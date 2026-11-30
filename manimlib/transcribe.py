"""
    python -m manimlib.transcribe overview1.wav [more.wav ...] --language es

Writes each sound's transcript beside it, overview1.wav's as overview1.transcript.json, for
where whisper cannot run, the browser above all; see manimlib.scene.transcript.
"""
from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    from manimlib.scene.transcript import DEFAULT_MODEL, write_transcript_file
    parser = argparse.ArgumentParser(
        prog="python -m manimlib.transcribe",
        description="Writes each sound's transcript beside it, as NAME.transcript.json",
    )
    parser.add_argument("sounds", nargs="+")
    parser.add_argument("--language", default=None, help='its language code, "es" say')
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default=None, help="words whisper should expect")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    for sound in args.sounds:
        print(write_transcript_file(
            sound, language=args.language, model=args.model, prompt=args.prompt,
            device=args.device,
        ))


if __name__ == "__main__":
    main()
