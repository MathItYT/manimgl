"""Importing datacut never parses the process's arguments; only the datacut command does"""
import os
import subprocess
import sys

import pytest

from datacut import config


ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_python(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = ROOT + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("DATACUT_ARGS", None)
    return subprocess.run(
        [sys.executable, *args], capture_output=True, text=True, env=env, cwd=ROOT, timeout=120,
    )


def test_import_with_foreign_argv_does_not_parse_it():
    # As pytest -x --foo would leave sys.argv
    code = (
        "import sys; sys.argv = ['pytest', '-x', '--foo', '-q'];"
        "import datacut; from datacut.config import manim_config as c;"
        "print(c.file_writer.write_to_movie, c.run.show_in_window)"
    )
    result = run_python("-c", code)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "False True"


def test_cli_still_parses_flags():
    code = (
        "import sys; sys.argv = ['datacut', 'scene.py', 'Name', '-l', '-w'];"
        "from datacut.config import manim_config as c;"
        "print(tuple(c.camera.resolution), c.file_writer.write_to_movie, c.run.scene_names)"
    )
    result = run_python("-c", code)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "(854, 480) True ['Name']"


def test_python_m_datacut_rejects_unknown_flags():
    result = run_python("-m", "datacut", "--foo")
    assert result.returncode == 2
    assert "--foo" in result.stderr


def test_python_m_datacut_version():
    result = run_python("-m", "datacut", "-v")
    assert result.returncode == 0, result.stderr
    assert "DataCut" in result.stdout


@pytest.mark.parametrize("argv0, expected", [
    ("/usr/bin/datacut", True),
    ("C:\\venv\\Scripts\\datacut.exe", True),
    ("C:\\venv\\Scripts\\datacut-script.py", True),
    ("/usr/bin/pytest", False),
    ("my_scene.py", False),
    ("-c", False),
])
def test_invoked_as_cli_by_program_name(monkeypatch, argv0, expected):
    monkeypatch.setattr(sys, "orig_argv", ["python", argv0], raising=False)
    monkeypatch.setattr(sys, "argv", [argv0, "-x"])
    assert config.invoked_as_cli() is expected


@pytest.mark.parametrize("module, expected", [
    ("datacut", True),
    ("datacut.__main__", True),
    ("pytest", False),
    ("datacut.transcribe", False),
])
def test_invoked_as_cli_by_module(monkeypatch, module, expected):
    monkeypatch.setattr(sys, "orig_argv", ["python", "-m", module, "-x"], raising=False)
    monkeypatch.setattr(sys, "argv", ["-m", "-x"])
    assert config.invoked_as_cli() is expected


def test_datacut_args_environment_variable_gives_flags_to_an_import():
    code = (
        "import os; os.environ['DATACUT_ARGS'] = '-w --hd';"
        "from datacut.config import manim_config as c;"
        "print(tuple(c.camera.resolution), c.file_writer.write_to_movie)"
    )
    result = run_python("-c", code)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "(1920, 1080) True"


def test_main_called_by_a_script_reads_its_arguments():
    # Imported before argv names the datacut command, so the import read none of them
    code = (
        "import sys; from datacut.__main__ import main; import datacut.config as config;"
        "sys.argv = ['my_runner', '-v', '-l']; main();"
        "print(tuple(config.manim_config.camera.resolution))"
    )
    result = run_python("-c", code)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == "(854, 480)"


def test_parse_cli_takes_explicit_argv():
    args = config.parse_cli(["scene.py", "-w", "--hd"])
    assert args.file == "scene.py" and args.write_file and args.hd
