"""
The editor's changelog, see editor/scripts/generate_changelog.py: release notes turned into
HTML (Python-Markdown) that is safe to show (nh3), and the releases kept and ordered.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("markdown")
pytest.importorskip("nh3")

_SPEC = importlib.util.spec_from_file_location(
    "generate_changelog",
    Path(__file__).resolve().parents[1] / "editor" / "scripts" / "generate_changelog.py",
)
changelog = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(changelog)
md = changelog.markdown_to_html


def test_html_in_the_notes_does_not_run():
    out = md('Hi <script>alert(1)</script> <img src=x onerror="y"> <b onclick="z">b</b>\n\n'
             '<iframe src="https://example.com"></iframe><style>body{}</style>')
    for bad in ("<script", "alert(1)", "<img", "onerror", "onclick", "<iframe", "<style"):
        assert bad not in out, bad
    assert "<b>b</b>" in out


def test_only_web_links_and_anchors_are_links():
    out = md("[ok](https://example.com) [bad](javascript:alert(1)) [anchor](#install)")
    assert 'href="https://example.com"' in out
    assert 'target="_blank"' in out and 'rel="noopener noreferrer"' in out
    assert "javascript" not in out and ">bad</a>" in out
    assert 'href="#install"' in out


def test_inline_markup():
    out = md("**bold**, *italic*, `x < y` and snake_case_name stays")
    assert "<strong>bold</strong>" in out and "<em>italic</em>" in out
    assert "<code>x &lt; y</code>" in out
    assert "snake_case_name" in out


def test_fenced_code_keeps_its_language_and_text():
    out = md("```python\nif a < b:\n    print('*x*')\n```\n\n```evil\nx\n```")
    assert '<code class="language-python">' in out
    assert "if a &lt; b:" in out and "*x*" in out and "<em>" not in out
    assert "language-evil" not in out


def test_headings_move_down_a_level():
    out = md("# One\n## Two\n### Three")
    assert "<h2>One</h2>" in out and "<h3>Two</h3>" in out and "<h4>Three</h4>" in out
    assert "<h1" not in out and " id=" not in out


def test_sublists_indented_as_github_takes_them():
    out = md("- a\n- b\n  - b1\n  - b2\n- c\n\n1. first\n2. second")
    flat = out.replace("\n", "")
    assert "<li>b<ul><li>b1</li><li>b2</li></ul></li>" in flat
    assert "<ol><li>first</li><li>second</li></ol>" in flat


def test_list_indentation_is_left_alone_in_code():
    text = "```\n  - not a list\n```"
    assert changelog.github_list_indent(text) == text


def test_tables():
    out = md("| Field | Value |\n| --- | --- |\n| **Tag** | `v1` |")
    flat = out.replace("\n", "")
    assert "<th>Field</th><th>Value</th>" in flat
    assert "<td><strong>Tag</strong></td><td><code>v1</code></td>" in flat


def test_releases_newest_first_without_drafts():
    releases = [
        {"tag_name": "v0.1.0", "name": "DataCut 0.1.0", "published_at": "2026-12-06T21:00:00Z", "body": "First"},
        {"tag_name": "v0.3.0", "name": "Draft", "draft": True, "created_at": "2026-12-09T00:00:00Z"},
        {"tag_name": "v0.2.0", "name": "DataCut 0.2.0", "published_at": "2026-12-07T05:00:00Z",
         "body": "## New\n- charts", "html_url": "https://github.com/o/r/releases/tag/v0.2.0"},
    ]
    built = changelog.build_changelog(releases)["releases"]
    assert [r["version"] for r in built] == ["0.2.0", "0.1.0"]
    assert built[0]["date"] == "2026-12-07" and built[0]["tag"] == "v0.2.0"
    assert built[0]["url"].endswith("/v0.2.0")
    assert "<h3>New</h3>" in built[0]["html"] and "<li>charts</li>" in built[0]["html"]


def test_version_of_a_tag():
    assert changelog.version_of("v0.2.0") == "0.2.0"
    assert changelog.version_of("0.2.0") == "0.2.0"
    assert changelog.version_of("vision") == "vision"
