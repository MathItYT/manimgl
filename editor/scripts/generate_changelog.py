"""
The editor's changelog, from the repository's GitHub releases: each release's version, title,
date and notes, the notes turned from Markdown into HTML, newest first, written to
editor/docs/changelog.json. The editor shows the releases a visitor has not seen yet when it
opens, and every release from its "What's new" button.

    python editor/scripts/generate_changelog.py

Releases are read from GITHUB_REPOSITORY (owner/name, set in GitHub Actions) or
MathItYT/datacut, with GITHUB_TOKEN if it is set. Drafts are left out. When GitHub cannot be
reached the changelog already written is kept, so a deployment never fails over it.

The notes are turned into HTML by Python-Markdown (fenced code, tables) and then trusted no
more than any text: nh3 keeps only formatting tags, links only to http(s) addresses or the
page's own anchors, and drops everything else (scripts, styles, images, event attributes).
Needs `pip install markdown nh3`.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "editor" / "docs" / "changelog.json"
DEFAULT_REPOSITORY = "MathItYT/datacut"


# ---------------------------------------------------------------------------
# Markdown, with Python-Markdown, made safe with nh3
# ---------------------------------------------------------------------------

# What the notes may become: text formatting, lists, tables, code and links, and nothing that
# runs or loads anything (no script, style, iframe, img, form or event attribute)
ALLOWED_TAGS = {
    "h2", "h3", "h4", "h5", "h6", "p", "br", "hr", "blockquote",
    "ul", "ol", "li", "strong", "em", "b", "i", "del", "code", "pre", "a",
    "table", "thead", "tbody", "tr", "th", "td", "details", "summary",
}
# A code block's class is kept through allowed_classes, which nh3 wants kept out of here
ALLOWED_ATTRIBUTES = {"a": {"href"}, "th": {"align"}, "td": {"align"}}


_LIST_ITEM = re.compile(r"^( +)([-*+]|\d+[.)]) ")
_FENCE = re.compile(r"^\s*(```|~~~)")


def github_list_indent(text: str) -> str:
    """
    Sublists indented as GitHub takes them, by 2 spaces, indented by the 4 Python-Markdown
    needs, outside fenced code
    """
    out, in_fence = [], False
    for line in (text or "").replace("\r\n", "\n").split("\n"):
        if _FENCE.match(line):
            in_fence = not in_fence
        elif not in_fence:
            m = _LIST_ITEM.match(line)
            if m and len(m.group(1)) % 4:
                line = " " * (2 * len(m.group(1))) + line[len(m.group(1)):]
        out.append(line)
    return "\n".join(out)


def markdown_to_html(text: str) -> str:
    """
    Release notes as HTML that is safe to show. Headings move down a level (a note's `##` is an
    <h3>), since the editor titles each release itself; links go to http(s) addresses or the
    page's own anchors, and open in a new tab.
    """
    import markdown
    import nh3

    rendered = markdown.markdown(
        github_list_indent(text),
        extensions=["fenced_code", "tables", "sane_lists", "toc"],
        extension_configs={"toc": {"baselevel": 2, "anchorlink": False, "permalink": False}},
        output_format="html",
    )
    return nh3.clean(
        rendered,
        tags=ALLOWED_TAGS,
        attributes=ALLOWED_ATTRIBUTES,
        url_schemes={"http", "https"},
        allowed_classes={"code": {f"language-{lang}" for lang in _LANGUAGES}},
        link_rel="noopener noreferrer",
        set_tag_attribute_values={"a": {"target": "_blank"}},
        strip_comments=True,
    ).strip()


# Fenced code languages whose class is kept, for highlighting
_LANGUAGES = (
    "python", "py", "sh", "bash", "shell", "console", "powershell", "ps1", "yaml", "yml",
    "toml", "json", "js", "javascript", "ts", "typescript", "html", "css", "md", "markdown",
    "text", "txt", "diff", "rust", "typst", "latex", "tex", "ini", "cfg",
)


# ---------------------------------------------------------------------------
# Releases
# ---------------------------------------------------------------------------

def version_of(tag: str) -> str:
    """v0.2.0 -> 0.2.0"""
    return tag[1:] if tag[:1] in ("v", "V") and tag[1:2].isdigit() else tag


def entry(release: dict) -> dict:
    tag = release.get("tag_name") or ""
    return {
        "version": version_of(tag),
        "tag": tag,
        "title": release.get("name") or tag,
        "date": (release.get("published_at") or release.get("created_at") or "")[:10],
        "url": release.get("html_url") or "",
        "prerelease": bool(release.get("prerelease")),
        "html": markdown_to_html(release.get("body") or ""),
    }


def fetch_releases(repository: str, token: str | None = None) -> list[dict]:
    releases: list[dict] = []
    page = 1
    while True:
        request = urllib.request.Request(
            f"https://api.github.com/repos/{repository}/releases?per_page=100&page={page}",
            headers={"Accept": "application/vnd.github+json", "User-Agent": "datacut-changelog"},
        )
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(request, timeout=30) as response:
            batch = json.load(response)
        releases += batch
        if len(batch) < 100:
            return releases
        page += 1


def build_changelog(releases: list[dict]) -> dict:
    published = [r for r in releases if not r.get("draft")]
    published.sort(key=lambda r: r.get("published_at") or r.get("created_at") or "", reverse=True)
    return {"releases": [entry(r) for r in published]}


def main() -> int:
    repository = os.environ.get("GITHUB_REPOSITORY") or DEFAULT_REPOSITORY
    try:
        releases = fetch_releases(repository, os.environ.get("GITHUB_TOKEN"))
    except (urllib.error.URLError, TimeoutError, ValueError) as err:
        print(f"Could not read the releases of {repository} ({err}); keeping {OUT.name} as it is")
        return 0
    changelog = build_changelog(releases)
    OUT.write_text(json.dumps(changelog, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    versions = ", ".join(r["version"] for r in changelog["releases"]) or "none"
    print(f"Wrote {OUT.relative_to(ROOT)}: {len(changelog['releases'])} releases ({versions})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
