"""Every relative Markdown link of the pipeline's docs resolves.

The links between the harness's own pages are checked here, with no project
around them; ``test_doc_links_resolve_project.py`` checks every link of the
project's pages and of the harness's. What is read: inline links and images,
``[text](target)`` and ``![alt](target)``, and reference definitions
``[label]: target`` at the start of a line, the target maybe on the next
line and followed by nothing but a title (a footnote ``[^x]:`` is not
one). A target may hold balanced parentheses; it is stripped of ``<…>``,
of a title (``"…"``, ``'…'`` or ``(…)``), of a ``?query`` and of a
``#anchor``, percent-decoded, then resolved against the file's
directory, or against the repo root when it starts with ``/``. Skipped:
a target empty after stripping (an anchor-only link), a target with a
scheme (``https:``, ``mailto:``…), a link escaped by a backslash, a
fenced block (as ``issue_links.fenced_lines`` reads it), an HTML
comment, and a code span that holds the whole link; a code span never
crosses a blank line. A link whose text is a code span is checked.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import unquote

import pytest

from SPHarness.tests.agents._rendered import without_fences

# A code span: a run of backticks, the shortest content that holds no blank line, the same run again.
_CODE_SPAN_RE = re.compile(r"(?<!`)(`+)(?!`)((?:(?!\n[ \t]*\n).)+?)(?<!`)\1(?!`)", re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_TITLE = r"(?:\"[^\"]*\"|'[^']*'|\([^)]*\))"
# A link not escaped by a backslash; its text may hold one level of brackets; the target is ``<…>``
# or a run with no space that may hold balanced parentheses; the title is ``"…"``, ``'…'`` or ``(…)``.
_INLINE_RE = re.compile(
    r"(?<!\\)!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*(<[^>]*>|(?:[^()\s]|\([^()\s]*\))+)(?:\s+" + _TITLE + r")?\s*\)"
)
# A definition's target may sit on the next line; nothing but a title may follow it.
_REFDEF_RE = re.compile(
    r"^[ \t]{0,3}\[(?!\^)[^\]]+\]:[ \t]*\n?[ \t]*(<[^>]*>|\S+)(?:[ \t]+" + _TITLE + r")?[ \t]*$", re.MULTILINE
)
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _targets(text: str) -> list[tuple[int, str]]:
    """The ``(line, target)`` of every link to check in ``text``."""
    text = without_fences(text)
    spans = [m.span() for m in _CODE_SPAN_RE.finditer(text)] + [m.span() for m in _COMMENT_RE.finditer(text)]

    def in_code(pos: int) -> bool:
        return any(start <= pos < end for start, end in spans)

    found = [(m.start(), m.group(1)) for m in _INLINE_RE.finditer(text) if not in_code(m.start())]
    found += [(m.start(), m.group(1)) for m in _REFDEF_RE.finditer(text) if not in_code(m.start())]
    return sorted((text.count("\n", 0, pos) + 1, target) for pos, target in found)


def _local_path(target: str) -> str:
    """The file part of ``target``, decoded: no ``<…>``, no ``#anchor``; ``""`` for an anchor-only or external link."""
    target = target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1].strip()
    if _SCHEME_RE.match(target):
        return ""
    return unquote(re.split(r"[#?]", target, maxsplit=1)[0])


def _broken(path: Path, root: Path, within: Path | None = None) -> list[str]:
    """The links of ``path`` that do not resolve; a target that starts with ``/`` is read from ``root``. With
    ``within``, the links that lead out of this directory are left out."""
    broken = []
    for line, target in _targets(path.read_text(encoding="utf-8")):
        local = _local_path(target)
        base = root if local.startswith("/") else path.parent
        if not local:
            continue
        linked = Path(os.path.normpath(base / local.lstrip("/")))
        if (within is None or linked.is_relative_to(within)) and not linked.exists():
            broken.append(f"line {line}: {target}")
    return broken


def test_the_links_between_the_harness_pages_resolve(harness_alone: Path) -> None:
    """A page of the harness may also link to a page every project has: those links are checked with the project."""
    harness = harness_alone / "SPHarness"
    pages = sorted((harness / "docs").rglob("*.md"))
    assert pages
    broken = {page.name: found for page in pages if (found := _broken(page, harness_alone, within=harness))}
    assert broken == {}


def test_a_link_that_leaves_the_directory_is_left_out(tmp_path: Path) -> None:
    page = tmp_path / "inside" / "page.md"
    page.parent.mkdir()
    page.write_text("[a](gone.md) [b](../outside.md)\n[c](/inside/gone.md) [d](/outside.md)\n", encoding="utf-8")
    assert _broken(page, tmp_path, within=page.parent) == ["line 1: gone.md", "line 2: /inside/gone.md"]


def test_the_scan_finds_inline_links_images_and_reference_definitions() -> None:
    text = 'See [a](a.md) and ![img](pics/b.png "title").\n\n[ref]: <c d.md>\n   [r2]: e.md#part\n'
    assert _targets(text) == [(1, "a.md"), (1, "pics/b.png"), (3, "<c d.md>"), (4, "e.md#part")]


def test_a_link_whose_text_is_a_code_span_is_checked() -> None:
    assert _targets("Read [`x.py`](../x.py) and [`[y]`](y.md).\n") == [(1, "../x.py"), (1, "y.md")]


def test_a_link_inside_a_code_span_is_skipped() -> None:
    assert _targets("A wiki link `[[x]](missing.md)` and ``[a](b.md) ` ``.\n") == []


def test_a_link_in_a_fenced_block_is_skipped() -> None:
    # A shorter fence does not close a longer one.
    text = "````markdown\n[a](missing.md)\n```\nstill in\n````\n[b](b.md)\n~~~\n[c](c.md)\n~~~\n"
    assert _targets(text) == [(6, "b.md")]


def test_a_link_that_wraps_its_text_is_found_on_its_line() -> None:
    assert _targets("one\n[some\nwrapped text](w.md)\n") == [(2, "w.md")]


@pytest.mark.parametrize(
    ("target", "local"),
    [
        ("#heading", ""),
        ("https://example.com/x.md", ""),
        ("mailto:someone@example.com", ""),
        ("<a b.md#x>", "a b.md"),
        ("../c.md#x", "../c.md"),
        ("d.md", "d.md"),
    ],
)
def test_the_target_is_stripped_to_its_file(target: str, local: str) -> None:
    assert _local_path(target) == local


def test_a_missing_target_is_reported(tmp_path: Path) -> None:
    (tmp_path / "here.md").write_text("x", encoding="utf-8")
    page = tmp_path / "page.md"
    page.write_text("[ok](here.md#a) [no](gone.md) [top](#a) [web](https://x.y/z)\n", encoding="utf-8")
    assert _broken(page, tmp_path) == ["line 1: gone.md"]


def test_a_footnote_definition_is_not_a_link() -> None:
    """Review F-001: ``[^1]: text`` is a footnote, not a reference definition."""
    assert _targets("Text[^1].\n\n[^1]: See the note.\n[ref]: r.md\n") == [(4, "r.md")]


def test_a_code_span_stops_at_a_blank_line() -> None:
    """Review F-002: a lone backtick does not hide the links of the next paragraphs."""
    text = "a lone ` here\n\n[x](gone.md)\n\nthen `code [y](in.md)`\n"
    assert _targets(text) == [(3, "gone.md")]


def test_a_line_with_an_info_string_does_not_close_a_fence() -> None:
    """Review F-003: in CommonMark a closing fence carries no info string."""
    assert _targets("```\n```python\n[a](missing.md)\n```\n[b](b.md)\n") == [(5, "b.md")]


def test_a_fence_in_a_list_item_is_skipped() -> None:
    """Review F-004: the repo's fence tracker (``issue_links.fenced_lines``) reads list-item fences."""
    assert _targets("- item:\n  ```\n  [a](missing.md)\n  ```\n- [b](b.md)\n") == [(5, "b.md")]


@pytest.mark.parametrize(
    ("link", "local"),
    [("[a](x.md 'T')", "x.md"), ('[a](x.md "T")', "x.md"), ("[a](x.md (T))", "x.md"), ("[a](<x y.md> 'T')", "x y.md")],
)
def test_a_link_with_a_title_is_found(link: str, local: str) -> None:
    """Review F-009: every CommonMark title form."""
    assert [_local_path(target) for _, target in _targets(link + "\n")] == [local]


def test_an_encoded_or_root_relative_target_resolves(tmp_path: Path) -> None:
    """Review F-009: ``%20`` is decoded; ``/x`` is read from the repo root."""
    (tmp_path / "my page.md").write_text("x", encoding="utf-8")
    (tmp_path / "CLAUDE.md").write_text("x", encoding="utf-8")
    sub = tmp_path / "docs"
    sub.mkdir()
    page = sub / "page.md"
    page.write_text("[a](../my%20page.md) [b](/CLAUDE.md) [c](/no-such-file.md)\n", encoding="utf-8")
    assert _broken(page, tmp_path) == ["line 1: /no-such-file.md"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[a](foo(bar).md)\n", ["foo(bar).md"]),
        ("[a](x.md?raw=1#top)\n", ["x.md"]),
        ("\\[a](escaped.md) [b](b.md)\n", ["b.md"]),
        ("<!-- [a](c.md)\n[d](d.md) -->\n[e](e.md)\n", ["e.md"]),
    ],
    ids=["balanced-parens", "query", "escaped", "html-comment"],
)
def test_parens_queries_escapes_and_comments(text: str, expected: list[str]) -> None:
    """Review F-014: a valid link is not reported broken, and text that is no link is not read as one."""
    assert [_local_path(target) for _, target in _targets(text)] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("[Note]: see below\n", []),
        ("[t]:\n  next.md\n", [(1, "next.md")]),
        ('[t]: t.md "Title"\n', [(1, "t.md")]),
    ],
    ids=["prose-label", "next-line-target", "title"],
)
def test_a_reference_definition_is_read_as_commonmark_does(text: str, expected: list[tuple[int, str]]) -> None:
    """Review F-015: a label followed by prose is a paragraph; a target may sit on the next line."""
    assert _targets(text) == expected
