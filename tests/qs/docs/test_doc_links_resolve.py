"""Every relative Markdown link of the pipeline's docs resolves.

Scans the files of ``test_agent_dir_links._scanned_files()`` (``CLAUDE.md``,
``docs/workflow/**``, ``docs/agents/**``): inline links and images,
``[text](target)`` and ``![alt](target)``, and reference definitions
``[label]: target`` at the start of a line. A target is stripped of
``<…>``, of a ``"title"`` and of a ``#anchor``, then resolved against the
file's directory. Skipped: a target empty after stripping (an anchor-only
link), a target with a scheme (``https:``, ``mailto:``…), a fenced block,
and a code span that holds the whole link. A link whose text is a code
span is checked.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.qs.docs.test_agent_dir_links import REPO_ROOT, _scanned_files

_FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
# A code span: a run of backticks, the shortest content, the same run again.
_CODE_SPAN_RE = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.DOTALL)
# The text of a link may hold one level of brackets; the target is ``<…>`` or a run with no space.
_INLINE_RE = re.compile(r"!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+\"[^\"]*\")?\s*\)")
_REFDEF_RE = re.compile(r"^[ \t]{0,3}\[[^\]]+\]:[ \t]+(<[^>]*>|\S+)", re.MULTILINE)
_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")


def _without_fences(text: str) -> str:
    """The text with each fenced block's lines blanked (the line count is kept)."""
    out: list[str] = []
    fence: str | None = None
    for line in text.split("\n"):
        match = _FENCE_RE.match(line)
        if fence is None and match:
            fence = match.group(1)
            out.append("")
        elif fence is not None:
            if match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence):
                fence = None
            out.append("")
        else:
            out.append(line)
    return "\n".join(out)


def _targets(text: str) -> list[tuple[int, str]]:
    """The ``(line, target)`` of every link to check in ``text``."""
    text = _without_fences(text)
    spans = [m.span() for m in _CODE_SPAN_RE.finditer(text)]

    def in_code(pos: int) -> bool:
        return any(start <= pos < end for start, end in spans)

    found = [(m.start(), m.group(1)) for m in _INLINE_RE.finditer(text) if not in_code(m.start())]
    found += [(m.start(), m.group(1)) for m in _REFDEF_RE.finditer(text) if not in_code(m.start())]
    return sorted((text.count("\n", 0, pos) + 1, target) for pos, target in found)


def _local_path(target: str) -> str:
    """The file part of ``target``: no ``<…>``, no ``#anchor``; ``""`` for an anchor-only or external link."""
    target = target.strip()
    if target.startswith("<") and target.endswith(">"):
        target = target[1:-1].strip()
    if _SCHEME_RE.match(target):
        return ""
    return target.split("#", 1)[0]


def _broken(path: Path) -> list[str]:
    broken = []
    for line, target in _targets(path.read_text(encoding="utf-8")):
        local = _local_path(target)
        if local and not (path.parent / local).exists():
            broken.append(f"line {line}: {target}")
    return broken


@pytest.mark.parametrize("path", _scanned_files(), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_every_relative_link_resolves(path: Path) -> None:
    broken = _broken(path)
    assert not broken, f"{path.relative_to(REPO_ROOT)} has links that do not resolve: {broken}"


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
    assert _broken(page) == ["line 1: gone.md"]
