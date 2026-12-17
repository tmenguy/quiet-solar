"""No file of the harness cites a past task, nor a finding, a decision or a criterion of one.

The harness is read in projects that never had these tasks: a number leads
nowhere there. A file says why, in words.

The check knows the shape of an id, and needs no project's prefix. It is
strict in *prose* (a comment, a docstring, a page), where an example of an id
cannot be told from a citation: prose writes the placeholder, ``F-<NNN>``, or
says it in words. In *code* (the other strings, the names), the ids of a
test's data are no citation: only what is certainly one is refused.

A word that is no id, and looks like one, goes to :data:`TECHNICAL_WORDS`. The
samples of this module are built in pieces: it is checked too.
"""

from __future__ import annotations

import ast
import io
import itertools
import os
import re
import tokenize
from collections.abc import Iterator
from pathlib import Path

import pytest

from SPHarness.tests._paths import HARNESS_DIR
from SPHarness.tests._sample import SAMPLE_PREFIX

# Words that look like an id and are none: an encoding, a display server, a title's level, two lint codes that a comment
# explains, and the end of a pattern's range.
TECHNICAL_WORDS = frozenset({"UTF-8", "X11", "H1", "I001", "PLC2701", "Z0-9"})
# The prefixes of the projects that the tests invent.
INVENTED_PREFIXES = (SAMPLE_PREFIX, "AB", "ZZ")
# The ids that the agents show as examples of a format, by file below the harness.
EXAMPLES = {
    "scripts/agent_templates/_macros.md.j2": frozenset({"D15", "K1", "K2", "K3", "K4"}),
    "scripts/agent_templates/sph-review-finding-verifier.md.j2": frozenset({"F-001", "C-1", "C-2"}),
}

_ONE_WORD = r"(?<!\w)(?:{})(?!\w)"
_REVIEW_FIX = r"(?:review[ -])?fix"
_BEFORE_A_NUMBER = rf"{_REVIEW_FIX}|PR|§"
PROSE = re.compile(
    "|".join(
        (
            _ONE_WORD.format(r"(?:[A-Z][A-Z0-9]{0,4}|<prefix>)-?[0-9]+(?:-[0-9]+)?"),
            _ONE_WORD.format(rf"(?i:{_BEFORE_A_NUMBER})\s*#?[0-9]+"),
            r"#[0-9]{1,5}(?!\w)",
        )
    )
)
# A citation that a line break cuts in two: the end of a line of prose, and the start of the next one.
CUT_WORD = re.compile(rf"(?<!\w)(?i:{_BEFORE_A_NUMBER})\s*$")
CUT_NUMBER = re.compile(r"\s*(?:#\s+)?(#?[0-9]+)(?!\w)")
CODE = re.compile(
    "|".join(
        (
            _ONE_WORD.format(r"[A-Z][A-Z0-9]{1,15}-[0-9]+|AC[0-9]+"),
            _ONE_WORD.format(rf"(?i:{_REVIEW_FIX})\s*#[0-9]+"),
        )
    )
)
FUNCTION_NAME = re.compile(r"fix[0-9]{2}(?![0-9])|_[a-z]{1,2}[0-9]+_", re.IGNORECASE)
CONSTANT_NAME = re.compile(r"_*[A-Z]{2,}[0-9]+(?=_|$)")
# A directive is read by a tool: its codes are no words of the comment.
DIRECTIVE = re.compile(r"noqa: ?[A-Z]+[0-9]+(?:, ?[A-Z]+[0-9]+)*|shellcheck [a-z]+=\S+")
# A `#` inside a word (`${#list}`) opens no comment.
HASH_COMMENT = re.compile(r"(?:^|(?<=\s))#.*")
# The `n` of an escaped line break is no letter of the word that follows it.
ESCAPE = re.compile(r"\\[abfnrtv]")

Piece = tuple[int, str]


def _lines(first: int, text: str) -> Iterator[Piece]:
    yield from enumerate(text.split("\n"), first)


def _blank(match: re.Match[str]) -> str:
    return " " * len(match.group())


def _python(text: str) -> tuple[list[Piece], list[Piece], list[Piece]]:
    """The prose, the strings and the names that ``text`` defines."""
    prose: list[Piece] = []
    code: list[Piece] = []
    names: list[Piece] = []
    docstrings: set[tuple[int, int]] = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            if ast.get_docstring(node, clean=False) is not None:
                docstrings.add((node.body[0].lineno, node.body[0].col_offset))
            if not isinstance(node, ast.Module):
                names += [(node.lineno, found.group()) for found in FUNCTION_NAME.finditer(node.name)]
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names += [(node.lineno, found.group())] if (found := CONSTANT_NAME.match(node.id)) else []
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            prose += _lines(token.start[0], token.string)
        elif token.type in (tokenize.STRING, tokenize.FSTRING_MIDDLE):
            (prose if token.start in docstrings else code).extend(_lines(token.start[0], token.string))
    return prose, code, names


def _with_hash_comments(text: str) -> tuple[list[Piece], list[Piece]]:
    prose, code = [], []
    for number, line in _lines(1, text):
        comment = HASH_COMMENT.search(line)
        prose += [(number, comment.group())] if comment else []
        code.append((number, line[: comment.start()] if comment else line))
    return prose, code


def _cut_in_two(prose: list[Piece]) -> Iterator[Piece]:
    """The citations whose word ends a line and whose number starts the next one, on the line of the word."""
    for (number, line), (following, rest) in itertools.pairwise(prose):
        word, cited = CUT_WORD.search(line), CUT_NUMBER.match(rest)
        if following == number + 1 and word and cited:
            yield number, f"{word.group().rstrip()} {cited.group(1)}"


def _passes(word: str, examples: frozenset[str]) -> bool:
    return (
        word.strip("_").upper() in TECHNICAL_WORDS
        or word in examples
        or re.fullmatch(rf"(?:{'|'.join(INVENTED_PREFIXES)})-[0-9]+", word) is not None
    )


def citations(text: str, suffix: str, examples: frozenset[str] = frozenset()) -> list[Piece]:
    """The citations of ``text``, the content of a file that ends with ``suffix``, as ``(line, what)`` in line order."""
    names: list[Piece] = []
    if suffix == ".py":
        prose, code, names = _python(text)
    elif suffix in (".md", ".j2"):
        prose, code = list(_lines(1, text)), []
    elif suffix == ".json":
        prose, code = [], list(_lines(1, text))
    else:
        prose, code = _with_hash_comments(text)
    prose = [(number, DIRECTIVE.sub(_blank, piece)) for number, piece in prose]
    found = [*names, *_cut_in_two(prose)] + [
        (number, match.group())
        for pieces, pattern in ((prose, PROSE), (code, CODE))
        for number, piece in pieces
        for match in pattern.finditer(ESCAPE.sub(_blank, piece))
    ]
    return sorted((number, word) for number, word in found if not _passes(word, examples))


def harness_files() -> Iterator[tuple[str, str]]:
    """Every text file of the harness, as ``(path below it, text)``; what a tool leaves there is skipped."""
    for directory, subdirectories, files in os.walk(HARNESS_DIR):
        subdirectories[:] = sorted(name for name in subdirectories if not name.startswith((".", "__pycache__")))
        for name in sorted(files):
            path = Path(directory) / name
            try:
                yield path.relative_to(HARNESS_DIR).as_posix(), path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue


def report(path: str, found: list[Piece]) -> list[str]:
    return [f"{path}:{number}: {word}" for number, word in found]


ADVICE = 'say why, not the task\'s number (SPHarness/docs/quality-gate.md, "No past task"):\n'


def test_the_harness_cites_no_past_task() -> None:
    found = [
        line
        for path, text in harness_files()
        for line in report(
            f"{HARNESS_DIR.name}/{path}", citations(text, Path(path).suffix, EXAMPLES.get(path, frozenset()))
        )
    ]
    assert not found, ADVICE + "\n".join(found)


def test_every_kind_of_file_is_read() -> None:
    read = {path for path, _ in harness_files()}
    assert {
        "pytest.ini",
        "docs/rules.md",
        "scripts/verify.py",
        "scripts/worktree-setup.sh",
        "scripts/requirements.txt",
        "scripts/agent_templates/_macros.md.j2",
        "tests/test_no_past_task.py",
        "tests/data/long-loop.review_ledger.json",
    } <= read


@pytest.mark.parametrize("path", sorted(EXAMPLES))
def test_an_example_that_its_file_no_longer_holds_goes(path: str) -> None:
    shown = {word for _, word in citations((HARNESS_DIR / path).read_text(encoding="utf-8"), Path(path).suffix)}
    assert EXAMPLES[path] <= shown


# A prefix outside INVENTED_PREFIXES.
_TASK = f"{'ACME'}-597"
_CRITERION = f"{'AC'}-5"
_HASH = "#"

# What prose refuses, and code lets through: the ids of a test's data.
_PROSE_ONLY = ["D3", "F-006", "C-1", "NTH4", "<prefix>-545", "#42", "#12345", "PR 456", "§7", "fix 04"]
# What both refuse.
_EVERYWHERE = [
    _TASK,
    _CRITERION,
    f"{'AC'}5",
    f"{'MF'}-1",
    f"{'R2'}-25",
    f"{'DP2'}-4",
    f"fix {_HASH}4",
    f"Review fix {_HASH}01",
    f"review-fix {_HASH}01",
]
# What neither refuses.
_NOWHERE = [
    "SMP-466", "AB-17", "ZZ-7", "SMP_17", "<prefix>_17", "<prefix>-<N>", "F-<NNN>", "AC-<n>", "#<N>",
    "UTF-8", "X11", "#a1b2c3", "#123456", "Python 3.14", "a-5", "sha256", "prefix 4", "v2", "CamelCase7", "X_F-006",
]  # fmt: skip


def _as_python(text: str, *, prose: bool) -> list[str]:
    if prose:
        return [
            f"x = 1  # {text} here\n",
            f'"""A module: {text}."""\n',
            f'def f():\n    """One line.\n\n    ({text})\n    """\n',
        ]
    return [f'x = "{text} here"\n', f"x = f'{{y}} {text}'\n", f'x = """one\n{text}\n"""\n']


@pytest.mark.parametrize("word", [*_PROSE_ONLY, *_EVERYWHERE])
def test_prose_refuses_every_id(word: str) -> None:
    for source in _as_python(word, prose=True):
        assert citations(source, ".py"), source
    for suffix in (".md", ".j2"):
        assert citations(f"See {word}.\n", suffix)
        assert citations(f"{{# {word} #}}\n", suffix)
    for suffix in (".sh", ".yml", ".ini", ".txt"):
        assert citations(f"# see {word}\n", suffix)
        assert citations(f"run  # {word}: why\n", suffix)


@pytest.mark.parametrize("word", _EVERYWHERE)
def test_code_refuses_what_is_certainly_a_citation(word: str) -> None:
    for source in _as_python(word, prose=False):
        assert citations(source, ".py"), source
    assert citations(f'{{"title": "{word}"}}\n', ".json")
    for suffix in (".sh", ".yml", ".ini", ".txt"):
        assert citations(f'echo "{word}"\n', suffix)


@pytest.mark.parametrize("escape", ["\\n", "\\t"])
@pytest.mark.parametrize(
    ("suffix", "source"),
    [
        (".py", 'x = "one{}"\n'),
        (".json", '{{"note": "one{}"}}\n'),
        (".sh", 'printf "one{}"\n'),
        (".yml", 'run: printf "one{}"\n'),
        (".ini", "note = one{}\n"),
        (".txt", "one{}\n"),
    ],
)
def test_an_escape_before_an_id_does_not_hide_it(suffix: str, source: str, escape: str) -> None:
    assert citations(source.format(escape + _TASK), suffix) == [(1, _TASK)]


@pytest.mark.parametrize(
    ("suffix", "source"),
    [
        (".py", '"""One, see {}\n{}."""\n'),
        (".py", "# one, see {}\n# {}.\n"),
        (".py", "def f():\n    # one, see {}\n    # {}.\n    return 1\n"),
        (".sh", "# one, see {}\n# {}.\n"),
        (".yml", "# one, see {}\n# {}.\n"),
        (".md", "One, see {}\n{}.\n"),
        (".j2", "{{# One, see {}\n    {}. #}}\n"),
    ],
)
@pytest.mark.parametrize(("word", "number"), [("PR", "456"), ("fix", "04"), ("review fix", "4"), ("§", "7")])
def test_a_line_break_does_not_hide_a_number(suffix: str, source: str, word: str, number: str) -> None:
    line = 2 if source.startswith("def") else 1
    assert citations(source.format(word, number), suffix) == [(line, f"{word} {number}")]


@pytest.mark.parametrize(
    "source", ["One PR\n\n456 files.\n", "One prefix\n4 files.\n", "One PR\n4th file.\n", "PR\n- 4 files\n"]
)
def test_a_line_that_starts_with_another_number_passes(source: str) -> None:
    assert citations(source, ".md") == []


@pytest.mark.parametrize("word", _PROSE_ONLY)
def test_code_lets_the_ids_of_a_tests_data_through(word: str) -> None:
    for source in _as_python(word, prose=False):
        assert citations(source, ".py") == [], source
    assert citations(f'{{"id": "{word}"}}\n', ".json") == []


@pytest.mark.parametrize("word", _NOWHERE)
def test_what_is_no_citation_passes(word: str) -> None:
    for source in _as_python(word, prose=True) + _as_python(word, prose=False):
        assert citations(source, ".py") == [], source
    assert citations(f"See {word}.\n", ".md") == []
    assert citations(f'echo "{word}"  # {word}\n', ".sh") == []


@pytest.mark.parametrize(
    "comment",
    ["# noqa: E402", "# noqa: E402, F401 - why", "# shellcheck disable=SC2317  # why", "# type: ignore[attr]"],
)
def test_a_directive_is_set_aside(comment: str) -> None:
    assert citations(f"x = 1  {comment}\n", ".py") == []
    assert citations(f"{comment}\n", ".sh") == []
    assert citations(f"x = 1  {comment} ({_TASK})\n", ".py") == [(1, _TASK)]


@pytest.mark.parametrize(
    ("source", "word"),
    [
        ("def test_fix01_f001_x(): ...", "fix01"),
        ("def test_the_fix02(): ...", "fix02"),
        ("async def test_m1_refuses(): ...", "_m1_"),
        ("class Test_qs_f12_Case: ...", "_f12_"),
        ("def test_replay_qs471_ends(): ...", "_qs471_"),
        (f"{'ACME'}471_LEDGER = 1", f"{'ACME'}471"),
        (f"{'ACME'}471: int = 1", f"{'ACME'}471"),
        (f"_{'ACME'}471_LEDGER = 1", f"_{'ACME'}471"),
    ],
)
def test_a_name_that_holds_an_id_is_refused(source: str, word: str) -> None:
    assert (1, word) in citations(source + "\n", ".py")


@pytest.mark.parametrize(
    "source",
    [
        "def test_the_fix_is_here(): ...",
        "def test_exits_2_on_an_error(): ...",
        "def test_round_2_redoes(): ...",
        "def sha256(): ...",
        "def test_the_x11_forwarding(): ...",
        "STDERR_422 = 1",
        "A1 = 1",
        "print(OTHER99_NAME)",
    ],
)
def test_an_ordinary_name_passes(source: str) -> None:
    assert citations(source + "\n", ".py") == []


def test_a_failure_names_the_line_and_what_was_found() -> None:
    text = f'"""One.\n\nTwo ({_TASK}).\n"""\n\nx = "a\\n{_CRITERION}"  # F-006\n'
    assert report("a.py", citations(text, ".py")) == [f"a.py:3: {_TASK}", f"a.py:6: {_CRITERION}", "a.py:6: F-006"]


def test_a_file_shows_its_own_examples_only() -> None:
    assert citations("D15 and D16\n", ".j2", frozenset({"D15"})) == [(1, "D16")]


def test_a_hash_inside_a_word_opens_no_comment() -> None:
    assert citations('[ "${#LIST[@]}" -gt 0 ] && echo "F-006"\n', ".sh") == []
