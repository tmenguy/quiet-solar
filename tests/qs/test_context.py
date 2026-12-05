"""Tests for ``scripts/qs/context.py`` — stdout contract and gh overlap.

Most cases here are *characterization* tests: they pin ``context.py``'s
pre-parallelization behaviour (byte-identical stdout, guard
combinations, failure degradation) so that overlapping the two ``gh``
calls cannot change what agents parse. Deliberately **not** in that set —
these only pass once the calls actually overlap, and they are the
behavioural contract of the overlap itself:

- :func:`test_gh_calls_run_concurrently` (the barrier proof)
- the ``title-raises`` case of :func:`test_gh_failure_paths` (delta 1)
- :func:`test_local_git_failure_surfaces_sibling_gh_error`,
  :func:`test_both_gh_calls_raising_surfaces_both`,
  :func:`test_base_exception_in_worker_still_drains_sibling` and
  :func:`test_pr_only_failure_propagates_without_a_note`
- :func:`test_caller_side_interrupt_is_not_settled_as_a_worker_outcome` —
  the one case that drives a helper directly rather than ``main()``; see
  its docstring for why
- :func:`test_parallel_gh_calls_get_devnull_stdin`

No case count is stated on purpose — it rots (review fix #01 N5).

Everything patches **``utils.run`` and only ``utils.run``**: ``run_gh``
and ``run_git`` resolve ``run`` from ``utils.__dict__`` at call time, so
a single patch catches every subprocess. Patching ``utils.run_gh`` would
miss ``context._issue_title`` (it holds its own reference); patching
``context.run_gh`` would miss ``utils.find_pr_for_branch``.

``context`` / ``utils`` are imported *inside* each test because
``tests/qs/conftest.py``'s autouse ``_add_scripts_qs_to_syspath`` fixture
inserts ``scripts/qs/`` at fixture time and purges those modules on
teardown.
"""

from __future__ import annotations

import json
import subprocess
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, NamedTuple

import pytest

PR_URL = "https://github.com/tmenguy/quiet-solar/pull/7"
PR_JSON = f'[{{"number": 7, "url": "{PR_URL}", "state": "OPEN"}}]'

GIT_BRANCH = ["git", "branch", "--show-current"]
GIT_ROOT = ["git", "rev-parse", "--show-toplevel"]
# QS-467: the issue is read with ONE GraphQL call (title, labels, body and
# the native links); `gh issue view` is now the fallback's, told apart from
# a blocker's state call by its `--json` value.
GH_ISSUE = ["gh", "api", "graphql"]
GH_ISSUE_FALLBACK = ["gh", "issue", "view"]
GH_PR = ["gh", "pr", "list"]

GH_ISSUE_BOOM = "boom: gh api graphql"
GH_FALLBACK_BOOM = "boom: gh issue view"
GH_STATE_BOOM = "boom: gh issue view --json state"
GH_PR_BOOM = "boom: gh pr list"

RaiseTarget = Literal["issue", "pr", "fallback", "state"]

REPO = "tmenguy/quiet-solar"
START = "<!-- qs-links:start -->"
END = "<!-- qs-links:end -->"
HEADER = "**Links** — kept by the pipeline; GitHub's own links are the truth."


def _links_block(*lines: str) -> str:
    """The text copy of an issue's links (QS-467 C8)."""
    return "\n".join([START, HEADER, *lines, END])


class _Interrupt(BaseException):
    """A ``BaseException`` that is *not* an ``Exception`` (review fix #02 R1).

    Stands in for the real ones a worker can surface —
    ``KeyboardInterrupt`` from a SIGINT delivered to the process alone, or
    ``SystemExit`` — without those two's side effects on the test runner.
    """


class _Call(NamedTuple):
    """One recorded ``utils.run`` invocation."""

    cmd: list[str]
    stdin: int | None


def _completed(cmd: list[str], stdout: str, returncode: int = 0) -> subprocess.CompletedProcess[str]:
    """Build a ``CompletedProcess`` the way ``utils.run`` would."""
    return subprocess.CompletedProcess(args=cmd, returncode=returncode, stdout=stdout, stderr="")


def _make_fake_run(
    *,
    branch: str,
    repo_root: Path,
    title: str = "Fake title",
    labels: Sequence[str] = (),
    body: str = "",
    parent: int | None = None,
    blockers: Sequence[tuple[int, str] | tuple[int, str, str]] = (),
    graphql_answer: str | None = None,
    blocker_states: dict[int, str | None] | None = None,
    gh_rc: dict[str, int] | None = None,
    barrier: threading.Barrier | None = None,
    raise_on: Sequence[RaiseTarget] = (),
    raise_cls: type[BaseException] = RuntimeError,
    git_root_fails: bool = False,
) -> tuple[Callable[..., subprocess.CompletedProcess[str]], list[_Call]]:
    """Return ``(fake_run, recorder)`` matching ``utils.run``'s signature.

    Dispatch is on ``cmd[:3]``: the first three tokens discriminate the
    git commands, the GraphQL issue read (``GH_ISSUE``), the PR lookup and
    ``gh issue view``; the two ``gh issue view`` commands — the fallback's
    (``--json title,labels,body``) and a blocker's state (``--json state``)
    — are told apart by their ``--json`` value (QS-467). The GraphQL read
    answers with ``title``, ``labels``, ``body``, ``parent`` and
    ``blockers`` (``(number, state)`` pairs, or ``(number, state, repo)``
    for a blocker in another repository), or with ``graphql_answer``
    verbatim; a state call answers from ``blocker_states`` (``None`` = a
    non-zero exit, ``"NOT-JSON"`` = an unparseable answer). ``gh_rc`` maps ``"issue"`` (the GraphQL read),
    ``"fallback"`` and ``"pr"`` to a return code
    (non-zero only ever for ``gh`` — the fake ignores ``check``, so a
    non-zero ``git`` response would silently return fake stdout instead of
    raising). ``barrier`` gates **only** ``gh`` commands: the pool block
    issues ``git`` concurrently too, so an ungated barrier would be
    satisfied by git+gh and stop discriminating serial from parallel.

    ``raise_on`` is a *sequence* of targets rather than a single value
    (review fix #01 N4): both targets are honoured — a silent no-op for
    ``"pr"`` is what blocked the "both raise" case — and a sequence is
    what lets one case raise from both. Unsupported values assert rather
    than no-op; ``raise_cls`` picks the class they raise, defaulting to
    ``RuntimeError``. ``git_root_fails`` makes ``git rev-parse --show-toplevel``
    raise ``CalledProcessError`` the way ``check=True`` would, which is
    how the local git work is failed while both ``gh`` futures are in
    flight.

    The recorder is written from both pool workers and the main thread, so
    it is guarded by an internal lock; all assertions on it must be
    order-independent.
    """
    assert not isinstance(raise_on, str), "raise_on takes a sequence, e.g. ('issue',)"
    unsupported = set(raise_on) - {"issue", "pr", "fallback", "state"}
    assert not unsupported, f"unsupported raise_on target(s): {sorted(unsupported)}"
    codes = gh_rc or {}
    states = blocker_states or {}
    recorder: list[_Call] = []
    lock = threading.Lock()

    def fake_run(
        cmd: list[str],
        *,
        check: bool = True,
        capture: bool = True,
        cwd: str | None = None,
        stdin: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        with lock:
            recorder.append(_Call(list(cmd), stdin))
        head = cmd[:3]
        if head == GIT_BRANCH:
            return _completed(cmd, f"{branch}\n" if branch else "")
        if head == GIT_ROOT:
            if git_root_fails:
                raise subprocess.CalledProcessError(128, cmd)
            return _completed(cmd, f"{repo_root}\n")
        if barrier is not None and cmd[0] == "gh":
            barrier.wait()
        if head == GH_ISSUE:
            if "issue" in raise_on:
                raise raise_cls(GH_ISSUE_BOOM)
            # QS-467: one GraphQL call returns the issue with its links.
            node = {
                "number": int(next(a for a in cmd if a.startswith("number=")).removeprefix("number=")),
                "title": title,
                "body": body,
                "repository": {"nameWithOwner": REPO},
                "labels": {"nodes": [{"name": name} for name in labels]},
                "parent": None if parent is None else {"number": parent, "state": "OPEN", "repository": {"nameWithOwner": REPO}},
                "blockedBy": {
                    "nodes": [
                        {
                            "number": b[0], "title": f"Blocker {b[0]}", "state": b[1], "stateReason": None, "closedAt": None,
                            "repository": {"nameWithOwner": b[2] if len(b) > 2 else REPO},
                        }
                        for b in blockers
                    ]
                },
            }
            answer = graphql_answer
            if answer is None:
                answer = json.dumps({"data": {"repository": {"issue": node}}})
            return _completed(cmd, f"{answer}\n", returncode=codes.get("issue", 0))
        if head == GH_ISSUE_FALLBACK and _json_field(cmd) == "state":
            if "state" in raise_on:
                raise raise_cls(GH_STATE_BOOM)
            state = states.get(int(cmd[3]))
            if state is None:
                return _completed(cmd, "", returncode=1)
            if state == "NOT-JSON":
                return _completed(cmd, "not json")
            return _completed(cmd, json.dumps({"state": state}))
        if head == GH_ISSUE_FALLBACK:
            assert _json_field(cmd) == "title,labels,body", cmd
            if "fallback" in raise_on:
                raise raise_cls(GH_FALLBACK_BOOM)
            # The former call: `--json title,labels,body` (QS-332 shape).
            issue_json = json.dumps(
                {
                    "title": title,
                    "labels": [{"name": name} for name in labels],
                    "body": body,
                }
            )
            return _completed(cmd, f"{issue_json}\n", returncode=codes.get("fallback", 0))
        if head == GH_PR:
            if "pr" in raise_on:
                raise raise_cls(GH_PR_BOOM)
            return _completed(cmd, PR_JSON, returncode=codes.get("pr", 0))
        raise AssertionError(f"unexpected command: {cmd}")

    return fake_run, recorder


def _json_field(cmd: list[str]) -> str:
    return cmd[cmd.index("--json") + 1] if "--json" in cmd else ""


def _select(recorder: list[_Call], prefix: list[str]) -> list[_Call]:
    """Return every recorded call whose first three tokens match ``prefix``."""
    return [call for call in recorder if call.cmd[:3] == prefix]


def _select_fallback(recorder: list[_Call]) -> list[_Call]:
    """The fallback's ``gh issue view <N> --json title,labels,body`` calls."""
    return [c for c in _select(recorder, GH_ISSUE_FALLBACK) if _json_field(c.cmd) == "title,labels,body"]


def _select_state(recorder: list[_Call]) -> list[_Call]:
    """The blocker-state ``gh issue view <M> --json state`` calls."""
    return [c for c in _select(recorder, GH_ISSUE_FALLBACK) if _json_field(c.cmd) == "state"]


def _notes(exc: BaseException) -> list[str]:
    """Return an exception's ``__notes__`` (absent until one is added)."""
    return list(getattr(exc, "__notes__", []))


def _run_main(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    """Drive ``context.main()`` under ``argv``; the caller reads stdout via capsys.

    ``sys.argv`` must be set explicitly — otherwise ``parse_args()``
    consumes pytest's own argv and exits 2. ``main()`` always ends in
    ``sys.exit(0)`` on success, so the caller asserts on the exit code.
    """
    import context  # type: ignore[import-not-found]

    monkeypatch.setattr("sys.argv", ["context.py", *argv])
    with pytest.raises(SystemExit) as exc:
        context.main()
    assert exc.value.code == 0


@pytest.fixture(autouse=True)
def _claude_code_harness(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin ``detect()`` to ``claude-code`` — it honours ``QS_HARNESS`` first."""
    monkeypatch.setenv("QS_HARNESS", "claude-code")


# ---------------------------------------------------------------------------
# AC1 — stdout is byte-identical
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("with_story", [False, True], ids=["no-story", "with-story"])
def test_stdout_is_byte_identical(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    with_story: bool,
) -> None:
    """stdout equals ``json.dumps(expected, indent=2) + "\\n"``, key order included.

    The ``with-story`` case also writes a historical review-fix file next
    to the story: fix plans are gone from the pipeline (QS-455), so it must
    not surface anywhere in the context.
    """
    import utils  # type: ignore[import-not-found]

    stories = tmp_path / "docs" / "stories"
    story = stories / "QS-42.story.md"
    if with_story:
        stories.mkdir(parents=True)
        story.write_text("# story\n")
        (stories / "QS-42.story_review_fix_#01.md").write_text("# fix 1\n")

    fake_run, _recorder = _make_fake_run(branch="QS_42", repo_root=tmp_path)
    monkeypatch.setattr(utils, "run", fake_run)

    _run_main(monkeypatch, [])

    expected = {
        "harness": "claude-code",
        "branch": "QS_42",
        "issue": 42,
        "title": "Fake title",
        "story_file": str(story) if with_story else "",
        "story_exists": with_story,
        "pr_number": 7,
        "pr_url": PR_URL,
        "worktree": str(tmp_path),
        "labels": [],
        "kind": "",
        "target": "",
        "scale": "",
        "lane": "",
        "parent_epic": None,
        "parent_epic_doc": "",
        "parent": None,
        "parent_story": "",
        "open_blockers": [],
        "links_state": "github",
    }
    assert capsys.readouterr().out == json.dumps(expected, indent=2) + "\n"


def test_stdout_is_byte_identical_labelled_task(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The labelled-task twin of the byte pin (QS-332).

    Pins the appended-key emission contract — ``labels``, ``kind``,
    ``target``, ``scale``, ``lane``, ``parent_epic``, ``parent_epic_doc``
    (QS-340), in that order after the pre-existing keys — with every axis
    populated and the parent epic resolved from the body's ``Refs`` line
    (its doc does not exist in ``tmp_path``, so ``parent_epic_doc`` is
    ``""``).
    """
    import utils  # type: ignore[import-not-found]

    fake_run, _recorder = _make_fake_run(
        branch="QS_42",
        repo_root=tmp_path,
        labels=["enhancement", "kind:feature", "target:factory", "scale:task"],
        body="intro\n\nRefs #321\n",
    )
    monkeypatch.setattr(utils, "run", fake_run)

    _run_main(monkeypatch, [])

    expected = {
        "harness": "claude-code",
        "branch": "QS_42",
        "issue": 42,
        "title": "Fake title",
        "story_file": "",
        "story_exists": False,
        "pr_number": 7,
        "pr_url": PR_URL,
        "worktree": str(tmp_path),
        "labels": ["enhancement", "kind:feature", "target:factory", "scale:task"],
        "kind": "feature",
        "target": "factory",
        "scale": "task",
        "lane": "feature-factory",
        "parent_epic": 321,
        "parent_epic_doc": "",
        "parent": None,
        "parent_story": "",
        "open_blockers": [],
        "links_state": "github",
    }
    assert capsys.readouterr().out == json.dumps(expected, indent=2) + "\n"


@pytest.mark.parametrize(
    ("body", "doc_exists", "expected_suffix"),
    [
        ("### Parent epic\n\n#321\n", True, "docs/epics/QS-321.md"),
        ("### Parent epic\n\n#321\n", False, None),
        ("no parent here\n", True, None),
    ],
    ids=["set-and-exists", "set-but-missing", "unset"],
)
def test_parent_epic_doc_resolves_like_story_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    body: str,
    doc_exists: bool,
    expected_suffix: str | None,
) -> None:
    """QS-340 gap 8: a child worktree finds its parent epic's document the
    way it finds ``story_file`` — an absolute path when it exists, else
    ``""``."""
    import context  # type: ignore[import-not-found]
    import utils  # type: ignore[import-not-found]

    if doc_exists:
        (tmp_path / "docs" / "epics").mkdir(parents=True)
        (tmp_path / "docs" / "epics" / "QS-321.md").write_text("# Epic\n")
    fake_run, _recorder = _make_fake_run(branch="QS_42", repo_root=tmp_path, body=body)
    monkeypatch.setattr(utils, "run", fake_run)

    ctx = context.build_context()
    keys = list(ctx)
    assert keys[keys.index("parent_epic") + 1] == "parent_epic_doc"
    if expected_suffix is None:
        assert ctx["parent_epic_doc"] == ""
    else:
        assert ctx["parent_epic_doc"] == str(tmp_path / expected_suffix)


def test_null_body_from_the_api_degrades_to_no_parent_epic(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Review-fix #01: `gh` can return `"body": null` (present-but-null),
    and `data.get("body", "")` passes the `None` straight to
    `targets.parse_parent_epic` → `TypeError`. Mirror `create_pr.py`'s
    `or ""` guard: the context degrades to `parent_epic: null` instead
    of crashing."""
    import utils  # type: ignore[import-not-found]

    fake_run, _recorder = _make_fake_run(
        branch="QS_42",
        repo_root=tmp_path,
        labels=["kind:feature", "target:factory", "scale:task"],
        body=None,  # type: ignore[arg-type]  # deliberate: JSON null
    )
    monkeypatch.setattr(utils, "run", fake_run)

    _run_main(monkeypatch, [])
    ctx = json.loads(capsys.readouterr().out)

    assert ctx["parent_epic"] is None
    assert ctx["lane"] == "feature-factory"


def test_epic_lane_derivation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An epic-shaped declaration derives ``epic-<target>`` with no kind."""
    import utils  # type: ignore[import-not-found]

    fake_run, _recorder = _make_fake_run(
        branch="QS_42",
        repo_root=tmp_path,
        labels=["pinned", "scale:epic", "target:factory"],
    )
    monkeypatch.setattr(utils, "run", fake_run)

    _run_main(monkeypatch, [])
    ctx = json.loads(capsys.readouterr().out)

    assert ctx["lane"] == "epic-factory"
    assert ctx["kind"] == ""
    assert ctx["scale"] == "epic"
    assert ctx["parent_epic"] is None


# ---------------------------------------------------------------------------
# AC2 — the two gh calls overlap
# ---------------------------------------------------------------------------


def test_gh_calls_run_concurrently(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Both ``gh`` calls must be in flight at once.

    Timing-bounded, not deterministic: against serial code the first
    ``gh`` call's ``barrier.wait()`` raises ``BrokenBarrierError`` after
    the 5s timeout (uncaught by ``_issue_title`` or ``build_context``), so
    a RED run costs >=5s wall — that is the timeout, not a hang.

    *If the two calls are ever merged into one request, delete this test —
    do not "fix" it.*
    """
    import utils  # type: ignore[import-not-found]

    barrier = threading.Barrier(2, timeout=5)
    fake_run, recorder = _make_fake_run(branch="QS_42", repo_root=tmp_path, barrier=barrier)
    monkeypatch.setattr(utils, "run", fake_run)

    _run_main(monkeypatch, [])

    assert not barrier.broken
    assert len(_select(recorder, GH_ISSUE)) == 1
    assert len(_select(recorder, GH_PR)) == 1
    # QS-467: on the normal path the fallback is never called.
    assert _select(recorder, GH_ISSUE_FALLBACK) == []


def test_parallel_gh_calls_get_devnull_stdin(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Concurrent ``gh`` children must not share the caller's stdin.

    Serialized, at most one ``gh`` could ever prompt for auth; overlapped,
    two children inheriting the same TTY can prompt at once and garble
    input. Both submissions pass ``subprocess.DEVNULL`` — scoped to this
    call site, so ``utils.run``'s default (inherit) is unchanged for every
    other caller (review fix #01 S2).
    """
    import utils  # type: ignore[import-not-found]

    fake_run, recorder = _make_fake_run(branch="QS_42", repo_root=tmp_path)
    monkeypatch.setattr(utils, "run", fake_run)

    _run_main(monkeypatch, [])

    gh_calls = _select(recorder, GH_ISSUE) + _select(recorder, GH_PR)
    assert len(gh_calls) == 2
    assert [call.stdin for call in gh_calls] == [subprocess.DEVNULL] * 2
    # The local git work is not concurrent with itself; leave it alone.
    assert all(call.stdin is None for call in _select(recorder, GIT_BRANCH))


# ---------------------------------------------------------------------------
# AC3 — guard combinations
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "branch", "want_issue", "want_issue_cmd", "want_pr_head", "want_branch_calls"),
    [
        pytest.param([], "QS_42", 42, "42", "QS_42", 1, id="issue-and-branch"),
        pytest.param([], "main", None, None, "main", 1, id="branch-only"),
        pytest.param([], "", None, None, None, 2, id="detached-head"),
        pytest.param(["--issue", "42"], "", 42, "42", None, 1, id="override-detached"),
        pytest.param(["--issue", "42"], "QS_99", 42, "42", "QS_99", 1, id="override-other-branch"),
        pytest.param([], "QS_0", 0, None, "QS_0", 1, id="issue-zero-branch"),
    ],
)
def test_guard_combinations(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    branch: str,
    want_issue: int | None,
    want_issue_cmd: str | None,
    want_pr_head: str | None,
    want_branch_calls: int,
) -> None:
    """Each guard combination issues exactly the ``gh`` calls it should.

    The detached-HEAD row records **two** ``git branch --show-current``:
    ``get_issue_from_branch("")`` re-invokes ``get_current_branch()``. The
    override rows record one — the override short-circuits. The
    ``override-other-branch`` row is the leak check: the ``--issue``
    override must not reach the PR lookup.

    The sixth row pins the ``issue == 0`` semantics (review fix #01 N1):
    ``QS_0`` reports ``"issue": 0`` faithfully but is **not** a usable
    issue number, so no ``gh issue view`` and no story lookup happen. The
    source story said "do not add a sixth row"; N1 supersedes that.
    """
    import utils  # type: ignore[import-not-found]

    fake_run, recorder = _make_fake_run(branch=branch, repo_root=tmp_path)
    monkeypatch.setattr(utils, "run", fake_run)

    _run_main(monkeypatch, argv)
    ctx = json.loads(capsys.readouterr().out)

    assert ctx["issue"] == want_issue

    issue_calls = _select(recorder, GH_ISSUE)
    if want_issue_cmd is None:
        assert issue_calls == []
        assert ctx["title"] == ""
        # QS-467: with no issue, nothing is blocked and nothing is unknown.
        assert ctx["open_blockers"] == []
        assert ctx["links_state"] == ""
        assert ctx["parent"] is None
    else:
        assert len(issue_calls) == 1
        assert f"number={want_issue_cmd}" in issue_calls[0].cmd
        assert ctx["title"] == "Fake title"

    pr_calls = _select(recorder, GH_PR)
    if want_pr_head is None:
        assert pr_calls == []
        assert ctx["pr_number"] is None
        assert ctx["pr_url"] == ""
    else:
        assert len(pr_calls) == 1
        pr_cmd = pr_calls[0].cmd
        assert pr_cmd[pr_cmd.index("--head") + 1] == want_pr_head
        assert ctx["pr_number"] == 7

    assert len(_select(recorder, GIT_BRANCH)) == want_branch_calls


@pytest.mark.parametrize("raw", ["0", "-1"], ids=["zero", "negative"])
def test_non_positive_issue_override_is_rejected(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, raw: str
) -> None:
    """``--issue 0`` / ``--issue -1`` fail at the argparse boundary.

    Previously ``issue_override or ...`` silently discarded ``0`` and fell
    back to the branch-derived issue, while ``-1`` was truthy enough to
    issue ``gh issue view -1`` and degrade to an empty title with exit 0.
    Both now exit 2 instead of producing a useless context
    (review fix #01 N1).
    """
    import context  # type: ignore[import-not-found]
    import utils  # type: ignore[import-not-found]

    fake_run, recorder = _make_fake_run(branch="QS_42", repo_root=tmp_path)
    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["context.py", "--issue", raw])

    with pytest.raises(SystemExit) as exc:
        context.main()

    assert exc.value.code == 2
    assert recorder == []


# ---------------------------------------------------------------------------
# AC4 — failure paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("gh_rc", "raise_on"),
    [
        # QS-467: a failing GraphQL read falls back to `gh issue view`, so
        # "the title degrades" now needs both calls to fail.
        pytest.param({"issue": 1, "fallback": 1}, (), id="title-fails"),
        pytest.param({"pr": 1}, (), id="pr-fails"),
        pytest.param({"issue": 1, "fallback": 1, "pr": 1}, (), id="both-fail"),
        pytest.param(None, ("issue",), id="title-raises"),
        pytest.param({"issue": 1}, ("fallback",), id="fallback-raises"),
    ],
)
def test_gh_failure_paths(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    gh_rc: dict[str, int] | None,
    raise_on: Sequence[RaiseTarget],
) -> None:
    """A failing ``gh`` degrades its own field; a raising one still issues both calls.

    ``run_gh`` passes ``check=False`` and ``_issue_title`` only inspects
    ``returncode``, so a non-zero exit never raises — exit stays 0 and the
    affected field degrades. The raising case is the only construction
    that pins behavioural delta 1 (both calls always execute): the
    ``returncode=1`` cases cannot, because serial code records both
    commands too.
    """
    import context  # type: ignore[import-not-found]
    import utils  # type: ignore[import-not-found]

    fake_run, recorder = _make_fake_run(
        branch="QS_42", repo_root=tmp_path, gh_rc=gh_rc, raise_on=raise_on
    )
    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["context.py"])

    if raise_on:
        boom = GH_FALLBACK_BOOM if "fallback" in raise_on else GH_ISSUE_BOOM
        with pytest.raises(RuntimeError, match=boom):
            context.main()
        assert len(_select(recorder, GH_PR)) == 1
        return

    _run_main(monkeypatch, [])
    ctx = json.loads(capsys.readouterr().out)

    codes = gh_rc or {}
    assert ctx["title"] == ("" if codes.get("issue") else "Fake title")
    if codes.get("issue"):
        # QS-467: both reads failed — the links are unknown, never "not blocked".
        assert ctx["open_blockers"] is None
        assert ctx["parent"] is None
        assert ctx["parent_story"] == ""
        assert ctx["links_state"] == "unknown"
    if codes.get("pr"):
        assert ctx["pr_number"] is None
        assert ctx["pr_url"] == ""
    else:
        assert ctx["pr_number"] == 7
        assert ctx["pr_url"] == PR_URL


def test_both_gh_calls_raising_surfaces_both(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """When both ``gh`` calls raise, neither exception is silently discarded.

    ``concurrent.futures`` never logs an unretrieved future exception, so
    without draining both futures the PR failure would vanish without a
    trace. The title error propagates (deterministic ordering) carrying
    the sibling failure as a note (review fix #01 S1).
    """
    import context  # type: ignore[import-not-found]
    import utils  # type: ignore[import-not-found]

    fake_run, recorder = _make_fake_run(
        branch="QS_42", repo_root=tmp_path, raise_on=("issue", "pr")
    )
    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["context.py"])

    with pytest.raises(RuntimeError, match=GH_ISSUE_BOOM) as exc:
        context.main()

    assert len(_select(recorder, GH_ISSUE)) == 1
    assert len(_select(recorder, GH_PR)) == 1
    assert any(GH_PR_BOOM in note for note in _notes(exc.value))


def test_local_git_failure_surfaces_sibling_gh_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A failing local git lookup propagates without swallowing the ``gh`` error.

    Reproduces the real shape: ``git branch --show-current`` succeeds while
    ``git rev-parse --show-toplevel`` fails (rc=128 from inside a ``.git/``
    directory, or the ``git worktree remove`` window), so ``get_repo_root()``
    raises inside the pool block *after* both futures were submitted. The
    git error is what surfaces; the concurrent ``gh`` failure rides along
    as a note instead of disappearing (review fix #01 S1).
    """
    import context  # type: ignore[import-not-found]
    import utils  # type: ignore[import-not-found]

    fake_run, recorder = _make_fake_run(
        branch="QS_42", repo_root=tmp_path, raise_on=("pr",), git_root_fails=True
    )
    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["context.py"])

    with pytest.raises(subprocess.CalledProcessError) as exc:
        context.main()

    assert exc.value.returncode == 128
    assert any(GH_PR_BOOM in note for note in _notes(exc.value))
    # Both futures were in flight when the local work blew up.
    assert len(_select(recorder, GH_ISSUE)) == 1
    assert len(_select(recorder, GH_PR)) == 1


def test_base_exception_in_worker_still_drains_sibling(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A ``BaseException`` from a worker must not skip the drain.

    ``ThreadPoolExecutor`` catches ``BaseException`` in its work item and
    hands it to the future, so ``future.result()`` can re-raise one. Under
    an ``except Exception`` drain that escape route bypasses the sibling
    retrieval and silently discards the other failure — the S1 hole,
    reopened on a narrow path (review fix #02 R1).
    """
    import context  # type: ignore[import-not-found]
    import utils  # type: ignore[import-not-found]

    fake_run, recorder = _make_fake_run(
        branch="QS_42", repo_root=tmp_path, raise_on=("issue", "pr"), raise_cls=_Interrupt
    )
    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["context.py"])

    with pytest.raises(_Interrupt, match=GH_ISSUE_BOOM) as exc:
        context.main()

    assert len(_select(recorder, GH_PR)) == 1
    assert any(GH_PR_BOOM in note for note in _notes(exc.value))


def test_pr_only_failure_propagates_without_a_note(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A PR-only hard failure raises — the other half of the AC5 ordering.

    No case reached the ``raise pr_exc`` leg: the parametrized rows never
    raise from the PR side alone, the one ``raise_on=("pr",)`` case also
    fails the local git work, and the both-raise case surfaces the title
    error first. Deleting that leg would silently swallow a PR-side
    exception and print a context with ``pr_number: null`` at exit 0 — on a
    normal, non-interrupt path. `--cov` never measures `scripts/qs`, so the
    gate cannot catch it; only this case can (review fix #03 D).
    """
    import context  # type: ignore[import-not-found]
    import utils  # type: ignore[import-not-found]

    fake_run, recorder = _make_fake_run(branch="QS_42", repo_root=tmp_path, raise_on=("pr",))
    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["context.py"])

    with pytest.raises(RuntimeError, match=GH_PR_BOOM) as exc:
        context.main()

    # The title call succeeded, so there is no sibling failure to note.
    assert _notes(exc.value) == []
    assert len(_select(recorder, GH_ISSUE)) == 1


@pytest.mark.parametrize("worker_failed", [False, True], ids=["worker-ok", "worker-failed"])
def test_caller_side_interrupt_is_not_settled_as_a_worker_outcome(worker_failed: bool) -> None:
    """An interrupt hitting *our* ``result()`` wait is not the worker's outcome.

    ``except BaseException`` alone cannot tell "the worker failed" from "the
    wait we are sitting in was interrupted". Conflating them swallowed the
    interrupt, discarded the worker's real failure, and mislabelled the
    interrupt as ``concurrent gh call also failed: ...``. ``_settle`` must
    re-raise instead of settling, which also makes the bogus note
    unreachable — ``_note_sibling`` is only ever called on a *settled*
    outcome (review fix #03 A).

    This drives ``_settle`` directly rather than ``main()``, against the
    module's convention, on purpose: the end-to-end alternative is patching
    ``Future.result`` process-wide, which reaches far beyond the code under
    test — the same unsoundness that made the deleted N2 tests pass against
    broken code. A ``Future`` subclass touches nothing global. The
    worker-origin half stays end-to-end in
    :func:`test_base_exception_in_worker_still_drains_sibling`.
    """
    import context  # type: ignore[import-not-found]

    class _InterruptedWait(context.Future):  # type: ignore[misc, name-defined]
        """A future whose ``result()`` wait is interrupted at the caller."""

        def result(self, timeout: float | None = None) -> object:
            raise _Interrupt("interrupted while waiting")

    future = _InterruptedWait()
    worker_error = RuntimeError("worker's real failure")
    if worker_failed:
        future.set_exception(worker_error)
    else:
        future.set_result("worker value")

    # The interrupt propagates rather than being recorded as an outcome.
    with pytest.raises(_Interrupt, match="interrupted while waiting"):
        context._settle(future, "default")

    # And the worker's own exception was never substituted for it.
    assert future.exception(timeout=0) is (worker_error if worker_failed else None)


# ---------------------------------------------------------------------------
# QS-467 — the native links (AC-12) and the fallback on their text copy (AC-13)
# ---------------------------------------------------------------------------

LINK_KEYS = ["parent", "parent_story", "open_blockers", "links_state"]


def _context(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, **fake_kwargs: object) -> tuple[dict, list[_Call]]:
    import context  # type: ignore[import-not-found]
    import utils  # type: ignore[import-not-found]

    fake_run, recorder = _make_fake_run(branch="QS_42", repo_root=tmp_path, **fake_kwargs)  # type: ignore[arg-type]
    monkeypatch.setattr(utils, "run", fake_run)
    return context.build_context(), recorder


def test_native_links_are_emitted(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    stories = tmp_path / "docs" / "stories"
    stories.mkdir(parents=True)
    (stories / "QS-467.story.md").write_text("# parent\n")

    ctx, recorder = _context(
        monkeypatch, tmp_path, parent=467, blockers=[(471, "OPEN")],
        body="brief\n\n" + _links_block("- Born from: #467", "- Blocked by: #471"),
    )

    keys = list(ctx)
    assert keys[keys.index("parent_epic_doc") + 1 :] == LINK_KEYS
    assert ctx["parent"] == 467
    assert ctx["parent_story"] == str(stories / "QS-467.story.md")
    assert ctx["open_blockers"] == [471]
    assert ctx["links_state"] == "github"
    assert len(_select(recorder, GH_ISSUE)) == 1
    # context.py never writes.
    assert [c for c in recorder if c.cmd[:2] == ["gh", "api"] and c.cmd[2] != "graphql"] == []


def test_parent_without_story_gives_empty_parent_story(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ctx, _recorder = _context(monkeypatch, tmp_path, parent=467, body=_links_block("- Born from: #467"))

    assert ctx["parent"] == 467
    assert ctx["parent_story"] == ""
    assert ctx["open_blockers"] == []


def test_open_blockers_are_sorted_and_closed_ones_dropped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ctx, _recorder = _context(
        monkeypatch, tmp_path, blockers=[(9, "OPEN"), (5, "CLOSED"), (3, "OPEN")],
        body=_links_block("- Blocked by: #3, #5, #9"),
    )

    assert ctx["open_blockers"] == [3, 9]
    assert ctx["links_state"] == "github"


def test_issue_without_links(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ctx, _recorder = _context(monkeypatch, tmp_path)

    assert [ctx[key] for key in LINK_KEYS] == [None, "", [], "github"]


@pytest.mark.parametrize(
    ("parent", "blockers", "body", "state"),
    [
        pytest.param(467, [(471, "CLOSED")], _links_block("- Born from: #467", "- Blocked by: #471"), "github",
                     id="in-line"),
        pytest.param(None, [], "no links, no block", "github", id="no-link-no-block"),
        pytest.param(467, [], "the block is missing", "github-text-stale", id="block-missing"),
        pytest.param(467, [(471, "OPEN")], _links_block("- Born from: #467"), "github-text-stale",
                     id="block-different"),
        pytest.param(None, [], f"{START}\n- Born from: #467\n", "github-text-stale", id="block-broken"),
    ],
)
def test_links_state_reports_a_text_copy_out_of_line(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, parent: int | None, blockers: list[tuple[int, str]],
    body: str, state: str,
) -> None:
    ctx, recorder = _context(monkeypatch, tmp_path, parent=parent, blockers=blockers, body=body)

    assert ctx["links_state"] == state
    # The native links are what is reported, whatever the text says.
    assert ctx["parent"] == parent
    # Nothing is repaired here: `context.py` only reads.
    assert [c for c in recorder if c.cmd[:2] == ["gh", "api"] and c.cmd[2] != "graphql"] == []


@pytest.mark.parametrize(
    ("gh_rc", "answer"),
    [
        pytest.param({"issue": 1}, None, id="non-zero-exit"),
        pytest.param(None, "not json", id="unparseable"),
        pytest.param(None, json.dumps({"errors": [{"message": "no such field"}]}), id="graphql-errors"),
    ],
)
def test_unreadable_links_fall_back_to_issue_view(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    gh_rc: dict[str, int] | None,
    answer: str | None,
) -> None:
    """D10: one recent GitHub field changing must not empty every session's lane."""
    import utils  # type: ignore[import-not-found]

    fake_run, recorder = _make_fake_run(
        branch="QS_42", repo_root=tmp_path, title="Real title", body="Real body",
        labels=["kind:feature", "target:factory", "scale:task"], gh_rc=gh_rc, graphql_answer=answer,
    )
    monkeypatch.setattr(utils, "run", fake_run)

    _run_main(monkeypatch, [])
    ctx = json.loads(capsys.readouterr().out)

    assert ctx["title"] == "Real title"
    assert ctx["labels"] == ["kind:feature", "target:factory", "scale:task"]
    assert ctx["lane"] == "feature-factory"
    assert len(_select_fallback(recorder)) == 1
    assert [c.stdin for c in _select_fallback(recorder)] == [subprocess.DEVNULL]
    assert ctx["links_state"] == "text"


def test_fallback_follows_the_text_copy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    stories = tmp_path / "docs" / "stories"
    stories.mkdir(parents=True)
    (stories / "QS-467.story.md").write_text("# parent\n")

    ctx, recorder = _context(
        monkeypatch, tmp_path, gh_rc={"issue": 1},
        body="brief\n\n" + _links_block("- Born from: #467", "- Blocked by: #9, #3, #5"),
        blocker_states={9: "OPEN", 3: "OPEN", 5: "CLOSED"},
    )

    assert ctx["parent"] == 467
    assert ctx["parent_story"] == str(stories / "QS-467.story.md")
    assert ctx["open_blockers"] == [3, 9]
    assert ctx["links_state"] == "text"
    states = _select_state(recorder)
    assert sorted(int(c.cmd[3]) for c in states) == [3, 5, 9]
    assert [c.stdin for c in _select_fallback(recorder) + states] == [subprocess.DEVNULL] * 4


def test_fallback_lists_a_blocker_of_unknown_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ctx, _recorder = _context(
        monkeypatch, tmp_path, gh_rc={"issue": 1},
        body=_links_block("- Blocked by: #8, #4, #6, #4"),
        blocker_states={8: None, 4: "WEIRD", 6: "CLOSED"},
    )

    assert ctx["open_blockers"] == [4, 8]
    assert ctx["links_state"] == "text"


def test_fallback_without_a_block_reports_no_known_link(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ctx, recorder = _context(monkeypatch, tmp_path, gh_rc={"issue": 1}, body="no block here")

    assert [ctx[key] for key in LINK_KEYS] == [None, "", [], "text"]
    assert _select_state(recorder) == []


def test_fallback_with_a_broken_block_reports_unknown(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ctx, recorder = _context(
        monkeypatch, tmp_path, gh_rc={"issue": 1}, body=f"{START}\n- Blocked by: #3\n", blocker_states={3: "OPEN"},
    )

    assert [ctx[key] for key in LINK_KEYS] == [None, "", None, "unknown"]
    assert ctx["title"] == "Fake title"
    assert _select_state(recorder) == []


def test_a_blocker_in_another_repository_does_not_block(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Review round 1 F-009: only this repository's issues are links of the pipeline."""
    ctx, _recorder = _context(
        monkeypatch, tmp_path, blockers=[(12345, "OPEN", "home-assistant/core"), (3, "OPEN")],
        body=_links_block("- Blocked by: #3"),
    )

    assert ctx["open_blockers"] == [3]
    assert ctx["links_state"] == "github"


def test_fallback_lists_a_blocker_whose_state_answer_is_unusable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Review round 2 F-029: unusable JSON is a doubt, and a doubt keeps the blocker."""
    ctx, _recorder = _context(
        monkeypatch, tmp_path, gh_rc={"issue": 1}, body=_links_block("- Blocked by: #4, #6"),
        blocker_states={4: "NOT-JSON", 6: "CLOSED"},
    )

    assert ctx["open_blockers"] == [4]


def test_fallback_state_call_that_raises_propagates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Review round 2 F-029: like every subprocess exception, it is not swallowed."""
    import context  # type: ignore[import-not-found]
    import utils  # type: ignore[import-not-found]

    fake_run, _recorder = _make_fake_run(
        branch="QS_42", repo_root=tmp_path, gh_rc={"issue": 1}, body=_links_block("- Blocked by: #4"),
        raise_on=("state",),
    )
    monkeypatch.setattr(utils, "run", fake_run)
    with pytest.raises(RuntimeError, match=GH_STATE_BOOM):
        context.build_context()


def _answer_with_a_link_from_the_text_copy(body: str, *, parent_error: bool) -> str:
    repo = {"nameWithOwner": REPO}
    nodes = [{"number": 3, "title": "Blocker 3", "state": "OPEN", "stateReason": None, "closedAt": None, "repository": repo}]
    errors = []
    if parent_error:
        errors.append({"type": "INTERNAL", "path": ["repository", "issue", "parent"], "message": "x"})
    else:
        nodes.append(None)
        errors.append({"type": "INTERNAL", "path": ["repository", "issue", "blockedBy", "nodes", 1], "message": "x"})
    node = {
        "number": 42, "title": "Fake title", "body": body, "repository": repo, "labels": {"nodes": []},
        "parent": None, "blockedBy": {"nodes": nodes},
    }
    return json.dumps({"data": {"repository": {"issue": node}}, "errors": errors})


@pytest.mark.parametrize(
    ("parent_error", "body", "parent", "open_blockers"),
    [
        pytest.param(True, _links_block("- Born from: #467", "- Blocked by: #3"), 467, [3], id="parent-from-copy"),
        pytest.param(False, _links_block("- Blocked by: #3, #12"), None, [3, 12], id="blocker-from-copy"),
    ],
)
def test_a_link_from_the_text_copy_reports_text_and_counts_as_open(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, parent_error: bool, body: str, parent: int | None,
    open_blockers: list[int],
) -> None:
    """Review round 4 F-039 / F-041: a blocker of unknown state is open, and
    a link GitHub did not confirm makes links_state "text"."""
    ctx, _recorder = _context(
        monkeypatch, tmp_path, graphql_answer=_answer_with_a_link_from_the_text_copy(body, parent_error=parent_error)
    )

    assert ctx["parent"] == parent
    assert ctx["open_blockers"] == open_blockers
    assert ctx["links_state"] == "text"
