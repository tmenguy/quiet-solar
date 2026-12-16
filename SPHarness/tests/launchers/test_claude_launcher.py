"""Tests for ``SPHarness/scripts/launchers/claude.py`` ``build_payload``.

The phase pin, the CLI floor warning, and (QS-466) the launch of the next
phase's session and its record. No test starts a real session: the
launch tests fake ``subprocess.run``, and the conftest points the record
under a temporary directory.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

from SPHarness.tests._sample import Sample, make_sample


def test_build_payload_resolves_bare_and_slash_phase_to_the_same_agent() -> None:
    """Both forms of ``next_cmd`` give ``sph-create-plan``; the manual command names it."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    bare = claude_launcher.build_payload("/tmp/work", 42, "Fix bug", next_cmd="create-plan")
    slash = claude_launcher.build_payload("/tmp/work", 42, "Fix bug", next_cmd="/create-plan")
    assert bare["agent"] == slash["agent"] == "sph-create-plan"
    assert "--agent sph-create-plan" in bare["message"]
    # The slash form is turned into the phase name once (first prompt, title).
    assert bare["message"] == slash["message"]
    assert "'Start the create-plan phase.'" in slash["message"]


def test_build_payload_unknown_phase_raises() -> None:
    """Unknown phase propagates as ValueError (no silent fallback)."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    with pytest.raises(ValueError):
        claude_launcher.build_payload(
            "/tmp/work",
            42,
            "Fix bug",
            next_cmd="bogus",
        )


def test_is_worktree_semantics_are_not_containment(
    sample: Sample, sample_worktree: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """S4: ``utils.is_worktree`` means "not the main checkout" — nothing more.

    Documented rather than fixed: the launcher is its only caller, and the
    containment property the pin needs is supplied by guard 2's
    ``.git``-is-a-file check. Anything that reads the name as "is inside a
    worktree of this repo" is reading a claim the function never made.
    """
    import utils  # type: ignore[import-not-found]

    for checkout in (sample.main, sample_worktree):
        monkeypatch.chdir(checkout)
        assert utils.is_worktree(sample_worktree) is True
        assert utils.is_worktree(tmp_path) is True
        assert utils.is_worktree(str(sample.main)) is False


def test_session_title() -> None:
    """QS-466 C2: ``<prefix>_<N> <phase word> <short name>``."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    assert (
        claude_launcher.session_title(466, "/create-plan", "launch agents auto")
        == "SMP_466 sph-plan launch agents auto"
    )
    assert claude_launcher.session_title(7, "diagnose-task", "x") == "SMP_7 sph-diag x"
    assert claude_launcher.session_title(7, "implement-setup-task", "x") == "SMP_7 sph-implem x"


def test_launch_argv_has_no_model_and_no_permission_flag() -> None:
    """QS-466 C1: the exact argv; no ``--model``, ``--permission-mode`` or skip flag."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    argv = claude_launcher.launch_argv("sph-implement-task", "SMP_1 sph-implem a b", "/implement-task")
    assert argv == [
        "claude",
        "--bg",
        "--agent",
        "sph-implement-task",
        "-n",
        "SMP_1 sph-implem a b",
        "--remote-control",
        "SMP_1 sph-implem a b",
        "Start the implement-task phase.",
    ]


def test_manual_command_quotes_every_part() -> None:
    import shlex

    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    argv = claude_launcher.launch_argv("sph-test agent's-name", "SMP_1 sph-plan it's", "create-plan")
    line = claude_launcher.manual_command("/tmp/a dir", argv)
    assert line.startswith("cd '/tmp/a dir' && claude --bg")
    assert shlex.split(line) == ["cd", "/tmp/a dir", "&&", *argv]


# --------------------------------------------------------------------------- #
# build_payload-level rejection of invalid next_cmd values — review-fix #02
# NTH10. Each input below should raise ``ValueError`` (or a subclass) so
# the launcher contract stays end-to-end strict.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "bad_next_cmd",
    ["", "/", "//create-plan", "unknown", "/nope"],
)
def test_claude_build_payload_rejects_invalid_next_cmd(bad_next_cmd: str) -> None:
    """``build_payload`` raises for invalid next_cmd at the public boundary.

    ``""`` is included for parity with the CLI-layer check
    (review-fix #03 NTH1): a direct caller importing ``build_payload``
    must hit the same contract as a user passing ``--next-cmd ""``.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    with pytest.raises(ValueError):
        claude_launcher.build_payload(
            "/tmp/work",
            1,
            "Title",
            next_cmd=bad_next_cmd,
        )


# --------------------------------------------------------------------------- #
# QS-311 AC2 — the per-worktree GUI phase pin.
#
# ``build_payload`` writes ``{"agent": "sph-<phase>"}`` into
# ``<work_dir>/.claude/settings.local.json`` so a Claude Code **GUI**
# session opened on the worktree boots as the phase orchestrator (the GUI
# has no ``--agent`` flag). The write is guarded, in this order:
#
#   1. the phase agent file exists at
#      ``<work_dir>/.claude/agents/<agent>.md``  (pure filesystem check —
#      short-circuits before any subprocess)
#   2. ``work_dir`` is a **linked git worktree**: its ``.git`` must be a
#      *file* (``gitdir: …``), and it must not be the main checkout
#
# **Isolation invariant** (AC4): each guard *independently* rejects the
# throwaway paths the tests above pass (``/tmp/work``, ``/tmp/wt``), so no
# existing test writes into a real directory. Review-fix #01 S4: this was
# only true of guard 1 while guard 2 was a bare ``utils.is_worktree``
# call, which means "is not the main checkout" and therefore accepts any
# throwaway path. The ``.git``-is-a-file containment check restores the
# independence, and it is pinned by ``test_no_write_for_non_worktree_path``
# plus ``test_second_clone_is_not_pinned``.
# --------------------------------------------------------------------------- #


SETTINGS_REL = Path(".claude") / "settings.local.json"


@pytest.fixture
def in_sample(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Sample:
    """The test runs in a sample's main checkout, as the launcher does in its project (QS-557 D8).

    Guard 2's ``utils.is_worktree`` finds the main checkout from the process's
    working directory: outside any repository it answers ``False`` whatever the
    work directory, so a test there would not see guard 2's ``.git``-is-a-file
    check. The work directory stays the ``_fake_worktree`` stub, outside the sample.
    """
    sample = make_sample(tmp_path_factory.mktemp("sample"), monkeypatch)
    monkeypatch.chdir(sample.main)
    return sample


def _fake_worktree(tmp_path: Path, agent: str = "sph-create-plan") -> Path:
    """Return ``tmp_path`` prepared as a linked worktree holding ``<agent>.md``.

    A *linked* git worktree's ``.git`` is a FILE containing a ``gitdir:``
    pointer (the main checkout's — and any second clone's — is a
    directory). Guard 2 checks exactly that, so the stub has to carry it
    (review-fix #01 S4).
    """
    agents_dir = tmp_path / ".claude" / "agents"
    agents_dir.mkdir(parents=True, exist_ok=True)
    (agents_dir / f"{agent}.md").write_text("# stub agent body\n")
    (tmp_path / ".git").write_text(f"gitdir: {tmp_path}/../.git/worktrees/stub\n")
    return tmp_path


def _tmp_siblings(work_dir: Path) -> list[Path]:
    """Return any surviving atomic-write temp siblings of the settings file."""
    return sorted((work_dir / ".claude").glob("settings.local.json.*.tmp"))


def _settings(work_dir: Path) -> dict:
    return json.loads((work_dir / SETTINGS_REL).read_text(encoding="utf-8"))


@pytest.mark.usefixtures("in_sample")
def test_writes_agent_key_into_new_settings_file(tmp_path: Path) -> None:
    """No settings file yet → one is created carrying just the ``agent`` key."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["agent"] == "sph-create-plan"
    assert _settings(work_dir) == {"agent": "sph-create-plan", "effortLevel": "high"}
    # The atomic-write temp sibling must not survive the call. The name
    # carries the writer's PID (review-fix #01 N5), so glob for it.
    assert _tmp_siblings(work_dir) == []


@pytest.mark.usefixtures("in_sample")
def test_merges_and_preserves_existing_keys(tmp_path: Path) -> None:
    """Every other top-level key in the user's local settings survives."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    (work_dir / SETTINGS_REL).write_text(
        json.dumps({"permissions": {"allow": ["Bash(git status)"]}, "model": "opus"}),
        encoding="utf-8",
    )

    claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert _settings(work_dir) == {
        "permissions": {"allow": ["Bash(git status)"]},
        "model": "opus",
        "agent": "sph-create-plan",
        "effortLevel": "high",
    }


@pytest.mark.usefixtures("in_sample")
def test_replaces_pre_existing_agent_value(tmp_path: Path) -> None:
    """A stale pin from the previous phase is replaced, not merged."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    (work_dir / SETTINGS_REL).write_text(
        json.dumps({"agent": "sph-implement-task"}),
        encoding="utf-8",
    )

    claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert _settings(work_dir) == {"agent": "sph-create-plan", "effortLevel": "high"}


def test_skips_when_destination_is_main_checkout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard 2: the main checkout is never pinned (``--no-worktree``, release)."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    # Patch the name imported INTO the launcher module, not utils'.
    monkeypatch.setattr(claude_launcher, "is_worktree", lambda _work_dir: False)

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["agent"] == "sph-create-plan"
    assert not (work_dir / SETTINGS_REL).exists()


def test_skips_when_agent_file_absent(tmp_path: Path) -> None:
    """Guard 1: no ``<agent>.md`` in the destination → nothing is written.

    A pin naming an agent that doesn't exist there would fall back to the
    default agent *silently* (finding F3) and the GUI shows no agent name
    (F6) — worse than no pin at all.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    payload = claude_launcher.build_payload(
        str(tmp_path),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["agent"] == "sph-create-plan"
    assert not (tmp_path / SETTINGS_REL).exists()


def test_skips_without_invoking_git_when_agent_file_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guard ORDER: the cheap filesystem check runs before any subprocess.

    ``git`` is made to raise ``AssertionError`` — deliberately *not* one of
    the exceptions ``utils.is_worktree`` swallows — so a reversed guard
    order surfaces as a failure here instead of silently depending on git
    succeeding in the pytest CWD.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    import utils  # type: ignore[import-not-found]

    def _no_git(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("git must not be invoked when the agent file is absent")

    monkeypatch.setattr(utils, "run_git", _no_git)

    payload = claude_launcher.build_payload(
        str(tmp_path),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["agent"] == "sph-create-plan"
    assert not (tmp_path / SETTINGS_REL).exists()


# --------------------------------------------------------------------------- #
# Review fix plan #03 B1 — a settings file we cannot parse is LEFT ALONE.
#
# Rounds 1 and 2 rebuilt it and kept a `.bak`. Three must-fix findings in a
# row came out of that safety net (a mode leak, a recoverability claim that
# could be false, and a read-only target producing an EMPTY backup while the
# original was discarded). Option B removes the destructive path outright:
# warn, write nothing, report `phase_agent_pinned: False`. The only cost is
# an unpinned GUI session on a worktree whose settings file is corrupt —
# `--agent` already covers that, and it is strictly better than destroying
# the user's `permissions.allow` list.
#
# Parametrized over every shape that reaches the "not a JSON object"
# conclusion, including the ones that motivated the deleted machinery.
# --------------------------------------------------------------------------- #


@pytest.mark.usefixtures("in_sample")
@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("corrupt", "{not json at all"),
        ("truncated_with_token", '{"env": {"TOKEN": "s3cr"}, '),
        ("non_object_list", "[1, 2]"),
        ("non_object_string", '"x"'),
        ("null", "null"),
        ("empty", ""),
        ("nul_bytes", "\x00\x00\x00"),
    ],
)
def test_unparseable_settings_are_left_untouched_and_pin_skipped(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    body: str,
) -> None:
    """Every unusable body: bytes preserved, warning, no pin, no `.bak`."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    target = work_dir / SETTINGS_REL
    target.write_text(body, encoding="utf-8")
    before = target.read_bytes()

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is False, name
    assert target.read_bytes() == before, f"{name}: the user's bytes changed"
    assert "warning:" in capsys.readouterr().err, name
    assert not list((work_dir / ".claude").glob("*.bak")), (
        f"{name}: a .bak was created — Option B removed the backup path, and "
        f"a backup implies a rebuild that no longer happens"
    )


@pytest.mark.usefixtures("in_sample")
def test_bom_prefixed_settings_are_parsed_and_merged(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """D1: a UTF-8 BOM is not corruption — parse it and merge normally.

    A BOM'd `settings.local.json` is perfectly valid JSON to most editors,
    and several write one by default on Windows. Decoding as plain
    ``utf-8`` leaves the BOM in the string, ``json.loads`` rejects it, and
    under the review-fix #03 refusal that means the worktree is skipped
    **permanently** — every future handoff re-reads the same file and
    re-refuses. ``utf-8-sig`` strips a leading BOM and is a no-op without
    one, so it is the correct codec for both.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    (work_dir / SETTINGS_REL).write_text(
        '\ufeff{"model": "opus"}',
        encoding="utf-8",
    )

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is True
    assert _settings(work_dir) == {
        "model": "opus",
        "agent": "sph-create-plan",
        "effortLevel": "high",
    }
    assert "warning:" not in capsys.readouterr().err


@pytest.mark.usefixtures("in_sample")
def test_corrupt_json_is_left_untouched_and_pin_skipped(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AC2's named case: unparseable JSON. Named for the acceptance auditor."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    (work_dir / SETTINGS_REL).write_text("{not json at all", encoding="utf-8")

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is False
    assert (work_dir / SETTINGS_REL).read_text(encoding="utf-8") == ("{not json at all")
    assert "warning:" in capsys.readouterr().err


@pytest.mark.usefixtures("in_sample")
def test_non_object_json_is_left_untouched_and_pin_skipped(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AC2's named case: valid JSON of the wrong shape.

    Without this branch the shallow merge would raise ``TypeError`` /
    ``AttributeError`` *outside* the read/parse guard.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    (work_dir / SETTINGS_REL).write_text("[1, 2]", encoding="utf-8")

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is False
    assert (work_dir / SETTINGS_REL).read_text(encoding="utf-8") == "[1, 2]"
    assert "warning:" in capsys.readouterr().err


@pytest.mark.usefixtures("in_sample")
def test_null_json_is_left_untouched_and_pin_skipped(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """AC2's named case: ``null`` parses, is not an object, and must not write."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    (work_dir / SETTINGS_REL).write_text("null", encoding="utf-8")

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is False
    assert (work_dir / SETTINGS_REL).read_text(encoding="utf-8") == "null"
    assert "warning:" in capsys.readouterr().err


@pytest.mark.usefixtures("in_sample")
def test_warns_on_stderr_not_stdout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Warnings must never touch stdout — it carries the JSON payload.

    ``next_step.py`` prints the payload to stdout and
    ``test_next_step_unit.py`` parses it, so a stray ``print()`` here
    would corrupt a machine-read stream.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    (work_dir / SETTINGS_REL).write_text("{corrupt", encoding="utf-8")

    claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    captured = capsys.readouterr()
    assert captured.out == "", f"unexpected stdout output: {captured.out!r}"
    assert "warning:" in captured.err


@pytest.mark.usefixtures("in_sample")
def test_second_write_is_byte_identical(tmp_path: Path) -> None:
    """Re-pinning the same phase is a no-op change (repeat-safe + stable format)."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )
    first = (work_dir / SETTINGS_REL).read_bytes()
    claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="/create-plan",
    )
    second = (work_dir / SETTINGS_REL).read_bytes()

    assert first == second
    # Pin the on-disk format: 2-space indent + trailing newline.
    assert first.decode("utf-8") == (json.dumps({"agent": "sph-create-plan", "effortLevel": "high"}, indent=2) + "\n")


def test_no_write_for_non_worktree_path(tmp_path: Path) -> None:
    """The isolation invariant: throwaway paths never gain a settings file.

    ``/tmp/work`` is the path this module's tests passed before QS-311.
    Both guards reject it — there is no
    ``.claude/agents/sph-create-plan.md`` there (guard 1) and no ``.git``
    *file* either (guard 2) — which is why AC4 holds with zero edits to
    those tests.

    Review-fix #03 C5: the assertion runs against a ``tmp_path`` stand-in
    rather than the real global ``/tmp/work``. A leftover
    ``/tmp/work/.claude/agents/sph-create-plan.md`` on any machine — this
    module's own earlier runs could not create one, but a developer
    experimenting could — would have satisfied guard 1 and failed the test
    for a reason that has nothing to do with the invariant.

    Review-fix #01 S4: guard 2 used to be a bare ``utils.is_worktree``
    call, which is a *not-the-main-checkout* test and therefore returned
    ``True`` for ``/tmp/work``. The two guards were consequently NOT
    independent; the ``.git``-is-a-file containment check makes them so.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    throwaway = tmp_path / "work"
    throwaway.mkdir()

    claude_launcher.build_payload(
        str(throwaway),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert not (throwaway / SETTINGS_REL).exists()


# --------------------------------------------------------------------------- #
# The pin writer's failure behaviour.
#
# What the writer guarantees, and what each test below holds it to:
#
# * A file it cannot read or cannot parse as a JSON object is **left
#   byte-identical** and the pin is skipped, with a warning naming the file
#   and the remedy. There is no rebuild and no backup.
# * A symlink at the pin file, at ``.claude``, or at the temp sibling is
#   refused outright. Those are the three paths the writer touches, so with
#   all three refused the writes stay inside ``work_dir/.claude``.
# * The result is reported as ``phase_agent_pinned``; every skip path warns
#   on stderr, and none of them can break the handoff.
# * The publish is atomic (temp sibling + ``os.replace``): the temp name
#   carries the PID, its cleanup is suppressed, the target's mode is
#   carried over, and a fresh file is created ``0o600``.
# * A re-read immediately before the publish shrinks the race against a
#   live Claude Code session rewriting the same file.
#
# Written as a statement of the contract rather than a changelog of the
# five review rounds that arrived at it (review-fix #04 D4 / D12) — the
# rounds are recorded in the story. Earlier revisions of this header
# advertised a `.bak` rebuild path that no longer exists, which is the
# first thing a reviewer reads.
# --------------------------------------------------------------------------- #


@pytest.mark.usefixtures("in_sample")
def test_payload_reports_pin_true_on_success(tmp_path: Path) -> None:
    """M3: a successful write is reported as ``phase_agent_pinned: True``."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is True


def test_payload_reports_pin_false_when_skipped(tmp_path: Path) -> None:
    """M3: a skipped write is reported, so the handoff can stop asserting the pin.

    Every GUI handoff block claims the worktree "should now be pinned".
    Before this key the orchestrator had no signal at all — the claim was
    unfalsifiable at the moment it was printed, and *deterministically
    false* for ``setup_task.py --no-worktree`` (which passes the main
    checkout as ``work_dir``).
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    payload = claude_launcher.build_payload(
        str(tmp_path),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is False


def test_warns_on_stderr_when_agent_file_absent(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """M3: the guard-1 skip is observable — it was the one silent path."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    claude_launcher.build_payload(
        str(tmp_path),
        311,
        "Title",
        next_cmd="create-plan",
    )

    captured = capsys.readouterr()
    assert captured.out == "", f"unexpected stdout output: {captured.out!r}"
    assert "warning:" in captured.err
    assert "sph-create-plan" in captured.err


@pytest.mark.usefixtures("in_sample")
def test_read_oserror_does_not_write(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """M1: a file we cannot READ is a file we must not replace.

    ``EACCES`` / ``EINTR`` / a lock / ``EIO`` on a network mount are
    transient conditions; treating them like corrupt JSON would replace a
    still-valid file — and this file carries the user's ``permissions``
    decisions (see ``test_merges_and_preserves_existing_keys``).

    ``read_bytes`` is the patch target because the reader takes bytes and
    decodes separately: ``UnicodeDecodeError`` is a ``ValueError``, not an
    ``OSError``. Both now end in the same place — leave the file alone and
    skip the pin — but only ``OSError`` is the transient case, so the two
    keep distinct warning text. (Review-fix #04 D5: this said "must keep
    routing to the rebuild path"; there is no rebuild path any more.)
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    original = json.dumps({"permissions": {"allow": ["Bash(git status)"]}})
    (work_dir / SETTINGS_REL).write_text(original, encoding="utf-8")

    real_read_bytes = Path.read_bytes

    def _boom(self: Path) -> bytes:
        if self.name == "settings.local.json":
            raise PermissionError(13, "Permission denied")
        return real_read_bytes(self)

    monkeypatch.setattr(Path, "read_bytes", _boom)

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is False
    assert (work_dir / SETTINGS_REL).read_text(encoding="utf-8") == original
    assert "warning:" in capsys.readouterr().err


@pytest.mark.usefixtures("in_sample")
def test_unlink_failure_does_not_break_handoff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S1: the temp unlink is best-effort — ``EACCES`` there is not fatal.

    The unlink sits in a bare ``finally`` outside any ``except``, so an
    ``OSError`` from it used to propagate and break the handoff — the exact
    outcome the "must never break a handoff" contract forbids.
    ``missing_ok=True`` only suppresses ``FileNotFoundError``.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    real_unlink = Path.unlink

    def _boom(self: Path, *args: object, **kwargs: object) -> None:
        if self.name.endswith(".tmp"):
            raise PermissionError(13, "Permission denied")
        real_unlink(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "unlink", _boom)

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is True
    assert _settings(work_dir) == {"agent": "sph-create-plan", "effortLevel": "high"}


@pytest.mark.usefixtures("in_sample")
def test_write_failure_reports_unpinned_and_survives(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """S6: the ``except OSError`` write branch warns, returns, and is reported."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    real_write_text = Path.write_text

    def _boom(self: Path, *args: object, **kwargs: object) -> int:
        if self.name.startswith("settings.local.json"):
            raise OSError(28, "No space left on device")
        return real_write_text(  # type: ignore[return-value]
            self,
            *args,
            **kwargs,  # type: ignore[arg-type]
        )

    monkeypatch.setattr(Path, "write_text", _boom)

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    # The handoff itself survives — the manual command is still built.
    assert payload["phase_agent_pinned"] is False
    assert payload["message"].startswith("Not started.")
    assert not (work_dir / SETTINGS_REL).exists()
    assert "warning:" in capsys.readouterr().err


@pytest.mark.usefixtures("in_sample")
def test_reread_before_replace_preserves_late_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S2: a key that appears after the first read still survives the publish.

    The handoff normally runs from *inside* a live Claude Code session on
    the same worktree, and the app owns this file too. A read-modify-write
    with no re-read loses whatever the app wrote in between. The re-read
    immediately before ``os.replace`` shrinks — it does not close — that
    window; the residual race is documented in ``harness.md``'s Traps.

    The simulation hooks the temp write, which happens between the first
    read and the publish.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    target = work_dir / SETTINGS_REL
    target.write_text(json.dumps({"model": "opus"}), encoding="utf-8")

    real_write_text = Path.write_text
    fired: list[str] = []

    def _late_writer(self: Path, *args: object, **kwargs: object) -> int:
        if self.name.endswith(".tmp") and not fired:
            fired.append(self.name)
            # The live session lands a permission decision right here —
            # after our first read, before the pre-publish re-read.
            real_write_text(
                target,
                json.dumps(
                    {"model": "opus", "permissions": {"allow": ["Bash(ls)"]}},
                ),
                encoding="utf-8",
            )
        return real_write_text(  # type: ignore[return-value]
            self,
            *args,
            **kwargs,  # type: ignore[arg-type]
        )

    monkeypatch.setattr(Path, "write_text", _late_writer)

    claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert fired, "the temp write never happened — the simulation is vacuous"
    assert _settings(work_dir) == {
        "model": "opus",
        "permissions": {"allow": ["Bash(ls)"]},
        "agent": "sph-create-plan",
        "effortLevel": "high",
    }


@pytest.mark.usefixtures("in_sample")
def test_temp_sibling_name_carries_the_pid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N5: a fixed temp name lets two concurrent handoffs clobber each other.

    With a shared name, A's ``os.replace`` can publish over B, or A's
    unlink can remove B's temp so B's ``os.replace`` raises
    ``FileNotFoundError`` and the *earlier* phase wins.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    seen: list[str] = []
    real_write_text = Path.write_text

    def _spy(self: Path, *args: object, **kwargs: object) -> int:
        if self.name.endswith(".tmp"):
            seen.append(self.name)
        return real_write_text(  # type: ignore[return-value]
            self,
            *args,
            **kwargs,  # type: ignore[arg-type]
        )

    monkeypatch.setattr(Path, "write_text", _spy)

    claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert seen, "no temp sibling was written"
    assert all(str(os.getpid()) in name for name in seen), f"temp name must carry the writer's PID; got {seen!r}"


@pytest.mark.usefixtures("in_sample")
def test_file_mode_is_preserved_across_replace(tmp_path: Path) -> None:
    """N6: ``chmod 600`` survives the publish.

    ``Path.write_text`` creates the temp at ``0o666 & ~umask`` and
    ``os.replace`` keeps the *temp's* mode, so without an explicit
    ``shutil.copymode`` a user who tightened the file (it can carry an
    ``env`` block with a token) had it silently republished world-readable.
    Verified rather than assumed (review-fix #04 D5): after C1 the writer
    is back to ``write_text``, so this description is accurate again.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    target = work_dir / SETTINGS_REL
    target.write_text(json.dumps({"model": "opus"}), encoding="utf-8")
    target.chmod(0o600)

    claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert stat.S_IMODE(target.stat().st_mode) == 0o600


@pytest.mark.usefixtures("in_sample")
def test_second_clone_is_not_pinned(tmp_path: Path) -> None:
    """S4: a second full clone is a main checkout — guard 2 must reject it.

    ``utils.is_worktree`` cannot see this: ``get_main_worktree()`` takes no
    ``cwd``, so run from a cwd inside a different repo it reports the other
    repo's root, and the clone (or even the project's own main checkout)
    compares unequal → ``True``. A clone's ``.git`` is a *directory*, which
    is what guard 2 now checks.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    (work_dir / ".git").unlink()
    (work_dir / ".git").mkdir()

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is False
    assert not (work_dir / SETTINGS_REL).exists()


# --------------------------------------------------------------------------- #
# Refusals and permissions.
#
# The two shapes the writer refuses (a symlinked pin file, a symlinked
# ``.claude`` directory) and the two permission properties it maintains (a
# fresh file is ``0o600``; an existing mode is carried over, including onto
# the temp before it is published). Plus guard 2 shown rejecting on its own,
# with guard 1 satisfied.
# --------------------------------------------------------------------------- #


@pytest.mark.usefixtures("in_sample")
def test_symlinked_target_is_refused_not_followed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """B2: a symlinked pin file is refused, not resolved.

    Round 2 followed the link with ``target.resolve()`` and never re-applied
    the containment guard, so every write destination became arbitrary: the
    pin, its temp and its `.bak` could land in ``~/.claude/settings.json``
    (user scope — every project, every headless run) or in the **main
    checkout**, which `harness.md` simultaneously promises is never pinned.
    Refusing keeps guard 2's invariant unconditional: every destination is a
    literal path inside ``work_dir/.claude``.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    shared = tmp_path / "shared-settings.json"
    original = json.dumps({"model": "opus"})
    shared.write_text(original, encoding="utf-8")
    link = work_dir / SETTINGS_REL
    link.symlink_to(shared)

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is False
    assert link.is_symlink(), "the link itself must be left alone"
    assert shared.read_text(encoding="utf-8") == original, "the link's target was written through"
    err = capsys.readouterr().err
    assert "warning:" in err and "symlink" in err, f"the refusal must be observable on stderr; got: {err!r}"
    # Nothing may be written beside EITHER end of the link.
    assert not list((work_dir / ".claude").glob("settings.local.json.*"))
    assert not list(tmp_path.glob("shared-settings.json.*"))


@pytest.mark.usefixtures("in_sample")
def test_symlinked_temp_is_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """M2: a symlink at the **temp** name is refused too.

    The refusal covered ``.claude`` and the pin file but not the temp, and
    ``Path.write_text`` follows symlinks. Reachable without contrivance:
    ``.gitignore`` itself documents that a ``SIGKILL`` or OOM kill can leave
    a temp behind, and the name is PID-derived, so a reused PID lands on it.

    The consequence was the worst of the round: the merged settings — an
    ``env`` token included — were written **outside the worktree**,
    ``os.replace`` then renamed the *link* onto ``settings.local.json``, the
    call reported ``phase_agent_pinned: True``, and every later handoff hit
    the pin-file refusal, leaving the worktree permanently unpinnable.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    target = work_dir / SETTINGS_REL
    target.write_text(
        json.dumps({"env": {"TOKEN": "s3cr"}}),
        encoding="utf-8",
    )
    outside = tmp_path / "outside-the-worktree.json"
    outside.write_text("untouched\n", encoding="utf-8")
    # The temp name the writer will choose: PID-derived, same as the code.
    planted = work_dir / ".claude" / f"settings.local.json.{os.getpid()}.tmp"
    planted.symlink_to(outside)

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is False
    assert outside.read_text(encoding="utf-8") == "untouched\n", "the merged settings were written outside the worktree"
    assert not target.is_symlink(), "os.replace renamed the link onto the pin"
    assert "s3cr" in target.read_text(encoding="utf-8"), "the original settings should be untouched"
    err = capsys.readouterr().err
    assert "warning:" in err and "symlink" in err


@pytest.mark.usefixtures("in_sample")
def test_symlinked_claude_dir_is_refused(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """C2: a symlinked ``.claude`` **directory** is refused too.

    The round-3 refusal checked only the pin file. With ``.claude`` itself a
    link — pointing at the main checkout's ``.claude``, which is a plausible
    way to share one agents dir — guard 1 passes (the agent file is there),
    ``target.is_symlink()`` is ``False`` because the *file* is not a link,
    and the write lands in the **main checkout** while reporting
    ``phase_agent_pinned: True``. That directly falsifies `harness.md` →
    Traps, which promises the main checkout is never pinned. The same shape
    reaches ``~/.claude``.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    # A stand-in "main checkout" .claude, complete with the agent file so
    # guard 1 is satisfied through the link.
    shared = tmp_path / "main-checkout" / ".claude"
    (shared / "agents").mkdir(parents=True)
    (shared / "agents" / "sph-create-plan.md").write_text("# stub\n")
    existing = json.dumps({"permissions": {"allow": ["Bash(git status)"]}})
    (shared / "settings.local.json").write_text(existing, encoding="utf-8")

    work_dir = tmp_path / "wt"
    work_dir.mkdir()
    (work_dir / ".git").write_text("gitdir: /nowhere/.git/worktrees/wt\n")
    (work_dir / ".claude").symlink_to(shared)

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is False
    assert (shared / "settings.local.json").read_text(encoding="utf-8") == (existing), (
        "the shared/main-checkout settings file was written through the link"
    )
    assert not list(shared.glob("settings.local.json.*")), "temp leaked"
    err = capsys.readouterr().err
    assert "warning:" in err and "symlink" in err, f"the refusal must be observable on stderr; got: {err!r}"


@pytest.mark.usefixtures("in_sample")
def test_published_pin_carries_the_target_mode(tmp_path: Path) -> None:
    """The published pin keeps the mode the user chose — ``copymode``'s job.

    Renamed and restored in review-fix #05 (S1 + S5). Two things were wrong
    with the previous version:

    * It was named ``test_temp_is_never_world_readable`` and asserted a
      pre-publish privacy window. Review-fix #04's C1 deliberately gave that
      window up: the temp is created by ``write_text`` at
      ``0o666 & ~umask`` **already containing** the merged content, and
      narrowed afterwards. The name promised a property the code no longer
      has, and #05's M1 deletes the matching doc sentence.
    * It had been narrowed until it could not fail — the fixture mode was
      changed to ``0o600`` and the published-mode assertion dropped — which
      is why nothing caught that stale claim.

    No monkeypatching: the property is observable on the published file
    after ``build_payload`` returns. The previous version hooked
    ``os.replace`` through ``claude_launcher.os``, which is the **real**
    ``os`` module (the launcher keeps no alias), so the syscall was globally
    replaced for the test's duration.

    The fixture is ``0o664`` and the **umask is pinned to 022** for the call
    (review-fix #06 F3). Both halves matter:

    * ``0o644`` — what the fix plan originally named — is exactly what
      ``write_text`` produces under ``umask 022``, so the assertion would
      pass whether or not ``copymode`` ran at all.
    * ``0o664`` alone is not enough either: under ``umask 002``, the default
      for regular users on Debian/Ubuntu-family images, ``write_text``
      produces ``0o664`` and the assertion goes vacuous again. Verified
      empirically by the reviewer — with ``copymode`` removed and
      ``umask 002``, this test passed while its ``0o600`` neighbour failed.

    With the umask pinned, ``0o664`` is reliably *wider* than the temp's
    default, so this covers ``copymode``'s **widening** direction, which no
    other test does; ``test_file_mode_is_preserved_across_replace`` covers
    narrowing (``0o600``). ``os.umask`` is process-global, and pytest runs
    tests sequentially within an xdist worker, so setting and restoring it
    around the call is safe.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    target = work_dir / SETTINGS_REL
    target.write_text(
        json.dumps({"env": {"TOKEN": "s3cr"}}),
        encoding="utf-8",
    )
    target.chmod(0o664)

    previous_umask = os.umask(0o022)
    try:
        payload = claude_launcher.build_payload(
            str(work_dir),
            311,
            "Title",
            next_cmd="create-plan",
        )
    finally:
        os.umask(previous_umask)

    assert payload["phase_agent_pinned"] is True
    assert stat.S_IMODE(target.stat().st_mode) == 0o664, (
        f"the target's mode was not carried onto the published file; got {oct(stat.S_IMODE(target.stat().st_mode))}"
    )
    # And the merge really happened, so the mode above is the mode of the
    # NEW file rather than of an untouched original.
    assert _settings(work_dir) == {
        "env": {"TOKEN": "s3cr"},
        "agent": "sph-create-plan",
        "effortLevel": "high",
    }


@pytest.mark.usefixtures("in_sample")
def test_mode_failure_still_publishes_the_pin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """S2: a ``copymode`` failure degrades the mode, it does not refuse the pin.

    Review-fix #04's C1 dropped the ``contextlib.suppress(OSError)`` that the
    deleted ``_preserve_mode`` had around the mode call, so an ``EPERM`` from
    ``shutil.copymode`` fell into the outer handler and the pin was skipped —
    even though the content was already written and ``os.replace`` needs only
    directory permission. On a chmod-hostile mount (exFAT, CIFS ``noperm``,
    some Docker volumes) or a settings file owned by another uid, that makes
    the worktree unpinnable *forever*, and per `harness.md` Traps the
    resulting stale pin looks intentional.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    target = work_dir / SETTINGS_REL
    target.write_text(json.dumps({"model": "opus"}), encoding="utf-8")

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(claude_launcher.shutil, "copymode", _boom)

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is True
    assert _settings(work_dir) == {
        "model": "opus",
        "agent": "sph-create-plan",
        "effortLevel": "high",
    }
    # Review-fix #06 F2: the degrade must be OBSERVABLE. Silence here is
    # sticky — one failure publishes at ``0o666 & ~umask``, Claude Code may
    # then persist an ``env`` token into that same file, and every later
    # handoff copies the widened mode forward, so a transient failure would
    # leave a secrets-bearing file world-readable for good while reporting
    # success.
    err = capsys.readouterr().err
    assert "warning:" in err, f"the mode failure was silent; stderr: {err!r}"
    assert "mode" in err


@pytest.mark.usefixtures("in_sample")
def test_late_non_object_keeps_the_first_render(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S3: the late read yielding a non-object keeps the first render.

    ``_late_render``'s ``isinstance`` arm was uncovered for two rounds. It is
    **reachable** — verified by this test: every *first*-read non-object is
    short-circuited in ``_read_settings``, but an external writer replacing
    the file between the two reads produces exactly this case. So the arm is
    covered rather than deleted (the fix plan's two options), because
    deleting it would let a shallow merge run against a list.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    target = work_dir / SETTINGS_REL
    target.write_text(json.dumps({"model": "opus"}), encoding="utf-8")

    real_write_text = Path.write_text
    fired: list[str] = []

    def _late_non_object(self: Path, *args: object, **kwargs: object) -> int:
        if self.name.endswith(".tmp") and not fired:
            fired.append(self.name)
            real_write_text(target, "[1, 2]", encoding="utf-8")
        return real_write_text(  # type: ignore[return-value]
            self,
            *args,
            **kwargs,  # type: ignore[arg-type]
        )

    monkeypatch.setattr(Path, "write_text", _late_non_object)

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert fired, "the late window never opened — the simulation is vacuous"
    assert payload["phase_agent_pinned"] is True
    # The first render stands: the list is discarded, not merged onto.
    assert _settings(work_dir) == {
        "model": "opus",
        "agent": "sph-create-plan",
        "effortLevel": "high",
    }


@pytest.mark.usefixtures("in_sample")
def test_fresh_settings_file_is_created_private(tmp_path: Path) -> None:
    """N-a: an absent target must not yield a world-readable pin file.

    `_preserve_mode` returned early when the target was absent, and
    `worktree-setup.sh` never seeds a settings file — so *every* worktree
    took that path and the mode-preservation fix was dead code in practice.
    Worse, a later writer that preserves the existing mode then keeps
    ``0o644`` forever. Fail closed at ``0o600``.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    assert not (work_dir / SETTINGS_REL).exists(), "precondition: no target"

    claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    mode = stat.S_IMODE((work_dir / SETTINGS_REL).stat().st_mode)
    assert mode == 0o600, f"fresh pin file created at {oct(mode)}"


@pytest.mark.usefixtures("in_sample")
def test_guard_two_rejects_when_agent_file_present_but_no_git(
    tmp_path: Path,
) -> None:
    """N-f: guard 2 doing work on its own, with guard 1 satisfied.

    ``test_no_write_for_non_worktree_path`` passes ``/tmp/work``, which
    trips guard 1 first, so it can never show guard 2 rejecting anything.
    Here the agent file is present and only the ``.git`` pointer is
    missing — the isolated guard-2 case.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    (work_dir / ".git").unlink()
    assert (work_dir / ".claude" / "agents" / "sph-create-plan.md").is_file()

    payload = claude_launcher.build_payload(
        str(work_dir),
        311,
        "Title",
        next_cmd="create-plan",
    )

    assert payload["phase_agent_pinned"] is False
    assert not (work_dir / SETTINGS_REL).exists()


# --------------------------------------------------------------------------- #
# QS-358 — the pin carries the phase's effortLevel (D19), never ``model`` (D20)
# --------------------------------------------------------------------------- #


@pytest.mark.usefixtures("in_sample")
@pytest.mark.parametrize("lane", [None, "feature-factory", "bug-product", "not-a-lane"])
def test_pin_carries_effort_level_for_create_plan(tmp_path: Path, lane: str | None) -> None:
    """``create-plan`` → ``deep`` or ``frontier``, both ``high`` today; no ``model`` key."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    claude_launcher.build_payload(
        str(work_dir),
        358,
        "Title",
        next_cmd="create-plan",
        lane=lane,
    )
    assert _settings(work_dir) == {"agent": "sph-create-plan", "effortLevel": "high"}


@pytest.mark.usefixtures("in_sample")
@pytest.mark.parametrize("lane", [None, "feature-factory", "bug-product"])
def test_fast_phase_drops_stale_effort_level(tmp_path: Path, lane: str | None) -> None:
    """``finish-task`` (``fast``) pins no ``effortLevel`` and removes a stale one,
    while foreign keys — including the user's own ``model`` — survive."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path, agent="sph-finish-task")
    (work_dir / SETTINGS_REL).write_text(
        json.dumps(
            {
                "permissions": {"allow": ["Bash(ls)"]},
                "model": "fable",
                "agent": "sph-implement-task",
                "effortLevel": "medium",
            },
        ),
        encoding="utf-8",
    )
    payload = claude_launcher.build_payload(
        str(work_dir),
        358,
        "Title",
        next_cmd="finish-task",
        lane=lane,
    )
    assert payload["phase_agent_pinned"] is True
    assert _settings(work_dir) == {
        "permissions": {"allow": ["Bash(ls)"]},
        "model": "fable",
        "agent": "sph-finish-task",
    }


@pytest.mark.usefixtures("in_sample")
def test_fast_phase_without_prior_effort_level(tmp_path: Path) -> None:
    """Removing an absent ``effortLevel`` is a no-op, not an error."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path, agent="sph-finish-task")
    claude_launcher.build_payload(str(work_dir), 358, "Title", next_cmd="finish-task")
    assert _settings(work_dir) == {"agent": "sph-finish-task"}


# --------------------------------------------------------------------------- #
# QS-367 E7 (AC6) — the payload names the Claude model the GUI user must pick.
#
# The GUI model picker decides the main session's model; neither frontmatter
# nor a settings ``model`` key overrides it. So the payload emits
# ``phase_model`` = ``models.model_for(resolve(lane, agent))``
# unconditionally, and the handoff prose names it in each GUI block.
# --------------------------------------------------------------------------- #


def _model(cls: str) -> str:
    import models  # type: ignore[import-not-found]

    return models.MODELS[cls]


@pytest.mark.usefixtures("in_sample")
@pytest.mark.parametrize(
    ("next_cmd", "lane", "expected"),
    [
        ("implement-setup-task", None, "deep"),
        ("implement-task", None, "deep"),
        ("create-plan", "feature-factory", "frontier"),
        ("create-plan", "feature-product", "frontier"),
        # An unknown lane falls back to deep.
        ("create-plan", "epic-factory", "deep"),
        ("create-plan", "bug-product", "deep"),
        ("create-plan", None, "deep"),
        ("finish-task", None, "fast"),
    ],
)
def test_payload_names_phase_model(
    tmp_path: Path,
    next_cmd: str,
    lane: str | None,
    expected: str,
) -> None:
    """``build_payload`` emits ``phase_model`` = the phase's resolved Claude model."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    payload = claude_launcher.build_payload(
        str(work_dir),
        367,
        "Title",
        next_cmd=next_cmd,
        lane=lane,
    )
    assert payload["phase_model"] == _model(expected)


@pytest.mark.usefixtures("in_sample")
@pytest.mark.parametrize(
    ("lane", "cls"),
    [("feature-factory", "frontier"), ("feature-product", "frontier"), ("bug-product", "deep"), (None, "deep")],
)
def test_payload_phase_model_follows_lane_class_even_when_rows_coincide(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lane: str | None,
    cls: str,
) -> None:
    """QS-453 fix #02 F-023: pin each class to a distinct sentinel and check
    ``create-plan`` resolves through the lane — independent of whether the
    real ``frontier`` and ``deep`` rows happen to share a model (they did
    under QS-453; they no longer do since QS-455 C-19)."""
    import models  # type: ignore[import-not-found]
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    monkeypatch.setitem(models.MODELS, "frontier", "sentinel-frontier")
    monkeypatch.setitem(models.MODELS, "deep", "sentinel-deep")
    work_dir = _fake_worktree(tmp_path)
    payload = claude_launcher.build_payload(str(work_dir), 367, "Title", next_cmd="create-plan", lane=lane)
    assert payload["phase_model"] == f"sentinel-{cls}"


# QS-367 N4: `phase_model` must be emitted regardless of whether the GUI pin
# succeeded — the model handoff does not depend on the settings write. One
# case with the agent file present (pinned True), one with it absent
# (pinned False).
@pytest.mark.usefixtures("in_sample")
def test_phase_model_emitted_when_pin_succeeds(tmp_path: Path) -> None:
    """`phase_model` is present alongside a successful pin (`phase_agent_pinned` True)."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path, agent="sph-create-plan")
    payload = claude_launcher.build_payload(
        str(work_dir),
        367,
        "Title",
        next_cmd="create-plan",
        lane="feature-factory",
    )
    assert payload["phase_agent_pinned"] is True
    assert payload["phase_model"] == _model("frontier")


@pytest.mark.usefixtures("in_sample")
def test_phase_model_emitted_when_pin_skipped(tmp_path: Path) -> None:
    """`phase_model` is present even when the pin is skipped (`phase_agent_pinned` False).

    The worktree stubs ``sph-create-plan.md`` only, so a handoff to
    ``implement-task`` finds no ``sph-implement-task.md`` and guard 1 skips
    the pin — the payload must still name the model.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path, agent="sph-create-plan")
    payload = claude_launcher.build_payload(
        str(work_dir),
        367,
        "Title",
        next_cmd="implement-task",
    )
    assert payload["phase_agent_pinned"] is False
    assert payload["phase_model"] == _model("deep")


# --------------------------------------------------------------------------- #
# QS-367 S4 — best-effort Claude Code CLI floor guard.
#
# ``deep``'s model (see ``models.CLAUDE_CLI_FLOOR``) needs Claude Code >= 2.1.280;
# older builds 400 mid-fan-out. ``check_cli_floor`` is a pure parser; the
# launcher calls it best-effort and warns to stderr only, never altering the
# payload or raising.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("version_text", "below"),
    [
        ("2.1.279 (Claude Code)", True),  # below
        ("2.0.999 (Claude Code)", True),  # below (minor)
        ("1.9.999", True),  # below (major)
        ("2.1.280 (Claude Code)", False),  # equal
        ("2.1.281 (Claude Code)", False),  # above
        ("3.0.0", False),  # above (major)
        ("not a version", False),  # garbage -> None
        ("", False),  # empty -> None
        # N1: a pathological 5000-digit run must not overflow ``int`` (Python
        # >= 3.11 raises on > 4300 digits) — the bounded ``\d{1,9}`` groups
        # decline to match it, so the parser stays total and returns ``None``.
        ("9" * 5000 + ".1.1", False),
    ],
)
def test_check_cli_floor(version_text: str, below: bool) -> None:
    """Pure parser: warn string below the floor, ``None`` at/above or on garbage."""
    import models  # type: ignore[import-not-found]
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    result = claude_launcher.check_cli_floor(version_text)
    if below:
        assert result is not None
        assert "2.1.280" in result
        # S4: the model name is interpolated from the policy, not hardcoded.
        assert models.model_for("deep") in result
    else:
        assert result is None


@pytest.mark.parametrize(
    "version_text",
    [
        "v2.1.279",  # leading ``v``
        "Update available\n2.1.278 (Claude Code)",  # banner line first
        "Claude Code 2.1.278",  # name prefix
        # N8: the ``Claude Code X.Y.Z`` prefix form is a *tagged* triple and
        # must win over an earlier bare higher triple, so this warns rather
        # than falling back to the above-floor ``2.1.290`` banner.
        "Update available: 2.1.290\nClaude Code 2.1.278",
    ],
)
def test_check_cli_floor_tolerates_prefixed_and_banner_output(version_text: str) -> None:
    """N1/N8: the scan finds a below-floor triple past a ``v``/banner/name prefix."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    result = claude_launcher.check_cli_floor(version_text)
    assert result is not None
    assert "2.1.280" in result


def test_check_cli_floor_prefers_claude_code_tagged_triple() -> None:
    """S2: an ``Update available`` banner's higher triple is ignored for the
    ``(Claude Code)``-tagged build version below it — which decides the floor."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    # The first bare triple (2.1.290) is above the floor; the real build
    # version (2.1.278, tagged) is below. The tag must win, so this warns.
    result = claude_launcher.check_cli_floor(
        "Update available: 2.1.290\n2.1.278 (Claude Code)",
    )
    assert result is not None
    assert "2.1.280" in result


def test_check_cli_floor_message_follows_deep_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S4: monkeypatching the ``deep`` model makes the warning name it too."""
    import models  # type: ignore[import-not-found]
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    monkeypatch.setitem(models.MODELS, "deep", "claude-opus-9-9")
    result = claude_launcher.check_cli_floor("2.1.279")
    assert result is not None
    assert "claude-opus-9-9" in result


def test_check_cli_floor_respects_custom_floor() -> None:
    """The floor is an overridable parameter — a custom floor decides warn/no-warn."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    assert claude_launcher.check_cli_floor("2.1.280", floor=(2, 1, 281)) is not None
    assert claude_launcher.check_cli_floor("2.1.280", floor=(2, 1, 280)) is None


def _one_below(version: tuple[int, int, int]) -> tuple[int, int, int]:
    """Return the version exactly one patch below ``version``, borrowing fully.

    ``(M, m, p-1)``; when ``p == 0`` borrow through the minor to
    ``(M, m-1, 999)``; when ``m == 0`` too, borrow through the major to
    ``(M-1, 999, 999)``. The old inline expression only handled ``p == 0``,
    so a ``(M, 0, 0)`` floor would have produced ``(M, -1, 999)`` — a string
    the regex rejects for the wrong reason (QS-367 N5). Assumes
    ``version > (0, 0, 0)`` so a borrow always has somewhere to go.
    """
    major, minor, patch = version
    if patch > 0:
        return (major, minor, patch - 1)
    if minor > 0:
        return (major, minor - 1, 999)
    return (major - 1, 999, 999)


def test_check_cli_floor_default_is_models_constant() -> None:
    """The ``floor`` parameter default *is* ``models.CLAUDE_CLI_FLOOR`` — no drift.

    Asserts the signature default is the very object (a hard-coded copy would
    pass a value check but silently drift), then derives "just below" and "at"
    the floor from the constant so warn / no-warn stay pinned across a bump.
    """
    import inspect

    import models  # type: ignore[import-not-found]
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    default = inspect.signature(claude_launcher.check_cli_floor).parameters["floor"].default
    assert default is models.CLAUDE_CLI_FLOOR
    # N5: a borrow always has somewhere to go, so "one below" is well-defined
    # for any real floor. Derive the boundary strings from the constant itself.
    assert models.CLAUDE_CLI_FLOOR > (0, 0, 0)
    below_s = ".".join(str(part) for part in _one_below(models.CLAUDE_CLI_FLOOR))
    at_s = ".".join(str(part) for part in models.CLAUDE_CLI_FLOOR)
    assert claude_launcher.check_cli_floor(below_s) is not None
    assert claude_launcher.check_cli_floor(at_s) is None


class _FakeProc:
    def __init__(self, stdout: str, stderr: str = "", returncode: int = 0) -> None:
        self.stdout = stdout
        self.stderr = stderr
        # N4: model the process's exit status so a params row can be a real
        # "non-zero exit" case rather than the comment claiming one that the
        # object never carried. The guard ignores it (it scans the streams),
        # so a non-zero code must still stay silent when the output is empty.
        self.returncode = returncode


def _patch_claude_version(
    monkeypatch: pytest.MonkeyPatch,
    result: object,
) -> dict:
    """Intercept only ``claude --version``; delegate every other command real.

    ``build_payload`` also shells out to ``git`` (worktree detection), and
    those calls share the same ``subprocess.run`` symbol, so a blanket
    monkeypatch would break them. ``result`` is either a ``_FakeProc`` (the
    fake stdout) or an ``Exception`` instance to raise.

    Returns a ``recorded`` dict, updated on each intercepted call: ``calls``
    (an int count, so a "silent" test can prove the real guard actually ran
    it — N5) plus the last intercepted call's ``kwargs`` flattened in (so an
    e2e test can assert ``stdin``/``encoding``/``errors`` — N4).
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    real_run = claude_launcher.subprocess.run
    recorded: dict = {"calls": 0}

    def fake_run(cmd: object, *args: object, **kwargs: object) -> object:
        if isinstance(cmd, (list, tuple)) and list(cmd[:2]) == ["claude", "--version"]:
            recorded["calls"] += 1
            recorded.update(kwargs)
            if isinstance(result, BaseException):
                raise result
            return result
        return real_run(cmd, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(claude_launcher.subprocess, "run", fake_run)
    return recorded


@pytest.mark.usefixtures("in_sample")
def test_build_payload_warns_on_old_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    real_cli_floor_guard: None,
) -> None:
    """An old ``claude`` triggers a stderr warning; the payload is unchanged."""
    import subprocess

    import models  # type: ignore[import-not-found]
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    recorded = _patch_claude_version(monkeypatch, _FakeProc("2.1.278 (Claude Code)"))
    work_dir = _fake_worktree(tmp_path, agent="sph-create-plan")
    payload = claude_launcher.build_payload(
        str(work_dir),
        367,
        "Title",
        next_cmd="create-plan",
        lane="feature-factory",
    )
    err = capsys.readouterr().err
    assert "2.1.280" in err
    # S4: the warning names the ``deep`` model from the policy, not a literal.
    assert models.model_for("deep") in err
    # N4: the guard closes stdin and decodes leniently — pin the kwargs so a
    # regression that drops them (re-inheriting the caller's stdin, or a
    # strict decode that could raise) is caught.
    assert recorded["stdin"] is subprocess.DEVNULL
    assert recorded["encoding"] == "utf-8"
    assert recorded["errors"] == "replace"
    # Payload is intact — the guard neither blocks nor alters it.
    assert payload["phase_model"] == _model("frontier")
    assert payload["agent"] == "sph-create-plan"
    assert payload["phase_agent_pinned"] is True


@pytest.mark.usefixtures("in_sample")
def test_build_payload_silent_when_cli_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    real_cli_floor_guard: None,
) -> None:
    """A missing ``claude`` binary is swallowed — no warning, payload intact."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    recorded = _patch_claude_version(monkeypatch, FileNotFoundError("claude"))
    work_dir = _fake_worktree(tmp_path, agent="sph-create-plan")
    payload = claude_launcher.build_payload(
        str(work_dir),
        367,
        "Title",
        next_cmd="create-plan",
        lane="feature-factory",
    )
    assert capsys.readouterr().err == ""
    assert payload["phase_model"] == _model("frontier")
    # N5: prove the silence is the real guard swallowing the error, not the
    # guard being a no-op — it must have spawned ``claude --version`` once.
    assert recorded["calls"] == 1


@pytest.mark.usefixtures("in_sample")
def test_build_payload_silent_on_cli_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    real_cli_floor_guard: None,
) -> None:
    """A ``claude --version`` timeout is swallowed — no warning, payload intact."""
    import subprocess

    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    recorded = _patch_claude_version(
        monkeypatch,
        subprocess.TimeoutExpired(cmd="claude", timeout=5),
    )
    work_dir = _fake_worktree(tmp_path, agent="sph-create-plan")
    payload = claude_launcher.build_payload(
        str(work_dir),
        367,
        "Title",
        next_cmd="create-plan",
        lane="feature-factory",
    )
    assert capsys.readouterr().err == ""
    assert payload["phase_model"] == _model("frontier")
    # N5: the guard really ran and swallowed the timeout (not a silent no-op).
    assert recorded["calls"] == 1


@pytest.mark.usefixtures("in_sample")
def test_build_payload_silent_on_unicode_decode_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    real_cli_floor_guard: None,
) -> None:
    """S2: a non-UTF-8 shim (``UnicodeDecodeError``) is swallowed — payload intact.

    ``subprocess.run(..., text=True)`` decodes strictly; a shim writing a
    non-UTF-8 byte raises ``UnicodeDecodeError`` (a ``ValueError``). The
    widened ``except`` (and ``errors="replace"``) keeps the guard from
    breaking the handoff.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    recorded = _patch_claude_version(
        monkeypatch,
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte"),
    )
    work_dir = _fake_worktree(tmp_path, agent="sph-create-plan")
    payload = claude_launcher.build_payload(
        str(work_dir),
        367,
        "Title",
        next_cmd="create-plan",
        lane="feature-factory",
    )
    assert capsys.readouterr().err == ""
    assert payload["phase_model"] == _model("frontier")
    # N5: the guard really ran and swallowed the decode error (not a no-op).
    assert recorded["calls"] == 1


@pytest.mark.usefixtures("in_sample")
@pytest.mark.parametrize(
    "result",
    [
        PermissionError("claude"),  # non-FileNotFound OSError
        _FakeProc("", returncode=1),  # non-zero exit / empty stdout+stderr
        _FakeProc("garbage no version"),  # unparseable end-to-end
    ],
)
def test_build_payload_silent_on_unhelpful_cli(
    result: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    real_cli_floor_guard: None,
) -> None:
    """N6: a PermissionError, empty output, or garbage output all stay silent."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    recorded = _patch_claude_version(monkeypatch, result)
    work_dir = _fake_worktree(tmp_path, agent="sph-create-plan")
    payload = claude_launcher.build_payload(
        str(work_dir),
        367,
        "Title",
        next_cmd="create-plan",
        lane="feature-factory",
    )
    assert capsys.readouterr().err == ""
    assert payload["phase_model"] == _model("frontier")
    # N5: each unhelpful case still runs the real guard exactly once.
    assert recorded["calls"] == 1


@pytest.mark.usefixtures("in_sample")
def test_build_payload_reads_stderr_version(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    real_cli_floor_guard: None,
) -> None:
    """N1: a build that prints the version to ``stderr`` still warns."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    _patch_claude_version(monkeypatch, _FakeProc("", stderr="2.1.278 (Claude Code)"))
    work_dir = _fake_worktree(tmp_path, agent="sph-create-plan")
    claude_launcher.build_payload(
        str(work_dir),
        367,
        "Title",
        next_cmd="create-plan",
        lane="feature-factory",
    )
    assert "2.1.280" in capsys.readouterr().err


@pytest.mark.usefixtures("in_sample")
def test_build_payload_scans_stderr_behind_nonempty_stdout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    real_cli_floor_guard: None,
) -> None:
    """S2: a version on ``stderr`` is found even when ``stdout`` is non-empty.

    A build that prints a version-less banner to ``stdout`` and the real
    version to ``stderr`` must still warn — scanning only the first non-empty
    stream (the old ``stdout or stderr``) would read the banner and stay
    silent.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    _patch_claude_version(
        monkeypatch,
        _FakeProc("Update available\n", stderr="2.1.278 (Claude Code)"),
    )
    work_dir = _fake_worktree(tmp_path, agent="sph-create-plan")
    claude_launcher.build_payload(
        str(work_dir),
        367,
        "Title",
        next_cmd="create-plan",
        lane="feature-factory",
    )
    assert "2.1.280" in capsys.readouterr().err


def test_unknown_next_cmd_raises_before_floor_guard(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    real_cli_floor_guard: None,
) -> None:
    """N3: an unknown ``next_cmd`` raises before the floor guard can spawn.

    Pins the plan #02 N2 ordering: ``resolve_agent_for_next_cmd`` runs first,
    so a bad phase raises ``ValueError`` and ``claude --version`` never runs.
    The rigged guard raises ``AssertionError`` if reached — which would not be
    caught by ``pytest.raises(ValueError)`` and would fail the test.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    recorded = _patch_claude_version(
        monkeypatch,
        AssertionError("floor guard must not run before phase resolves"),
    )
    work_dir = _fake_worktree(tmp_path, agent="sph-create-plan")
    with pytest.raises(ValueError):
        claude_launcher.build_payload(
            str(work_dir),
            367,
            "Title",
            next_cmd="not-a-phase",
            lane="feature-factory",
        )
    # N2: prove the guard never spawned — otherwise widening its ``except`` to
    # ``Exception`` would swallow the rigged ``AssertionError`` and this test
    # would pass vacuously.
    assert recorded["calls"] == 0


@pytest.mark.usefixtures("in_sample")
def test_old_cli_payload_equals_stubbed_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    real_cli_floor_guard: None,
) -> None:
    """N6: the warning touches stderr only — the full payload dict is identical."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path, agent="sph-create-plan")

    _patch_claude_version(monkeypatch, _FakeProc("2.1.278 (Claude Code)"))
    warned = claude_launcher.build_payload(
        str(work_dir),
        367,
        "Title",
        next_cmd="create-plan",
        lane="feature-factory",
    )
    assert "2.1.280" in capsys.readouterr().err

    # Now stub the guard to a no-op and rebuild the exact same handoff.
    monkeypatch.setattr(claude_launcher, "_warn_if_cli_below_floor", lambda: None)
    stubbed = claude_launcher.build_payload(
        str(work_dir),
        367,
        "Title",
        next_cmd="create-plan",
        lane="feature-factory",
    )
    assert capsys.readouterr().err == ""
    assert warned == stubbed


@pytest.mark.usefixtures("in_sample")
def test_autouse_guard_prevents_claude_subprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """S1 hermeticity: the autouse no-op means ``claude --version`` never spawns.

    No ``real_cli_floor_guard`` here, so the conftest autouse no-op is
    active. ``claude --version`` is rigged to raise ``AssertionError`` so any
    spawn would fail loudly; a plain ``build_payload`` over a BOM'd settings
    file must still pin cleanly and leave stderr empty.
    """
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    recorded = _patch_claude_version(
        monkeypatch,
        AssertionError("claude --version must not be called"),
    )
    work_dir = _fake_worktree(tmp_path, agent="sph-create-plan")
    (work_dir / SETTINGS_REL).write_text('\ufeff{"model": "opus"}', encoding="utf-8")

    payload = claude_launcher.build_payload(
        str(work_dir),
        367,
        "Title",
        next_cmd="create-plan",
        lane="feature-factory",
    )
    assert payload["phase_agent_pinned"] is True
    assert _settings(work_dir)["model"] == "opus"
    assert "warning:" not in capsys.readouterr().err
    # N2: prove hermeticity positively \u2014 the autouse no-op means the guard
    # never spawned ``claude --version`` at all (a widened ``except`` could
    # otherwise swallow the rigged ``AssertionError`` and pass vacuously).
    assert recorded["calls"] == 0


# --------------------------------------------------------------------------- #
# QS-466 — the launch of the next phase's session, and its record.
# --------------------------------------------------------------------------- #

_FULL_ID = "d689aff2-394c-4003-8f18-00aa9692ed24"


class _Claude:
    """A fake ``claude`` behind ``subprocess.run``: records each call, answers by sub-command.

    Every other command (git, through the shared ``subprocess`` module) runs
    for real. ``bg`` is what ``claude --bg`` does: a ``CompletedProcess`` or
    an exception to raise; ``agents`` is the ``claude agents --json`` list.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, bg: object = None, agents: object = None) -> None:
        from launchers import claude as claude_launcher  # type: ignore[import-not-found]

        self.calls: list[tuple[list[str], dict]] = []
        self.bg = bg if bg is not None else _proc(0, stdout="backgrounded · d689aff2 · SMP_466 sph-plan x\n")
        self.agents = (
            agents if agents is not None else [{"id": "d689aff2", "sessionId": _FULL_ID, "kind": "background"}]
        )
        self.on_bg = None
        real_run = claude_launcher.subprocess.run

        def fake_run(cmd, *args, **kwargs):
            if not (isinstance(cmd, list) and cmd[:1] == ["claude"]):
                return real_run(cmd, *args, **kwargs)
            self.calls.append((list(cmd), kwargs))
            if cmd[1] == "--bg":
                if self.on_bg is not None:
                    self.on_bg()
                if isinstance(self.bg, BaseException):
                    raise self.bg
                return self.bg
            if cmd[1:] == ["agents", "--json"]:
                return _proc(0, stdout=json.dumps(self.agents))
            raise AssertionError(f"unexpected claude call {cmd}")

        monkeypatch.setattr(claude_launcher.subprocess, "run", fake_run)

    def bg_calls(self) -> list[tuple[list[str], dict]]:
        return [call for call in self.calls if call[0][1] == "--bg"]


def _proc(code: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(["claude"], code, stdout=stdout, stderr=stderr)


def _record(records: Path, issue: int) -> dict:
    return json.loads((records / f"SMP_{issue}.json").read_text(encoding="utf-8"))


def test_launch_runs_the_background_command_in_the_work_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """AC-1: exactly C1's argv, the work dir as cwd, stdin closed — from another directory."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path / "wt")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    fake = _Claude(monkeypatch)
    payload = claude_launcher.build_payload(
        str(work_dir),
        466,
        "Ignored title",
        next_cmd="/create-plan",
        short_name="launch agents auto",
        launch=True,
    )
    [(argv, kwargs)] = fake.bg_calls()
    assert argv == [
        "claude",
        "--bg",
        "--agent",
        "sph-create-plan",
        "-n",
        "SMP_466 sph-plan launch agents auto",
        "--remote-control",
        "SMP_466 sph-plan launch agents auto",
        "Start the create-plan phase.",
    ]
    assert kwargs["cwd"] == str(work_dir)
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["timeout"] == 60
    assert payload["launch_error"] is None
    assert payload["message"] == (
        'Started "SMP_466 sph-plan launch agents auto" (session d689aff2). '
        "It is in the desktop app's sidebar and on the phone.\n"
        "In a terminal: claude attach d689aff2"
    )


def test_a_launch_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, _record_under_tmp: Path) -> None:
    """AC-4: phase, short id, full session id and title are appended; the short name is stored."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    _Claude(monkeypatch)
    claude_launcher.build_payload(
        str(tmp_path),
        466,
        "Claude Code automatic sessions start",
        next_cmd="implement-setup-task",
        launch=True,
    )
    assert _record(_record_under_tmp, 466) == {
        "short_name": "claude code automatic",
        "sessions": [
            {
                "phase": "implement-setup-task",
                "id": "d689aff2",
                "session_id": _FULL_ID,
                "title": "SMP_466 sph-implem claude code automatic",
            }
        ],
    }


def test_a_session_not_listed_is_recorded_without_its_full_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _record_under_tmp: Path,
) -> None:
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    _Claude(monkeypatch, agents=[{"pid": 1, "kind": "interactive", "sessionId": "x"}])
    claude_launcher.build_payload(str(tmp_path), 9, "T", next_cmd="create-plan", short_name="a b", launch=True)
    [session] = _record(_record_under_tmp, 9)["sessions"]
    assert session["id"] == "d689aff2"
    assert session["session_id"] is None


@pytest.mark.parametrize(
    ("bg", "error"),
    [
        (None, "no directory"),
        (FileNotFoundError("claude"), "claude was not found"),
        (_proc(1, stdout="Usage…\n", stderr="error: unknown option '--bg'\n\n"), "error: unknown option '--bg'"),
        (_proc(2, stdout="first\nlast stdout line\n"), "last stdout line"),
        (_proc(3), "exit 3"),
        (subprocess.TimeoutExpired(cmd="claude", timeout=60), "timed out after 60 s"),
        (PermissionError(13, "Permission denied"), "Permission denied"),
        (_proc(0, stdout="\nsomething else\nmore\n"), "unexpected output: something else"),
        (_proc(0, stdout=""), "unexpected output: (none)"),
    ],
)
def test_a_failed_launch_gives_the_manual_command(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _record_under_tmp: Path,
    bg: object,
    error: str,
) -> None:
    """AC-5: a failed launch is a ``launch_error`` and the fourth form; nothing is recorded."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = tmp_path / "missing" if bg is None else tmp_path
    fake = _Claude(monkeypatch, bg=bg if bg is not None else _proc(0, stdout="backgrounded · x"))
    payload = claude_launcher.build_payload(
        str(work_dir), 5, "T", next_cmd="create-plan", short_name="s n", launch=True
    )
    assert payload["launch_error"] is not None and error in payload["launch_error"]
    argv = claude_launcher.launch_argv("sph-create-plan", "SMP_5 sph-plan s n", "create-plan")
    assert payload["message"] == (
        f"The session did not start: {payload['launch_error']}\n"
        "It may have started anyway: look for it with claude agents before starting it by hand.\n"
        "To start it by hand (such a session is not recorded: archiving it does not stop it):\n"
        f"  {claude_launcher.manual_command(str(work_dir), argv)}"
    )
    assert _record(_record_under_tmp, 5)["sessions"] == []
    if bg is None:
        assert fake.bg_calls() == []


@pytest.mark.usefixtures("in_sample")
def test_without_launch_nothing_is_started(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-6: no ``claude --bg``; the pin is written; the "Not started" form."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path)
    fake = _Claude(monkeypatch)
    payload = claude_launcher.build_payload(str(work_dir), 5, "T", next_cmd="create-plan", short_name="s n")
    assert fake.calls == []
    assert payload["phase_agent_pinned"] is True
    assert _settings(work_dir)["agent"] == "sph-create-plan"
    assert payload["launch_error"] is None
    argv = claude_launcher.launch_argv("sph-create-plan", "SMP_5 sph-plan s n", "create-plan")
    assert payload["message"] == (
        "Not started. To start it by hand (such a session is not recorded: archiving it does not stop it):\n"
        f"  {claude_launcher.manual_command(str(work_dir), argv)}"
    )


@pytest.mark.usefixtures("in_sample")
def test_the_pin_is_written_before_the_launch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-7."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    work_dir = _fake_worktree(tmp_path, agent="sph-implement-task")
    fake = _Claude(monkeypatch)
    seen: list[str] = []
    fake.on_bg = lambda: seen.append(_settings(work_dir)["agent"])
    claude_launcher.build_payload(str(work_dir), 5, "T", next_cmd="implement-task", launch=True)
    assert seen == ["sph-implement-task"]


def test_the_payload_has_no_hand_off_text(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AC-8: the five keys of C5, and no launcher script under the temporary directory."""
    import tempfile

    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    before = set(Path(tempfile.gettempdir()).glob("sph_launch_*"))
    _Claude(monkeypatch)
    for launch in (False, True):
        payload = claude_launcher.build_payload(str(tmp_path), 8, "T", next_cmd="create-plan", launch=launch)
        assert set(payload) == {"agent", "phase_agent_pinned", "phase_model", "launch_error", "message"}
    assert set(Path(tempfile.gettempdir()).glob("sph_launch_*")) == before


def test_a_phase_already_running_is_not_started_twice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _record_under_tmp: Path,
) -> None:
    """AC-15: a recorded session of this phase that is still listed is pointed to, not doubled."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]
    from launchers import sessions  # type: ignore[import-not-found]

    path = _record_under_tmp / "SMP_6.json"
    record = sessions.empty()
    record["short_name"] = "s n"
    sessions.add_session(record, phase="create-plan", id="old00000", session_id=None, title="SMP_6 sph-plan s n")
    sessions.add_session(
        record, phase="implement-task", id="d689aff2", session_id=_FULL_ID, title="SMP_6 sph-implem s n"
    )
    sessions.save(path, record)
    fake = _Claude(monkeypatch)
    payload = claude_launcher.build_payload(str(tmp_path), 6, "T", next_cmd="/implement-task", launch=True)
    assert fake.bg_calls() == []
    assert payload["launch_error"] is None
    assert payload["message"] == (
        '"SMP_6 sph-implem s n" is already running (session d689aff2). Open it and tell it to go on.\n'
        "If you archived it, it cannot be opened: remove it with claude rm d689aff2, then start it again."
    )
    assert len(_record(_record_under_tmp, 6)["sessions"]) == 2


def test_a_recorded_session_no_longer_listed_is_started_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _record_under_tmp: Path,
) -> None:
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]
    from launchers import sessions  # type: ignore[import-not-found]

    record = sessions.empty()
    sessions.add_session(record, phase="create-plan", id="gone0000", session_id=None, title="SMP_6 sph-plan s n")
    sessions.save(_record_under_tmp / "SMP_6.json", record)
    fake = _Claude(monkeypatch)
    claude_launcher.build_payload(str(tmp_path), 6, "T", next_cmd="create-plan", launch=True)
    assert len(fake.bg_calls()) == 1
    assert [s["id"] for s in _record(_record_under_tmp, 6)["sessions"]] == ["gone0000", "d689aff2"]


@pytest.mark.parametrize("where", ["no record path", "save fails"])
def test_a_session_started_but_not_recorded_says_so(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
) -> None:
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]
    from launchers import sessions  # type: ignore[import-not-found]

    if where == "no record path":
        monkeypatch.setattr(sessions, "record_path", lambda _w, _i: None)
    else:
        blocker = tmp_path / "blocker"
        blocker.write_text("x")
        monkeypatch.setattr(sessions, "record_path", lambda _w, _i: blocker / "SMP_1.json")
    _Claude(monkeypatch)
    payload = claude_launcher.build_payload(str(tmp_path), 1, "T", next_cmd="create-plan", launch=True)
    assert payload["launch_error"] is None
    assert payload["message"].endswith("Not recorded: archiving it does not stop it (claude rm d689aff2).")


@pytest.mark.parametrize(
    "answer",
    [
        FileNotFoundError("claude"),
        _proc(1, stderr="boom"),
        _proc(0, stdout="{not json"),
        _proc(0, stdout='{"id": "x"}'),
    ],
)
def test_listed_sessions_is_none_on_any_failure(monkeypatch: pytest.MonkeyPatch, answer: object) -> None:
    """F-004: a listing that cannot be read is ``None``, never taken for "nothing is running"."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    def fake_run(cmd, *a, **k):
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(claude_launcher.subprocess, "run", fake_run)
    assert claude_launcher.listed_sessions() is None


def test_listed_sessions_keeps_the_background_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    entries = [
        {"kind": "interactive", "sessionId": "i-full"},
        {"id": "aaaa1111", "sessionId": "aaaa1111-full"},
        {"id": "bbbb2222"},
        "garbage",
    ]
    seen: dict = {}

    def fake_run(cmd, *a, **k):
        seen.update(cmd=cmd, **k)
        return _proc(0, stdout=json.dumps(entries))

    monkeypatch.setattr(claude_launcher.subprocess, "run", fake_run)
    assert claude_launcher.listed_sessions() == {"aaaa1111": "aaaa1111-full", "bbbb2222": None}
    assert seen["cmd"] == ["claude", "agents", "--json"]
    assert seen["stdin"] is subprocess.DEVNULL and seen["timeout"] == 30


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (_proc(0), None),
        (_proc(1, stdout="No session matching 'abcd1234'\n"), None),
        (_proc(1, stderr="No session matching 'abcd1234'\n"), None),
        (_proc(1, stderr="permission denied\n"), "permission denied"),
        (FileNotFoundError("claude"), "claude was not found"),
        (subprocess.TimeoutExpired(cmd="claude", timeout=30), "timed out after 30 s"),
    ],
)
def test_remove_session(monkeypatch: pytest.MonkeyPatch, answer: object, expected: str | None) -> None:
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    seen: dict = {}

    def fake_run(cmd, *a, **k):
        seen.update(cmd=cmd, **k)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(claude_launcher.subprocess, "run", fake_run)
    assert claude_launcher.remove_session("abcd1234") == expected
    assert seen["cmd"] == ["claude", "rm", "abcd1234"]
    assert seen["stdin"] is subprocess.DEVNULL


def test_a_phase_whose_listing_cannot_be_read_is_not_started(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _record_under_tmp: Path,
) -> None:
    """F-004: a recorded session of this phase and an unreadable listing: nothing starts, a launch_error says why."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]
    from launchers import sessions  # type: ignore[import-not-found]

    record = sessions.empty()
    sessions.add_session(record, phase="implement-task", id="d689aff2", session_id=None, title="SMP_6 sph-implem s n")
    sessions.save(_record_under_tmp / "SMP_6.json", record)
    fake = _Claude(monkeypatch, agents="not a list")
    payload = claude_launcher.build_payload(str(tmp_path), 6, "T", next_cmd="implement-task", launch=True)
    assert fake.bg_calls() == []
    assert payload["launch_error"] == (
        "the running sessions could not be read (claude agents --json), and a session of this phase "
        "is recorded (d689aff2): not starting a second one"
    )
    assert payload["message"].startswith(f"The session did not start: {payload['launch_error']}\n")


def test_an_unreadable_listing_after_the_launch_records_no_full_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _record_under_tmp: Path,
) -> None:
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]

    _Claude(monkeypatch, agents="not a list")
    payload = claude_launcher.build_payload(str(tmp_path), 6, "T", next_cmd="create-plan", launch=True)
    assert payload["launch_error"] is None
    assert _record(_record_under_tmp, 6)["sessions"][0]["session_id"] is None


def test_the_other_implement_phase_counts_as_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _record_under_tmp: Path,
) -> None:
    """F-005: the guard compares phase words: implement-setup-task running blocks implement-task."""
    from launchers import claude as claude_launcher  # type: ignore[import-not-found]
    from launchers import sessions  # type: ignore[import-not-found]

    record = sessions.empty()
    sessions.add_session(
        record, phase="implement-setup-task", id="d689aff2", session_id=_FULL_ID, title="SMP_6 sph-implem s n"
    )
    sessions.save(_record_under_tmp / "SMP_6.json", record)
    fake = _Claude(monkeypatch)
    payload = claude_launcher.build_payload(str(tmp_path), 6, "T", next_cmd="implement-task", launch=True)
    assert fake.bg_calls() == []
    assert "is already running (session d689aff2)" in payload["message"]


def test_the_record_is_locked_during_the_launch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _record_under_tmp: Path,
) -> None:
    """F-016: load, launch and save run under the record's lock, so two hand-offs cannot both launch."""
    import fcntl

    from launchers import claude as claude_launcher  # type: ignore[import-not-found]
    from launchers import sessions  # type: ignore[import-not-found]

    fake = _Claude(monkeypatch)
    held: list[bool] = []

    def try_the_lock() -> None:
        with open(sessions.lock_path(_record_under_tmp / "SMP_6.json"), "a") as other:
            try:
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                held.append(True)
            else:
                held.append(False)
                fcntl.flock(other, fcntl.LOCK_UN)

    fake.on_bg = try_the_lock
    claude_launcher.build_payload(str(tmp_path), 6, "T", next_cmd="create-plan", launch=True)
    assert held == [True]


def test_a_launch_runs_unlocked_when_flock_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    _record_under_tmp: Path,
) -> None:
    """QS-500 AC-2: a filesystem without ``flock`` does not fail the hand-off; the session is recorded."""
    import errno
    import fcntl

    from launchers import claude as claude_launcher  # type: ignore[import-not-found]
    from launchers import sessions  # type: ignore[import-not-found]

    def failing_flock(handle: object, operation: int) -> None:
        if operation == fcntl.LOCK_EX:
            raise OSError(errno.ENOLCK, os.strerror(errno.ENOLCK))

    monkeypatch.setattr(sessions.fcntl, "flock", failing_flock)
    _Claude(monkeypatch)
    payload = claude_launcher.build_payload(
        str(tmp_path), 466, "T", next_cmd="create-plan", short_name="a b", launch=True
    )
    assert payload["launch_error"] is None
    [session] = _record(_record_under_tmp, 466)["sessions"]
    assert session["id"] == "d689aff2"
    assert session["session_id"] == _FULL_ID
