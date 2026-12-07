"""Tests for ``scripts/qs/cleanup_worktree.py`` — the worktree removal.

The script un-registers and deletes a task's linked worktree, and never
touches its branch. Ownership is proven against the main worktree's
registration before anything is removed: the main checkout, a
subdirectory, an unrelated clone or an unprovable path is refused. The
main worktree is resolved with a fallback, since the process cwd (often
the worktree itself) may be gone. QS-473 removed ``--delete-branch``,
the epic lane's option, with the code only it reached.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "qs" / "cleanup_worktree.py"


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, capture_output=True, text=True, check=True
    ).stdout


@pytest.fixture
def main_and_worktree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    cfg = tmp_path / "gitconfig"
    cfg.write_text("[user]\n\tname = T\n\temail = t@example.invalid\n[init]\n\tdefaultBranch = main\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    main = tmp_path / "repo"
    main.mkdir()
    _git(main, "init", "-q", "-b", "main")
    (main / "README.md").write_text("x\n")
    _git(main, "add", ".")
    _git(main, "commit", "-q", "-m", "init")
    work = tmp_path / "repo-worktrees" / "QS_77"
    _git(main, "worktree", "add", "-q", "-b", "QS_77", str(work))
    return main, work


def _branches(main: Path) -> list[str]:
    return _git(main, "branch", "--format=%(refname:short)").split()


def _run_main(monkeypatch: pytest.MonkeyPatch, capsys, argv: list[str]) -> dict:
    import cleanup_worktree

    monkeypatch.setattr("sys.argv", ["cleanup_worktree.py", *argv])
    cleanup_worktree.main()
    return json.loads(capsys.readouterr().out)


def test_delete_branch_option_is_gone(main_and_worktree) -> None:
    """QS-473 (AC-7, C8): ``--delete-branch`` is an unknown argument — exit 2,
    nothing touched."""
    main, work = main_and_worktree
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--work-dir", str(work), "--issue", "77",
         "--force", "--delete-branch"],
        cwd=main, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert "--delete-branch" in result.stderr
    assert work.exists() and "QS_77" in _branches(main)


def test_without_the_flag_the_branch_is_kept(main_and_worktree, monkeypatch, capsys) -> None:
    """QS-473 (AC-7, C8): the plain removal path's JSON is unchanged — the
    same key set, ``branch_deleted`` false included — and the branch stays."""
    main, work = main_and_worktree
    monkeypatch.chdir(main)
    out = _run_main(monkeypatch, capsys, ["--work-dir", str(work), "--issue", "77", "--force"])
    assert out == {
        "status": "removed",
        "worktree_path": str(work),
        "worktree_remove_error": None,
        "branch_deleted": False,
        "branch_delete_error": None,
        "branch_absent": False,
        "message": "Worktree QS_77 fully cleaned up.",
    }
    assert not work.exists()
    assert "QS_77" in _branches(main)


def test_launched_from_inside_the_worktree_still_removes_it(main_and_worktree) -> None:
    """Process cwd == work_dir: the main worktree is resolved before removal."""
    main, work = main_and_worktree
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--work-dir", str(work), "--issue", "77", "--force"],
        cwd=work, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout)
    assert out["status"] == "removed", out
    assert not work.exists()
    assert "QS_77" in _branches(main)


def test_dry_run_has_no_branch_key(main_and_worktree, monkeypatch, capsys) -> None:
    """QS-473 (AC-7, C8): the dry-run JSON loses ``would_delete_branch``."""
    main, work = main_and_worktree
    monkeypatch.chdir(main)
    out = _run_main(monkeypatch, capsys, ["--work-dir", str(work), "--issue", "77", "--dry-run"])
    assert out == {
        "status": "dry_run",
        "would_remove_worktree": str(work),
        "would_push": False,
        "issue": 77,
    }
    assert work.exists() and "QS_77" in _branches(main)


def test_dir_gone_errors(
    main_and_worktree, monkeypatch, capsys
) -> None:
    """S3(c): a missing dir reports an error."""
    import shutil

    main, work = main_and_worktree
    monkeypatch.chdir(main)
    shutil.rmtree(work)
    out = _run_main(monkeypatch, capsys, ["--work-dir", str(work), "--issue", "77", "--force"])
    assert out["status"] == "error"
    assert "does not exist" in out["message"]


# --- M1: never rmtree the main checkout or an unregistered path --------------


def test_m1_refuses_a_subdirectory_of_a_linked_worktree(
    main_and_worktree, monkeypatch, capsys
) -> None:
    """M1: a subdirectory of a worktree is not itself a registered worktree."""
    main, work = main_and_worktree
    sub = work / "sub"
    sub.mkdir()
    (sub / "keep.txt").write_text("keep\n")
    monkeypatch.chdir(main)
    out = _run_main(
        monkeypatch, capsys, ["--work-dir", str(sub), "--issue", "77", "--force"]
    )
    assert out["status"] == "error"
    assert sub.exists()


def test_m1_refuses_an_unrelated_clone(main_and_worktree, monkeypatch, capsys) -> None:
    """M1: an unrelated clone that happens to be on QS_N is not registered in this
    repo's worktree list — refuse."""
    main, work = main_and_worktree
    other = main.parent / "unrelated"
    other.mkdir()
    _git(other, "init", "-q", "-b", "main")
    (other / "a.txt").write_text("x\n")
    _git(other, "add", ".")
    _git(other, "commit", "-q", "-m", "init")
    _git(other, "checkout", "-q", "-b", "QS_77")
    monkeypatch.chdir(main)  # the process runs from THIS repo's main checkout
    out = _run_main(
        monkeypatch, capsys, ["--work-dir", str(other), "--issue", "77", "--force"]
    )
    assert out["status"] == "error"
    assert other.exists()


def test_m1_refuses_when_main_worktree_undeterminable(
    main_and_worktree, monkeypatch, capsys
) -> None:
    """M1 (c): with no resolvable main worktree, ownership can't be proven — refuse
    and touch nothing (never rmtree)."""
    import cleanup_worktree

    main, work = main_and_worktree
    monkeypatch.chdir(main)

    def boom():
        raise RuntimeError("No git worktrees found")

    # N1: ownership resolution goes through _main_worktree_or_fallback.
    monkeypatch.setattr(cleanup_worktree, "_main_worktree_or_fallback", boom)
    out = _run_main(
        monkeypatch, capsys, ["--work-dir", str(work), "--issue", "77", "--force"]
    )
    assert out["status"] == "error"
    assert work.exists()


# --- M1: remove_worktree is itself a gatekeeper ------------------------------


def test_remove_worktree_refuses_the_main_checkout(main_and_worktree, monkeypatch) -> None:
    import cleanup_worktree

    main, _work = main_and_worktree
    monkeypatch.chdir(main)
    error = cleanup_worktree.remove_worktree(main)
    assert error is not None and "main checkout" in error
    assert main.exists() and (main / ".git").exists()


def test_remove_worktree_refuses_an_unregistered_path(main_and_worktree, monkeypatch) -> None:
    import cleanup_worktree

    main, work = main_and_worktree
    sub = work / "sub"
    sub.mkdir()
    monkeypatch.chdir(main)
    error = cleanup_worktree.remove_worktree(sub)
    assert error is not None and "not a registered linked worktree" in error
    assert sub.exists()


def test_remove_worktree_refuses_an_unreadable_registration(
    main_and_worktree, monkeypatch
) -> None:
    import cleanup_worktree

    main, work = main_and_worktree
    monkeypatch.chdir(main)
    monkeypatch.setattr(cleanup_worktree, "_registered_branch", lambda mw, wd: ("unreadable", None))
    error = cleanup_worktree.remove_worktree(work)
    assert error is not None and "unreadable" in error
    assert work.exists()


def test_remove_worktree_refuses_when_main_undeterminable(main_and_worktree, monkeypatch) -> None:
    import cleanup_worktree

    main, work = main_and_worktree
    monkeypatch.chdir(main)

    def boom():
        raise RuntimeError("No git worktrees found")

    # N1: remove_worktree resolves the main worktree via the fallback.
    monkeypatch.setattr(cleanup_worktree, "_main_worktree_or_fallback", boom)
    error = cleanup_worktree.remove_worktree(work)
    assert error is not None and "Could not determine main worktree" in error
    assert work.exists()


def test_plain_removal_refuses_the_main_checkout(
    main_and_worktree, monkeypatch, capsys
) -> None:
    """M1: the removal path is guarded by remove_worktree."""
    main, work = main_and_worktree
    monkeypatch.chdir(main)
    out = _run_main(monkeypatch, capsys, ["--work-dir", str(main), "--issue", "77", "--force"])
    assert out["status"] == "error"
    assert main.exists() and (main / ".git").exists()


# --- N2: main-worktree fallback resolves from the script's own location ------


def test_main_worktree_or_fallback_uses_script_location(monkeypatch) -> None:
    """N2: when the cwd lookup fails, the fallback anchors at this script's repo."""
    import cleanup_worktree

    def boom():
        raise RuntimeError("cwd gone")

    monkeypatch.setattr(cleanup_worktree, "get_main_worktree", boom)
    result = cleanup_worktree._main_worktree_or_fallback()
    assert result.exists()


def test_main_worktree_or_fallback_reraises_when_both_fail(monkeypatch) -> None:
    """N2: if the fallback listing also fails, the original error propagates."""
    import cleanup_worktree

    def boom():
        raise RuntimeError("boom-original")

    monkeypatch.setattr(cleanup_worktree, "get_main_worktree", boom)
    real_run = subprocess.run

    def fake_run(cmd, *a, **k):
        if "worktree" in cmd and "list" in cmd:
            return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="fatal")
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(cleanup_worktree.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="boom-original"):
        cleanup_worktree._main_worktree_or_fallback()


# --- N5: _registered_branch compares resolved paths -------------------------


def test_registered_branch_resolves_symlinked_paths(main_and_worktree, tmp_path) -> None:
    """N5: a path reaching the worktree through a symlink still matches its
    registration (byte-different string, same resolved directory)."""
    import cleanup_worktree

    main, work = main_and_worktree
    alias = tmp_path / "alias"
    alias.symlink_to(work.parent)  # alias -> <repo>-worktrees
    via_link = alias / work.name
    assert str(via_link) != str(work)
    kind, branch = cleanup_worktree._registered_branch(main, via_link)
    assert kind == "branch" and branch == "QS_77"


# --- S4 (#04): leftover dir from a partially failed remove is retryable --------


def test_leftover_dir_after_failed_remove_is_cleaned_on_retry(
    main_and_worktree, monkeypatch, capsys
) -> None:
    """S4 (#04): a partially failed ``git worktree remove`` can drop the
    registration (and its admin dir) yet leave the worktree directory — with its
    ``.git`` file — behind. A re-run recognises that leftover via its ``.git``
    file's gitdir and removes it (no ``git worktree remove``).

    The leftover state is built deterministically (M1 #06): relying on git's
    partial-failure order — which subdir it deletes before hitting a locked one —
    is platform- and version-dependent (macOS kept ``.git``, the Linux CI runner
    deleted it first), so instead we save the ``.git`` file, run a real successful
    ``git worktree remove --force``, then recreate exactly the surviving state."""
    import cleanup_worktree

    main, work = main_and_worktree
    monkeypatch.chdir(main)
    # Save the worktree's .git file, then remove the worktree for real. This
    # succeeds and prunes both the admin dir and the directory itself.
    saved_dotgit = (work / ".git").read_text()
    subprocess.run(
        ["git", "-C", str(main), "worktree", "remove", str(work), "--force"],
        check=True,
        capture_output=True,
    )
    common = cleanup_worktree._git_common_dir(main)
    assert common is not None
    admin = Path(common) / "worktrees" / "QS_77"
    # Recreate exactly the leftover a partial failure would leave: the directory
    # with its original .git file plus a content file, registration dropped and
    # admin dir gone.
    work.mkdir(parents=True, exist_ok=True)
    (work / ".git").write_text(saved_dotgit)
    (work / "leftover.txt").write_text("x\n")
    assert cleanup_worktree._registered_branch(main, work)[0] == "absent"
    assert not admin.exists()
    # The re-run proves the leftover is ours and removes it (no git worktree remove).
    out = _run_main(monkeypatch, capsys, ["--work-dir", str(work), "--issue", "77", "--force"])
    assert out["status"] == "removed", out
    assert not work.exists()


def test_absent_leftover_with_foreign_gitdir_is_refused(
    main_and_worktree, monkeypatch, capsys
) -> None:
    """S4 (#04): an 'absent' dir whose ``.git`` gitdir points into another repo is
    not ours — refuse and leave it (and its contents) intact."""
    import cleanup_worktree

    main, work = main_and_worktree
    monkeypatch.chdir(main)
    subprocess.run(
        ["git", "-C", str(main), "worktree", "remove", str(work), "--force"],
        check=True,
        capture_output=True,
    )
    work.mkdir(parents=True, exist_ok=True)
    other = main.parent / "elsewhere"
    (work / ".git").write_text(f"gitdir: {other}/.git/worktrees/QS_77\n")
    (work / "keep.txt").write_text("keep\n")
    error = cleanup_worktree.remove_worktree(work)
    assert error is not None and "not a registered linked worktree" in error
    assert work.exists() and (work / "keep.txt").exists()


def test_abandoned_gitdir_rejects_a_missing_and_a_directory_dotgit(
    main_and_worktree, tmp_path
) -> None:
    """S4 (#04): the ownership proof rejects a missing ``.git`` and a ``.git``
    *directory* (a clone / main checkout), and accepts only a matching gitdir file."""
    import cleanup_worktree

    main, _work = main_and_worktree
    # missing .git
    bare = tmp_path / "bare"
    bare.mkdir()
    assert cleanup_worktree._abandoned_worktree_gitdir(main, bare) is False
    # a .git directory (a clone)
    clone = tmp_path / "clone"
    clone.mkdir()
    (clone / ".git").mkdir()
    assert cleanup_worktree._abandoned_worktree_gitdir(main, clone) is False
    # a matching gitdir file resolves into this repo's worktrees dir AND its
    # admin dir is gone (a genuine leftover, S1 #05) → accepted
    common = cleanup_worktree._git_common_dir(main)
    assert common is not None
    ours = tmp_path / "ours"
    ours.mkdir()
    (ours / ".git").write_text(f"gitdir: {common}/worktrees/QS_gone\n")  # admin dir pruned
    assert cleanup_worktree._abandoned_worktree_gitdir(main, ours) is True


# --- S1 (#05): a plain-``mv``'d worktree keeps a live admin dir → refuse -------


def test_mvd_worktree_with_live_admin_dir_is_refused(
    main_and_worktree, monkeypatch, capsys
) -> None:
    """S1 (#05): a worktree relocated with plain ``mv`` (not ``git worktree move``)
    keeps a *live* admin dir registered under its old path. Its new path looks
    unregistered ('absent') and its ``.git`` gitdir still resolves under this
    repo's ``worktrees/``, so the #04 proof passed and would rmtree it. The admin
    dir still existing must now refuse it, preserving its uncommitted work."""
    main, work = main_and_worktree
    monkeypatch.chdir(main)
    (work / "wip.txt").write_text("precious\n")  # uncommitted work we must not lose
    moved = work.parent / "QS_77_moved"
    work.rename(moved)  # plain mv: <common>/worktrees/QS_77 admin dir stays live
    # sanity: the moved path is unregistered, its .git still points into our repo
    assert cleanup_worktree_module()._registered_branch(main, moved)[0] == "absent"
    out = _run_main(
        monkeypatch, capsys, ["--work-dir", str(moved), "--issue", "77", "--force"]
    )
    assert out["status"] == "error"
    assert moved.exists() and (moved / "wip.txt").read_text() == "precious\n"


def cleanup_worktree_module():
    import cleanup_worktree

    return cleanup_worktree


def test_abandoned_gitdir_rejects_a_live_admin_dir(main_and_worktree, tmp_path) -> None:
    """S1 (#05): a matching gitdir whose admin dir still EXISTS (a moved/copied
    worktree, not a leftover) is refused — only a leftover whose admin dir git
    already deleted is accepted."""
    import cleanup_worktree

    main, _work = main_and_worktree
    common = cleanup_worktree._git_common_dir(main)
    assert common is not None
    live = tmp_path / "live"
    live.mkdir()
    (live / ".git").write_text(f"gitdir: {common}/worktrees/QS_77\n")  # QS_77 admin dir is live
    assert cleanup_worktree._abandoned_worktree_gitdir(main, live) is False


# --- S2 (#05): unit tests for the #04 defensive branches ----------------------


def test_leftover_rmtree_failure_is_reported(main_and_worktree, monkeypatch) -> None:
    """S2 (#05): the S4 leftover path reports an rmtree failure instead of
    swallowing it (``remove_worktree`` lines ~128-132)."""
    import cleanup_worktree

    main, work = main_and_worktree
    monkeypatch.chdir(main)
    monkeypatch.setattr(cleanup_worktree, "_registered_branch", lambda mw, wd: ("absent", None))
    monkeypatch.setattr(cleanup_worktree, "_abandoned_worktree_gitdir", lambda mw, wd: True)
    monkeypatch.setattr(cleanup_worktree, "_prune_worktrees", lambda mw: None)

    def boom(*_a, **_k):
        raise OSError("locked subtree")

    monkeypatch.setattr(cleanup_worktree.shutil, "rmtree", boom)
    error = cleanup_worktree.remove_worktree(work)
    assert error is not None and "shutil.rmtree failed" in error and "locked subtree" in error
    assert work.exists()


def test_git_common_dir_is_none_on_failure(main_and_worktree, monkeypatch) -> None:
    """S2 (#05): ``_git_common_dir`` returns None when rev-parse exits non-zero
    (line ~327)."""
    import cleanup_worktree

    main, _work = main_and_worktree
    real_run = subprocess.run

    def fake_run(cmd, *a, **k):
        if cmd[:1] == ["git"] and "rev-parse" in cmd and "--git-common-dir" in cmd:
            return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="fatal")
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(cleanup_worktree.subprocess, "run", fake_run)
    assert cleanup_worktree._git_common_dir(main) is None


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0,
    reason="root can read a 000 file, so the unreadable-.git branch can't be provoked",
)
def test_abandoned_gitdir_rejects_an_unreadable_dotgit(main_and_worktree, tmp_path) -> None:
    """S2 (#05): an unreadable ``.git`` file returns False (lines ~347-349)."""
    import cleanup_worktree

    main, _work = main_and_worktree
    d = tmp_path / "unreadable"
    d.mkdir()
    dotgit = d / ".git"
    dotgit.write_text("gitdir: /somewhere\n")
    os.chmod(dotgit, 0o000)
    try:
        assert cleanup_worktree._abandoned_worktree_gitdir(main, d) is False
    finally:
        os.chmod(dotgit, 0o644)


def test_abandoned_gitdir_rejects_missing_empty_and_relative_gitdir(
    main_and_worktree, tmp_path
) -> None:
    """S2 (#05): a ``.git`` file with no ``gitdir:`` line (line ~353), an empty
    value (line ~356) and a relative gitdir resolved against work_dir (line ~359)
    all return False."""
    import cleanup_worktree

    main, _work = main_and_worktree
    no_line = tmp_path / "no_line"
    no_line.mkdir()
    (no_line / ".git").write_text("something: else\n")
    assert cleanup_worktree._abandoned_worktree_gitdir(main, no_line) is False

    empty = tmp_path / "empty"
    empty.mkdir()
    (empty / ".git").write_text("gitdir:   \n")
    assert cleanup_worktree._abandoned_worktree_gitdir(main, empty) is False

    relative = tmp_path / "relative"
    relative.mkdir()
    (relative / ".git").write_text("gitdir: ../elsewhere/.git/worktrees/QS_1\n")
    assert cleanup_worktree._abandoned_worktree_gitdir(main, relative) is False


def test_abandoned_gitdir_false_when_common_dir_is_none(
    main_and_worktree, tmp_path, monkeypatch
) -> None:
    """S2 (#05): with a valid absolute gitdir but no resolvable common dir, the
    proof returns False (line ~362)."""
    import cleanup_worktree

    main, _work = main_and_worktree
    d = tmp_path / "ok"
    d.mkdir()
    (d / ".git").write_text("gitdir: /abs/repo/.git/worktrees/QS_1\n")
    monkeypatch.setattr(cleanup_worktree, "_git_common_dir", lambda mw: None)
    assert cleanup_worktree._abandoned_worktree_gitdir(main, d) is False


def test_task_path_prune_exception_is_swallowed(main_and_worktree, monkeypatch, capsys) -> None:
    """S2 (#05): the N2 task-path prune swallows a main-worktree resolution error
    and still reports ``removed`` (lines ~587-588)."""
    import shutil

    import cleanup_worktree

    main, work = main_and_worktree
    monkeypatch.chdir(main)

    def fake_remove(wd):
        shutil.rmtree(wd)  # dir really gone; registration left stale
        return "git worktree remove hiccup"

    monkeypatch.setattr(cleanup_worktree, "remove_worktree", fake_remove)

    def boom():
        raise RuntimeError("no main worktree")

    monkeypatch.setattr(cleanup_worktree, "_main_worktree_or_fallback", boom)
    out = _run_main(monkeypatch, capsys, ["--work-dir", str(work), "--issue", "77", "--force"])
    assert out["status"] == "removed"
    assert out["worktree_remove_error"] == "git worktree remove hiccup"


# --- S5 (#04): coverage for the newly reachable branches ----------------------


def test_registered_branch_reports_unreadable_when_list_fails(
    main_and_worktree, monkeypatch
) -> None:
    """S5: a failing ``git worktree list --porcelain`` maps to 'unreadable'."""
    import cleanup_worktree

    main, work = main_and_worktree
    real_run = subprocess.run

    def fake_run(cmd, *a, **k):
        if cmd[:1] == ["git"] and "worktree" in cmd and "list" in cmd:
            return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="fatal")
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(cleanup_worktree.subprocess, "run", fake_run)
    kind, branch = cleanup_worktree._registered_branch(main, work)
    assert kind == "unreadable" and branch is None


def test_remove_worktree_reports_a_git_remove_failure_with_dir_present(
    main_and_worktree, monkeypatch
) -> None:
    """S5: git worktree remove fails and the dir is still present — the error is
    returned (the rmtree fallback also fails), nothing silently dropped."""
    import cleanup_worktree

    main, work = main_and_worktree
    monkeypatch.chdir(main)
    real_run = subprocess.run

    def fake_run(cmd, *a, **k):
        if cmd[:1] == ["git"] and "worktree" in cmd and "remove" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="fatal: cannot remove")
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(cleanup_worktree.subprocess, "run", fake_run)

    def failing_rmtree(*_a, **_k):
        raise OSError("nope")

    monkeypatch.setattr(cleanup_worktree.shutil, "rmtree", failing_rmtree)
    error = cleanup_worktree.remove_worktree(work)
    assert error is not None
    assert "cannot remove" in error and "rmtree failed" in error
    assert work.exists()


# --- N1 (#04): the live paths use the main-worktree fallback -------------------


def test_remove_worktree_resolves_main_via_fallback(main_and_worktree, monkeypatch) -> None:
    """N1: remove_worktree resolves the main worktree via
    ``_main_worktree_or_fallback`` (not ``get_main_worktree`` directly), so a cwd
    inside the removed worktree doesn't break resolution."""
    import cleanup_worktree

    main, work = main_and_worktree
    monkeypatch.chdir(main)

    def boom():
        raise RuntimeError("cwd gone")

    monkeypatch.setattr(cleanup_worktree, "get_main_worktree", boom)
    monkeypatch.setattr(cleanup_worktree, "_main_worktree_or_fallback", lambda: main)
    error = cleanup_worktree.remove_worktree(work)
    assert error is None
    assert not work.exists()


# --- N2 (#04): task path — rmtree succeeded but remove_worktree flagged error --


def test_removal_error_with_dir_gone_reports_removed_task_path(
    main_and_worktree, monkeypatch, capsys
) -> None:
    """N2 (#04): when remove_worktree reports an error but the dir is actually
    gone, prune the stale registration and report ``removed`` with the error
    noted."""
    import shutil

    import cleanup_worktree

    main, work = main_and_worktree
    monkeypatch.chdir(main)

    def fake_remove(wd):
        shutil.rmtree(wd)  # the dir really is gone, registration left stale
        return "git worktree remove hiccup"

    monkeypatch.setattr(cleanup_worktree, "remove_worktree", fake_remove)
    out = _run_main(monkeypatch, capsys, ["--work-dir", str(work), "--issue", "77", "--force"])
    assert out["status"] == "removed"
    assert out["worktree_remove_error"] == "git worktree remove hiccup"
    # the stale registration was pruned
    listing = _git(main, "worktree", "list", "--porcelain")
    assert str(work) not in listing
