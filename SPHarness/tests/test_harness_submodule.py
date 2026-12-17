"""``harness_submodule.py``: what a tree's ``SPHarness/`` is, what it holds, and how it is brought up to date."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._sample import SAMPLE_BASE, HarnessOrigin, Sample, make_sample, make_submodule, write_files

NAME = "SPHarness"
COMMAND = "git submodule update --init SPHarness"


@pytest.fixture
def hs() -> Any:
    import harness_submodule  # type: ignore[import-not-found]

    return harness_submodule


@pytest.fixture
def plain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Sample:
    """The sample whose ``SPHarness/`` is a directory."""
    return make_sample(tmp_path / "sample", monkeypatch, files={"SPHarness/tool.py": "VERSION = 1\n"})


@pytest.fixture
def harness(plain: Sample) -> HarnessOrigin:
    """``plain``, its ``SPHarness/`` made a submodule."""
    return make_submodule(plain.root, plain.main)


def _recorded(sample: Sample) -> str:
    return sample.git("ls-files", "-s", NAME).stdout.split()[1]


def _record(sample: Sample) -> None:
    """The project records the commit checked out in its submodule."""
    sample.git("add", NAME)
    sample.git("commit", "-q", "-m", "move the harness")


# --------------------------------------------------------------------------- #
# What it is
# --------------------------------------------------------------------------- #


def test_a_directory_is_no_submodule(hs: Any, plain: Sample) -> None:
    """Nothing to count, nothing to bring, nothing to say."""
    assert hs.recorded(plain.main) is None
    assert hs.recorded(plain.main, "HEAD") is None
    assert not hs.is_submodule(plain.main)
    assert hs.unpublished(plain.main, head="HEAD", base="HEAD") == 0
    assert hs.update(plain.main) is None
    assert hs.off_record(plain.main) is None


def test_the_index_and_a_commit_say_which_commit_is_recorded(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    first = harness.git("rev-parse", "HEAD")
    second = harness.version({"tool.py": "VERSION = 2\n"})
    assert hs.is_submodule(plain.main)
    assert hs.recorded(plain.main) == hs.recorded(plain.main, "HEAD") == hs.checked_out(plain.main) == first
    assert hs.recorded(plain.main, "HEAD~1") is None  # a directory there
    harness.git("pull", "-q", "origin", SAMPLE_BASE, cwd=plain.main / NAME)
    assert (hs.recorded(plain.main), hs.checked_out(plain.main)) == (first, second)
    plain.git("add", NAME)
    assert (hs.recorded(plain.main), hs.recorded(plain.main, "HEAD")) == (second, first)


def test_an_empty_directory_has_no_commit(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    """Git, asked there, would answer for the project."""
    empty = plain.root / "empty"
    plain.git("worktree", "add", "-q", str(empty), "-b", "empty")
    assert list((empty / NAME).iterdir()) == []
    assert hs.recorded(empty) == _recorded(plain)
    assert hs.checked_out(empty) is None
    assert hs.unpublished(empty, head="HEAD", base=f"origin/{SAMPLE_BASE}") == 0
    assert COMMAND in hs.off_record(empty)


def test_an_empty_directory_cannot_tell_where_another_commit_is(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    """It counts, published or not: a doubt blocks; and the words say that the directory is empty."""
    harness.recorded_elsewhere(harness.version({"tool.py": "VERSION = 2\n"}))
    plain.git("fetch", "-q", "origin")
    empty = plain.root / "empty"
    plain.git("worktree", "add", "-q", str(empty), "-b", "empty", f"origin/{SAMPLE_BASE}")
    assert hs.unpublished(empty, head="HEAD", base="HEAD~1") == 1
    assert hs.is_empty(empty) and not hs.is_empty(plain.main)
    assert hs.describe(empty, 1).startswith("SPHarness/, which is empty")
    assert hs.describe(plain.main, 1) == "1 commit(s) inside SPHarness/ that are on no branch of its origin"


def test_a_tree_git_cannot_read(hs: Any, tmp_path: Path) -> None:
    """The one who counts work is told; the one who only asks which case it is takes it for a directory."""
    with pytest.raises(hs.GitError, match="not a git repository"):
        hs.recorded(tmp_path)
    with pytest.raises(hs.GitError):
        hs.recorded(tmp_path, "HEAD")
    assert not hs.is_submodule(tmp_path)


def test_without_git_it_is_a_directory(hs: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    assert not hs.is_submodule(tmp_path)


def test_a_submodule_git_cannot_read(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    (plain.main / NAME / ".git").write_text("gitdir: ../nowhere\n", encoding="utf-8")
    with pytest.raises(hs.GitError):
        hs.checked_out(plain.main)
    with pytest.raises(hs.GitError):
        hs.unpublished(plain.main, head="HEAD", base="HEAD")
    warning = hs.update(plain.main)
    assert not warning.done and COMMAND in warning.text


# --------------------------------------------------------------------------- #
# The commits on no branch of its origin
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("work", "count"),
    [("none", 0), ("detached", 1), ("branch", 1), ("stash", 2), ("two stashes", 4), ("edited", 0)],
)
def test_the_commits_made_inside_are_counted(
    hs: Any, plain: Sample, harness: HarnessOrigin, work: str, count: int
) -> None:
    """A stash is two commits: the files, and the index. An edited file is none: the project's status shows it."""
    inside = plain.main / NAME
    if work == "branch":
        harness.git("checkout", "-q", "-b", "mine", cwd=inside)
    if work in ("detached", "branch"):
        harness.commit_inside(plain.main)
    if work == "branch":
        harness.git("checkout", "-q", "--detach", "HEAD~1", cwd=inside)
    for number in range({"stash": 1, "two stashes": 2, "edited": 1}.get(work, 0)):
        (inside / "tool.py").write_text(f"VERSION = {number + 5}\n", encoding="utf-8")
        if work != "edited":
            # Staged, so that the two commits of each stash are its own.
            harness.git("add", "tool.py", cwd=inside)
            harness.git("stash", "-q", cwd=inside)
    assert hs.unpublished(plain.main, head="HEAD", base="HEAD") == count


def test_a_commit_pushed_from_elsewhere_is_found_by_a_fetch(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    inside = plain.main / NAME
    commit = harness.commit_inside(plain.main)
    assert hs.unpublished(plain.main, head="HEAD", base="HEAD") == 1
    harness.git("fetch", "-q", str(inside), commit)
    harness.git("push", "-q", "origin", f"{commit}:refs/heads/theirs")
    harness.gone()
    assert hs.unpublished(plain.main, head="HEAD", base="HEAD") == 1  # a failed fetch keeps the first answer
    harness.back()
    assert hs.unpublished(plain.main, head="HEAD", base="HEAD") == 0


def test_nothing_to_doubt_fetches_nothing(
    hs: Any, plain: Sample, harness: HarnessOrigin, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The finish reads every 15 seconds while it waits for CI."""
    calls: list[str] = []
    real = hs.run_git

    def run_git(args: list[str], **kwargs: Any) -> Any:
        calls.extend(args)
        return real(args, **kwargs)

    monkeypatch.setattr(hs, "run_git", run_git)
    assert hs.unpublished(plain.main, head="HEAD", base="HEAD") == 0
    assert calls and "fetch" not in calls


def test_what_the_base_records_is_no_work_of_the_task(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    """A commit on no branch any more, that the base records, never counts, nor the ones before it; one made on it
    does."""
    inside = plain.main / NAME
    harness.version({"a.py": "a\n"}, branch="side")
    pinned = harness.version({"b.py": "b\n"}, branch="side")
    harness.git("fetch", "-q", "origin", "side", cwd=inside)
    harness.git("checkout", "-q", pinned, cwd=inside)
    _record(plain)
    harness.drop("side")
    harness.git("fetch", "-q", "--prune", "origin", cwd=inside)
    assert hs.unpublished(plain.main, head="HEAD", base="HEAD") == 0
    assert hs.unpublished(plain.main, head="HEAD", base="HEAD~1") == 2
    harness.commit_inside(plain.main)
    assert hs.unpublished(plain.main, head="HEAD", base="HEAD") == 1


def test_a_recorded_commit_that_is_not_here_counts(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    """The worktree is behind the head, which records a commit made in another checkout and never pushed; the same one,
    recorded by the base, does not count."""
    other = plain.root / "other"
    plain.git("clone", "-q", "--recurse-submodules", str(plain.origin), str(other), cwd=plain.root)
    harness.commit_inside(other)
    plain.git("commit", "-q", "-a", "-m", "theirs", cwd=other)
    plain.git("push", "-q", cwd=other)
    plain.git("fetch", "-q", "--no-recurse-submodules", "origin")
    head = f"origin/{SAMPLE_BASE}"
    assert hs.unpublished(plain.main, head=head, base="HEAD") == 1
    assert hs.unpublished(plain.main, head=head, base=head) == 0
    # Pushed to its origin since, it counts no more.
    harness.git("push", "-q", "origin", "HEAD:refs/heads/theirs", cwd=other / NAME)
    assert hs.unpublished(plain.main, head=head, base="HEAD") == 0


def test_an_unknown_base_excludes_nothing(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    harness.commit_inside(plain.main)
    _record(plain)
    assert hs.unpublished(plain.main, head="HEAD", base=None) == 1


# --------------------------------------------------------------------------- #
# Bringing it to the recorded commit
# --------------------------------------------------------------------------- #


def _behind(plain: Sample, harness: HarnessOrigin) -> tuple[str, str]:
    """The index records a new version, the files are the old one's, as after a merge: ``(old, new)``."""
    inside = plain.main / NAME
    old = harness.git("rev-parse", "HEAD", cwd=inside)
    new = harness.version({"tool.py": "VERSION = 2\n"})
    plain.git("update-index", "--cacheinfo", f"160000,{new},{NAME}")
    plain.git("commit", "-q", "-m", "move the harness")
    return old, new


def test_the_files_follow_the_recorded_commit(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    old, new = _behind(plain, harness)
    brought = hs.update(plain.main)
    assert brought.done and new[:10] in brought.text
    assert hs.checked_out(plain.main) == new
    assert (plain.main / NAME / "tool.py").read_text(encoding="utf-8") == "VERSION = 2\n"
    assert hs.update(plain.main) is None  # nothing more to do


@pytest.mark.parametrize("gone", [False, True])
def test_an_empty_directory_is_filled(hs: Any, plain: Sample, harness: HarnessOrigin, gone: bool) -> None:
    """So is one that was removed by hand."""
    plain.git("submodule", "--quiet", "deinit", "-f", NAME)
    if gone:
        (plain.main / NAME).rmdir()
    assert hs.checked_out(plain.main) is None
    assert hs.update(plain.main).done
    assert (plain.main / NAME / "tool.py").is_file()


def test_another_published_commit_is_moved(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    """Checked out by hand, or left behind by an update that failed."""
    old, new = _behind(plain, harness)
    other = harness.version({"tool.py": "VERSION = 3\n"})
    harness.git("fetch", "-q", "origin", cwd=plain.main / NAME)
    harness.git("checkout", "-q", other, cwd=plain.main / NAME)
    assert hs.update(plain.main).done
    assert hs.checked_out(plain.main) == new


def _unfilled(harness: HarnessOrigin, inside: Path) -> None:
    """``inside`` as git leaves it when it stops between the clone and the checkout: its ``.git``, and nothing else."""
    (Path(harness.git("rev-parse", "--absolute-git-dir", cwd=inside)) / "index").unlink()
    for path in inside.iterdir():
        if path.name != ".git":
            shutil.rmtree(path) if path.is_dir() else path.unlink()


def test_a_fill_that_failed_after_the_clone_is_finished_by_the_next_one(
    hs: Any, plain: Sample, harness: HarnessOrigin
) -> None:
    """Git lists every file of the clone as deleted: they are no work of the user's."""
    inside = plain.main / NAME
    pinned = harness.version({"tool.py": "VERSION = 2\n"}, branch="side")
    plain.git("update-index", "--cacheinfo", f"160000,{pinned},{NAME}")
    plain.git("commit", "-q", "-m", "move the harness")
    harness.forget("side")
    plain.git("submodule", "--quiet", "deinit", "-f", NAME)
    shutil.rmtree(plain.main / ".git" / "modules" / NAME)
    assert not hs.update(plain.main).done
    assert [path.name for path in inside.iterdir()] == [".git"]
    harness.git("push", "-q", "origin", "side")
    brought = hs.update(plain.main)
    assert brought.done, brought.text
    assert (inside / "tool.py").read_text(encoding="utf-8") == "VERSION = 2\n"
    assert plain.git("status", "--porcelain").stdout == ""


def test_a_clone_already_at_the_recorded_commit_gets_its_files(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    """Git alone finds nothing to do there."""
    inside = plain.main / NAME
    _unfilled(harness, inside)
    plain.git("submodule", "update", "--init", NAME)
    assert not (inside / "tool.py").exists()
    assert hs.update(plain.main).done
    assert (inside / "tool.py").is_file()
    assert hs.update(plain.main) is None


def test_a_commit_made_inside_still_stops_an_unfilled_submodule(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    commit = harness.commit_inside(plain.main)
    _unfilled(harness, plain.main / NAME)
    left = hs.update(plain.main)
    assert not left.done
    assert "it holds 1 commit(s) that are on no branch of its origin: push" in left.text
    assert hs.checked_out(plain.main) == commit


@pytest.mark.parametrize("work", ["edited", "new file", "commit"])
def test_work_is_left_as_it_is(hs: Any, plain: Sample, harness: HarnessOrigin, work: str) -> None:
    """The warning says to save it before the command, which takes an unpublished commit out of sight."""
    old, _ = _behind(plain, harness)
    inside = plain.main / NAME
    if work == "commit":
        harness.commit_inside(plain.main)
    else:
        (inside / ("tool.py" if work == "edited" else "new.py")).write_text("mine\n", encoding="utf-8")
    before = harness.git("rev-parse", "HEAD", cwd=inside), harness.git("status", "--porcelain", cwd=inside)
    left = hs.update(plain.main)
    assert not left.done
    assert ("1 commit(s) that are on no branch of its origin" if work == "commit" else "1 file(s) not committed") in (
        left.text
    )
    assert left.text.index("push" if work == "commit" else "commit or drop") < left.text.index(COMMAND)
    assert before == (harness.git("rev-parse", "HEAD", cwd=inside), harness.git("status", "--porcelain", cwd=inside))


@pytest.mark.parametrize("moves", [1, 2])
def test_what_the_project_recorded_once_is_no_work(hs: Any, plain: Sample, harness: HarnessOrigin, moves: int) -> None:
    """On no branch of its origin any more, but the project had recorded it, just before or earlier: a checkout that an
    earlier update left behind is repaired."""
    inside = plain.main / NAME
    pinned = harness.version({"a.py": "a\n"}, branch="side")
    harness.git("fetch", "-q", "origin", "side", cwd=inside)
    harness.git("checkout", "-q", pinned, cwd=inside)
    _record(plain)
    harness.drop("side")
    harness.git("fetch", "-q", "--prune", "origin", cwd=inside)
    for number in range(moves):
        new = harness.version({"tool.py": f"VERSION = {number + 2}\n"})
        plain.git("update-index", "--cacheinfo", f"160000,{new},{NAME}")
        plain.git("commit", "-q", "-m", "move the harness")
    assert hs.checked_out(plain.main) == pinned
    assert hs.update(plain.main).done
    assert hs.checked_out(plain.main) == new


def test_a_failed_update_says_what_git_said_and_the_command(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    old, _ = _behind(plain, harness)
    harness.gone()
    failed = hs.update(plain.main)
    assert not failed.done
    assert failed.text.endswith(f"run: {COMMAND}")
    assert hs.checked_out(plain.main) == old
    harness.back()
    assert hs.update(plain.main).done  # the next one repairs it


# --------------------------------------------------------------------------- #
# A directory that became a submodule
# --------------------------------------------------------------------------- #

REPLACE = f"rm -rf {NAME} && {COMMAND}"


def _replaced(plain: Sample, leftovers: dict[str, str]) -> Path:
    """The main checkout of ``plain``, whose ``SPHarness/`` holds ``leftovers``, after the fast-forward to the commit
    that makes it a submodule; its ``SPHarness/``."""
    other = plain.root / "replaces"
    plain.git("clone", "-q", str(plain.origin), str(other), cwd=plain.root)
    make_submodule(plain.root, other)
    write_files(plain.main / NAME, leftovers)
    plain.git("pull", "-q", "--ff-only")
    return plain.main / NAME


def _files(directory: Path) -> set[str]:
    return {str(path.relative_to(directory)) for path in directory.rglob("*")}


CACHES = {"__pycache__/tool.cpython-314.pyc": "x", "scripts/launchers/__pycache__/a.cpython-314.opt-1.pyc": "x"}


@pytest.mark.parametrize("ignored", [True, False])
@pytest.mark.parametrize("left", ["caches", "empty directories", "nothing"])
def test_the_caches_of_the_directory_do_not_stop_the_submodule(
    hs: Any, plain: Sample, left: str, ignored: bool
) -> None:
    """Git removes the tracked files only, and refuses to fill a directory that is not empty."""
    if ignored:
        (plain.main / ".git" / "info" / "exclude").write_text("__pycache__/\n", encoding="utf-8")
    where = _replaced(plain, CACHES if left == "caches" else {})
    if left == "empty directories":
        (where / "scripts" / "__pycache__").mkdir(parents=True)
    if left != "nothing":
        assert plain.git("submodule", "update", "--init", NAME, check=False).returncode != 0
    brought = hs.update(plain.main)
    assert brought.done, brought.text
    assert (where / "tool.py").read_text(encoding="utf-8") == "VERSION = 1\n"
    assert plain.git("status", "--porcelain").stdout == ""
    assert not (where / "scripts").exists()
    assert hs.update(plain.main) is None


@pytest.mark.parametrize(
    "name",
    [
        "run.log",
        "scripts/notes.md",
        "scripts/__pycache__/notes.md",
        "scripts/__pycache__/sub/tool.pyc",
        "tool.pyc",
        ".DS_Store",
    ],
)
def test_another_file_is_kept_with_all_there_is_and_named(hs: Any, plain: Sample, name: str) -> None:
    """A log that git ignores, or a file among the caches: it may be the user's, and nothing at all is removed. The
    command that the text gives works."""
    (plain.main / ".git" / "info" / "exclude").write_text("*.log\n", encoding="utf-8")
    where = _replaced(plain, {**CACHES, name: "mine\n"})
    before = _files(where)
    left = hs.update(plain.main)
    assert not left.done
    assert f"it holds {name}:" in left.text
    assert "move out what you want to keep" in left.text
    assert left.text.endswith(f"then run in {plain.main}: {REPLACE}")
    assert _files(where) == before
    subprocess.run(["sh", "-c", REPLACE], cwd=plain.main, check=True, capture_output=True)
    assert (where / "tool.py").is_file()
    assert plain.git("status", "--porcelain").stdout == ""


def test_a_link_to_a_directory_is_another_file(hs: Any, plain: Sample) -> None:
    where = _replaced(plain, CACHES)
    (plain.root / "mine").mkdir()
    (where / "link").symlink_to(plain.root / "mine")
    left = hs.update(plain.main)
    assert not left.done and "it holds link:" in left.text
    assert (where / "link").is_symlink()


def test_the_first_files_are_named(hs: Any, plain: Sample) -> None:
    _replaced(plain, {f"n{number}.md": "mine\n" for number in range(7)})
    assert "it holds n0.md, n1.md, n2.md and 4 more:" in hs.update(plain.main).text


def test_a_directory_that_cannot_be_read_is_left(hs: Any, plain: Sample) -> None:
    """What it holds is not known: the same answer as for another file."""
    if os.geteuid() == 0:
        pytest.skip("root reads any directory")
    where = _replaced(plain, CACHES)
    closed = where / "scripts"
    closed.chmod(0)
    try:
        left = hs.update(plain.main)
    finally:
        closed.chmod(0o755)
    assert not left.done
    assert "could not be emptied" in left.text and left.text.endswith(REPLACE)
    assert set(CACHES) <= _files(where)


# --------------------------------------------------------------------------- #
# Off the record
# --------------------------------------------------------------------------- #


def test_the_two_ways_out_of_another_commit(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    assert hs.off_record(plain.main) is None
    _behind(plain, harness)
    said = hs.off_record(plain.main)
    assert COMMAND in said and "git add SPHarness" in said
    plain.git("add", NAME)
    assert hs.off_record(plain.main) is None


# --------------------------------------------------------------------------- #
# The fetches of the project
# --------------------------------------------------------------------------- #


def test_the_project_fetches_without_its_submodule(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    """The line of ``.gitmodules`` says it once, for every fetch: the harness's origin out of reach stops none."""
    assert hs.fetches_alone(plain.main) is None
    harness.recorded_elsewhere(harness.version({"tool.py": "VERSION = 2\n"}))
    harness.gone()
    assert plain.git("pull", "-q", check=False).returncode == 0


@pytest.mark.parametrize("value", [None, "on-demand", "true"])
def test_a_project_without_the_line_is_told_the_command(
    hs: Any, plain: Sample, harness: HarnessOrigin, value: str | None
) -> None:
    """Whatever the name of the submodule, which is not always its path."""
    path = plain.main / ".gitmodules"
    path.write_text(path.read_text(encoding="utf-8").replace('"SPHarness"', '"the harness"'), encoding="utf-8")
    key = "submodule.the harness.fetchRecurseSubmodules"
    plain.git("config", "-f", ".gitmodules", *(["--unset", key] if value is None else [key, value]))
    said = hs.fetches_alone(plain.main)
    assert said is not None
    command = said.removeprefix("run: ").split(", then")[0]
    plain.git("config", "-f", ".gitmodules", key, "false")
    assert command == f"git config -f .gitmodules '{key}' false"
    assert hs.fetches_alone(plain.main) is None


def test_a_project_without_the_file_is_told_to_write_it(hs: Any, plain: Sample, harness: HarnessOrigin) -> None:
    (plain.main / ".gitmodules").unlink()
    assert "submodule.SPHarness.fetchRecurseSubmodules" in hs.fetches_alone(plain.main)
