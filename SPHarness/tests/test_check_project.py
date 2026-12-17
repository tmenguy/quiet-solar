"""``check_project.py``: each thing a project can lack, where it is missing and where it is there."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._sample import (
    SAMPLE_BRICKS,
    SAMPLE_ENTRY_FILES,
    SAMPLE_PAGES,
    SAMPLE_SETTINGS,
    HarnessOrigin,
    Sample,
    make_sample,
    make_submodule,
)
from SPHarness.tests.conftest import write_brick, write_harness_python, write_settings

# The settings of the checked tree are the subject.
pytestmark = [pytest.mark.real_task_names, pytest.mark.real_task_base, pytest.mark.real_paths]

LABELS = ["kind:bug", "kind:feature", "target:product", "target:factory"]
FORMS = ".github/ISSUE_TEMPLATE"
RULES = "docs/project/rules.md"
VERIFY = "scripts/project/verify.sh"
SETTINGS = ".sph/settings.json"
ENVIRONMENT = "the harness's environment (.sph/venv)"


class Checked:
    """A complete project, its labels on GitHub, and the script run on it."""

    def __init__(self, sample: Sample, capsys: pytest.CaptureFixture[str]) -> None:
        self.sample = sample
        self.root = sample.main
        self.labels: Callable[[], subprocess.CompletedProcess[str]] = lambda: self.answer(LABELS)
        self._capsys = capsys

    @staticmethod
    def answer(names: list[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], 0, json.dumps([{"name": name} for name in names]), "")

    def check(self) -> tuple[int, list[str]]:
        import check_project  # type: ignore[import-not-found]

        self._capsys.readouterr()
        code = check_project.main([])
        return code, self._capsys.readouterr().out.splitlines()

    def said(self, state: str) -> list[str]:
        """The lines of one state, without it; the last line and the exit code agree with what is missing."""
        code, lines = self.check()
        missing = [line for line in lines if line.startswith("missing: ")]
        last = f"{len(missing)} missing" if missing else "nothing is missing"
        assert (code, lines[-1]) == (1 if missing else 0, last)
        return [line.split(": ", 1)[1] for line in lines[:-1] if line.startswith(f"{state}: ")]

    def put(self, path: str, text: str) -> None:
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")

    def replace(self, path: str, old: str, new: str) -> None:
        text = (self.root / path).read_text(encoding="utf-8")
        assert old in text
        self.put(path, text.replace(old, new))

    def files(self) -> dict[str, bytes]:
        return {str(path): path.read_bytes() for path in sorted(self.root.rglob("*")) if path.is_file()}


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Checked:
    import check_project  # type: ignore[import-not-found]
    import sync_project  # type: ignore[import-not-found]

    sample = make_sample(tmp_path / "sample", monkeypatch, files={**SAMPLE_BRICKS, **SAMPLE_ENTRY_FILES})
    monkeypatch.setattr(sync_project, "REPO_ROOT", sample.main)
    monkeypatch.setattr(check_project, "REPO_ROOT", sample.main)
    monkeypatch.setenv("SAMPLE_LOG", str(tmp_path / "bricks.log"))
    assert sync_project.main([]) == 0
    write_harness_python(sample.main)
    checked = Checked(sample, capsys)

    def run_gh(args: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert (args[:2], kwargs["cwd"]) == (["label", "list"], str(sample.main))
        return checked.labels()

    monkeypatch.setattr(check_project.utils, "run_gh", run_gh)
    return checked


def test_a_complete_project_lacks_nothing_and_stays_as_it_was(project: Checked, tmp_path: Path) -> None:
    before = project.files()
    assert project.said("ok") == [
        SETTINGS,
        *["docs/project/context.md", RULES, "docs/product/principles.md"],
        f"{RULES}, its sections",
        "AGENTS.md",
        "CLAUDE.md",
        *[VERIFY, *(f"scripts/project/{name}.sh" for name in ("worktree", "after_merge", "release"))],
        "what sync_project.py writes",
        *(f"{FORMS}/{lane}.yml" for lane in ("bug-factory", "bug-product", "feature-factory", "feature-product")),
        "blank issues, off",
        ENVIRONMENT,
        "the agents",
        *(f"label {name}" for name in LABELS),
    ]
    for state in ("missing", "skipped", "note"):
        assert project.said(state) == []
    assert project.files() == before
    assert not (tmp_path / "bricks.log").exists(), "the unknown verb did something"


# --------------------------------------------------------------------------- #
# The settings and the pages
# --------------------------------------------------------------------------- #


def test_missing_settings(project: Checked) -> None:
    (project.root / SETTINGS).unlink()
    assert project.said("missing") == [f"{SETTINGS} — write it, with at least project_prefix and paths"]
    assert project.said("skipped") == [f"the agents — missing: {SETTINGS}"]


@pytest.mark.parametrize(
    ("changes", "errors"),
    [
        ({"project_prefix": None, "paths": None}, ["project_prefix is missing", "paths is missing"]),
        ({"project_prefix": "1", "base_branch": "a,b"}, ["project_prefix must be", "base_branch: a base"]),
        ({"base_branch": "SMP_1", "worktrees_dir": ""}, ["worktrees_dir must be", "base_branch: "]),
        ({"project_terms": ["an SMP term"]}, ['project_terms: "an SMP term" holds SMP']),
        ({"paths": {"factory": ["SPHarness/"]}}, ["paths: factory: "]),
    ],
)
def test_each_bad_setting_is_said(project: Checked, changes: dict[str, Any], errors: list[str]) -> None:
    settings = {key: value for key, value in {**SAMPLE_SETTINGS, **changes}.items() if value is not None}
    write_settings(project.root, settings)
    missing = project.said("missing")
    assert len(missing) == len(errors), missing
    assert all(line.startswith(f"{SETTINGS} — {error}") for line, error in zip(missing, errors, strict=True)), missing


def test_settings_that_are_no_json_are_said_once(project: Checked) -> None:
    write_settings(project.root, "{")
    [line] = project.said("missing")
    assert line.startswith(f"{SETTINGS} — not valid JSON")


def test_a_key_that_the_local_settings_may_not_hold_is_said(project: Checked) -> None:
    write_settings(project.root, {"project_prefix": "AB"}, "settings.local.json")
    [line] = project.said("missing")
    assert line.startswith(".sph/settings.local.json — project_prefix cannot be set here")


@pytest.mark.parametrize("page", list(SAMPLE_PAGES))
def test_a_missing_page(project: Checked, page: str) -> None:
    (project.root / page).unlink()
    [line] = project.said("missing")
    assert line.startswith(f"{page} — write it: ")
    skipped = [f"{RULES}, its sections — {RULES} is missing"] if page == RULES else []
    assert project.said("skipped") == [*skipped, f"the agents — missing: {page}"]


def _opening(heading: str) -> str:
    return f'[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) "{heading}"'


@pytest.mark.parametrize(
    ("old", "new", "section", "said"),
    [
        ("## Lanes", "## Other", "Lanes", f"add it, opening on {_opening('Lanes')}"),
        ("## Lanes", "```\n## Lanes", "Lanes", "add it"),
        (_opening("Lanes"), f"See below.\n\n{_opening('Lanes')}", "Lanes", f"open it on {_opening('Lanes')}"),
        (_opening("Lanes"), _opening("Tests"), "Lanes", f"open it on {_opening('Lanes')}"),
        (
            "## Lanes",
            f"## Tests\n\n{_opening('Tests')}\n\n## Tests\n\n{_opening('Tests')}\n\n## Lanes",
            "Tests",
            "twice",
        ),
        ("## Lanes", "## Our habits\n\nOurs.\n\n## Lanes", "Our habits", "has no such heading"),
    ],
    ids=["absent", "in-a-fence", "late-link", "another-link", "twice", "unknown"],
)
def test_the_sections_of_the_projects_rules(project: Checked, old: str, new: str, section: str, said: str) -> None:
    project.replace(RULES, old, new)
    [line] = [line for line in project.said("missing") if line.startswith(f'{RULES}, section "{section}" — ')]
    assert said in line


def test_the_product_rules_are_the_projects_alone(project: Checked) -> None:
    project.replace(RULES, "## Lanes", "## Product rules\n\nOurs.\n\n## Lanes")
    assert project.said("missing") == []


# --------------------------------------------------------------------------- #
# The entry files
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("name", "line"),
    [("AGENTS.md", "@SPHarness/docs/method.md"), ("CLAUDE.md", "@AGENTS.md")],
    ids=["agents", "claude"],
)
@pytest.mark.parametrize("text", [None, "See {}\n", "```\n{}\n```\n"], ids=["absent", "inside-a-line", "in-a-fence"])
def test_an_entry_file_without_its_line(project: Checked, name: str, line: str, text: str | None) -> None:
    (project.root / name).unlink()
    if text is not None:
        project.put(name, text.format(line))
    assert project.said("missing") == [f"{name} — it must hold, on a line of its own: {line}"]


def test_more_than_its_line_in_claude_md_is_a_note(project: Checked) -> None:
    project.put("CLAUDE.md", "# Ours\n\n@AGENTS.md\n\nUse the plan mode.\n")
    assert project.said("missing") == []
    [note] = project.said("note")
    assert note.startswith("CLAUDE.md — it holds more than its line: instructions for every tool belong in AGENTS.md")


# --------------------------------------------------------------------------- #
# The bricks
# --------------------------------------------------------------------------- #


def test_a_missing_verify(project: Checked) -> None:
    (project.root / VERIFY).unlink()
    [line] = project.said("missing")
    assert line.startswith(f"{VERIFY} — write it: SPHarness/docs/project-scripts.md")


@pytest.mark.parametrize("code", [0, 1])
def test_a_verify_that_takes_an_unknown_verb(project: Checked, code: int) -> None:
    write_brick(project.root, "verify.sh", f"exit {code}")
    [line] = project.said("missing")
    assert line.startswith(f"{VERIFY} — an unknown verb must do nothing and exit 2") and line.endswith(f"not {code}")


@pytest.mark.parametrize("name", ["verify", "worktree", "after_merge", "release"])
def test_a_brick_that_bash_cannot_read(project: Checked, name: str) -> None:
    write_brick(project.root, f"{name}.sh", "if true; then")
    [line] = project.said("missing")
    assert line.startswith(f"scripts/project/{name}.sh — bash cannot read it: ") and "syntax error" in line


def test_an_absent_optional_brick_is_ok_and_says_what_it_means(project: Checked) -> None:
    for name in ("worktree", "after_merge", "release"):
        (project.root / "scripts" / "project" / f"{name}.sh").unlink()
    assert project.said("missing") == []
    assert [line.partition(", absent: ")[::2] for line in project.said("ok") if "absent" in line] == [
        ("scripts/project/worktree.sh", "a new worktree takes nothing from the main checkout"),
        ("scripts/project/after_merge.sh", "nothing is done after a merge"),
        ("scripts/project/release.sh", "a release is refused"),
    ]


def test_without_bash_no_brick_can_be_read(project: Checked, monkeypatch: pytest.MonkeyPatch) -> None:
    import check_project  # type: ignore[import-not-found]

    real = subprocess.run

    def run(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        if cmd[0] == "bash":
            raise FileNotFoundError(2, "No such file or directory", "bash")
        return real(cmd, *args, **kwargs)

    monkeypatch.setattr(check_project.subprocess, "run", run)
    assert [line.split(" (")[0] for line in project.said("missing")] == [
        f"scripts/project/{name}.sh — bash cannot be started"
        for name in ("verify", "worktree", "after_merge", "release")
    ]


# --------------------------------------------------------------------------- #
# What sync_project.py writes
# --------------------------------------------------------------------------- #


def test_each_difference_and_each_error_of_the_sync_is_a_thing(project: Checked) -> None:
    """A missing form is said here, and counted once."""
    left_over = ".claude/commands/sph-gone.md"
    command = (project.root / ".claude/commands/sph-release.md").read_text(encoding="utf-8")
    project.put(left_over, command.replace("sph-release.md", "sph-gone.md"))
    (project.root / FORMS / "bug-product.yml").unlink()
    project.put(".gitignore", "dist/\n")
    project.put(".github/workflows/sph-harness.yml", "name: ours\n")
    project.put(".claude/settings.json", "{")
    run = "run: python SPHarness/scripts/sync_project.py"
    missing = project.said("missing")
    assert missing[:3] == [
        f"{left_over} — the harness no longer gives it; {run}",
        f"{FORMS}/bug-product.yml — {run}",
        f".gitignore — it is not what the harness gives; {run}",
    ]
    assert [line.split(" (")[0] for line in missing[3:]] == [
        ".github/workflows/sph-harness.yml — the harness writes a file of this name, and this one does not bear its "
        "mark: move it or delete it",
        ".claude/settings.json — not valid JSON",
    ]


def test_a_file_to_commit_that_git_ignores(project: Checked) -> None:
    """A pattern that hides one, and one that another pattern shows again."""
    text = (project.root / ".gitignore").read_text(encoding="utf-8")
    hidden = [".claude/*", "!.claude/commands/", "/.sph/"]
    project.put(".gitignore", "\n".join(hidden) + "\n" + text)
    # A tracked file is never ignored.
    project.sample.git("rm", "-q", "--cached", SETTINGS)
    assert project.said("missing") == [
        ".claude/settings.json, in git — git ignores it, by .claude/* (.gitignore:1): change that pattern",
        f"{SETTINGS}, in git — git ignores it, by /.sph/ (.gitignore:3): change that pattern",
    ]
    project.sample.git("add", "-f", SETTINGS, ".claude/settings.json")
    assert project.said("missing") == []


@pytest.mark.parametrize("there", [True, False], ids=["no-repository", "no-git"])
def test_git_that_cannot_answer_is_said(project: Checked, monkeypatch: pytest.MonkeyPatch, there: bool) -> None:
    import check_project  # type: ignore[import-not-found]

    real = subprocess.run

    def run(cmd: list[str], *args: Any, **kwargs: Any) -> Any:
        if "check-ignore" not in cmd:
            return real(cmd, *args, **kwargs)
        if not there:
            raise FileNotFoundError(2, "No such file or directory", "git")
        return subprocess.CompletedProcess(cmd, 128, "", "fatal: not a git repository\nmore\n")

    monkeypatch.setattr(check_project.subprocess, "run", run)
    [line] = project.said("missing")
    said = "git cannot say it: fatal: not a git repository" if there else "git cannot be started ("
    assert line.startswith(f"what git ignores — {said}")


# --------------------------------------------------------------------------- #
# The issue forms
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("name", "text", "said"),
    [
        ("bug-product.yml", 'labels: ["kind:feature", "target:product"]\n', "kind:bug and target:product"),
        ("bug-product.yml", 'labels: ["kind:bug", "target:product", "kind:chore"]\n', "kind:bug and target:product"),
        ("bug-product.yml", "name: Bug\n", "kind:bug and target:product"),
        ("bug-product.yml", "- a list\n", "kind:bug and target:product"),
        ("bug-product.yml", "labels: 3\n", "kind:bug and target:product"),
        ("bug-product.yml", "labels: [\n", "it cannot be read: "),
        ("question.yaml", "labels: [question]\n", "its labels must declare one lane"),
    ],
)
def test_a_form_with_wrong_labels(project: Checked, name: str, text: str, said: str) -> None:
    project.put(f"{FORMS}/{name}", text)
    [line] = project.said("missing")
    assert line.startswith(f"{FORMS}/{name} — ") and said in line


@pytest.mark.parametrize("labels", ['["kind:bug", "target:factory", "area:x"]', '"kind:bug, target:factory"'])
def test_a_form_of_the_project_may_share_a_lane_and_hold_other_labels(project: Checked, labels: str) -> None:
    project.put(f"{FORMS}/ours.yml", f"labels: {labels}\n")
    project.put(f"{FORMS}/notes.md", "No form.\n")
    assert project.said("missing") == []
    assert f"{FORMS}/ours.yml" in project.said("ok")


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("blank_issues_enabled: true\n", "they are on"),
        ("contact_links: []\n", "they are on"),
        ("", "they are on"),
        ("a: [\n", "config.yml: it cannot be read"),
    ],
    ids=["on", "by-default", "empty", "unreadable"],
)
def test_blank_issues_are_a_note(project: Checked, text: str, said: str) -> None:
    project.put(f"{FORMS}/config.yml", text)
    assert project.said("missing") == []
    [note] = project.said("note")
    assert note.startswith(f"blank issues — {said}")


@pytest.mark.parametrize("built", [True, False], ids=["built", "no-environment"])
def test_a_missing_config_is_said_once(project: Checked, built: bool) -> None:
    (project.root / FORMS / "config.yml").unlink()
    if not built:
        (project.root / ".sph/venv/bin/python").unlink()
    assert [line for line in project.said("missing") if FORMS in line] == [
        f"{FORMS}/config.yml — run: python SPHarness/scripts/sync_project.py"
    ]
    assert [line for state in ("ok", "note", "skipped") for line in project.said(state) if "blank" in line] == []


# --------------------------------------------------------------------------- #
# The environment and the agents
# --------------------------------------------------------------------------- #


def test_without_the_environment_the_list_is_whole(project: Checked) -> None:
    everything = len(project.said("ok"))
    (project.root / ".sph/venv/bin/python").unlink()
    assert project.said("missing") == [f"{ENVIRONMENT} — run: python3 SPHarness/scripts/harness_env.py --setup"]
    assert project.said("skipped") == [
        f"the labels of the issue forms — {ENVIRONMENT} is missing",
        f"blank issues — {ENVIRONMENT} is missing",
        f"the agents — missing: {ENVIRONMENT}",
    ]
    # The four forms, the blank issues, the environment and the agents.
    assert len(project.said("ok")) == everything - 7


def test_an_environment_without_a_package_is_missing(project: Checked, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "yaml", None)
    [line] = project.said("missing")
    assert line.startswith(f"{ENVIRONMENT} — it lacks yaml; run: ")


def test_agents_that_cannot_be_rendered(project: Checked, monkeypatch: pytest.MonkeyPatch) -> None:
    import render_agents  # type: ignore[import-not-found]

    def fail(*args: Any, **kwargs: Any) -> None:
        raise render_agents.RenderError("a template is broken")

    monkeypatch.setattr(render_agents, "render_all", fail)
    assert project.said("missing") == ["the agents — they cannot be rendered: a template is broken"]


# --------------------------------------------------------------------------- #
# The labels on GitHub
# --------------------------------------------------------------------------- #


def test_a_missing_label_is_said_with_its_command(project: Checked) -> None:
    project.labels = lambda: project.answer(["kind:bug", "target:factory", "other"])
    assert project.said("missing") == [
        "label kind:feature — run: gh label create kind:feature",
        "label target:product — run: gh label create target:product",
    ]


def _no_gh() -> subprocess.CompletedProcess[str]:
    raise FileNotFoundError(2, "No such file or directory", "gh")


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        (
            lambda: subprocess.CompletedProcess([], 4, "", "gh: set the GH_TOKEN variable\n\nexample:\n"),
            "gh: set the GH",
        ),
        (lambda: subprocess.CompletedProcess([], 1, "", ""), "exit 1"),
        (lambda: subprocess.CompletedProcess([], 0, "not JSON", ""), "gh gave no answer that can be read"),
        (_no_gh, "gh gave no answer that can be read ([Errno 2]"),
    ],
    ids=["no-token", "silent", "no-json", "no-gh"],
)
def test_labels_are_skipped_with_the_reason_of_gh(
    project: Checked, answer: Callable[[], subprocess.CompletedProcess[str]], reason: str
) -> None:
    project.labels = answer
    assert project.said("missing") == []
    [line] = project.said("skipped")
    assert line.startswith(f"the labels of the lanes on GitHub — {reason}")


# --------------------------------------------------------------------------- #
# The harness as a submodule
# --------------------------------------------------------------------------- #

AT_THE_COMMIT = "SPHarness/, at the commit the project records"
UPDATE = "git submodule update --init SPHarness"


@pytest.fixture
def harness(project: Checked) -> HarnessOrigin:
    """The checked project, its ``SPHarness/`` made a submodule. The script under test is this repository's."""
    project.put("SPHarness/tool.py", "1\n")
    project.sample.git("add", "-A")
    project.sample.git("commit", "-q", "-m", "the harness")
    return make_submodule(project.sample.root, project.root)


def test_a_submodule_at_the_recorded_commit_is_ok(project: Checked, harness: HarnessOrigin) -> None:
    """With a directory, nothing is said of it: the list of a complete project has no such thing."""
    assert AT_THE_COMMIT in project.said("ok")
    assert project.said("missing") == []


def test_a_submodule_at_another_commit_is_said_with_the_two_ways_out(project: Checked, harness: HarnessOrigin) -> None:
    """After a merge of the base, the recorded commit moved and the files did not. The index is what counts: a task that
    moves the harness stages it."""
    commit = harness.version({"tool.py": "2\n"})
    project.sample.git("update-index", "--cacheinfo", f"160000,{commit},SPHarness")
    ways = f"{AT_THE_COMMIT} — run: {UPDATE}, or git add SPHarness when this task moves the harness"
    assert project.said("missing") == [ways]
    project.sample.git("add", "SPHarness")
    assert AT_THE_COMMIT in project.said("ok")


def test_a_submodule_fetched_with_the_project_is_said(project: Checked, harness: HarnessOrigin) -> None:
    """Without the line, a harness whose origin does not answer stops every fetch of the project."""
    thing = ".gitmodules, no fetch of SPHarness/ with the project"
    assert thing in project.said("ok")
    key = "submodule.SPHarness.fetchRecurseSubmodules"
    project.sample.git("config", "-f", ".gitmodules", "--unset", key)
    command = f"git config -f .gitmodules {key} false"
    assert project.said("missing") == [f"{thing} — run: {command}, then git add .gitmodules"]


def test_a_submodule_git_cannot_read_is_missing(project: Checked, harness: HarnessOrigin) -> None:
    project.put("SPHarness/.git", "gitdir: nowhere\n")
    [line] = [line for line in project.said("missing") if line.startswith(AT_THE_COMMIT)]
    assert "git rev-parse failed" in line
