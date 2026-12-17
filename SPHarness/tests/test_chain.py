"""The whole chain on a project that holds this harness alone.

It starts from an empty repository with ``SPHarness/`` in it, tracked: the
harness installs itself there, and the test writes what it says is missing.
Then every script runs from the sample's own copy, as a subprocess, the way
the agents run it — setup, context, render, hand-off, the pre-commit run, the
PR, one review round, the readiness verdict, the finish.
A script that read a file of the project would not find it. GitHub and
``claude`` (the conftest's fake) are executables first on ``PATH``; git is
real.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._paths import HARNESS_DOCS, HARNESS_INSTALL, HARNESS_SCRIPTS
from SPHarness.tests._sample import (
    SAMPLE_BASE,
    SAMPLE_BRICKS,
    SAMPLE_ENTRY_FILES,
    SAMPLE_NAMES,
    SAMPLE_PAGES,
    SAMPLE_PRODUCT,
    SAMPLE_SETTINGS,
    SAMPLE_TESTS,
    Sample,
    make_sample,
    write_files,
)
from SPHarness.tests.conftest import FakeClaude, write_harness_python

ISSUE = 7
PR = 8
BRANCH = SAMPLE_NAMES.branch(ISSUE)
SESSION = "abcd1234"

# A GitHub of one issue and at most one PR, kept in a JSON file; the PR's head and diff are read from the bare
# origin, and a merge moves its base there. A command it does not know fails, and is named in the log.
_FAKE_GH = f"""#!{sys.executable}
import json, os, pathlib, subprocess, sys

path = pathlib.Path(os.environ["SPH_FAKE_GH_STATE"])
state = json.loads(path.read_text(encoding="utf-8"))
args = sys.argv[1:]
issue, pr = state["issue"], state["pr"]

def git(*command):
    return subprocess.run(["git", "--git-dir", state["origin"], *command], capture_output=True, text=True, check=True).stdout

def value(flag):
    return args[args.index(flag) + 1]

def values(flag):
    return [args[i + 1] for i, arg in enumerate(args) if arg == flag]

def pull_request():
    head = "refs/heads/" + pr["headRefName"]
    return {{**pr, "headRefOid": git("rev-parse", head).strip()}} if pr["state"] == "OPEN" else pr

def answer(data):
    print(json.dumps(data))

command = " ".join(args[:2])
if command == "issue view":
    answer(issue)
elif command == "issue edit":
    removed = values("--remove-label")
    names = [label["name"] for label in issue["labels"]] + values("--add-label")
    issue["labels"] = [{{"name": name}} for name in names if name not in removed]
elif command == "issue close":
    issue["state"] = "CLOSED"
elif command == "label list":
    answer(state["labels"])
elif command == "label create":
    state["labels"].append({{"name": args[2]}})
elif command == "api graphql":
    if any("issues(" in arg for arg in args):
        answer({{"data": {{"repository": {{"issues": {{"pageInfo": {{"hasNextPage": False, "endCursor": None}}, "nodes": []}}}}}}}})
    else:
        node = {{**issue, "repository": {{"nameWithOwner": "acme/sample"}}, "labels": {{"nodes": issue["labels"]}},
                "parent": None, "blockedBy": {{"nodes": []}}}}
        answer({{"data": {{"repository": {{"issue": node}}}}}})
elif command == "repo view":
    answer({{"defaultBranchRef": {{"name": state["base"]}}}})
elif command == "pr list":
    answer([pull_request()] if pr and ("--state" in args or pr["state"] == "OPEN") else [])
elif command == "pr create":
    branch = subprocess.run(["git", "branch", "--show-current"], capture_output=True, text=True, check=True).stdout.strip()
    url = "https://github.com/acme/sample/pull/{PR}"
    state["pr"] = {{"number": {PR}, "url": url, "title": value("--title"), "body": value("--body"), "state": "OPEN",
                   "baseRefName": value("--base"), "headRefName": branch, "isDraft": False, "mergeable": "MERGEABLE",
                   "mergeStateStatus": "CLEAN", "comments": []}}
    print(url)
elif command == "pr view":
    print(pull_request()[value("--jq").removeprefix(".")]) if "--jq" in args else answer(pull_request())
elif command == "pr checks":
    answer([{{"name": "ci", "state": "SUCCESS", "bucket": "pass", "link": "https://ci"}}])
elif command == "api --paginate":  # the files of the PR, merged by then: its head is on the base
    print(git("diff", "--name-only", state["pr_base"], pr["headRefOid"]), end="")
elif command == "pr comment":
    pr["comments"].append({{"body": sys.stdin.read()}})
elif command == "pr merge":
    head = value("--match-head-commit")
    state["pr_base"] = git("rev-parse", "refs/heads/" + pr["baseRefName"]).strip()
    git("update-ref", "refs/heads/" + pr["baseRefName"], head)
    pr.update(state="MERGED", headRefOid=head)
    issue["state"] = "CLOSED"
else:
    with open(str(path) + ".unknown", "a", encoding="utf-8") as log:
        log.write(json.dumps(args) + "\\n")
    sys.exit(9)
path.write_text(json.dumps(state), encoding="utf-8")
"""

# A stand-in for the harness's tests, which the pre-commit run starts too: it logs that it ran, after the bricks.
_HARNESS_TEST = """\
import os

def test_the_harness():
    with open(os.environ["SAMPLE_LOG"], "a", encoding="utf-8") as log:
        log.write("the harness's tests\\n")
"""


class Chain:
    """The sample, its fakes, and a way to run a script of a tree's own copy of the harness."""

    def __init__(self, sample: Sample, directory: Path) -> None:
        self.sample = sample
        self.state_file = directory / "github.json"
        self.log = directory / "bricks.log"
        fakes = directory / "bin"
        fakes.mkdir()
        (fakes / "gh").write_text(_FAKE_GH, encoding="utf-8")
        (fakes / "gh").chmod(0o755)
        labels = [{"name": name} for name in ("kind:feature", "target:factory")]
        issue = {
            "number": ISSUE,
            "title": "A greeting for all",
            "body": "Say hello.",
            "state": "OPEN",
            "labels": labels,
        }
        self.state_file.write_text(
            json.dumps({"origin": str(sample.origin), "base": SAMPLE_BASE, "issue": issue, "pr": None, "labels": []}),
            encoding="utf-8",
        )
        self.env = {
            **os.environ,  # make_sample isolated git there too
            "PATH": f"{fakes}{os.pathsep}{os.environ['PATH']}",
            "SPH_FAKE_GH_STATE": str(self.state_file),
            "SAMPLE_LOG": str(self.log),
        }
        # The real directory, under the sample's git directory.
        self.env.pop("SPH_SESSIONS_DIR", None)

    @property
    def github(self) -> dict[str, Any]:
        return json.loads(self.state_file.read_text(encoding="utf-8"))

    def ran(self) -> list[str]:
        """What the bricks and the harness's tests logged since the last call."""
        lines = self.log.read_text(encoding="utf-8").splitlines() if self.log.exists() else []
        self.log.unlink(missing_ok=True)
        return lines

    def script(self, tree: Path, name: str, *args: str, stdin: str = "", code: int = 0) -> str:
        """The stdout of ``<tree>/SPHarness/scripts/<name> <args>``, run from ``tree``; it must exit ``code``."""
        result = subprocess.run(
            [sys.executable, f"SPHarness/scripts/{name}", *args],
            cwd=tree,
            env=self.env,
            input=stdin,
            capture_output=True,
            text=True,
            check=False,
        )
        unknown = Path(f"{self.state_file}.unknown")
        assert not unknown.exists(), unknown.read_text(encoding="utf-8")
        assert result.returncode == code, f"{name} {args}:\n{result.stdout}\n{result.stderr}"
        assert "Traceback" not in result.stderr, result.stderr
        return result.stdout

    def stage(self, tree: Path, agent: str) -> set[str]:
        """The staged paths of ``tree`` once the one ``git add`` line of its rendered ``agent`` has run."""
        text = (tree / ".claude" / "agents" / f"{agent}.md").read_text(encoding="utf-8")
        [line] = re.findall(r"^git add .*':\(exclude\).*$", text, re.MULTILINE)
        result = subprocess.run(
            ["bash", "-c", line], cwd=tree, env=self.env, capture_output=True, text=True, check=False
        )
        assert (result.returncode, result.stderr) == (0, ""), result.stderr
        return set(self.sample.git("diff", "--cached", "--name-only", cwd=tree).stdout.splitlines())

    def json(self, tree: Path, name: str, *args: str, stdin: str = "") -> dict[str, Any]:
        return json.loads(self.script(tree, name, *args, stdin=stdin))


@pytest.fixture
def chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_claude: FakeClaude) -> Chain:
    sample = make_sample(tmp_path / "sample", monkeypatch, empty=True)
    harness = sample.main / "SPHarness"
    for directory in (HARNESS_SCRIPTS, HARNESS_DOCS, HARNESS_INSTALL):
        shutil.copytree(directory, harness / directory.name, ignore=shutil.ignore_patterns("__pycache__"))
    write_files(harness, {"pytest.ini": "[pytest]\n", "tests/test_h.py": _HARNESS_TEST})
    sample.git("add", "-A")
    sample.git("commit", "-q", "-m", "the harness")
    sample.git("push", "-q")
    fake_claude.background(SESSION)
    return Chain(sample, tmp_path)


def _missing(report: str) -> dict[str, str]:
    """Each thing that the report of ``check_project.py`` says missing, with what to do."""
    lines = [line.removeprefix("missing: ") for line in report.splitlines() if line.startswith("missing: ")]
    assert report.splitlines()[-1] == (f"{len(lines)} missing" if lines else "nothing is missing")
    return {thing: what for thing, _, what in (line.partition(" — ") for line in lines)}


def _install(chain: Chain) -> None:
    """The harness in the sample, as ``SPHarness/docs/install.md`` says: the environment, the sync, then what the check
    asks for."""
    import sync_project  # type: ignore[import-not-found]

    main = chain.sample.main
    given = set(sync_project.written_paths(HARNESS_INSTALL))
    labels = {f"label {name}" for name in ("kind:bug", "kind:feature", "target:product", "target:factory")}
    own = {".sph/settings.json", *SAMPLE_PAGES, *SAMPLE_ENTRY_FILES, "scripts/project/verify.sh", *labels}
    environment = "the harness's environment (.sph/venv)"
    assert _missing(chain.script(main, "check_project.py", code=1)).keys() == own | given | {environment}

    write_harness_python(main)
    written = chain.script(main, "sync_project.py").splitlines()
    assert sorted(written) == sorted(f"written: {path}" for path in given)
    asked = _missing(chain.script(main, "check_project.py", code=1))
    assert asked.keys() == own

    files = {
        ".sph/settings.json": json.dumps(SAMPLE_SETTINGS, indent=2) + "\n",
        **SAMPLE_PAGES,
        **SAMPLE_ENTRY_FILES,
        **SAMPLE_BRICKS,
        # The rest of the project: its product, and its other listed paths; `tools/`, one of its factory paths, exists
        # nowhere.
        "README.md": "The sample project.\n",
        f"{SAMPLE_PRODUCT}/__init__.py": "",
        "build.cfg": "[build]\n",
        f"{SAMPLE_TESTS}/test_build.py": "",
        f"{SAMPLE_TESTS}/test_sample.py": "",
        ".gitignore": (main / ".gitignore").read_text(encoding="utf-8") + ".pytest_cache/\nlocal.txt\n",
    }
    write_files(main, {**files, "local.txt": "not tracked\n"})
    for label in labels:
        subprocess.run(["bash", "-c", asked[label].removeprefix("run: ")], cwd=main, env=chain.env, check=True)
    report = chain.script(main, "check_project.py")
    assert _missing(report) == {}
    assert "skipped: " not in report and "note: " not in report
    chain.sample.git("add", "-A")
    chain.sample.git("commit", "-q", "-m", "the installation")
    chain.sample.git("push", "-q")


def test_the_chain_runs_on_a_project_that_holds_this_harness_alone(chain: Chain, fake_claude: FakeClaude) -> None:
    main = chain.sample.main
    _install(chain)
    tops = {path.split("/", 1)[0] for path in chain.sample.git("ls-files").stdout.splitlines()}
    installed = {".claude", ".github", ".gitignore", ".sph", "AGENTS.md", "CLAUDE.md", "SPHarness"}
    assert tops == {*installed, "README.md", "build.cfg", "checks", "docs", "scripts", "src"}
    # The three required pages, and no optional one.
    assert set(chain.sample.git("ls-files", "docs").stdout.splitlines()) == set(SAMPLE_PAGES)
    assert json.loads((main / ".sph" / "settings.json").read_text(encoding="utf-8")).keys() >= SAMPLE_SETTINGS.keys()

    # Setup: the worktree, its environment, its agents, the plan's session.
    setup = chain.json(main, "setup_task.py", str(ISSUE), "--short-name", "say hello")
    work = Path(setup["worktree_path"])
    assert (setup["branch"], setup["agent"], setup["launch_error"]) == (BRANCH, "sph-create-plan", None)
    assert (work / ".sph" / "venv").resolve() == (main / ".sph" / "venv").resolve()
    # The project's worktree brick ran, between the main checkout and the worktree.
    assert chain.ran() == [f"worktree.sh {main} {work}"]
    assert (work / "local.txt").read_text(encoding="utf-8") == "not tracked\n"
    agents = {path.name for path in (work / ".claude" / "agents").iterdir()}
    templates = (HARNESS_SCRIPTS / "agent_templates").glob("sph-*.md.j2")
    assert agents == {path.name.removesuffix(".j2") for path in templates}

    context = chain.json(work, "context.py")
    assert (context["issue"], context["lane"], context["pr_number"]) == (ISSUE, "feature-factory", None)

    # Render by hand, then the plan: the story, committed, and the implementation's session.
    chain.script(work, "render_agents.py")
    story = work / SAMPLE_NAMES.story_path(ISSUE)
    story.parent.mkdir(parents=True)
    story.write_text("# A greeting for all\n", encoding="utf-8")
    chain.sample.git("add", "-A", cwd=work)
    chain.sample.git("commit", "-q", "-m", "create plan", cwd=work)
    handoff = ("--next-cmd", "implement-setup-task", "--work-dir", str(work), "--issue", str(ISSUE))
    launched = chain.json(main, "next_step.py", *handoff, "--title", "A greeting for all", "--launch")
    assert (launched["agent"], launched["launch_error"]) == ("sph-implement-setup-task", None)
    starts = [call for call in fake_claude.calls() if call[0] == "--bg"]
    assert [start[start.index("-n") + 1] for start in starts] == [
        SAMPLE_NAMES.session_name(ISSUE, word, "say hello") for word in ("sph-plan", "sph-implem")
    ]
    record = main / ".git" / "sph-sessions" / SAMPLE_NAMES.sessions_record(ISSUE)
    assert record.is_file()

    # The implementation: the pre-commit run stops on a failed check, then runs every part in its order.
    (work / "README.md").write_text("The sample project.\nhello\n", encoding="utf-8")
    with open(work / "scripts" / "project" / "release.sh", "a", encoding="utf-8") as brick:
        brick.write("# A factory file that is not Python: the harness's tests read it as text.\n")
    (work / "broken").write_text("", encoding="utf-8")
    assert "broken: remove it" in chain.script(work, "verify.py", "--commit", code=1)
    assert chain.ran() == ["verify.sh check"]
    (work / "broken").unlink()
    chain.script(work, "verify.py", "--commit")
    assert chain.ran() == ["verify.sh check", "verify.sh test-impacted", "the harness's tests"]
    # The commit takes what the rendered `git add` line of each implement agent stages, run as printed: every listed
    # path that exists, though one does not.
    product = [f"{SAMPLE_PRODUCT}/hello.py", f"{SAMPLE_TESTS}/test_sample.py", "docs/product/principles.md"]
    factory = [".gitignore", ".sph/settings.json", "build.cfg", "docs/project/rules.md", "scripts/project/release.sh"]
    factory += ["SPHarness/pytest.ini", f"{SAMPLE_TESTS}/test_build.py", "docs/a-page.md"]
    for path in [*product, *factory]:
        with open(work / path, "a", encoding="utf-8") as changed:
            changed.write("\n")
    assert chain.stage(work, "sph-implement-task") == {*product, f"{SAMPLE_TESTS}/test_build.py"}
    assert chain.stage(work, "sph-implement-setup-task") == {*product, *factory}
    chain.sample.git("add", "README.md", cwd=work)
    chain.sample.git("commit", "-q", "-m", "hello", cwd=work)
    assert chain.sample.git("status", "--porcelain", cwd=work).stdout == ""
    pr = chain.json(work, "create_pr.py", "--title", "Hello", "--summary", "- hello", "--issue", str(ISSUE))
    assert pr["pr_number"] == PR
    assert f"Fixes #{ISSUE}" in chain.github["pr"]["body"]
    crossing = re.findall(r"^- `(.+)`$", chain.github["pr"]["body"].partition("## Lane note")[2], re.MULTILINE)
    assert sorted(crossing) == sorted(product)

    # One review round, with one finding the default decisions settle.
    def ledger(command: str, *args: str, stdin: str = "") -> dict[str, Any]:
        return chain.json(work, "review_ledger.py", command, "--issue", str(ISSUE), *args, stdin=stdin)

    assert ledger("next-round")["action"] == "review"
    opened = ledger("start-round")
    assert opened["roster"] and all((work / ".claude" / "agents" / f"{name}.md").is_file() for name in opened["roster"])
    found = {"source": opened["roster"][0], "severity": "nice-to-have", "where": "README.md:2", "title": "A word"}
    folder = ledger("consolidate", stdin=json.dumps([{**found, "body": "It could be shorter."}]))["verifier_input"]
    assert folder == SAMPLE_NAMES.review_dir(ISSUE)
    assert "+hello" in (work / folder / "diff.patch").read_text(encoding="utf-8")
    assert "git diff --irreversible-delete " in opened["brief"]
    verdict = {
        "graded": "nice-to-have",
        "verdict": "CONFIRMED",
        "evidence": "README.md:2",
        "reproduces_when": "always",
        "note": "cosmetic",
    }
    answer = {"key": "C-1", **found, **verdict, "relation": {"kind": "NEW", "ref": None}}
    ledger("add", stdin=json.dumps({"mode": "verified", "checks": [], "findings": [answer]}))
    assert ledger("triage")["user"] == []
    ledger("close-round")
    assert ledger("next-round")["action"] == "done"
    for candidate in ledger("followups")["candidates"]:
        ledger("followup", "--keys", candidate["key"], "--drop", "cosmetic")
    assert ledger("finish")["comment"] == "posted"
    assert chain.github["pr"]["comments"][0]["body"].startswith("Review loop: 1 round(s), 1 finding(s)")

    # The finish: the merge, main's own render and after-merge step, the clean-up.
    ready = chain.json(work, "pr_ready.py", "--pr", str(PR), "--work-dir", str(work))
    assert ready["status"] == "ready"
    done = chain.json(main, "finish_task.py", "--work-dir", str(work))
    assert done["status"] == "done", done
    assert not [line for line in done["done"] if line.startswith("Warning")], done
    assert chain.github["pr"]["state"] == "MERGED"
    assert (main / "README.md").read_text(encoding="utf-8").endswith("hello\n")
    assert (main / ".claude" / "agents" / "sph-finish-task.md").is_file()
    assert chain.ran() == [f"after_merge.sh {work}"]
    assert "The sample is refreshed." in done["done"]
    assert "/sph-release" in done["message"]  # a shipped path of the sample was merged
    assert not work.exists()
    assert not record.exists()
