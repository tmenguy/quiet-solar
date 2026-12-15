"""The whole chain on a project that holds this harness alone (QS-597 AC-3).

A sample project with ``SPHarness/`` and ``.sph/``, tracked, and no other
pipeline's file: every script runs from the sample's own copy, as a
subprocess, the way the agents run it — setup, context, render, hand-off, the
pre-commit run, the PR, one review round, the readiness verdict, the finish.
A script that read a file of another pipeline would not find it. GitHub and
``claude`` are executables first on ``PATH``; git is real.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from SPHarness.tests._paths import HARNESS_SCRIPTS
from SPHarness.tests._sample import SAMPLE_BASE, SAMPLE_NAMES, SAMPLE_SETTINGS, Sample, make_sample
from SPHarness.tests.conftest import write_harness_python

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
    answer([])
elif command == "label create":
    pass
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
    print(pr["body"]) if "--jq" in args else answer(pull_request())
elif command == "pr checks":
    answer([{{"name": "ci", "state": "SUCCESS", "bucket": "pass", "link": "https://ci"}}])
elif command == "pr diff":
    flags = ["--name-only"] if "--name-only" in args else []
    print(git("diff", *flags, pr["baseRefName"] + "..." + pr["headRefName"]), end="")
elif command == "pr comment":
    pr["comments"].append({{"body": sys.stdin.read()}})
elif command == "pr merge":
    head = value("--match-head-commit")
    git("update-ref", "refs/heads/" + pr["baseRefName"], head)
    pr.update(state="MERGED", headRefOid=head)
    issue["state"] = "CLOSED"
else:
    with open(str(path) + ".unknown", "a", encoding="utf-8") as log:
        log.write(json.dumps(args) + "\\n")
    sys.exit(9)
path.write_text(json.dumps(state), encoding="utf-8")
"""

_FAKE_CLAUDE = f"""#!{sys.executable}
import json, os, sys

args = sys.argv[1:]
with open(os.environ["SPH_FAKE_CLAUDE_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\\n")
if args[:1] == ["--bg"]:
    print("backgrounded · {SESSION} · " + args[args.index("-n") + 1])
elif args[:1] == ["agents"]:
    print("[]")
"""

# The project's gate: it says which run it is, and which copy of the harness called it.
_GATE = """\
import json, os, sys
with open(os.environ["SAMPLE_GATE_LOG"], "a", encoding="utf-8") as log:
    log.write(json.dumps([sys.argv[1], os.environ.get("HARNESS_GATE_DIR")]) + "\\n")
"""


class Chain:
    """The sample, its fakes, and a way to run a script of a tree's own copy of the harness."""

    def __init__(self, sample: Sample, directory: Path) -> None:
        self.sample = sample
        self.state_file = directory / "github.json"
        self.claude_log = directory / "claude.jsonl"
        self.gate_log = directory / "gate.jsonl"
        fakes = directory / "bin"
        fakes.mkdir()
        for name, text in (("gh", _FAKE_GH), ("claude", _FAKE_CLAUDE)):
            (fakes / name).write_text(text, encoding="utf-8")
            (fakes / name).chmod(0o755)
        labels = [{"name": name} for name in ("kind:feature", "target:factory")]
        issue = {
            "number": ISSUE,
            "title": "A greeting for all",
            "body": "Say hello.",
            "state": "OPEN",
            "labels": labels,
        }
        self.state_file.write_text(
            json.dumps({"origin": str(sample.origin), "base": SAMPLE_BASE, "issue": issue, "pr": None}),
            encoding="utf-8",
        )
        self.env = {
            **sample.env,
            "PATH": f"{fakes}{os.pathsep}{os.environ['PATH']}",
            "SPH_FAKE_GH_STATE": str(self.state_file),
            "SPH_FAKE_CLAUDE_LOG": str(self.claude_log),
            "SAMPLE_GATE_LOG": str(self.gate_log),
        }
        # The real directory, under the sample's git directory.
        self.env.pop("SPH_SESSIONS_DIR", None)

    @property
    def github(self) -> dict[str, Any]:
        return json.loads(self.state_file.read_text(encoding="utf-8"))

    def script(self, tree: Path, name: str, *args: str, stdin: str = "") -> str:
        """The stdout of ``<tree>/SPHarness/scripts/<name> <args>``, run from ``tree``; it must exit 0."""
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
        assert result.returncode == 0, f"{name} {args}:\n{result.stdout}\n{result.stderr}"
        assert "Traceback" not in result.stderr, result.stderr
        return result.stdout

    def json(self, tree: Path, name: str, *args: str, stdin: str = "") -> dict[str, Any]:
        return json.loads(self.script(tree, name, *args, stdin=stdin))


@pytest.fixture
def chain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Chain:
    commands = {"quick": "quick", "commit": "commit", "full": "full", "after_merge": "after-merge"}
    settings = {"verify": {key: ["python", "gate.py", name] for key, name in commands.items()}}
    ignored = ".claude/agents/*.md\n.claude/settings.local.json*\n.sph/venv\n.lane_check_cache\n__pycache__/\n"
    sample = make_sample(
        tmp_path / "sample", monkeypatch, settings=settings, files={".gitignore": ignored, "gate.py": _GATE}
    )
    skip = shutil.ignore_patterns("__pycache__")
    shutil.copytree(HARNESS_SCRIPTS, sample.main / "SPHarness" / "scripts", ignore=skip)
    sample.git("add", "-A")
    sample.git("commit", "-q", "-m", "the harness")
    sample.git("push", "-q")
    write_harness_python(sample.main)
    return Chain(sample, tmp_path)


def test_the_chain_runs_on_a_project_that_holds_this_harness_alone(chain: Chain) -> None:
    main = chain.sample.main
    tops = {path.split("/", 1)[0] for path in chain.sample.git("ls-files").stdout.splitlines()}
    assert tops == {".gitignore", ".sph", "README.md", "SPHarness", "gate.py", "src"}
    assert json.loads((main / ".sph" / "settings.json").read_text(encoding="utf-8")).keys() >= SAMPLE_SETTINGS.keys()

    # Setup: the worktree, its environment, its agents, the plan's session.
    setup = chain.json(main, "setup_task.py", str(ISSUE), "--short-name", "say hello")
    work = Path(setup["worktree_path"])
    assert (setup["branch"], setup["agent"], setup["launch_error"]) == (BRANCH, "sph-create-plan", None)
    assert (work / ".sph" / "venv").resolve() == (main / ".sph" / "venv").resolve()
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
    starts = [json.loads(line) for line in chain.claude_log.read_text(encoding="utf-8").splitlines() if "--bg" in line]
    assert [start[start.index("-n") + 1] for start in starts] == [
        SAMPLE_NAMES.session_name(ISSUE, word, "say hello") for word in ("sph-plan", "sph-implem")
    ]
    record = main / ".git" / "sph-sessions" / SAMPLE_NAMES.sessions_record(ISSUE)
    assert record.is_file()

    # The implementation: the pre-commit run hands the worktree's own harness to the project's gate.
    (work / "gate.py").write_text(_GATE + "# hello\n", encoding="utf-8")
    chain.script(work, "verify.py", "--commit")
    runs = [json.loads(line) for line in chain.gate_log.read_text(encoding="utf-8").splitlines()]
    assert runs == [["commit", str((work / "SPHarness" / "scripts").resolve())]]
    chain.sample.git("commit", "-q", "-am", "hello", cwd=work)
    pr = chain.json(work, "create_pr.py", "--title", "Hello", "--summary", "- hello", "--issue", str(ISSUE))
    assert pr["pr_number"] == PR
    assert f"Fixes #{ISSUE}" in chain.github["pr"]["body"]

    # One review round, with one finding the default decisions settle.
    def ledger(command: str, *args: str, stdin: str = "") -> dict[str, Any]:
        return chain.json(work, "review_ledger.py", command, "--issue", str(ISSUE), *args, stdin=stdin)

    assert ledger("next-round")["action"] == "review"
    opened = ledger("start-round")
    assert opened["roster"] and all((work / ".claude" / "agents" / f"{name}.md").is_file() for name in opened["roster"])
    found = {"source": opened["roster"][0], "severity": "nice-to-have", "where": "gate.py:1", "title": "A word"}
    folder = ledger("consolidate", stdin=json.dumps([{**found, "body": "It could be shorter."}]))["verifier_input"]
    assert folder == SAMPLE_NAMES.review_dir(ISSUE)
    assert "+# hello" in (work / folder / "diff.patch").read_text(encoding="utf-8")
    verdict = {
        "graded": "nice-to-have",
        "verdict": "CONFIRMED",
        "evidence": "gate.py:1",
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
    assert (main / "gate.py").read_text(encoding="utf-8").endswith("# hello\n")
    assert (main / ".claude" / "agents" / "sph-finish-task.md").is_file()
    runs = [json.loads(line) for line in chain.gate_log.read_text(encoding="utf-8").splitlines()]
    assert runs[1:] == [["after-merge", str((main / "SPHarness" / "scripts").resolve())]]
    assert not work.exists()
    assert not record.exists()
