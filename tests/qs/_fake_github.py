"""A stateful fake GitHub for the tests of ``issue_links`` and ``create_issue`` (QS-467).

It stands in for ``utils.run`` and answers the command families
``scripts/qs/issue_links.py`` and ``scripts/qs/create_issue.py`` run:

- the GraphQL read of an issue (``gh api graphql … -F number=<N>``);
- the REST id of an issue (``gh api repos/{owner}/{repo}/issues/<n> --jq .id``);
- the two link POSTs (``sub_issues`` and ``dependencies/blocked_by``);
- the body PATCH (``gh api -X PATCH repos/{owner}/{repo}/issues/<N> -f body=…``,
  with an optional ``-f title=…`` — QS-472);
- the DELETE of one "blocked by" link (QS-472 —
  ``gh api -X DELETE repos/{owner}/{repo}/issues/<N>/dependencies/blocked_by/<id>``);
- the REST read of an issue made right before that PATCH
  (``gh api repos/{owner}/{repo}/issues/<N>``);
- ``gh issue create`` (it creates the next issue, keeps its ``--label``
  list split on commas, and prints its URL);
- the bulk GraphQL read of every open issue (QS-470 — the query text
  holds ``issues(``), paged by ``page_size``, newest first; its cursor is
  the index of the next issue;
- ``git ls-remote --heads origin refs/heads/QS_*`` (QS-470), answered
  from ``branches``.

It is **stateful**: a POST adds its link to what the next read returns, a
PATCH replaces the body, a create adds an issue. Like GitHub (verified on
this repository, see the QS-467 story), a sub-issue POST is refused when
the child already has a parent — the same one included — and a blocker
POST is refused when that blocker is already there.

Switches:

- ``refuse`` — a set of command keys answered with a non-zero exit:
  ``"read"``, ``"read-again"`` (every read after the first one),
  ``"read:<issue>"`` (every read of that issue — QS-472), ``"id:<n>"``,
  ``"post-parent"``, ``"post-blocker:<m>"``, ``"delete-blocker:<m>"``,
  ``"patch"``, ``"body"`` (the REST read), ``"create"``, ``"bulk"``,
  ``"ls-remote"``;
- ``explode`` — the same keys, raising ``OSError`` instead (``gh``
  vanishing in the middle of a run);
- ``fail_create_at`` — the n-th ``gh issue create`` (counted from 1) is
  answered with a non-zero exit (QS-472);
- ``create_answer`` — a raw stdout printed by every successful
  ``gh issue create`` in place of the issue URL (QS-472);
- ``concurrent_edit`` — a body someone writes in the web UI right before
  the REST read that precedes a PATCH; ``concurrent_edit_on`` limits it
  to the reads of one issue (QS-472);
- ``null_blocker`` — the blocker list holds a ``null`` node (an issue the
  token cannot see);
- ``lagging`` — the first ``lagging`` reads ignore the links the POSTs
  added (a stale read); :meth:`FakeGitHub.link_unseen` adds a link that
  only a non-lagging read shows;
- ``read_answer`` — a raw stdout returned by every read, for the shape
  tests;
- ``bulk_answers`` — raw stdouts returned by the bulk reads, one per
  page, in order.

Every command is recorded in ``calls``; :meth:`FakeGitHub.select` filters
them by family.
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from typing import Any

OWNER_REPO = "repos/{owner}/{repo}/issues/"
ISSUE_URL = "https://github.com/tmenguy/quiet-solar/issues/"
STDERR_422 = "gh: Validation Failed (HTTP 422)"


@dataclass
class FakeIssue:
    """One issue of the fake repository."""

    number: int
    title: str = "An issue"
    body: str = ""
    labels: list[str] = field(default_factory=list)
    state: str = "OPEN"
    repo: str = "tmenguy/quiet-solar"
    parent: int | None = None
    blocked_by: list[int] = field(default_factory=list)
    # QS-470: ``"auto"`` is ``COMPLETED`` for a closed issue, ``None`` for an
    # open one (GitHub's ``stateReason``); a closed issue gets a close time.
    state_reason: str | None = "auto"
    closed_at: str | None = None
    created_at: str = "2026-01-01T00:00:00Z"

    def __post_init__(self) -> None:
        if self.state_reason == "auto":
            self.state_reason = "COMPLETED" if self.state == "CLOSED" else None
        if self.state == "CLOSED" and self.closed_at is None:
            self.closed_at = "2026-01-02T00:00:00Z"

    @property
    def rest_id(self) -> int:
        # Above 2**31 on purpose: this repository's real ids are (story R1-22).
        return 6_700_000_000 + self.number


@dataclass
class FakeGitHub:
    """A callable standing in for ``utils.run``."""

    issues: dict[int, FakeIssue] = field(default_factory=dict)
    refuse: set[str] = field(default_factory=set)
    explode: set[str] = field(default_factory=set)
    concurrent_edit: str | None = None
    concurrent_edit_on: int | None = None
    fail_create_at: int | None = None
    create_answer: str | None = None
    null_blocker: bool = False
    lagging: int = 0
    read_answer: str | None = None
    bulk_answers: list[str] | None = None
    page_size: int = 100
    branches: list[str] = field(default_factory=list)
    next_number: int = 500
    calls: list[list[str]] = field(default_factory=list)
    stdins: list[Any] = field(default_factory=list)
    _posted_parent: dict[int, int] = field(default_factory=dict)
    _posted_blockers: dict[int, list[int]] = field(default_factory=dict)
    _reads: int = 0

    # -- setup ----------------------------------------------------------------

    def add(self, number: int, **kwargs: Any) -> FakeIssue:
        issue = FakeIssue(number, **kwargs)
        self.issues[number] = issue
        return issue

    def issue(self, number: int) -> FakeIssue:
        if number not in self.issues:
            self.add(number)
        return self.issues[number]

    def link_unseen(self, number: int, *, parent: int | None = None, blocker: int | None = None) -> None:
        """A link that exists on GitHub but that a lagging read does not show yet."""
        self.issue(number)
        if parent is not None:
            self.issue(parent)
            self._posted_parent[number] = parent
        if blocker is not None:
            self.issue(blocker)
            self._posted_blockers.setdefault(number, []).append(blocker)

    # -- inspection -----------------------------------------------------------

    def select(self, family: str) -> list[list[str]]:
        """The recorded calls of one family: read, bulk, ls_remote, id, post, delete, patch, body, create."""
        return [cmd for cmd in self.calls if _family(cmd) == family]

    def parent_of(self, number: int) -> int | None:
        return self._posted_parent.get(number, self.issue(number).parent)

    def blockers_of(self, number: int) -> list[int]:
        return [*self.issue(number).blocked_by, *self._posted_blockers.get(number, [])]

    # -- the fake -------------------------------------------------------------

    def __call__(self, cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(list(cmd))
        self.stdins.append(kwargs.get("stdin"))
        family = _family(cmd)
        handler = getattr(self, f"_on_{family}", None)
        if handler is None:
            raise AssertionError(f"unexpected command: {cmd}")
        return handler(cmd)

    def _check(self, cmd: list[str], key: str) -> None:
        if key in self.explode:
            raise OSError(f"gh vanished during {key}")

    def _ref(self, number: int) -> dict[str, Any]:
        other = self.issue(number)
        return {
            "number": number,
            "title": other.title,
            "state": other.state,
            "stateReason": other.state_reason,
            "closedAt": other.closed_at,
            "repository": {"nameWithOwner": other.repo},
        }

    def _on_read(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        self._reads += 1
        number = int(_value(cmd, "number="))
        self._check(cmd, "read-again" if self._reads > 1 else "read")
        self._check(cmd, f"read:{number}")
        refused = "read" in self.refuse or ("read-again" in self.refuse and self._reads > 1)
        if refused or f"read:{number}" in self.refuse:
            return _done(cmd, "", 1, "gh: Could not resolve to an Issue (HTTP 502)")
        if self.read_answer is not None:
            return _done(cmd, self.read_answer)
        issue = self.issue(number)
        lag = self._reads <= self.lagging
        parent = issue.parent if lag else self.parent_of(number)
        blockers = issue.blocked_by if lag else self.blockers_of(number)
        blocker_nodes: list[Any] = [self._ref(m) for m in blockers]
        if self.null_blocker:
            blocker_nodes.append(None)
        node = {
            "number": number,
            "title": issue.title,
            "body": issue.body,
            "repository": {"nameWithOwner": issue.repo},
            "labels": {"nodes": [{"name": name} for name in issue.labels]},
            "parent": None if parent is None else self._ref(parent),
            "blockedBy": {"nodes": blocker_nodes},
        }
        return _done(cmd, json.dumps({"data": {"repository": {"issue": node}}}))

    def _on_bulk(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        index = len(self.select("bulk")) - 1
        self._check(cmd, "bulk")
        if "bulk" in self.refuse:
            return _done(cmd, "", 1, "gh: Bad Gateway (HTTP 502)")
        if self.bulk_answers is not None:
            return _done(cmd, self.bulk_answers[index])
        open_issues = sorted(
            (issue for issue in self.issues.values() if issue.state == "OPEN"),
            key=lambda issue: (issue.created_at, issue.number),
            reverse=True,
        )
        cursors = [arg for arg in cmd if arg.startswith("cursor=")]
        start = int(cursors[0].removeprefix("cursor=")) if cursors else 0
        page = open_issues[start : start + self.page_size]
        end = start + len(page)
        nodes = []
        for issue in page:
            parent = self.parent_of(issue.number)
            nodes.append({
                "number": issue.number,
                "title": issue.title,
                "createdAt": issue.created_at,
                "repository": {"nameWithOwner": issue.repo},
                "labels": {"nodes": [{"name": name} for name in issue.labels]},
                "parent": None if parent is None else self._ref(parent),
                "blockedBy": {"nodes": [self._ref(m) for m in self.blockers_of(issue.number)]},
            })
        connection = {"pageInfo": {"hasNextPage": end < len(open_issues), "endCursor": str(end)}, "nodes": nodes}
        return _done(cmd, json.dumps({"data": {"repository": {"issues": connection}}}))

    def _on_ls_remote(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        self._check(cmd, "ls-remote")
        if "ls-remote" in self.refuse:
            return _done(cmd, "", 128, "fatal: unable to access origin")
        lines = [f"{index:040x}\trefs/heads/{name}\n" for index, name in enumerate(self.branches, 1)]
        return _done(cmd, "".join(lines))

    def _on_id(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        number = int(cmd[2].removeprefix(OWNER_REPO))
        self._check(cmd, f"id:{number}")
        if f"id:{number}" in self.refuse:
            return _done(cmd, "", 1, "gh: Not Found (HTTP 404)")
        return _done(cmd, f"{self.issue(number).rest_id}\n")

    def _number_of_id(self, rest_id: int) -> int:
        return next(n for n, issue in self.issues.items() if issue.rest_id == rest_id)

    def _on_post(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        route = cmd[4].removeprefix(OWNER_REPO)
        target, _, kind = route.partition("/")
        if kind == "sub_issues":
            child = self._number_of_id(int(_value(cmd, "sub_issue_id=")))
            self._check(cmd, "post-parent")
            if "post-parent" in self.refuse or self.parent_of(child) is not None:
                return _done(cmd, '{"message": "Validation Failed"}', 1, STDERR_422)
            self._posted_parent[child] = int(target)
            return _done(cmd, "{}")
        assert kind == "dependencies/blocked_by", cmd
        blocker = self._number_of_id(int(_value(cmd, "issue_id=")))
        number = int(target)
        self._check(cmd, f"post-blocker:{blocker}")
        if f"post-blocker:{blocker}" in self.refuse or blocker in self.blockers_of(number):
            return _done(cmd, '{"message": "Validation Failed"}', 1, STDERR_422)
        self._posted_blockers.setdefault(number, []).append(blocker)
        return _done(cmd, "{}")

    def _on_delete(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        route = cmd[4].removeprefix(OWNER_REPO)
        target, _, rest = route.partition("/")
        kind, _, rest_id = rest.rpartition("/")
        assert kind == "dependencies/blocked_by", cmd
        number = int(target)
        blocker = self._number_of_id(int(rest_id))
        self._check(cmd, f"delete-blocker:{blocker}")
        if f"delete-blocker:{blocker}" in self.refuse or blocker not in self.blockers_of(number):
            return _done(cmd, '{"message": "Not Found"}', 1, "gh: Not Found (HTTP 404)")
        for blockers in (self.issue(number).blocked_by, self._posted_blockers.get(number, [])):
            if blocker in blockers:
                blockers.remove(blocker)
        return _done(cmd, "{}")

    def _on_body(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        number = int(cmd[2].removeprefix(OWNER_REPO))
        self._check(cmd, "body")
        if "body" in self.refuse:
            return _done(cmd, "", 1, "gh: Bad Gateway (HTTP 502)")
        if self.concurrent_edit is not None and self.concurrent_edit_on in (None, number):
            self.issue(number).body = self.concurrent_edit
        return _done(cmd, json.dumps({"number": number, "body": self.issue(number).body or None}))

    def _on_patch(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        self._check(cmd, "patch")
        if "patch" in self.refuse:
            return _done(cmd, "", 1, "gh: Forbidden (HTTP 403)")
        number = int(cmd[4].removeprefix(OWNER_REPO))
        self.issue(number).body = _value(cmd, "body=")
        if any(arg.startswith("title=") for arg in cmd):
            self.issue(number).title = _value(cmd, "title=")
        return _done(cmd, "{}")

    def _on_create(self, cmd: list[str]) -> subprocess.CompletedProcess[str]:
        self._check(cmd, "create")
        if "create" in self.refuse or len(self.select("create")) == self.fail_create_at:
            return _done(cmd, "", 1, "gh: could not create issue")
        number = self.next_number
        self.next_number += 1
        labels = cmd[cmd.index("--label") + 1].split(",") if "--label" in cmd else []
        self.add(number, title=cmd[cmd.index("--title") + 1], body=cmd[cmd.index("--body") + 1], labels=labels)
        if self.create_answer is not None:
            return _done(cmd, self.create_answer)
        return _done(cmd, f"{ISSUE_URL}{number}\n")


def _family(cmd: list[str]) -> str:
    if cmd[:3] == ["gh", "api", "graphql"] and any(arg.startswith("query=") and "issues(" in arg for arg in cmd):
        return "bulk"
    if cmd[:3] == ["gh", "api", "graphql"]:
        return "read"
    if cmd[:3] == ["git", "ls-remote", "--heads"]:
        return "ls_remote"
    if cmd[:3] == ["gh", "issue", "create"]:
        return "create"
    if cmd[:2] == ["gh", "api"] and cmd[2:4] == ["-X", "POST"]:
        return "post"
    if cmd[:2] == ["gh", "api"] and cmd[2:4] == ["-X", "PATCH"]:
        return "patch"
    if cmd[:2] == ["gh", "api"] and cmd[2:4] == ["-X", "DELETE"]:
        return "delete"
    if cmd[:2] == ["gh", "api"] and cmd[3:5] == ["--jq", ".id"]:
        return "id"
    if cmd[:2] == ["gh", "api"] and len(cmd) == 3 and cmd[2].startswith(OWNER_REPO):
        return "body"
    return "unknown"


def _value(cmd: list[str], prefix: str) -> str:
    """The value of the one ``-f``/``-F`` field of ``cmd`` that starts with ``prefix``."""
    hits = [arg for arg in cmd if arg.startswith(prefix)]
    assert len(hits) == 1, (prefix, cmd)
    return hits[0].removeprefix(prefix)


def flag_of(cmd: list[str], prefix: str) -> str:
    """The flag letter (``-f`` or ``-F``) that carries the field starting with ``prefix``."""
    index = next(i for i, arg in enumerate(cmd) if arg.startswith(prefix))
    return cmd[index - 1]


def _done(cmd: list[str], stdout: str, returncode: int = 0, stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=cmd, returncode=returncode, stdout=stdout, stderr=stderr)
