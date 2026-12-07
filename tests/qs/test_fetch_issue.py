"""Tests for ``scripts/qs/fetch_issue.py`` — axes wiring (QS-332).

The declaration truth table itself is pinned in ``test_targets.py``;
these cover only the wiring: axes + ``declaration_complete`` in the
JSON, and ``story_type`` deleted.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any

import pytest


def _completed(stdout: str = "", returncode: int = 0) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(args=[], returncode=returncode, stdout=stdout, stderr="")


def _run_main(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    issue_payload: dict[str, Any],
) -> dict[str, Any]:
    import fetch_issue
    import utils

    def fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert cmd[:3] == ["gh", "issue", "view"]
        return _completed(stdout=json.dumps(issue_payload))

    monkeypatch.setattr(utils, "run", fake_run)
    monkeypatch.setattr("sys.argv", ["fetch_issue.py", "--issue", str(issue_payload["number"])])
    fetch_issue.main()
    return json.loads(capsys.readouterr().out)


def test_labelled_issue_reports_axes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _run_main(
        monkeypatch,
        capsys,
        {
            "number": 332,
            "title": "lanes",
            "body": "intro\n\nRefs #321\n",
            "labels": [
                {"name": "enhancement"},
                {"name": "kind:feature"},
                {"name": "target:factory"},
                {"name": "scale:task"},
            ],
            "state": "OPEN",
        },
    )
    assert out["kind"] == "feature"
    assert out["target"] == "factory"
    assert out["lane"] == "feature-factory"
    assert out["declaration_complete"] is True
    assert out["branch"] == "QS_332"


def test_unlabelled_issue_reports_empty_axes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = _run_main(
        monkeypatch,
        capsys,
        {
            "number": 7,
            "title": "legacy",
            "body": "no declarations here",
            "labels": [{"name": "bug"}],
            "state": "OPEN",
        },
    )
    assert out["kind"] == ""
    assert out["target"] == ""
    assert out["lane"] == ""
    assert out["declaration_complete"] is False


def test_null_body_and_labels_degrade_instead_of_crashing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Review-fix #02 (must-fix): the API can return present-but-null
    fields (`"body": null`, `"labels": null`) — iterating `None` raised a
    raw traceback instead of the script's structured JSON. Twin of
    `test_context.py::test_null_body_from_the_api_does_not_crash`.
    """
    out = _run_main(
        monkeypatch,
        capsys,
        {
            "number": 9,
            "title": "null fields",
            "body": None,
            "labels": None,
            "state": "OPEN",
        },
    )
    assert out["labels"] == []
    assert out["body"] == ""
    assert out["declaration_complete"] is False
    assert out["lane"] == ""


def test_output_keys(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """QS-473 (AC-4, C5): the keys, in order; a two-label declaration is
    complete, and a ``Refs #N`` body adds no key."""
    out = _run_main(
        monkeypatch,
        capsys,
        {
            "number": 5,
            "title": "t",
            "body": "Refs #321\n",
            "labels": [{"name": "kind:bug"}, {"name": "target:product"}],
            "state": "OPEN",
        },
    )
    assert list(out) == [
        "issue_number",
        "title",
        "body",
        "labels",
        "state",
        "kind",
        "target",
        "lane",
        "declaration_complete",
        "branch",
    ]
    assert out["lane"] == "bug-product"
    assert out["declaration_complete"] is True


def test_story_type_is_gone(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``story_type`` had zero consumers and a no-op branch — deleted."""
    out = _run_main(
        monkeypatch,
        capsys,
        {"number": 1, "title": "t", "body": "", "labels": [], "state": "OPEN"},
    )
    assert "story_type" not in out


@pytest.mark.parametrize(
    ("labels", "case"),
    [
        ([None], "null-entry"),
        ([{"id": 1}], "entry-without-name"),
        (["kind:bug"], "entry-is-a-bare-string"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_malformed_label_entries_degrade_to_structured_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    labels: list,
    case: str,
) -> None:
    """Review-fix #03: the fix-#02 guard covered a null labels *field*,
    but the `lb["name"]` comprehension sat OUTSIDE the `try` whose
    `except` also lacked `KeyError` — a malformed entry raised a raw
    traceback instead of this script's structured error JSON, the exact
    failure mode round 2 was closing. All three peer consumers keep the
    comprehension inside the guarded block; this one was a level
    shallower."""
    import fetch_issue
    import utils

    payload = json.dumps(
        {"number": 5, "title": "t", "body": "", "labels": labels, "state": "OPEN"}
    )
    monkeypatch.setattr(utils, "run", lambda cmd, **kw: _completed(stdout=payload))
    monkeypatch.setattr("sys.argv", ["fetch_issue.py", "--issue", "5"])

    with pytest.raises(SystemExit) as exc:
        fetch_issue.main()
    assert exc.value.code == 1
    assert "error" in json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(
    ("stdout", "case"),
    [
        ("{}", "empty-object"),
        ('{"title": "t", "body": "", "labels": []}', "object-without-number"),
        ("null", "top-level-null"),
        ("[]", "top-level-list"),
        ("42", "top-level-int"),
    ],
    ids=lambda v: v if isinstance(v, str) and not v.startswith(("{", "[", "n", "4")) else "",
)
def test_incomplete_or_non_dict_json_degrades_to_structured_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stdout: str,
    case: str,
) -> None:
    """Review-fix #04: two remaining holes in the "everything degrades to
    structured JSON" contract.

    - `data["number"]` was a bare subscript OUTSIDE the guard (finding 2):
      a valid-but-incomplete object (`{}`) degraded cleanly on the
      labels/body path and then crashed with a raw `KeyError`. Unique to
      this script — the peer consumers never read `number`.
    - A non-dict top-level value (`null`/`[]`/`42`) made `data.get(...)`
      raise `AttributeError`, which was not in the except tuple
      (finding 4).
    """
    import fetch_issue
    import utils

    monkeypatch.setattr(utils, "run", lambda cmd, **kw: _completed(stdout=stdout))
    monkeypatch.setattr("sys.argv", ["fetch_issue.py", "--issue", "5"])

    with pytest.raises(SystemExit) as exc:
        fetch_issue.main()
    assert exc.value.code == 1
    assert "error" in json.loads(capsys.readouterr().out)


def test_gh_failure_exits_nonzero(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import fetch_issue
    import utils

    monkeypatch.setattr(
        utils, "run", lambda cmd, **kw: _completed(returncode=1)
    )
    monkeypatch.setattr("sys.argv", ["fetch_issue.py", "--issue", "1"])
    with pytest.raises(SystemExit) as exc:
        fetch_issue.main()
    assert exc.value.code == 1
    assert "error" in json.loads(capsys.readouterr().out)
