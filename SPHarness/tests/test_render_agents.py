"""Tests for ``SPHarness/scripts/render_agents.py``.

Two layers:

- **Synthetic templates** in ``tmp_path`` exercise the renderer's
  mechanics in isolation (custom delimiters, macro import, atomic write,
  every context state, the CLI).
- **Real templates** under ``SPHarness/scripts/agent_templates/`` are rendered
  in both modes and checked against the registry, the frontmatter
  contract and the inlining partition.

Invariant (story §7): never pass the repo root as ``work_dir`` /
``out_root`` for a render, and never derive the unbound context from the
repo's current branch. The standard recipe below forces ``bound`` and
passes an explicit ``templates_dir``.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from SPHarness.tests._paths import AGENT_TEMPLATES, HARNESS_DOCS, HARNESS_SCRIPTS

TEMPLATES_DIR = AGENT_TEMPLATES

# ``SPHarness/scripts`` is put on ``sys.path`` at test setup by the autouse
# ``_add_harness_scripts_to_syspath`` fixture in ``SPHarness/tests/conftest.py`` — but
# that fires per-test, after collection. This module imports the renderer
# at module scope, so it inserts the path here too (idempotent with the
# fixture, which sees it already present and leaves it).
sys.path.insert(0, str(HARNESS_SCRIPTS))

import models  # type: ignore[import-not-found]  # noqa: E402
import render_agents as r  # type: ignore[import-not-found]  # noqa: E402
import targets  # type: ignore[import-not-found]  # noqa: E402
import task_names  # type: ignore[import-not-found]  # noqa: E402

from SPHarness.tests._sample import (  # noqa: E402
    SAMPLE_BASE,
    SAMPLE_NAMES,
    SAMPLE_PATHS,
    SAMPLE_PREFIX,
    SAMPLE_PRODUCT,
    Sample,
    write_sample_pages,
)
from SPHarness.tests.agents._rendered import collapsed, section  # noqa: E402
from SPHarness.tests.agents.test_prompts_match_code import _STAGING_RE  # noqa: E402
from SPHarness.tests.conftest import write_settings  # noqa: E402
from SPHarness.tests.test_task_names import leaked_prefixes  # noqa: E402


@pytest.fixture(autouse=True)
def _required_pages(tmp_path: Path) -> None:
    """``tmp_path``, the work dir of most renders below, holds the required pages: without them every render fails."""
    write_sample_pages(tmp_path)


# ---------------------------------------------------------------------------
# Synthetic-template helpers
# ---------------------------------------------------------------------------


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _synthetic_templates(tmp_path: Path) -> Path:
    """A minimal template dir: a base, a macro, and one child template."""
    tdir = tmp_path / "templates"
    tdir.mkdir()
    _write(
        tdir / "_base.md.j2",
        "HEADER stem=[[ stem ]] model=[[ model ]]\n"
        "orch=[[ orchestrator ]] lane_aware=[[ lane_aware ]]\n"
        "[% block body %][% endblock %]\n",
    )
    _write(
        tdir / "_macros.md.j2",
        "[%- macro greet(who) -%]hello [[ who ]] from [[ stem ]][%- endmacro -%]\n",
    )
    _write(
        tdir / "sph-synthetic.md.j2",
        '[% extends "_base.md.j2" %]\n'
        '[% import "_macros.md.j2" as m with context %]\n'
        "[% block body %]literal {{issue}} and {% raw %} stay inert\n"
        '[[ m.greet("world") ]][% endblock %]\n',
    )
    return tdir


# ---------------------------------------------------------------------------
# build_render_context — states and branch cases
# ---------------------------------------------------------------------------


def test_context_bound_from_kwargs(tmp_path: Path) -> None:
    ctx = r.build_render_context(
        tmp_path,
        bound=True,
        issue=42,
        title="A title",
        labels=["kind:feature", "target:factory"],
        fetch=False,
    )
    assert ctx["facts_state"] == "bound"
    assert ctx["issue"] == 42
    assert ctx["title"] == "A title"
    assert ctx["lane"] == "feature-factory"
    assert (ctx["kind"], ctx["target"]) == ("feature", "factory")
    assert ctx["story_file"] == "docs/stories/SMP-42.story.md"
    assert ctx["task_issue"] == "42"
    assert ctx["task_branch"] == "SMP_42"
    assert ctx["task_worktree"] == str(tmp_path.resolve())
    assert ctx["task_story"] == "docs/stories/SMP-42.story.md"


def test_context_default_model_is_policy(tmp_path: Path) -> None:
    ctx = r.build_render_context(tmp_path, bound=False, fetch=False)
    assert ctx["model"] is None
    ctx = r.build_render_context(tmp_path, bound=False, fetch=False, model="inherit")
    assert ctx["model"] == "inherit"


def test_context_bound_false_forces_unbound(tmp_path: Path, monkeypatch) -> None:
    # Even if the branch parses as SMP_99, bound=False forces unbound.
    monkeypatch.setattr(r, "_current_branch", lambda wd: "SMP_99")
    ctx = r.build_render_context(tmp_path, bound=False, fetch=False)
    assert ctx["facts_state"] == "unbound"
    assert ctx["issue"] is None
    assert ctx["story_file"] is None
    assert ctx["lane"] is None
    assert ctx["task_issue"] == "<N>"
    assert ctx["task_branch"] == "SMP_<N>"
    assert ctx["task_worktree"] == "<worktree>"
    assert ctx["task_story"] == "docs/stories/SMP-<N>.story.md"


def test_context_branch_number(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(r, "_current_branch", lambda wd: "SMP_42")
    monkeypatch.setattr(
        r.context_mod,
        "fetch_issue_fields",
        lambda issue: {"title": "T", "labels": ["kind:bug", "target:product"], "body": ""},
    )
    ctx = r.build_render_context(tmp_path)
    assert ctx["issue"] == 42
    assert ctx["facts_state"] == "bound"
    assert ctx["lane"] == "bug-product"


def test_context_names_read_their_own_branches(tmp_path: Path, monkeypatch) -> None:
    """QS-519: the issue is read from the branch by the names given, so another prefix binds its own branch only."""
    zz = task_names.TaskNames("ZZ")
    monkeypatch.setattr(r, "_current_branch", lambda wd: "ZZ_7")
    ctx = r.build_render_context(tmp_path, fetch=False, names=zz)
    assert ctx["issue"] == 7
    assert ctx["facts_state"] == "bound"
    assert ctx["task_branch"] == "ZZ_7"
    monkeypatch.setattr(r, "_current_branch", lambda wd: "SMP_7")
    ctx = r.build_render_context(tmp_path, fetch=False, names=zz)
    assert ctx["issue"] is None
    assert ctx["facts_state"] == "unbound"


def test_context_carries_every_task_name(tmp_path: Path) -> None:
    """SMP-519: the seven name variables, bound and unbound, with the project's names by default."""
    bound = r.build_render_context(tmp_path, bound=True, issue=519, title="T", labels=[], fetch=False)
    unbound = r.build_render_context(tmp_path, bound=False, fetch=False)
    assert {key: bound[key] for key in _NAME_KEYS} == {
        "project_prefix": "SMP",
        "task_ref": "SMP-519",
        "task_ledger": "docs/stories/SMP-519.review_ledger.json",
        "task_review_record": "docs/stories/SMP-519.plan-review.md",
        "branch_form": "SMP_<N>",
        "ref_form": "SMP-<N>",
        "parent_story_form": "docs/stories/SMP-<parent>.story.md",
    }
    assert {key: unbound[key] for key in _NAME_KEYS} == {
        "project_prefix": "SMP",
        "task_ref": "SMP-<N>",
        "task_ledger": "docs/stories/SMP-<N>.review_ledger.json",
        "task_review_record": "docs/stories/SMP-<N>.plan-review.md",
        "branch_form": "SMP_<N>",
        "ref_form": "SMP-<N>",
        "parent_story_form": "docs/stories/SMP-<parent>.story.md",
    }
    assert (bound["task_branch"], bound["task_story"], bound["story_file"]) == (
        "SMP_519",
        "docs/stories/SMP-519.story.md",
        "docs/stories/SMP-519.story.md",
    )


@pytest.mark.real_paths
def test_every_context_carries_the_paths_of_the_work_dir(tmp_path: Path, monkeypatch) -> None:
    """QS-581 AC-1, QS-620: bound, unbound and lookup-failed contexts carry the setting's paths with the harness's
    own places, as written, and apart those that exist."""
    write_settings(
        tmp_path, {"paths": {"shipped": ["lib", "gone.txt"], "product": ["t/"], "factory": ["ci/", "x.cfg"]}}
    )
    for name in ("lib", "ci", "docs/product"):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
    (tmp_path / "CLAUDE.md").write_text("", encoding="utf-8")
    (tmp_path / "x.cfg").symlink_to(tmp_path / "nowhere")  # a link git tracks, wherever it points
    monkeypatch.setattr(r, "_fetch_fields", lambda issue: ({}, False))
    contexts = {
        "bound": r.build_render_context(tmp_path, bound=True, issue=7, title="T", labels=[], fetch=False),
        "unbound": r.build_render_context(tmp_path, bound=False, fetch=False),
        "lookup_failed": r.build_render_context(tmp_path, bound=True, issue=7),
    }
    assert {name: ctx["facts_state"] for name, ctx in contexts.items()} == {name: name for name in contexts}
    for ctx in contexts.values():
        assert ctx["product_paths"] == ["lib", "gone.txt", "docs/product/", "t/"]
        assert ctx["product_staged"] == ["lib", "docs/product"]
        assert ctx["factory_paths"] == [
            *("SPHarness/", ".sph/", ".claude/", "docs/project/", "AGENTS.md", "CLAUDE.md"),
            *("ci/", "x.cfg"),
        ]
        assert ctx["factory_staged"] == [".sph", "docs/project", "CLAUDE.md", "ci", "x.cfg"]


@pytest.mark.real_paths
@pytest.mark.parametrize("content", [None, {"paths": {"others": []}}, {"paths": {"factory": [".sph/"]}}])
def test_paths_that_cannot_be_used_stop_the_render(tmp_path: Path, capsys, content) -> None:
    """QS-620 AC-2: the command exits 2 before it writes a file; a caller gets a RenderError, the same text in it."""
    write_sample_pages(tmp_path)
    tracked = tmp_path / ".sph" / "settings.json"
    if content is not None:
        write_settings(tmp_path, content)
    with pytest.raises(r.RenderError) as error:
        r.build_render_context(tmp_path, bound=False, fetch=False)
    assert str(error.value).startswith(f"{tracked}: paths")
    with pytest.raises(SystemExit) as exc:
        r.main(["--work-dir", str(tmp_path)])
    assert exc.value.code == 2
    assert json.loads(capsys.readouterr().out) == {"error": "bad project settings", "detail": str(error.value)}
    assert not (tmp_path / ".claude").exists()


@pytest.mark.real_paths
def test_the_render_reads_the_paths_of_the_worktree(sample: Sample, sample_worktree: Path) -> None:
    """QS-620 AC-3: not those of the main checkout."""
    write_settings(sample_worktree, {**sample.settings, "paths": {"shipped": ["other/"]}})
    assert r.build_render_context(sample_worktree, bound=False)["product_paths"] == ["other/", "docs/product/"]
    assert r.build_render_context(sample.main, bound=False)["product_paths"][0] == f"{SAMPLE_PRODUCT}/"


_NAME_KEYS = (
    "project_prefix",
    "task_ref",
    "task_ledger",
    "task_review_record",
    "branch_form",
    "ref_form",
    "parent_story_form",
)


def test_context_branch_main_is_unbound(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(r, "_current_branch", lambda wd: SAMPLE_BASE)
    ctx = r.build_render_context(tmp_path, fetch=False)
    assert ctx["issue"] is None
    assert ctx["facts_state"] == "unbound"


def test_context_lookup_failed_nonzero(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(r, "_current_branch", lambda wd: "SMP_7")
    monkeypatch.setattr(
        r.context_mod,
        "fetch_issue_fields",
        lambda issue: {"title": "", "labels": [], "body": ""},
    )
    ctx = r.build_render_context(tmp_path)
    assert ctx["facts_state"] == "lookup_failed"
    assert ctx["issue"] == 7
    # The issue is known even when its lookup failed: its values are rendered.
    assert ctx["task_issue"] == "7"
    assert ctx["lane"] is None


def test_context_lookup_failed_filenotfound(tmp_path: Path, monkeypatch) -> None:
    def _boom(issue):
        raise FileNotFoundError("gh missing")

    monkeypatch.setattr(r, "_current_branch", lambda wd: "SMP_7")
    monkeypatch.setattr(r.context_mod, "fetch_issue_fields", _boom)
    ctx = r.build_render_context(tmp_path)
    assert ctx["facts_state"] == "lookup_failed"


def test_context_title_none_bound_defaults(tmp_path: Path) -> None:
    ctx = r.build_render_context(
        tmp_path,
        bound=True,
        issue=42,
        labels=[],
        fetch=False,
    )
    # labels=[] (not None) → lane None; title None → "Issue #42"
    assert ctx["title"] == "Issue #42"
    assert ctx["lane"] is None


def test_context_labels_none_lane_none(tmp_path: Path) -> None:
    ctx = r.build_render_context(
        tmp_path,
        bound=True,
        issue=42,
        title="T",
        labels=None,
        fetch=False,
    )
    assert ctx["lane"] is None


# ---------------------------------------------------------------------------
# _current_branch / _fetch_fields
# ---------------------------------------------------------------------------


def test_current_branch_oserror(monkeypatch) -> None:
    def _boom(*a, **k):
        raise FileNotFoundError

    monkeypatch.setattr(r, "run_git", _boom)
    assert r._current_branch("/x") is None


def test_current_branch_nonzero(monkeypatch) -> None:
    monkeypatch.setattr(
        r,
        "run_git",
        lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "err"),
    )
    assert r._current_branch("/x") is None


def test_current_branch_ok(monkeypatch) -> None:
    monkeypatch.setattr(
        r,
        "run_git",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, "SMP_5\n", ""),
    )
    assert r._current_branch("/x") == "SMP_5"


def test_current_branch_empty(monkeypatch) -> None:
    monkeypatch.setattr(
        r,
        "run_git",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, "\n", ""),
    )
    assert r._current_branch("/x") is None


# ---------------------------------------------------------------------------
# render_all mechanics over synthetic templates
# ---------------------------------------------------------------------------


def _synthetic_context(tmp_path: Path, **over) -> dict:
    base = {
        "branch": None,
        "issue": None,
        "title": None,
        "labels": None,
        "lane": None,
        "kind": None,
        "target": None,
        "worktree": str(tmp_path),
        "story_file": None,
        "task_issue": "<N>",
        "task_branch": "SMP_<N>",
        "task_worktree": "<worktree>",
        "task_story": "docs/stories/SMP-<N>.story.md",
        "base_branch": SAMPLE_BASE,
        "base_ref": f"origin/{SAMPLE_BASE}",
        "model": "inherit",
        "facts_state": "unbound",
    }
    base.update(over)
    return base


def test_render_custom_delimiters_and_macro(tmp_path: Path) -> None:
    tdir = _synthetic_templates(tmp_path)
    out = tmp_path / "out"
    written = r.render_all(
        tmp_path,
        context=_synthetic_context(tmp_path),
        out_root=out,
        templates_dir=tdir,
    )
    assert written == [out / ".claude" / "agents" / "sph-synthetic.md"]
    text = written[0].read_text()
    assert "literal {{issue}} and {% raw %} stay inert" in text
    assert "hello world from sph-synthetic" in text


def test_render_strict_undefined(tmp_path: Path) -> None:
    tdir = tmp_path / "t"
    tdir.mkdir()
    _write(tdir / "_base.md.j2", "[% block body %][% endblock %]\n")
    _write(tdir / "sph-x.md.j2", '[% extends "_base.md.j2" %][% block body %][[ nope ]][% endblock %]')
    with pytest.raises(r.RenderError):
        r.render_all(tmp_path, context=_synthetic_context(tmp_path), out_root=tmp_path / "o", templates_dir=tdir)


def test_render_deterministic(tmp_path: Path) -> None:
    tdir = _synthetic_templates(tmp_path)
    ctx = _synthetic_context(tmp_path)
    a = tmp_path / "a"
    b = tmp_path / "b"
    r.render_all(tmp_path, context=ctx, out_root=a, templates_dir=tdir)
    r.render_all(tmp_path, context=ctx, out_root=b, templates_dir=tdir)
    assert (a / ".claude" / "agents" / "sph-synthetic.md").read_bytes() == (
        b / ".claude" / "agents" / "sph-synthetic.md"
    ).read_bytes()


# ---------------------------------------------------------------------------
# QS-617 — the required and the optional pages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "missing",
    [
        ["docs/project/context.md"],
        ["docs/project/rules.md"],
        ["docs/product/principles.md"],
        ["docs/project/context.md", "docs/project/rules.md", "docs/product/principles.md"],
    ],
    ids=["context", "rules", "principles", "all"],
)
@pytest.mark.parametrize("directory", [False, True], ids=["absent", "a-directory"])
def test_a_missing_required_page_stops_the_render(tmp_path: Path, missing: list[str], directory: bool) -> None:
    """AC-5: one message names the tree and every missing page, a directory in a page's place included; no agent is
    written, and none is removed."""
    for page in missing:
        (tmp_path / page).unlink()
        if directory:
            (tmp_path / page).mkdir()
    out = tmp_path / "out"
    planted = _stale_agents(out)
    tdir = _synthetic_templates(tmp_path)
    with pytest.raises(r.RenderError) as exc:
        r.render_all(tmp_path, context=_synthetic_context(tmp_path), out_root=out, templates_dir=tdir)
    assert str(exc.value) == f"required page missing in {tmp_path}: {', '.join(missing)}"
    assert not (out / ".claude" / "agents" / "sph-synthetic.md").exists()
    assert all(path.is_file() for path in planted["orphan"] + planted["kept"])


def test_the_command_names_the_missing_page(tmp_path: Path, capsys) -> None:
    """AC-5: ``error: `` on stderr and exit 1, as for the other render errors."""
    (tmp_path / "docs/project/rules.md").unlink()
    assert r.main(["--work-dir", str(tmp_path)]) == 1
    captured = capsys.readouterr()
    assert captured.err == f"error: required page missing in {tmp_path}: docs/project/rules.md\n"
    assert captured.out == ""
    assert not (tmp_path / ".claude").exists()


def _write_optional_pages(root: Path, pages: tuple[str, ...]) -> None:
    for page in pages:
        _write(root / page, "# A page\n")


def test_the_context_lists_the_optional_pages_that_exist(tmp_path: Path) -> None:
    """The files of the work dir, in the order of ``targets.OPTIONAL_PAGES``; a directory is not a page."""
    index, architecture, gate = targets.OPTIONAL_PAGES
    assert r.build_render_context(tmp_path, bound=False, fetch=False)["optional_pages"] == []
    _write_optional_pages(tmp_path, (gate, index))
    (tmp_path / architecture).mkdir()
    for bound in (True, False):
        ctx = r.build_render_context(tmp_path, bound=bound, issue=7 if bound else None, title="T", fetch=False)
        assert ctx["optional_pages"] == [index, gate]


def test_render_tail_normalised(tmp_path: Path) -> None:
    tdir = tmp_path / "t"
    tdir.mkdir()
    _write(tdir / "_base.md.j2", "[% block body %][% endblock %]")
    _write(tdir / "sph-x.md.j2", '[% extends "_base.md.j2" %][% block body %]body\n\n\n[% endblock %]')
    out = tmp_path / "o"
    r.render_all(tmp_path, context=_synthetic_context(tmp_path), out_root=out, templates_dir=tdir)
    text = (out / ".claude" / "agents" / "sph-x.md").read_text()
    assert text.endswith("body\n")
    assert not text.endswith("\n\n")


def test_render_writes_nothing_to_stdout(tmp_path: Path, capsys) -> None:
    tdir = _synthetic_templates(tmp_path)
    r.render_all(tmp_path, context=_synthetic_context(tmp_path), out_root=tmp_path / "o", templates_dir=tdir)
    captured = capsys.readouterr()
    assert captured.out == ""


def _stale_agents(out: Path) -> dict[str, list[Path]]:
    """Plant an orphan ``sph-*.md``, a non-``sph`` file and a non-agent file."""
    agents = out / ".claude" / "agents"
    _write(agents / "sph-review-task.md", "a phase removed from the templates\n")
    _write(agents / "my-own-agent.md", "not an sph agent\n")
    _write(agents / "sph-notes.txt", "not an agent file\n")
    _write(out / ".claude" / "sph-elsewhere.md", "not in agents/\n")
    return {
        "orphan": [agents / "sph-review-task.md"],
        "kept": [agents / "my-own-agent.md", agents / "sph-notes.txt", out / ".claude" / "sph-elsewhere.md"],
    }


def test_render_prunes_orphans(tmp_path: Path) -> None:
    """A rendered ``sph-*.md`` without a template is removed."""
    tdir = _synthetic_templates(tmp_path)
    out = tmp_path / "out"
    planted = _stale_agents(out)
    written = r.render_all(tmp_path, context=_synthetic_context(tmp_path), out_root=out, templates_dir=tdir)
    assert len(written) == 1
    assert all(p.is_file() for p in written)
    assert not any(p.exists() for p in planted["orphan"])
    assert all(p.is_file() for p in planted["kept"])
    assert {p.name for p in (out / ".claude" / "agents").glob("sph-*.md")} == {"sph-synthetic.md"}


def test_render_error_prunes_nothing(tmp_path: Path) -> None:
    """A render that fails — at any template, before or after others were written — deletes nothing."""
    tdir = _synthetic_templates(tmp_path)
    # Sorted after ``sph-synthetic``: the first template is already written when this one fails.
    _write(tdir / "sph-zz-broken.md.j2", '[% extends "_base.md.j2" %][% block body %][[ nope ]][% endblock %]')
    out = tmp_path / "out"
    planted = _stale_agents(out)
    with pytest.raises(r.RenderError):
        r.render_all(tmp_path, context=_synthetic_context(tmp_path), out_root=out, templates_dir=tdir)
    assert (out / ".claude" / "agents" / "sph-synthetic.md").is_file()
    assert all(p.is_file() for p in planted["orphan"] + planted["kept"])


def test_render_prune_survives_an_unremovable_orphan(tmp_path: Path, monkeypatch) -> None:
    """The render succeeded: a file that cannot be removed is left in place, not an error."""
    tdir = _synthetic_templates(tmp_path)
    out = tmp_path / "out"
    planted = _stale_agents(out)

    def _deny(self: Path, *a, **k) -> None:
        raise PermissionError(str(self))

    monkeypatch.setattr(Path, "unlink", _deny)
    written = r.render_all(tmp_path, context=_synthetic_context(tmp_path), out_root=out, templates_dir=tdir)
    assert len(written) == 1
    assert all(p.is_file() for p in planted["orphan"])


def test_render_underscore_files_skipped(tmp_path: Path) -> None:
    tdir = _synthetic_templates(tmp_path)
    written = r.render_all(tmp_path, context=_synthetic_context(tmp_path), out_root=tmp_path / "o", templates_dir=tdir)
    stems = {p.name for p in written}
    assert stems == {"sph-synthetic.md"}


def test_render_atomic_write_failure_leaves_no_temp(tmp_path: Path, monkeypatch) -> None:
    tdir = _synthetic_templates(tmp_path)
    out = tmp_path / "o"

    def _boom(src, dst):
        raise OSError("replace failed")

    monkeypatch.setattr(r.os, "replace", _boom)
    with pytest.raises(r.RenderError):
        r.render_all(tmp_path, context=_synthetic_context(tmp_path), out_root=out, templates_dir=tdir)
    # no leftover temp siblings
    agents_dir = out / ".claude" / "agents"
    leftovers = list(agents_dir.glob("*.tmp")) if agents_dir.exists() else []
    assert leftovers == []


def test_render_context_none_defaults(tmp_path: Path, monkeypatch) -> None:
    # context=None → policy path (model=None); a stem with no policy row
    # is a RenderError naming the stem and models.py (D8).
    tdir = _synthetic_templates(tmp_path)
    monkeypatch.setattr(r, "_current_branch", lambda wd: None)
    with pytest.raises(r.RenderError, match=r"sph-synthetic.*models\.py"):
        r.render_all(tmp_path, out_root=tmp_path / "o", templates_dir=tdir)


def test_policy_error_precedes_any_write(tmp_path: Path) -> None:
    # Two stems: sph-finish-task (has a row) sorts before sph-synthetic (none).
    # The pre-pass must raise before ANY agent file is written (AC4).
    tdir = _synthetic_templates(tmp_path)
    _write(
        tdir / "sph-finish-task.md.j2",
        '[% extends "_base.md.j2" %][% block body %]finish[% endblock %]\n',
    )
    out = tmp_path / "o"
    with pytest.raises(r.RenderError, match=r"sph-synthetic.*models\.py"):
        r.render_all(
            tmp_path,
            context=_synthetic_context(tmp_path, model=None),
            out_root=out,
            templates_dir=tdir,
        )
    agents = out / ".claude" / "agents"
    assert not agents.exists() or not list(agents.glob("*.md"))


def test_render_policy_path_resolves_model_and_effort(tmp_path: Path) -> None:
    tdir = tmp_path / "t"
    tdir.mkdir()
    _write(tdir / "_base.md.j2", "model=[[ model ]] effort=[[ effort ]]\n")
    _write(tdir / "sph-finish-task.md.j2", '[% extends "_base.md.j2" %]')
    _write(tdir / "sph-create-plan.md.j2", '[% extends "_base.md.j2" %]')
    out = tmp_path / "o"
    r.render_all(
        tmp_path,
        context=_synthetic_context(tmp_path, model=None, lane="feature-factory"),
        out_root=out,
        templates_dir=tdir,
    )
    agents_c = out / ".claude" / "agents"
    assert (agents_c / "sph-finish-task.md").read_text() == f"model={models.MODELS['fast']} effort=None\n"
    assert (agents_c / "sph-create-plan.md").read_text() == f"model={models.MODELS['frontier']} effort=high\n"


def test_render_context_missing_model_key_applies_policy(tmp_path: Path) -> None:
    # A hand-built context that omits "model" must take the policy path
    # exactly like build_render_context's model=None default.
    tdir = tmp_path / "t"
    tdir.mkdir()
    _write(tdir / "_base.md.j2", "model=[[ model ]] effort=[[ effort ]]\n")
    _write(tdir / "sph-finish-task.md.j2", '[% extends "_base.md.j2" %]')
    _write(tdir / "sph-implement-task.md.j2", '[% extends "_base.md.j2" %]')
    ctx = _synthetic_context(tmp_path)
    del ctx["model"]
    out = tmp_path / "o"
    r.render_all(tmp_path, context=ctx, out_root=out, templates_dir=tdir)
    agents_c = out / ".claude" / "agents"
    assert (agents_c / "sph-finish-task.md").read_text() == f"model={models.MODELS['fast']} effort=None\n"
    assert (agents_c / "sph-implement-task.md").read_text() == f"model={models.MODELS['deep']} effort=high\n"


def test_render_model_scalar_and_mapping(tmp_path: Path) -> None:
    tdir = _synthetic_templates(tmp_path)

    def rendered(name: str, model: object) -> str:
        out = tmp_path / name
        r.render_all(tmp_path, context=_synthetic_context(tmp_path, model=model), out_root=out, templates_dir=tdir)
        return (out / ".claude" / "agents" / "sph-synthetic.md").read_text()

    assert "model=some-model-id\n" in rendered("mapping", {"sph-synthetic": "some-model-id"})
    # An explicit *class* is translated to its model.
    assert f"model={models.MODELS['deep']}\n" in rendered("class", "deep")
    # A bare alias or a full ID is emitted verbatim (the override contract:
    # pass a class, or own the literal's validity).
    for value in ("opus", "claude-opus-4-8"):
        assert f"model={value}\n" in rendered(f"literal-{value}", value)


def test_render_mapping_leaves_an_unnamed_stem_on_the_policy(tmp_path: Path) -> None:
    tdir = tmp_path / "t"
    tdir.mkdir()
    _write(tdir / "_base.md.j2", "model=[[ model ]] effort=[[ effort ]]\n")
    _write(tdir / "sph-finish-task.md.j2", '[% extends "_base.md.j2" %]')
    out = tmp_path / "o"
    r.render_all(
        tmp_path,
        context=_synthetic_context(tmp_path, model={"sph-other": "x"}),
        out_root=out,
        templates_dir=tdir,
    )
    assert (
        out / ".claude" / "agents" / "sph-finish-task.md"
    ).read_text() == f"model={models.MODELS['fast']} effort=None\n"


def test_default_dirs_work_dir_first(tmp_path: Path) -> None:
    (tmp_path / "SPHarness" / "scripts" / "agent_templates").mkdir(parents=True)
    assert r._default_templates_dir(tmp_path) == tmp_path / "SPHarness" / "scripts" / "agent_templates"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert r._default_templates_dir(empty) == Path(r.__file__).parent / "agent_templates"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_main_in_process(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setattr(r, "_current_branch", lambda wd: None)
    rc = r.main(["--work-dir", str(tmp_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert str(tmp_path / ".claude" / "agents") in out
    assert {p.stem for p in (tmp_path / ".claude" / "agents").glob("*.md")} == r.ORCHESTRATORS | r.SUBAGENTS


def test_main_render_error(tmp_path: Path, capsys, monkeypatch) -> None:
    def _boom(*a, **k):
        raise r.RenderError("boom")

    monkeypatch.setattr(r, "render_all", _boom)
    rc = r.main(["--work-dir", str(tmp_path)])
    assert rc == 1
    assert "boom" in capsys.readouterr().err


def test_main_subprocess(sample_worktree: Path) -> None:
    """The script renders into a worktree of the sample, on a branch that is not a task branch, with its names."""
    work_dir = sample_worktree
    before = {p for p in work_dir.rglob("*") if ".git" not in p.relative_to(work_dir).parts}
    result = subprocess.run(
        [sys.executable, str(HARNESS_SCRIPTS / "render_agents.py"), "--work-dir", str(work_dir)],
        cwd=work_dir,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    agents = work_dir / ".claude" / "agents"
    assert {p.stem for p in agents.glob("*.md")} == r.ORCHESTRATORS | r.SUBAGENTS
    added = {p for p in work_dir.rglob("*") if ".git" not in p.relative_to(work_dir).parts} - before
    assert added == {work_dir / ".claude", agents, *agents.glob("*.md")}
    assert SAMPLE_NAMES.story_path("<N>") in (agents / "sph-implement-setup-task.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Real templates — registry
# ---------------------------------------------------------------------------


def test_registry_invariants() -> None:
    assert r.LANE_AWARE <= r.ORCHESTRATORS
    assert set() == r.ORCHESTRATORS & r.SUBAGENTS
    glob = {p.name.removesuffix(".md.j2") for p in TEMPLATES_DIR.glob("*.md.j2") if not p.name.startswith("_")}
    assert glob == r.ORCHESTRATORS | r.SUBAGENTS


# ---------------------------------------------------------------------------
# Real templates — render fixtures
# ---------------------------------------------------------------------------


def _leaks(texts: dict[str, str]) -> dict[str, list[str]]:
    """The rendered agents that leak a prefix (``leaked_prefixes``, no exemption), each with what it leaks."""
    return {name: found for name, text in texts.items() if (found := leaked_prefixes(text, exempt=False))}


def _render_real(tmp_path: Path, *, bound: bool, labels: list[str] | None = None, issue: int = 42, names=None) -> Path:
    write_sample_pages(tmp_path)
    if bound and labels is not None:
        out = tmp_path / ("bound-" + "-".join(lbl.replace(":", "_") for lbl in labels))
    else:
        out = tmp_path / ("bound" if bound else "unbound")
    if bound:
        ctx = r.build_render_context(
            tmp_path,
            bound=True,
            issue=issue,
            title="A title",
            labels=labels if labels is not None else ["kind:feature", "target:factory"],
            fetch=False,
            names=names,
        )
    else:
        ctx = r.build_render_context(tmp_path, bound=False, fetch=False, names=names)
    r.render_all(tmp_path, context=ctx, out_root=out, templates_dir=TEMPLATES_DIR)
    return out


def test_all_templates_render_both_modes(tmp_path: Path) -> None:
    for bound in (False, True):
        out = _render_real(tmp_path, bound=bound)
        files = list((out / ".claude" / "agents").glob("*.md"))
        assert {f.stem for f in files} == r.ORCHESTRATORS | r.SUBAGENTS
        for f in files:
            text = f.read_text()
            assert "[[" not in text
            assert "[%" not in text


def test_claude_frontmatter_contract(tmp_path: Path) -> None:
    out = _render_real(tmp_path, bound=False)
    for f in (out / ".claude" / "agents").glob("*.md"):
        stem = f.name.removesuffix(".md")
        fm = _frontmatter(f.read_text())
        data = yaml.safe_load(fm)
        assert data["name"] == stem
        assert data["description"]
        assert data["tools"]
        cls = models.resolve(None, stem)
        assert data["model"] == models.model_for(cls)
        # Effort present for deep/frontier/light, absent for fast.
        assert data.get("effort") == models.effort_for(cls)
    for stem in ("sph-finish-task", "sph-release"):
        data = yaml.safe_load(_frontmatter((out / ".claude" / "agents" / f"{stem}.md").read_text()))
        assert "effort" not in data


@pytest.mark.parametrize(
    ("labels", "stem", "expected"),
    [
        (["kind:feature", "target:factory"], "sph-create-plan", "frontier"),
        (["kind:bug", "target:product"], "sph-diagnose-task", "deep"),
    ],
)
def test_claude_frontmatter_model_by_lane(tmp_path: Path, labels: list[str], stem: str, expected: str) -> None:
    out = _render_real(tmp_path, bound=True, labels=labels)
    data = yaml.safe_load(_frontmatter((out / ".claude" / "agents" / f"{stem}.md").read_text()))
    assert data["model"] == models.MODELS[expected]


def _frontmatter(text: str) -> str:
    lines = text.split("\n")
    assert lines[0] == "---"
    close = lines.index("---", 1)
    return "\n".join(lines[1:close])


_TASK_PLACEHOLDERS = ("{{issue}}", "{{branch}}", "{{worktree}}", "{{story_file}}")


@pytest.mark.parametrize("labels", [["kind:feature", "target:product"], ["kind:bug", "target:product"]])
def test_bound_render_prints_the_task_values(tmp_path: Path, labels: list[str]) -> None:
    """Bound: every orchestrator carries the facts, the values are printed in the body; a sub-agent carries
    no facts."""
    out = _render_real(tmp_path, bound=True, labels=labels)
    for stem in r.ORCHESTRATORS | r.SUBAGENTS:
        text = (out / ".claude" / "agents" / f"{stem}.md").read_text()
        assert ("A title" in text) is (stem in r.ORCHESTRATORS), stem
        if stem in r.ORCHESTRATORS:
            assert not [p for p in _TASK_PLACEHOLDERS if p in text], stem
    plan = (out / ".claude" / "agents" / "sph-create-plan.md").read_text()
    assert "git add docs/stories/SMP-42.story.md" in plan
    assert '--work-dir "' + str(tmp_path.resolve()) + '"' in plan
    assert "--issue 42" in plan


_RAW_PYTEST_RULE = (
    "Raw `pytest` runs one test, by its node id, to debug a failure the gate reported "
    "(`pytest <file>::<test> -v`; under `SPHarness/tests`, "
    "`.sph/venv/bin/python -m pytest <file>::<test> --confcutdir=SPHarness/tests`): never a file or a directory."
)


@pytest.mark.parametrize(
    "labels",
    [
        ["kind:feature", "target:product"],
        ["kind:bug", "target:product"],
        ["kind:feature", "target:factory"],
        ["kind:bug", "target:factory"],
        [],
    ],
)
def test_implement_prompts_fit_their_line_budget(tmp_path: Path, labels: list[str]) -> None:
    """An implement prompt is read whole at every session: 520 lines at most, whatever the lane (QS-596 AC-7).

    QS-569 AC-6: each one also says raw `pytest` is for one test, by its node id.
    """
    out = _render_real(tmp_path, bound=True, labels=labels)
    for stem in ("sph-implement-task", "sph-implement-setup-task"):
        text = (out / ".claude" / "agents" / f"{stem}.md").read_text()
        count = len(text.splitlines())
        assert count <= 520, f"{stem}: {count} lines"
        assert _RAW_PYTEST_RULE in " ".join(text.split()), stem


def test_render_with_another_prefix_writes_that_prefix_only(tmp_path: Path, monkeypatch) -> None:
    """QS-519 AC-5: with another prefix, every rendered agent writes it, and none writes the sample's prefix or the
    default one.

    ``work_dir`` is outside any repository and the branch is patched away, so
    no real branch name reaches the render.
    """
    monkeypatch.setattr(r, "_current_branch", lambda wd: None)
    zz = task_names.TaskNames("ZZ")
    plans = {}
    for bound in (False, True):
        agents = _render_real(tmp_path, bound=bound, issue=7, names=zz) / ".claude" / "agents"
        texts = {f.name: f.read_text() for f in agents.glob("*.md")}
        assert texts
        assert _leaks(texts) == {}
        assert "the ZZ pipeline" in texts["sph-create-plan.md"]
        assert "ZZ_FINDINGS" in texts["sph-implement-setup-task.md"]
        plans[bound] = texts["sph-create-plan.md"]
    assert "git add docs/stories/ZZ-7.story.md" in plans[True]
    assert "git add docs/stories/ZZ-<N>.story.md" in plans[False]


# Every task-dependent state the templates branch on: each lane, one axis alone, no axis.
_EVERY_LANE_LABELS = [
    *([f"kind:{kind}", f"target:{target}"] for kind in targets.KINDS for target in targets.TARGETS),
    *([f"kind:{kind}"] for kind in targets.KINDS),
    *([f"target:{target}"] for target in targets.TARGETS),
    [],
]


# The agents that settle, report or judge a breach of a principle, in every lane; ``principles_readers`` adds the
# reviewer of a factory plan.
_PRINCIPLES_READERS = {
    "sph-create-plan",
    "sph-diagnose-task",
    "sph-implement-task",
    "sph-implement-setup-task",
    "sph-plan-dev-proxy",
    "sph-diag-fix-minimalist",
    "sph-review-fit-auditor",
    "sph-review-correctness-hunter",
    "sph-review-finding-verifier",
}


def principles_readers(labels: list[str] | None) -> set[str]:
    """The agents that read the principles with these labels; ``None`` is a render with no task bound."""
    factory = labels is not None and "target:factory" in labels
    return _PRINCIPLES_READERS | ({"sph-plan-concrete-planner"} if factory else set())


@pytest.mark.parametrize("labels", [None, *_EVERY_LANE_LABELS], ids=str)
def test_the_agents_that_read_the_principles(tmp_path: Path, labels: list[str] | None) -> None:
    """QS-619 AC-3: in every lane and unbound, those that settle, report or judge a breach, and no other; the factory's
    implementer reads the project's context too."""
    agents = _render_real(tmp_path, bound=labels is not None, labels=labels) / ".claude" / "agents"
    texts = {path.stem: path.read_text(encoding="utf-8") for path in agents.glob("*.md")}
    assert {stem for stem, text in texts.items() if "docs/product/principles.md" in text} == principles_readers(labels)
    implementer = " ".join(texts["sph-implement-setup-task"].split())
    assert (
        "Read `SPHarness/docs/rules.md`, `docs/project/rules.md`, `docs/project/context.md` and "
        "`docs/product/principles.md`"
    ) in implementer


@pytest.mark.parametrize("labels", _EVERY_LANE_LABELS, ids=lambda labels: "+".join(labels) or "no-labels")
def test_every_lane_renders_the_prefix_it_is_given(tmp_path: Path, monkeypatch, labels: list[str]) -> None:
    """QS-520 F-009: rendered with another prefix than the project's, no agent holds the project's, on every branch
    the task's labels choose."""
    monkeypatch.setattr(r, "_current_branch", lambda wd: None)
    agents = _render_real(tmp_path, bound=True, labels=labels, issue=7, names=task_names.TaskNames("ZZ"))
    texts = {f.name: f.read_text() for f in (agents / ".claude" / "agents").glob("*.md")}
    assert texts
    assert _leaks(texts) == {}


@pytest.mark.parametrize(
    "labels",
    [None, *_EVERY_LANE_LABELS],
    ids=lambda labels: "unbound" if labels is None else "+".join(labels) or "no-labels",
)
def test_an_optional_page_is_named_only_when_it_exists(tmp_path: Path, labels: list[str] | None) -> None:
    """QS-617 AC-6: with the required pages alone no agent names an optional one; with them, the index and the
    architecture are named, each by the agents that read it."""
    index, architecture, gate = targets.OPTIONAL_PAGES

    def naming(page: str) -> set[str]:
        agents = _render_real(tmp_path, bound=labels is not None, labels=labels) / ".claude" / "agents"
        return {path.stem for path in agents.glob("*.md") if page in path.read_text(encoding="utf-8")}

    assert {page: naming(page) for page in targets.OPTIONAL_PAGES} == {page: set() for page in targets.OPTIONAL_PAGES}
    _write_optional_pages(tmp_path, (index,))
    assert naming(index) == r.ORCHESTRATORS
    assert naming(architecture) == set()
    _write_optional_pages(tmp_path, (architecture, gate))
    assert naming(index) == r.ORCHESTRATORS
    assert naming(architecture) == {"sph-create-plan", "sph-diagnose-task"}


def test_a_failed_lookup_renders_the_prefix_it_is_given(tmp_path: Path, monkeypatch) -> None:
    """QS-520 F-009: the third ``facts_state``, ``lookup_failed``, rendered with another prefix."""
    monkeypatch.setattr(r, "_current_branch", lambda wd: None)
    monkeypatch.setattr(r, "_fetch_fields", lambda issue: ({}, False))
    ctx = r.build_render_context(tmp_path, bound=True, issue=7, names=task_names.TaskNames("ZZ"))
    assert ctx["facts_state"] == "lookup_failed"
    out = tmp_path / "lookup-failed"
    r.render_all(tmp_path, context=ctx, out_root=out, templates_dir=TEMPLATES_DIR)
    texts = {f.name: f.read_text() for f in (out / ".claude" / "agents").glob("*.md")}
    assert texts
    assert _leaks(texts) == {}


def test_leaked_prefixes_bites_through_the_renderer(tmp_path: Path) -> None:
    """<prefix>-556 AC-6: rendered with another prefix, a past-task reference of the sample's outside a Jinja
    comment is a leak, the same inside one is none, and the sample's prefix in a template's text is one."""
    reference = f"{SAMPLE_PREFIX}-466"
    tdir = tmp_path / "templates"
    tdir.mkdir()
    _write(tdir / "_base.md.j2", "[% block body %][% endblock %]\n")
    bodies = {
        "sph-outside": f"see {reference} in [[ branch_form ]]",
        "sph-inside": f"{{# see {reference} #}}plain [[ branch_form ]]",
        "sph-sample": f"the {SAMPLE_PREFIX} pipeline in [[ branch_form ]]",
    }
    for stem, body in bodies.items():
        _write(tdir / f"{stem}.md.j2", f'[% extends "_base.md.j2" %][% block body %]{body}\n[% endblock %]\n')
    ctx = r.build_render_context(tmp_path, bound=False, fetch=False, model="inherit", names=task_names.TaskNames("ZZ"))
    out = tmp_path / "out"
    r.render_all(tmp_path, context=ctx, out_root=out, templates_dir=tdir)
    texts = {f.stem: f.read_text() for f in (out / ".claude" / "agents").glob("*.md")}
    assert set(texts) == set(bodies)
    assert all("ZZ_<N>" in text for text in texts.values())
    assert leaked_prefixes(texts["sph-outside"], exempt=False) == [SAMPLE_PREFIX]
    assert leaked_prefixes(texts["sph-inside"], exempt=False) == []
    assert leaked_prefixes(texts["sph-sample"], exempt=False) == [SAMPLE_PREFIX]


def test_the_product_implement_agent_stages_and_edits_the_sample_product(tmp_path: Path) -> None:
    """QS-581 AC-2: rendered for the sample, the product implement agent stages exactly the sample's product paths and
    the story directory, and its edit scope names each product path."""
    text = (_render_real(tmp_path, bound=False) / ".claude" / "agents" / "sph-implement-task.md").read_text()
    product = [*SAMPLE_PATHS["shipped"], "docs/product/", *SAMPLE_PATHS["product"]]
    # Of the sample's paths, the rendered tree holds the pages alone.
    assert _STAGING_RE.findall(text) == ["docs/product docs/stories/"]
    scope = section(text, "**Edit scope.**", "**Docs.**")
    assert [path for path in product if f"`{path}`" not in scope] == []


def test_the_factory_implement_agent_may_edit_every_factory_path(tmp_path: Path) -> None:
    """QS-620 AC-6: the harness's places, the setting's factory paths, the one that does not exist included, and
    ``docs/``."""
    agents = _render_real(tmp_path, bound=False) / ".claude" / "agents"
    text = (agents / "sph-implement-setup-task.md").read_text()
    scope = section(text, "**Edit scope.**", "**Discoveries.**")
    factory = [*targets.FACTORY_PLACES, *SAMPLE_PATHS["factory"], "docs/"]
    assert [path for path in factory if f"`{path}`" not in scope] == []
    assert _STAGING_RE.findall(text) == ["docs/project docs/"]


@pytest.mark.parametrize("labels", [None, *_EVERY_LANE_LABELS], ids=str)
def test_no_agent_names_a_tool_of_the_projects_gate(tmp_path: Path, labels: list[str] | None) -> None:
    """QS-620 AC-9: the two reviewers leave to the project's gate what it checks, and name its page."""
    agents = _render_real(tmp_path, bound=labels is not None, labels=labels) / ".claude" / "agents"
    texts = {path.stem: path.read_text(encoding="utf-8") for path in agents.glob("*.md")}
    assert [stem for stem, text in texts.items() if re.search(r"\b(?:ruff|mypy)\b", text, re.IGNORECASE)] == []
    left = (
        "the linter, the formatter or the type checker of the project's quality gate reports "
        '(`docs/project/rules.md`, "The quality gate")'
    )
    assert {stem for stem, text in texts.items() if left in " ".join(text.split())} == {
        "sph-review-correctness-hunter",
        "sph-review-fit-auditor",
    }


def test_unbound_render_prints_placeholders(tmp_path: Path) -> None:
    out = _render_real(tmp_path, bound=False)
    plan = (out / ".claude" / "agents" / "sph-create-plan.md").read_text()
    assert "git add docs/stories/SMP-<N>.story.md" in plan
    assert '--work-dir "<worktree>"' in plan
    assert not [p for p in _TASK_PLACEHOLDERS if p in plan]


def test_render_load_time_template_error_wrapped(tmp_path: Path) -> None:
    """QS-357 review-fix #02 S3: a Jinja error at template *load* time is
    wrapped as RenderError, not left to escape as a raw TemplateError."""
    tdir = tmp_path / "t"
    tdir.mkdir()
    _write(tdir / "_base.md.j2", "[% block body %][% endblock %]\n")
    # Unterminated variable → TemplateSyntaxError at get_template (load) time.
    _write(
        tdir / "sph-bad.md.j2",
        '[% extends "_base.md.j2" %][% block body %][[ 1 + [% endblock %]',
    )
    with pytest.raises(r.RenderError):
        r.render_all(
            tmp_path,
            context=_synthetic_context(tmp_path),
            out_root=tmp_path / "o",
            templates_dir=tdir,
        )


def test_render_non_utf8_template_wrapped(tmp_path: Path) -> None:
    """QS-357 review-fix #03 M1: a non-UTF-8 byte in a template raises
    UnicodeDecodeError (a ValueError) at load — wrap it as RenderError."""
    tdir = tmp_path / "t"
    tdir.mkdir()
    _write(tdir / "_base.md.j2", "[% block body %][% endblock %]\n")
    (tdir / "sph-bad.md.j2").write_bytes(b'[% extends "_base.md.j2" %][% block body %]\xff\xfe[% endblock %]')
    with pytest.raises(r.RenderError):
        r.render_all(
            tmp_path,
            context=_synthetic_context(tmp_path),
            out_root=tmp_path / "o",
            templates_dir=tdir,
        )


@pytest.mark.skipif(
    hasattr(__import__("os"), "geteuid") and __import__("os").geteuid() == 0, reason="root bypasses file permissions"
)
def test_render_unreadable_template_wrapped(tmp_path: Path) -> None:
    """QS-357 review-fix #03 M1: an unreadable template file (mode 000)
    raises PermissionError (an OSError) at load — wrap it as RenderError."""
    tdir = tmp_path / "t"
    tdir.mkdir()
    _write(tdir / "_base.md.j2", "[% block body %][% endblock %]\n")
    bad = tdir / "sph-bad.md.j2"
    bad.write_text('[% extends "_base.md.j2" %][% block body %]x[% endblock %]')
    bad.chmod(0o000)
    try:
        with pytest.raises(r.RenderError):
            r.render_all(
                tmp_path,
                context=_synthetic_context(tmp_path),
                out_root=tmp_path / "o",
                templates_dir=tdir,
            )
    finally:
        bad.chmod(0o644)


def test_render_unreadable_templates_dir_wrapped(tmp_path: Path) -> None:
    """QS-357 review-fix #03 N9: an unreadable / empty templates dir is a
    RenderError degradation, not a silent no-op or uncaught PermissionError."""
    empty = tmp_path / "empty_templates"
    empty.mkdir()
    with pytest.raises(r.RenderError):
        r.render_all(
            tmp_path,
            context=_synthetic_context(tmp_path),
            out_root=tmp_path / "o",
            templates_dir=empty,
        )


def test_render_discover_oserror_wrapped(tmp_path: Path, monkeypatch) -> None:
    """QS-357 review-fix #03 N9: an OSError from template discovery (e.g. an
    unreadable dir on a platform whose glob raises) is wrapped as RenderError."""

    def _boom(_dir):
        raise PermissionError("dir unreadable")

    monkeypatch.setattr(r, "_discover_stems", _boom)
    with pytest.raises(r.RenderError, match="templates dir"):
        r.render_all(
            tmp_path,
            context=_synthetic_context(tmp_path),
            out_root=tmp_path / "o",
            templates_dir=tmp_path,
        )


def test_atomic_write_parent_is_file_wrapped(tmp_path: Path) -> None:
    """QS-357 review-fix #04 M2: mkdir/mkstemp OSError (parent occupied by a
    file) is wrapped as RenderError, not left to escape."""
    blocker = tmp_path / "blk"
    blocker.write_text("x")
    with pytest.raises(r.RenderError, match="could not write"):
        r._atomic_write(blocker / "sub" / "out.md", "text")


def test_atomic_write_surrogate_wrapped(tmp_path: Path) -> None:
    """QS-357 review-fix #04 S6: a lone surrogate raises UnicodeEncodeError
    (a ValueError) on write — wrap it as RenderError."""
    with pytest.raises(r.RenderError, match="could not write"):
        r._atomic_write(tmp_path / "out.md", "lone \ud800 surrogate")


def test_render_parent_load_error_wrapped(tmp_path: Path) -> None:
    """QS-357 review-fix #04 N15: a non-UTF-8 byte in the extends *parent*
    (_base.md.j2, resolved lazily during render) is wrapped as RenderError —
    exercising the render-time boundary independently of the child."""
    tdir = tmp_path / "t"
    tdir.mkdir()
    (tdir / "_base.md.j2").write_bytes(b"[% block body %][% endblock %]\xff\xfe")
    _write(tdir / "sph-x.md.j2", '[% extends "_base.md.j2" %][% block body %]ok[% endblock %]')
    with pytest.raises(r.RenderError):
        r.render_all(
            tmp_path,
            context=_synthetic_context(tmp_path),
            out_root=tmp_path / "o",
            templates_dir=tdir,
        )


def test_render_context_carries_the_phase_words(tmp_path) -> None:
    """QS-466: the templates name a phase's session with the launcher's own word."""
    import render_agents
    from launchers.phases import PHASE_WORD

    ctx = render_agents.build_render_context(tmp_path, bound=False, fetch=False)
    assert ctx["phase_words"] == PHASE_WORD
    assert ctx["phase_words"] is not PHASE_WORD


# ---------------------------------------------------------------------------
# QS-521 — the names of the work dir's project
# ---------------------------------------------------------------------------


@pytest.mark.real_task_names
def test_the_render_reads_the_prefix_of_the_work_dirs_project(git_main: Path, tmp_path: Path) -> None:
    """AC-5: ``names=None`` is the project of ``work_dir``, read through its main checkout."""
    from SPHarness.tests.conftest import git_commit_all, write_settings

    write_settings(git_main, {"project_prefix": "ZZ"})
    write_sample_pages(git_main)
    git_commit_all(git_main)
    work = git_main.parent / "repo-worktrees" / "ZZ_7"
    subprocess.run(["git", "-C", str(git_main), "worktree", "add", "-q", "-b", "ZZ_7", str(work)], check=True)
    ctx = r.build_render_context(work, title="T", labels=["kind:feature", "target:factory"], fetch=False)
    assert ctx["issue"] == 7
    out = tmp_path / "out"
    r.render_all(work, context=ctx, out_root=out, templates_dir=TEMPLATES_DIR)
    texts = {f.name: f.read_text() for f in (out / ".claude" / "agents").glob("*.md")}
    assert _leaks(texts) == {}
    plan = texts["sph-create-plan.md"]
    assert "ZZ_7" in plan
    assert "docs/stories/ZZ-7.story.md" in plan
    assert "docs/stories/ZZ-7.plan-review.md" in plan


@pytest.mark.real_task_names
def test_bad_settings_are_a_render_error(git_main: Path) -> None:
    """AC-8: the message holds the file's path."""
    from SPHarness.tests.conftest import write_settings

    path = write_settings(git_main, "not json")
    with pytest.raises(r.RenderError) as exc:
        r.build_render_context(git_main, fetch=False)
    assert str(path) in str(exc.value)


# ---------------------------------------------------------------------------
# QS-540 — the task's base branch
# ---------------------------------------------------------------------------


def test_the_default_base_is_main(tmp_path: Path) -> None:
    """AC-1: the project's setting and no label give ``origin/<setting>`` (the sample's ``trunk``)."""
    bound = r.build_render_context(tmp_path, bound=True, issue=7, title="T", labels=["kind:bug"], fetch=False)
    unbound = r.build_render_context(tmp_path, bound=False, fetch=False)
    for ctx in (bound, unbound):
        assert (ctx["base_branch"], ctx["base_ref"]) == ("trunk", "origin/trunk")


def test_the_label_gives_the_base(tmp_path: Path) -> None:
    """AC-3: a bound render reads the issue's ``base:`` label."""
    ctx = r.build_render_context(
        tmp_path, bound=True, issue=7, title="T", labels=["kind:bug", "base:integration"], fetch=False
    )
    assert (ctx["base_branch"], ctx["base_ref"]) == ("integration", "origin/integration")


def test_the_setting_gives_the_base(tmp_path: Path) -> None:
    """AC-2: the setting, given or read, is the base of a task with no label and of an unbound render."""
    bound = r.build_render_context(
        tmp_path, bound=True, issue=7, title="T", labels=[], fetch=False, setting="beta-test"
    )
    unbound = r.build_render_context(tmp_path, bound=False, fetch=False, setting="beta-test")
    labelled = r.build_render_context(
        tmp_path, bound=True, issue=7, title="T", labels=["base:integration"], fetch=False, setting="beta-test"
    )
    assert bound["base_ref"] == "origin/beta-test"
    assert unbound["base_ref"] == "origin/beta-test"
    assert labelled["base_ref"] == "origin/integration"


def test_an_unbound_render_ignores_the_labels(tmp_path: Path) -> None:
    ctx = r.build_render_context(tmp_path, bound=False, labels=["base:integration"], fetch=False, setting="beta-test")
    assert ctx["base_branch"] == "beta-test"


def test_a_failed_lookup_uses_the_setting(tmp_path: Path, monkeypatch) -> None:
    """The labels could not be read: the setting, and next_step's lookup_failed warning."""
    monkeypatch.setattr(r, "_current_branch", lambda wd: "SMP_7")
    monkeypatch.setattr(r.context_mod, "fetch_issue_fields", lambda issue: {"title": "", "labels": [], "body": ""})
    ctx = r.build_render_context(tmp_path, setting="beta-test")
    assert ctx["facts_state"] == "lookup_failed"
    assert ctx["base_branch"] == "beta-test"


def test_a_bound_render_reads_the_base_from_the_fetched_labels(tmp_path: Path, monkeypatch) -> None:
    """AC-3, review F-015: the path next_step.py takes — no labels given, the issue's labels fetched."""
    monkeypatch.setattr(r, "_current_branch", lambda wd: "SMP_7")
    monkeypatch.setattr(
        r.context_mod,
        "fetch_issue_fields",
        lambda issue: {"title": "T", "labels": ["kind:feature", "target:factory", "base:integration"], "body": ""},
    )
    ctx = r.build_render_context(tmp_path, setting="beta-test")
    assert ctx["facts_state"] == "bound"
    assert (ctx["base_branch"], ctx["base_ref"]) == ("integration", "origin/integration")


@pytest.mark.parametrize("labels", [["base:a", "base:b"], ["base:a..b"], ["base:SMP_12"]])
def test_bad_base_labels_are_a_render_error(tmp_path: Path, labels: list[str]) -> None:
    with pytest.raises(r.RenderError) as exc:
        r.build_render_context(tmp_path, bound=True, issue=7, title="T", labels=labels, fetch=False)
    assert labels[0] in str(exc.value)


@pytest.mark.real_task_base
def test_the_render_reads_the_setting_of_the_main_checkout(git_main: Path) -> None:
    from SPHarness.tests.conftest import write_settings

    write_settings(git_main, {"base_branch": "beta-test"})
    ctx = r.build_render_context(git_main, bound=False, fetch=False)
    assert ctx["base_ref"] == "origin/beta-test"


@pytest.mark.real_task_base
def test_the_render_outside_a_repository_uses_main(tmp_path: Path) -> None:
    ctx = r.build_render_context(tmp_path, bound=False, fetch=False)
    assert ctx["base_branch"] == "main"


@pytest.mark.real_task_base
@pytest.mark.parametrize("content", [{"base_branch": "a..b"}, {"base_branch": "SMP_12"}])
def test_a_bad_setting_is_a_render_error(git_main: Path, content: dict) -> None:
    from SPHarness.tests.conftest import write_settings

    path = write_settings(git_main, content)
    with pytest.raises(r.RenderError) as exc:
        r.build_render_context(git_main, bound=False, fetch=False)
    assert str(path) in str(exc.value)


def test_the_real_templates_name_the_base(tmp_path: Path) -> None:
    """AC-2, AC-3: every rendered agent names the task's base, none the default's or the project's setting for
    another base."""
    ctx = r.build_render_context(
        tmp_path,
        bound=True,
        issue=7,
        title="T",
        labels=["kind:feature", "target:factory"],
        fetch=False,
        setting="beta-test",
    )
    out = tmp_path / "out"
    r.render_all(tmp_path, context=ctx, out_root=out, templates_dir=TEMPLATES_DIR)
    texts = {f.name: f.read_text() for f in (out / ".claude" / "agents").glob("*.md")}
    for other in ("origin/main", f"origin/{SAMPLE_BASE}"):
        assert [name for name, text in texts.items() if other in text] == [], other
    assert "git diff origin/beta-test...HEAD" in texts["sph-implement-setup-task.md"]
    assert "git fetch origin beta-test" in texts["sph-create-plan.md"]
    assert "git show origin/beta-test:docs/stories/SMP-<parent>.story.md" in texts["sph-create-plan.md"]


def test_the_real_templates_name_main_by_default(tmp_path: Path) -> None:
    ctx = r.build_render_context(
        tmp_path, bound=True, issue=7, title="T", labels=["kind:feature", "target:factory"], fetch=False
    )
    out = tmp_path / "out"
    r.render_all(tmp_path, context=ctx, out_root=out, templates_dir=TEMPLATES_DIR)
    text = (out / ".claude" / "agents" / "sph-implement-setup-task.md").read_text()
    assert "git diff origin/trunk...HEAD" in text


def test_the_release_agent_names_the_base_and_the_release_step(tmp_path: Path) -> None:
    """QS-579 AC-12 (R1-8): rendered with the sample's base, the release agent releases from ``trunk`` through the
    project's release step; it names no manifest and no ``main`` but "the main checkout"."""
    import re

    ctx = r.build_render_context(tmp_path, bound=False, fetch=False)
    out = tmp_path / "out"
    r.render_all(tmp_path, context=ctx, out_root=out, templates_dir=TEMPLATES_DIR)
    text = (out / ".claude" / "agents" / "sph-release.md").read_text()
    assert f"on `{SAMPLE_BASE}`" in text
    assert "release step" in text
    assert "manifest" not in text
    assert re.findall(r"\bmain\b(?! checkout)", text) == []


@pytest.mark.real_task_base
def test_the_cli_stops_on_a_bad_setting(git_main: Path, capsys) -> None:
    import json

    from SPHarness.tests.conftest import write_settings

    path = write_settings(git_main, {"base_branch": "a..b"})
    with pytest.raises(SystemExit) as exc:
        r.main(["--work-dir", str(git_main)])
    assert exc.value.code == 2
    data = json.loads(capsys.readouterr().out)
    assert data["error"] == "bad project settings"
    assert data["detail"].startswith(str(path))


@pytest.mark.parametrize("labels", [["kind:feature", "target:product"], ["kind:bug", "target:product"]])
def test_the_bound_render_inlines_no_lane_file(tmp_path: Path, labels: list[str]) -> None:
    out = _render_real(tmp_path, bound=True, labels=labels)
    lane_marker = (HARNESS_DOCS / "lanes" / "bug-product.md").read_text(encoding="utf-8").splitlines()[0]
    for stem in r.ORCHESTRATORS | r.SUBAGENTS:
        text = (out / ".claude" / "agents" / f"{stem}.md").read_text(encoding="utf-8")
        assert lane_marker not in text, stem


_CONTEXT = "`docs/project/context.md`"
_RULES = "`docs/project/rules.md`"

# QS-581 AC-6: (agent, the passage's first line, the line after it, the pages it names).
_PAGES_READ = [
    ("sph-diagnose-task", "**Intake questions.**", "**Evidence.**", (_CONTEXT,)),
    ("sph-diagnose-task", "**Evidence.**", "**Root cause.**", (_CONTEXT,)),
    ("sph-plan-concrete-planner", "## Input", "## What to look for", (_RULES, _CONTEXT)),
    ("sph-plan-concrete-planner", "- **Boundaries**", "- **Tests**", (_RULES,)),
    ("sph-plan-dev-proxy", "- **Fit**", "A finding names", (_CONTEXT,)),
    ("sph-review-correctness-hunter", "3. **API use and pitfalls.**", "4. **Wrappers.**", (_CONTEXT,)),
    ("sph-review-fit-auditor", "1. **Written rules**", "2. **Duplicates**", (_RULES,)),
    ("sph-review-fit-auditor", "3. **Leftovers**", "4. **Simplification**", (_CONTEXT,)),
    ("sph-review-fit-auditor", "5. **Efficiency**", "6. **Altitude**", (_CONTEXT,)),
    ("sph-review-finding-verifier", "## Input", "## What to do", (_CONTEXT,)),
    ("sph-review-finding-verifier", "| `Leftover:`", "| `Simpler:`", (_CONTEXT,)),
]


@pytest.mark.parametrize(
    ("stem", "start", "end", "pages"), _PAGES_READ, ids=[f"{row[0]}-{n}" for n, row in enumerate(_PAGES_READ)]
)
def test_each_moved_passage_names_its_page(
    tmp_path: Path, stem: str, start: str, end: str, pages: tuple[str, ...]
) -> None:
    """QS-581 AC-6: rendered in the bug-product lane, the pointer is inside the passage."""
    out = _render_real(tmp_path, bound=True, labels=["kind:bug", "target:product"])
    passage = collapsed(section((out / ".claude" / "agents" / f"{stem}.md").read_text(encoding="utf-8"), start, end))
    assert [page for page in pages if page not in passage] == []
