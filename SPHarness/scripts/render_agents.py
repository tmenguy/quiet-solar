#!/usr/bin/env python3
"""Render the per-worktree agent files from Jinja templates.

One tracked template per agent lives under
``SPHarness/scripts/agent_templates/`` (``sph-<name>.md.j2``, plus the
leading-underscore partials ``_base``, ``_macros``, ``_planner`` and
``_implement``, ``.md.j2`` each). This
module renders them into the gitignored ``.claude/agents/`` with the
task's fixed facts (issue, branch, worktree, story path, lane) printed
into the orchestrators, so the model never substitutes them itself.

Public API:

- :func:`build_render_context` — resolve every render variable for a
  worktree (task-bound or task-agnostic); **always** returns every key.
- :func:`render_all` — render every template, writing atomically;
  returns the list of files written.
- :func:`main` — the ``python SPHarness/scripts/render_agents.py`` CLI.

Custom Jinja delimiters (``[[ ]]`` for variables, ``[% %]`` for blocks)
keep the runtime placeholders of the agent prose (``{{pr_number}}``,
``{{title}}``) inert with no ``{% raw %}`` pass. Comments keep Jinja's
default ``{# #}``.

The templates print a task value with ``[[ task_issue ]]``,
``[[ task_branch ]]``, ``[[ task_worktree ]]``, ``[[ task_story ]]``,
``[[ task_ref ]]``, ``[[ task_ledger ]]`` and ``[[ task_review_record ]]``:
the real value when a task is bound, a readable placeholder (``<N>``,
``<prefix>_<N>``, ``<worktree>``, ``docs/stories/<prefix>-<N>.story.md``) otherwise.
Every task name comes from ``task_names.py``; a template never writes the
prefix: it uses ``[[ project_prefix ]]`` and the ``*_form`` placeholders.
Nor does it write the base branch (QS-540): ``[[ base_branch ]]`` is the
task's base — its issue's ``base:`` label, else the project's setting —
and ``[[ base_ref ]]`` its ``origin/<base>``. Nor does it write a product
path nor a factory one (QS-581, QS-620): ``[[ product_paths ]]`` and
``[[ factory_paths ]]`` are the setting ``paths`` of the worktree with the
harness's own places, ``[[ product_staged ]]`` and ``[[ factory_staged ]]``
those that exist, which ``git add`` can name. It
names an optional page of the project only under a test on
``optional_pages``, the ones that exist (QS-617).
The variables are listed in ``SPHarness/docs/agent-templates.md``.

The CLI exits 0 on success, 1 on a render error (``error: …`` on
stderr), and 2 when the project settings cannot give the prefix, the base or the paths (QS-521, QS-540, QS-620:
the JSON stop ``bad project settings``, or ``directory not found`` for a
``--work-dir`` that does not exist, its line on stderr).

"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
from collections.abc import Mapping
from pathlib import Path

import context as context_mod  # type: ignore[import-not-found]
import harness_env  # type: ignore[import-not-found]
import models  # type: ignore[import-not-found]
import project_settings  # type: ignore[import-not-found]
import targets  # type: ignore[import-not-found]
import task_base  # type: ignore[import-not-found]
import task_names  # type: ignore[import-not-found]
from launchers.phases import PHASE_TO_AGENT, PHASE_WORD  # type: ignore[import-not-found]

from utils import atomic_write, run_git  # type: ignore[import-not-found]

# QS-589 D5: run as a script on an interpreter without jinja2, re-run on the tree's harness interpreter, before the
# import. Imported as a module, the caller handles the ImportError.
if __name__ == "__main__":
    harness_env.require("jinja2")

import jinja2  # noqa: E402 - after the re-run above, which must come first


class RenderError(RuntimeError):
    """Raised by :func:`render_all` when rendering cannot proceed.

    It wraps :class:`jinja2.TemplateError` and output ``OSError``, and says
    which required page of the project is missing. A missing ``jinja2``
    surfaces as ``ImportError`` at import time — which is why the hooks
    import this module function-locally.
    """


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# Orchestrators are exactly the agents a phase maps to (single source of
# truth: ``launchers/phases.py`` — which imports nothing from here, so no
# cycle). 7 stems.
ORCHESTRATORS: frozenset[str] = frozenset(PHASE_TO_AGENT.values())

# The four orchestrators whose phase protocol varies by lane; they carry
# the ``lane_paragraph`` macro.
LANE_AWARE: frozenset[str] = frozenset(
    {
        "sph-create-plan",
        "sph-diagnose-task",
        "sph-implement-task",
        "sph-implement-setup-task",
    }
)

# The hidden reviewer / helper sub-agents. They get nothing extra —
# no Task facts, no Reference map — so their isolation
# contracts ("plan text only", "diff only") hold.
SUBAGENTS: frozenset[str] = frozenset(
    {
        "sph-plan-concrete-planner",
        "sph-plan-dev-proxy",
        "sph-plan-scope-guardian",
        "sph-plan-delta-auditor",
        "sph-plan-slice-auditor",
        "sph-diag-root-cause-skeptic",
        "sph-diag-fix-minimalist",
        "sph-review-edge-case-hunter",
        "sph-review-correctness-hunter",
        "sph-review-fit-auditor",
        "sph-review-acceptance-auditor",
        "sph-review-regression-proof",
        "sph-review-finding-verifier",
    }
)

_AGENTS_DIR = Path(".claude") / "agents"


# ---------------------------------------------------------------------------
# Root resolution
# ---------------------------------------------------------------------------


def _default_templates_dir(work_dir: str) -> Path:
    """``work_dir``-first templates dir; fall back to this package's copy."""
    candidate = Path(work_dir) / "SPHarness" / "scripts" / "agent_templates"
    if candidate.is_dir():
        return candidate
    return Path(__file__).parent / "agent_templates"


# ---------------------------------------------------------------------------
# Render context
# ---------------------------------------------------------------------------


def _current_branch(work_dir: str) -> str | None:
    """The worktree's current branch, or ``None`` on any git failure.

    Uses the renderer's own ``git -C`` call (``check=False``);
    ``utils.get_current_branch()`` takes no ``cwd`` and raises.
    """
    try:
        result = run_git(["-C", work_dir, "branch", "--show-current"], check=False)
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def _fetch_fields(issue: int) -> tuple[dict, bool]:
    """Return ``(fields, ok)`` — ``ok`` is ``False`` on any lookup failure.

    ``fetch_issue_fields`` already degrades a non-zero exit / unparseable
    JSON to the empty sentinel; a missing ``gh`` binary raises
    ``FileNotFoundError`` (an ``OSError``), which we catch here.
    """
    try:
        fields = context_mod.fetch_issue_fields(issue)
    except OSError:
        return {}, False
    if not fields.get("title") and not fields.get("labels"):
        return fields, False
    return fields, True


def build_render_context(
    work_dir: str | os.PathLike[str],
    *,
    bound: bool | None = None,
    issue: int | None = None,
    title: str | None = None,
    labels: list[str] | None = None,
    fetch: bool = True,
    model: str | Mapping[str, str] | None = None,
    names: task_names.TaskNames | None = None,
    setting: str | None = None,
) -> dict:
    """Resolve every render variable for ``work_dir``.

    Always returns every key (``None`` where unresolved). ``bound=None``
    derives task-boundness from the branch; ``bound=False`` forces the
    task-agnostic render (the tests use it whatever branch they run on);
    ``bound=True`` forces the task-bound render.

    Every task name — the issue read from the branch included — comes from
    ``names``; ``None`` means the names of ``work_dir``'s project,
    ``task_names.names(work_dir)``. A ``project_settings.SettingsError`` it
    raises is raised as :class:`RenderError`, with the same message.

    ``base_branch`` is the bound task's base, read from ``labels``
    (``task_base.of_task``), and the project's default base ``setting``
    when the render is unbound or the labels are not known; ``setting=None``
    means the setting of ``work_dir``'s main checkout. The paths are the
    setting ``paths`` of ``work_dir`` itself. A
    ``project_settings.SettingsError`` or ``task_base.TaskBaseError`` is
    raised as :class:`RenderError`.

    The ``task_*`` keys are what the templates print: the bound task's
    value, or a readable placeholder when no task is bound.

    ``model=None`` (the default) means "the policy": :func:`render_all`
    resolves each agent's model from ``SPHarness/scripts/models.py``. An explicit
    ``str`` / ``Mapping`` (stem → value) is an override: a value that is a
    model **class** (``deep`` / ``frontier`` / ``light`` / ``fast``) is
    translated to its model; any other value (a full Claude
    ID, a bare alias) is emitted verbatim — the caller owns its validity.
    """
    work_dir = str(work_dir)
    try:
        if names is None:
            names = task_names.names(work_dir)
        if setting is None:
            setting = task_base.setting(project_settings.main_checkout_of(work_dir), names)
        paths = targets.paths(work_dir)
    except project_settings.SettingsError as exc:
        raise RenderError(str(exc)) from exc
    branch = _current_branch(work_dir)

    if issue is None and bound is not False:
        issue = names.issue_from_branch(branch) if branch else None
    if bound is False:
        issue = None

    bound_task = issue is not None and issue > 0

    facts_state = "unbound"
    if bound_task:
        facts_state = "bound"
        if title is None and labels is None and fetch:
            fields, ok = _fetch_fields(issue)  # type: ignore[arg-type]
            if ok:
                title = fields["title"]
                labels = fields["labels"]
            else:
                facts_state = "lookup_failed"
        if facts_state == "bound" and title is None:
            title = f"Issue #{issue}"

    try:
        base = task_base.of_task(labels if bound_task else None, setting, names)
    except task_base.TaskBaseError as exc:
        raise RenderError(str(exc)) from exc

    axes = targets.parse_axes(labels) if labels is not None else {}
    lane = axes.get("lane") or None
    worktree = str(Path(work_dir).resolve())
    # The issue the names are built for: the bound task's, or the placeholder.
    named: int | str = issue if bound_task and issue is not None else "<N>"
    product = [*paths["shipped"], targets.CODE_DOCS_ROOT, *paths["product"]]
    factory = [*targets.FACTORY_PLACES, *paths["factory"]]

    def staged(listed: list[str]) -> list[str]:
        """The paths of ``listed`` that exist: ``git add`` stages nothing at all when one it is given does not, nor
        when a file or a link is written with a trailing ``/``, which means nothing in the setting."""
        return [path.rstrip("/") for path in listed if os.path.lexists(Path(work_dir) / path)]

    return {
        "branch": branch,
        "issue": issue,
        "title": title,
        "labels": labels,
        "lane": lane,
        "kind": axes.get("kind") or None,
        "target": axes.get("target") or None,
        "worktree": worktree,
        "story_file": names.story_path(named) if bound_task else None,
        "task_issue": str(named),
        "task_branch": names.branch(named),
        "task_worktree": worktree if bound_task else "<worktree>",
        "task_story": names.story_path(named),
        # QS-519: every other task name a template writes, and the prefix.
        "project_prefix": names.prefix,
        "task_ref": names.ref(named),
        "task_ledger": names.ledger_path(named),
        "task_review_record": names.plan_review_path(named),
        "branch_form": names.branch("<N>"),
        "ref_form": names.ref("<N>"),
        "parent_story_form": names.story_path("<parent>"),
        # QS-540: the task's base branch, and its remote-tracking ref.
        "base_branch": base,
        "base_ref": f"origin/{base}",
        # QS-581, QS-620: the paths of each target, as written, and those that exist in the worktree.
        "product_paths": product,
        "product_staged": staged(product),
        "factory_paths": factory,
        "factory_staged": staged(factory),
        # QS-617: the optional pages of the project that exist in the worktree.
        "optional_pages": [page for page in targets.OPTIONAL_PAGES if (Path(work_dir) / page).is_file()],
        "model": model,
        "facts_state": facts_state,
        # QS-466: the word of a phase in session titles and setup's question.
        # A template indexes it with a phase name written in the template.
        "phase_words": dict(PHASE_WORD),
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _make_env(templates_dir: Path) -> jinja2.Environment:
    return jinja2.Environment(
        loader=jinja2.FileSystemLoader(str(templates_dir)),
        undefined=jinja2.StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
        autoescape=False,
        variable_start_string="[[",
        variable_end_string="]]",
        block_start_string="[%",
        block_end_string="%]",
    )


def _discover_stems(templates_dir: Path) -> list[str]:
    """Sorted ``sph-*`` stems from ``*.md.j2`` minus leading-underscore files."""
    stems: list[str] = []
    for path in sorted(templates_dir.glob("*.md.j2")):
        if path.name.startswith("_"):
            continue
        stems.append(path.name.removesuffix(".md.j2"))
    return stems


def _atomic_write(path: Path, text: str) -> None:
    # Every output-side failure funnels through ``RenderError`` too (the
    # write mirror of the loader-input side): ``mkdir`` / ``mkstemp`` /
    # ``os.replace`` raise ``OSError`` (unwritable or non-dir parent), and
    # the UTF-8 encode raises ``UnicodeEncodeError`` (⊂ ``ValueError``) on a
    # lone surrogate. All are wrapped so the two hooks'
    # ``(ImportError, RenderError)`` catch holds.
    try:
        atomic_write(path, text)
    except (OSError, ValueError) as exc:
        raise RenderError(f"could not write {path}: {exc}") from exc


def render_all(
    work_dir: str | os.PathLike[str],
    *,
    context: dict | None = None,
    out_root: str | os.PathLike[str] | None = None,
    templates_dir: str | os.PathLike[str] | None = None,
) -> list[Path]:
    """Render every template; return the files written.

    ``context=None`` means ``build_render_context(work_dir)`` with
    defaults — which resolves the model per agent from ``models.py``.
    Writes nothing to stdout.

    Raises:
        RenderError: on any Jinja error, output failure, or when a required
            page of the project is missing from ``work_dir`` or a template
            has no model policy row (both raised before any file is
            written).
    """
    work_dir = str(work_dir)
    if context is None:
        context = build_render_context(work_dir)
    missing = [page for page in targets.REQUIRED_PAGES if not (Path(work_dir) / page).is_file()]
    if missing:
        raise RenderError(f"required page missing in {work_dir}: {', '.join(missing)}")
    templates_path = Path(templates_dir) if templates_dir is not None else _default_templates_dir(work_dir)
    out_path = Path(out_root) if out_root is not None else Path(work_dir)

    env = _make_env(templates_path)
    # Wrap discovery too: the glob touches the filesystem, so an unreadable
    # templates dir raises OSError on some platforms (macOS silently yields
    # an empty list) — surface both as a RenderError degradation, never a
    # silent no-op or an uncaught error that escapes the handoff.
    try:
        stems = _discover_stems(templates_path)
    except OSError as exc:
        raise RenderError(f"could not read templates dir {templates_path}: {exc}") from exc
    if not stems:
        raise RenderError(f"no agent templates found in {templates_path}")
    # A missing key is the policy path, exactly like build_render_context's
    # model=None default.
    model_spec = context.get("model")

    # Pre-pass: every stem gets its model spec — a class or a verbatim
    # value — before anything is written, so a template with no policy row
    # never leaves a half-rendered agent set behind. A mapping override that
    # does not name a stem leaves that stem on the policy.
    spec_for: dict[str, str] = {}
    for stem in stems:
        override = model_spec.get(stem) if isinstance(model_spec, Mapping) else model_spec
        if override is not None:
            spec_for[stem] = override
            continue
        try:
            spec_for[stem] = models.resolve(context.get("lane"), stem)
        except models.ModelPolicyError as exc:
            raise RenderError(f"no model policy row for agent {stem!r}; add it to SPHarness/scripts/models.py") from exc

    # ``jinja2``'s loader raises NON-jinja2 exceptions on several load
    # failure modes — ``UnicodeDecodeError`` (⊂ ``ValueError``) on a
    # non-UTF-8 byte, ``PermissionError`` / ``FileNotFoundError`` (⊂
    # ``OSError``) on an unreadable or vanished file — at both
    # ``get_template`` (load) and ``render`` (which re-enters the loader to
    # resolve ``extends`` / ``include`` parents). All must funnel through
    # ``RenderError`` so the two hooks' ``(ImportError, RenderError)`` catch
    # genuinely covers every render failure mode.
    _load_errors = (jinja2.TemplateError, OSError, ValueError)

    written: list[Path] = []
    for stem in stems:
        try:
            template = env.get_template(f"{stem}.md.j2")
        except _load_errors as exc:
            raise RenderError(f"failed to load template {stem}: {exc}") from exc
        value = spec_for[stem]
        cls = models.class_of(value)
        render_ctx = {
            **context,
            "stem": stem,
            "template": f"{stem}.md.j2",
            "orchestrator": stem in ORCHESTRATORS,
            "lane_aware": stem in LANE_AWARE,
            "model": models.model_for(cls) if cls else value,
            "effort": models.effort_for(cls) if cls else None,
        }
        try:
            text = template.render(**render_ctx)
        except _load_errors as exc:
            raise RenderError(f"failed to render {stem}: {exc}") from exc
        text = text.rstrip("\n") + "\n"
        out = out_path / _AGENTS_DIR / f"{stem}.md"
        _atomic_write(out, text)
        written.append(out)
    _prune_orphans(out_path, stems)
    return written


def _prune_orphans(out_path: Path, stems: list[str]) -> None:
    """Delete rendered ``sph-*.md`` agents that no longer have a template.

    Called only once every template is rendered and written, so a render
    error deletes nothing: a removed phase must not stay launchable from a
    stale file, and a broken render must not strand a worktree without its
    agents. A file that cannot be removed is left in place — the render
    itself succeeded.
    """
    keep = {f"{stem}.md" for stem in stems}
    for path in sorted((out_path / _AGENTS_DIR).glob("sph-*.md")):
        if path.name not in keep:
            with contextlib.suppress(OSError):
                path.unlink()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="render_agents.py",
        description="Render the per-worktree agent files from templates.",
    )
    parser.add_argument(
        "--work-dir",
        default=None,
        help="Worktree to render into (default: current working directory).",
    )
    args = parser.parse_args(argv)
    # Without --work-dir, the current directory; one that is gone stops here (QS-521 D14), before os.getcwd().
    names = task_names.require_names(args.work_dir or None)
    work_dir = args.work_dir or os.getcwd()
    setting = task_base.require_setting(project_settings.main_checkout_of(work_dir), names)
    targets.require_classes(work_dir)

    try:
        written = render_all(work_dir, context=build_render_context(work_dir, names=names, setting=setting))
    except RenderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(str(path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
