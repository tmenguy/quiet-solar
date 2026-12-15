"""Phase name → static-agent name mapping (single source of truth).

Both ``launchers/claude.py`` (used by ``setup_task.py`` and friends) and
``next_step.py`` import this module to validate ``--next-cmd`` values and
resolve them to the ``sph-<phase>`` agent that lives under
``.claude/agents/``.

Keeping the mapping in one module makes the canonical name set
grep-able. The ``sph-<phase>`` convention (every value is
``f"sph-{key}"``) is enforced by
``SPHarness/tests/launchers/test_phase_mapping.py::test_phase_to_agent_values_match_sph_prefix``;
the mapping stays as an explicit dict so that adding a new phase
remains a single-line, reviewable change.

Public names (``PHASE_TO_AGENT``, ``PHASE_WORD``, ``phase_name``,
``phase_word``, ``resolve_agent_for_next_cmd``, ``UnknownPhaseError``) are intentional — they are imported across modules (``claude.py``,
``next_step.py``, tests). Ruff's ``PLC2701`` would
flag underscore-prefixed names as private-import violations.
"""

from __future__ import annotations

from collections.abc import Sequence


def phase_name(next_cmd: str) -> str:
    """A ``--next-cmd`` value as its phase name: exactly one leading ``/`` is stripped.

    ``/create-plan`` and ``create-plan`` both give ``create-plan``;
    ``//create-plan`` stays ``/create-plan``, an unknown phase — it is a
    caller bug, not a name to heal.
    """
    return next_cmd[1:] if next_cmd.startswith("/") else next_cmd


class UnknownPhaseError(ValueError):
    """Raised by ``resolve_agent_for_next_cmd`` for an unknown phase.

    Subclass of ``ValueError`` so legacy ``except ValueError`` blocks
    keep working. Carrying the ``value``, ``phase``, and ``known``
    attributes lets callers (notably ``next_step.py``) format their JSON
    error payload without re-parsing the exception message — review-fix
    #02 SF1.

    Attributes:
        value: The original ``next_cmd`` input that failed resolution
            (e.g. ``"/bogus"`` if the caller passed the slash form).
        phase: The post-normalization lookup key actually consulted in
            ``PHASE_TO_AGENT`` (e.g. ``"bogus"`` for ``value="/bogus"``).
            Surfaced separately so a debugger doesn't have to re-derive
            it from ``value`` (review-fix #04 NTH4).
        known: The list of known phase names — what the caller should
            display as recovery hints. Accepts any ``Sequence[str]`` so
            tuple-based callers (test fixtures) don't trigger mypy
            noise (review-fix #04 NTH3).
    """

    def __init__(
        self,
        value: str,
        known: Sequence[str],
        *,
        phase: str | None = None,
    ) -> None:
        # ``known`` is normalised to ``list`` so callers can rely on
        # standard list operations (sorted, indexing) without surprise.
        known_list = list(known)
        # ``phase`` defaults to the post-normalization lookup key —
        # which is what ``resolve_agent_for_next_cmd`` actually consulted.
        # Callers that build the exception synthetically (e.g. tests)
        # can pass it explicitly.
        if phase is None:
            phase = phase_name(value)
        # Comma-separated rendering reads more cleanly than ``repr(list)``.
        # The post-normalization lookup key is included when it differs
        # from ``value``, so a debugger doesn't have to re-derive it.
        if phase != value:
            head = f"Unknown phase {value!r} (lookup key {phase!r})"
        else:
            head = f"Unknown phase {value!r}"
        super().__init__(f"{head}; known phases: {', '.join(known_list)}")
        self.value = value
        self.phase = phase
        self.known = known_list


# Static — phase name → agent file stem (without ``.md``). Every entry is
# ``"<phase>": f"sph-<phase>"`` by convention (pinned by a regression test
# in SPHarness/tests/launchers/test_phase_mapping.py).
PHASE_TO_AGENT: dict[str, str] = {
    "setup-task": "sph-setup-task",
    "create-plan": "sph-create-plan",
    # QS-335: bug × product lane replaces create-plan with diagnose-task.
    "diagnose-task": "sph-diagnose-task",
    "implement-task": "sph-implement-task",
    # QS-455: the implement phases run the review loop on their own PR —
    # there is no separate review or verify phase.
    "implement-setup-task": "sph-implement-setup-task",
    "finish-task": "sph-finish-task",
    "release": "sph-release",
}


def resolve_agent_for_next_cmd(next_cmd: str) -> str:
    """Return the ``sph-<phase>`` agent name for a ``--next-cmd`` value.

    Accepts either the slash form (``"/create-plan"`` — what older
    callers pass) or the bare phase name (``"create-plan"``). Raises
    ``UnknownPhaseError`` (a ``ValueError`` subclass) on any unknown
    phase. There is **no** silent fallback.

    Args:
        next_cmd: ``"/create-plan"`` or ``"create-plan"`` etc.

    Returns:
        The matching agent file stem (e.g. ``"sph-create-plan"``).

    Raises:
        UnknownPhaseError: if ``next_cmd`` is not in ``PHASE_TO_AGENT``.
            The exception's ``.value`` and ``.known`` attributes carry
            the raw input and the list of accepted phases so callers
            don't have to re-parse the message.
    """
    phase = phase_name(next_cmd)
    if phase in PHASE_TO_AGENT:
        return PHASE_TO_AGENT[phase]
    # Pass ``phase`` explicitly so the exception's ``.phase`` attribute
    # records the post-normalization lookup key.
    raise UnknownPhaseError(next_cmd, sorted(PHASE_TO_AGENT), phase=phase)


# QS-466 C2 — the word a session title and setup's question use for a phase
# (``<prefix>_<N> <word> <short name>``, "start the sph-plan session?"). The mapping
# is total over ``PHASE_TO_AGENT`` so that no caller needs a "no word"
# branch; the words of ``setup-task``, ``finish-task`` and ``release`` never
# appear in a title. The words are the harness's own: the sweep knows a
# leftover session by its name, so another pipeline in the same repository,
# with other words, keeps its sessions.
PHASE_WORD: dict[str, str] = {
    "setup-task": "sph-setup",
    "create-plan": "sph-plan",
    "diagnose-task": "sph-diag",
    "implement-task": "sph-implem",
    "implement-setup-task": "sph-implem",
    "finish-task": "sph-finish",
    "release": "sph-release",
}


def phase_word(next_cmd: str) -> str:
    """The word of C2 for a ``--next-cmd`` value; ``UnknownPhaseError`` like ``resolve_agent_for_next_cmd``."""
    phase = phase_name(next_cmd)
    if phase in PHASE_WORD:
        return PHASE_WORD[phase]
    raise UnknownPhaseError(next_cmd, sorted(PHASE_TO_AGENT), phase=phase)
