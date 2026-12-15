"""``utils.is_worktree`` on this installation's own checkout.

Split from ``test_claude_launcher.py`` (QS-547 D6): its subject is the real
checkout (a linked worktree locally, a plain clone in CI).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from SPHarness.tests._paths import PROJECT_ROOT

pytestmark = pytest.mark.project_check


def test_is_worktree_semantics_are_not_containment(tmp_path: Path) -> None:
    """S4: ``utils.is_worktree`` means "not the main checkout" — nothing more.

    Documented rather than fixed: the launcher is its only caller, and the
    containment property the pin needs is supplied by guard 2's
    ``.git``-is-a-file check. Anything that reads the name as "is inside a
    worktree of this repo" is reading a claim the function never made.
    """
    import subprocess

    import utils  # type: ignore[import-not-found]

    # Review-fix #03 C2: derive the main checkout WITHOUT calling the
    # function under test. Round 2's attempt still passed
    # ``get_main_worktree()``'s own output back in, so the assertion stayed
    # ``p.resolve() != p.resolve()`` — true by construction — and the
    # "comparison is against a value" comment was simply wrong. ``git
    # rev-parse --git-common-dir`` names the shared git dir; its parent is
    # the main checkout, this installation's root (``PROJECT_ROOT``).
    #
    # Review-fix #04 M1: this used to also assert ``main_checkout != repo``
    # as a precondition. That is true in a linked worktree and FALSE in a
    # plain clone, so it broke CI — which is the only place this assertion
    # runs against a plain clone, and therefore the last place it should
    # break. The property below needs no such precondition, and skipping
    # instead of deleting would have hidden it exactly where it matters.
    repo = PROJECT_ROOT
    common = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    main_checkout = Path(common).parent.resolve()
    assert (main_checkout / ".git").is_dir(), (
        f"derived main checkout {main_checkout} has no .git directory — the derivation, not is_worktree, is broken"
    )
    assert utils.is_worktree(tmp_path) is True
    assert utils.is_worktree(str(main_checkout)) is False
