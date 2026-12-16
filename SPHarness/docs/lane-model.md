# The lane model — why two targets and two kinds

Every task is born in exactly one of **four lanes** — {bug, feature} ×
{product, factory} — declared by exactly one `kind:*` and exactly one
`target:*` label. The rules are in
[rules.md](rules.md) "Lanes", the paths of each target in the project's
setting `paths` ([settings.md](settings.md)), and the one script that
applies them is `SPHarness/scripts/targets.py`. This page holds
the reasons behind them.

There are two flows: the default one,
[phase-protocols.md](phase-protocols.md), and the bug × product lane's,
whose differences are in [lanes/bug-product.md](lanes/bug-product.md).
The other three lanes follow the default flow.

## Why two targets

**Working on the factory must be cleanly and visibly separated from
working on the product.** That is the requirement the lane model serves,
and `target` is the axis that matters most: the other one, `kind`,
organises the work around it.

| target | purpose | verification | blast radius |
|---|---|---|---|
| **product** | what ships to the user, plus everything whose job is to guarantee or describe it | tests — a real oracle | the users, and what they rely on |
| **factory** | what builds or operates the pipeline; ships nothing | split — factory code is testable, factory prompts have no oracle | developer velocity |

**A task has exactly one target.** It is declared when the issue is
created, never inferred from the paths a diff touches, and not changed
once the task has commits. A wrong declaration is not a mix: while no
commit exists, relabel the issue; otherwise close it and refile.

**A diff that crosses the declared target warns, and never fails the
gate.** Purpose, not path, is the classifier: a product fix that must
also improve a test tool stays a product task. The quality gate lists
every crossing file and always prints the split recommendation, and
`create_pr.py` writes a `## Lane note` into the PR body. For a
substantial mix, the recommended remedy is to move the other target's
part to its own linked issue (see [issue-links.md](issue-links.md)),
at the user's discretion.

Why one target per task:

- **A factory change takes effect one session later.** You are editing
  the thing that is currently running, so the new behaviour does not
  exist until the next task starts. A task that changes both targets
  cannot check its own factory half.
- **Each half is waved through by the other's gate.** A factory tweak
  riding in a product PR passes a coverage gate that says nothing about
  it; a product fix riding in a factory PR skips the gate that matters.

Purpose settles the cases a flat path list gets wrong:

- the product's tests are product — their job is to guarantee it;
  `SPHarness/tests/` is factory, and so is a test of the project's own
  gate.
- `docs/product/` is product: it describes the product, and the drift
  checker ties its pages to product source. `docs/project/` is factory:
  it says how work is done.
- A path that keeps warning wrongly earns an entry in the setting
  `paths`: the closest entry decides, so a file can leave the class of
  its directory.
- An entry of `paths` also joins the edit scope and the staging line of
  the implement agent of its target, at the next render.

The factory holds two different things:

- **code** — `SPHarness/scripts/`, ordinary Python that `SPHarness/tests` pins;
- **prompts** — the agent templates. No test can prove that an agent
  obeys an instruction: a change is only seen in a following session,
  and every line of an agent body is paid on every run.

Paths may select how strict the checks are inside a declared target — a
diff in paths the project ties to a check gets that check — never the
target itself.

## Why two kinds

`kind` drives the phase sequence: what the task does first.

| kind | the unknown at start | the first productive act |
|---|---|---|
| **bug** | what is actually happening | reproduce it |
| **feature** | what should exist | bound the design space |

The two kinds pull in opposite directions:

|  | bug | feature |
|---|---|---|
| dominant risk | regression — breaking what works | the wrong thing built |
| good change size | as small as possible | as small as sufficient |
| what the test proves | the root cause (red → green) | the acceptance criteria |
| scope pressure | resist "while I'm in here" | resist gold-plating |
| what "done" means | cause removed + regression pinned | criteria met |
