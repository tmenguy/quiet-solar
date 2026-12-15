# Splitting a task

A task that holds several releases is split into **slices**, each one a
release of its own. This file is read on demand: by the planner
(`sph-create-plan`) and the implement agents when a split is on the
table, and by `sph-plan-slice-auditor`.

The agent writes the story. `python SPHarness/scripts/split_task.py` does the
GitHub side from the story's `Split` section, and never writes the
story. The agent proposes, the user decides: nothing is split without
their yes.

## The criterion

- **Slice 1 is the smallest perimeter that is self-sufficient**:
  functional (it delivers value alone) or technical (an architectural
  piece that stands alone). Everything outside it leaves slice 1.
- **The remainder is peeled the same way**: its smallest self-sufficient
  perimeter is slice 2, and so on. The slices form one chain, each
  blocked by the one before it; they run one after another.
- **A split is proposed only when** the work holds at least two such
  perimeters **and** one signal applies: it is too large to review as
  one PR; a part carries a risk the others do not; the later parts would
  be planned better once the first has landed. This is a judgement:
  there is no numeric threshold.
- **A whole that only works together is not split.** A write side that
  nothing reads yet is not a slice.
- **Slice 1 stays in the task's own target** (`product` or `factory`).
  When nothing in that target stands alone, say so and propose no split.
- **A bug never splits** (`kind:bug`). A bug is a minimal fix. Wider
  work found on the way leaves as one **Iceberg issue** — labelled
  `kind:feature` and the bug's own `target`, a sub-issue of the bug —
  which its own planner may split.

"Keep as one task", the user's answer to a proposal, is a `Decisions`
row that lists the perimeters that were considered. Ask again only when
a perimeter outside that list appears.

## When

- **Planning** (`sph-create-plan`): once the shape of the plan is known,
  before the story is first written, and again each time the scope
  grows — an answer integrated at the alignment check, an accepted
  review finding, a `discuss` finding of the slice auditor. The slices
  are filed at FINALIZE, after the reviews have read the briefs.
- **Implementing**: only before the PR opens — see "During
  implementation" below. Once the PR is open there is no split: what is
  left becomes follow-ups.

## 1. Propose

Preview the hand-over. It reads GitHub and writes nothing:

```bash
python SPHarness/scripts/split_task.py --issue <N> --handover
```

- `handed_over` — the open issues this task blocks that are not its
  sub-issues. They will wait for the chain's last slice, always.
- `follow_ups` — this task's own open follow-ups that it blocks. The
  user picks which of them wait for the last slice; one that needs only
  slice 1 is left alone.

Then ask **one** question that shows:

- slice 1 — its perimeter, and what it delivers alone;
- each later slice, in chain order — its title, one line, and its labels
  (`kind:feature`, and the task's own `target` unless that slice lands
  in the other one);
- the hand-over — the issues always handed over, and the blocked
  follow-ups to pick from;
- the options: "split as proposed" (recommended) / "keep as one task" /
  "adjust the cut".

## 2. Write the `Split` section

On the yes, narrow the story to slice 1 and add the section after
`Task breakdown`:

```markdown
## Split

<why the task is split> The issue was opened as "<original title>".

Follow-ups handed over: none

| Slice | Issue | Delivers | Blocked by |
|---|---|---|---|
| 1 — <title> | #<N> | <one line> | — |
| 2 — <title> | (to file) | <one line> | #<N> |
| 3 — <title> | (to file) | <one line> | slice 2 |

### Brief of slice 2 — <title>

Labels: `kind:feature,target:product`

#### Why this exists
#### Scope
#### Done when
```

- The sentence `The issue was opened as "<original title>".` is written
  once, at the first split, and kept as it is by a later one.
- `Follow-ups handed over:` is `none`, or `#F, #G` with the user's pick.
- The slice that follows slice 1 is blocked by `#<N>`, every other one
  by `slice <j>`. `<k>` is an id — an integer from 2, never reused — not
  a position: the `Blocked by` column gives the order, as one single
  chain. A slice already filed keeps its row, its `#<X>` and its id.
- One brief per later slice: its heading carries the title of its row,
  then the `Labels:` line, then exactly the three `####` headings. The
  script files the brief as the issue's body, opened by
  `Slice <k> of <prefix>-<N>`.

Move the later slices' acceptance criteria, contracts, decisions and
tasks into their briefs, and add a `Decisions` row for the split. A
brief is not a plan: a later slice is planned for real only when it
starts, by someone who may never have seen this task. What moves into
its brief is input to that plan, not a commitment — so write each brief
to be understood without opening the parent task.

Then check the section, and fix it until the command exits 0:

```bash
python SPHarness/scripts/split_task.py --issue <N> --check
```

Until the filing run, nothing of the split exists on GitHub: the user
may drop it freely.

## 3. Review

`--check` prints a `split_hash`. A plan review of a story that has a
`Split` section writes the line `split_hash: <h>` in its round of the
review record (`docs/stories/<prefix>-<N>.plan-review.md`).

- `sph-plan-slice-auditor` runs in a round only when the section
  appeared or changed since the last review — round 1 of a story that
  has one, or a later round whose hash differs from the one the last
  round recorded, or that round recorded none — or when the user asked
  about a split. A plan review is one round: a later one runs only on
  the user's request.
- At FINALIZE the same comparison tells whether the split changed since
  its last review. When it did, ask: "the split changed since the last
  review — run one more before filing it? (yes / ship anyway)".
- In a round the user asked for after round 1, a `clarify` finding on
  a brief is corrected in the brief itself, not kept as a note: a brief is filed as it stands, as
  the body of an issue whose reader never sees the notes.

## 4. File

Filing cannot be undone, so it comes last: at FINALIZE for the planner,
after the audit for an implement agent.

```bash
python SPHarness/scripts/split_task.py --issue <N>
```

It files the later slices along the chain (adopting the ones already
filed), **then** retitles the issue to slice 1's title and marks its
body, and **last** hands over to the chain's last slice the open issues
the task blocks: the ones that are not its sub-issues, and the
follow-ups named by the `Follow-ups handed over:` line. Read the JSON it
prints, not its exit code alone:

- **On every exit code**, write into the `Issue` column the number of
  every slice listed in `slices`, and, when `retitle` is `updated` or
  `unchanged`, set the story's H1 to `<prefix>-<N> — <slice 1 title>`. A
  filed brief is frozen: a re-run never rewrites a filed issue.
- **0** — done.
- **3** — something was written and something failed. Show `failed`,
  then re-run once: a re-run is safe, it adopts what exists. If it still
  fails, stop there and commit nothing: the ways on are a later re-run,
  which finishes the chain, or the cleanup below.
- **1** or **2** — this run wrote nothing. Read `started`:
  - `false` — nothing of this split exists on GitHub. The user fixes
    and re-runs, or drops the split: the briefs go back into the story,
    with a "keep as one task" row in `Decisions`.
  - `true`, `null` or missing — part of the split may exist: no plain
    drop. Fix and re-run, or clean up by hand (below).

Then re-run `python SPHarness/scripts/context.py` and use its `title` from
there on (the hand-off, the PR title): the issue was retitled.

## Dropping a split

Before the script has run for it, a split is dropped freely. After a
run, only when that run reports `started: false`. Otherwise finish the
chain (a re-run is safe) or clean up by hand, in this order:

1. for each issue the split made wait on a slice — the `handed_over`
   list of the runs, and a filed slice that a new slice blocks after a
   second split — run
   `python SPHarness/scripts/issue_links.py remove --issue <Y> --blocked-by <slice>`;
2. close each filed slice as "not planned";
3. restore the issue's title — the original one is in the `Split`
   section;
4. delete the marker line (`> Narrowed to slice 1 — …`) from the top of
   the issue's body;
5. remove the `Split` section from the story and restore its scope; in
   an implement session, also restore the paths changed since the
   green-point commit.

## A second split

A story that is already split may be split again. The new slices go
right after slice 1: the first new slice is blocked by the task, and the
first slice already filed becomes blocked by the last new one. The rows
already filed keep their id and their `#<X>`. The hand-over question is
asked again, and the new pick replaces the `Follow-ups handed over:`
line.

## During implementation

An implement agent may split only before its PR opens, at a green point
(step 1), and never on a bug — there, wider work is an
`Iceberg:` discovery.

1. **Reach a green point.** Run the pre-commit gate
   (`python SPHarness/scripts/verify.py --commit`), then commit
   everything locally with the message
   `<prefix>-<N>: green point before split`. No push. After it,
   `git status --porcelain` must print nothing: this commit, S, holds
   everything.
2. **Propose and write the section**, as in steps 1 and 2 above. The
   question also shows the code already written: what stays in slice 1
   because it ships alone, with its acceptance criteria and contracts,
   and what is removed. For each piece of code that leaves slice 1, its
   brief names commit S, by SHA and subject, and the removed paths. On
   the no, carry on: work outside the story's scope stays a discovery.
3. **Audit**, before anything is filed. Spawn `sph-plan-slice-auditor`
   once. Its prompt carries the story's path, the issue body
   (`gh issue view <N> --json body`), the task's `kind` and `target`,
   and this sentence: "code kept in slice 1 because it ships alone is
   not a scope finding". Show its findings; the user then adjusts the
   split, goes on, or drops it. To drop it, restore every path changed
   since S — HEAD is still S:

   ```bash
   git checkout HEAD -- "docs/stories/<prefix>-<N>.story.md" $(git diff --name-only HEAD)
   ```
4. **Remove the code that leaves slice 1** — the paths its briefs name —
   then run the gate again.
5. **File**, as in step 4 above. A drop after a run that reports
   `started: false` also restores the paths changed since S.
6. **Commit the story and the removal** locally, with the message
   `<prefix>-<N>: narrow to slice 1 (split)`, then resume the work on
   slice 1. The push comes with the PR, as usual.
