# Workflow overview

A project that uses the method is developed through a pipeline of
phases. Each phase is an agent, rendered for the task's worktree from a
template (see [agent-templates.md](agent-templates.md)). A task runs in
two sessions the pipeline starts, the planner's and the implement
agent's, and the user drives it with buttons: setup proposes the lane
and a short name and, on yes, starts the plan session; the plan reviews
itself and ends on its alignment check, whose answers start the implem
session; the implementation ends on "Finish the task?", and the finish
runs inside the implement session, which then closes itself. A started
session runs in the background with Remote Control on: it is in the
desktop app's sidebar and on the phone. What each phase does in detail
is in [phase-protocols.md](phase-protocols.md); how a session is started
is in [harness.md](harness.md).

## The phases

```mermaid
flowchart TB
    setup["setup-task · main checkout<br/>issue · lane · branch · worktree · plan session<br/>stops on an open or abandoned blocker<br/>✋ lane and short name, one question"]

    subgraph STD["feature × product/factory · bug × factory"]
        plan["create-plan<br/>story file · adversarial plan review<br/>✋ intake · decisions · alignment check"]
    end

    subgraph BUG["bug × product"]
        diag["diagnose-task<br/>root cause · red-test spec<br/>✋ evidence · decisions · alignment check"]
    end

    impl["implement-task / implement-setup-task<br/>tests · pre-commit run · PR · review loop<br/>✋ review decisions · round cap · follow-up offer"]
    fin["finish-task · sub-agent of the implement session<br/>waits for CI · merges when green (if a PR is open) · worktree and sessions cleanup<br/>what this merge unblocked<br/>✋ the yes to Finish the task? authorizes the merge"]
    rel["release · main checkout<br/>✋ confirm the dry run"]

    setup --> plan
    setup --> diag
    plan -->|"story committed"| impl
    diag -->|"diagnosis committed"| impl
    impl -->|"review loop"| impl
    impl -->|"review loop done"| fin
    diag -->|"superseded / no defect"| fin
    fin -.->|"separate decision"| rel

    classDef phase fill:#EDF2FF,stroke:#3B5BDB,color:#212529
    class setup,plan,diag,impl,fin,rel phase
    style STD fill:#F8F9FA,stroke:#868E96,color:#212529
    style BUG fill:#F8F9FA,stroke:#868E96,color:#212529
```

✋ marks where the user decides. `setup-task` and `release` run on the
main checkout; the other phases run in the task's worktree. `release` is
independent of any task, and `/sph-what-next` (which issues are worth
starting) only reads, from any checkout.

- There is no review phase: the implement agent reviews its own PR in
  the same session — parallel reviewers, a finding verifier, the fixes,
  another round — then offers the finish, which it runs as a
  `sph-finish-task` sub-agent. See
  [adversarial-review.md](adversarial-review.md) "The code-review loop".
- The implement variant follows the task's declared target:
  `implement-task` for `target:product`, `implement-setup-task` for
  `target:factory`.
- The `bug-product` lane diagnoses before it fixes: `diagnose-task`
  replaces `create-plan`, and the review loop runs a bug roster. See
  [lanes/bug-product.md](lanes/bug-product.md). The other three lanes
  share the default flow. Lane rules: [rules.md](rules.md)
  "Lanes"; their reasons: [lane-model.md](lane-model.md).

## Orchestrators and sub-agents

The pipeline runs two kinds of agent.

**Phase orchestrators** — `sph-setup-task`, `sph-create-plan`,
`sph-diagnose-task`, `sph-implement-task`, `sph-implement-setup-task`,
`sph-finish-task`, `sph-release` — talk with the user: intake questions,
decisions on findings, the alignment check, the round cap. Each runs as
its own session, started by the previous phase's hand-off
(`claude --bg --agent sph-<phase> …`) or by hand with
`claude --agent sph-<phase>`, so the agent's body is the system prompt
and the user can answer it mid-flight. One phase, one session. Two are
exceptions: `sph-setup-task` usually runs inside the session that
received `/sph-setup-task`, and `sph-finish-task` usually runs as a sub-agent
of the implement session, which holds the user and acts on its answer.

**Sub-agents** — the plan reviewers, the diagnosis reviewers, the code
reviewers and the finding verifier — never talk to the user. An
orchestrator spawns them with the `Agent` tool, all of a round's
reviewers in one message so they run in parallel and none sees another's
findings. They return a report and end.

A slash command (`/sph-create-plan`, …) also starts a phase, but as a
sub-agent: it runs to the end without the user being able to answer it.
Use it only where the pipeline's hand-off is not available. In the desktop app, a
session opened by hand on the worktree runs as the pinned phase. Both
are in [harness.md](harness.md).

## What each agent reads

Every orchestrator reads the files [method.md](method.md) names, in its
order, at the start of its session;
the rest is read on demand, listed in the table at the top of
[rules.md](rules.md).
