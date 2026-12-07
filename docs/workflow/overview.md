# Workflow overview

Quiet Solar is developed through a pipeline of phases. Each phase is an
agent, rendered for the task's worktree from a template (see
[agent-templates.md](agent-templates.md)), that the user runs as its own
interactive Claude Code session. What each phase does in detail is in
[phase-protocols.md](phase-protocols.md); how to launch each one is the
commands table of [CLAUDE.md](../../CLAUDE.md).

## The phases

```mermaid
flowchart TB
    setup["setup-task · main checkout<br/>issue · lane · branch · worktree<br/>stops on an open or abandoned blocker<br/>✋ lane question (if undeclared)"]

    subgraph STD["feature × product/factory · bug × factory"]
        plan["create-plan<br/>story file · adversarial plan review<br/>✋ intake · decisions · alignment check"]
    end

    subgraph BUG["bug × product"]
        diag["diagnose-task<br/>root cause · red-test spec<br/>✋ evidence · decisions · alignment check"]
    end

    impl["implement-task / implement-setup-task<br/>TDD · --impacted gate · PR · review loop<br/>✋ review decisions · round cap · follow-up offer"]
    fin["finish-task<br/>waits for CI · merges when green (if a PR is open) · worktree cleanup<br/>what this merge unblocked<br/>✋ launching it authorizes the merge"]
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
independent of any task, and `/what-next` (which issues are worth
starting) only reads, from any checkout.

- There is no review phase: the implement agent reviews its own PR in
  the same session — parallel reviewers, a finding verifier, the fixes,
  another round — then hands off to `finish-task`. See
  [adversarial-review.md](adversarial-review.md) "The code-review loop".
- The implement variant follows the task's declared target:
  `implement-task` for `target:product`, `implement-setup-task` for
  `target:factory`.
- The `bug-product` lane diagnoses before it fixes: `diagnose-task`
  replaces `create-plan`, and the review loop runs a bug roster. See
  [lanes/bug-product.md](lanes/bug-product.md). The other three lanes
  share the default flow. Lane rules: [project-rules.md](project-rules.md)
  "Lanes"; their reasons: [lane-model.md](lane-model.md).

## Orchestrators and sub-agents

The pipeline runs two kinds of agent.

**Phase orchestrators** — `qs-setup-task`, `qs-create-plan`,
`qs-diagnose-task`, `qs-implement-task`, `qs-implement-setup-task`,
`qs-finish-task`, `qs-release` — talk with the user: intake questions,
decisions on findings, the alignment check, the round cap. Each runs as
its own session, started with `claude --agent qs-<phase>`, so the agent's
body is the system prompt and the user can answer it mid-flight. One
phase, one session.

**Sub-agents** — the plan reviewers, the diagnosis reviewers, the code
reviewers and the finding verifier — never talk to the user. An
orchestrator spawns them with the `Agent` tool, all of a round's
reviewers in one message so they run in parallel and none sees another's
findings. They return a report and end.

A slash command (`/create-plan`, …) also starts a phase, but as a
sub-agent: it runs to the end without the user being able to answer it.
Use it only where the CLI launcher is not available. In the desktop app,
the phase pin is the better route. Both are in [harness.md](harness.md).

## What each agent reads

Every orchestrator reads [project-rules.md](project-rules.md) and
[project-context.md](project-context.md) at the start of its session;
the rest is read on demand, listed in the table at the top of
[project-rules.md](project-rules.md).
