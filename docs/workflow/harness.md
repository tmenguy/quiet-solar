# Harness: Claude Code

The pipeline runs on Claude Code, CLI and desktop app. Read this when you
hand off to the next phase, when a session started as the wrong agent, or
when you touch the launcher or the model policy.

- Agents are in `.claude/agents/` (rendered, see
  [agent-templates.md](agent-templates.md)), slash commands in
  `.claude/commands/`. An agent's tools are the `tools:` line of its
  frontmatter.
- What is deterministic is a Python script with JSON output; what is
  specific to Claude Code is in one module,
  `scripts/qs/launchers/claude.py`; prompts keep only judgment.

## The handoff

At the end of a phase the agent runs

```bash
python scripts/qs/next_step.py --next-cmd <phase> --work-dir <worktree> --issue <N> --title "<title>"
```

It re-renders the worktree's agents, pins the next phase for the desktop
app (below) and prints a JSON payload:

- `new_context` — `sh /tmp/qs_launch_<N>.sh`, a script that opens
  `claude --agent qs-<phase>` in the worktree. `--agent` makes the
  session run as the phase's agent, interactively. The launcher passes
  `--dangerously-skip-permissions` and no `--model`.
- `same_context` — the slash form, `/<phase>`.
- `agent`, `phase_model` (the model the desktop user must pick),
  `phase_agent_pinned` (whether the pin was written).
- `handoff_text` — the block to print to the user as it is: the
  preferred line, the slash fallback, and the desktop steps or, when the
  pin was not written, the advice to use the preferred line.

`setup_task.py` returns the same payload (without `handoff_text`) for the
first phase. An unknown phase is a JSON error, never a fallback. The phase
→ agent table is `scripts/qs/launchers/phases.py`.

## Three ways to start a phase

1. **CLI, preferred** — run `new_context` in a fresh terminal. One phase,
   one session: an agent's system prompt cannot change mid-session.
2. **Slash command** — `/<phase>` in any session spawns the phase agent
   through the `Agent` tool: it runs to the end without the user being
   able to answer its questions, so the interactive loops (plan, review)
   lose their point. Two commands run inline instead, in the main
   session: `/release`, because the push needs the user's approval in the
   session that runs it, and `/what-next`, a read-only list with no agent.
3. **Desktop app, through the pin** — "GUI launch surface" below.

## GUI launch surface (Claude Code Desktop)

The desktop app has no `--agent` flag, but a session started without
`--agent` in a directory whose `.claude/settings.local.json` carries an
`agent` key runs as that agent. At every handoff the launcher writes into
the worktree's `.claude/settings.local.json`:

- `agent` — the next phase's agent;
- `effortLevel` — the phase's thinking effort, removed for a phase with
  none.

Every other key in the file is kept: Claude Code stores the user's
permissions, `model` and `env` there. The pin is written only when the
agent file exists in the worktree and the directory is a linked git
worktree, so the main checkout is never pinned. The file is gitignored.

What the user does, once per phase:

1. **New session** — not a restored one: a restored session keeps the
   agent it started with.
2. Select the worktree directory; name the session `QS_<N> <phase>`.
3. Pick the model the handoff names (`phase_model`) in the model picker.
   If the picker does not offer it, use the CLI line instead.
4. Work the phase; at the next handoff, start again from step 1.

### Traps

- **The app shows the active agent nowhere.** A pin naming a missing
  agent silently falls back to the default one. A reopened session can
  be the previous phase, and orchestrators commit and push: confirm the
  phase before working. When in doubt, use the CLI line: `--agent` always
  overrides the pin.
- **Any session started in a pinned worktree without `--agent` is
  pinned**: `claude -p …`, an SDK run, a script. After the implement →
  finish-task handoff, such a session would merge the PR once CI is
  green. Pass `--agent` in any automation.
- **The main checkout is never pinned.** Reach `setup-task` and
  `release` there with `/setup-task` and `/release`. `setup-task
  --no-worktree` has no pin either.
- **A worktree the app creates for its own isolation has no pin**: the
  file is gitignored, so it does not follow `HEAD`. Turn isolation off
  for pipeline worktrees, or use the CLI.
- **`phase_agent_pinned: false`** means the worktree may still carry the
  previous phase's pin. The writer refuses, with a warning on stderr, a
  file it cannot read or parse as a JSON object, and a symlink at
  `.claude`, at the file or at its temporary sibling (the write would
  leave the worktree). That refusal repeats at every handoff until you
  fix it: `rm .claude/settings.local.json` (the next handoff recreates it,
  mode `0600`) or remove the link. A write that loses a race with the app
  (both write the file, without a lock) is rare; re-run the handoff.

### From the CLI to the app: `/desktop`

In a running CLI session, `/desktop` (alias `/app`) moves the session to
the desktop app on the same directory, agent included, and ends the CLI
session. It fails on a session with no exchange yet. It is undocumented
and may disappear; nothing in the pipeline depends on it.

## Model policy

`scripts/qs/models.py` is the only place that names model ids: four
classes, each with one exact id and one effort, and each agent's class
(see [agent-templates.md](agent-templates.md) "Models"). The renderer
writes the model and the effort into every agent's frontmatter. That
frontmatter decides the model of every sub-agent and of every CLI session
started with `--agent`; `claude --model <id>` overrides it for one
session. In the desktop app the model picker decides the main session's
model, whatever the frontmatter or a settings `model` key say: that is
why the handoff names `phase_model` for the user to pick. The main
session's effort comes from the pin's `effortLevel`, since frontmatter
`effort:` only reaches sub-agents.

Full ids, never aliases: the settings `env` pins
(`ANTHROPIC_DEFAULT_OPUS_MODEL`, …) are not applied, so an alias such as
`opus` floats to the provider's default. Some ids need a minimum Claude
Code version, `CLAUDE_CLI_FLOOR` in `models.py`; each handoff runs
`claude --version` and warns on stderr when the CLI on `PATH` is older.
An `ANTHROPIC_MODEL` exported in the shell beats every settings `model`;
the pipeline never sets it.
