# Harness: Claude Code

The pipeline runs on Claude Code, CLI and desktop app, and on the phone
through Remote Control. Read this when you hand off to the next phase,
when a session started as the wrong agent, or when you touch the
launcher or the model policy.

- Agents are in `.claude/agents/` (rendered, see
  [agent-templates.md](agent-templates.md)), slash commands in
  `.claude/commands/`. An agent's tools are the `tools:` line of its
  frontmatter.
- What is deterministic is a Python script with JSON output; what is
  specific to Claude Code is in one module,
  `scripts/qs/launchers/claude.py`; prompts keep only judgment.

## A task in two sessions

The pipeline starts the sessions of a task, and the user drives it with
buttons (QS-466):

1. In a session on the main checkout, the user types `/setup-task …`.
   The command runs in that session (it does not spawn a sub-agent), so
   setup can ask: it proposes the lane and a short name in one question
   — "Set up as `<kind>` · `<target>`, sessions named "`<short name>`",
   and start the `<phase word>` session?". The yes covers both the setup
   and the launch; "Change something" asks what to change, then goes on.
   To set a task up from the phone, keep a session on the main checkout
   open: the phone reaches running sessions, it cannot browse to a
   directory.
2. At the end of the plan (or of a diagnosis that leads to a fix):
   "Start the implem session?".
3. At the end of the implementation: "Finish the task? It merges the PR
   as soon as CI is green." The finish runs inside the implement session,
   as a `qs-finish-task` sub-agent ("The finish" below).
4. After the finish: "Close this session?".

A launched session starts its phase at once: the yes is the go, there is
no message to send from the phone. No answer, or "Not now", starts
nothing; "start the next phase" (or "finish the task") asked later does
it then.

## The launch

The hand-off runs

```bash
python scripts/qs/next_step.py --next-cmd <phase> --work-dir <worktree> --issue <N> --title "<title>" [--launch]
```

It re-renders the worktree's agents and pins the next phase for the
desktop app (below). With `--launch` — the user's yes — it then starts
the session; `setup_task.py` does the same after the setup, except with
`--no-worktree`. The session is started by `scripts/qs/launchers/claude.py`
with

```text
claude --bg --agent qs-<phase> -n "<title>" --remote-control "<title>" "Start the <phase> phase."
```

in the worktree, `stdin` closed, 60 s at most. It runs in the
background as the phase's agent, on that agent's model, with Remote
Control on: it is in the desktop app's sidebar and on the phone, and
`claude attach <id>` opens it in a terminal. The title is
`QS_<N> <phase word> <short name>` — `plan`, `diag` or `implem`
(`scripts/qs/launchers/phases.py`), and the two or three words of the
short name, stored with the task. The setup session keeps the name the
user or the app gave it.

The JSON of both scripts carries `agent`, `phase_model`,
`phase_agent_pinned`, `launch_error` (why the launch failed, else
`null`) and `message`, the text to print as it is: the session started,
is already running, or the one shell line that starts it by hand. A
failed launch is not a failed script: exit 0, and the manual line —
after `claude agents`, since a launch that failed late may still have
started the session. When
the session of that phase is already running, no second one starts: two
implement sessions on one worktree would both commit. The two implement
phases count as one (`implem`), and when the record holds such a session
but `claude agents` cannot be read, nothing starts either.

**Permissions.** The launch passes no permission flag: the session takes
the user's own default mode (`permissions.defaultMode`; `auto` on the
maintainer's Mac). If that mode blocks a phase, the remedy is first an
allow rule in the project's `.claude/settings.json`;
`--dangerously-skip-permissions` only as a last resort, on the user's
decision.

**Keeping the Mac awake** is the user's setting: the launcher does not
do it, and a sleeping Mac is unreachable from the phone.

**Remote Control never enabled.** On a machine where the CLI never asked
about Remote Control, the first `--remote-control` launch may wait for
an answer that a closed `stdin` cannot give: the launch then fails after
60 s with the manual line. Answer the CLI's question once by hand (run
the manual line in a terminal). This case was not tested.

## The record, and the sessions' end

Every session started is recorded in
`<git common dir>/qs-sessions/QS_<N>.json` (`scripts/qs/launchers/sessions.py`,
never committed): the short name, and per session its phase, its short
id, its full session id and its title. `claude agents` lists the running
sessions. A stopped session is woken with
`claude --bg --resume <session id>` and no other flag: it keeps its
agent, its name and Remote Control (with flags, it starts a copy or
loses the agent's model). No pipeline command does it. A hand-off holds
the record's lock (`flock` on `QS_<N>.json.lock`) from its load to its
save, so two hand-offs of one task run one after the other. The lock
is best-effort: on a filesystem without `flock` (some SMB, NFS or FUSE
mounts) the hand-off runs unlocked, and two hand-offs of one task are
not serialised. A setup
that creates a fresh worktree forgets the sessions still recorded for
the issue — they belong to an earlier setup whose worktree was removed
without the finish — and names each with its `claude rm <id>`; it
removes nothing itself.

When the finish ends `done`, it removes every recorded session but the
one it runs in (`claude rm <id>`, which never touches the worktree) and
deletes the record. A removal that fails is a warning in the report,
with its `claude rm <id>`; a record that cannot be read is kept, and the
report says that no session was removed. Its JSON then carries
`close_session`, the command that removes that last session; the
session asks "Close this session?" after printing the report, and
without an answer it stays listed. A session started by hand with the
manual line is not recorded: the finish does not remove it.

**Never archive a session the pipeline started.** Archiving it from the
phone or the app hides it — it leaves the phone and the app's sidebar,
and its Remote Control is cut ("Remote Control disconnected … code
4090") — but its process keeps running, and only `claude rm <id>` stops
it. Close it with the "Close this session?" button, or let the finish
remove it. A session that became invisible this way is still listed by
`claude agents`: find its id there, then `claude rm <id>`.

## The finish

The finish is not a session of its own. On the yes to "Finish the
task?", the implement session spawns `qs-finish-task` with the `Agent`
tool: the sub-agent runs `finish_task.py` until it answers `done`,
`question`, `blocked` or `error`, and returns that JSON object. The
session that spawned it prints the report, fixes what blocks in its own
context, asks the question, or stops. A diagnosis that leaves a bug
without a fix offers the finish the same way. `/finish-task` typed by
hand runs the same sub-agent.

## Ways to start a phase

1. **The button** — the hand-off above. One phase, one session: an
   agent's system prompt cannot change mid-session.
2. **By hand in a terminal** — `claude --agent qs-<phase>` in the
   worktree, or the manual line a hand-off prints.
3. **Slash command** — `/<phase>` in any session spawns the phase agent
   through the `Agent` tool: it runs to the end without the user being
   able to answer its questions, so the interactive loops (plan, review)
   lose their point. Three commands run inline instead, in the main
   session: `/setup-task`, because setup asks one question first;
   `/release`, because the push needs the user's approval in the session
   that runs it; and `/what-next`, a read-only list with no agent.
4. **Desktop app, through the pin** — "GUI launch surface" below.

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

A session the pipeline launched needs none of this: it already runs as
its agent. The pin is for a session opened by hand in the app on the
worktree — a **new** session (a restored one keeps the agent it started
with): it runs as the phase's agent, on the model the user picks in the
model picker. Pick the agent's model, the `model:` line of
`.claude/agents/qs-<phase>.md` (`phase_model` in the hand-off's JSON).

### Traps

- **The app and the phone show the active agent nowhere**, nor the
  session's directory: a launched session's phase is in its title
  (`QS_<N> implem …`). A pin naming a missing
  agent silently falls back to the default one. A reopened session can
  be the previous phase, and orchestrators commit and push: confirm the
  phase before working. When in doubt, use `claude --agent qs-<phase>`:
  `--agent` always overrides the pin.
- **Any session started in a pinned worktree without `--agent` is
  pinned**: `claude -p …`, an SDK run, a script. Such a session runs as
  the pinned phase, which commits and pushes. Pass `--agent` in any
  automation.
- **The main checkout is never pinned.** Reach `setup-task` and
  `release` there with `/setup-task` and `/release`. `setup-task
  --no-worktree` has no pin either.
- **A worktree the app creates for its own isolation has no pin**: the
  file is gitignored, so it does not follow `HEAD`. Turn isolation off
  for pipeline worktrees, or use the button.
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
model of a session opened there by hand, whatever the frontmatter or a
settings `model` key say: that is why the hand-off names `phase_model`
for the user to pick. A launched session runs with `--agent`, on the
frontmatter's model. The main
session's effort comes from the pin's `effortLevel`, since frontmatter
`effort:` only reaches sub-agents.

Full ids, never aliases: the settings `env` pins
(`ANTHROPIC_DEFAULT_OPUS_MODEL`, …) are not applied, so an alias such as
`opus` floats to the provider's default. Some ids need a minimum Claude
Code version, `CLAUDE_CLI_FLOOR` in `models.py`; each handoff runs
`claude --version` and warns on stderr when the CLI on `PATH` is older.
An `ANTHROPIC_MODEL` exported in the shell beats every settings `model`;
the pipeline never sets it.
