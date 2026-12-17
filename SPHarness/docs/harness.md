# Harness: Claude Code

The pipeline runs on Claude Code, CLI and desktop app, and on the phone
through Remote Control. Read this when you hand off to the next phase,
when a session started as the wrong agent, or when you touch the
launcher or the model policy.

- Agents are in `.claude/agents/` (rendered, see
  [agent-templates.md](agent-templates.md)), slash commands in
  `.claude/commands/`. An agent's tools are the `tools:` line of its
  frontmatter. The commands, and the permissions and the hooks of
  `.claude/settings.json`, come from `SPHarness/install/`, through
  `sync_project.py` ([install.md](install.md)).
- What is deterministic is a Python script with JSON output; what is
  specific to Claude Code is in `SPHarness/scripts/launchers/claude.py` and in
  the hook script `SPHarness/scripts/session_guard.py`; prompts keep only
  judgment.

## A task in two sessions

The pipeline starts the sessions of a task, and the user drives it with
buttons:

1. In a session on the main checkout, the user types `/sph-setup-task …`.
   The command runs in that session (it does not spawn a sub-agent), so
   setup can ask: it proposes the lane and a short name in one question
   — "Set up as `<kind>` · `<target>`, sessions named "`<short name>`",
   and start the `<phase word>` session?". The yes covers both the setup
   and the launch; "Change something" asks what to change, then goes on.
   To set a task up from the phone, keep a session on the main checkout
   open: the phone reaches running sessions, it cannot browse to a
   directory.
2. At the end of the plan (or of a diagnosis that leads to a fix): no
   button — the plan reviews itself, then asks the alignment check, and
   its answers start the implem session.
3. At the end of the implementation: "Finish the task? It merges the PR
   as soon as CI is green." The finish runs inside the implement session,
   as an `sph-finish-task` sub-agent ("The finish" below).
4. After the finish: no button — the session closes itself, unless its
   report holds something to act on ("The record, and the sessions' end"
   below).

A launched session starts its phase at once: the yes — or, for the
implem session, the alignment check — is the go, there is no message
to send from the phone. No answer, "Not now", or a request not to start
the implem session yet starts nothing; "start the next phase" (or
"finish the task") asked later does it then.

## The launch

The hand-off runs

```bash
python SPHarness/scripts/next_step.py --next-cmd <phase> --work-dir <worktree> --issue <N> --title "<title>" [--launch]
```

It re-renders the worktree's agents and pins the next phase for the
desktop app (below). With `--launch` — the user's go — it then starts
the session; `setup_task.py` does the same after the setup, except with
`--no-worktree`. The session is started by `SPHarness/scripts/launchers/claude.py`
with

```text
claude --bg --agent sph-<phase> -n "<title>" --remote-control "<title>" "Start the <phase> phase."
```

in the worktree, `stdin` closed, 60 s at most. It runs in the
background as the phase's agent, on that agent's model, with Remote
Control on: it is in the desktop app's sidebar and on the phone, and
`claude attach <id>` opens it in a terminal. The title is
`<prefix>_<N> <phase word> <short name>` — `sph-plan`, `sph-diag` or
`sph-implem` (`SPHarness/scripts/launchers/phases.py`), and the two or three
words of the short name, stored with the task. The setup session keeps the name the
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
phases count as one (`sph-implem`), and when the record holds such a session
but `claude agents` cannot be read, nothing starts either.

**Permissions.** The launch passes no permission flag: the session takes
the user's own default mode (`permissions.defaultMode`). If that mode blocks a phase, the remedy is first an
allow rule in the project's `.claude/settings.json` (a rule that every
project needs goes in its original, `SPHarness/install/claude-settings.json`);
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
`<git common dir>/sph-sessions/<prefix>_<N>.json`
(`SPHarness/scripts/launchers/sessions.py`, never committed): the short name,
and per session its phase, its short id, its full session id and its
title. The same directory holds the archive guard's files (below). The
variable that `SESSIONS_DIR_ENV` of `SPHarness/scripts/launchers/sessions.py`
names, when set, replaces that directory: it exists for the tests,
which must never touch the real one. `claude agents` lists the running
sessions. A stopped session is woken with
`claude --bg --resume <session id>` and no other flag: it keeps its
agent, its name and Remote Control (with flags, it starts a copy or
loses the agent's model). No pipeline command does it. A hand-off holds
the record's lock (`flock` on `<prefix>_<N>.json.lock`) from its load
to its save, so two hand-offs of one task run one after the other. The
lock is best-effort: on a filesystem without `flock` (some SMB, NFS or
FUSE mounts) the hand-off runs unlocked, and two hand-offs of one task are
not serialised. A setup first sweeps (below): the sessions of an
earlier setup of the issue, whose worktree was removed without the
finish, are removed then. Those the sweep could not remove are
forgotten by a setup that creates a fresh worktree, each named with its
`claude rm <id>` in a warning.

When the finish ends `done`, it has removed every recorded session but
the one it runs in (`claude rm <id>`, which never touches the worktree)
and deleted the record: it removes the sessions before the
worktree, then deletes the record, then sweeps. A removal that fails is
a warning in the report, with its `claude rm <id>`; a record that cannot
be read is kept, and the report says that no session was removed. When
the worktree cannot be removed, the run ends `error` with the other
sessions already removed and the record kept, holding only the sessions
not removed: the rerun removes no session twice and still finds the one
it runs in. The JSON of a `done` run carries `close_session`, the
command that removes that last session, which runs it after printing the
report: the session closes itself, without asking.
`close_session` is `null`, and the session stays open, with no question,
when the report holds a warning, or the notice of an archived session
with the command that starts its phase again, which is shown only once:
the next setup, hand-off or finish of any task sweeps it. It also stays
open when the user wrote to it while the finish ran: it answers them,
and goes with the same sweep. And when the finish kept the worktree
(`--keep-worktree`), the report ends with the `claude rm <id>` that
removes it. The release and the
unblocked issues are no reason to stay: `/sph-release` and
`/sph-what-next` give them. A session started by hand with the manual
line is not recorded: the sweep removes it once its worktree is gone,
and the archive guard does not cover it.

**The sweep.** At every setup (after the fetch, before the worktree),
every hand-off (`next_step.py`, with or without `--launch`) and every
finish that ends `done`, the pipeline removes the background sessions
it started whose worktree is gone, and says which ones. On demand:

```bash
python SPHarness/scripts/sweep_sessions.py
```

A session is a ghost when, in `claude agents --json --all` (stopped
sessions included), it is a background session named
`<prefix>_<N> <phase word> …`, its directory is named `<prefix>_<N>`,
no longer exists, and sits in one of this repository's worktrees
directories — the default `<main>-worktrees/` or the one the project
settings give now ([settings.md](settings.md)) — and it
is not the session the sweep runs in. Settings whose `worktrees_dir` cannot be
read leave the default directory alone in that list; the sweep still
never raises. A tracked settings file that cannot give the prefix
(`project_prefix`, [settings.md](settings.md)) stops the
script before it sweeps: `sweep_sessions.py`, the setup, the hand-off
and the finish exit with `bad project settings`. Each ghost is removed with
`claude rm <id>` and leaves its task's record. A session of another
kind, another name or another directory is never touched; a session the
user renamed no longer matches. A listing that cannot be read removes
nothing (a warning). The sweep also prints, once, the notices of the
archive guard.

**Archiving a session** from the phone or the desktop app hides it — it
leaves the phone and the app's sidebar, and its Remote Control is cut
("Remote Control disconnected … code 4090") — but its process keeps
running. The archive guard stops it: `SPHarness/scripts/session_guard.py`, run
by the hooks of `.claude/settings.json` when a session starts, before
each shell command and at the end of each turn. Its one signal is
`CLAUDE_CODE_BRIDGE_SESSION_ID`, set while Remote Control is connected
and gone after an archive (a 3-minute network cut kept it). A recorded
session that had it and lost it removes itself (`claude rm`, detached)
before its next shell command — which is blocked — or at the end of its
turn; until then it may still edit files, never commit or push. Its
commits, its worktree and its conversation stay. The next pipeline
message (setup, hand-off, finish, or `sweep_sessions.py`) says which
session was stopped, when, and the `next_step.py … --launch` command
that starts its phase again while the phase is not over. Limits:

- Without the harness's environment (`.sph/venv`,
  [quality-gate.md](quality-gate.md), "The harness's environment") the
  guard does not run: each hook says the environment is missing, with
  the setup command, an error that blocks nothing. A session whose
  worktree the finish removed has nothing left to guard: its hooks say
  nothing.
- Without the guard's own file, the guard does not run either:
  `SPHarness/` is empty, as a clone leaves it when the harness is a
  submodule ([install.md](install.md)), or holds only what git does not
  track, after a merge that replaced the directory by the submodule. Each
  hook says so, with the command that fills it and the one for a directory
  that git finds not empty, an error that blocks nothing: the hooks' command
  is in the project's `.claude/settings.json`, so it is there when the
  harness is not.
- A session archived while idle runs no hook: it stays listed, idle,
  until it works again, its task is finished, or its worktree is gone.
  A new launch of its phase then answers "already running", with the
  `claude rm <id>` that clears the way.
- Turning Remote Control off by hand in a pipeline session counts as an
  archive: the session removes itself the same way.
- A session that is not recorded (started by hand with the manual line,
  or started but not recorded) is not guarded.
- `/clear` gives a session a new session id but keeps its job
  (`$CLAUDE_JOB_DIR`, `~/.claude/jobs/<id>`) and its process
  (`CLAUDE_PID`). The guard knows a session by its session id. Each of
  the session's hooks records its process in `guard/<id>.pid`; at a
  `/clear` (`SessionStart` with `source: clear`) in the session's job and
  from that process, the guard records the new id in
  `guard/<id>.cleared`, and from then on knows the session by that id. A
  session `/clear`ed before its worktree had this rule, or before any of
  its hooks ran with it, recorded nothing: it is unguarded until it ends
  — a later `/clear` does not bring the guard back.
- A `claude` started from a pipeline session's shell (`claude -p …`, or
  an interactive `claude`) inherits that session's job directory, but
  has its own session id and its own process: the guard does not take
  it for that session, even when it is `/clear`ed. Limit: a nested
  `claude --resume <the session's id>` or `claude --continue` (without
  `--fork-session`) resumes the session's own conversation and is
  expected to keep its id (not checked): the guard takes it for the
  session — it can reset the session's guard state, write `connected`
  over `archived`, or remove the session when it lacks Remote Control.
  Its hooks also record its own process in `guard/<id>.pid`: a `/clear`
  of the session made before one of the session's own hooks records its
  process again registers nothing, and the session is then unguarded
  until it ends.
- The sweep and the finish know a session by its job: a cleared session
  stays the finish's own and is not swept. A finish or a sweep run from
  a nested `claude` takes its parent for its own session and spares it;
  a later sweep removes it.
- The hooks are in the worktree's `.claude/settings.json`: a worktree
  set up before the guard existed has no guard until its branch takes
  `main`. Its running sessions then pick the hooks up without a restart
  (seen on 2.1.335).

## The finish

The finish is not a session of its own. On the yes to "Finish the
task?", the implement session spawns `sph-finish-task` with the `Agent`
tool: the sub-agent runs `finish_task.py` until it answers `done`,
`question`, `blocked` or `error`, and returns that JSON object. The
session that spawned it prints the report and closes itself, fixes what
blocks in its own context, asks the question, or stops. A diagnosis that
leaves a bug without a fix offers the finish the same way.
`/sph-finish-task` typed by hand runs the same sub-agent.

## Ways to start a phase

1. **The hand-off** — setup's button or the plan's finalize, above. One
   phase, one session: an agent's system prompt cannot change
   mid-session.
2. **By hand in a terminal** — `claude --agent sph-<phase>` in the
   worktree, or the manual line a hand-off prints.
3. **Slash command** — `/sph-<phase>` in any session spawns the phase agent
   through the `Agent` tool: it runs to the end without the user being
   able to answer its questions, so the interactive loops (plan, review)
   lose their point. Three commands run inline instead, in the main
   session: `/sph-setup-task`, because setup asks one question first;
   `/sph-release`, because the push needs the user's approval in the session
   that runs it; and `/sph-what-next`, a read-only list with no agent.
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
`.claude/agents/sph-<phase>.md` (`phase_model` in the hand-off's JSON).

### Traps

- **The app and the phone show the active agent nowhere**, nor the
  session's directory: a launched session's phase is in its title
  (`<prefix>_<N> sph-implem …`). A pin naming a missing
  agent silently falls back to the default one. A reopened session can
  be the previous phase, and orchestrators commit and push: confirm the
  phase before working. When in doubt, use `claude --agent sph-<phase>`:
  `--agent` always overrides the pin.
- **Any session started in a pinned worktree without `--agent` is
  pinned**: `claude -p …`, an SDK run, a script. Such a session runs as
  the pinned phase, which commits and pushes. Pass `--agent` in any
  automation.
- **The main checkout is never pinned.** Reach `setup-task` and
  `release` there with `/sph-setup-task` and `/sph-release`. `setup-task
  --no-worktree` has no pin either.
- **A worktree the app creates for its own isolation has no pin**: the
  file is gitignored, so it does not follow `HEAD`. Turn isolation off
  for pipeline worktrees, or use the pipeline's hand-off.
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

`SPHarness/scripts/models.py` is the only place that names model ids: four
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
