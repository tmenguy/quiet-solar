---
description: Show the open issues worth starting now, and why — the ones a closed blocker freed, then the most recent roots. Read-only; starts nothing.
---

You can run this from any checkout that has `scripts/qs/what_next.py`:
it only reads. On OpenCode, the same list is
`python scripts/qs/what_next.py --text`.

## Run it inline, never delegate

Run it yourself, in this session. Do NOT spawn a subagent. Do not call
the `Agent` tool: this is a read-only list (QS-470).

## Steps

1. Run:

   ```bash
   python scripts/qs/what_next.py
   ```

   Exit ≠ 0, or no JSON → print its `error` / `detail` and stop.
2. Print `table` verbatim (its count line and warnings included).
3. End with how to start one, from the main checkout:
   `/setup-task --issue <N>`, or `/setup-task --auto` to set up #`pick`
   (say this only when `pick` is not null); in a terminal,
   `claude --agent qs-setup-task`, then type the same arguments.
4. Start nothing: no setup, no issue edit, no session.

User request:
$ARGUMENTS
