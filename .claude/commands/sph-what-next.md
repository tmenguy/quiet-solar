---
description: Show the open issues worth starting now, and why — the ones a closed blocker freed, then the most recent roots. Read-only; starts nothing.
---

List the open issues worth starting. Run it yourself, in this session,
without the `Agent` tool: it only reads, from any checkout.

1. Run `python SPHarness/scripts/what_next.py`. On a non-zero exit or no JSON,
   print its `error` and `detail` and stop.
2. Print `table` as it is.
3. Say how to start one from the main checkout: `/sph-setup-task --issue <N>`,
   or `/sph-setup-task --auto` for #`pick` (only when `pick` is not null).
4. Start nothing: no setup, no issue edit, no session.

User request:
$ARGUMENTS
