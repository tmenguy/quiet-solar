## Summary

<!-- What this PR does and why. "Fixes #<N>" for the task's issue. -->

## Checklist

- [ ] `SPHarness/sph SPHarness/scripts/verify.py --commit` passes
- [ ] No new `# type: ignore` or `noqa` without a reason
- [ ] `manifest.json` updated if the version changed

## Risk assessment

<!-- Check every area this PR touches. -->

- [ ] **CRITICAL** — solver, constraints, charger budgeting
- [ ] **HIGH** — load base, constants, orchestration
- [ ] **MEDIUM** — device-specific (car, person, battery, solar, config)
- [ ] **LOW** — platforms, UI, docs, CI

## Testing

<!-- How you tested these changes. -->
