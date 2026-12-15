# Quiet Solar — project context

What Quiet Solar is, how its pieces fit, and the code rules its code
follows. The pipeline's own rules (the tests, the quality gate, issues,
commits) are in [rules.md](rules.md) — in
[SPHarness/docs/rules.md](../../SPHarness/docs/rules.md) for an `sph-*`
session —, and quiet-solar's part of them in
[project-rules.md](project-rules.md).

Quiet Solar is a Home Assistant custom component, distributed through
HACS, that maximizes solar self-consumption: a constraint-based solver
plans when each load (car chargers, batteries, pool pumps, water boilers, heat pumps…)
runs, and the integration drives the devices through Home Assistant.

## Technology stack

- Python 3.14+, Home Assistant 2026.2.1+.
- Dependencies: haversine, numpy, scipy, pytz, aiofiles.
- Tests: pytest, pytest-asyncio (`asyncio_mode=auto`), pytest-cov,
  freezegun, syrupy, pytest-homeassistant-custom-component.
- Ruff (format and lint), mypy (types).

## Architecture

### Two layers, one strict boundary

- **Domain layer** — `custom_components/quiet_solar/home_model/`: pure
  Python. The solver, constraints, load models, commands. It never
  imports `homeassistant.*`; data it needs from Home Assistant is passed
  as parameters. Breaking this boundary is a critical error.
- **Integration layer** — `custom_components/quiet_solar/ha_model/`:
  bridges Home Assistant states and entities to the domain. Every Home
  Assistant API call lives here.
- **UI** — `custom_components/quiet_solar/ui/`: dashboard generation
  (`ui/dashboard.py`, through the lovelace API) and the custom JS cards.
  Do not change JS card code unless asked. Dashboard content survives
  restarts; only resources are updated at startup.

### Runtime data flow

```text
HA state changes → HADeviceMixin tracks states → QSDataHandler.async_update_all_states()
→ Home.update_states() → Home.solve() via PeriodSolver → Load.execute_command() → HA service calls
```

`QSDataHandler` runs three async cycles: state polling (about 4 s), load
management (about 7 s) and forecast refresh (about 30 s). The solver runs
inside the load-management cycle, but only when a constraint or state
change resets `_last_solve_done`, or after a 5-minute fallback. It plans
in 15-minute steps (`SOLVER_STEP_S = 900` in `const.py`). Do not confuse
the cycle frequency, the re-solve frequency and the planning step. Do not
change `SOLVER_STEP_S`: every constraint and the solver depend on it.

The hot paths are the three cycles of `QSDataHandler` and the solver:
heavy or blocking work added there is paid every few seconds, and a
blocking call in the event loop or a cycle that overruns is a failure
in normal use.

### Adding a device type

```text
"Add" in the HA UI → config_flow.py steps → ConfigEntry → __init__.py async_setup_entry()
→ device registered via HADeviceMixin → platforms (sensor/switch/number/select/button) create entities
→ QSDataHandler picks the device up on its next cycle
```

A new device type touches all of:

1. `const.py` — a `CONF_TYPE_NAME_QS*` constant and every config key;
2. `home_model/` — the domain model, if it needs one;
3. `ha_model/` — the bridge class, extending `HADeviceMixin`;
4. `config_flow.py` — the configuration steps;
5. the platform files (`sensor.py`, `switch.py`, …) — its entities;
6. tests — full coverage of the new code.

### Home Assistant

- Home Assistant calls the platform and entity hooks itself: a
  platform's `async_setup_entry`, an entity's properties
  (`native_value`, `available`, …) and its `async_*` service methods
  have a user though no code of the repo calls them.
- A Home Assistant state read handles the `unknown` and `unavailable`
  states: an entity that has not reported yet, or whose device is
  offline, holds one of them instead of a value.

## Diagnostics

What to collect for a bug, as a menu to pick from:

- the Home Assistant and Quiet Solar versions;
- the debug logs around the incident, with the logger
  `custom_components.quiet_solar` at debug level;
- the config-entry options of the devices concerned;
- the entity histories around the incident (charger, car, solar
  production, grid);
- the solver's inputs: the constraints, the forecasts and the device
  states it planned from.

## Code rules

### Constants and naming

- Every configuration key and constant lives in `const.py`; never
  hardcode a key string.
- `CONF_*` for config keys, `CONF_TYPE_NAME_QS*` for device types,
  `*_SENSOR` for sensor constants, `DASHBOARD_*` for dashboard constants.

### Python

- `from __future__ import annotations` at the top of every file.
- Type hints on every function, method and variable; use current Python
  (pattern matching, dataclasses, walrus).
- American English, sentence case, in code, comments and docs.
- A short docstring on each file and on every public function; comments
  say why, not what.

### Async

- All external I/O is async; never block the event loop
  (`requests.get`, `time.sleep`, file I/O).
- Blocking work goes through `hass.async_add_executor_job()`; group
  executor jobs, since each switch costs.
- `asyncio.sleep()`, never `time.sleep()`. Use `gather` rather than
  awaiting in a loop. Mark event-loop-safe functions `@callback`.

### Errors

- The most specific exception: `ServiceValidationError` for user input,
  `HomeAssistantError` for device failures; at setup,
  `ConfigEntryNotReady` (temporary), `ConfigEntryAuthFailed`
  (authentication), `ConfigEntryError` (permanent).
- Keep `try` blocks to the call that can raise; process the result after.
- No bare `except Exception`, except in config flows and background
  tasks.

### Logging

- `_LOGGER = logging.getLogger(__name__)` in every module that logs.
- Lazy formatting, `_LOGGER.debug("Value %s", value)`: no f-strings in log
  calls, no period at the end, no integration name, no sensitive data.
- Debug level for what the user does not need; log an unavailability
  once and its recovery once.

### Translations

Never edit `translations/en.json`: edit `strings.json`, then run
`bash scripts/generate-translations.sh`.

### User-facing messages

Friendly, second person, sentence case, no abbreviations (readers are
often not native English speakers); backticks around file paths, names
and field values.

## Tests

### Infrastructure — use it before writing your own

- `tests/factories.py` builds real domain objects; use it rather than
  `MagicMock` for domain logic: `MinimalTestHome`, `MinimalTestLoad`,
  `create_constraint()`, `create_charge_percent_constraint()`,
  `create_load_command()`, `create_state_cmd()`,
  `create_minimal_home_model()`, `create_charger_group()`,
  `create_inner_state()`, `create_test_car_double()`,
  `create_test_charger_double()`, `create_test_dynamic_group_double()`.
- `tests/ha_tests/const.py` holds the standard mock configs for Home
  Assistant tests (`MOCK_HOME_CONFIG`, `MOCK_CAR_CONFIG`,
  `MOCK_CHARGER_CONFIG`, `MOCK_SENSOR_STATES`). Extend them; do not
  invent new ones.
- `tests/conftest.py` provides `FakeHass`, `FakeConfigEntry`,
  `FakeState`, `FakeStates` and `FakeServices`, to test without a real
  Home Assistant.

### Layout and style

- `tests/` — domain tests and cross-cutting integration tests;
  `tests/ha_tests/` — integration-layer tests, with their own conftest;
  `tests/utils/` — shared helpers (`energy_validation.py`,
  `scenario_builders.py`).
- Plain test functions and fixtures, no test classes; no
  `@pytest.mark.asyncio` (auto mode).
- `freezegun` for time. Explicit assertions over snapshots; use syrupy
  only for complex output or when asked.
- Never reach into `hass.data` in a test; go through fixtures and setup.
- Expressive test names and rich scenarios: a pleasant test
  infrastructure is a project goal. If a test is tedious to write, improve
  the infrastructure.
