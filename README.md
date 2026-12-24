# Quiet Solar

A Home Assistant custom integration that maximizes solar
self-consumption. A constraint-based solver plans when each load runs
(car chargers, batteries, pool pumps, water boilers, heat pumps…), and
the integration drives the devices through Home Assistant.

## Install

Through [HACS](https://hacs.xyz): add this repository as a custom
repository of type *Integration*, install **Quiet Solar**, restart Home
Assistant, then add the integration from *Settings → Devices & services*.

## Documentation

- Product documentation: [docs/product/](docs/product/)
- Issues: <https://github.com/tmenguy/quiet-solar/issues>

## Development

The project is developed with
[SPHarness](https://github.com/SquarePebble/SPHarness), a development
pipeline with its own repository. Here it is the git submodule
`SPHarness/`, so clone the project with its files:

```bash
git clone --recurse-submodules https://github.com/tmenguy/quiet-solar
```

In a clone made without that option, `SPHarness/` is empty. Fill it from
the root of the clone:

```bash
git submodule update --init SPHarness
```

Then set the machine up, once:

1. `bash setenv.sh` builds the project's Python environment, `venv`;
2. the harness's environment and its agents are in its install page,
   [A new machine](https://github.com/SquarePebble/SPHarness/blob/release/docs/install.md#a-new-machine).

Then read [AGENTS.md](AGENTS.md).
