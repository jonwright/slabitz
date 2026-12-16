# ESRF maintainer infrastructure

ESRF maintainer infrastructure: the shared development root, Slurm jobs, the
Python 2.7 image. These are the tools an ESRF maintainer runs; a person outside
ESRF does not need them (see `tools/setup_workspace.sh` and `README.md`).

- `dev_root.sh` — the `dev-root` admin script: creates and health-checks the
  shared agent root `$SLABITZ_DEV_ROOT`, its worktrees, environment and data
  links. Run by the `bin/dev-root` wrapper in the root.
- `AGENT_START.md.in` — template for the root's `AGENT_START.md`, rendered by
  `dev-root init` with `@ROOT@` substituted.
- `data_inventory.py` — writes the real-data `INVENTORY.md` (per-file shape,
  dtype, filters, sha256) for the shared `data/real` tree.
- `py27.def` — Singularity definition for the Python 2.7 test image
  (`slabitz-py27.sif`); the maintainer builds it, agents never do.
