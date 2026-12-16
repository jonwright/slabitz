#!/usr/bin/env python3
"""The pytest entry point over every slabitz test script (T02, T30).

One parametrized test per entry of tests/suite.txt ([test]: what `sbz test` runs; [slow]:
minutes each, marked `slow`) and per non-retired script of `sbz test-kernels` (the SCRIPTS
table of tests/run_kernel_scripts.sh, skipping RETIRED ones). Both lists are read at
collection time, so they cannot drift from what the runners execute.

Each test runs the script as a subprocess, from the repository root, under a timeout,
and applies the rule of tests/outcome.py: exit 0 passes only with a last `compared N`
line with N > 0; exit 3 (NOT_RUN: an optional input is missing) is a skip, or a failure
under SLABITZ_REQUIRE_DATA=1; anything else fails, printing the script's output. A script
is marked `gpu` when it needs a CUDA device. When SLABITZ_EXAMPLES is set the child gets
SLABITZ_REQUIRE_DATA=1, so missing example data is a failure there.

Usage:  sbz pytest            (== python3 -m pytest tests)
        sbz pytest -m "not slow"
"""

import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = os.path.join(ROOT, "tests")
sys.path.insert(0, TESTS)
from py23 import run
from outcome import NOT_RUN
import suite

# CPU-only kernel scripts (no cubin, no CUDA context): the ones T01's report
# calls CPU-only.  They all appear in run_kernel_scripts.sh with kernel "-".
CPU_ONLY = frozenset({"run_dsq_chain", "run_e2e_chain", "run_fso_chain", "run_lit_chain"})

# Per-test timeouts (seconds)
SBZ_TEST_TIMEOUT = 900
SLOW_TIMEOUT = 1800
KERNEL_TIMEOUT = 300


class Spec:
    """One parametrized test: a script (path relative to the repository root) and how to
    run it."""

    def __init__(self, script, gpu, slow, data_script, envs=(), argv=(), timeout=900,
                 kernel=None):
        self.script = script
        self.gpu = gpu
        self.slow = slow
        self.data_script = data_script  # script launches a kernel (test-kernels) vs not
        self.envs = tuple(envs)
        self.argv = tuple(argv)
        self.timeout = timeout
        self.kernel = kernel
        name = os.path.splitext(os.path.basename(script))[0]
        tags = list(self.envs) if self.envs else ([a for a in self.argv if a.startswith("--")]
                                                  if not data_script else [])
        self.id = name + ("[%s]" % ",".join(tags) if tags else "")

    def run(self):
        env = dict(os.environ)
        if os.environ.get("SLABITZ_EXAMPLES"):
            env["SLABITZ_REQUIRE_DATA"] = "1"
        for kv in self.envs:
            k, v = kv.split("=", 1)
            env[k] = v
        cmd = [sys.executable, os.path.join(ROOT, self.script)] + list(self.argv)
        p = run(cmd, env=env, capture=True, text=True, timeout=self.timeout, cwd=ROOT)
        out = "%s failed rc=%%d\n--- STDOUT ---\n%s\n--- STDERR ---\n%s" % (
            self.id, p.stdout, p.stderr)
        if p.returncode == NOT_RUN:
            why = [l for l in p.stdout.splitlines() if l.startswith("not run:")]
            if env.get("SLABITZ_REQUIRE_DATA", "").lower() in ("1", "true", "yes"):
                raise AssertionError("not run under SLABITZ_REQUIRE_DATA=1: " + out % 3)
            pytest.skip("%s: %s" % (self.id, why[-1] if why else "not run (exit 3)"))
        if p.returncode != 0:
            raise AssertionError(out % p.returncode)
        counts = re.findall(r"^compared (\d+)(?: |$)", p.stdout, re.M)
        if not counts or int(counts[-1]) <= 0:
            raise AssertionError("exit 0 but no 'compared N' line with N > 0: " + out % 0)
        return p


def kernel_scripts():
    """(script, kernel, envs) tuples from the SCRIPTS table of the kernel runner."""
    text = open(os.path.join(TESTS, "run_kernel_scripts.sh")).read()
    m = re.search(r'SCRIPTS="\n(.*?)\n"', text, re.S)
    if not m:
        raise RuntimeError("run_kernel_scripts.sh: no SCRIPTS table found")
    out = []
    for line in m.group(1).splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(":")
        script = parts[0]
        kernel = parts[1] if len(parts) > 1 else "-"
        envs = parts[2] if len(parts) > 2 else ""
        out.append((script, kernel, envs))
    return out


def is_retired(script):
    try:
        head = open(os.path.join(TESTS, script + ".py")).read().splitlines()[:5]
    except (IOError, OSError):     # IOError: open() on Python 2
        return False
    return any(l.startswith('"""RETIRED (T01):') for l in head)


def build_specs():
    sys.path.insert(0, TESTS)
    import kparams
    specs = []
    seen = set()

    for section, slow, timeout in (("test", False, SBZ_TEST_TIMEOUT), ("slow", True, SLOW_TIMEOUT)):
        for script, argv in suite.entries(section):
            specs.append(Spec(script, gpu=True, slow=slow, data_script=False,
                              argv=argv, timeout=timeout))

    for script, kernel, envs in kernel_scripts():
        if is_retired(script):
            continue
        key = (script, envs)
        if key in seen:
            continue
        seen.add(key)
        gpu = kernel != "-"
        argv = (kparams.kernel_file(kernel),) if gpu else ()
        specs.append(Spec(os.path.join("tests", script + ".py"), gpu=gpu, slow=False,
                          data_script=True, envs=envs.split(",") if envs else (), argv=argv,
                          timeout=KERNEL_TIMEOUT, kernel=kernel))
    return specs


SPECS = build_specs()


@pytest.mark.parametrize(
    "spec",
    [pytest.param(s, id=s.id, marks=tuple(
        ([pytest.mark.gpu] if s.gpu else []) + ([pytest.mark.slow] if s.slow else [])))
        for s in SPECS],
)
def test_script(spec):
    spec.run()
