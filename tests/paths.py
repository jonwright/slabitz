"""The data / library directories the tests, bench and tools read from (T31 Part C).

Each accessor returns the environment variable when it is set and non-empty,
else the $SLABITZ_DEV_ROOT layout when SLABITZ_DEV_ROOT is set, else None.  There
is no other default (the old ROOT/../examples, ROOT/workspace/examples and
ROOT/../pac-zstd/build defaults went; tools/setup_workspace.sh keeps a
single-checkout workspace working by exporting these variables).  A caller
treats None (or a path that does not exist) exactly as it treats a missing input
today: outcome.data_missing -> NOT RUN, or the script's existing error.

This is the only place tests/, bench/ and tools/ read SLABITZ_EXAMPLES,
SLABITZ_SYNTH, PAC_LIB or SLABITZ_DEV_ROOT.

Runs unchanged on Python 2.7 and 3 (ASCII only).
"""

from __future__ import absolute_import, division, print_function

import os


def dev_root():
    """$SLABITZ_DEV_ROOT (the shared agent root), or None."""
    v = os.environ.get("SLABITZ_DEV_ROOT")
    return v if v else None


def examples():
    """Real detector files: SLABITZ_EXAMPLES, else $SLABITZ_DEV_ROOT/data/real."""
    v = os.environ.get("SLABITZ_EXAMPLES")
    if v:
        return v
    root = dev_root()
    if root:
        return os.path.join(root, "data", "real")
    return None


def example(name):
    """`name` under examples(). With no examples directory set, a path that does
    not exist and names the variable (so `os.path.exists` is False and a "missing"
    message says what to set)."""
    return os.path.join(examples() or "$SLABITZ_EXAMPLES", name)


def synth():
    """Synthetic twins of those files: SLABITZ_SYNTH, else
    $SLABITZ_DEV_ROOT/data/synth/current."""
    v = os.environ.get("SLABITZ_SYNTH")
    if v:
        return v
    root = dev_root()
    if root:
        return os.path.join(root, "data", "synth", "current")
    return None


def pac_lib():
    """libpac.so (the pac-zstd reference): PAC_LIB, else
    $SLABITZ_DEV_ROOT/ext/pac-zstd/build/libpac.so."""
    v = os.environ.get("PAC_LIB")
    if v:
        return v
    root = dev_root()
    if root:
        return os.path.join(root, "ext", "pac-zstd", "build", "libpac.so")
    return None
