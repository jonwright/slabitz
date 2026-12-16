"""How a test script ends: pass, fail or not run (T30).

    from outcome import finish, data_missing, NOT_RUN

Every script in tests/suite.txt ends through finish(), which prints

    compared <N> <unit>             always (N bytes, cases, ... named by <unit>)
    not run: <n> (<reason>)         when some cases could not run

and exits

    0        PASS: something was compared (N > 0) and nothing failed
    1        FAIL: a case failed, nothing was compared, or a case was not run while
             SLABITZ_REQUIRE_DATA=1
    3        NOT RUN (NOT_RUN): nothing compared, nothing failed, and some cases could
             not run for want of an optional input (real or synthetic data, libpac.so,
             the bitshuffle package)

The runners (tools/sbz.sh `sbz test`, tests/test_suite.py) apply the same rule from
outside: exit 0 without a `compared N` line with N > 0 is a failure, and exit 3 is NOT
RUN, or a failure under SLABITZ_REQUIRE_DATA=1. The ESRF agent root sets that variable,
so there every missing input is a failure; outside ESRF a missing input is reported as
not run.

Missing optional input is the only reason to not run a case. A missing dependency of
the test itself (numpy, h5py, the library, a GPU) is a failure.
"""
from __future__ import print_function

import os
import sys

__all__ = ["NOT_RUN", "require_data", "data_missing", "finish"]

NOT_RUN = 3


def require_data():
    """True when SLABITZ_REQUIRE_DATA asks for every optional input to be present."""
    return os.environ.get("SLABITZ_REQUIRE_DATA", "").lower() in ("1", "true", "yes")


def data_missing(what, path=None):
    """Report one case that cannot run because `what` (at `path`) is missing.

    Prints a `not run:` line, or a FAIL line under SLABITZ_REQUIRE_DATA=1. Returns 1, to
    be added to the script's not-run count (finish() turns that count into a failure
    under SLABITZ_REQUIRE_DATA=1)."""
    where = " (%s)" % path if path else ""
    if require_data():
        print("FAIL: %s missing%s (SLABITZ_REQUIRE_DATA=1)" % (what, where))
    else:
        print("not run: 1 (%s missing%s)" % (what, where))
    return 1


def finish(compared, failed=0, not_run=0, reason="optional input missing", unit="bytes",
           required=None):
    """Print the counts and exit 0, 1 or NOT_RUN (see the module docstring).

    compared   what was checked against an independent reference (bytes, cases, ...)
    failed     cases that failed
    not_run    cases skipped for a missing optional input
    reason     why they were not run (one line)
    unit       what `compared` counts, printed after the number
    required   whether a not-run case is a failure; default require_data(). Pass False
               for a case that cannot run on this interpreter whatever the data
               (tests/h5compat.py: hdf5plugin-zstd on Python 2)."""
    if required is None:
        required = require_data()
    print("compared %d %s" % (compared, unit))
    if not_run:
        print("not run: %d (%s)" % (not_run, reason))
    if failed:
        print("FAIL: %d case(s) failed" % failed)
        sys.exit(1)
    if not_run and required:
        print("FAIL: %d case(s) not run under SLABITZ_REQUIRE_DATA=1" % not_run)
        sys.exit(1)
    if compared <= 0:
        if not_run:
            print("NOT RUN")
            sys.exit(NOT_RUN)
        print("FAIL: nothing compared")
        sys.exit(1)
    print("PASS")
    sys.exit(0)
