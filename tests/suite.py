"""Read tests/suite.txt, the one list of regression test scripts (T30).

    from suite import entries
    entries("test")                  [("tests/run_api.py", []), ...]
    entries("test", kernel_dir=True) the same, less the [not-kernel-dir] scripts

    python3 tests/suite.py test                   one line per entry: script and arguments
    python3 tests/suite.py test --kernel-dir      as run_suite_kernel_dir.sh runs them
    python3 tests/suite.py --check                every listed script exists; exit 1 if not

The file format is described at the top of tests/suite.txt. A [not-kernel-dir] line
names a [test] script and gives the reason; a line without a reason is an error.
"""
from __future__ import print_function

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUITE = os.path.join(ROOT, "tests", "suite.txt")
SECTIONS = ("test", "slow", "not-kernel-dir")


def _parse(path=SUITE):
    out = dict((s, []) for s in SECTIONS)
    section = None
    for n, line in enumerate(open(path), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1]
            if section not in out:
                raise ValueError("%s:%d: unknown section [%s]" % (path, n, section))
            continue
        if section is None:
            raise ValueError("%s:%d: entry before any section" % (path, n))
        words = line.split()
        if section == "not-kernel-dir" and len(words) < 2:
            raise ValueError("%s:%d: [not-kernel-dir] %s needs a reason" % (path, n, words[0]))
        out[section].append((words[0], words[1:]))
    return out


def entries(section, kernel_dir=False, path=SUITE):
    """(script, args) pairs of one section; with kernel_dir, less [not-kernel-dir]."""
    if section not in SECTIONS:
        raise ValueError("unknown section %r" % section)
    p = _parse(path)
    got = p[section]
    if kernel_dir:
        skip = set(s for s, _ in p["not-kernel-dir"])
        got = [(s, a) for s, a in got if s not in skip]
    return got


def check(path=SUITE):
    """Return the problems: listed scripts that do not exist, and [not-kernel-dir] names
    that are not in [test]."""
    p = _parse(path)
    bad = []
    for sec in ("test", "slow"):
        for s, _ in p[sec]:
            if not os.path.isfile(os.path.join(ROOT, s)):
                bad.append("[%s] %s: no such file" % (sec, s))
    tests = set(s for s, _ in p["test"])
    for s, _ in p["not-kernel-dir"]:
        if s not in tests:
            bad.append("[not-kernel-dir] %s: not in [test]" % s)
    return bad


def main(argv):
    if argv[:1] == ["--check"]:
        bad = check()
        for b in bad:
            print("suite.txt: " + b)
        return 1 if bad else 0
    if not argv or argv[0] not in SECTIONS:
        print(__doc__)
        return 2
    for s, a in entries(argv[0], kernel_dir="--kernel-dir" in argv[1:]):
        print(" ".join([s] + a))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
