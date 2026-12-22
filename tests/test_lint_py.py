"""tools/lint_py.py finds what it should, and tests/py23.py works (Python 2.7 and 3).

Run with pytest under both interpreters (CI and `sbz lint` do)."""
from __future__ import print_function, division

import os
import shutil
import sys
import tempfile
import threading

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)

import lint_py  # noqa: E402
import py23  # noqa: E402

PY3 = sys.version_info[0] >= 3

# (snippet, code expected on Python 3, code expected on Python 2.7)
# COMPILE on 2.7 means 2.7 cannot even parse it.
BAD = [
    ('x = 1\ny = f"{x}"\n', 'SYNTAX', 'COMPILE'),
    ('def f():\n    n = 0\n    def g():\n        nonlocal n\n', 'SYNTAX', 'COMPILE'),
    ('def f(a, *b, c=1):\n    pass\n', 'SYNTAX', 'COMPILE'),
    ('def f(a: int):\n    pass\n', 'SYNTAX', 'COMPILE'),
    ('def f():\n    yield from range(3)\n', 'SYNTAX', 'COMPILE'),
    ('a, *b = [1, 2]\n', 'SYNTAX', 'COMPILE'),
    ('a = [*range(3)]\n', 'SYNTAX', 'COMPILE'),
    ('try:\n    pass\nexcept Exception as e:\n    raise ValueError() from e\n', 'SYNTAX', 'COMPILE'),
    ('from __future__ import print_function\nprint(1, flush=True)\n', 'LIB', 'LIB'),
    ('print("x")\n', 'FUTURE', 'FUTURE'),
    ('x = 1 / 2\n', 'FUTURE', 'FUTURE'),
    ('import subprocess\nsubprocess.run(["true"])\n', 'LIB', 'LIB'),
    ('import subprocess\nsubprocess.call(["true"], timeout=3)\n', 'LIB', 'LIB'),
    ('import time\nt = time.perf_counter()\n', 'LIB', 'LIB'),
    ('import os\nos.makedirs("d", exist_ok=True)\n', 'LIB', 'LIB'),
    ('import pathlib\n', 'LIB', 'LIB'),
    ('from statistics import median\n', 'LIB', 'LIB'),
    ('n = int.from_bytes(b"ab", "little")\n', 'LIB', 'LIB'),
    ('p = "a b c".split(maxsplit=1)\n', 'LIB', 'LIB'),
    ('import numpy\nb = bytes(numpy.zeros(4))\n', 'LIB', 'LIB'),
    ('b = bytes([1, 2])\n', 'LIB', 'LIB'),
    ('x = 1\nok = isinstance(x, (int, float))\n', 'LIB', 'LIB'),
    ('import random\nx = random.Random(1).choices([1, 2], k=1)\n', 'LIB', 'LIB'),
    ('class A(object):\n    def f(self):\n        super().f()\n', 'LIB', 'LIB'),
    ('try:\n    pass\nexcept FileNotFoundError:\n    pass\n', 'BUILTIN', 'BUILTIN'),
    ('for i in xrange(3):\n    pass\n', 'BUILTIN', 'BUILTIN'),
    ('d = {}\nd.iteritems()\n', 'BUILTIN', 'BUILTIN'),
    ('s = "caf\xc3\xa9"\n', 'ASCII', 'ASCII'),
    ('import subprocess\nsubprocess.run(["true"])  # py3-only:\n', 'LIB', 'LIB'),
]

GOOD = [
    'import re\np = re.split(" ", "a b c", maxsplit=1)\nq = "a b".split(None, 1)\n',
    'from __future__ import print_function, division\nprint(1 / 2)\n',
    'try:\n    from time import perf_counter\nexcept ImportError:\n'
    '    from time import time as perf_counter\n',
    'import sys\nimport subprocess\nif sys.version_info[0] >= 3:\n'
    '    subprocess.run(["true"])\n',
    'try:\n    FileNotFoundError\nexcept NameError:\n    FileNotFoundError = IOError\n',
    'b = bytes(bytearray(4))\nc = bytes(b"ab")\n',
    'import subprocess\nsubprocess.run(["true"])  # py3-only: needs 3.7 here\n',
    '# py3-only-file: a tool that only runs under Python 3\nx = f"{1}"\n',
    'x = 7 // 2\n',
    'import numbers\nok = isinstance(1, numbers.Integral)\n',
]


def _check_snippet(src):
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "snippet.py")
        with open(p, "wb") as f:
            f.write(src if isinstance(src, bytes) else src.encode("utf-8"))
        old = lint_py.ROOT
        lint_py.ROOT = d
        try:
            return lint_py.check("snippet.py")
        finally:
            lint_py.ROOT = old
    finally:
        shutil.rmtree(d)


def test_lint_finds_each_bad_snippet():
    checked = 0
    for src, code3, code2 in BAD:
        want = code3 if PY3 else code2
        codes = [c for _, c, _ in _check_snippet(src)]
        assert want in codes, (src, codes)
        checked += 1
    assert checked == len(BAD) > 20


def test_lint_quiet_on_good_snippets():
    for src in GOOD:
        assert _check_snippet(src) == [], src


def test_repo_is_clean():
    """The whole tree passes (the same check CI runs)."""
    if not os.path.exists(os.path.join(ROOT, ".git")):
        pytest.skip("not a git checkout: nothing says which files are the repository's")
    files = lint_py.tracked_files()
    assert len(files) > 100
    bad = [(f, r) for f in files for r in lint_py.check(f)]
    assert bad == [], bad[:20]


def test_run_capture_and_timeout():
    r = py23.run([sys.executable, "-c", "print('hi')"], capture=True, text=True, timeout=60)
    assert r.returncode == 0 and r.stdout.strip() == "hi"
    t0 = py23.monotonic()
    try:
        py23.run([sys.executable, "-c", "import time; time.sleep(30)"], timeout=1)
    except py23.TimeoutExpired:
        pass
    else:
        raise AssertionError("no TimeoutExpired")
    assert py23.monotonic() - t0 < 20
    try:
        py23.run([sys.executable, "-c", "import sys; sys.exit(3)"], check=True)
    except py23.CalledProcessError as e:
        assert e.returncode == 3
    else:
        raise AssertionError("no CalledProcessError")
    assert py23.check_output([sys.executable, "-c", "print(5)"], text=True).strip() == "5"


def test_small_helpers():
    import ctypes
    assert py23.from_le(b"\x01\x02\x03") == 0x030201
    assert py23.to_le(0x030201, 3) == b"\x01\x02\x03"
    assert py23.from_le(py23.to_le(2 ** 40 + 5, 8)) == 2 ** 40 + 5
    assert py23.median([3, 1, 2]) == 2 and py23.median([1, 2, 3, 4]) == 2.5
    assert py23.mean([1, 2]) == 1.5
    assert py23.as_bytes(bytearray(b"ab")) == b"ab"
    assert py23.as_bytes(memoryview(b"abc")[1:]) == b"bc"
    assert py23.as_bytes((ctypes.c_uint8 * 2)(7, 8)) == b"\x07\x08"
    assert py23.as_bytes(ctypes.c_uint32(1)) == b"\x01\x00\x00\x00"
    assert py23.as_bytes((ctypes.c_uint8 * 4)(1, 2, 3, 4)[:3]) == b"\x01\x02\x03"
    d = tempfile.mkdtemp()
    try:
        sub = os.path.join(d, "a", "b")
        py23.makedirs(sub)
        py23.makedirs(sub)
        assert os.path.isdir(sub)
    finally:
        shutil.rmtree(d)
    with py23.temp_dir() as t:
        assert os.path.isdir(t)
    assert not os.path.exists(t)
    assert py23.which("sh") is not None and py23.which("no-such-program-xyz") is None


def test_barrier():
    b = py23.Barrier(3)
    seen = []

    def worker():
        seen.append(b.wait())

    ts = [threading.Thread(target=worker) for _ in range(3)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(30)
    assert sorted(seen) == [0, 1, 2]


def test_default_rng():
    import numpy as np
    for r in (py23.default_rng(5), py23._LegacyRng(5), py23._LegacyRng([1, 2 ** 40])):
        a = r.integers(0, 256, size=1000, dtype=np.uint8)
        assert a.dtype == np.uint8 and a.min() >= 0 and a.max() <= 255 and len(set(a)) > 100
        b = r.integers(10, size=50)
        assert b.min() >= 0 and b.max() < 10
        c = r.integers(1, 3, size=200, endpoint=True)
        assert set(c.tolist()) == set([1, 2, 3])
        u = r.integers(0, 2 ** 64, size=10, dtype=np.uint64)
        assert u.dtype == np.uint64
        x = r.random(7)
        assert x.shape == (7,) and 0 <= x.min() and x.max() < 1
        assert r.poisson(3.0, size=4).shape == (4,)
        assert r.choice([1, 2, 3]) in (1, 2, 3)
    assert (py23._LegacyRng(9).integers(0, 99, size=20) ==
            py23._LegacyRng(9).integers(0, 99, size=20)).all()


def test_namespace_package_import():
    d = tempfile.mkdtemp()
    try:
        os.mkdir(os.path.join(d, "pkg"))
        with open(os.path.join(d, "pkg", "mod.py"), "w") as f:
            f.write("X = 1\n")
        with open(os.path.join(d, "user.py"), "w") as f:
            f.write("from pkg.mod import X\n")
        old = lint_py.ROOT
        lint_py.ROOT = d
        try:
            assert [c for _, c, _ in lint_py.check("user.py")] == ["LIB"]
            with open(os.path.join(d, "pkg", "__init__.py"), "w") as f:
                f.write("")
            assert lint_py.check("user.py") == []
        finally:
            lint_py.ROOT = old
    finally:
        shutil.rmtree(d)
