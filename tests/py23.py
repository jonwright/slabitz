"""Python 2.7 / 3 helpers for slabitz's tests, benches and tools.

Every Python file in this repository runs on Python 2.7 and on Python 3
(AGENTS.md; `tools/lint_py.py` checks it). This module holds the few things
that need more than an idiom. Import it as the other test helpers are
imported (`tests/` on `sys.path`):

    from py23 import run, TimeoutExpired, perf_counter, median

    r = run(["make", "-q"], timeout=60, capture=True, text=True)
    r.returncode, r.stdout, r.stderr

Simple cases need no helper:

    f"{x:.3f}"                    -> "{:.3f}".format(x)
    nonlocal n                    -> a one-element list, n[0] += 1
    print(..., flush=True)        -> print(...); sys.stdout.flush()
    os.makedirs(d, exist_ok=True) -> makedirs(d) below
    int.from_bytes(b, "little")   -> struct.unpack("<I", b)[0], or from_le() below
    subprocess.DEVNULL            -> open(os.devnull, "wb")
    open(p, encoding="utf-8")     -> io.open(p, encoding="utf-8")
    pathlib.Path(p) / "x"         -> os.path.join(p, "x")
    concurrent.futures pool.map   -> multiprocessing.pool.ThreadPool(n).map
    bytes(numpy_array)            -> numpy_array.tobytes()
    numpy.random.default_rng(s)   -> default_rng(s) below (numpy 1.16 on Python 2.7)
"""
from __future__ import print_function, division

import contextlib
import ctypes
import numbers
import os
import shutil
import subprocess
import sys
import tempfile
import threading

try:
    from time import perf_counter
except ImportError:  # Python 2
    from time import time as perf_counter
try:
    from time import monotonic
except ImportError:  # Python 2
    from time import time as monotonic

__all__ = ["PY2", "run", "TimeoutExpired", "CalledProcessError", "check_output",
           "perf_counter", "monotonic", "makedirs", "temp_dir", "which", "median",
           "mean", "from_le", "to_le", "as_bytes", "Barrier", "default_rng"]

PY2 = sys.version_info[0] == 2
CalledProcessError = subprocess.CalledProcessError


class _TimeoutExpired(Exception):
    """subprocess.TimeoutExpired for Python 2 (same attributes)."""

    def __init__(self, cmd, timeout, output=None, stderr=None):
        Exception.__init__(self, "Command %r timed out after %s seconds" % (cmd, timeout))
        self.cmd = cmd
        self.timeout = timeout
        self.output = self.stdout = output
        self.stderr = stderr


TimeoutExpired = getattr(subprocess, "TimeoutExpired", _TimeoutExpired)


class Completed(object):
    """subprocess.CompletedProcess for Python 2 (same attributes)."""

    def __init__(self, args, returncode, stdout=None, stderr=None):
        self.args = args
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr

    def check_returncode(self):
        if self.returncode:
            raise CalledProcessError(self.returncode, self.args, self.stdout)


def run(cmd, timeout=None, capture=False, text=False, check=False, input=None, **popen_kw):
    """The subset of subprocess.run that slabitz uses, on Python 2.7 and 3.

    timeout  seconds; the child is killed and TimeoutExpired raised (as
             subprocess.run does)
    capture  capture stdout and stderr (subprocess.run's capture_output)
    text     decode them (universal_newlines); output is str on both
    check    raise CalledProcessError on a nonzero exit
    Other keywords (cwd, env, stdout, stderr, stdin, shell) go to Popen.
    """
    if capture:
        popen_kw.setdefault("stdout", subprocess.PIPE)
        popen_kw.setdefault("stderr", subprocess.PIPE)
    if text:
        popen_kw["universal_newlines"] = True
    if input is not None:
        popen_kw.setdefault("stdin", subprocess.PIPE)
    if not PY2:
        return subprocess.run(cmd, timeout=timeout, check=check, input=input, **popen_kw)
    p = subprocess.Popen(cmd, **popen_kw)
    fired = []

    def kill():
        fired.append(1)
        try:
            p.kill()
        except OSError:
            pass

    timer = threading.Timer(timeout, kill) if timeout is not None else None
    if timer is not None:
        timer.daemon = True
        timer.start()
    try:
        out, err = p.communicate(input)
    finally:
        if timer is not None:
            timer.cancel()
            timer.join()   # else a timer thread still waiting at exit prints an exception
    if fired:
        raise TimeoutExpired(cmd, timeout, out, err)
    r = Completed(cmd, p.returncode, out, err)
    if check:
        r.check_returncode()
    return r


def check_output(cmd, timeout=None, text=False, **popen_kw):
    """subprocess.check_output with a timeout on Python 2 too."""
    popen_kw.setdefault("stdout", subprocess.PIPE)
    return run(cmd, timeout=timeout, text=text, check=True, **popen_kw).stdout


def makedirs(path):
    """os.makedirs(path, exist_ok=True)."""
    try:
        os.makedirs(path)
    except OSError:
        if not os.path.isdir(path):
            raise
    return path


@contextlib.contextmanager
def temp_dir(**kw):
    """tempfile.TemporaryDirectory() as a context manager yielding the path."""
    d = tempfile.mkdtemp(**kw)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def which(name):
    """shutil.which(name): the full path of an executable on PATH, or None."""
    for d in os.environ.get("PATH", "").split(os.pathsep):
        p = os.path.join(d, name)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def median(xs):
    """statistics.median."""
    s = sorted(xs)
    n = len(s)
    if n == 0:
        raise ValueError("median of no data")
    if n % 2:
        return s[n // 2]
    return (s[n // 2 - 1] + s[n // 2]) / 2


def mean(xs):
    """statistics.mean (as a float)."""
    xs = list(xs)
    if not xs:
        raise ValueError("mean of no data")
    return sum(xs) / float(len(xs))


def from_le(b):
    """int.from_bytes(b, "little") for any length."""
    n = 0
    for i, c in enumerate(bytearray(b)):
        n |= c << (8 * i)
    return n


def to_le(n, length):
    """n.to_bytes(length, "little")."""
    if n < 0 or n >> (8 * length):
        raise OverflowError("%d does not fit in %d bytes" % (n, length))
    return bytes(bytearray((n >> (8 * i)) & 0xFF for i in range(length)))


def as_bytes(x):
    """The raw bytes of a buffer: bytes, bytearray, memoryview, numpy array,
    ctypes object, or a list/tuple of ints (a ctypes array slice). bytes(x) gives str(x) on Python 2 (text, not the buffer)."""
    if isinstance(x, bytes):
        return x
    if isinstance(x, (bytearray, list, tuple)):
        # a list of ints is what slicing a ctypes array gives; bytes(list) is its
        # repr text on Python 2
        return bytes(bytearray(x))
    if hasattr(x, "tobytes"):  # numpy arrays, memoryview
        return x.tobytes()
    if isinstance(x, (ctypes.Array, ctypes.Structure, ctypes.Union, ctypes._SimpleCData)):
        return ctypes.string_at(ctypes.addressof(x), ctypes.sizeof(x))
    raise TypeError("as_bytes: unsupported type %s" % type(x).__name__)


class _Barrier(object):
    """threading.Barrier(parties).wait() for Python 2 (no timeout, no abort)."""

    def __init__(self, parties):
        self.parties = parties
        self._count = 0
        self._generation = 0
        self._cond = threading.Condition()

    def wait(self):
        with self._cond:
            gen = self._generation
            index = self._count
            self._count += 1
            if self._count == self.parties:
                self._count = 0
                self._generation += 1
                self._cond.notify_all()
            else:
                while gen == self._generation:
                    self._cond.wait()
            return index


Barrier = getattr(threading, "Barrier", _Barrier)


def default_rng(seed=None):
    """numpy.random.default_rng(seed) where numpy has it (1.17 and later), so
    the data Python 3 generates is what it was before T29. numpy 1.16, the last
    release for Python 2.7, has no Generator: there it is a RandomState with the
    Generator methods slabitz uses (a different stream, so different data)."""
    import numpy
    if hasattr(numpy.random, "default_rng"):
        return numpy.random.default_rng(seed)
    return _LegacyRng(seed)


class _LegacyRng(object):
    """Generator.integers/random over numpy.random.RandomState; other methods
    (choice, normal, poisson, gamma, uniform, shuffle, bytes) are RandomState's."""

    def __init__(self, seed=None):
        import numpy
        self._np = numpy
        if seed is not None:
            if isinstance(seed, numbers.Integral):
                seed = int(seed) % 2 ** 32
            else:
                seed = [int(x) % 2 ** 32 for x in seed]
        self._rs = numpy.random.RandomState(seed)

    def integers(self, low, high=None, size=None, dtype=None, endpoint=False):
        if high is None:
            low, high = 0, low
        if endpoint:
            high = high + 1
        return self._rs.randint(low, high, size=size,
                                dtype=self._np.int64 if dtype is None else dtype)

    def random(self, size=None):
        return self._rs.random_sample(size)

    def __getattr__(self, name):
        return getattr(self._rs, name)
