#!/usr/bin/env python3
"""The library as others get it:

  - build/libslabitz.so exports exactly the functions of include/slabitz.h, has the soname
    libslabitz.so.0 and no RPATH;
  - `make install` puts library, links, header and kernels in place, and refuses to when
    the kernels do not fit the library;
  - examples/c/decode_encode.c, built against the installed files only, finds the installed
    kernels and runs.
"""
from __future__ import print_function, division

import os
import re
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from outcome import finish  # noqa: E402
from py23 import check_output, run, which  # noqa: E402

LIB = os.path.join(ROOT, "build", "libslabitz.so")


def check_symbols():
    with open(os.path.join(ROOT, "include", "slabitz.h")) as f:
        text = re.sub(r"/\*.*?\*/", " ", f.read(), flags=re.S)
    declared = set(re.findall(r"SBZ_API[^;(]*?\b(sbz_\w+)\s*\(", text))
    out = check_output(["nm", "-D", "--defined-only", LIB], text=True)
    exported = set(line.split()[-1].split("@")[0] for line in out.splitlines() if line.strip())
    assert len(declared) == 20, sorted(declared)
    assert exported == declared, "only exported: %s; only declared: %s" % (
        sorted(exported - declared), sorted(declared - exported))
    dyn = check_output(["readelf", "-d", "-W", LIB], text=True)
    assert re.search(r"SONAME.*\[libslabitz\.so\.0\]", dyn), dyn
    assert not re.search(r"RPATH|RUNPATH", dyn), dyn
    print("symbols: %d declared and exported" % len(exported))


def find_cuda_h():
    """The include directory of a CUDA toolkit."""
    nvcc = which("nvcc")
    dirs = [os.environ.get("CUDA_PATH"), os.environ.get("CUDA_HOME"), os.environ.get("CONDA_PREFIX"),
            os.path.dirname(os.path.dirname(os.path.realpath(nvcc))) if nvcc else None,
            "/usr/local/cuda"]
    for d in dirs:
        for sub in ("include", "targets/x86_64-linux/include"):
            if d and os.path.isfile(os.path.join(d, sub, "cuda.h")):
                return os.path.join(d, sub)
    return None


def libcuda_path():
    """The driver library the loader finds (it need not be on the linker's path)."""
    import ctypes
    ctypes.CDLL("libcuda.so.1")
    with open("/proc/self/maps") as f:
        for line in f:
            if "libcuda.so" in line:
                return line.split()[-1]
    raise AssertionError("libcuda.so.1 not mapped")


def main():
    run(["make", "-s", "-C", ROOT], check=True)
    inc, cc = find_cuda_h(), os.environ.get("CC", "cc")
    missing = [n for n, have in (("nm and readelf", which("nm") and which("readelf")), ("a C compiler", which(cc.split()[0])),
                                 ("cuda.h", inc)) if not have]
    if missing:  # a container with Python only (the 2.7 image): cannot be checked there
        finish(0, not_run=1, reason="no " + ", ".join(missing),
               required=None if sys.version_info[0] >= 3 else False)
    check_symbols()
    if not os.path.isfile(os.path.join(ROOT, "build", "kernels", "sbz_kernels.id")):
        raise SystemExit("FAIL: no build/kernels: run `sbz build-sm35 && sbz build-fatbins`")
    tmp = tempfile.mkdtemp(prefix="sbz_install_")
    try:
        r = run(["make", "-s", "-C", ROOT, "install", "PREFIX=" + tmp, "KERNELS=" + tmp],
                capture=True, text=True)
        assert r.returncode != 0 and "build them first" in r.stderr, r.stderr
        assert os.listdir(tmp) == [], "a refused install left files"

        run(["make", "-s", "-C", ROOT, "install", "PREFIX=" + tmp], check=True)
        lib = os.path.join(tmp, "lib")
        names = sorted(n for n in os.listdir(lib) if n.startswith("libslabitz"))
        assert len(names) == 3 and names[:2] == ["libslabitz.so", "libslabitz.so.0"], names
        assert os.path.basename(os.path.realpath(os.path.join(lib, "libslabitz.so"))) == names[2]
        nfat = sum(n.endswith(".fatbin") for _d, _s, fs in os.walk(lib) for n in fs)
        with open(os.path.join(ROOT, "src", "sbz_kernels_gen.h")) as f:
            nker = f.read().count("static const sbz_kparam sbz_kparams_")  # one per kernel
        assert nfat == nker > 0, (nfat, nker)

        exe = os.path.join(tmp, "decode_encode")
        run(cc.split() + ["-std=c99", "-Wall", "-Wextra", "-Werror",
             "-I" + os.path.join(tmp, "include"), "-I" + inc,
             os.path.join(ROOT, "examples", "c", "decode_encode.c"), "-L" + lib, "-lslabitz",
             libcuda_path(), "-Wl,-rpath," + lib, "-Wl,--allow-shlib-undefined", "-o", exe],
            check=True)
        env = dict(os.environ)
        env.pop("SLABITZ_KERNEL_DIR", None)
        env["LD_LIBRARY_PATH"] = os.path.dirname(libcuda_path())  # and nothing else
        r = run([exe], capture=True, text=True, env=env, timeout=120)
        print(r.stdout.strip() + r.stderr)
        assert r.returncode == 0, r.returncode
        compared = int(re.search(r"compared (\d+) bytes", r.stdout).group(1))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    finish(compared)


if __name__ == "__main__":
    main()
