#!/usr/bin/env python3
"""Build a pure-ctypes, version-independent wheel for slabitz (PEP 427).

Bundles:
  - slabitz/*.py
  - slabitz/libslabitz.so (RPATH-free, CUDA driver dlopen only)
  - slabitz/kernels/sbz_kernels.id + all 30 portable .fatbin files

Derives the manylinux_<major>_<minor>_<arch> tag from the ELF dynamic symbol
versions in libslabitz.so (floored at 2.17, matching bslz4_to_sparse), using
only the Python standard library and readelf.
"""
from __future__ import print_function, division

import argparse
import base64
import hashlib
import io
import os
import re
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

sys.path.insert(0, os.path.join(ROOT, "tests"))
from py23 import check_output as py23_check_output, makedirs  # noqa: E402
_ALLOWED_NEEDED = ("libc.so", "libm.so", "libdl.so", "libpthread.so", "librt.so", "ld-linux", "ld64.so")


def read_version():
    hdr = os.path.join(ROOT, "include", "slabitz.h")
    with io.open(hdr, "r", encoding="utf-8") as f:
        txt = f.read()
    m = re.search(r'^#define\s+SBZ_VERSION_STRING\s+"([^"]+)"', txt, re.M)
    if not m:
        raise RuntimeError("SBZ_VERSION_STRING not found in %s" % hdr)
    c_ver = m.group(1)

    init_py = os.path.join(ROOT, "slabitz", "__init__.py")
    with io.open(init_py, "r", encoding="utf-8") as f:
        ptxt = f.read()
    pm = re.search(r'^__version__\s*=\s*"([^"]+)"', ptxt, re.M)
    if not pm:
        raise RuntimeError("__version__ not found in %s" % init_py)
    py_ver = pm.group(1)

    if c_ver != py_ver:
        raise RuntimeError(
            "version mismatch: include/slabitz.h (%s) != slabitz/__init__.py (%s)" % (c_ver, py_ver)
        )
    return py_ver


def read_header_kernel_id():
    gen = os.path.join(ROOT, "src", "sbz_kernels_gen.h")
    with io.open(gen, "r", encoding="utf-8") as f:
        txt = f.read()
    m = re.search(r'^#define\s+SBZ_KERNELS_ID\s+"([^"]+)"', txt, re.M)
    if not m:
        raise RuntimeError("SBZ_KERNELS_ID not found in %s" % gen)
    return m.group(1)


def check_lib(lib_path, arch):
    if not os.path.isfile(lib_path):
        raise RuntimeError("missing %s (run sbz build first)" % lib_path)
    dyn = py23_check_output(["readelf", "-d", "-W", lib_path], text=True)
    for line in dyn.splitlines():
        if re.search(r"\b(RPATH|RUNPATH)\b", line, re.I):
            raise RuntimeError("%s has RPATH/RUNPATH: %s" % (lib_path, line.strip()))
    needed = re.findall(r"NEEDED.*\[([^\]]+)\]", dyn)
    bad = [n for n in needed if not n.startswith(_ALLOWED_NEEDED)]
    if bad:
        raise RuntimeError("%s links unexpected libraries: %s" % (lib_path, bad))

    syms = py23_check_output(["readelf", "--dyn-syms", "-W", lib_path], text=True)
    vers = [tuple(int(x) for x in v.split(".")) for v in re.findall(r"GLIBC_(\d+(?:\.\d+)+)", syms)]
    floor = max(vers) if vers else (2, 17)
    floor = max(floor[:2], (2, 17))
    if floor > (2, 28):
        raise RuntimeError("%s requires GLIBC_%d.%d (> manylinux_2_28 floor)" % (lib_path, floor[0], floor[1]))
    return "manylinux_%d_%d_%s" % (floor[0], floor[1], arch)


def collect_fatbins(kdir, want_id):
    id_file = os.path.join(kdir, "sbz_kernels.id")
    if not os.path.isfile(id_file):
        raise RuntimeError("missing %s (run sbz build-sm35 && sbz build-fatbins)" % id_file)
    with io.open(id_file, "r", encoding="utf-8") as f:
        got_id = f.read().strip()
    if got_id != want_id:
        raise RuntimeError(
            "%s has kernel id %s, src/sbz_kernels_gen.h expects %s" % (id_file, got_id, want_id)
        )

    sys.path.insert(0, os.path.join(ROOT, "tools"))
    try:
        from build_all import KERNEL_MAP
    finally:
        sys.path.pop(0)

    files = [(id_file, "slabitz/kernels/sbz_kernels.id")]
    for _k, sub, cubin in KERNEL_MAP:
        stem = os.path.splitext(cubin)[0]
        rel = os.path.join(sub, stem + ".fatbin")
        src = os.path.join(kdir, rel)
        if not os.path.isfile(src):
            raise RuntimeError("missing fatbin %s" % src)
        files.append((src, os.path.join("slabitz", "kernels", rel).replace("\\", "/")))
    return files


def record_hash(data):
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return "sha256=" + b64


def write_entry(zf, arcname, data, mode=0o644):
    zi = zipfile.ZipInfo(arcname, date_time=(2026, 11, 29, 0, 0, 0))
    zi.compress_type = zipfile.ZIP_DEFLATED
    zi.external_attr = (0o100000 | mode) << 16
    zf.writestr(zi, data)
    return (arcname, record_hash(data), str(len(data)))


def build_metadata(ver, plat_tag):
    readme_path = os.path.join(ROOT, "README.md")
    with io.open(readme_path, "r", encoding="utf-8") as f:
        readme = f.read()
    # PyPI shows the text without the repository around it: relative links to absolute ones
    readme = re.sub(r"\]\((?!https?://|#|mailto:)([^)\s]+)\)",
                    r"](https://github.com/jonwright/slabitz/blob/main/\1)", readme)
    headers = [
        "Metadata-Version: 2.1",
        "Name: slabitz",
        "Version: " + ver,
        "Summary: GPU bitshuffle-ZSTD and bitshuffle-LZ4 decoder and encoder for HDF5 filter 32008",
        "Home-page: https://github.com/jonwright/slabitz",
        "Project-URL: Source, https://github.com/jonwright/slabitz",
        "Project-URL: Documentation, https://github.com/jonwright/slabitz/tree/main/docs",
        "Project-URL: Changelog, https://github.com/jonwright/slabitz/blob/main/CHANGELOG.md",
        "Keywords: HDF5,bitshuffle,LZ4,zstd,CUDA,GPU,compression",
        "Author: Jon Wright",
        "Author-email: wright@esrf.fr",
        "License: MIT",
        "Platform: " + plat_tag,
        "Classifier: Development Status :: 3 - Alpha",
        "Classifier: Intended Audience :: Science/Research",
        "Classifier: License :: OSI Approved :: MIT License",
        "Classifier: Operating System :: POSIX :: Linux",
        "Classifier: Programming Language :: Python :: 2.7",
        "Classifier: Programming Language :: Python :: 3",
        "Classifier: Topic :: Scientific/Engineering :: Physics",
        "Requires-Python: >=2.7",
        "Requires-Dist: numpy",
        "Description-Content-Type: text/markdown",
    ]
    return ("\n".join(headers) + "\n\n" + readme).encode("utf-8")


def build_wheel(out_dir, lib_path, arch, py_tag, plat_tag):
    ver = read_version()
    want_id = read_header_kernel_id()
    kdir = os.path.join(ROOT, "build", "kernels")

    derived_plat = check_lib(lib_path, arch)
    if not plat_tag:
        plat_tag = derived_plat
    fatbins = collect_fatbins(kdir, want_id)

    makedirs(out_dir)
    whl_name = "slabitz-%s-%s-none-%s.whl" % (ver, py_tag, plat_tag)
    whl_path = os.path.join(out_dir, whl_name)
    dist_info = "slabitz-%s.dist-info" % ver

    # every module but the ones only the tests use (a kernel launcher, a frame parser)
    py_files = sorted(fn for fn in os.listdir(os.path.join(ROOT, "slabitz"))
                      if fn.endswith(".py") and fn not in ("loader.py", "zstd_frame.py"))
    assert {"__init__.py", "_backend_drv.py", "_errors.py", "_lib.py", "cuda.py"} <= set(py_files)

    records = []
    with zipfile.ZipFile(whl_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in py_files:
            src = os.path.join(ROOT, "slabitz", fn)
            with open(src, "rb") as f:
                records.append(write_entry(zf, "slabitz/" + fn, f.read(), mode=0o644))

        with open(lib_path, "rb") as f:
            records.append(write_entry(zf, "slabitz/libslabitz.so", f.read(), mode=0o755))

        for src, arc in fatbins:
            with open(src, "rb") as f:
                records.append(write_entry(zf, arc, f.read(), mode=0o644))

        records.append(write_entry(zf, dist_info + "/METADATA", build_metadata(ver, plat_tag)))

        wheel_txt = (
            "Wheel-Version: 1.0\n"
            "Generator: slabitz tools/build_wheel.py\n"
            "Root-Is-Purelib: false\n"
            "Tag: %s-none-%s\n" % (py_tag, plat_tag)
        ).encode("utf-8")
        records.append(write_entry(zf, dist_info + "/WHEEL", wheel_txt))

        for lic_name in ("LICENSE", "THIRD_PARTY_NOTICES.md"):
            with open(os.path.join(ROOT, lic_name), "rb") as f:
                records.append(write_entry(zf, dist_info + "/licenses/" + lic_name, f.read()))

        # RECORD rows never need csv quoting (paths/hashes/sizes have no commas,
        # quotes or newlines), so write them out directly: byte-identical to
        # csv.writer(lineterminator="\n") but works on Python 2.7 too.
        rec_lines = [",".join(row) for row in records] + [dist_info + "/RECORD,,"]
        write_entry(zf, dist_info + "/RECORD",
                    ("\n".join(rec_lines) + "\n").encode("utf-8"))

    size_mb = os.path.getsize(whl_path) / (1024.0 * 1024.0)
    print("wrote %s (%.2f MB, %d fatbins, kernels id %s)" % (whl_path, size_mb, len(fatbins) - 1, want_id))
    return whl_path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "dist"))
    ap.add_argument("--lib", default=os.path.join(ROOT, "build", "libslabitz.so"))
    ap.add_argument("--arch", default="x86_64")
    ap.add_argument("--python-tag", default="py2.py3")
    ap.add_argument("--plat", default="")
    args = ap.parse_args()
    build_wheel(args.out_dir, args.lib, args.arch, args.python_tag, args.plat)


if __name__ == "__main__":
    main()
