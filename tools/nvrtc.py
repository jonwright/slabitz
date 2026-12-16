#!/usr/bin/env python3
"""NVRTC compilation helper: compile CUDA source in-process to a cubin or PTX.

The Nvrtc class was moved here from tools/build_cuda_fatbin.py (T31): the kernel
builders need it, but nothing needs the fatbin path itself.  It wraps libnvrtc
so that a caller can compile a source string to a cubin for one arch (or to PTX,
then through ptxas), with an in-process build and no host compiler.

Usage:
    from nvrtc import Nvrtc
    nv = Nvrtc("/path/to/libnvrtc.so")
    cubin, names = nv.compile(src, ["entry1", "entry2"], "sm_89")
"""
from __future__ import print_function, division

import ctypes
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
from py23 import temp_dir  # noqa: E402

OPTIONS = ["--std=c++17", "-ftz=true"]
PTX_DEFAULT = "90"
ARCH_DEFAULT = "50,52,60,61,70,75,80,86,89,90"


class Nvrtc(object):
    def __init__(self, path):
        self.lib = ctypes.CDLL(path)
        self.ptxas = os.path.join(os.path.dirname(os.path.abspath(path)), "..", "bin", "ptxas")
        ma, mi = ctypes.c_int(), ctypes.c_int()
        self.lib.nvrtcVersion(ctypes.byref(ma), ctypes.byref(mi))
        self.version = (ma.value, mi.value)
        self.options = OPTIONS if ma.value >= 11 else ["--std=c++11", "-ftz=true"]

    def check(self, rc, prog=None):
        if rc:
            self.lib.nvrtcGetErrorString.restype = ctypes.c_char_p
            msg = self.lib.nvrtcGetErrorString(rc).decode()
            if prog is not None:
                n = ctypes.c_size_t()
                self.lib.nvrtcGetProgramLogSize(prog, ctypes.byref(n))
                log = ctypes.create_string_buffer(n.value)
                self.lib.nvrtcGetProgramLog(prog, log)
                msg += "\n" + log.value.decode()
            raise SystemExit("NVRTC: " + msg)

    def compile(self, src, names, arch):
        """(cubin bytes for sm_<arch> | PTX for compute_<arch>, {name: lowered})"""
        if arch.startswith("sm_") and not hasattr(self.lib, "nvrtcGetCUBIN"):
            ptx, lowered = self.compile(src, names, "compute_" + arch[3:])
            with temp_dir() as tmp:
                p, c = os.path.join(tmp, "k.ptx"), os.path.join(tmp, "k.cubin")
                with open(p, "wb") as fh:
                    fh.write(ptx.rstrip(b"\0"))
                subprocess.check_call([self.ptxas, "-arch=" + arch, p, "-o", c])
                return open(c, "rb").read(), lowered
        L, prog = self.lib, ctypes.c_void_p()
        self.check(L.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"slabitz.cu", 0, None, None))
        for n in names:
            self.check(L.nvrtcAddNameExpression(prog, n.encode()))
        opts = [o.encode() for o in self.options + ["-arch=%s" % arch]]
        self.check(L.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts)), prog)
        lowered = {}
        for n in names:
            p = ctypes.c_char_p()
            self.check(L.nvrtcGetLoweredName(prog, n.encode(), ctypes.byref(p)))
            lowered[n] = p.value.decode()
        kind = "CUBIN" if arch.startswith("sm_") else "PTX"
        size = ctypes.c_size_t()
        self.check(getattr(L, "nvrtcGet%sSize" % kind)(prog, ctypes.byref(size)))
        buf = ctypes.create_string_buffer(size.value)
        self.check(getattr(L, "nvrtcGet%s" % kind)(prog, buf))
        L.nvrtcDestroyProgram(ctypes.byref(prog))
        return buf.raw, lowered
