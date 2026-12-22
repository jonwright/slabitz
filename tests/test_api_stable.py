"""The C functions of the first release keep their arguments: every prototype of the
v0.0.1 header (tests/data/slabitz_v0.0.1.h, as released) is in include/slabitz.h."""
from __future__ import absolute_import, division, print_function

import io
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))


def prototypes(path):
    """{function name: its prototype, comments and extra spaces removed}"""
    with io.open(path, encoding="ascii") as f:
        text = re.sub(r"/\*.*?\*/", " ", f.read(), flags=re.S)
    out = {}
    for p in re.findall(r"^SBZ_API\b[^;]*;", text, flags=re.M):
        p = re.sub(r"\s*([(),;*])\s*", r"\1", " ".join(p.split()))
        out[re.search(r"(\w+)\(", p).group(1)] = p
    return out


def structs(path):
    with io.open(path, encoding="ascii") as f:
        text = re.sub(r"/\*.*?\*/", " ", f.read(), flags=re.S)
    return {m.group(2): " ".join(m.group(1).split())
            for m in re.finditer(r"typedef struct \w+ \{(.*?)\} (\w+);", text, flags=re.S)}


def test_first_release_prototypes():
    old = os.path.join(HERE, "data", "slabitz_v0.0.1.h")
    new = os.path.join(os.path.dirname(HERE), "include", "slabitz.h")
    was, now = prototypes(old), prototypes(new)
    assert len(was) == 14, sorted(was)
    for name in sorted(was):
        assert now.get(name) == was[name], name
    was, now = structs(old), structs(new)
    assert len(was) == 2, sorted(was)
    for name in sorted(was):
        assert now.get(name) == was[name], name
