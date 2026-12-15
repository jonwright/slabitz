#!/usr/bin/env python3
"""T20 tables: python3 bench/t20_tables.py DIR PREFIX METRIC TAG:label,TAG:label,... (first = base).
Median over rounds of per-round median, spread = max-min; speed-up = base time / time."""
from __future__ import print_function, division
import glob, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
from py23 import median  # noqa: E402
d, prefix, metric, tl = sys.argv[1:5]
tags = [t.split(":") for t in tl.split(",")]
def vals(tag, n):
    out = []
    for p in sorted(glob.glob("%s/%s%s-r*.json" % (d, prefix, tag))):
        c = json.load(open(p))["cells"].get(n)
        if c and c.get("status") == "ok":
            out.append(c["wall_ms"] * 1000 if metric == "wall" else c["kernels_us"]["ExecuteSequences"])
    return out
names = list(json.load(open(glob.glob("%s/%s%s-r1.json" % (d, prefix, tags[0][0]))[0]))["cells"])
print("| cell (%s, us per call) | %s |" % (metric, " | ".join("%s (speed-up)" % l if i else l for i, (_, l) in enumerate(tags))))
print("|---|" + "---:|" * len(tags))
for n in names:
    row, b = [], None
    for i, (t, _) in enumerate(tags):
        v = vals(t, n)
        if not v: row.append("-"); continue
        m, sp = median(v), max(v) - min(v)
        if i == 0: b = m; row.append("%.1f +- %.1f" % (m, sp))
        else: row.append("%.1f +- %.1f (%.2fx)" % (m, sp, b / m))
    print("| %s | %s |" % (n, " | ".join(row)))
