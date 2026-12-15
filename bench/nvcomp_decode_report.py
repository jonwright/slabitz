#!/usr/bin/env python3
"""Per NVTX range ("tool|case|codec|rep") from an nsys sqlite: kernel sum, GPU span, kernel count.

  nsys export --type sqlite -o out.sqlite out.nsys-rep
  python3 bench/nvcomp_decode_report.py out.sqlite RAW_BYTES_JSON
Reps 0 and 1 are warm-up and skipped. Kernels are assigned to a range by start time.
"""
from __future__ import print_function, division
import os, sqlite3, sys, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
from py23 import median  # noqa: E402

db = sqlite3.connect(sys.argv[1])
rng = db.execute("select text,start,end from NVTX_EVENTS where text is not null and end is not null").fetchall()
kern = db.execute("select start,end from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
names = {}
import bisect
ks = [k[0] for k in kern]
agg = collections.defaultdict(list)
for text, s, e in rng:
    p = text.split("|")
    if len(p) != 4 or int(p[3]) < 2:
        continue
    i = bisect.bisect_left(ks, s)
    sel = []
    while i < len(kern) and kern[i][0] <= e:
        sel.append(kern[i]); i += 1
    if not sel:
        continue
    ksum = sum(b - a for a, b in sel)
    span = max(b for a, b in sel) - min(a for a, b in sel)
    agg[(p[0], p[1], p[2])].append((ksum, span, len(sel), e - s))
print("tool|case|codec|kernel_sum_us|gpu_span_us|nkernels|nvtx_wall_us")
for k in sorted(agg, key=lambda k: (k[1], k[2], k[0])):
    v = agg[k]
    m = lambda j: median(x[j] for x in v)
    print("%s|%s|%s|%.1f|%.1f|%d|%.1f" % (k[0], k[1], k[2], m(0) / 1e3, m(1) / 1e3, m(2), m(3) / 1e3))
