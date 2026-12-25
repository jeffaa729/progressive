"""Summarize event medians and the separate Nsight Systems node trace.

Run python -m GMM.benchmarks.down_breakdown path/to/trace.sqlite after
nsys profile --trace=cuda --sample=none --cpuctxsw=none --cuda-graph-trace=node
--capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite
python -m GMM.benchmarks.profile_down. Match each trace to its launch log.
"""

import csv
import sqlite3
import sys
from collections import defaultdict
from statistics import median

from . import RESULTS


def events():
    data = defaultdict(list)
    with (RESULTS / "down_profile.csv").open() as f:
        for row in csv.DictReader(f):
            data[row["method"]].append(float(row["us"]))
    for name, values in data.items():
        yield "events", name, median(values), len(values)
    # Telescoping differences of medians. Prefixes include the actual online selector.
    for name, x, y in [
        ("gap", "bucket", "teal"),
        ("selection_marginal", "bucket", "preselected"),
        ("preselected_tail", "preselected", "columns"),
        ("residual_vs_teal", "columns", "teal"),
        ("merge_marginal", "select_merge", "select_columns"),
        ("cast_marginal", "bucket", "select_merge"),
        ("index_only", "packed_id", "packed_direct"),
        ("reordering", "columns", "columns_sorted"),
        ("equal_mask_gap", "bucket", "teal_matched"),
    ]:
        a, b = data[x], data[y]
        yield "difference", name, median(a) - median(b), len(a)
        yield "paired", name, median(i - j for i, j in zip(a, b, strict=True)), len(a)


def trace(path):
    # Each graph replay follows a 96 MiB cache eviction. It partitions the GPU
    # timeline into calls independently of node IDs or CPU launch timestamps.
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        seq = db.execute("""
        SELECT start,end,CASE WHEN bytes=4096 THEN 'clear' ELSE 'flush' END
            FROM CUPTI_ACTIVITY_KIND_MEMSET WHERE bytes IN (4096,100663296)
        UNION ALL
        SELECT k.start,k.end,s.value FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.shortName=s.id ORDER BY 1
        """).fetchall()
    groups = []
    for start, end, kind in seq:
        if kind == "flush":
            groups.append([])
        else:
            groups[-1].append((start, end, kind))
    points = defaultdict(list)
    with (RESULTS / "down_trace.csv").open() as f:
        for row, stages in zip(csv.DictReader(f), groups, strict=True):
            tag = row["method"]
            expected = ["_columns"]
            if tag in ("bucket", "preselected"):
                expected += ["_merge", "vectorized_elementwise_kernel"]
                if tag == "bucket":
                    expected.insert(0, "bucket_order")
            if tag.startswith("teal"):
                expected = ["clear", "splitk_sparse_gemv_kernel"]
            assert [k for _, _, k in stages] == expected, (tag, stages)
            for start, end, kind in stages:
                points[tag, kind].append((end - start) / 1000)
            points[tag, "span"].append((stages[-1][1] - stages[0][0]) / 1000)
    for (tag, kind), values in points.items():
        yield "nsys", tag + "/" + kind, median(values), len(values)


def main(path):
    rows = [*events(), *trace(path)]
    with (RESULTS / "down_breakdown.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["measurement", "item", "us", "repeats"])
        for source, name, duration, count in rows:
            writer.writerow([source, name, round(duration, 4), count])
            if source == "difference" or source == "nsys":
                print(source, name, round(duration, 3))


if __name__ == "__main__":
    main(sys.argv[1])
