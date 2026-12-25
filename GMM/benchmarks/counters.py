"""Summarize the raw Nsight Compute export of the traffic benchmark."""

import csv

from . import RESULTS


def run():
    with (RESULTS / "ncu.csv").open() as f:
        reader = csv.DictReader(line for line in f if line.startswith('"'))
        rows = [row for row in reader if row["ID"]]
    assert len(rows) == 30
    with (RESULTS / "traffic.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "bits",
                "load_pct",
                "weight_bytes",
                "select_read",
                "stream_read",
                "merge_read",
                "total_read",
                "total_write",
                "reduction_pct",
            ]
        )
        for idx, bits in enumerate((16, 4)):
            groups = [rows[j : j + 3] for j in range(15 * idx, 15 * idx + 15, 3)]
            full = sum(int(r["dram__bytes_read.sum"]) for r in groups[-1])
            for pct, group in zip((25, 50, 60, 80, 100), groups):
                assert "bucket_order" in group[0]["Kernel Name"]
                assert [r["Kernel Name"] for r in group[1:]] == ["_columns", "_merge"]
                read = [int(r["dram__bytes_read.sum"]) for r in group]
                writes = sum(int(r["dram__bytes_write.sum"]) for r in group)
                weight = (6144 * pct // 100) * (4096 if bits == 16 else 1088)
                out.writerow(
                    [
                        bits,
                        pct,
                        weight,
                        *read,
                        sum(read),
                        writes,
                        100 * (1 - sum(read) / full),
                    ]
                )
