"""Publish the latest matched model, kernel and upstream-control measurements."""

import csv
import json
import math
import statistics
from pathlib import Path
from shutil import copyfile

from plotly.offline import get_plotlyjs

from benchmarks.attention.config import LAB, SITE

TASKS = ("passage_retrieval_en", "niah_single_1", "niah_multikey_2")
TEXT = ("pg19", "wiki")


def load(name):
    return json.loads((LAB / name).read_text())


def summarize(report):
    cfg = report["config"]
    samples = report["samples"]
    tasks = [[s for s in samples if s["task"] == task] for task in TASKS]
    texts = {s["task"]: s["steps"] for s in samples if "steps" in s}
    scores = {}
    for index, key in enumerate(cfg["arms"]):

        def stat(item):
            return statistics.mean(
                step[item][index] for steps in texts.values() for step in steps
            )

        params = cfg["params"][key.removeprefix("ref")]
        row = dict(
            params=params,
            same=sum(
                s["output"][key] == s["output"]["FA2"] for group in tasks for s in group
            ),
            correct=[sum(s["scores"][key] for s in group) for group in tasks],
        )
        if texts:
            row.update(
                ppl={
                    k: math.exp(statistics.mean(z[0][index] for z in v))
                    for k, v in texts.items()
                },
                kl=stat(1),
                agree=100 * stat(2),
            )
        scores[key] = row
    return dict(
        scores=scores,
        counts=list(map(len, tasks)),
        steps=sum(map(len, texts.values())),
        cfg=cfg,
    )


def matched(quality, timing, gap=0, ppl=2, kl=0.01, agree=0):
    rows = quality["scores"]
    ref = rows["FA2"]

    def passes(key):
        x = rows[key]
        return (
            x["kl"] <= kl
            and x["agree"] >= agree
            and all(
                a + gap * n / 100 >= b
                for a, b, n in zip(x["correct"], ref["correct"], quality["counts"])
            )
            and all(x["ppl"][k] <= ref["ppl"][k] * (1 + ppl / 100) for k in TEXT)
        )

    winners = {}
    for method in ("FA2", "Quest", "SparQ", "Progressive"):
        choices = [
            (timing[key]["ms"], key)
            for key, x in rows.items()
            if key in timing and x["params"][0] == method and passes(key)
        ]
        if choices:
            winners[method] = min(choices)
    return winners


def csv_report(result):
    with (LAB / "model-comparison.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "path",
                "method",
                "parameter",
                "r",
                *TASKS,
                "answers_same_as_fa2",
                "pg19_ppl",
                "wikitext2_ppl",
                "mean_kl",
                "greedy_agreement_pct",
                "tpot_32k_ms",
                "tpot_16k_ms",
            ]
        )
        for key, row in result["quality"]["scores"].items():
            times = [
                result["timing"].get(n, {}).get("results", {}).get(key, {}).get("ms")
                for n in (32768, 16384)
            ]
            writer.writerow(
                [
                    key,
                    *row["params"],
                    *row["correct"],
                    row["same"],
                    *[row["ppl"].get(t) for t in TEXT],
                    row["kl"],
                    row["agree"],
                    *times,
                ]
            )


def install_template():
    template = Path(__file__).with_name("dashboard.html")
    if template.is_file():
        plotly = SITE / "plotly.min.js"
        if not plotly.is_file():
            plotly.write_text(get_plotlyjs(), encoding="utf-8")
        copyfile(template, SITE / "index.html")


def publish_screen():
    """Keep the one-query screen independent of archived model scores."""
    data = load("screen.json")
    # Design target at equal measured error, relative to this run's Quest curve.
    data["target_fraction"] = 0.8
    for row in data["rows"].values():
        row.pop("samples_us")
    SITE.mkdir(parents=True, exist_ok=True)
    tmp = SITE / "screen.tmp"
    tmp.write_text("renderScreen(" + json.dumps(data, allow_nan=False) + ");")
    tmp.replace(SITE / "screen.js")
    install_template()


def publish():
    if not (LAB / "budgets.json").exists():
        return
    b = load("budgets.json")
    for row in b["rows"].values():
        row.pop("samples_us")
    result = {"kernel": b, "timing": {}}
    if (LAB / "layout.json").exists():
        layout = load("layout.json")
        result["layout"] = layout["summary"]
    if (LAB / "model-quality.json").exists():
        result["quality"] = summarize(load("model-quality.json"))
    for n in (32768, 16384):
        if (LAB / f"decode-{n}.json").exists():
            run = load(f"decode-{n}.json")
            assert run["arms"] == result["quality"]["cfg"]["params"]
            for row in run["results"].values():
                row["means"] = [b["mean"] for b in row.pop("blocks")]
            result["timing"][n] = run
    SITE.mkdir(parents=True, exist_ok=True)
    js = (
        "renderStudy("
        + json.dumps(result, allow_nan=False, separators=(",", ":"))
        + ");"
    )
    tmp = SITE / "study.tmp"
    tmp.write_text(js)
    tmp.replace(SITE / "study.js")
    install_template()
    if len(result.get("quality", {}).get("scores", {})):
        q = result["quality"]
        csv_report(result)
        print("Counts", q["counts"], "tokens", q["steps"])
        for n, t in result["timing"].items():
            for ppl in (0.5, 1, 2, 5, 10000):
                print(n, ppl, matched(q, t["results"], 0, ppl))
            print(n, "identical top1", matched(q, t["results"], agree=100))
            print(n, "task score", matched(q, t["results"], ppl=10000, kl=99))


if __name__ == "__main__":
    publish()
