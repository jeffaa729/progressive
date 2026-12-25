"""LongBench and RULER input readers and task-level scoring."""

import json
import re
import zipfile


def questions(data, count):
    prompts = json.loads((data / "prompt.json").read_text())
    task = "passage_retrieval_en"
    with zipfile.ZipFile(data / "long.zip") as archive:
        for i, line in enumerate(
            archive.read("data/" + task + ".jsonl").splitlines()[:count]
        ):
            row = json.loads(line)
            yield task, i, prompts[task].format(**row), row["answers"]
    for task in ("niah_single_1", "niah_multikey_2"):
        for i, line in enumerate(
            (data / task / "validation.jsonl").read_text().splitlines()[:count]
        ):
            row = json.loads(line)
            yield task, i, row["input"] + row["answer_prefix"], row["outputs"]


def score(task, text, answer):
    if task == "passage_retrieval_en":
        nums = re.findall(r"\d+", text)
        return nums.count(answer.split()[-1]) / max(1, len(nums))
    return float(answer.lower() in text.lower())


def decode_answers(tok, names, sequences):
    """Score only the first answer line before the chat terminator."""
    return {
        name: tok.decode(seq, skip_special_tokens=False)
        .split("<|im_end|>")[0]
        .split("<|endoftext|>")[0]
        .strip()
        .split("\n")[0]
        for name, seq in zip(names, sequences)
    }
