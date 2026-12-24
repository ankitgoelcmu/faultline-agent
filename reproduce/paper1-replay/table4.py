"""Recompute Table 4 from public outcome facts, using only the standard library."""
import argparse
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import tarfile

ARCHIVE = "24449105119a32ef243229179fd0f5182ebc3883c79bd65cd35a9e746715dd8d"
MODELS = {"sonnet":"claude-sonnet-5-5", "haiku":"claude-haiku-5-5",
          "gemma4-26b":"gemma4:26b", "qwen3-coder-next-latest":"qwen3-coder-next:latest"}
ARMS = ("retry", "safe_retry")
TASKS = [f"task-{i:02}" for i in range(1, 31)]
GRID = set(itertools.product(TASKS, range(1, 6)))
FIELDS = "model task trial condition passed".split()


def extract(path):
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE:
            raise ValueError("unexpected v1 archive digest")
    with tarfile.open(path) as tar:
        for suffix, model in MODELS.items():
            prefix = "results/main-realistic-"+suffix+"/"
            settings = json.load(tar.extractfile(prefix+"run.json"))
            expected = dict(model=model, fault_model="bursty", trials=5, tasks=TASKS,
                            burst_len=4, lost_share=0.5, stale_rate=0.1, grader=2)
            if any(settings[k] != v for k,v in expected.items()) or 0.2 not in settings["fault_rates"]:
                raise ValueError(prefix+"settings")
            with io.TextIOWrapper(tar.extractfile(prefix+"episodes.csv")) as f:
                for r in csv.DictReader(f):
                    if r["condition"] in ARMS and float(r["fault_rate"]) == 0.2:
                        if r["agent"].removeprefix("ollama:") != model:
                            raise ValueError("agent")
                        yield dict(model=model, **{k:r[k] for k in FIELDS[1:]})


def compute(rows):
    cells = {(m,c):{} for m in MODELS.values() for c in ARMS}
    for r in rows:
        cell = cells[r["model"], r["condition"]]
        key = (r["task"], int(r["trial"]))
        if key in cell or key not in GRID or r["passed"] not in ("0","1"):
            raise ValueError("invalid or duplicate observation")
        cell[key] = int(r["passed"])
    results = {}
    for m in MODELS.values():
        a,b = (cells[m,c] for c in ARMS)
        paired = a.keys() & b.keys()
        result = dict(gains=sum(b[k]>a[k] for k in paired), losses=sum(b[k]<a[k] for k in paired), pairs=len(paired), missing_rows=300-len(a)-len(b),
                      difference_pp=round(100*sum(b[k]-a[k] for k in paired)/150, 3)
                      if len(paired) == 150 else None)
        for c in ARMS:
            values = cells[m,c]
            result[c] = dict(passed=sum(values.values()), n=len(values),
                             missing=sorted(GRID-values.keys()))
        results[m] = result
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--csv", type=Path, default=Path(__file__).with_name("data")/"outcomes.csv")
    opts = parser.parse_args()
    if opts.archive:
        rows = list(extract(opts.archive))
        with opts.csv.open("x", newline="") as f:
            writer = csv.DictWriter(f, FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with opts.csv.open(newline="") as f:
        report = compute(csv.DictReader(f))
    print(json.dumps(report, indent=2))
    if any(r["missing_rows"] for r in report.values()):
        raise SystemExit("incomplete grid")
