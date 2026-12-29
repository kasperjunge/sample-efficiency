import json
from pathlib import Path
from statistics import fmean


def read():
    data = list(
        map(json.loads, Path("results/E037/run1/probes.jsonl").read_text().splitlines())
    )
    if [r["article"] for r in data] != [False] * 128 + [True] * 128 or len(
        {a for r in data for a in r["articles"]}
    ) != 768:
        raise ValueError("sample")
    if sum(u["self"] > 0 for r in data for u in r["updates"]) < 0.95 * 512:
        raise ValueError("self")
    return data


def metrics(r):
    n = len(r["focus"])
    a, b = r["updates"]
    x, y = [
        [v - z for v, z in zip(r["before"], u["after"], strict=True)] for u in (a, b)
    ]
    f, g, h, k = map(fmean, (x[:n], y[:n], x[n:], y[n:]))
    return [f - g - (h - k), f - g, h - k, f, g, h, k, a["all"] - b["all"]]


if __name__ == "__main__":
    Path("result.json").write_text(
        json.dumps(
            {"interaction": fmean(metrics(r)[0] for r in read())}, allow_nan=False
        )
    )
