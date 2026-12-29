"""Summarize paired results after both experiments finish."""

import json
from pathlib import Path
from statistics import mean


def read(name, seeds, arms):
    records = {seed: {} for seed in seeds}
    for line in Path(f"results/{name}.jsonl").read_text().splitlines():
        row = json.loads(line)
        if "validation" not in row:
            continue
        pair = records[row["seed"]]
        assert row["arm"] not in pair
        pair[row["arm"]] = row
    for pair in records.values():
        assert set(pair) == set(arms)
        assert len({x["train_bytes"] for x in pair.values() if "train_bytes" in x}) == 1
        assert len({x.get("checkpoint") for x in pair.values()}) == 1
    return records


def summarize(records):
    rows = []
    for seed, arms in records.items():

        def fresh(key, arms=arms):
            return mean(
                row[key] for name, row in arms.items() if name in ("fresh", "replica")
            )

        r = arms["replay"]
        row = {
            "seed": seed,
            "replay": r["validation"],
            "fresh": fresh("validation"),
            "gap": r["validation"] - fresh("validation"),
            "familiar_gap": r["familiar"] - fresh("familiar"),
        }
        if "base" in arms:
            base = arms["base"]["validation"]
            row.update(
                base=base,
                rare_gap=r["rare"] - fresh("rare"),
                common_gap=r["common"] - fresh("common"),
                rare_share=r["rare_share"],
                noise=abs(arms["fresh"]["validation"] - arms["replica"]["validation"]),
                retained=(base - r["validation"]) / (base - fresh("validation")),
            )
        rows.append(row)
    averages = {k: mean(r[k] for r in rows) for k in rows[0] if k != "seed"}
    return {"pairs": rows, "means": averages}


if __name__ == "__main__":
    pilot = read("E001", [11, 22, 33, 44], ["replay", "fresh"])
    main = read("E002", range(101, 107), ["base", "replay", "fresh", "replica"])
    print(json.dumps({"E001": summarize(pilot), "E002": summarize(main)}, indent=2))
