"""Find the first recorded validation score at or below a chosen threshold."""

import argparse
import csv
import math
from pathlib import Path


def summarize(threshold):
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError("Choose a positive, finite threshold.")
    previous = None
    with Path(__file__).with_name("baseline.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            score = float(row["validation_bpb"])
            size = int(row["scored_content_bytes"])
            point = f"step {row['step']} | {size:,} bytes | {score:.6f} BPB"
            if score <= threshold:
                lines = [f"Previous observation: {previous}"] if previous else []
                lines.append(f"First at or below {threshold}: {point}")
                lines.append(f"Half budget: {size // 2:,} scored training bytes")
                return "\n".join(lines)
            previous = point
    return f"No recorded score at or below {threshold} BPB."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("threshold", type=float, nargs="?", default=1.25, help="BPB (default 1.25)")
    args = parser.parse_args()
    try:
        print(summarize(args.threshold))
    except ValueError as error:
        parser.error(str(error))
