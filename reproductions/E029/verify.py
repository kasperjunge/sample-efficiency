"""Recompute the weaker of the two paired improvements reported in F032."""

import json
import math
import tomllib
from pathlib import Path


def contrasts(endpoints, protocol):
    if set(endpoints) != {str(seed) for seed in protocol["seeds"]}:
        raise ValueError("Expected exactly the protocol seeds")
    gains = {}
    for seed, pair in endpoints.items():
        fixed, joint = pair["fixed"], pair["joint"]
        if not all(math.isfinite(x) and x > 0 for x in (fixed, joint)):
            raise ValueError(f"Invalid BPB for seed {seed}")
        gains[seed] = fixed - joint
    return gains


if __name__ == "__main__":
    protocol = tomllib.loads(Path("experiments/E029/config.toml").read_text())
    scores = json.loads(Path(__file__).with_name("endpoints.json").read_text())
    gains = contrasts(scores, protocol)
    minimum = min(gains.values())
    if minimum <= protocol["minimum_gain_bpb"]:
        raise ValueError("The paired benefit did not clear the threshold on both seeds")
    Path("result.json").write_text(
        json.dumps(
            {
                "minimum_gain_bpb": minimum,
                "gain_by_seed": gains,
            },
            allow_nan=False,
        )
    )
