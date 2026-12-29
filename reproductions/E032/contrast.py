"""Independent check of the primary point estimate using only Python."""
import json
from pathlib import Path
from statistics import fmean

trace = Path("results/E032/run1/probes.jsonl")
effects = []
for line in trace.read_text().splitlines():
    record = json.loads(line)
    before, after = record["before"], record["after"]
    effects.append((before[2] - after[2]) - (before[3] - after[3]))
if len(effects) != 192:
    raise ValueError("Incomplete anchor set")
Path("result.json").write_text(json.dumps({"structure_minus_control": fmean(effects)}))
