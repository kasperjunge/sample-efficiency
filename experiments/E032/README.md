# One-step transfer

See the [protocol](../../researchbook/experiments/E032.md) and [evidence](../../researchbook/evidence/EV037.md). Use revision `8b7dee91924365f7ef1b54f7807bfa116cd45861` for the original launch. Prepare the historical E005 prefix, training rows and tokenizer in `.runs/E005/`. The runner checks them against the config and baseline manifest. From the project root, a new run uses a fresh directory.

```sh
uv run --locked python experiments/E032/run.py --directory results/E032/rerun
```

With the original local trace restored, `researchbooks reproduce E032 --run` checks the paired mean with the standard library. The first attempt required a NumPy cache unavailable in the isolated environment. The second checked the same metric independently. For the full bootstrap, run `uv run --locked python reproductions/E032/verify.py` from the root with the original trace at `results/E032/run1/probes.jsonl`. This writes `result.json`. The two exploratory overlap filters use absolute gaps below 0.01 or signed gaps at most zero on both noncommon and common token cosine. Use a fresh NumPy generator seeded 3203 per subset and resample 10,000 paired means.
