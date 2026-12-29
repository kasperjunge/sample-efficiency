import numpy as np
from verify import metrics, read

data = read()
m = np.array(list(map(metrics, data))) * 1e6
rng = np.random.default_rng(3702)
x, y = [p[rng.integers(128, size=(10000, 128))].mean(1) for p in (m[:128], m[128:])]
for a, b in [(m, (x + y) / 2), (m[:128], x), (m[128:], y)]:
    print(
        np.round(
            np.stack(
                [a.mean(0), *np.percentile(b, [2.5, 97.5], axis=0), (a > 0).sum(0)]
            ).T,
            2,
        )
    )
print(
    "bytes, self, focus, other",
    sum(r["bytes"] for r in data),
    sum(u["self"] > 0 for r in data for u in r["updates"]),
    *[sum(len(r[k]) for r in data) for k in ("focus", "other")],
)
