"""Native and historical MLX checkpoint readers."""

import numpy as np
import torch

from .data import DATA, RESULTS, sha


@torch.no_grad()
def load_weights(model, path):
    if path.suffix == ".pt":
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return
    from safetensors import safe_open

    params = list(model.parameters())
    if path.suffix == ".npy":
        flat = np.load(path)
        assert flat.size == sum(p.numel() for p in params)
        i = 0
        for p in params:
            p.copy_(torch.from_numpy(flat[i : i + p.numel()]).view_as(p))
            i += p.numel()
    else:
        with safe_open(str(path), framework="pt", device="cpu") as src:
            if (len(src.keys()) == 51) != (model.gate is not None):
                raise ValueError("checkpoint architecture mismatch")
            for i, p in enumerate(params):
                w = src.get_tensor(str(i))
                if i == 50:
                    w = w.unsqueeze(0)
                assert p.shape == w.shape, (i, p.shape, w.shape)
                p.copy_(w)


def load_prefix(model, opt):
    from safetensors import safe_open

    path = DATA / "prefix.safetensors"
    assert (
        sha(path) == (RESULTS / "E005-fork.log").read_text().splitlines()[0].split()[1]
    )
    load_weights(model, path)
    with safe_open(str(path), framework="pt", device="cpu") as src:
        assert int(src.metadata()["step"]) == 2601
        for i, p in enumerate(model.parameters()):
            opt.state[p] = {
                "step": torch.tensor(2601.0),
                "exp_avg": src.get_tensor(str(50 + i)).to(p.device).clone(),
                "exp_avg_sq": src.get_tensor(str(100 + i)).to(p.device).clone(),
            }
