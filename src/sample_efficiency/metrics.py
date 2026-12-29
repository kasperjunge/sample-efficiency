"""Token negative log likelihood and copying mixture."""


def losses(logits, labels):
    return logits.logsumexp(-1) - logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1)


def mixture(nll, gate, q):
    return -((1 - gate) * (-nll).exp() + gate * q).clamp_min(1e-30).log()
