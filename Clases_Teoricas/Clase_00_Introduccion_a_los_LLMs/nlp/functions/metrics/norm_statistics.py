import torch

from ..magnitude import magnitude

def norm_statistics(X: torch.Tensor):
    norms = magnitude(X, p=2, dim=1)

    return {
        "mean": norms.mean().item(),
        "std": norms.std().item(),
        "min": norms.min().item(),
        "max": norms.max().item(),
    }