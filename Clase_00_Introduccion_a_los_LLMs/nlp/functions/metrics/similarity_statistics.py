import torch
import torch.nn.functional as F

from ..similarity import similarity

def similarity_statistics(X: torch.Tensor):

    normalized = F.normalize(X, p=2, dim=1)
    n = min(2000, normalized.shape[0])

    indices = torch.randperm(
        normalized.shape[0],
        device=normalized.device
    )[:n]

    sample = normalized[indices]

    similarities = similarity(sample, sample.T)

    mask = ~torch.eye(
        n,
        dtype=torch.bool,
        device=similarities.device
    )

    values = similarities[mask]
    percentiles = {
        f"p{int(q * 100)}": torch.quantile(values.float(), q).item()
        for q in [0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99]
    }

    return {
        "mean": values.mean().item(),
        "std": values.std().item(),
        "min": values.min().item(),
        "max": values.max().item(),
        "percentiles": percentiles
    }