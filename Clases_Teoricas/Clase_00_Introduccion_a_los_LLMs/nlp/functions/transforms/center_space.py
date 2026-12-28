import torch

from ..centroid import centroid as compute_centroid

def center_space(X: torch.Tensor, centroid=None, dim=0, in_place: bool=False):

    if not isinstance(X, torch.Tensor):
        raise TypeError(f"Se esperaba torch.Tensor, pero se recibieron: {type(X).__name__}")

    if centroid is None:
        centroid = compute_centroid(X, dim=dim, keepdim=True)

    if in_place:
        return X.sub_(centroid)

    return X - centroid