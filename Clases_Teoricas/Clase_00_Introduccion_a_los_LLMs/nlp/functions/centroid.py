import torch

def centroid(X: torch.Tensor, dim: int=0, keepdim: bool=False) -> torch.Tensor:
    
    if not isinstance(X, torch.Tensor):
        raise TypeError(f"Se esperaba torch.Tensor, pero se recibieron: {type(X).__name__}")

    return X.mean(dim, keepdim=keepdim)
    