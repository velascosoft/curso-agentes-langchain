import torch

def magnitude(X: torch.Tensor, p: float | str | None=2, dim=-1):
    
    if not isinstance(X, torch.Tensor):
        raise TypeError(f"Se esperaba torch.Tensor, pero se recibieron: {type(X).__name__}")

    return X.norm(p, dim)