import torch

def dot_prod(X: torch.Tensor, Y: torch.Tensor):
    if not isinstance(X, torch.Tensor) or not isinstance(Y, torch.Tensor):
        raise TypeError(f"Se esperaba torch.Tensor, pero se recibieron: {type(X).__name__} y {type(Y).__name__}")
    
    if X.shape != Y.shape:
        raise ValueError(f"Los tensores deben tener la misma forma. Recibidos: {X.shape} y {Y.shape}")

    return (X * Y).sum(dim=-1)