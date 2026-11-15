import torch

def similarity(X: torch.Tensor, Y: torch.Tensor):
    
    if not isinstance(X, torch.Tensor) or not isinstance(Y, torch.Tensor):
        raise TypeError(f"Se esperaba torch.Tensor, pero se recibieron: {type(X).__name__} y {type(Y).__name__}")

    return X @ Y