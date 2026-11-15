import torch
import torch.nn.functional as F

def softmax(values: torch.Tensor, temperature: float = 1.0, dim: int = -1) -> torch.Tensor:
    """Calcula softmax con temperatura y estabilidad numérica usando PyTorch."""
    if temperature <= 0:
        raise ValueError("temperature debe ser mayor que cero.")
    
    return F.softmax(values / temperature, dim=dim)