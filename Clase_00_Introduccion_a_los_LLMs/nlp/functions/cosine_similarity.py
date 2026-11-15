import torch

from .dot_prod import dot_prod
from .magnitude import magnitude

def cosine_similarity(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
      if not isinstance(X, torch.Tensor) or not isinstance(Y, torch.Tensor):
            raise TypeError(f"Se esperaba torch.Tensor, pero se recibieron: {type(X).__name__} y {type(y).__name__}")

      dot = dot_prod(X, Y)

      norm_x = magnitude(X)
      norm_y = magnitude(Y)

      eps = 1e-8
      return dot / (norm_x * norm_y + eps)