import torch
from ..transforms import center_space
from typing import Any

def effective_rank_score(
    X: torch.Tensor, center: bool = True, eps: float = 1e-12
) -> tuple[float, Any]:
    """Calcula el rango efectivo basado en varianza de una matriz.

        Parámetros
        ----------
        X : torch.Tensor
            Matriz de forma (n_samples, n_features).
        center : bool, default=True
            Si es True, centra los embeddings restando el centroide antes del SVD.
        eps : float, default=1e-12
            Valor mínimo para evitar log(0) en el cálculo de entropía.

        Retorna
        -------
        float
            Rango efectivo del espacio vectorial (entre 1.0 y n_features).
        Any
            Arreglo de probabilidades
        """
    if X.ndim != 2:
        raise ValueError(
            f"Se esperaba un tensor 2D (n_samples, n_features), pero se recibió"
            f" {X.ndim}D."
        )

    if center:
        X = center_space(X)

    singular_values = torch.linalg.svdvals(X)
    eigenvalues = singular_values.square()

    total_variance = eigenvalues.sum()
    
    if total_variance <= eps:
        return 0.0

    probabilities = eigenvalues / total_variance
    entropy = -(probabilities * probabilities.clamp_min(eps).log()).sum()

    effective_rank = torch.exp(entropy).item()

    return (effective_rank, probabilities)
