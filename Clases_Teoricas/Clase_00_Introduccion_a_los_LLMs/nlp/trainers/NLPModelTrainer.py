from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import logging

import numpy as np
import pandas as pd
import torch


class NLPModelTrainer(ABC):
    """Contrato base para los entrenadores de modelos de NLP.

    Las subclases deben implementar:

    - ``train_model``: bucle principal de entrenamiento. Recibe los parámetros
      comunes de entrenamiento y puede aceptar argumentos adicionales mediante
      ``**kwargs``.
    - ``_evaluate``: cálculo de la métrica/loss de validación para el modelo
      concreto.

    La clase base concentra la lógica independiente del modelo:

    - ``train_test_split``: división reproducible de datos.
    - ``_early_stop``: criterio de parada temprana basado en la pérdida de
      validación.
    - ``_validate_training_params``: validación de los parámetros comunes.
    - ``print_training_history``: impresión tabular y uniforme del historial.
    """

    def __init__(self, model):
        self.model = model
        self._logger = logging.getLogger(self.__class__.__name__)

    @staticmethod
    def train_test_split(
        data: Sequence,
        train_size: float = 0.9,
        seed: int = 42,
    ) -> tuple[list, list]:
        """Divide ``data`` en entrenamiento y validación de forma reproducible."""
        if not 0 < train_size < 1:
            raise ValueError("train_size debe estar entre 0 y 1.")

        n = len(data)

        if n < 2:
            raise ValueError("Se necesitan al menos dos documentos.")

        generator = np.random.default_rng(seed)
        indices = generator.permutation(n)

        split_idx = int(train_size * n)
        split_idx = max(1, min(split_idx, n - 1))

        train_docs = [data[i] for i in indices[:split_idx]]
        val_docs = [data[i] for i in indices[split_idx:]]

        return train_docs, val_docs

    def _early_stop(
        self,
        val_loss: float,
        best_val_loss: float,
        patience_counter: int,
        patience: int | None,
        min_delta: float = 0.0,
    ) -> tuple[bool, float, int]:
        """Actualiza el estado de early stopping.

        La lógica es independiente de la arquitectura del modelo: solo compara
        la pérdida de validación actual con la mejor observada hasta el momento.
        Se considera mejora si ``val_loss < best_val_loss - min_delta``.

        Devuelve ``(should_stop, best_val_loss, patience_counter)``.
        """
        if patience is not None and patience < 1:
            raise ValueError("patience debe ser mayor que cero.")

        if min_delta < 0:
            raise ValueError("min_delta no puede ser negativo.")

        if patience is None:
            return False, best_val_loss, patience_counter

        if val_loss < best_val_loss - min_delta:
            return False, val_loss, 0

        patience_counter += 1
        return patience_counter >= patience, best_val_loss, patience_counter

    @staticmethod
    def _validate_training_params(
        *,
        grad_clip: float = 1.0,
        max_steps: int = 1000,
        eval_interval: int = 100,
        eval_iters: int | None = None,
        log_interval: int = 100,
        early_stopping_patience: int | None = None,
        early_stopping_min_delta: float = 1e-4,
    ) -> None:
        """Valida los parámetros comunes del entrenamiento."""
        if max_steps < 1:
            raise ValueError("max_steps debe ser mayor que cero.")

        if eval_interval < 1:
            raise ValueError("eval_interval debe ser mayor que cero.")

        if eval_iters is not None and eval_iters < 1:
            raise ValueError("eval_iters debe ser mayor que cero.")

        if log_interval < 1:
            raise ValueError("log_interval debe ser mayor que cero.")

        if (
            early_stopping_patience is not None
            and early_stopping_patience < 1
        ):
            raise ValueError(
                "early_stopping_patience debe ser mayor que cero."
            )

        if early_stopping_min_delta < 0:
            raise ValueError(
                "early_stopping_min_delta no puede ser negativo."
            )

        if grad_clip <= 0:
            raise ValueError("grad_clip debe ser mayor que cero.")

    @staticmethod
    def estimate_training_budget(
        train_dataloader,
        max_steps: int,
        *,
        units_per_step: int | None = None,
        total_units: int | None = None,
        unit: str = "tokens",
    ) -> dict[str, Any]:
        """Estima cuántas unidades (tokens, pares, etc.) se procesarán.

        Si no se pasan ``units_per_step`` o ``total_units``, intenta inferirlos
        del ``DataLoader`` y su dataset:

        - ``units_per_step``: ``batch_size * seq_len`` (o ``max_len``) si el
          dataset expone ``seq_len`` o ``max_len``.
        - ``total_units``: suma de longitudes si el dataset expone
          ``sequences``; ``len(pair_indices) * max_len`` si expone
          ``pair_indices`` y ``max_len``; ``len(tokens)`` si expone
          ``tokens``; o el total de tokens BPE (con EOS por documento) si
          expone ``documents`` y ``tokenizer``.

        Se pueden sobrescribir con ``units_per_step`` y ``total_units`` para
        modelos cuyo paso no consume secuencias completas (por ejemplo,
        Word2Vec, que consume pares centro-contexto).

        Devuelve un diccionario con el presupuesto y la cobertura estimada
        respecto del total disponible. Si falta algún dato, el campo
        correspondiente queda en ``None``.
        """
        dataset = getattr(train_dataloader, "dataset", None)

        batch_size = getattr(train_dataloader, "batch_size", None)
        if batch_size is None and dataset is not None:
            batch_size = getattr(dataset, "batch_size", None)

        seq_len = None
        if dataset is not None:
            seq_len = getattr(dataset, "seq_len", None)
            if seq_len is None:
                seq_len = getattr(dataset, "max_len", None)

        if units_per_step is None and batch_size and seq_len:
            units_per_step = int(batch_size * seq_len)

        if total_units is None and dataset is not None:
            sequences = getattr(dataset, "sequences", None)
            if sequences is not None:
                total_units = int(sum(len(sequence) for sequence in sequences))
            else:
                pair_indices = getattr(dataset, "pair_indices", None)
                max_len = getattr(dataset, "max_len", None)
                if pair_indices is not None and max_len:
                    total_units = int(len(pair_indices) * max_len)
                else:
                    tokens = getattr(dataset, "tokens", None)
                    if tokens is not None:
                        total_units = int(len(tokens))
                    else:
                        documents = getattr(dataset, "documents", None)
                        tokenizer = getattr(dataset, "tokenizer", None)
                        if (
                            documents is not None
                            and tokenizer is not None
                            and hasattr(tokenizer, "encode")
                        ):
                            total_units = int(
                                sum(
                                    len(tokenizer.encode(document).ids) + 1
                                    for document in documents
                                )
                            )

        if units_per_step is not None:
            units_per_step = int(units_per_step)

        if total_units is not None:
            total_units = int(total_units)

        planned_units = (
            int(units_per_step * max_steps)
            if units_per_step is not None
            else None
        )

        epochs = None
        coverage_pct = None
        if planned_units is not None and total_units:
            epochs = planned_units / total_units
            coverage_pct = 100.0 * epochs

        return {
            "unit": unit,
            "batch_size": batch_size,
            "seq_len": seq_len,
            "units_per_step": units_per_step,
            "planned_units": planned_units,
            "total_units": total_units,
            "coverage_pct": coverage_pct,
            "epochs": epochs,
        }

    @staticmethod
    def print_training_budget(budget: Mapping[str, Any]) -> None:
        """Imprime el presupuesto estimado de entrenamiento."""
        unit = str(budget.get("unit", "tokens"))
        unit_label = unit.capitalize()
        units_per_step = budget.get("units_per_step")
        planned_units = budget.get("planned_units")
        total_units = budget.get("total_units")
        coverage_pct = budget.get("coverage_pct")
        epochs = budget.get("epochs")

        if units_per_step is not None and planned_units is not None:
            detail = ""
            batch_size = budget.get("batch_size")
            seq_len = budget.get("seq_len")
            if batch_size and seq_len:
                detail = f" (batch={batch_size} × seq_len={seq_len})"
            print(f"{unit_label} por paso (aprox.): {units_per_step:,}{detail}")
            print(f"{unit_label} estimados a procesar: {planned_units:,}")
        if total_units is not None:
            print(
                f"{unit_label} disponibles en el dataset (aprox.): "
                f"{total_units:,}"
            )
        if coverage_pct is not None and epochs is not None:
            print(
                f"Cobertura estimada: {coverage_pct:.2f}% "
                f"(~{epochs:.2f} épocas)"
            )

    @staticmethod
    def format_training_progress(step: int, budget: Mapping[str, Any]) -> str:
        """Devuelve un sufijo breve con el avance acumulado para los logs."""
        units_per_step = budget.get("units_per_step")
        if units_per_step is None:
            return ""

        unit = str(budget.get("unit", "tokens")).lower()
        short = "tok" if unit == "tokens" else unit
        seen = int(step) * int(units_per_step)
        total_units = budget.get("total_units")
        if total_units:
            pct = 100.0 * seen / int(total_units)
            return f" {short}={seen:,} ({pct:.1f}%)"
        return f" {short}={seen:,}"

    @abstractmethod
    def train_model(
        self,
        train_dataloader,
        val_dataloader,
        optimizer: torch.optim.Optimizer,
        criterion: torch.nn.Module,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
        grad_clip: float = 1.0,
        max_steps: int = 1000,
        eval_interval: int = 100,
        eval_iters: int | None = None,
        log_interval: int = 100,
        early_stopping_patience: int | None = None,
        early_stopping_min_delta: float = 1e-4,
        **kwargs: Any,
    ) -> tuple[list[float], list[float], list[dict[str, Any]]]:
        """Ejecuta el entrenamiento del modelo.

        Debe devolver ``(train_losses, val_losses, history)``.
        """
        raise NotImplementedError

    @abstractmethod
    def _evaluate(
        self,
        val_dataloader,
        criterion: torch.nn.Module,
        eval_iters: int | None = None,
        verbose: bool = True,
        **kwargs: Any,
    ) -> float:
        """Evalúa el modelo en validación y devuelve la pérdida media."""
        raise NotImplementedError

    @staticmethod
    def print_training_history(
        history: Sequence[Mapping[str, Any]] | pd.DataFrame,
        columns: Mapping[str, str] | None = None,
        formatters: Mapping[str, str | Callable] | None = None,
    ) -> None:
        """Imprime el historial de entrenamiento como tabla legible.

        Los nombres de columnas por defecto cubren las métricas comunes de los
        trainers del proyecto. Se pueden personalizar con ``columns`` (mapeo
        nombre_original -> título) y ``formatters`` (título -> formateador).
        Las columnas adicionales se muestran sin cambios.
        """
        if isinstance(history, pd.DataFrame):
            df = history.copy()
        else:
            df = pd.DataFrame(history)

        if df.empty:
            print("No hay métricas de entrenamiento.")
            return

        default_columns = {
            "step": "Step",
            "train_loss": "Train Loss",
            "val_loss": "Val Loss",
            "learning_rate": "Learning Rate",
            "elapsed_seconds": "Elapsed (s)",
            "step_seconds": "Step (s)",
            "batch_seconds": "Batch (s)",
            "forward_seconds": "Forward (s)",
            "backward_seconds": "Backward (s)",
            "optimizer_seconds": "Optimizer (s)",
            "evaluation_seconds": "Evaluation (s)",
        }

        if columns is not None:
            default_columns.update(columns)

        df = df.rename(columns=default_columns)

        default_formatters = {
            "Train Loss": "{:.5f}".format,
            "Val Loss": "{:.5f}".format,
            "Learning Rate": "{:.6e}".format,
            "Elapsed (s)": "{:.2f}".format,
            "Step (s)": "{:.4f}".format,
            "Batch (s)": "{:.4f}".format,
            "Forward (s)": "{:.6f}".format,
            "Backward (s)": "{:.6f}".format,
            "Optimizer (s)": "{:.6f}".format,
            "Evaluation (s)": "{:.4f}".format,
        }

        if formatters is not None:
            default_formatters.update(formatters)

        active_formatters = {
            column: formatter
            for column, formatter in default_formatters.items()
            if column in df.columns
        }

        print(df.to_string(index=False, formatters=active_formatters))
