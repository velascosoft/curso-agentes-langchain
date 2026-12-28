import numpy as np

from abc import ABC, abstractmethod
from nlp import TokenMapper
from nlp.models import NLPModel

class NLPModelQuery(ABC):

    def __init__(self, model: NLPModel, token_mapper: TokenMapper):
        self.model = model
        self.mapper = token_mapper

    @abstractmethod
    def get_word_vector(self, token: str | int | np.integer) -> np.ndarray:
        raise NotImplementedError("Not Implemented Method")

    @abstractmethod
    def search_similar(self, top_n: int=3, **kwargs) -> list[tuple[int, float]]:
        raise NotImplementedError("Not Implemented Method")