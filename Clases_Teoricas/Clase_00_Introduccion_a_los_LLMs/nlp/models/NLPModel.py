from abc import ABC, abstractmethod

class NLPModel(ABC):

    @property
    @abstractmethod
    def feature_matrix(self):
        pass