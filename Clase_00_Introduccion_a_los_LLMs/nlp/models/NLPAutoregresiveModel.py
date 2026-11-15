from .NLPModel import NLPModel
from abc import abstractmethod

class NLPAutoregresiveModel(NLPModel):

    @abstractmethod
    def generate_tokens(self):
        raise NotImplementedError("Not Implemented Method")