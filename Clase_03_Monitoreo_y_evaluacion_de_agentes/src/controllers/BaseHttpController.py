from fastapi import APIRouter
from abc import abstractmethod
from abc import ABC

class BaseHttpController(ABC):
    _router: APIRouter

    def __init__(self):
        self._router = APIRouter()
        self.register_routes()

    @abstractmethod
    def register_routes(self):
        raise NotImplementedError
    
    @property
    def router(self) -> APIRouter:
        return self._router