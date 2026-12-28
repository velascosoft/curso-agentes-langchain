import time

from fastapi import FastAPI
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from fastapi.responses import JSONResponse
from http import HTTPStatus
from typing import Callable, Any

class RateLimiter():
    
    _limiter: Limiter
    
    def __init__(self):
        self._limiter = Limiter(key_func=get_remote_address)

    async def rate_limit_handler(self, request, exc: RateLimitExceeded):
        wait = max(1, int(exc.limit.limit.reset_at - time.time()))
        
        return JSONResponse(
            status_code=HTTPStatus.TOO_MANY_REQUESTS,
            content={
                "success": False,
                "message": exc.detail,
                "error": HTTPStatus.TOO_MANY_REQUESTS.phrase
            },
            headers={"Retry-After": str(wait)},
        )
        
    def setup_app(self, app: FastAPI):
        app.state.limiter = self.limiter
        app.add_exception_handler(
            RateLimitExceeded,
            self.rate_limit_handler
        )
        
    def apply_limit(self, time: str, endpoint: Callable) -> Callable[..., Any]:
        limited_endpoint = self.limiter.limit(time)(endpoint)
        
        return limited_endpoint
        
    @property
    def limiter(self) -> Limiter:
        return self._limiter
        
rate_limiter = RateLimiter()