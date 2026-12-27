import uvicorn

from fastapi import FastAPI
from controllers.chat import chat_router
from controllers.health import health_router
from middlewares.ratelimit import rate_limiter
from config import settings

app = FastAPI(
    title=settings.app_name, 
    version=settings.app_version,
)

rate_limiter.setup_app(app)

app.include_router(health_router, prefix="/health", tags=["Health"])
app.include_router(chat_router, prefix="/chat", tags=["Chat", "AI", "Agent"])

@app.get("")
async def root():
    return {
        "message": "LR Tourist Agent API is running"
    }


if __name__ == "__main__":
    uvicorn.run(
        app=app, 
        host=settings.host,
        port=settings.port
    )