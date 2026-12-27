from pathlib import Path

import uvicorn

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from controllers.chat import chat_router
from controllers.health import health_router
from middlewares.ratelimit import rate_limiter
from config import settings

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title=settings.app_name, 
    version=settings.app_version,
)

rate_limiter.setup_app(app)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

app.include_router(health_router, prefix="/health", tags=["Health"])
app.include_router(chat_router, prefix="/chat", tags=["Chat", "AI", "Agent"])

@app.get("/", include_in_schema=False)
async def root():
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    uvicorn.run(
        app=app, 
        host=settings.host,
        port=settings.port
    )