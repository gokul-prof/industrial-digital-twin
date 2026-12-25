"""FastAPI entry point:  uvicorn app.main:app --port 8000"""
import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.api.routes import public, router
from app.core.config import get_settings
from app.core.security import decode_token
from app.database.init_db import init_db
from app.services.monitor import monitor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")
settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    monitor.load()
    monitor.running = settings.sim_autostart
    monitor.task = asyncio.create_task(monitor.loop())
    yield
    monitor.task.cancel()


app = FastAPI(title="Industrial Digital Twin API", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins.split(","),
                   allow_methods=["*"], allow_headers=["*"])
app.include_router(public)
app.include_router(router)


@app.exception_handler(SQLAlchemyError)
async def database_error(request: Request, exc: SQLAlchemyError):
    if isinstance(exc, IntegrityError):
        return JSONResponse({"detail": "Conflicts with existing data"}, 409)
    log.error("Database error on %s: %s", request.url.path, exc)
    return JSONResponse({"detail": "Database error. Check the backend log."}, 503)


@app.websocket("/ws/live")
async def live_socket(ws: WebSocket):
    await ws.accept()
    try:
        # The token is sent as the first message so it never appears in URL logs.
        token = await asyncio.wait_for(ws.receive_text(), 10)
        if not decode_token(token):
            await ws.close(code=4401)
            return
        await ws.send_json(monitor.snapshot())
        monitor.clients.add(ws)
        while True:
            await ws.receive_text()
    except (WebSocketDisconnect, asyncio.TimeoutError, RuntimeError):
        pass
    finally:
        monitor.clients.discard(ws)
