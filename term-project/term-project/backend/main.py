"""FastAPI 앱 엔트리: uvicorn backend.main:app"""
import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI  # noqa: E402

from . import llm, ml_service, storage  # noqa: E402
from .routers import comments, ml, rag, vision  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    storage.init_db()
    yield


app = FastAPI(title="AI·데이터 분석 통합 서비스", version="1.0.0", lifespan=lifespan)
for r in (comments.router, ml.router, vision.router, rag.router):
    app.include_router(r)


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok", "gemini_key_set": bool(llm.api_key()), "ml_models": ml_service.models_loaded()}
