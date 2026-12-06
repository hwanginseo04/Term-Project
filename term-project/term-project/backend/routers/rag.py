from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .. import rag_service
from ..llm import ReplyError

router = APIRouter(prefix="/api/rag", tags=["rag"])
MAX_UPLOAD = 15 * 1024 * 1024


class AskIn(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    top_k: int = Field(default=4, ge=1, le=10)


def _err(e: Exception):
    if isinstance(e, ReplyError):
        code = 503 if e.error_type == "config_error" else 502
        raise HTTPException(code, f"[{e.error_type}] {e.message}")
    if isinstance(e, ValueError):
        raise HTTPException(400, str(e))
    raise HTTPException(500, f"{type(e).__name__}: {e}")


@router.post("/upload")
async def upload(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "파일이 너무 큽니다 (최대 15MB).")
    try:
        return rag_service.add_document(file.filename or "document.txt", data)
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.get("/documents")
def documents():
    return rag_service.list_documents()


@router.post("/ask")
def ask(body: AskIn):
    try:
        return rag_service.ask(body.question, body.top_k)
    except Exception as e:  # noqa: BLE001
        _err(e)


@router.delete("/documents")
def reset():
    rag_service.reset()
    return {"reset": True}
