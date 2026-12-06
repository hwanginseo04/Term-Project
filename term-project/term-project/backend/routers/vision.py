from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from .. import vision_service as vs

router = APIRouter(prefix="/api/vision", tags=["vision"])


async def _load(file: Optional[UploadFile], url: Optional[str]):
    try:
        if file is not None:
            return vs.image_from_bytes(await file.read())
        if url:
            return vs.image_from_url(url.strip())
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"이미지를 불러올 수 없습니다: {e}")
    raise HTTPException(400, "이미지 파일 또는 URL이 필요합니다.")


def _infer(fn, *a):
    try:
        return fn(*a)
    except ImportError as e:
        raise HTTPException(503, f"모델 라이브러리가 설치되지 않았습니다: {e.name}")
    except Exception as e:  # noqa: BLE001
        raise HTTPException(500, f"추론 오류: {type(e).__name__}: {e}")


@router.post("/classify")
async def classify(file: Optional[UploadFile] = File(None), url: Optional[str] = Form(None)):
    return _infer(vs.classify, await _load(file, url))


@router.post("/detect")
async def detect(file: Optional[UploadFile] = File(None), url: Optional[str] = Form(None),
                 conf: float = Form(0.25)):
    return _infer(vs.detect, await _load(file, url), max(0.05, min(conf, 0.95)))
