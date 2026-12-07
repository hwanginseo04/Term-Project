import os
import secrets
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Query

from .. import storage
from ..processor import process_comment
from ..schemas import CommentIn, CommentOut, SettingsModel, SettingsPatch, WebhookResponse

router = APIRouter()


def _check_token(token: Optional[str]) -> None:
    """WEBHOOK_SECRET 이 설정된 경우 공유 비밀 토큰(X-Webhook-Token)을 검증한다."""
    secret = os.getenv("WEBHOOK_SECRET")
    if secret and not secrets.compare_digest(token or "", secret):
        raise HTTPException(status_code=401, detail="유효하지 않은 웹훅 토큰입니다.")


@router.post("/webhook/comment", response_model=WebhookResponse, status_code=202, tags=["webhook"])
def receive_comment(body: CommentIn, background: BackgroundTasks,
                    x_webhook_token: Optional[str] = Header(default=None)):
    _check_token(x_webhook_token)
    try:
        created = storage.insert_comment(body.model_dump())
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"저장 오류: {type(e).__name__}")
    if not created:  # 동일 comment_id 재전송 -> 중복 처리 안 함
        existing = storage.get_comment(body.comment_id)
        return WebhookResponse(accepted=True, duplicate=True, comment_id=body.comment_id, status=existing["status"],
                               message="이미 접수된 댓글입니다. (중복 이벤트 무시)")
    background.add_task(process_comment, body.comment_id)  # LLM 생성을 기다리지 않고 바로 응답
    return WebhookResponse(accepted=True, comment_id=body.comment_id, status="pending",
                           message="댓글 이벤트가 접수되었습니다. (답변 생성 대기 중)")


@router.get("/api/comments", response_model=List[CommentOut], tags=["comments"])
def list_comments(limit: int = Query(100, ge=1, le=500), status: Optional[str] = None):
    return storage.list_comments(limit, status)


@router.get("/api/comments/stats", tags=["comments"])
def comment_stats():
    return storage.counts()


@router.get("/api/comments/{comment_id}", response_model=CommentOut, tags=["comments"])
def get_comment(comment_id: str):
    c = storage.get_comment(comment_id)
    if not c:
        raise HTTPException(status_code=404, detail="해당 댓글을 찾을 수 없습니다.")
    return c


@router.post("/api/comments/{comment_id}/retry", response_model=WebhookResponse, status_code=202, tags=["comments"])
def retry_comment(comment_id: str, background: BackgroundTasks):
    c = storage.get_comment(comment_id)
    if not c:
        raise HTTPException(status_code=404, detail="해당 댓글을 찾을 수 없습니다.")
    if c["status"] in ("processing", "completed"):
        raise HTTPException(status_code=409, detail=f"현재 상태({c['status']})에서는 재처리할 수 없습니다.")
    background.add_task(process_comment, comment_id, True)
    return WebhookResponse(accepted=True, comment_id=comment_id, status=c["status"], message="재처리가 접수되었습니다.")


@router.get("/api/settings", response_model=SettingsModel, tags=["settings"])
def get_settings():
    return storage.get_settings()


@router.patch("/api/settings", response_model=SettingsModel, tags=["settings"])
def patch_settings(patch: SettingsPatch):
    return storage.save_settings(patch.model_dump(exclude_none=True))
