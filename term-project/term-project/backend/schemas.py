"""Pydantic 모델 (입력 검증 / 응답 형식)"""
from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

Status = Literal["pending", "processing", "completed", "failed"]


class CommentIn(BaseModel):
    """웹훅으로 들어오는 댓글 이벤트. 필수: comment_id, post_id, author, content"""
    comment_id: str = Field(..., min_length=1, max_length=100)
    post_id: str = Field(..., min_length=1, max_length=100)
    author: str = Field(..., min_length=1, max_length=100)
    content: str = Field(..., min_length=1, max_length=2000)
    platform: Optional[str] = Field(default="unknown", max_length=50)
    created_at: Optional[datetime] = None

    @field_validator("comment_id", "post_id", "author", "content", "platform", mode="before")
    @classmethod
    def strip_text(cls, v):
        return v.strip() if isinstance(v, str) else v  # 공백만 있는 값은 min_length 검증에서 거부


class WebhookResponse(BaseModel):
    accepted: bool
    comment_id: str
    status: Status
    duplicate: bool = False
    message: str


class CommentOut(BaseModel):
    comment_id: str
    post_id: str
    author: str
    content: str
    platform: Optional[str] = None
    created_at: Optional[str] = None
    received_at: str
    status: Status
    ai_reply: Optional[str] = None
    tools_used: List[str] = []
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    note: Optional[str] = None
    attempts: int = 0
    processed_at: Optional[str] = None


class SettingsModel(BaseModel):
    auto_reply_enabled: bool = True
    tone: str = Field(default="친절하고 전문적인 어조", max_length=100)
    max_length: int = Field(default=300, ge=50, le=1000)
    extra_instructions: str = Field(default="", max_length=500)


class SettingsPatch(BaseModel):
    auto_reply_enabled: Optional[bool] = None
    tone: Optional[str] = Field(default=None, max_length=100)
    max_length: Optional[int] = Field(default=None, ge=50, le=1000)
    extra_instructions: Optional[str] = Field(default=None, max_length=500)
