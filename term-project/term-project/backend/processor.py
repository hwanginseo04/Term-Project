"""백그라운드 작업: 댓글 1건 처리 (상태: pending -> processing -> completed/failed)"""
import logging

from . import agent, storage
from .llm import ReplyError

log = logging.getLogger("processor")


def process_comment(comment_id: str, force: bool = False) -> None:
    """force=True: 자동 답장이 꺼져 있어도 수동(재시도/수동 생성)으로 생성"""
    try:
        settings = storage.get_settings()
        if not settings.auto_reply_enabled and not force:
            # 정책: OFF 이면 댓글은 저장만 하고 답변은 생성하지 않는다 (대시보드에서 수동 생성 가능)
            storage.mark_skipped(comment_id, "자동 답장 비활성화 상태 - 답변 생성 보류 (재시도 버튼으로 수동 생성 가능)")
            log.info("skip %s (auto reply disabled)", comment_id)
            return
        if not storage.claim_for_processing(comment_id):
            log.info("skip %s (already processing/completed)", comment_id)
            return
        comment = storage.get_comment(comment_id)
        try:
            result = agent.generate_reply(comment, settings.model_dump())
            storage.mark_completed(comment_id, result["reply"], result["tools_used"])
            log.info("completed %s tools=%s", comment_id, result["tools_used"])
        except ReplyError as e:
            storage.mark_failed(comment_id, e.error_type, e.message)
            log.warning("failed %s [%s]", comment_id, e.error_type)
    except Exception as e:  # noqa: BLE001  저장 오류 등: 서버 전체가 죽지 않게 마지막 방어선
        log.exception("unexpected error for %s", comment_id)
        try:
            storage.mark_failed(comment_id, "storage_error", f"{type(e).__name__}: {e}")
        except Exception:  # noqa: BLE001
            pass
