"""Gemini 클라이언트 생성 + 공통 오류 분류 (키는 환경변수에서만 읽는다)"""
import os


class ReplyError(Exception):
    """error_type: config_error | llm_error | timeout | tool_error | empty_response | storage_error"""

    def __init__(self, error_type: str, message: str):
        super().__init__(message)
        self.error_type, self.message = error_type, message


def api_key() -> str:
    return os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or ""


def get_llm(temperature: float = 0.3):
    key = api_key()
    if not key:
        raise ReplyError("config_error", "GOOGLE_API_KEY(GEMINI_API_KEY)가 설정되지 않았습니다.")
    from langchain_google_genai import ChatGoogleGenerativeAI
    return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash"), google_api_key=key,
                                  temperature=temperature, timeout=int(os.getenv("LLM_TIMEOUT", "40")), max_retries=1)


def get_embeddings():
    key = api_key()
    if not key:
        raise ReplyError("config_error", "GOOGLE_API_KEY(GEMINI_API_KEY)가 설정되지 않았습니다.")
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    return GoogleGenerativeAIEmbeddings(model=os.getenv("GEMINI_EMBED_MODEL", "models/gemini-embedding-001"),
                                        google_api_key=key)


def text_of(content) -> str:
    """Gemini 응답 content 는 str 또는 [{'type':'text','text':..}] 형태일 수 있다."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content).strip()
    return str(content or "").strip()


def classify_exception(e: Exception) -> ReplyError:
    """예외 -> (error_type, 요약). API 키 문자열은 메시지에서 제거한다."""
    if isinstance(e, ReplyError):
        return e
    msg = f"{type(e).__name__}: {e}"
    key = api_key()
    if key:
        msg = msg.replace(key, "***")
    low = msg.lower()
    if isinstance(e, TimeoutError) or "timeout" in low or "timed out" in low or "deadline" in low:
        return ReplyError("timeout", msg[:300])
    return ReplyError("llm_error", msg[:300])
