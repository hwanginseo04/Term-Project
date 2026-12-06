"""테스트용 가짜 Tool-calling LLM: 1턴에 툴 호출 -> 2턴에 툴 결과를 반영한 최종 답장을 반환 (Gemini 키 불필요)"""
from typing import Any, List, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeToolLLM(BaseChatModel):
    tool_name: str = "lookup_product"
    empty: bool = False
    boom: Optional[str] = None

    @property
    def _llm_type(self) -> str:
        return "fake-tool-llm"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages: List[BaseMessage], stop=None, run_manager=None, **kw: Any) -> ChatResult:
        if self.boom:
            raise RuntimeError(self.boom)
        last = messages[-1]
        if isinstance(last, ToolMessage):
            text = "" if self.empty else f"안녕하세요! 확인 결과 안내드립니다: {last.content[:80]}"
            msg = AIMessage(content=text)
        else:
            msg = AIMessage(content="", tool_calls=[{"name": self.tool_name, "args": {"query": "무드 램프 어두운 색상"}, "id": "call_1"}])
        return ChatResult(generations=[ChatGeneration(message=msg)])
