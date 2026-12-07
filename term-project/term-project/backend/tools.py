"""LangChain 커스텀 툴 (로컬 지식 데이터 data/knowledge.json 사용 -> 외부 검색 없이 재현 가능)

툴 목록
 1) search_faq(query)            입력: 질문/키워드  출력: 관련 FAQ 최대 2건의 답변 근거 (없으면 '찾지 못함')
 2) lookup_product(query)        입력: 제품명/코드/키워드  출력: 가격·색상·기능·재고 (없으면 '찾지 못함')
 3) analyze_sentiment(text)      입력: 댓글 본문  출력: 긍정/중립/부정/스팸의심 + 근거 키워드
예외 처리: 툴 내부 오류는 예외를 던지지 않고 'TOOL_ERROR: ...' 문자열로 반환 -> 에이전트가 계속 진행하고 근거 부족을 안내한다.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import tool

KNOWLEDGE_PATH = Path(__file__).resolve().parent.parent / "data" / "knowledge.json"


@lru_cache(maxsize=1)
def _kb() -> dict:
    return json.loads(KNOWLEDGE_PATH.read_text(encoding="utf-8"))


def _bigrams(s: str) -> set:
    s = re.sub(r"\s+", "", s.lower())
    return {s[i:i + 2] for i in range(len(s) - 1)}


def _score(query: str, keywords: list, text: str) -> float:
    q = query.lower()
    kw = sum(2 for k in keywords if k.lower() in q)
    a, b = _bigrams(query), _bigrams(text)
    overlap = len(a & b) / max(len(a | b), 1)
    return kw + overlap


@tool
def search_faq(query: str) -> str:
    """고객 질문과 관련된 FAQ(운영시간, 배송, 환불/교환, A/S, 결제, 선물포장)를 찾아 근거 답변을 반환한다.
    정책·운영시간·배송·환불 관련 질문일 때 반드시 사용한다."""
    try:
        ranked = sorted(((_score(query, f["keywords"], f["question"]), f) for f in _kb()["faqs"]),
                        key=lambda x: x[0], reverse=True)
        hits = [f for s, f in ranked[:2] if s >= 1.0]
        if not hits:
            return "관련 FAQ를 찾지 못했습니다. (근거 없음: 임의로 답하지 말고 고객센터 확인을 안내하세요)"
        return "\n".join(f"[FAQ:{h['id']}] Q: {h['question']} / A: {h['answer']}" for h in hits)
    except Exception as e:  # noqa: BLE001
        return f"TOOL_ERROR: FAQ 검색 실패 ({type(e).__name__})"


@tool
def lookup_product(query: str) -> str:
    """제품명·제품코드·키워드(예: '무드 램프', 'MOOD-100', '스피커')로 가격, 색상 옵션, 기능, 재고 정보를 조회한다.
    색상·가격·재고·기능에 대한 질문일 때 사용한다."""
    try:
        q = query.lower()
        hits = []
        for p in _kb()["products"]:
            s = sum(2 for k in p["keywords"] + [p["code"], p["name"]] if k.lower() in q)
            if s:
                hits.append((s, p))
        if not hits:  # 제품을 특정하지 못한 경우 전체 목록 요약
            names = ", ".join(f"{p['name']}({p['code']})" for p in _kb()["products"])
            return f"특정 제품을 찾지 못했습니다. 취급 제품: {names}"
        hits.sort(key=lambda x: x[0], reverse=True)
        return "\n".join(
            f"[{p['code']}] {p['name']} | 가격 {p['price']:,}원 | 색상: {', '.join(p['colors'])} | 기능: {p['features']} | 재고: {p['stock']}"
            for _, p in hits[:2])
    except Exception as e:  # noqa: BLE001
        return f"TOOL_ERROR: 제품 조회 실패 ({type(e).__name__})"


_NEG = ["별로", "실망", "불만", "최악", "환불", "짜증", "느려", "불량", "고장", "화나", "안 돼", "안돼", "늦", "사기", "쓰레기"]
_POS = ["좋아", "감사", "만족", "최고", "예쁘", "추천", "훌륭", "마음에", "굿", "대박"]
_SPAM = ["http://", "https://", "카톡", "텔레그램", "무료 증정", "수익", "대출", "클릭", "광고", "도박"]


@tool
def analyze_sentiment(text: str) -> str:
    """댓글의 감성(긍정/중립/부정)과 스팸 의심 여부를 규칙 기반으로 분석하고 근거 키워드를 반환한다.
    불만·칭찬·스팸 여부를 구분해야 할 때 사용한다."""
    try:
        t = text.lower()
        spam = [k for k in _SPAM if k in t]
        neg = [k for k in _NEG if k in t]
        pos = [k for k in _POS if k in t]
        if spam:
            label = "스팸의심"
        elif len(neg) > len(pos):
            label = "부정"
        elif len(pos) > len(neg):
            label = "긍정"
        else:
            label = "중립"
        return f"감성={label} | 부정키워드={neg} | 긍정키워드={pos} | 스팸키워드={spam}"
    except Exception as e:  # noqa: BLE001
        return f"TOOL_ERROR: 감성 분석 실패 ({type(e).__name__})"


ALL_TOOLS = [search_faq, lookup_product, analyze_sentiment]
