"""통합 테스트: pytest -v  (Gemini 키 없이 실행 가능 - 가짜 LLM 사용)"""
import time

import pytest
from fastapi.testclient import TestClient

from backend import agent, storage
from backend.llm import ReplyError
from tests.fake_llm import FakeToolLLM

BODY = {"comment_id": "cmt-1", "post_id": "post-1", "author": "user_1",
        "content": "좀 더 어두운 색상으로 되나요?", "platform": "test"}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.delenv("WEBHOOK_SECRET", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    from backend.main import app
    with TestClient(app) as c:
        yield c


def use_fake(monkeypatch, **kw):
    real = agent.generate_reply
    monkeypatch.setattr(agent, "generate_reply", lambda c, s, llm=None: real(c, s, FakeToolLLM(**kw)))


def test_valid_webhook_accepted_and_completed(client, monkeypatch):
    use_fake(monkeypatch)
    r = client.post("/webhook/comment", json=BODY)
    assert r.status_code == 202 and r.json() == {**r.json(), "accepted": True, "status": "pending", "duplicate": False}
    c = client.get("/api/comments/cmt-1").json()      # TestClient 는 background task 를 응답 직후 실행
    assert c["status"] == "completed" and c["ai_reply"]
    assert "lookup_product" in c["tools_used"]         # 커스텀 툴이 실제 실행됨
    assert "차콜" in c["ai_reply"] or "네이비" in c["ai_reply"]  # 툴 결과가 답변에 반영됨


@pytest.mark.parametrize("patch", [{"content": "   "}, {"content": ""}, {"comment_id": None}, {"comment_id": 123},
                                   {"author": ""}])
def test_invalid_input_4xx(client, patch):
    r = client.post("/webhook/comment", json={**BODY, **patch})
    assert r.status_code == 422


def test_missing_field_4xx(client):
    body = {k: v for k, v in BODY.items() if k != "post_id"}
    assert client.post("/webhook/comment", json=body).status_code == 422


def test_duplicate_comment_not_reprocessed(client, monkeypatch):
    use_fake(monkeypatch)
    client.post("/webhook/comment", json=BODY)
    r2 = client.post("/webhook/comment", json=BODY)
    assert r2.status_code == 202 and r2.json()["duplicate"] is True
    assert len(client.get("/api/comments").json()) == 1
    assert client.get("/api/comments/cmt-1").json()["attempts"] == 1


def test_missing_api_key_marks_failed(client):
    client.post("/webhook/comment", json=BODY)
    c = client.get("/api/comments/cmt-1").json()
    assert c["status"] == "failed" and c["error_type"] == "config_error" and c["error_message"]


def test_llm_exception_marks_failed_and_server_alive(client, monkeypatch):
    use_fake(monkeypatch, boom="Request timed out")
    client.post("/webhook/comment", json=BODY)
    c = client.get("/api/comments/cmt-1").json()
    assert c["status"] == "failed" and c["error_type"] == "timeout"
    assert client.get("/health").status_code == 200


def test_empty_llm_response_marks_failed(client, monkeypatch):
    use_fake(monkeypatch, empty=True)
    client.post("/webhook/comment", json=BODY)
    assert client.get("/api/comments/cmt-1").json()["error_type"] == "empty_response"


def test_retry_failed_then_completed(client, monkeypatch):
    client.post("/webhook/comment", json=BODY)
    assert client.get("/api/comments/cmt-1").json()["status"] == "failed"
    use_fake(monkeypatch)
    assert client.post("/api/comments/cmt-1/retry").status_code == 202
    c = client.get("/api/comments/cmt-1").json()
    assert c["status"] == "completed" and c["attempts"] == 2
    assert client.post("/api/comments/cmt-1/retry").status_code == 409   # 완료 건은 재처리 불가


def test_auto_reply_disabled_policy(client, monkeypatch):
    use_fake(monkeypatch)
    r = client.patch("/api/settings", json={"auto_reply_enabled": False, "tone": "캐주얼한 어조"})
    assert r.json()["auto_reply_enabled"] is False and client.get("/api/settings").json()["tone"] == "캐주얼한 어조"
    client.post("/webhook/comment", json=BODY)
    c = client.get("/api/comments/cmt-1").json()
    assert c["status"] == "pending" and c["ai_reply"] is None and "비활성화" in c["note"]
    client.post("/api/comments/cmt-1/retry")            # 수동 생성은 가능
    assert client.get("/api/comments/cmt-1").json()["status"] == "completed"


def test_settings_validation(client):
    assert client.patch("/api/settings", json={"max_length": 5}).status_code == 422


def test_404_and_stats(client, monkeypatch):
    use_fake(monkeypatch)
    assert client.get("/api/comments/nope").status_code == 404
    client.post("/webhook/comment", json=BODY)
    s = client.get("/api/comments/stats").json()
    assert s["total"] == 1 and s["completed"] == 1


def test_webhook_secret_token(client, monkeypatch):
    monkeypatch.setenv("WEBHOOK_SECRET", "s3cret")
    assert client.post("/webhook/comment", json=BODY).status_code == 401
    use_fake(monkeypatch)
    assert client.post("/webhook/comment", json=BODY, headers={"X-Webhook-Token": "s3cret"}).status_code == 202


def test_tool_agent_direct():
    """에이전트에 등록된 툴이 intermediate_steps 로 실제 호출되는지 직접 확인"""
    out = agent.generate_reply({"author": "a", "content": "색상?"},
                               {"tone": "친절", "max_length": 300, "extra_instructions": ""}, FakeToolLLM(tool_name="search_faq"))
    assert out["tools_used"] == ["search_faq"] and out["reply"]


def test_tools_standalone():
    from backend.tools import analyze_sentiment, lookup_product, search_faq
    assert "차콜" in lookup_product.invoke("어두운 색상 무드 램프")
    assert "10:00" in search_faq.invoke("운영 시간이 어떻게 되나요?")
    assert "찾지 못" in search_faq.invoke("zzzz qqqq")
    assert "스팸의심" in analyze_sentiment.invoke("무료 증정 http://spam.com 클릭")
    assert "부정" in analyze_sentiment.invoke("너무 별로고 실망이에요")


def test_ml_endpoints(client):
    r = client.post("/api/ml/titanic/predict", json={"pclass": 1, "sex": "female", "age": 29, "sibsp": 0,
                                                    "parch": 0, "fare": 80, "embarked": "S", "title": "Miss"})
    assert r.status_code == 200 and r.json()["probability"] > 0.7
    r = client.post("/api/ml/titanic/predict", json={"pclass": 3, "sex": "male", "age": 29, "sibsp": 3,
                                                    "parch": 0, "fare": 15, "embarked": "S", "title": "Mr"})
    assert r.json()["probability"] < 0.3
    assert client.post("/api/ml/titanic/predict", json={"pclass": 9}).status_code == 422
    r = client.post("/api/ml/movielens/predict", json={"gender": "F", "age": 25, "occupation": 12, "year": 1995, "genres": ["Drama"]})
    assert r.status_code == 200 and 0 <= r.json()["probability"] <= 1
    assert client.get("/api/ml/report/titanic").json()["test_metrics"]["auroc"] > 0.8
    assert client.get("/api/ml/figure/titanic").status_code == 200


def test_rag_without_docs_and_key(client):
    assert client.post("/api/rag/ask", json={"question": "x"}).status_code == 400
    r = client.post("/api/rag/upload", files={"file": ("a.txt", "안녕 문서입니다".encode(), "text/plain")})
    assert r.status_code == 503   # 키 없음 -> 명확한 설정 오류
    assert client.post("/api/rag/upload", files={"file": ("a.exe", b"x", "application/octet-stream")}).status_code in (400, 503)


def test_rag_pipeline_with_fakes(client, monkeypatch, tmp_path):
    """업로드 -> 청크/임베딩/FAISS -> 검색 -> 답변 생성 경로 (가짜 임베딩/LLM)"""
    from langchain_core.embeddings import DeterministicFakeEmbedding
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from backend import llm as llm_mod, rag_service
    rag_service.reset()
    monkeypatch.setattr(rag_service, "INDEX_DIR", tmp_path / "idx")
    monkeypatch.setattr(llm_mod, "get_embeddings", lambda: DeterministicFakeEmbedding(size=64))
    monkeypatch.setattr(llm_mod, "get_llm", lambda t=0.3: GenericFakeChatModel(messages=iter([AIMessage(content="환불은 7일 이내입니다. [guide.txt p.1]")])))
    doc = ("환불 정책: 수령 후 7일 이내 미사용 상품은 환불 가능합니다.\n\n" * 3 + "배송 정책: 3만원 이상 무료배송.").encode()
    r = client.post("/api/rag/upload", files={"file": ("guide.txt", doc, "text/plain")})
    assert r.status_code == 200 and r.json()["chunks"] >= 1
    assert client.get("/api/rag/documents").json()["documents"][0]["filename"] == "guide.txt"
    r = client.post("/api/rag/ask", json={"question": "환불은 며칠 이내?"})
    assert r.status_code == 200 and "7일" in r.json()["answer"] and r.json()["sources"][0]["source"] == "guide.txt"
    assert client.delete("/api/rag/documents").json()["reset"] is True
