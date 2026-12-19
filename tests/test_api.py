"""Unit API tests use explicit mock retrieval components, not network downloads."""
from unittest.mock import patch, MagicMock

from fastapi.testclient import TestClient

with patch("src.vector_store.VectorStoreManager") as store, patch("src.rag_chain.RAGChain"):
    store.return_value.get_collection_stats.return_value = {"document_count": 0}
    from src.api.main import app

client = TestClient(app)


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_stats_empty():
    response = client.get("/stats")
    assert response.status_code == 200
    assert response.json() == {"document_count": 0}


def test_reset_disabled():
    with patch.dict("os.environ", {"NEURO_ALLOW_RESET": "false"}):
        assert client.delete("/reset").status_code == 403


def test_upload_type_is_rejected():
    assert client.post("/upload", files={"file": ("bad.exe", b"x")}).status_code == 400


def test_requires_api_key_when_configured():
    with patch("src.api.main.api_key", "test-key"):
        assert client.get("/stats").status_code == 401
        assert client.get("/stats", headers={"X-API-Key": "test-key"}).status_code == 200
