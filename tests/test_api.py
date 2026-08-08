from fastapi.testclient import TestClient

from app.main import app


class FakeGenerator:
    is_ready = True

    def status(self):
        return {"ready": True, "vocab_size": 10, "device": "cpu", "training": {}}

    def generate(self, start_text, length, temperature, top_k, seed):
        return f"{start_text}\n这是测试生成的歌词"


def test_generate_lyrics():
    with TestClient(app) as client:
        app.state.lyrics_generator = FakeGenerator()
        response = client.post(
            "/api/v1/lyrics/generate",
            json={"start_text": "夜风", "length": 20, "temperature": 0.8, "top_k": 8},
        )
        assert response.status_code == 200
        assert response.json()["lyrics"].startswith("夜风")


def test_rejects_blank_start_text():
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/lyrics/generate",
            json={"start_text": "   ", "length": 20},
        )
        assert response.status_code == 422
