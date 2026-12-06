import io
import json
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.api import app
from mylib.logic import DEFAULT_MODEL_DIR


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def _image_bytes() -> io.BytesIO:
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), color=(100, 100, 100)).save(buf, format="JPEG")
    buf.seek(0)
    return buf


def test_home(client: TestClient):
    res = client.get("/")
    assert res.status_code == 200
    assert "/docs" in res.text


def test_health(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["model"] == "oxford-pets-classifier"
    assert data["version"] == 1
    assert "CPUExecutionProvider" in data["device"]


def test_predict(client: TestClient):
    classes = json.loads(
        (DEFAULT_MODEL_DIR / "class_labels.json").read_text(encoding="utf-8")
    )["classes"]
    res = client.post(
        "/predict",
        files={"file": ("sample.jpg", _image_bytes(), "image/jpeg")},
    )
    assert res.status_code == 200
    assert res.json()["predicted_class"] in classes


def test_predict_invalid_file(client: TestClient):
    res = client.post(
        "/predict",
        files={"file": ("bad.txt", io.BytesIO(b"not an image"), "text/plain")},
    )
    assert res.status_code == 400


def test_resize(client: TestClient):
    res = client.post(
        "/resize",
        files={"file": ("sample.jpg", _image_bytes(), "image/jpeg")},
        data={"width": "12", "height": "16"},
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    with Image.open(io.BytesIO(res.content)) as img:
        assert img.size == (12, 16)


def test_resize_invalid_dimensions(client: TestClient):
    res = client.post(
        "/resize",
        files={"file": ("sample.jpg", _image_bytes(), "image/jpeg")},
        data={"width": "-5", "height": "10"},
    )
    assert res.status_code == 400


def test_resize_missing_params(client: TestClient):
    res = client.post(
        "/resize",
        files={"file": ("sample.jpg", _image_bytes(), "image/jpeg")},
    )
    assert res.status_code == 422


def test_brightness(client: TestClient):
    res = client.post(
        "/brightness",
        files={"file": ("sample.jpg", _image_bytes(), "image/jpeg")},
        data={"factor": "1.5"},
    )
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"


def test_brightness_invalid_factor(client: TestClient):
    res = client.post(
        "/brightness",
        files={"file": ("sample.jpg", _image_bytes(), "image/jpeg")},
        data={"factor": "-1.0"},
    )
    assert res.status_code == 400
