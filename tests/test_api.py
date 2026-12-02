import io
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api.api import app
from mylib.logic import CLASSES


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def _image_bytes() -> io.BytesIO:
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), color=(100, 100, 100)).save(buf, format="JPEG")
    buf.seek(0)
    return buf


def test_home(client: TestClient):
    res = client.get("/")
    assert res.status_code == 200
    assert "/docs" in res.text


def test_health(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json() == {"status": "ok"}


def test_predict(client: TestClient):
    res = client.post(
        "/predict",
        files={"file": ("sample.jpg", _image_bytes(), "image/jpeg")},
    )
    assert res.status_code == 200
    assert res.json()["predicted_class"] in CLASSES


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
