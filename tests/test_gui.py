from unittest.mock import MagicMock, patch

from PIL import Image
import requests

from gui import app as gui


def _sample_image() -> Image.Image:
    return Image.new("RGB", (20, 20), color="red")


def _fake_response(status_code: int, payload: dict | None):
    response = MagicMock()
    response.ok = status_code < 400
    response.status_code = status_code
    response.json.return_value = payload
    return response


def test_gui_returns_predicted_class():
    with patch.object(
        gui.requests,
        "post",
        return_value=_fake_response(200, {"predicted_class": "beagle"}),
    ) as post:
        assert gui.predict(_sample_image()) == "beagle"
    assert post.call_args.args[0].endswith("/predict")
    assert "file" in post.call_args.kwargs["files"]


def test_gui_requires_image():
    with patch.object(gui.requests, "post") as post:
        assert gui.predict(None) == "Error: please upload an image"
    post.assert_not_called()


def test_gui_shows_api_error():
    error = _fake_response(400, {"detail": "Invalid image file."})
    with patch.object(gui.requests, "post", return_value=error):
        assert gui.predict(_sample_image()) == "Error 400: Invalid image file."


def test_gui_shows_error_without_json():
    error = _fake_response(500, None)
    error.json.side_effect = ValueError("no JSON")
    error.text = "Internal Server Error"
    with patch.object(gui.requests, "post", return_value=error):
        assert gui.predict(_sample_image()) == "Error 500: Internal Server Error"


def test_gui_handles_timeout():
    with patch.object(gui.requests, "post", side_effect=requests.exceptions.Timeout()):
        assert "did not answer in time" in gui.predict(_sample_image())


def test_gui_handles_connection_error():
    with patch.object(
        gui.requests,
        "post",
        side_effect=requests.exceptions.ConnectionError("down"),
    ):
        assert "could not connect" in gui.predict(_sample_image())
