import pytest
from PIL import Image

from mylib.logic import CLASSES, adjust_brightness, predict_class, resize_image


def _sample_image() -> Image.Image:
    return Image.new("RGB", (20, 20), color=(100, 100, 100))


def test_predict_class():
    label = predict_class(_sample_image())
    assert label in CLASSES


def test_resize_image():
    resized = resize_image(_sample_image(), 10, 15)
    assert resized.size == (10, 15)


@pytest.mark.parametrize("width,height", [(0, 10), (10, 0), (-5, 10)])
def test_resize_image_invalid_dimensions(width, height):
    with pytest.raises(ValueError):
        resize_image(_sample_image(), width, height)


def test_adjust_brightness():
    brighter = adjust_brightness(_sample_image(), factor=1.5)
    assert brighter.getpixel((0, 0))[0] > 100


def test_adjust_brightness_invalid_factor():
    with pytest.raises(ValueError):
        adjust_brightness(_sample_image(), factor=-0.5)
