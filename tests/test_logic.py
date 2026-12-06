import numpy as np
import pytest
from PIL import Image

from mylib.logic import (
    DEFAULT_MODEL_DIR,
    ImageClassifier,
    adjust_brightness,
    resize_image,
)


def _sample_image() -> Image.Image:
    return Image.new("RGB", (50, 50), color=(100, 100, 100))


def test_exported_model_artifacts_exist():
    assert (DEFAULT_MODEL_DIR / "model.onnx").is_file()
    assert (DEFAULT_MODEL_DIR / "class_labels.json").is_file()
    assert (DEFAULT_MODEL_DIR / "metadata.json").is_file()


def test_classifier_preprocess():
    classifier = ImageClassifier()
    tensor = classifier.preprocess(_sample_image())
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0


def test_classifier_predict():
    classifier = ImageClassifier()
    label = classifier.predict(_sample_image())
    assert label in classifier.classes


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
