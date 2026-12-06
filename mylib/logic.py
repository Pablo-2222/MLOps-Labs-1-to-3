import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageEnhance

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


class ImageClassifier:
    """Wrapper around the exported ONNX image classifier."""

    def __init__(self, model_dir: Path | str = DEFAULT_MODEL_DIR, num_threads: int = 2):
        model_path = Path(model_dir)
        onnx_file = model_path / "model.onnx"
        labels_file = model_path / "class_labels.json"
        metadata_file = model_path / "metadata.json"

        self.classes: list[str] = json.loads(labels_file.read_text(encoding="utf-8"))[
            "classes"
        ]
        self.metadata: dict = (
            json.loads(metadata_file.read_text(encoding="utf-8"))
            if metadata_file.exists()
            else {}
        )

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = num_threads
        self.session = ort.InferenceSession(
            str(onnx_file),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.providers = self.session.get_providers()

    def preprocess(self, image: Image.Image) -> np.ndarray:
        """Convert image to RGB, resize to 224x224, scale to [0, 1], shape (1, 3, 224, 224)."""
        rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        return np.expand_dims(arr, axis=0)

    def predict(self, image: Image.Image) -> str:
        """Return the predicted class label for the given image."""
        inputs = {self.input_name: self.preprocess(image)}
        logits = self.session.run(None, inputs)[0][0]
        return self.classes[int(np.argmax(logits))]


def resize_image(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize an image to (width, height)."""
    if width <= 0 or height <= 0:
        raise ValueError("Width and height must be positive integers.")
    return image.resize((width, height))


def adjust_brightness(image: Image.Image, factor: float = 1.2) -> Image.Image:
    """Adjust image brightness by a non-negative factor (1.0 = original)."""
    if factor < 0:
        raise ValueError("Brightness factor must be non-negative.")
    return ImageEnhance.Brightness(image).enhance(factor)
