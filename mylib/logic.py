import random
from PIL import Image, ImageEnhance

CLASSES = ["beagle", "boxer", "persian", "pug", "siamese"]


def predict_class(image: Image.Image) -> str:
    """Return a random class label for the given image."""
    _ = image.size
    return random.choice(CLASSES)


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
