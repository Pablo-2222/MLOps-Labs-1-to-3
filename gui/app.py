import io
import os

import gradio as gr
import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT = float(os.environ.get("API_TIMEOUT", "60"))


def predict(image):
    """Send an image to the API /predict endpoint and return the predicted class."""
    if image is None:
        return "Error: please upload an image"

    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG")
    buf.seek(0)

    try:
        response = requests.post(
            f"{API_URL}/predict",
            files={"file": ("image.jpg", buf, "image/jpeg")},
            timeout=TIMEOUT,
        )
    except requests.exceptions.Timeout:
        return "Error: the API did not answer in time (it may be starting, try again)"
    except requests.exceptions.RequestException as exc:
        return f"Error: could not connect to the API ({exc})"

    if response.ok:
        return str(response.json()["predicted_class"])

    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text
    return f"Error {response.status_code}: {detail}"


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Image"),
    outputs=gr.Textbox(label="Predicted class"),
    title="Image Classifier",
    description=(
        "Upload an image to classify it using the FastAPI backend. "
        "The first request may take a few seconds if the API is starting."
    ),
)

if __name__ == "__main__":  # pragma: no cover
    demo.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
