import os
import sys

import modal

DOCKER_IMAGE = os.environ.get("DOCKER_IMAGE", "docker.io/library/mlops-api:latest")

image = modal.Image.from_registry(DOCKER_IMAGE)
app = modal.App("image-classifier-api")


@app.function(image=image, scaledown_window=120)
@modal.asgi_app()
def serve():
    """Serve the FastAPI app from the Docker image."""
    sys.path.insert(0, "/app")
    # pylint: disable=import-outside-toplevel
    from api.api import app as fastapi_app

    return fastapi_app
