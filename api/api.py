from contextlib import asynccontextmanager
import io
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
import uvicorn

from mylib.logic import ImageClassifier, adjust_brightness, resize_image


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    """Load the ONNX classifier once at startup."""
    fastapi_app.state.classifier = ImageClassifier()
    yield


app = FastAPI(
    title="Image Classifier API",
    description="API for image classification and preprocessing",
    version="0.2.0",
    lifespan=lifespan,
)

templates = Jinja2Templates(
    directory=str(Path(__file__).resolve().parent.parent / "templates")
)


async def _read_upload_image(file: UploadFile) -> Image.Image:
    try:
        contents = await file.read()
        with Image.open(io.BytesIO(contents)) as img:
            return img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid image file.") from exc


def _png_response(img: Image.Image) -> Response:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(content=buf.getvalue(), media_type="image/png")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request, "home.html")


@app.get("/health")
async def health(request: Request):
    classifier = request.app.state.classifier
    return {
        "status": "ok",
        "model": classifier.metadata.get("model_name", "unknown"),
        "version": classifier.metadata.get("version"),
        "device": classifier.providers[0] if classifier.providers else "unknown",
    }


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    img = await _read_upload_image(file)
    label = await run_in_threadpool(request.app.state.classifier.predict, img)
    return {"predicted_class": label}


@app.post("/resize")
async def resize(
    file: UploadFile = File(...),
    width: int = Form(...),
    height: int = Form(...),
):
    img = await _read_upload_image(file)
    try:
        out_img = resize_image(img, width, height)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _png_response(out_img)


@app.post("/brightness")
async def brightness(
    file: UploadFile = File(...),
    factor: float = Form(1.2),
):
    img = await _read_upload_image(file)
    try:
        out_img = adjust_brightness(img, factor)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _png_response(out_img)


if __name__ == "__main__":  # pragma: no cover
    uvicorn.run("api.api:app", host="0.0.0.0", port=8000, reload=True)
