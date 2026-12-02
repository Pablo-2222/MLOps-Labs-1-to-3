import io
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError

from mylib.logic import adjust_brightness, predict_class, resize_image

app = FastAPI(
    title="Image Classifier API",
    description="API for image classification and preprocessing",
    version="0.1.0",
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
async def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img = await _read_upload_image(file)
    return {"predicted_class": predict_class(img)}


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
