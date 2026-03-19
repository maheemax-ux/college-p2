from pathlib import Path
from uuid import uuid4
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

import sys
ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from config import UPLOADS_DIR
from model_utils import load_trained_model, predict_image
from llm_utils import generate_explanation

app = FastAPI(title="Fetal Ultrasound Screening Demo")
app.mount("/static", StaticFiles(directory=ROOT_DIR / "app" / "static"), name="static")
templates = Jinja2Templates(directory=ROOT_DIR / "app" / "templates")

MODEL = None
MODEL_ERROR = None

@app.on_event("startup")
def startup_event():
    global MODEL, MODEL_ERROR
    try:
        MODEL = load_trained_model()
        MODEL_ERROR = None
    except Exception as exc:
        MODEL = None
        MODEL_ERROR = str(exc)

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": None,
            "error": MODEL_ERROR,
        },
    )

@app.post("/analyze", response_class=HTMLResponse)
async def analyze(
    request: Request,
    image: UploadFile = File(...),
    question: str = Form("Explain the fetus screening result."),
):
    if MODEL is None:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "result": None,
                "error": MODEL_ERROR or "Model not loaded. Train the model first.",
            },
        )

    suffix = Path(image.filename).suffix.lower() or ".png"
    file_path = UPLOADS_DIR / f"{uuid4().hex}{suffix}"

    with open(file_path, "wb") as f:
        f.write(await image.read())

    result = predict_image(MODEL, str(file_path))
    explanation = generate_explanation(
        prediction=result["prediction"],
        confidence=result["confidence"],
        filename=image.filename,
    )

    result_payload = {
        "filename": image.filename,
        "question": question,
        "prediction": result["prediction"],
        "confidence": f"{result['confidence']:.2%}",
        "probabilities": {
            key: f"{value:.2%}" for key, value in result["probabilities"].items()
        },
        "explanation": explanation,
        "disclaimer": (
            "This output is for screening and educational purposes only. "
            "It is not a diagnosis and requires clinician review."
        ),
    }

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "result": result_payload,
            "error": None,
        },
    )
