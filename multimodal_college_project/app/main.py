import base64
import io
import os
from typing import Optional

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image
from openai import OpenAI

app = FastAPI(title="Multimodal Image QA System")
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# ------------------------------
# 1. Image Processing Module
# ------------------------------
def preprocess_image(image_bytes: bytes, max_size: int = 1024, quality: int = 85) -> str:
    """
    Resize/compress uploaded image and return a base64 data URL.
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image.thumbnail((max_size, max_size))

    output = io.BytesIO()
    image.save(output, format="JPEG", quality=quality, optimize=True)
    encoded = base64.b64encode(output.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"


# ------------------------------
# 2. Vision + Language Reasoning Modules
# ------------------------------
def analyze_image_with_llm(image_data_url: str, question: str) -> str:
    """
    Uses a vision-capable model to understand the image and answer the user's question.
    """
    response = client.responses.create(
        model="gpt-5.4-mini",
        input=[
            {
                "role": "system",
                "content": [
                    {
                        "type": "input_text",
                        "text": (
                            "You are a helpful multimodal college-project assistant. "
                            "Answer strictly based on the uploaded image when possible. "
                            "If the image is unclear, say what is uncertain. "
                            "Keep answers clear and student-friendly."
                        ),
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": question},
                    {"type": "input_image", "image_url": image_data_url, "detail": "auto"},
                ],
            },
        ],
    )
    return response.output_text


# ------------------------------
# 3. User Interface Module
# ------------------------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# ------------------------------
# 4. Response Module
# ------------------------------
@app.post("/ask")
async def ask_question(
    image: UploadFile = File(...),
    question: str = Form(...),
):
    if not image.content_type or not image.content_type.startswith("image/"):
        return JSONResponse({"error": "Please upload a valid image file."}, status_code=400)

    image_bytes = await image.read()
    image_data_url = preprocess_image(image_bytes)
    answer = analyze_image_with_llm(image_data_url, question)

    return {
        "filename": image.filename,
        "question": question,
        "answer": answer,
    }
