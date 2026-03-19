# Multimodal Image Question Answering System

A simple college-project starter that lets a user upload an image, ask a question, and get an AI-generated answer.

## Project modules
1. User Interface Module — image upload + question input
2. Image Processing Module — resize/compress image
3. Vision Understanding Module — vision-capable model analyzes image
4. Language Reasoning Module — model answers the question from image context
5. Response Module — display final output

## Setup
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export OPENAI_API_KEY="your_api_key_here"   # Windows PowerShell: $env:OPENAI_API_KEY="your_api_key_here"
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000

## Notes
- This is an MVP suitable for a college demo.
- You can later add OCR, chat history, login, or database storage.
