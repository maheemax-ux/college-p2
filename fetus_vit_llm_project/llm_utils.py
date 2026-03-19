import os
from typing import Optional

try:
    from openai import OpenAI
except Exception:
    OpenAI = None

SYSTEM_PROMPT = (
    "You are assisting with fetal ultrasound screening explanations. "
    "Do not provide a final diagnosis. "
    "Explain the screening result cautiously, mention uncertainty, "
    "and recommend clinician review."
)

def build_prompt(prediction: str, confidence: float, filename: str = "uploaded image") -> str:
    return f'''
Image file: {filename}
Screening prediction: {prediction}
Confidence: {confidence:.2%}

Write a short explanation with:
1. what this screening result suggests
2. why a scan may be flagged as abnormal or normal
3. limitations of the model and image-based screening
4. a reminder that clinician review is required

Do not give a final diagnosis.
'''

def local_fallback_explanation(prediction: str, confidence: float) -> str:
    if prediction == "abnormal":
        return (
            f"The screening model flagged this scan as abnormal with {confidence:.2%} confidence. "
            "This means the image appears different from the normal examples in the training data. "
            "Possible reasons include atypical visual patterns, growth mismatch, scan angle, or image quality issues. "
            "This is not a diagnosis, and the result should be reviewed by a qualified clinician."
        )
    return (
        f"The screening model classified this scan as normal with {confidence:.2%} confidence. "
        "This suggests the image is visually similar to the normal examples in the dataset. "
        "However, screening models can miss subtle findings and are affected by image quality, gestational age, and dataset limitations. "
        "Clinical review is still required."
    )

def generate_explanation(prediction: str, confidence: float, filename: str = "uploaded image") -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or OpenAI is None:
        return local_fallback_explanation(prediction, confidence)

    try:
        client = OpenAI(api_key=api_key)
        response = client.responses.create(
            model="gpt-4.1-mini",
            input=[
                {"role": "system", "content": [{"type": "input_text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "input_text", "text": build_prompt(prediction, confidence, filename)}]},
            ],
        )
        text = getattr(response, "output_text", "").strip()
        return text or local_fallback_explanation(prediction, confidence)
    except Exception:
        return local_fallback_explanation(prediction, confidence)
