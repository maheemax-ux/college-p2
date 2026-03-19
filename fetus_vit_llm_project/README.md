# Fetal Ultrasound Screening using ViT + LLM Explanation

This is a full college-project starter for:

- **binary screening**: `normal` vs `abnormal`
- **Vision Transformer (ViT)** for image classification
- **LLM explanation module** for cautious, human-readable output
- **FastAPI web app** for upload + prediction

## Important
This project is a **screening / educational prototype** only.

- It is **not a medical diagnosis tool**
- It should be used only with **de-identified** images
- The LLM explanation is only a **supportive summary**

---

## Project structure

```text
fetus_vit_llm_project/
  app/
    main.py
    templates/
      index.html
    static/
      style.css
  dataset/
    train/
      normal/
      abnormal/
    val/
      normal/
      abnormal/
    test/
      normal/
      abnormal/
  models/
    best_vit_fetus_model.pth
  uploads/
  train_vit.py
  predict.py
  model_utils.py
  llm_utils.py
  config.py
  requirements.txt
```

---

## 1. Put your dataset here

```text
dataset/
  train/
    normal/
    abnormal/
  val/
    normal/
    abnormal/
  test/
    normal/
    abnormal/
```

Each folder should contain image files.

---

## 2. Install dependencies

### Windows
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### macOS / Linux
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 3. Train the model

```bash
python train_vit.py
```

This saves the best model to:

```text
models/best_vit_fetus_model.pth
```

---

## 4. Run prediction on one image

```bash
python predict.py --image path/to/image.png
```

---

## 5. Run the web app

### macOS / Linux
```bash
export OPENAI_API_KEY="your_key_here"
uvicorn app.main:app --reload
```

### Windows PowerShell
```powershell
$env:OPENAI_API_KEY="your_key_here"
uvicorn app.main:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

If `OPENAI_API_KEY` is not set, the app still works and uses a **local fallback explanation**.

---

## 6. What the app does

1. Upload an ultrasound image
2. ViT predicts `normal` or `abnormal`
3. Confidence score is shown
4. LLM generates a cautious explanation
5. UI displays the result

---

## Viva line you can use

> This system performs screening and explanation support. It does not provide final diagnosis and requires clinician review.
