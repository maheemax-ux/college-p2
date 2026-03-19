from pathlib import Path
import torch
import timm
from PIL import Image
from torchvision import transforms
from config import IMG_SIZE, NUM_CLASSES, MODEL_NAME, DEVICE, MODEL_PATH, CLASS_NAMES

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
])

def create_model(pretrained: bool = True):
    model = timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=NUM_CLASSES)
    return model.to(DEVICE)

def load_trained_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found at: {MODEL_PATH}. Run train_vit.py first."
        )

    model = create_model(pretrained=False)
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model

def predict_image(model, image_path: str):
    image = Image.open(image_path).convert("RGB")
    image_tensor = eval_transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(image_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = int(torch.argmax(probs, dim=1).item())
        confidence = float(probs[0][pred_idx].item())

    return {
        "prediction": CLASS_NAMES[pred_idx],
        "confidence": confidence,
        "probabilities": {
            CLASS_NAMES[i]: float(probs[0][i].item()) for i in range(len(CLASS_NAMES))
        }
    }
