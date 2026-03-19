from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
UPLOADS_DIR = BASE_DIR / "uploads"

TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

MODEL_PATH = MODELS_DIR / "best_vit_fetus_model.pth"

IMG_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 8
LR = 1e-4
NUM_CLASSES = 2
MODEL_NAME = "vit_base_patch16_224"
CLASS_NAMES = ["abnormal", "normal"]  # update if your folder order differs

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
