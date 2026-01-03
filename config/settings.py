import os

DATASET = "alessiocorrado99/animals10"
BASE_DIR = "data/animals10"
RAW_DIR = os.path.join(BASE_DIR, "raw-img")
MODEL_DIR = "models"

IMG_SIZE = 224
SAMPLES_PER_CLASS = 500
BATCH_SIZE = 32
EPOCHS = 40
NUM_CLASSES = 10

LABEL_MAP = {
    "cane": "dog",
    "cavallo": "horse",
    "elefante": "elephant",
    "farfalla": "butterfly",
    "gallina": "chicken",
    "gatto": "cat",
    "mucca": "cow",
    "pecora": "sheep",
    "ragno": "spider",
    "scoiattolo": "squirrel"
}
