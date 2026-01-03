import os

import kagglehub

from config import DATASET, BASE_DIR, RAW_DIR


def download_dataset():
    if os.path.isdir(RAW_DIR) and len(os.listdir(RAW_DIR)) > 0:
        print("Dataset already exists. Skipping download.")
        return

    print("Downloading dataset via kagglehub...")
    path = kagglehub.dataset_download(DATASET)

    os.makedirs(BASE_DIR, exist_ok=True)

    for item in os.listdir(path):
        src = os.path.join(path, item)
        dst = os.path.join(BASE_DIR, item)
        if not os.path.exists(dst):
            os.rename(src, dst)

    print("Dataset ready.")
