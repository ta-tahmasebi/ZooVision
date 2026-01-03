import os

import numpy as np
import tensorflow as tf

from config import MODEL_DIR, RAW_DIR, LABEL_MAP
from data_module import preprocess_image


def predict_image(image_path):
    if not os.path.exists(image_path):
        print("Image not found")
        return

    models = sorted(os.listdir(MODEL_DIR))
    if not models:
        print("No trained model found")
        return

    model_path = os.path.join(MODEL_DIR, models[-1])
    model = tf.keras.models.load_model(model_path)

    img = preprocess_image(image_path)
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)

    preds = model.predict(img)[0]
    idx = np.argmax(preds)

    class_name = sorted(os.listdir(RAW_DIR))[idx]
    print("Prediction:", LABEL_MAP.get(class_name, class_name))
    print("Confidence:", preds[idx])
