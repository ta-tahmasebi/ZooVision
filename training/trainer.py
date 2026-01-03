import os

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils import shuffle
from tensorflow.keras.callbacks import ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm

from config import RAW_DIR, MODEL_DIR, SAMPLES_PER_CLASS, BATCH_SIZE, EPOCHS, NUM_CLASSES
from data_module import download_dataset, preprocess_image
from models_module import build_model


def train_model():
    download_dataset()
    os.makedirs(MODEL_DIR, exist_ok=True)

    X, y = [], []
    class_names = sorted(os.listdir(RAW_DIR))

    for idx, folder in enumerate(class_names):
        folder_path = os.path.join(RAW_DIR, folder)
        images = os.listdir(folder_path)[:SAMPLES_PER_CLASS]

        for img_name in tqdm(images, desc=f"Loading {folder}"):
            X.append(preprocess_image(os.path.join(folder_path, img_name)))
            y.append(idx)

    X = np.array(X, dtype="float32") / 255.0
    y = to_categorical(np.array(y), NUM_CLASSES)

    X, y = shuffle(X, y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)

    print("Train:", X_train.shape, y_train.shape)
    print("Val  :", X_val.shape, y_val.shape)

    model = build_model()
    model.summary()

    datagen = ImageDataGenerator(
        rotation_range=30,
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )

    checkpoint = ModelCheckpoint(
        filepath=os.path.join(MODEL_DIR, "vgg16_epoch_{epoch:02d}.h5"),
        save_freq="epoch",
        verbose=1
    )

    model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        epochs=EPOCHS,
        validation_data=(X_val, y_val),
        callbacks=[checkpoint]
    )

    print("Training finished")
