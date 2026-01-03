import cv2
import numpy as np


def center_image(img, size=256):
    h, w = img.shape[:2]
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    y = (size - h) // 2
    x = (size - w) // 2
    canvas[y:y + h, x:x + w] = img
    return canvas


def preprocess_image(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]

    if h > w:
        img = cv2.resize(img, (int(w * 256 / h), 256))
    else:
        img = cv2.resize(img, (256, int(h * 256 / w)))

    img = center_image(img)
    img = img[16:240, 16:240]
    return img
