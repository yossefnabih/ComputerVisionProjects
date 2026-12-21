"""CNN for 32 x 32 Arabic characters + handwriting-style augmentation."""
import cv2
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

import chars


def build(n_classes=28):
    """3 conv blocks (Conv-BN-ReLU x2 + max-pool + dropout), dense head. ~300 k parameters."""
    inp = keras.Input((chars.NORM, chars.NORM, 1))
    x = layers.Rescaling(1 / 255.0)(inp)
    for f, drop in ((32, 0.1), (64, 0.2), (128, 0.3)):
        for _ in range(2):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization(momentum=0.9)(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(drop)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    return keras.Model(inp, layers.Dense(n_classes, activation="softmax")(x), name="ahcd_cnn")


def augment(X, rng):
    """Writer variation: rotation +/-10 deg, scale 0.9-1.1, shift +/-2 px, thicker or thinner strokes.
    (No flips: a mirrored Arabic letter is a different or invalid letter.)"""
    out = np.empty_like(X)
    c = chars.NORM / 2
    for i, x in enumerate(X):
        M = cv2.getRotationMatrix2D((c, c), rng.uniform(-10, 10), rng.uniform(0.9, 1.1))
        M[:, 2] += rng.uniform(-2, 2, 2)
        y = cv2.warpAffine(x, M, (chars.NORM, chars.NORM), flags=cv2.INTER_LINEAR)
        r = rng.random()
        if r < 0.2:
            y = cv2.dilate(y, np.ones((2, 2), np.uint8))
        elif r < 0.4:
            y = cv2.erode(y, np.ones((2, 2), np.uint8))
        out[i] = y
    return out
