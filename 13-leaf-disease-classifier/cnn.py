"""CNN models (Keras) and the background-swap training data."""
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

import backgrounds as bgm

SIZE = 96                     # training resolution (CPU budget); images are stored at 128 and resized


def augment_layers():
    return keras.Sequential([layers.RandomFlip("horizontal_and_vertical"),
                             layers.RandomBrightness(0.15, value_range=(0, 255)),
                             layers.RandomContrast(0.15)], name="augment")


def small_cnn(n_classes, dropout=0.3):
    """Compact CNN for CPU training: a plain conv stem, then depthwise-separable conv blocks
    (Conv-BN-ReLU + max-pool), global average pooling, dropout, softmax. ~120 k parameters."""
    inp = keras.Input((SIZE, SIZE, 3))
    x = augment_layers()(inp)
    x = layers.Rescaling(1 / 255.0)(x)
    x = layers.Conv2D(24, 3, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x)                                   # 48
    for f in (48, 96, 128):
        x = layers.SeparableConv2D(f, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization(momentum=0.9)(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)                               # 24, 12, 6
    x = layers.SeparableConv2D(192, 3, padding="same", use_bias=False, name="last_conv")(x)
    x = layers.BatchNormalization(momentum=0.9)(x)
    x = layers.ReLU(name="last_relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    return keras.Model(inp, out, name="small_cnn")


def to_input(X):
    """uint8 BGR 128 px -> float32 RGB at the training size."""
    X = np.asarray(X)
    if X.shape[1] != SIZE:
        import cv2
        X = np.stack([cv2.resize(x, (SIZE, SIZE), interpolation=cv2.INTER_AREA) for x in X])
    return np.ascontiguousarray(X[..., ::-1]).astype("float32")


def mobilenet(n_classes):
    """Transfer learning (ImageNet MobileNetV2). Needs internet access to download the weights."""
    base = keras.applications.MobileNetV2(input_shape=(SIZE, SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inp = keras.Input((SIZE, SIZE, 3))
    x = augment_layers()(inp)
    x = keras.applications.mobilenet_v2.preprocess_input(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    return keras.Model(inp, layers.Dense(n_classes, activation="softmax")(x), name="mobilenetv2")


def bgswap_epoch(X, M, rng, p=0.6):
    """A fresh copy of the training set where each leaf is moved onto a random field background
    with probability p (the original lab photo otherwise)."""
    out = X.copy()
    for i in np.where(rng.random(len(X)) < p)[0]:
        out[i] = bgm.composite(rng, X[i], M[i], test=False)
    return out
