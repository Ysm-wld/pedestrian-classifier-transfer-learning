"""Keras models. Every model takes raw RGB crops in [0, 255]; augmentation and the model's own
input normalisation are layers inside the network, so all models see identical augmentation
and the same input."""

from __future__ import annotations

import keras
from keras import layers, regularizers

IMAGENET_BGR_MEAN = (103.939, 116.779, 123.68)


@keras.saving.register_keras_serializable(package="pnplo")
class VGGPreprocess(layers.Layer):
    """keras.applications.vgg16.preprocess_input as a layer: RGB→BGR, subtract ImageNet mean."""

    def call(self, x):
        bgr = keras.ops.flip(x, axis=-1)
        return bgr - keras.ops.convert_to_tensor(IMAGENET_BGR_MEAN, dtype=x.dtype)


def augmentation(seed: int) -> keras.Sequential:
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(0.08, seed=seed),
            layers.RandomZoom(0.2, seed=seed),
            layers.RandomTranslation(0.1, 0.1, seed=seed),
            layers.RandomBrightness(0.2, value_range=(0, 255), seed=seed),
            layers.RandomContrast(0.2, seed=seed),
        ],
        name="augment",
    )


def small_cnn(size: int, seed: int) -> keras.Model:
    """The course project's from-scratch classifier (two conv blocks, two dense layers)."""
    inp = keras.Input((size, size, 3))
    x = augmentation(seed)(inp)
    x = layers.Rescaling(1 / 255.0)(x)
    for filters in (32, 64):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    for _ in range(2):
        x = layers.Dense(120, activation="relu")(x)
        x = layers.Dropout(0.2)(x)
    out = layers.Dense(2, activation="softmax")(x)
    return keras.Model(inp, out, name="small_cnn")


def vgg16_finetune(size: int, seed: int, weights: str | None = "imagenet") -> keras.Model:
    """The course project's transfer-learning model: VGG16 with only its last 4 layers trainable
    and an L2-regularised dense head."""
    base = keras.applications.VGG16(weights=weights, include_top=False, input_shape=(size, size, 3))
    for layer in base.layers[:-4]:
        layer.trainable = False
    inp = keras.Input((size, size, 3))
    x = augmentation(seed)(inp)
    x = VGGPreprocess()(x)
    x = base(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, kernel_regularizer=regularizers.l2(0.002))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(2, activation="softmax")(x)
    return keras.Model(inp, out, name="vgg16_finetune")


def mobilenetv2_finetune(size: int, seed: int, weights: str | None = "imagenet") -> keras.Model:
    """A small, edge-friendly backbone: MobileNetV2 with its last two inverted-residual blocks
    trainable (from block_15) and a light head."""
    base = keras.applications.MobileNetV2(
        weights=weights, include_top=False, input_shape=(size, size, 3)
    )
    trainable = False
    for layer in base.layers:
        if layer.name.startswith("block_15"):
            trainable = True
        layer.trainable = trainable
    inp = keras.Input((size, size, 3))
    x = augmentation(seed)(inp)
    x = layers.Rescaling(1 / 127.5, offset=-1.0)(x)
    x = base(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    out = layers.Dense(2, activation="softmax")(x)
    return keras.Model(inp, out, name="mobilenetv2_finetune")


BUILDERS = {
    "small_cnn": small_cnn,
    "vgg16_finetune": vgg16_finetune,
    "mobilenetv2_finetune": mobilenetv2_finetune,
}


def vgg16_feature_extractor(size: int) -> keras.Model:
    """Frozen ImageNet VGG16 → global-average-pooled 512-d features (for the linear probe)."""
    base = keras.applications.VGG16(
        weights="imagenet", include_top=False, input_shape=(size, size, 3)
    )
    inp = keras.Input((size, size, 3))
    x = VGGPreprocess()(inp)
    x = base(x, training=False)
    out = layers.GlobalAveragePooling2D()(x)
    return keras.Model(inp, out, name="vgg16_features")
