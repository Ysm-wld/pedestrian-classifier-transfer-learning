"""Model shape/wiring checks with random weights (no downloads)."""

import numpy as np
import pytest

keras = pytest.importorskip("keras")

from pnplo.models import VGGPreprocess, small_cnn, vgg16_finetune  # noqa: E402


def test_small_cnn_outputs_probabilities():
    m = small_cnn(32, seed=0)
    p = m.predict(np.random.default_rng(0).integers(0, 255, (3, 32, 32, 3)).astype("float32"),
                  verbose=0)
    assert p.shape == (3, 2)
    assert np.allclose(p.sum(1), 1, atol=1e-5)


def test_vgg16_finetune_freezes_all_but_last_block():
    m = vgg16_finetune(32, seed=0, weights=None)
    base = next(layer for layer in m.layers if layer.name == "vgg16")
    trainable = [layer.name for layer in base.layers if layer.trainable]
    assert trainable == ["block5_conv1", "block5_conv2", "block5_conv3", "block5_pool"]


def test_vgg_preprocess_matches_keras():
    x = np.random.default_rng(1).uniform(0, 255, (2, 8, 8, 3)).astype("float32")
    ours = np.asarray(VGGPreprocess()(x))
    ref = keras.applications.vgg16.preprocess_input(x.copy())
    assert np.allclose(ours, ref, atol=1e-4)


def test_augmentation_is_inactive_at_inference():
    m = small_cnn(32, seed=0)
    x = np.full((1, 32, 32, 3), 128, "float32")
    assert np.allclose(m(x, training=False), m(x, training=False))
