import numpy as np

from training.augmentation import AugmentConfig, ImageAugmenter


def _image():
    rng = np.random.default_rng(0)
    return rng.random((24, 24, 3), dtype=np.float32)


def test_augmenter_identity_when_all_ops_disabled():
    cfg = AugmentConfig(horizontal_flip=False, rotation_deg=0, zoom_range=0, shift_frac=0, brightness_range=None)
    img = _image()
    out = ImageAugmenter(cfg, seed=1).augment(img)
    assert out.shape == img.shape
    assert out.dtype == np.float32
    assert np.allclose(out, img)


def test_augmenter_preserves_range_and_is_seeded():
    img = _image()
    a = ImageAugmenter(seed=7).augment(img)
    b = ImageAugmenter(seed=7).augment(img)
    assert np.allclose(a, b)
    assert float(a.min()) >= 0.0 and float(a.max()) <= 1.0


def test_augmenter_brightness_is_opt_in():
    img = np.full((16, 16, 3), 0.5, dtype=np.float32)
    cfg = AugmentConfig(horizontal_flip=False, rotation_deg=0, zoom_range=0, shift_frac=0, brightness_range=None)
    assert np.allclose(ImageAugmenter(cfg, seed=2).augment(img), img)

    cfg_bright = AugmentConfig(
        horizontal_flip=False,
        rotation_deg=0,
        zoom_range=0,
        shift_frac=0,
        brightness_range=(0.8, 1.2),
    )
    out = ImageAugmenter(cfg_bright, seed=2).augment(img)
    assert not np.allclose(out, img)
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_augmenter_rejects_bad_shape():
    import pytest

    with pytest.raises(ValueError):
        ImageAugmenter().augment(np.zeros((10, 10), dtype=np.float32))
