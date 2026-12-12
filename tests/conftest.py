import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def make_synthetic_image(seed: int, size=(160, 192)) -> np.ndarray:
    """Smooth blobs + edges + a little texture, uint8 RGB. Deterministic; just a stand-in for tests."""
    rng = np.random.default_rng(seed)
    h, w = size
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.zeros((h, w))
    for _ in range(12):
        cy, cx, r = rng.uniform(0, h), rng.uniform(0, w), rng.uniform(8, 40)
        img += rng.uniform(0.2, 1.0) * (((yy - cy) ** 2 + (xx - cx) ** 2) < r ** 2)
    img += 0.05 * rng.standard_normal((h, w))
    img = np.clip(img / img.max(), 0, 1)
    return (np.stack([img, np.roll(img, 5, 0), np.roll(img, 9, 1)], axis=-1) * 255).astype(np.uint8)


@pytest.fixture(scope="session")
def image_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("imgs")
    for i in range(10):
        Image.fromarray(make_synthetic_image(i)).save(d / f"img{i:02d}.png")
    return d
