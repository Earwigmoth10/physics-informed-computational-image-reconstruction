"""Write the small sample images bundled with scikit-image to data/raw/demo/.

FOR PIPELINE TESTING ONLY (16 images). Nothing trained on them says anything about the research
question; use the real dataset (see data/README.md) for actual experiments.
"""
import _bootstrap  # noqa: F401
from pathlib import Path

import numpy as np
from PIL import Image
from skimage import data

NAMES = ["astronaut", "camera", "coffee", "chelsea", "rocket", "coins", "moon", "page", "brick", "grass",
         "gravel", "horse", "immunohistochemistry", "retina", "cell", "hubble_deep_field"]


def main(out="data/raw/demo"):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for name in NAMES:
        try:
            im = np.asarray(getattr(data, name)())
        except Exception as e:  # some images need a download; skip them
            print(f"skip {name}: {type(e).__name__}")
            continue
        if im.dtype == bool:
            im = im.astype(np.uint8) * 255
        elif im.dtype != np.uint8:
            im = im.astype(np.float64)
            im = (255 * (im - im.min()) / max(im.max() - im.min(), 1e-12)).astype(np.uint8)
        if im.ndim == 3 and im.shape[2] == 4:
            im = im[..., :3]
        Image.fromarray(im).save(out / f"{name}.png")
        n += 1
    print(f"wrote {n} images to {out}")


if __name__ == "__main__":
    main()
