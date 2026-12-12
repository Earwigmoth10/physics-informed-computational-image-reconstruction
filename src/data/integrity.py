"""Dataset integrity checks: file discovery, format/size verification, corruption, duplicates."""
from __future__ import annotations

import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image


def find_images(root, extensions=(".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")) -> list[Path]:
    """Recursively list image files under `root`, sorted for determinism."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"Image folder not found: {root}. See data/README.md for download instructions.")
    exts = {e.lower() for e in extensions}
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    if not paths:
        raise FileNotFoundError(f"No images with extensions {sorted(exts)} found under {root}")
    return paths


def verify_images(paths) -> dict:
    """Open every image fully. Returns readable records and a list of corrupted files."""
    records, corrupted = [], []
    for p in paths:
        try:
            with Image.open(p) as im:
                im.verify()  # cheap structural check
            with Image.open(p) as im:  # verify() invalidates the handle, so reopen and decode
                im.load()
                records.append({"path": str(p), "format": im.format, "mode": im.mode,
                                "width": im.width, "height": im.height})
        except Exception as e:  # noqa: BLE001 - any decoding failure means "corrupted"
            corrupted.append({"path": str(p), "error": f"{type(e).__name__}: {e}"})
    return {
        "records": records,
        "corrupted": corrupted,
        "formats": dict(Counter(r["format"] for r in records)),
        "modes": dict(Counter(r["mode"] for r in records)),
    }


def file_md5(path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def average_hash(path, hash_size: int = 8) -> int:
    """64-bit perceptual 'average hash': visually near-identical images share (almost) the same hash."""
    with Image.open(path) as im:
        small = im.convert("L").resize((hash_size, hash_size), Image.LANCZOS)
    a = np.asarray(small, dtype=np.float32)
    bits = (a > a.mean()).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def find_duplicates(paths, max_hamming: int = 0) -> dict:
    """Exact duplicates (same MD5) and perceptual near-duplicates (hash distance <= max_hamming).

    The perceptual check is O(n^2) on hashes only (fast for ~1000 images). Treat reported
    near-duplicates as candidates to inspect by eye, not as proven duplicates.
    """
    by_md5: dict[str, list[str]] = {}
    for p in paths:
        by_md5.setdefault(file_md5(p), []).append(str(p))
    exact = [v for v in by_md5.values() if len(v) > 1]
    hashes = [(str(p), average_hash(p)) for p in paths]
    near = []
    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if bin(hashes[i][1] ^ hashes[j][1]).count("1") <= max_hamming:
                near.append([hashes[i][0], hashes[j][0]])
    return {"exact_duplicates": exact, "near_duplicates": near}
