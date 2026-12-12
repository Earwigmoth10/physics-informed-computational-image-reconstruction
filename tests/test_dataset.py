import numpy as np
import pytest
import torch
from PIL import Image

from src.data.dataset import (FixedCropDataset, PatchDataset, assert_no_leakage, load_splits, save_splits,
                              split_paths)
from src.data.integrity import find_duplicates, find_images, verify_images
from src.data.preprocessing import augment, center_crop, load_image, random_crop


def test_find_and_verify_images(image_dir):
    paths = find_images(image_dir)
    assert len(paths) == 10
    rep = verify_images(paths)
    assert len(rep["records"]) == 10 and not rep["corrupted"]
    assert rep["formats"] == {"PNG": 10}


def test_corrupted_file_is_detected(tmp_path):
    Image.fromarray(np.zeros((20, 20, 3), np.uint8)).save(tmp_path / "ok.png")
    (tmp_path / "bad.png").write_bytes(b"this is not an image")
    rep = verify_images(find_images(tmp_path))
    assert len(rep["records"]) == 1 and len(rep["corrupted"]) == 1


def test_missing_folder_gives_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_images(tmp_path / "nope")


def test_duplicate_detection(tmp_path):
    a = (np.random.default_rng(0).random((32, 32, 3)) * 255).astype(np.uint8)
    Image.fromarray(a).save(tmp_path / "a.png"); Image.fromarray(a).save(tmp_path / "a_copy.png")
    Image.fromarray(255 - a).save(tmp_path / "b.png")
    d = find_duplicates(find_images(tmp_path))
    assert len(d["exact_duplicates"]) == 1 and len(d["exact_duplicates"][0]) == 2


def test_split_is_disjoint_complete_and_deterministic(image_dir):
    paths = find_images(image_dir)
    s1 = split_paths(paths, 0.6, 0.2, seed=1)
    s2 = split_paths(paths, 0.6, 0.2, seed=1)
    assert s1 == s2
    assert_no_leakage(s1)
    assert sorted(sum(s1.values(), [])) == sorted(str(p) for p in paths)
    assert all(len(v) >= 1 for v in s1.values())
    assert split_paths(paths, 0.6, 0.2, seed=2) != s1


def test_leakage_is_caught():
    with pytest.raises(AssertionError):
        assert_no_leakage({"train": ["a", "b"], "val": ["b"], "test": ["c"]})


def test_splits_roundtrip(tmp_path, image_dir):
    s = split_paths(find_images(image_dir), 0.6, 0.2, 0)
    save_splits(s, tmp_path / "s.json")
    assert load_splits(tmp_path / "s.json") == s
    with pytest.raises(FileNotFoundError):
        load_splits(tmp_path / "missing.json")


def test_load_image_modes(image_dir):
    p = find_images(image_dir)[0]
    g, c = load_image(p, "grayscale"), load_image(p, "rgb")
    assert g.shape[2] == 1 and c.shape[2] == 3
    assert g.dtype == np.float32 and 0 <= g.min() and g.max() <= 1
    with pytest.raises(ValueError):
        load_image(p, "cmyk")


def test_patch_dataset_shape_range_and_reproducibility(image_dir):
    paths = [str(p) for p in find_images(image_dir)]
    ds = PatchDataset(paths, 64, "grayscale", patches_per_image=3, seed=5)
    assert len(ds) == 30
    a = ds[7]
    assert a.shape == (1, 64, 64) and 0 <= float(a.min()) and float(a.max()) <= 1
    assert torch.equal(a, ds[7])                       # same epoch + index -> same patch
    ds.set_epoch(1)
    assert not torch.equal(a, ds[7])                   # new epoch -> different crop


def test_patch_larger_than_image_raises(image_dir):
    ds = PatchDataset([str(find_images(image_dir)[0])], 512, "grayscale")
    with pytest.raises(ValueError):
        ds[0]


def test_fixed_crop_dataset_is_deterministic(image_dir):
    paths = [str(p) for p in find_images(image_dir)]
    ds = FixedCropDataset(paths, 96, "rgb")
    assert ds[2].shape == (3, 96, 96) and torch.equal(ds[2], ds[2])


def test_crop_and_augment_helpers():
    a = np.arange(100 * 120).reshape(100, 120, 1).astype(np.float32)
    rng = np.random.default_rng(0)
    assert random_crop(a, 32, rng).shape == (32, 32, 1)
    assert center_crop(a, 50).shape == (50, 50, 1)
    assert center_crop(a, None).shape == a.shape
    out = augment(a[:64, :64], rng)
    assert sorted(out.ravel()) == sorted(a[:64, :64].ravel())   # only rearranges pixels
