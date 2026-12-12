"""Shared decode cache: PNG decode is paid once per image, then .npy-fast."""

import hashlib
import json
import os

import numpy as np

from . import pngio


def decode_cached(png_path, stem, target_root):
    """Decode a reference PNG, caching the array keyed on content length+head hash.

    Writes are temp-then-rename so concurrent agents never see a torn cache file.
    """
    cache_dir = os.path.join(target_root, "decoded")
    os.makedirs(cache_dir, exist_ok=True)
    with open(png_path, "rb") as fh:
        head = fh.read(65536)
    size = os.path.getsize(png_path)
    key = hashlib.sha256(head + str(size).encode()).hexdigest()[:16]
    npy = os.path.join(cache_dir, f"{stem}.{key}.npy")
    meta_path = os.path.join(cache_dir, f"{stem}.{key}.meta.json")
    if os.path.exists(npy) and os.path.exists(meta_path):
        arr = np.load(npy)
        with open(meta_path) as fh:
            meta = json.load(fh)
        return arr, meta
    arr, meta = pngio.decode(png_path)
    tmp = npy + ".tmp"
    with open(tmp, "wb") as fh:
        np.save(fh, arr)
    os.replace(tmp, npy)
    with open(meta_path, "w") as fh:
        json.dump(meta, fh)
    return arr, meta
