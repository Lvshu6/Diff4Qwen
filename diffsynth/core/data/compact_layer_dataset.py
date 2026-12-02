"""Compact LayerEdit metadata: nested `image` lists of layer PNGs, rendered at data-process time.

The metadata produced by `layers_agent/multiscale_dataset/export_compact.py` stores no rendered group images and no
mask PNGs. Each record's `image` is a list of groups, and each group is a list of the original layer PNGs
(`base/<model>/group/...`). This dataset composites every group on the fly, derives its boundary mask from the
group's alpha, and returns the standard image / mask lists the LayerEdit pipeline expects.

    {"image": [["base/…/001.png", "base/…/003.png"], …],
     "layer_input_image": "base/…/composite.png",
     "layer_num": 7, "prompt": "拆分出…，共7层。", "scale": "medium"}

Usage in `train.py` (automatic when the metadata's `image` is a list of lists):

    dataset = CompactGroupDataset(base_path=<output/>, metadata_path=<layer_edit_compact.json>,
                                  repeat=3, max_pixels=100000)
"""
import json
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Sequence

import cv2
import numpy as np
import torch
from PIL import Image

from .operators import ImageCropAndResize

MASK_EXPAND_RATIO = 0.015
MASK_SMOOTH_PER_EXPAND = 10 / 15
MASK_WORK_PX = 15
TRANSPARENT_BLUR_KERNEL = (31, 31)


def is_compact_metadata(metadata_path) -> bool:
    """True when the metadata uses nested `image` lists (the compact format) instead of file paths."""
    if not metadata_path or not str(metadata_path).endswith(".json") or not Path(metadata_path).exists():
        return False
    try:
        records = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(records, list) or not records:
        return False
    image = records[0].get("image")
    return isinstance(image, list) and len(image) > 0 and isinstance(image[0], list)


def blur_transparent_rgb(image: Image.Image) -> Image.Image:
    """Replace the RGB of fully transparent pixels with a Gaussian blur (alpha and visible pixels unchanged)."""
    pixels = np.array(image)
    blurred = cv2.GaussianBlur(pixels[..., :3], TRANSPARENT_BLUR_KERNEL, sigmaX=0)
    transparent = pixels[..., 3:4] == 0
    np.copyto(pixels[..., :3], blurred, where=transparent)
    return Image.fromarray(pixels)


def boundary_mask(canvas: Image.Image) -> Image.Image:
    """Black-and-white boundary mask from the canvas alpha (same rule as the old layer dataset)."""
    alpha = np.array(canvas)[:, :, 3]
    binary = np.where(alpha > 127, 255, 0).astype(np.uint8)
    expand = max(1, round(MASK_EXPAND_RATIO * max(canvas.size)))
    scale = max(1.0, expand / MASK_WORK_PX)
    height, width = binary.shape
    small = binary
    if scale > 1:
        small = cv2.resize(binary, (max(1, round(width / scale)), max(1, round(height / scale))),
                           interpolation=cv2.INTER_AREA)
        small = np.where(small > 0, 255, 0).astype(np.uint8)
    work = max(1, round(expand / scale))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (work * 2 + 1, work * 2 + 1))
    dilated = cv2.dilate(small, kernel, iterations=1)
    sigma = work * MASK_SMOOTH_PER_EXPAND
    smooth = cv2.GaussianBlur(dilated, (0, 0), sigmaX=sigma, sigmaY=sigma)
    if scale > 1:
        smooth = cv2.resize(smooth, (width, height), interpolation=cv2.INTER_LINEAR)
    final = np.where((smooth > 127) | (binary > 0), 255, 0).astype(np.uint8)
    opaque = np.full_like(final, 255)
    return Image.fromarray(np.dstack([final, final, final, opaque]))


class CompactGroupDataset(torch.utils.data.Dataset):
    """Render group images and masks from nested layer-path lists, lazily, one record at a time."""

    def __init__(self, base_path, metadata_path, repeat: int = 1, max_pixels: int = None,
                 height: int = None, width: int = None):
        self.base_path = Path(base_path)
        self.records = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
        self.repeat = max(1, int(repeat))
        # launch_training_task branches on this flag; this dataset always renders from disk.
        self.load_from_cache = False
        self.resize = ImageCropAndResize(height, width, max_pixels, 16, 16)
        # Resized layers are shared by the medium and finest records of one model (and by repeats).
        self._layer_cache: "OrderedDict[tuple, Image.Image]" = OrderedDict()
        self._cache_size = 128

    def __len__(self):
        return len(self.records) * self.repeat

    def _load(self, relative: str) -> Image.Image:
        with Image.open(self.base_path / relative) as image:
            return image.convert("RGBA")

    def _resized_layer(self, relative: str, target) -> Image.Image:
        key = (relative, target)
        if key in self._layer_cache:
            self._layer_cache.move_to_end(key)
            return self._layer_cache[key]
        image = self._load(relative).resize(target, Image.BILINEAR)
        self._layer_cache[key] = image
        while len(self._layer_cache) > self._cache_size:
            self._layer_cache.popitem(last=False)
        return image

    def _render(self, paths: Sequence[str], target):
        """Composite one group bottom to top at the training resolution, then blur and build its mask.

        Layers are decoded once and cached (the finest and medium records share them); resizing happens with PIL
        before compositing, which avoids building 4000x7000 canvases for a 224x416 sample.
        """
        layers = [self._resized_layer(path, target) for path in paths]
        canvas = Image.new("RGBA", target, (0, 0, 0, 0))
        for layer in layers:
            canvas.alpha_composite(layer)
        return blur_transparent_rgb(canvas), boundary_mask(canvas)

    def __getitem__(self, index: int):
        record = self.records[index % len(self.records)]
        with Image.open(self.base_path / record["layer_input_image"]) as image:
            height, width = self.resize.get_height_width(image.convert("RGBA"))
        target = (width, height)  # PIL uses (width, height)
        groups, masks = [], []
        for paths in record["image"]:
            image, mask = self._render(paths, target)
            groups.append(image)
            masks.append(mask)
        composite = blur_transparent_rgb(self._load(record["layer_input_image"]).resize(target, Image.BILINEAR))
        return {
            "image": [composite] + groups,
            "mask": [None] + masks,  # frame 0 (the composite) uses an all-white mask
            "layer_input_image": composite,
            "layer_num": len(groups),
            "prompt": record.get("prompt", ""),
            "scale": record.get("scale"),
            "model": record.get("model"),
        }
