"""Render one compact-metadata record exactly as the LayerEdit training dataset does, and save the frames.

`CompactGroupDataset` composites every group of base layer PNGs at the training resolution, blurs the RGB under
fully transparent pixels, derives a boundary mask from the group's alpha, and returns

    image: [composite] + [layer_1 .. layer_n]
    mask : [None]      + [mask_1 .. mask_n]

The composite is the condition frame (`layer_input_image`); the n layers are the frames the DiT denoises, and each
mask marks the tokens that enter the DiT (sparse tokens) and the crop box the layer is encoded in.

This script runs that exact code path on one record and writes a preview folder:

    frame00_composite.png    the condition frame (full illustration, RGBA)
    layer_XX_<name>.png      the n target frames
    mask_XX.png              each layer's boundary mask (white = inside the DiT's token set)
    preview_layers.png       all frames on a checkerboard
    preview_masks.png        all masks
    preview_layers_cropped.png  each layer cropped to the box the DiT actually encodes

No model is loaded and no training happens; these are the pixel-level inputs the model would receive.

Usage (diff env has torch/PIL):
    /root/miniconda3/envs/diff/bin/python examples/layer_edit/compact_render_preview.py \
        --metadata data/psd/layers_agent/output/multiscale/<model>/<model>.output.json \
        [--record 2] [--max_pixels 518400]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from diffsynth.core.data.compact_layer_dataset import CompactGroupDataset  # noqa: E402
from diffsynth.pipelines.layer_edit import mask_crop_box  # noqa: E402

CJK_FONT = "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc"


def find_base_path(metadata_path: Path) -> Path:
    """The dataset base is the ancestor that contains `base/` (paths in the metadata start with `base/...`)."""
    for parent in metadata_path.resolve().parents:
        if (parent / "base").is_dir():
            return parent
    return Path("data/psd/layers_agent/output")


def checkerboard(size, block=12, light=(236, 236, 236), dark=(198, 198, 198)) -> Image.Image:
    width, height = size
    yy, xx = np.indices((height, width))
    pattern = ((yy // block) + (xx // block)) % 2
    arr = np.where(pattern[..., None] == 0, np.array(light, np.uint8), np.array(dark, np.uint8))
    return Image.fromarray(arr, "RGB")


def on_checker(image: Image.Image, size) -> Image.Image:
    """Resize an RGBA image to fit `size` and paste it on a checkerboard (so transparency is visible)."""
    thumb = image.convert("RGBA").copy()
    thumb.thumbnail(size, Image.LANCZOS)
    canvas = checkerboard(size)
    canvas.paste(thumb, ((size[0] - thumb.width) // 2, (size[1] - thumb.height) // 2), thumb)
    return canvas


def mask_to_box(mask, height, width):
    """The pipeline's crop box for this layer (`mask_crop_box`, grid 8, margin 12 px)."""
    tensor = torch.from_numpy(np.array(mask.convert("L").resize((width, height)), dtype=np.float32) / 255.0)
    return mask_crop_box(tensor)


def montage(tiles, columns, tile_size, labels, path):
    label_height = 22
    rows = (len(tiles) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * tile_size[0], rows * (tile_size[1] + label_height)), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(CJK_FONT, 14) if Path(CJK_FONT).exists() else ImageFont.load_default()
    for index, (tile, label) in enumerate(zip(tiles, labels)):
        x = (index % columns) * tile_size[0]
        y = (index // columns) * (tile_size[1] + label_height)
        sheet.paste(tile, (x, y))
        draw.text((x + 4, y + tile_size[1] + 2), label[:16], fill=(20, 20, 20), font=font)
    sheet.save(path)
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", required=True, help="A *.output.json in the compact (nested list) format.")
    parser.add_argument("--base_path", default=None, help="Dataset base (the folder containing base/). Default: found from the metadata path.")
    parser.add_argument("--record", type=int, default=None, help="Record index. Default: the record with the most layers (finest scale).")
    parser.add_argument("--max_pixels", type=int, default=518400, help="Same as --max_pixels in layer_edit_full.sh (default 518400).")
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--out", default=None, help="Output folder. Default: <metadata dir>/render_preview/record<idx>.")
    args = parser.parse_args()

    metadata_path = Path(args.metadata)
    base_path = Path(args.base_path) if args.base_path else find_base_path(metadata_path)
    dataset = CompactGroupDataset(
        base_path=base_path, metadata_path=metadata_path, repeat=1,
        max_pixels=args.max_pixels, height=args.height, width=args.width,
    )
    record_index = args.record
    if record_index is None:
        record_index = max(range(len(dataset.records)), key=lambda i: int(dataset.records[i].get("layer_num") or 0))
    record = dataset.records[record_index]

    print(f"base_path : {base_path}")
    print(f"metadata  : {metadata_path}")
    print(f"record    : {record_index} / {len(dataset.records)}  "
          f"scale={record.get('scale', record.get('scale_level'))}  layer_num={record.get('layer_num')}")
    print(f"prompt    : {record.get('prompt', '')[:120]}...")

    item = dataset[record_index]
    frames = item["image"]
    masks = item["mask"]
    names = record.get("group_names") or []
    out_dir = Path(args.out) if args.out else metadata_path.parent / "render_preview" / f"record{record_index}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\ntraining resolution : {frames[0].size[0]}x{frames[0].size[1]} (WxH)")
    print(f"frames              : {len(frames)} = 1 composite + {len(frames) - 1} layers\n")

    frames[0].save(out_dir / "frame00_composite.png")
    for index, layer in enumerate(frames[1:], start=1):
        name = names[index - 1] if index - 1 < len(names) else f"group{index:02d}"
        safe = "".join(c if c.isalnum() or c in "-_（）()" else "_" for c in str(name))[:60]
        layer.save(out_dir / f"layer_{index:02d}_{safe}.png")
        mask = masks[index]
        mask.save(out_dir / f"mask_{index:02d}.png")
        coverage = float(np.mean(np.array(mask)[..., 0] > 127)) if mask is not None else 1.0
        print(f"  layer {index:02d}  {name:<28} mask covers {coverage * 100:5.1f}% of the frame")

    # Montages at a thumbnail size.
    thumb_width = 240
    thumb_height = round(thumb_width * frames[0].height / frames[0].width)
    tile = (thumb_width, thumb_height)
    height, width = frames[0].height, frames[0].width

    layer_labels = ["frame 0: composite (condition)"] + [
        f"L{i:02d} " + (str(names[i - 1]) if i - 1 < len(names) else "") for i in range(1, len(frames))
    ]
    layer_tiles = [on_checker(frame, tile) for frame in frames]
    montage(layer_tiles, columns=6, tile_size=tile, labels=layer_labels, path=out_dir / "preview_layers.png")

    mask_tiles, mask_labels = [], []
    for index, mask in enumerate(masks[1:], start=1):
        mask_tiles.append(on_checker(mask, tile))
        mask_labels.append(f"mask L{index:02d}")
    montage(mask_tiles, columns=6, tile_size=tile, labels=mask_labels, path=out_dir / "preview_masks.png")

    # The DiT encodes each layer only inside its mask's crop box, so show the cropped pixels too.
    crop_tile = (200, 200)
    crop_tiles, crop_labels = [], []
    for index in range(1, len(frames)):
        x0, y0, x1, y1 = mask_to_box(masks[index], height, width)
        crop_tiles.append(on_checker(frames[index].crop((x0, y0, x1, y1)), crop_tile))
        crop_labels.append(f"L{index:02d} box {x1 - x0}x{y1 - y0}")
    montage(crop_tiles, columns=10, tile_size=crop_tile, labels=crop_labels,
            path=out_dir / "preview_layers_cropped.png")

    print(f"\nSaved previews to {out_dir}")
    for name in ("preview_layers.png", "preview_masks.png", "preview_layers_cropped.png", "frame00_composite.png"):
        print(f"  {(out_dir / name).resolve()}")


if __name__ == "__main__":
    main()
