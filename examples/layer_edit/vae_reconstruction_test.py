"""VAE reconstruction test: encode -> decode every layer image and measure the round-trip loss.

Loads only the RGBA VAE (no DiT / text encoder). Images are rendered with the training-time dataset
(CompactGroupDataset: resize to max_pixels + group compositing + blur_transparent_rgb), so the numbers
match what the VAE sees during training.

Metrics per image (all against the exact image that was encoded):
    alpha_mae     mean |a - a'| on the alpha channel (0..1)
    alpha_iou     IoU of the binarized alpha (threshold 0.5)
    rgb_mae       mean |rgb - rgb'| on pixels where the GT alpha > 0.5 (0..1)
    rgb_psnr      PSNR (dB) of RGB on those same pixels
    comp_psnr     PSNR (dB) after compositing both images over a white background (whole canvas)

Usage:
    python examples/layer_edit/vae_reconstruction_test.py
    python examples/layer_edit/vae_reconstruction_test.py --max_samples 2 --dtype float32
"""
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image, ImageDraw

from diffsynth.core.data.compact_layer_dataset import CompactGroupDataset
from diffsynth.pipelines.layer_edit import (
    LayerEditPipeline, LayerEditUnit_MaskEmbedder, ModelConfig, decode_rgba_frame, mask_crop_box,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_base_path", type=str, default="data/psd/layers_agent/output")
    parser.add_argument("--metadata_path", type=str, default="data/psd/layers_agent/output/layer_edit_test.json")
    parser.add_argument("--vae_model_id", type=str, default="Qwen/Qwen-Image-Layered")
    parser.add_argument("--vae_origin_file_pattern", type=str, default="vae/diffusion_pytorch_model.safetensors")
    parser.add_argument("--max_pixels", type=int, default=518400)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float32"])
    parser.add_argument("--max_samples", type=int, default=None, help="Only test the first N samples (default: all).")
    parser.add_argument("--max_images_per_sample", type=int, default=None, help="Cap the images tested per sample.")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--save_previews", type=int, default=3, help="How many samples get a GT/recon/diff preview.")
    parser.add_argument("--crop", action="store_true",
                        help="Encode/decode only the layer's mask crop box (as in training) and paste back onto a "
                             "transparent canvas, instead of the full image.")
    return parser.parse_args()


def to_numpy(image):
    return np.asarray(image.convert("RGBA"), dtype=np.float32) / 255.0


def composite_over_white(rgba):
    return rgba[..., :3] * rgba[..., 3:4] + (1.0 - rgba[..., 3:4])


def psnr(mse):
    return float("nan") if mse <= 0 else float(10.0 * np.log10(1.0 / mse))


def compute_metrics(gt: Image.Image, rec: Image.Image):
    a, b = to_numpy(gt), to_numpy(rec)
    alpha_mae = float(np.abs(a[..., 3] - b[..., 3]).mean())

    ga, ra = a[..., 3] > 0.5, b[..., 3] > 0.5
    union = np.logical_or(ga, ra).sum()
    alpha_iou = 1.0 if union == 0 else float(np.logical_and(ga, ra).sum() / union)

    visible = ga
    if visible.sum() == 0:
        rgb_mae, rgb_psnr = float("nan"), float("nan")
    else:
        diff = a[..., :3][visible] - b[..., :3][visible]
        rgb_mae = float(np.abs(diff).mean())
        rgb_psnr = psnr(float((diff.astype(np.float64) ** 2).mean()))

    comp_mse = float(((composite_over_white(a) - composite_over_white(b)).astype(np.float64) ** 2).mean())
    return {"alpha_mae": alpha_mae, "alpha_iou": alpha_iou, "rgb_mae": rgb_mae,
            "rgb_psnr": rgb_psnr, "comp_psnr": psnr(comp_mse)}


def checkerboard(width, height, cell=16):
    image = Image.new("RGBA", (width, height), (255, 255, 255, 255))
    draw = ImageDraw.Draw(image)
    for y in range(0, height, cell):
        for x in range(0, width, cell):
            if (x // cell + y // cell) % 2:
                draw.rectangle([x, y, x + cell - 1, y + cell - 1], fill=(200, 200, 200, 255))
    return image


def save_preview(gt, rec, path, title):
    width, height = gt.size
    label = 16
    diff = np.abs(to_numpy(gt) - to_numpy(rec))
    diff_image = Image.fromarray((np.clip(diff[..., :3], 0, 1) * 255).astype(np.uint8)).convert("RGBA")
    sheet = Image.new("RGBA", (width * 3 + 8, height + label), (255, 255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, (name, image) in enumerate((("GT", gt), ("RECON", rec), ("|DIFF|", diff_image))):
        x = i * (width + 4)
        draw.text((x + 2, 2), name, fill=(0, 0, 0, 255))
        if name != "|DIFF|":
            cell = checkerboard(width, height)
            cell.alpha_composite(image.convert("RGBA"))
            sheet.paste(cell, (x, label))
        else:
            canvas = Image.new("RGBA", (width, height), (255, 255, 255, 255))
            canvas.alpha_composite(image)
            sheet.paste(canvas, (x, label))
    sheet.save(path)


def main():
    args = parse_args()
    dtype = getattr(torch, args.dtype)
    if args.output_dir is None:
        args.output_dir = "models/train/_vae_recon_test_crop" if args.crop else "models/train/_vae_recon_test"

    pipe = LayerEditPipeline.from_pretrained(
        torch_dtype=dtype,
        device="cuda",
        model_configs=[
            ModelConfig(model_id=args.vae_model_id, origin_file_pattern=args.vae_origin_file_pattern,
                        onload_device="cuda", onload_dtype=dtype),
        ],
        tokenizer_config=None,
    )
    assert pipe.vae is not None, "VAE was not loaded."
    pipe.vae.to(device="cuda", dtype=dtype)
    pipe.device = "cuda"

    dataset = CompactGroupDataset(args.dataset_base_path, args.metadata_path, max_pixels=args.max_pixels)
    records = json.loads(open(args.metadata_path, encoding="utf-8").read())
    limit = len(dataset) if args.max_samples is None else min(args.max_samples, len(dataset))

    os.makedirs(args.output_dir, exist_ok=True)
    all_metrics = []
    print(f"VAE: {args.vae_model_id}/{args.vae_origin_file_pattern}  dtype={args.dtype}  max_pixels={args.max_pixels}"
          f"  crop={'on' if args.crop else 'off'}")
    print(f"{'sample':>6} {'layer':>5} {'size':>10} {'alpha_mae':>9} {'alpha_iou':>9} {'rgb_mae':>8} {'rgb_psnr':>8} {'comp_psnr':>9}")

    with torch.inference_mode():
        for sample_id in range(limit):
            sample = dataset[sample_id]
            images = sample["image"]  # [composite, layer_1, ..., layer_n]
            if args.max_images_per_sample is not None:
                images = images[:args.max_images_per_sample]
            masks = sample.get("mask") or [None] * len(images)  # [None (composite), layer_1, ...]
            height, width = sample["layer_input_image"].size[1], sample["layer_input_image"].size[0]
            per_sample = []
            boxes = []
            for image_id, image in enumerate(images):
                if args.crop:
                    # Same path as training: crop box from the layer's boundary mask, encode/decode only that box.
                    mask_image = masks[image_id] if image_id < len(masks) else None
                    box = (0, 0, width, height) if mask_image is None else mask_crop_box(
                        LayerEditUnit_MaskEmbedder.mask_to_tensor(mask_image, height, width))
                    latents = pipe.encode_rgba_image(image, height, width, box)
                    recon = decode_rgba_frame(pipe, latents[:, :, 0], box)
                else:
                    box = (0, 0, width, height)
                    tensor = pipe.preprocess_image(image, torch_dtype=dtype, device="cuda")  # (1, 4, H, W)
                    recon = pipe.vae.decode(pipe.vae.encode(tensor)).float().clamp(-1, 1)
                recon_image = pipe.vae_output_to_image(recon)
                boxes.append((box, width, height))
                metrics = compute_metrics(image, recon_image)
                metrics.update(sample=sample_id, image=image_id, width=width, height=height,
                               crop_area=(box[2] - box[0]) * (box[3] - box[1]) / (width * height))
                per_sample.append(metrics)
                all_metrics.append(metrics)
                if sample_id < args.save_previews and image_id < 6:
                    name = "composite" if image_id == 0 else f"layer_{image_id}"
                    save_preview(image, recon_image, os.path.join(args.output_dir, f"{sample_id:03d}_{name}.png"), name)
            mean = {key: float(np.nanmean([m[key] for m in per_sample]))
                    for key in ("alpha_mae", "alpha_iou", "rgb_mae", "rgb_psnr", "comp_psnr")}
            print(f"{sample_id:>6} {len(images) - 1:>5} {width:>4}x{height:<5} {mean['alpha_mae']:>9.4f} {mean['alpha_iou']:>9.4f} "
                  f"{mean['rgb_mae']:>8.4f} {mean['rgb_psnr']:>8.2f} {mean['comp_psnr']:>9.2f}")
            if args.crop:
                layer_areas = [m["crop_area"] for m in per_sample if m["image"] > 0]
                if layer_areas:
                    print(f"       mean crop area of layers: {np.mean(layer_areas) * 100:.1f}% of the canvas")

    print()
    print(f"images tested: {len(all_metrics)}")
    # GT-empty layers (nothing visible) have no RGB metric; report them separately so they do not skew the IoU.
    empty = [m for m in all_metrics if np.isnan(m["rgb_psnr"])]
    content = [m for m in all_metrics if not np.isnan(m["rgb_psnr"])]
    print(f"  GT-empty layers: {len(empty)}   layers with content: {len(content)}")
    for name, subset in (("content", content), ("all", all_metrics)):
        print(f"  [{name}]")
        for key in ("alpha_mae", "alpha_iou", "rgb_mae", "rgb_psnr", "comp_psnr"):
            values = np.array([m[key] for m in subset], dtype=np.float64)
            values = values[~np.isnan(values)]
            if len(values) == 0:
                continue
            print(f"    {key:>10}: mean={values.mean():.4f}  std={values.std():.4f}  "
                  f"p05={np.percentile(values, 5):.4f}  p95={np.percentile(values, 95):.4f}")
    lost = [m for m in content if m["alpha_iou"] == 0]
    if lost:
        print(f"  layers entirely lost (GT has content, recon alpha empty): {len(lost)} "
              f"-> {[(m['sample'], m['image']) for m in lost]}")
    json.dump(all_metrics, open(os.path.join(args.output_dir, "metrics.json"), "w"), ensure_ascii=False, indent=1)
    print(f"metrics and previews saved to `{args.output_dir}`")


if __name__ == "__main__":
    main()
