from diffsynth.pipelines.layer_edit import LayerEditPipeline, LayerEditUnit_MaskEmbedder, ModelConfig
from diffsynth.core.data.compact_layer_dataset import CompactGroupDataset, is_compact_metadata
from diffsynth.core.data.operators import ImageCropAndResize
from PIL import Image
import torch, json, os, re, argparse


parser = argparse.ArgumentParser()
parser.add_argument("--dit_path", type=str, default="models/train/LayerEdit_full_flow_match/epoch-0.safetensors")
parser.add_argument("--dataset_base_path", type=str, default="data/psd/layers_agent/output")
parser.add_argument("--metadata_path", type=str, default="data/psd/layers_agent/output/all_base_test.json")
parser.add_argument("--output_path", type=str, default="models/train/LayerEdit_full_flow_match/inference/1202/base2")
parser.add_argument("--max_pixels", type=int, default=518400)
parser.add_argument("--num_inference_steps", type=int, default=50)
parser.add_argument("--cfg_scale", type=float, default=4.0)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max_samples", type=int, default=None, help="Only run the first N samples (default: all)")
# Masks are stored as `mask` in the metadata. Only the tokens inside the masks enter the DiT (sparse inference). --no-use_mask: all tokens enter the DiT.
parser.add_argument("--use_mask", default=True, action=argparse.BooleanOptionalAction)
parser.add_argument("--onload_dtype", type=str, default="float8_e4m3fn", choices=["float8_e4m3fn", "bfloat16"])
parser.add_argument("--stack_only", action="store_true",
                    help="Do not load the models: only composite the existing layer_*.png under --output_path and save "
                         "input_pred.png / input_pred_white.png per sample")
args = parser.parse_args()
ONLOAD_DTYPE = getattr(torch, args.onload_dtype)


def stack_images(images):
    """Alpha-composite PIL RGBA layers in the given order (bottom -> top). Returns None for an empty list."""
    canvas = None
    for image in images:
        image = image.convert("RGBA")
        if canvas is None:
            canvas = Image.new("RGBA", image.size, (0, 0, 0, 0))
        canvas.alpha_composite(image)
    return canvas


def save_stack(images, output_dir, name="input_pred"):
    """Save the stacked prediction as RGBA (`input_pred.png`) and on white (`input_pred_white.png`)."""
    canvas = stack_images(images)
    if canvas is None:
        return None
    canvas.save(os.path.join(output_dir, f"{name}.png"))
    white = Image.new("RGBA", canvas.size, (255, 255, 255, 255))
    white.alpha_composite(canvas)
    white.convert("RGB").save(os.path.join(output_dir, f"{name}_white.png"))
    return canvas


def stack_existing(root):
    """Composite the already-written layer_*.png of every sample directory under `root` (no model needed)."""
    layer_name = re.compile(r"layer_(\d+)\.png")
    has_layers = lambda folder: any(layer_name.fullmatch(entry) for entry in os.listdir(folder))
    if os.path.isdir(root) and has_layers(root):
        sample_dirs = [root]
    else:
        sample_dirs = [os.path.join(root, entry) for entry in sorted(os.listdir(root))
                       if os.path.isdir(os.path.join(root, entry))]
    done = 0
    for sample_dir in sample_dirs:
        files = [entry for entry in os.listdir(sample_dir) if layer_name.fullmatch(entry)]
        if not files:
            continue
        files.sort(key=lambda entry: int(layer_name.fullmatch(entry).group(1)))
        images = [Image.open(os.path.join(sample_dir, entry)) for entry in files]
        save_stack(images, sample_dir)
        for image in images:
            image.close()
        print(f"[{os.path.basename(sample_dir)}] stacked {len(files)} layers -> input_pred.png, input_pred_white.png", flush=True)
        done += 1
    print(f"[stack_only] {done} sample(s) under {root}")


if args.stack_only:
    stack_existing(args.output_path)
    raise SystemExit(0)


vram_config = {
    "offload_dtype": "disk",
    "offload_device": "disk",
    "onload_dtype": ONLOAD_DTYPE,
    "onload_device": "cpu",
    "preparing_dtype": ONLOAD_DTYPE,
    "preparing_device": "cuda",
    "computation_dtype": torch.bfloat16,
    "computation_device": "cuda",
}
pipe = LayerEditPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=[
        ModelConfig(path=args.dit_path, **vram_config),
        ModelConfig(model_id="Qwen/Qwen-Image", origin_file_pattern="text_encoder/model*.safetensors", **vram_config),
        ModelConfig(model_id="Qwen/Qwen-Image-Layered", origin_file_pattern="vae/diffusion_pytorch_model.safetensors", **vram_config),
    ],
    tokenizer_config=ModelConfig(model_id="Qwen/Qwen-Image", origin_file_pattern="tokenizer/"),
    vram_limit=60,
)

# Same resolution rule as training (max_pixels, divisible by 16)
resize = ImageCropAndResize(None, None, args.max_pixels, 16, 16)
load_image = lambda path: resize(Image.open(os.path.join(args.dataset_base_path, path)).convert("RGBA"))


def load_gt_layer(entry):
    """Ground-truth preview of one layer at the resized target: a single path, or a group of PNGs stacked bottom->top."""
    paths = entry if isinstance(entry, (list, tuple)) else [entry]
    canvas = load_image(paths[0]).copy()
    for path in paths[1:]:
        canvas.alpha_composite(load_image(path))
    return canvas


def report_tokens(sample_id, mask, layer_num, height, width):
    frame_tokens = (height // 16) * (width // 16)
    total = (layer_num + 2) * frame_tokens
    if mask is None:
        print(f"Sample {sample_id}: dense, DiT input {total} / {total} tokens.")
        return
    masks = LayerEditUnit_MaskEmbedder().process(pipe, mask, layer_num, height, width)["masks"]
    kept = (pipe.dit.kept_latents(masks, masks)[0, 0].flatten(1).sum(dim=1) // 4).tolist()
    print(f"Sample {sample_id}: sparse, kept tokens per frame {kept} of {frame_tokens}, DiT input {sum(kept) + frame_tokens} / {total} tokens (with {frame_tokens} condition tokens).")


def iter_samples():
    """Yield one dict per sample: prompt, layer_input_image, layer_num, mask, gt_layers (PIL, one per output layer)."""
    if is_compact_metadata(args.metadata_path):
        # Compact metadata (nested `image` lists): reuse the training-time dataset, which renders each layer
        # from its source PNGs, blurs the composite's transparent RGB and builds the boundary masks the DiT
        # is conditioned on. The masks come from the ground-truth layers here (same as training); in a real
        # run they must come from a segmentation / planning step instead.
        dataset = CompactGroupDataset(args.dataset_base_path, args.metadata_path, max_pixels=args.max_pixels)
        for i in range(len(dataset)):
            data = dataset[i]
            yield {
                "prompt": data["prompt"],
                "layer_input_image": data["layer_input_image"],
                "layer_num": data["layer_num"],
                "mask": data["mask"] if args.use_mask else None,
                "gt_layers": data["image"][1:],  # item 0 is the composite
            }
        return
    with open(args.metadata_path) as f:
        metadata = json.load(f)
    for data in metadata:
        layer_input_image = load_image(data["layer_input_image"])
        mask = [None if path is None else load_image(path) for path in data["mask"]] if args.use_mask and data.get("mask") else None
        yield {
            "prompt": data["prompt"],
            "layer_input_image": layer_input_image,
            "layer_num": data["layer_num"],
            "mask": mask,
            "gt_layers": [load_gt_layer(entry) for entry in data["image"][1:]],  # item 0 is the composite
        }


for sample_id, data in enumerate(iter_samples()):
    if args.max_samples is not None and sample_id >= args.max_samples:
        break
    layer_input_image = data["layer_input_image"]
    width, height = layer_input_image.size
    mask = data["mask"]
    report_tokens(sample_id, mask, data["layer_num"], height, width)
    layers = pipe(
        data["prompt"],
        seed=args.seed, num_inference_steps=args.num_inference_steps, cfg_scale=args.cfg_scale,
        height=height, width=width,
        layer_input_image=layer_input_image, layer_num=data["layer_num"], mask=mask,
    )
    output_dir = os.path.join(args.output_path, f"{sample_id:03d}")
    os.makedirs(output_dir, exist_ok=True)
    layer_input_image.save(os.path.join(output_dir, "input.png"))
    for layer_id, layer in enumerate(layers):
        layer.save(os.path.join(output_dir, f"layer_{layer_id + 1}.png"))
        # Ground truth layers, for comparison
        gt_layers = data["gt_layers"]
        if layer_id < len(gt_layers):
            gt_layers[layer_id].save(os.path.join(output_dir, f"layer_{layer_id + 1}_gt.png"))
    # All predicted layers composited in output order (bottom -> top): the reconstructed image.
    save_stack(layers, output_dir, name="input_pred")
    print(f"Sample {sample_id}: saved input_pred.png / input_pred_white.png ({len(layers)} layers)", flush=True)
