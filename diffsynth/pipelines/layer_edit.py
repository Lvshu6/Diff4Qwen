import hashlib
import inspect
import torch
import torch.utils.checkpoint
import numpy as np
from einops import rearrange
from PIL import Image
from typing import Union
from tqdm import tqdm

from ..core.device.npu_compatible_device import get_device_type
from ..diffusion import FlowMatchScheduler
from ..core import ModelConfig
from ..diffusion.base_pipeline import BasePipeline, PipelineUnit

from ..models.layer_edit_dit import LayerEditDiT
from ..models.qwen_image_text_encoder import QwenImageTextEncoder
from ..models.qwen_image_vae import QwenImageVAE
from .qwen_image import QwenImageUnit_PromptEmbedder


# The RGBA VAE works at 1/8 of the pixel resolution, so every crop box is a multiple of this grid.
CROP_GRID = 8
# Pixels added around a layer's mask before the grid alignment (the VAE's 3x3 convolutions see a little context).
CROP_MARGIN = 12


def mask_crop_box(mask: torch.Tensor, grid: int = CROP_GRID, margin: int = CROP_MARGIN):
    """
    (x0, y0, x1, y1) in pixels, the crop box of one full-resolution mask (H, W) in [0, 1] (white = 1):
    the tight bounding box of the white region, `margin` pixels of context on every side, snapped outward to a
    `grid`-pixel grid. The snapping can add up to `grid - 1` pixels on top of `margin`. An all-black mask has no
    content and gets the full image (the safest box; those layers are empty anyway).
    """
    height, width = mask.shape
    white_rows = torch.any(mask > 0, dim=1)
    white_cols = torch.any(mask > 0, dim=0)
    if not bool(white_rows.any()):
        return (0, 0, width, height)
    rows = torch.nonzero(white_rows).flatten()
    cols = torch.nonzero(white_cols).flatten()
    y0 = max(0, int(rows[0]) - margin)
    y1 = min(height, int(rows[-1]) + 1 + margin)
    x0 = max(0, int(cols[0]) - margin)
    x1 = min(width, int(cols[-1]) + 1 + margin)
    x0 = (x0 // grid) * grid
    y0 = (y0 // grid) * grid
    x1 = min(width, -(-x1 // grid) * grid)
    y1 = min(height, -(-y1 // grid) * grid)
    return (x0, y0, x1, y1)


def layer_crop_mask(latents: torch.Tensor, crop_boxes):
    """
    (1, 1, F, h, w) bool: True inside each frame's latent crop box. `crop_boxes` is (F, 4) in pixels (the latent is
    the pixel box / 8). The cells outside a crop box are not valid latents (zeros), so training never counts them.
    """
    _, _, num_frames, height, width = latents.shape
    crop_boxes = torch.as_tensor(crop_boxes, dtype=torch.long, device=latents.device)
    keep = torch.zeros((1, 1, num_frames, height, width), dtype=torch.bool, device=latents.device)
    for frame_id in range(min(num_frames, crop_boxes.shape[0])):
        x0, y0, x1, y1 = (crop_boxes[frame_id] // 8).tolist()
        keep[:, :, frame_id, y0:y1, x0:x1] = True
    return keep


def decode_rgba_frame(pipe, latent: torch.Tensor, crop_box=None):
    """
    Decode one layer latent: (B, 16, h, w) -> (B, 4, h * 8, w * 8) in [-1, 1].
    With `crop_box`, only the latent inside the box is decoded, and the result is pasted on a fully transparent
    canvas (RGB 0, alpha -1), so the cost follows the layer's content instead of the whole canvas.
    """
    if crop_box is None:
        return pipe.vae.decode(latent).float().clamp(-1, 1)
    x0, y0, x1, y1 = [int(v) for v in crop_box]
    image = pipe.vae.decode(latent[:, :, y0 // 8:y1 // 8, x0 // 8:x1 // 8]).float().clamp(-1, 1)
    canvas = torch.zeros((image.shape[0], 4, latent.shape[2] * 8, latent.shape[3] * 8), dtype=image.dtype, device=image.device)
    canvas[:, 3] = -1
    canvas[:, :, y0:y1, x0:x1] = image
    return canvas


class LayerEditPipeline(BasePipeline):
    """
    Image -> Live2D layered PSD.

    Latent layout (as Qwen-Image-Layered): (1, 16, 1 + n, H // 8, W // 8), all frames noisy and generated
        frame 0    : the composite image (layer_input_image)
        frame 1..n : the n RGBA layers
    The clean layer_input_image latents (first_frame_latents) are the condition, appended by the DiT.
    Scheduler: FlowMatchScheduler("Qwen-Image"), resolution-dependent shift at inference, like Qwen-Image-Layered.
    """

    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(
            device=device, torch_dtype=torch_dtype,
            height_division_factor=16, width_division_factor=16,
        )
        from transformers import Qwen2Tokenizer

        self.scheduler = FlowMatchScheduler("Qwen-Image")
        self.text_encoder: QwenImageTextEncoder = None
        self.dit: LayerEditDiT = None
        self.vae: QwenImageVAE = None
        self.tokenizer: Qwen2Tokenizer = None
        self.in_iteration_models = ("dit",)
        self.units = [
            LayerEditUnit_ShapeChecker(),
            LayerEditUnit_NoiseInitializer(),
            LayerEditUnit_PromptEmbedder(),
            # The crop boxes come from the masks and are needed by the layer encoder below.
            LayerEditUnit_CropBoxes(),
            LayerEditUnit_LayerInputImageEmbedder(),
            LayerEditUnit_InputLayersEmbedder(),
            LayerEditUnit_MaskEmbedder(),
        ]
        self.model_fn = model_fn_layer_edit
        self.compilable_models = ["dit"]


    @staticmethod
    def from_pretrained(
        torch_dtype: torch.dtype = torch.bfloat16,
        device: Union[str, torch.device] = get_device_type(),
        model_configs: list[ModelConfig] = [],
        tokenizer_config: ModelConfig = ModelConfig(model_id="Qwen/Qwen-Image", origin_file_pattern="tokenizer/"),
        vram_limit: float = None,
    ):
        # Initialize pipeline
        pipe = LayerEditPipeline(device=device, torch_dtype=torch_dtype)
        model_pool = pipe.download_and_load_models(model_configs, vram_limit)

        # Fetch models
        pipe.text_encoder = model_pool.fetch_model("qwen_image_text_encoder")
        pipe.dit = model_pool.fetch_model("layer_edit_dit")
        pipe.vae = model_pool.fetch_model("qwen_image_vae")
        if tokenizer_config is not None:
            tokenizer_config.download_if_necessary()
            from transformers import Qwen2Tokenizer
            pipe.tokenizer = Qwen2Tokenizer.from_pretrained(tokenizer_config.path)

        # VRAM Management
        pipe.vram_management_enabled = pipe.check_vram_management_state()
        return pipe


    def encode_rgba_image(self, image: Image.Image, height: int, width: int, crop_box=None):
        """
        (1, C, 1, H, W) latents of one image. With `crop_box` (pixels, a multiple of 8), only the pixels inside the
        box go through the VAE and the result is pasted back into the full-size latent; the rest is zero, and it
        lies outside the image's mask (see `mask_crop_box`), so the DiT and the losses never use it.
        """
        image = image.convert("RGBA").resize((width, height))
        image = self.preprocess_image(image).to(device=self.device, dtype=self.torch_dtype)
        if crop_box is None:
            latents = self.vae.encode(image)
        else:
            x0, y0, x1, y1 = [int(v) for v in crop_box]
            latents = self.vae.encode(image[:, :, y0:y1, x0:x1])
            full = latents.new_zeros((latents.shape[0], latents.shape[1], height // 8, width // 8))
            full[:, :, y0 // 8:y1 // 8, x0 // 8:x1 // 8] = latents
            latents = full
        return latents.unsqueeze(2)  # (1, C, 1, H, W)


    @torch.no_grad()
    def __call__(
        self,
        # Prompt
        prompt: str = "",
        negative_prompt: str = "",
        cfg_scale: float = 4.0,
        # Condition image (the full illustration to be split into layers)
        layer_input_image: Image.Image = None,
        # Number of layers to generate
        layer_num: int = 4,
        # Segmentation masks (RGB/RGBA/None), aligned with [layer_input_image, layer_1, ..., layer_n]; missing = all white
        mask: list[Image.Image] = None,
        # Layers (optional, for denoising_strength < 1)
        input_image: list[Image.Image] = None,
        denoising_strength: float = 1.0,
        # Shape
        height: int = 1024,
        width: int = 1024,
        # Randomness
        seed: int = None,
        rand_device: str = "cpu",
        # Steps
        num_inference_steps: int = 50,
        exponential_shift_mu: float = None,
        # Progress bar
        progress_bar_cmd = tqdm,
    ):
        if layer_input_image is not None and (height is None or width is None):
            width, height = layer_input_image.size

        # Scheduler
        height, width = self.check_resize_height_width(height, width)
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=denoising_strength,
                                     dynamic_shift_len=(height // 16) * (width // 16), exponential_shift_mu=exponential_shift_mu)

        # Parameters
        inputs_posi = {
            "prompt": prompt,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
        }
        inputs_shared = {
            "cfg_scale": cfg_scale,
            "layer_input_image": layer_input_image,
            "layer_num": layer_num,
            "mask": mask,
            "input_image": input_image, "denoising_strength": denoising_strength,
            "height": height, "width": width,
            "seed": seed, "rand_device": rand_device,
            "num_inference_steps": num_inference_steps,
        }
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)

        # Denoise
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}
        for progress_id, timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)
            noise_pred = self.cfg_guided_model_fn(
                self.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = self.scheduler.step(noise_pred, self.scheduler.timesteps[progress_id], inputs_shared["latents"])

        # Decode the layers (frame 0 is the generated composite image, skipped like in Qwen-Image-Layered)
        self.load_models_to_device(["vae"])
        latents = inputs_shared["latents"]
        # The DiT did not denoise the tokens outside the masks, these regions are transparent.
        keep = self.dit.kept_latents(inputs_shared.get("masks"), latents)
        if not keep.all():
            transparent = Image.new("RGBA", (inputs_shared["width"], inputs_shared["height"]), (0, 0, 0, 0))
            latents = torch.where(keep, latents, self.encode_rgba_image(transparent, inputs_shared["height"], inputs_shared["width"]))
        latents = latents[:, :, 1:]
        crop_boxes = inputs_shared.get("crop_boxes")
        layers = []
        for layer_id in range(latents.shape[2]):
            # Only the mask's crop box is decoded, pasted on a transparent canvas (full image without crop boxes).
            crop_box = None if crop_boxes is None else crop_boxes[layer_id + 1]
            image = decode_rgba_frame(self, latents[:, :, layer_id], crop_box)
            layers.append(self.vae_output_to_image(image))
        self.load_models_to_device([])
        return layers



class LayerEditUnit_ShapeChecker(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width"),
            output_params=("height", "width"),
        )

    def process(self, pipe: LayerEditPipeline, height, width):
        height, width = pipe.check_resize_height_width(height, width)
        return {"height": height, "width": width}



class LayerEditUnit_NoiseInitializer(PipelineUnit):
    def __init__(self):
        super().__init__(
            input_params=("height", "width", "layer_num", "seed", "rand_device"),
            output_params=("noise",),
        )

    def process(self, pipe: LayerEditPipeline, height, width, layer_num, seed, rand_device):
        # The composite frame + layer_num layers
        noise = pipe.generate_noise((1, 16, 1 + layer_num, height // 8, width // 8), seed=seed, rand_device=rand_device, rand_torch_dtype=pipe.torch_dtype)
        return {"noise": noise}



class LayerEditUnit_PromptEmbedder(QwenImageUnit_PromptEmbedder):
    def __init__(self):
        PipelineUnit.__init__(
            self,
            seperate_cfg=True,
            input_params_posi={"prompt": "prompt"},
            input_params_nega={"prompt": "negative_prompt"},
            output_params=("context",),
            onload_model_names=("text_encoder",)
        )

    def process(self, pipe: LayerEditPipeline, prompt) -> dict:
        if pipe.text_encoder is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        split_hidden_states = self.encode_prompt(pipe, [prompt])
        context = split_hidden_states[0].unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
        return {"context": context}



class LayerEditUnit_LayerInputImageEmbedder(PipelineUnit):
    """
    Encode layer_input_image with the RGBA VAE: the condition (layer_input_latents of Qwen-Image-Layered), appended
    by the DiT after the latent tokens with an all-ones mask, and the target of the composite frame 0 in training.
    """
    def __init__(self):
        super().__init__(
            input_params=("layer_input_image", "noise", "height", "width"),
            output_params=("first_frame_latents",),
            onload_model_names=("vae",)
        )

    def process(self, pipe: LayerEditPipeline, layer_input_image, noise, height, width):
        if layer_input_image is None:
            return {}
        pipe.load_models_to_device(self.onload_model_names)
        first_frame_latents = pipe.encode_rgba_image(layer_input_image, height, width)
        return {"first_frame_latents": first_frame_latents}



class LayerEditUnit_CropBoxes(PipelineUnit):
    """
    One crop box per frame, aligned with the 1 + n frames: the composite (frame 0) always uses the full image, and
    every layer uses the bounding box of its own mask (`mask_crop_box`; missing masks are full, like in the mask
    unit). The boxes only crop the VAE encode / decode: the latents stay full-size, and the cells outside a box are
    outside every mask, so the DiT never sees them and the loss never counts them.
    `sft:data_process` caches them together with the latents, so training reads them without recomputing masks.
    -> crop_boxes (1 + n, 4) int32, (x0, y0, x1, y1) in pixels, each coordinate a multiple of 8.
    """
    def __init__(self):
        super().__init__(
            input_params=("mask", "layer_num", "height", "width"),
            output_params=("crop_boxes",),
        )

    def process(self, pipe: LayerEditPipeline, mask, layer_num, height, width):
        if mask is None:
            return {}  # Every frame is encoded / decoded in full.
        if not isinstance(mask, list):
            mask = [mask]
        num_frames = 1 + layer_num
        if len(mask) > num_frames:
            raise ValueError(f"Got {len(mask)} masks, but only 1 + {layer_num} frames (layer_input_image + layers).")
        mask = mask + [None] * (num_frames - len(mask))
        boxes = [(0, 0, width, height)]
        for image in mask[1:]:
            if image is None:
                boxes.append((0, 0, width, height))
            else:
                boxes.append(mask_crop_box(LayerEditUnit_MaskEmbedder.mask_to_tensor(image, height, width)))
        return {"crop_boxes": torch.tensor(boxes, dtype=torch.int32)}



class LayerEditUnit_InputLayersEmbedder(PipelineUnit):
    """
    Build the initial latents: noise for all 1 + n frames (as Qwen-Image-Layered, frame 0 is generated too).
    During training, `input_image` contains the n target layers and `input_latents` is
    [layer_input_image (composite) | n target layers].
    """
    def __init__(self):
        super().__init__(
            input_params=("input_image", "noise", "first_frame_latents", "height", "width", "crop_boxes"),
            output_params=("latents", "input_latents"),
            onload_model_names=("vae",)
        )

    def process(self, pipe: LayerEditPipeline, input_image, noise, first_frame_latents, height, width, crop_boxes=None):
        latents = noise.clone()
        if input_image is None:
            return {"latents": latents}
        pipe.load_models_to_device(self.onload_model_names)
        if not isinstance(input_image, list):
            input_image = [input_image]
        # Frame 0 (the composite) is always encoded in full; the layers use their mask's crop box when cached.
        boxes = [None] * len(input_image)
        if crop_boxes is not None:
            boxes = [crop_boxes[i + 1] if i + 1 < len(crop_boxes) else None for i in range(len(input_image))]
        layer_latents = torch.concat([
            pipe.encode_rgba_image(image, height, width, box) for image, box in zip(input_image, boxes)
        ], dim=2)
        if first_frame_latents is not None:
            input_latents = torch.concat([first_frame_latents, layer_latents], dim=2)
        else:
            input_latents = torch.concat([noise[:, :, 0:1], layer_latents], dim=2)
        if input_latents.shape[2] != noise.shape[2]:
            raise ValueError(f"The number of layers ({input_latents.shape[2] - 1}) does not match `layer_num` ({noise.shape[2] - 1}).")
        if pipe.scheduler.training:
            return {"latents": latents, "input_latents": input_latents}
        else:
            latents = pipe.scheduler.add_noise(input_latents, noise, timestep=pipe.scheduler.timesteps[0])
            return {"latents": latents, "input_latents": input_latents}



class LayerEditUnit_MaskEmbedder(PipelineUnit):
    """
    "mask": list[Image (RGB/RGBA) | None], aligned with the 1 + n frames:
        mask[0] -> layer_input_image, mask[1..n] -> the n layers.
        Missing entries (None, or a list shorter than 1 + n) default to all-white (= 1).
        -> RGB values only (alpha is ignored) -> luminance -> single-channel tensors in [0, 1] (white = 1, black = 0)
        -> downsampled to the latent resolution
        -> `dit.mask_dim` (1) channel
        -> masks (1, 1, 1 + n, H // 8, W // 8)
    The DiT concatenates masks with the latents on the channel dimension before patchify.
    """
    def __init__(self):
        super().__init__(
            input_params=("mask", "layer_num", "height", "width"),
            output_params=("masks",),
        )

    @staticmethod
    def mask_to_tensor(mask: Image.Image, height, width):
        # convert("RGB") drops the alpha channel without compositing, so only the RGB values are used.
        mask = mask.convert("RGB").convert("L").resize((width, height))
        return torch.from_numpy(np.array(mask, dtype=np.float32) / 255.0)

    def process(self, pipe: LayerEditPipeline, mask, layer_num, height, width):
        if mask is None:
            return {}  # The DiT uses all-white masks.
        if not isinstance(mask, list):
            mask = [mask]
        num_frames = 1 + layer_num
        if len(mask) > num_frames:
            raise ValueError(f"Got {len(mask)} masks, but only 1 + {layer_num} frames (layer_input_image + layers).")
        mask = mask + [None] * (num_frames - len(mask))
        masks = torch.stack([
            torch.ones((height, width)) if image is None else self.mask_to_tensor(image, height, width)
            for image in mask
        ])  # (1 + n, H, W)
        masks = torch.nn.functional.interpolate(masks.unsqueeze(1), size=(height // 8, width // 8), mode="area")  # (1 + n, 1, h, w)
        # The DiT is not loaded in the data process stage (caching), so fall back to its default mask_dim.
        mask_dim = pipe.dit.mask_dim if pipe.dit is not None else inspect.signature(LayerEditDiT).parameters["mask_dim"].default
        masks = masks.repeat(1, mask_dim, 1, 1)  # (1 + n, mask_dim, h, w)
        masks = rearrange(masks, "f c h w -> 1 c f h w")
        return {"masks": masks.to(dtype=pipe.torch_dtype, device=pipe.device)}



def parse_rgba_loss_blocks(config: str):
    """
    "0:0.2:0.8,1-2:0.8:0.2" -> [(0, 0, 0.2, 0.8), (1, 2, 0.8, 0.2)]
    Each item is `first_block-last_block:rgb_loss_weight:alpha_loss_weight` (inclusive block ids).
    """
    if config is None or config.strip() == "":
        return []
    groups = []
    for item in config.split(","):
        block_range, rgb_loss_weight, alpha_loss_weight = item.strip().split(":")
        start, end = (block_range.split("-") + [block_range])[:2]
        groups.append((int(start), int(end), float(rgb_loss_weight), float(alpha_loss_weight)))
    groups = sorted(groups)
    for (s0, e0, _, _), (s1, _, _, _) in zip(groups[:-1], groups[1:]):
        if s1 <= e0:
            raise ValueError(f"Overlapping block groups in `{config}`.")
    for start, end, _, _ in groups:
        if start > end:
            raise ValueError(f"Invalid block range {start}-{end} in `{config}`.")
    return groups



def rgba_losses(
    pipe: LayerEditPipeline,
    x0_pred: torch.Tensor,
    x0_target: torch.Tensor,
    max_frames: int = None,
    crop_boxes=None,
    frame_mask: torch.Tensor = None,
):
    """
    Decode the predicted / target latents with the (frozen) RGBA VAE and return (rgb_loss, alpha_loss).
    The RGB loss is weighted by the target alpha, since colors of transparent pixels are meaningless.
    With `max_frames`, the losses are computed on that many random frames (layers), an unbiased estimate of the mean.
    `crop_boxes` (1 + n, 4): layer frame i is decoded inside crop_boxes[i + 1] only, pasted on a transparent canvas,
    so the decode cost follows the layer's content (the transparent rest contributes no error, so the losses are
    normalized exactly as with a full decode). `frame_mask` (n,) bool: the layers that count.
    One frame is decoded at a time and the decoder activations are recomputed in the backward pass, so the memory is
    that of a single frame whatever the number of layers (a sample can have hundreds).
    """
    x0_pred = rearrange(x0_pred, "b c f h w -> (b f) c h w").to(pipe.torch_dtype)
    x0_target = rearrange(x0_target, "b c f h w -> (b f) c h w").to(pipe.torch_dtype)
    frames = torch.arange(x0_pred.shape[0], device=x0_pred.device)
    if frame_mask is not None:
        frames = frames[torch.as_tensor(frame_mask, device=frames.device).bool()]
    if max_frames is not None and frames.shape[0] > max_frames:
        frames = frames[torch.randperm(frames.shape[0], device=frames.device)[:max_frames]]

    alpha_error_sum = x0_pred.new_zeros(())
    rgb_error_sum = x0_pred.new_zeros(())
    alpha_weight_sum = x0_pred.new_zeros(())
    pixel_count = 0
    for frame_id in frames.tolist():
        crop_box = None if crop_boxes is None else crop_boxes[frame_id + 1]
        decode = lambda x, crop_box=crop_box: decode_rgba_frame(pipe, x, crop_box)
        frame = x0_pred[frame_id:frame_id + 1]
        image_pred = torch.utils.checkpoint.checkpoint(decode, frame, use_reentrant=False) if frame.requires_grad else decode(frame)
        with torch.no_grad():
            image_target = decode(x0_target[frame_id:frame_id + 1])
        alpha_pred = (image_pred[:, 3:4] + 1) / 2
        alpha_target = (image_target[:, 3:4] + 1) / 2
        alpha_error_sum = alpha_error_sum + (alpha_pred - alpha_target).pow(2).sum()
        rgb_error_sum = rgb_error_sum + ((image_pred[:, :3] - image_target[:, :3]).pow(2) * alpha_target).sum()
        alpha_weight_sum = alpha_weight_sum + alpha_target.sum() * 3
        pixel_count += alpha_pred.numel()
    if pixel_count == 0:
        zero = x0_pred.sum() * 0
        return zero, zero
    return rgb_error_sum / alpha_weight_sum.clamp_min(1.0), alpha_error_sum / pixel_count



def alpha_time_weight(sigma: float, sigma_start: float = 0.85, sigma_end: float = 0.3) -> float:
    """
    w(sigma) of the time-weighted alpha loss: 1 for sigma >= sigma_start (early denoising), 0 for sigma <= sigma_end
    (late denoising), and a smoothstep in between, so the weight and its slope are continuous.
    """
    s = min(max((sigma - sigma_end) / (sigma_start - sigma_end), 0.0), 1.0)
    return s * s * (3 - 2 * s)



def occlusion_edges(layer_masks: torch.Tensor):
    """
    Edges of the occlusion DAG, from the layers' masks at the latent resolution (n, h, w), `> 0` = layer content.
    The frames follow the PSD layer order, bottom to top, so layer i is covered by layer j for every i < j (the
    masks are amodal: a lower layer's mask also spans the part the upper layers hide). An edge i -> j is added
    when the two masks have a common pixel: a valid order must draw i before j, otherwise j's pixels would cover i's
    and the composite would change. Pairs without overlap commute and stay unconstrained.
    """
    num_layers = layer_masks.shape[0]
    occupied = layer_masks.bool().to("cpu")
    edges = []
    for i in range(num_layers):
        for j in range(i + 1, num_layers):
            if bool((occupied[i] & occupied[j]).any()):
                edges.append((i, j))
    return edges


def kahn_random_order(successors, indegree):
    """Kahn's algorithm, picking uniformly at random among the nodes with no predecessor left."""
    indegree = list(indegree)
    available = [node for node, degree in enumerate(indegree) if degree == 0]
    order = []
    while available:
        node = available.pop(int(torch.randint(len(available), (1,)).item()))
        order.append(node)
        for next_node in successors[node]:
            indegree[next_node] -= 1
            if indegree[next_node] == 0:
                available.append(next_node)
    return order


def sample_topological_order(layer_masks: torch.Tensor, avoid=(), attempts: int = 8):
    """
    A random topological order (a list of the original layer ids) of the occlusion DAG of `layer_masks`.
    Orders in `avoid` are retried up to `attempts` times, so repeated visits of a sample get different orders when
    the DAG allows it (a fully constrained sample has only one order, which is then returned again).
    """
    num_layers = layer_masks.shape[0]
    successors = [[] for _ in range(num_layers)]
    indegree = [0] * num_layers
    for i, j in occlusion_edges(layer_masks):
        successors[i].append(j)
        indegree[j] += 1
    order = None
    for _ in range(max(1, attempts)):
        order = kahn_random_order(successors, indegree)
        if tuple(order) not in avoid:
            return order
    return order


# The last topological orders used per sample, keyed by a fingerprint of its cached latents (see `sample_layer_order`).
TOPOLOGY_RECORDS = {}


def sample_fingerprint(input_latents: torch.Tensor):
    # Cheap and stable across cache reloads: 64 sampled cells per frame, hashed.
    frame_stride = max(1, input_latents.shape[-2] // 8)
    width_stride = max(1, input_latents.shape[-1] // 8)
    sample = input_latents[:, :, :, ::frame_stride, ::width_stride].detach().to(device="cpu", dtype=torch.float32).numpy()
    return hashlib.blake2b(sample.tobytes(), digest_size=16).hexdigest()


def sample_layer_order(inputs: dict, max_per_epoch: int = 3, attempts: int = 8):
    """
    π for `shuffle_topology`: one random topological order of this sample's layers, or None when there is nothing to
    shuffle (no masks, fewer than two layers). The last `max_per_epoch` orders of the sample are remembered, so the
    (up to `max_per_epoch`) visits of a sample in one epoch tend to use different orders.
    """
    masks = inputs.get("masks")
    if masks is None:
        return None
    if masks.shape[1] != 1:
        masks = masks.float().mean(dim=1, keepdim=True)  # older caches: channel-replicated masks
    layer_masks = masks[0, 0, 1:] > 0
    if layer_masks.shape[0] < 2:
        return None
    record = TOPOLOGY_RECORDS.setdefault(sample_fingerprint(inputs["input_latents"]), [])
    order = sample_topological_order(layer_masks, avoid=record, attempts=attempts)
    if order is None:
        return None
    record.append(tuple(order))
    del record[:-max(1, max_per_epoch)]
    return order


def reorder_layers(inputs: dict, order):
    """
    Apply π to the layers (frames 1..n): `input_latents`, `masks` and `crop_boxes` move as one block, frame 0 stays.
    New tensors are built (index_select), nothing is modified in place. The noise and the timestep are untouched, so
    after this the layer at position k is the layer π[k] of the cached sample, and the loss pairs it with its own
    noise / target as usual.
    """
    frame_ids = torch.tensor([0] + [int(i) + 1 for i in order])
    input_latents = inputs["input_latents"]
    inputs["input_latents"] = input_latents.index_select(2, frame_ids.to(input_latents.device))
    masks = inputs.get("masks")
    if masks is not None:
        inputs["masks"] = masks.index_select(2, frame_ids.to(masks.device))
    crop_boxes = inputs.get("crop_boxes")
    if crop_boxes is not None:
        crop_boxes = torch.as_tensor(crop_boxes)
        inputs["crop_boxes"] = crop_boxes.index_select(0, frame_ids.to(crop_boxes.device))


def sample_layer_targets(num_layers: int, mask_layer_ratio: float, mask_layer_ratio_min: float = 0.5):
    """
    BERT-style layer split: the layers whose loss counts (the reconstruction targets). The masked fraction is drawn
    uniformly in [`mask_layer_ratio_min`, `mask_layer_ratio`] (defaults 0.5 and 1.0 -> 50%-100%); at least one layer
    is always a target. The other layers stay in the DiT as noised context.
    """
    low = min(max(mask_layer_ratio_min, 0.0), 1.0)
    high = min(max(mask_layer_ratio, 0.0), 1.0)
    low = min(low, high)
    ratio = low + (high - low) * torch.rand(1).item()
    count = min(num_layers, max(1, int(round(ratio * num_layers))))
    targets = torch.zeros(num_layers, dtype=torch.bool)
    targets[torch.randperm(num_layers)[:count]] = True
    return targets


def override_visible_velocities(noise_pred: torch.Tensor, training_target: torch.Tensor, layer_targets: torch.Tensor):
    """
    Replace the predicted velocity of the visible layers (the ones that are not targets) by the ground-truth
    velocity, detached. They are context: x0 = x_t - sigma * v is then exactly their target latent, so they
    contribute no error and no gradient to the decoded RGB / alpha losses either.
    """
    visible = ~torch.as_tensor(layer_targets, device=noise_pred.device).bool()
    layers = torch.where(visible.view(1, 1, -1, 1, 1), training_target[:, :, 1:].detach(), noise_pred[:, :, 1:])
    return torch.cat([noise_pred[:, :, :1], layers], dim=2)


def LayerEditRGBALoss(
    pipe: LayerEditPipeline,
    rgba_loss_blocks: list = (),
    sparse_tokens: bool = True,
    alpha_loss_weight: float = 0.0,
    alpha_sigma_start: float = 0.85,
    alpha_sigma_end: float = 0.3,
    alpha_max_frames: int = 4,
    shuffle_topology: bool = False,
    shuffle_topology_max_per_epoch: int = 3,
    mask_layer_ratio: float = 1.0,
    mask_layer_ratio_min: float = 0.5,
    **inputs,
):
    """
    Flow-matching loss (global) + block-routed RGB / alpha losses. Without `rgba_loss_blocks`, only the flow-matching loss.
    Tokens outside the masks do not enter the DiT, so the flow-matching loss is averaged over the kept latent cells,
    and the target latents fill the dropped regions before decoding. With `sparse_tokens=False`, no tokens are dropped.

    1. The full DiT forward pass produces the final prediction v.
    2. x0 = x_t - sigma * v is decoded by the RGBA VAE, and RGB / alpha losses are computed
       against the decoded ground truth (the condition frame is excluded).
    3. The flow-matching loss updates every parameter as usual. The RGB / alpha losses only update
       the blocks listed in `rgba_loss_blocks`, each group with its own weights, e.g. the default
       cyclic pattern (A, B, B) * 20 of the 60-block DiT:
           A blocks (0, 3, ..., 57): 0.2 * rgb_loss + 0.8 * alpha_loss
           B blocks (the others)   : 0.8 * rgb_loss + 0.2 * alpha_loss
       All other parameters (embeddings, head) receive no gradient from them.

    How the gradient is routed (all in one training step, with a single backward pass):
        - g_rgb / g_alpha = d(L_rgb) / d(L_alpha) w.r.t. the output of every group's last block are
          computed with two torch.autograd.grad calls on the existing graph (one per loss, covering all
          groups at once, so the cost does not grow with the number of groups). The gradient of a group
          is then w_rgb * g_rgb + w_a * g_alpha. This is only a gradient through the rest of the
          network; no loss is computed on intermediate hidden states.
        - The group is re-run on detached inputs (hidden state, text context, timestep modulation,
          RoPE), and the surrogate term sum(y * g) is added to the loss. Its gradient w.r.t.
          the group's parameters equals w_rgb * dL_rgb/dθ + w_a * dL_a/dθ exactly, and it cannot
          reach any other parameter.
    The returned loss value is therefore not the sum of all losses; only its gradient is meaningful.

    Time-weighted alpha loss (`alpha_loss_weight` > 0, loss_type alpha_t): at every timestep, the pixel-space alpha loss
    of the decoded x0 = x_t - sigma * v is added to the flow-matching loss as alpha_loss_weight * w(sigma) * alpha_loss,
    with w from `alpha_time_weight` (1 early, 0 late). It back-propagates through the whole DiT, like the flow-matching loss.
    The decode is skipped when w = 0, and the loss uses at most `alpha_max_frames` random layers per step.

    Topology augmentation (`shuffle_topology`): before add_noise, the layers (frames 1..n) of `input_latents`, `masks`
    and `crop_boxes` are gathered with a random topological order π of the occlusion DAG (`occlusion_edges`). Frame 0,
    the noise and the timestep do not move. π is sampled independently of the timestep and fixed for the step, and
    the last `shuffle_topology_max_per_epoch` orders of every sample are remembered so its repeated visits in an
    epoch tend to get different orders. The crop boxes are only decoded (and the latents there only encoded).

    BERT-style layer masking (`mask_layer_ratio` < 1): every step splits the layers into reconstruction targets (the
    masked ones, i.e. the fraction drawn uniformly in [mask_layer_ratio_min, mask_layer_ratio]) and visible context.
    With [1.0, 1.0] no split happens: every layer is a target. The visible
    layers still enter the DiT noised and unchanged (masks, RoPE, timestep), but their predicted velocity is replaced
    by the ground-truth one, so they are pure context: they contribute no flow-matching error, no RGB / alpha error
    and no gradient. DiT and RoPE are untouched.
    """
    # π before add_noise: the layers move as one block, frame 0 / noise / timestep stay.
    if shuffle_topology:
        order = sample_layer_order(inputs, shuffle_topology_max_per_epoch)
        if order is not None:
            reorder_layers(inputs, order)

    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)

    noise = torch.randn_like(inputs["input_latents"]) * inputs.get("noise_scale", 1.0)
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)

    # BERT-style split of the layers: the targets get the loss, the others are context. Independent of π and σ.
    num_layers = inputs["input_latents"].shape[2] - 1
    # [1.0, 1.0] means "every layer is a target" (no split), so skip building the mask entirely.
    layer_targets = (sample_layer_targets(num_layers, mask_layer_ratio, mask_layer_ratio_min)
                     if mask_layer_ratio_min < 1.0 or mask_layer_ratio < 1.0 else None)

    # Frame 0 is the composite image: generated like the layers (Qwen-Image-Layered), so it is in the flow-matching
    # loss when its target (layer_input_image) is known. The RGB / alpha losses only use the layers (frames 1..n).
    first_flow_frame = 0 if inputs.get("first_frame_latents") is not None else 1
    first_layer_frame = 1  # frame 0 is the composite

    # 1. Full DiT forward pass
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    use_rgba_loss = len(rgba_loss_blocks) > 0
    output = pipe.model_fn(**models, **inputs, timestep=timestep, sparse_tokens=sparse_tokens, return_hidden_states=use_rgba_loss)
    noise_pred, hidden_states, block_kwargs = output if use_rgba_loss else (output, None, None)

    if layer_targets is not None:
        # Visible layers keep their ground-truth velocity (context, not targets).
        noise_pred = override_visible_velocities(noise_pred, training_target, layer_targets)

    crop_boxes = inputs.get("crop_boxes")
    keep_all = pipe.dit.kept_latents(inputs.get("masks") if sparse_tokens else None, inputs["latents"])
    if crop_boxes is not None:
        # The latents outside a crop box are zeros; never count them (also with sparse_tokens=False).
        keep_all = keep_all & layer_crop_mask(inputs["latents"], crop_boxes)
    keep = keep_all[:, :, first_layer_frame:]
    training_weight = pipe.scheduler.training_weight(timestep)
    error = (noise_pred[:, :, first_flow_frame:].float() - training_target[:, :, first_flow_frame:].float()).pow(2)
    keep_error = keep_all[:, :, first_flow_frame:].expand_as(error)
    if layer_targets is not None:
        # Frame 0 (the composite) always counts; the layers only where they are reconstruction targets.
        target_frames = torch.ones(inputs["input_latents"].shape[2], dtype=torch.bool, device=error.device)
        target_frames[1:] = torch.as_tensor(layer_targets, device=error.device)
        keep_error = keep_error & target_frames[first_flow_frame:].view(1, 1, -1, 1, 1)
    loss = (error * keep_error).sum() / keep_error.sum().clamp_min(1) * training_weight

    if alpha_loss_weight > 0:
        sigma = pipe.scheduler.sigmas[timestep_id].item()
        weight = alpha_time_weight(sigma, alpha_sigma_start, alpha_sigma_end)
        if weight > 0:
            if pipe.vae is None:
                raise ValueError("The alpha loss requires the RGBA VAE. Please add it to `--model_id_with_origin_paths` or `--model_paths`.")
            # x0 keeps the graph of v, so the alpha loss reaches every DiT parameter. Dropped tokens take the target.
            x0_target = inputs["input_latents"][:, :, first_layer_frame:]
            x0_pred = inputs["latents"][:, :, first_layer_frame:] - sigma * noise_pred[:, :, first_layer_frame:]
            _, alpha_loss = rgba_losses(
                pipe, torch.where(keep, x0_pred, x0_target), x0_target,
                max_frames=alpha_max_frames, crop_boxes=crop_boxes, frame_mask=layer_targets,
            )
            loss = loss + alpha_loss_weight * weight * alpha_loss
    if not use_rgba_loss:
        return loss

    if pipe.vae is None:
        raise ValueError("The RGB / alpha losses require the RGBA VAE. Please add it to `--model_id_with_origin_paths` or `--model_paths`.")
    dit = pipe.dit
    num_blocks = len(dit.blocks)
    for start, end, _, _ in rgba_loss_blocks:
        if end >= num_blocks:
            raise ValueError(f"Block range {start}-{end} is out of range, the DiT only has {num_blocks} blocks.")

    # 2. Decode the predicted x0 and compute the RGB / alpha losses.
    #    The gradients are taken w.r.t. a detached copy of v, so the DiT graph is not touched here.
    noise_pred_layers = noise_pred[:, :, first_layer_frame:].detach().requires_grad_(True)
    sigma = pipe.scheduler.sigmas[timestep_id].to(dtype=noise_pred.dtype, device=noise_pred.device)
    x0_pred = inputs["latents"][:, :, first_layer_frame:] - sigma * noise_pred_layers
    x0_target = inputs["input_latents"][:, :, first_layer_frame:]
    rgb_loss, alpha_loss = rgba_losses(
        pipe, torch.where(keep, x0_pred, x0_target), x0_target,
        crop_boxes=crop_boxes, frame_mask=layer_targets,
    )
    grad_rgb, = torch.autograd.grad(rgb_loss, noise_pred_layers, retain_graph=True)
    grad_alpha, = torch.autograd.grad(alpha_loss, noise_pred_layers)
    del x0_pred, noise_pred_layers

    # 3. Route the weighted RGB / alpha gradient to each block group only.
    #    The gradient w.r.t. a group output is linear in grad_output, so two backward passes
    #    (one per loss) give the gradients of all groups, whatever their weights.
    group_outputs = [hidden_states[end + 1] for _, end, _, _ in rgba_loss_blocks]
    grad_groups = []
    for grad_layers in (grad_rgb, grad_alpha):
        grad_output = torch.zeros_like(noise_pred)
        grad_output[:, :, first_layer_frame:] = grad_layers * training_weight
        grad_groups.append(torch.autograd.grad(noise_pred, group_outputs, grad_outputs=grad_output, retain_graph=True))
    del group_outputs, grad_output, grad_rgb, grad_alpha
    detached_kwargs = {key: value.detach() if isinstance(value, torch.Tensor) else value for key, value in block_kwargs.items()}
    surrogate = 0
    for (start, end, rgb_loss_weight, alpha_loss_weight), grad_group_rgb, grad_group_alpha in zip(rgba_loss_blocks, *grad_groups):
        grad_group_output = rgb_loss_weight * grad_group_rgb.float() + alpha_loss_weight * grad_group_alpha.float()
        group_output = dit.forward_blocks(
            hidden_states[start].detach(), start, end + 1, **detached_kwargs,
            use_gradient_checkpointing=inputs.get("use_gradient_checkpointing", False),
            use_gradient_checkpointing_offload=inputs.get("use_gradient_checkpointing_offload", False),
        )
        surrogate = surrogate + (group_output.float() * grad_group_output).sum()

    # The surrogate has no meaningful value, only its gradient. Keep the reported loss = flow-matching loss.
    loss = loss + surrogate - surrogate.detach()
    return loss



def model_fn_layer_edit(
    dit: LayerEditDiT = None,
    latents=None,
    timestep=None,
    context=None,
    masks=None,
    first_frame_latents=None,
    sparse_tokens=True,
    zero_cond_t=False,
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    return_hidden_states=False,
    **kwargs,
):
    return dit(
        latents, timestep, context,
        masks=masks,
        condition_latents=first_frame_latents,
        sparse_tokens=sparse_tokens,
        zero_cond_t=zero_cond_t,
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        return_hidden_states=return_hidden_states,
    )
