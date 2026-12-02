"""
examples/layer_edit/model_training/train.py
Differentiated loss training for different DiT blocks: global flow-match loss stays unchanged.
Extra constraints: group-A blocks use RGB loss weight 0.2, Alpha loss weight 0.8;
group-B blocks use RGB loss weight 0.8, Alpha loss weight 0.2.
Supports differentiated training in one training iteration.
Use cyclic pattern A,B,B repeated for the 3*20=60-layer DiT.
All blocks have the same architecture (Qwen-Image-Layered blocks without the text stream, see LayerEditDiT;
segmentation masks, aligned with [layer_input_image, layer_1, ..., layer_n], enter the DiT as 4 extra
input channels of the latents). The cycle only groups the blocks for the losses:
- 1st block of each triplet (A)
- 2nd & 3rd blocks (B)
Set this cyclic pattern as the default loss configuration.
"""
import torch, os, argparse, accelerate, warnings
from diffsynth.core import UnifiedDataset
from diffsynth.core.data.compact_layer_dataset import CompactGroupDataset, is_compact_metadata
from diffsynth.core.data.operators import *
from diffsynth.pipelines.layer_edit import LayerEditPipeline, LayerEditRGBALoss, parse_rgba_loss_blocks, ModelConfig
from diffsynth.diffusion import *
os.environ["TOKENIZERS_PARALLELISM"] = "false"


def cyclic_rgba_loss_blocks(num_blocks=60, cycle_length=3, attn_block_weights=(0.2, 0.8), rgb_block_weights=(0.8, 0.2)):
    # In every cycle, the 1st block (A) gets `attn_block_weights` and the remaining blocks (B) get `rgb_block_weights`.
    # Format: "first-last:rgb_loss_weight:alpha_loss_weight", e.g. "0:0.2:0.8,1-2:0.8:0.2,3:0.2:0.8,...".
    groups = []
    for start in range(0, num_blocks, cycle_length):
        end = min(start + cycle_length, num_blocks) - 1
        groups.append(f"{start}:{attn_block_weights[0]}:{attn_block_weights[1]}")
        if end > start:
            groups.append(f"{start + 1}-{end}:{rgb_block_weights[0]}:{rgb_block_weights[1]}")
    return ",".join(groups)


# RGB / alpha losses routed to block groups, cyclic pattern (A, B, B) * 20 for the 60-block DiT:
#   A (blocks 0, 3, ..., 57): RGB 0.2, alpha 0.8
#   B (the other blocks)    : RGB 0.8, alpha 0.2
# `--rgba_loss_blocks` defaults to None: the same pattern is then built from the loaded DiT (num_layers, cycle_length).
DEFAULT_RGBA_LOSS_BLOCKS = cyclic_rgba_loss_blocks()


def check_rgba_loss_blocks(dit, rgba_loss_blocks):
    # Warn if a block group mixes A and RGB blocks, or if A / RGB blocks are not weighted consistently,
    # e.g. a custom --rgba_loss_blocks that does not follow the (A, B, B) cycle of the DiT.
    weights = {True: set(), False: set()}
    for start, end, rgb_loss_weight, alpha_loss_weight in rgba_loss_blocks:
        for i in range(start, min(end + 1, len(dit.blocks))):
            weights[i % dit.cycle_length == 0].add((rgb_loss_weight, alpha_loss_weight))
    if len(weights[True]) > 1 or len(weights[False]) > 1 or (weights[True] & weights[False]):
        attn_blocks = list(range(0, len(dit.blocks), dit.cycle_length))
        warnings.warn(f"`rgba_loss_blocks` does not match the DiT layout (A blocks: {attn_blocks}). Weights on A blocks: {weights[True]}, on B blocks: {weights[False]}.")


class LayerEditTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        quant_options=None,
        resume_from_checkpoint=None, remove_prefix_in_ckpt=None,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        rgba_loss_blocks=None,
        loss_type="rgba",
        sparse_tokens=True,
        alpha_loss_weight=0.005,
        alpha_sigma_start=0.85,
        alpha_sigma_end=0.3,
        alpha_max_frames=4,
        shuffle_topology=True,
        shuffle_topology_max_per_epoch=3,
        mask_layer_ratio=1.0,
        mask_layer_ratio_min=0.5,
    ):
        super().__init__()
        # Warning
        if not use_gradient_checkpointing:
            warnings.warn("Gradient checkpointing is detected as disabled. To prevent out-of-memory errors, the training framework will forcibly enable gradient checkpointing.")
            use_gradient_checkpointing = True

        # Load models
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, quant_options=quant_options, device=device)
        tokenizer_config = ModelConfig(model_id="Qwen/Qwen-Image", origin_file_pattern="tokenizer/") if tokenizer_path is None else ModelConfig(tokenizer_path)
        self.pipe = LayerEditPipeline.from_pretrained(torch_dtype=torch.bfloat16, device=device, model_configs=model_configs, tokenizer_config=tokenizer_config)
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)
        self.resume_from_checkpoint(resume_from_checkpoint, remove_prefix_in_ckpt)

        # Training mode
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, lora_checkpoint,
            preset_lora_path, preset_lora_model,
            task=task,
        )

        # Store other configs
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        # loss_type:
        #   flow_match: the flow-matching loss only (LayerEditRGBALoss without block groups), averaged over the tokens inside the masks
        #   rgba      : flow-matching loss + block-routed RGB / alpha losses (LayerEditRGBALoss)
        #   alpha_t   : flow-matching loss + alpha_loss_weight * w(sigma) * pixel alpha loss at every timestep, w = 1 early, 0 late
        if loss_type not in ("flow_match", "rgba", "alpha_t"):
            raise ValueError(f"Unknown loss_type `{loss_type}`, expected `flow_match`, `rgba` or `alpha_t`.")
        if loss_type == "alpha_t" and not alpha_sigma_start > alpha_sigma_end:
            raise ValueError(f"alpha_sigma_start ({alpha_sigma_start}) must be larger than alpha_sigma_end ({alpha_sigma_end}).")
        self.loss_type = loss_type
        if rgba_loss_blocks is None:
            rgba_loss_blocks = DEFAULT_RGBA_LOSS_BLOCKS if self.pipe.dit is None else cyclic_rgba_loss_blocks(len(self.pipe.dit.blocks), self.pipe.dit.cycle_length)
        self.rgba_loss_blocks = parse_rgba_loss_blocks(rgba_loss_blocks) if loss_type == "rgba" else []
        print(f"Loss type: {loss_type}. RGB / alpha loss block groups (first, last, rgb_weight, alpha_weight): {self.rgba_loss_blocks}")
        if self.pipe.dit is not None and loss_type == "rgba":
            check_rgba_loss_blocks(self.pipe.dit, self.rgba_loss_blocks)
        # Passed here and not in get_pipeline_inputs: the sft:train task reads its inputs from the cache.
        print(f"Sparse tokens: {sparse_tokens}.")
        alpha_kwargs = {"alpha_loss_weight": alpha_loss_weight if loss_type == "alpha_t" else 0.0, "alpha_sigma_start": alpha_sigma_start, "alpha_sigma_end": alpha_sigma_end, "alpha_max_frames": alpha_max_frames}
        if loss_type == "alpha_t":
            print(f"Time-weighted alpha loss: {alpha_kwargs}.")
        # Training augmentations (see LayerEditRGBALoss):
        #   shuffle_topology: gather the layers with a random topological order of the occlusion DAG every step,
        #                     remembering the last `shuffle_topology_max_per_epoch` orders of every sample.
        #   mask_layer_ratio / mask_layer_ratio_min: BERT-style layer split; the layer fraction used as
        #                     reconstruction targets is drawn uniformly in [mask_layer_ratio_min, mask_layer_ratio];
        #                     the other layers are visible context (ground-truth velocity). [1.0, 1.0] means every
        #                     layer is a target and no light context layers are used.
        if not (0.0 < mask_layer_ratio_min <= mask_layer_ratio <= 1.0):
            raise ValueError(f"need 0 < mask_layer_ratio_min <= mask_layer_ratio <= 1 (got "
                             f"{mask_layer_ratio_min}, {mask_layer_ratio}); 1.0/1.0 means every layer is a target.")
        if shuffle_topology_max_per_epoch < 1:
            raise ValueError(f"shuffle_topology_max_per_epoch must be at least 1 (got {shuffle_topology_max_per_epoch}).")
        ratio_text = (f"target fraction uniform in [{mask_layer_ratio_min}, {mask_layer_ratio}]"
                      if mask_layer_ratio_min < 1.0 or mask_layer_ratio < 1.0
                      else "off (every layer is a target)")
        print(f"Shuffle topology: {shuffle_topology} (max {shuffle_topology_max_per_epoch} orders per sample per epoch). Masked layer ratio: {ratio_text}.")
        augment_kwargs = {"shuffle_topology": shuffle_topology, "shuffle_topology_max_per_epoch": shuffle_topology_max_per_epoch,
                          "mask_layer_ratio": mask_layer_ratio, "mask_layer_ratio_min": mask_layer_ratio_min}
        sft_loss = lambda pipe, inputs_shared, inputs_posi, inputs_nega: LayerEditRGBALoss(pipe, rgba_loss_blocks=self.rgba_loss_blocks, sparse_tokens=sparse_tokens, **alpha_kwargs, **augment_kwargs, **inputs_shared, **inputs_posi)
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": sft_loss,
            "sft:train": sft_loss,
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
        }
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary

    def parse_layers(self, data):
        # data["image"]: [composite, layer_1, ..., layer_n] or [layer_1, ..., layer_n]
        # data["layer_input_image"]: composite image (condition)
        layers = data["image"] if isinstance(data["image"], list) else [data["image"]]
        layer_num = int(data["layer_num"]) if data.get("layer_num") is not None else len(layers)
        if len(layers) == layer_num + 1:
            # The first image is the composite, which is already used as the condition frame.
            layers = layers[1:]
        if len(layers) != layer_num:
            raise ValueError(f"Got {len(layers)} layers, but layer_num = {layer_num}.")
        layer_input_image = data.get("layer_input_image")
        if layer_input_image is None:
            layer_input_image = data["image"][0]
        return layers, layer_num, layer_input_image

    def get_pipeline_inputs(self, data):
        inputs_posi = {"prompt": data["prompt"]}
        inputs_nega = {"negative_prompt": ""}
        layers, layer_num, layer_input_image = self.parse_layers(data)
        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            "input_image": layers,
            "layer_input_image": layer_input_image,
            "layer_num": layer_num,
            "mask": data.get("mask"),
            "height": layer_input_image.size[1],
            "width": layer_input_image.size[0],
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "cfg_scale": 1,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        for extra_input in self.extra_inputs:
            if extra_input not in ("layer_num", "layer_input_image", "mask"):
                inputs_shared[extra_input] = data[extra_input]
        return inputs_shared, inputs_posi, inputs_nega

    def forward(self, data, inputs=None):
        if inputs is None: inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        loss = self.task_to_loss[self.task](self.pipe, *inputs)
        return loss


def layer_edit_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser = add_general_config(parser)
    parser = add_image_size_config(parser)
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary.")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary.")
    parser.add_argument("--loss_type", type=str, default="rgba", choices=["flow_match", "rgba", "alpha_t"], help="flow_match: the common flow-matching loss only. rgba: flow-matching loss + block-routed RGB / alpha losses (see --rgba_loss_blocks). alpha_t: flow-matching loss + time-weighted pixel alpha loss (see --alpha_loss_weight).")
    # Defaults from measured magnitudes (measured with the earlier Wan shift-5 scheduler, the pipeline now uses Qwen-Image's):
    # unweighted, the alpha gradient w.r.t. v is 50-800x the flow-matching gradient for sigma > 0.8, so 0.005 makes it
    # about half a typical flow-matching gradient at full weight. The weights act per sigma, so they still apply.
    parser.add_argument("--alpha_loss_weight", type=float, default=0.005, help="alpha_t: weight of the pixel alpha loss at full time weight (default: 0.005).")
    parser.add_argument("--alpha_sigma_start", type=float, default=0.85, help="alpha_t: w(sigma) = 1 for sigma >= this (early denoising, default: 0.85).")
    parser.add_argument("--alpha_max_frames", type=int, default=4, help="alpha_t: random layers per step that get the alpha loss, bounds the decode time and memory (default: 4).")
    parser.add_argument("--alpha_sigma_end", type=float, default=0.3, help="alpha_t: w(sigma) = 0 for sigma <= this (late denoising, default: 0.3), smoothstep in between.")
    parser.add_argument("--rgba_loss_blocks", type=str, default=None, help="RGB / alpha losses (VAE-decoded prediction vs. GT) and the DiT blocks they update, as comma-separated `first-last:rgb_weight:alpha_weight`. Default: cyclic (A, B, B) over all DiT blocks (* 20 for 60 blocks), A blocks 0.2:0.8, B blocks 0.8:0.2. Other parameters only receive the flow-matching gradient. Empty string disables them.")
    parser.add_argument("--sparse_tokens", default=True, action=argparse.BooleanOptionalAction, help="Only the tokens inside the masks enter the DiT (default). --no-sparse_tokens: all tokens enter the DiT, and the masks still enter as input channels.")
    parser.add_argument("--shuffle_topology", default=True, action=argparse.BooleanOptionalAction, help="Topology augmentation: every step gathers the layers with a random topological order of the occlusion DAG (masks), so overlapping layers keep their bottom-to-top order. Frame 0, noise and timestep do not move. Default: on.")
    parser.add_argument("--shuffle_topology_max_per_epoch", type=int, default=3, help="How many topological orders of each sample are remembered (and avoided) per epoch; with --dataset_repeat 3, every visit gets a different order when the DAG allows it (default: 3).")
    parser.add_argument("--mask_layer_ratio", type=float, default=1.0, help="BERT-style layer masking: upper bound of the layer fraction used as reconstruction targets; drawn uniformly in [--mask_layer_ratio_min, this value]. The remaining layers are context with their ground-truth velocity and no loss. 1.0 together with --mask_layer_ratio_min 1.0 means every layer is a target (no context layers).")
    parser.add_argument("--mask_layer_ratio_min", type=float, default=0.5, help="BERT-style layer masking: lower bound of the masked fraction (default: 0.5; must satisfy 0 <= min <= --mask_layer_ratio <= 1).")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")
    return parser


if __name__ == "__main__":
    parser = layer_edit_parser()
    args = parser.parse_args()
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
    rgba_image_operator = ToAbsolutePath(args.dataset_base_path) >> LoadImage(convert_RGB=False, convert_RGBA=True) >> ImageCropAndResize(args.height, args.width, args.max_pixels, 16, 16)
    # Mask entries may be null (-> all white).
    mask_operator = RouteByType(operator_map=[(str, rgba_image_operator), (type(None), lambda data: None)])
    if is_compact_metadata(args.dataset_metadata_path):
        # Compact metadata: `image` is a nested list of layer PNGs; groups and masks are rendered here, at the
        # data-process stage, so no rendered group/mask PNG has to be stored.
        print(f"Compact metadata detected: rendering groups from {args.dataset_metadata_path}")
        dataset = CompactGroupDataset(
            base_path=args.dataset_base_path,
            metadata_path=args.dataset_metadata_path,
            repeat=args.dataset_repeat,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
        )
    else:
        dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=args.data_file_keys.split(","),
        main_data_operator=UnifiedDataset.default_image_operator(
            base_path=args.dataset_base_path,
            max_pixels=args.max_pixels,
            height=args.height,
            width=args.width,
            height_division_factor=16,
            width_division_factor=16,
        ),
        special_operator_map={
            # Condition image: the full illustration (RGBA)
            "layer_input_image": rgba_image_operator,
            # Segmentation masks (RGB/RGBA/null), aligned with [layer_input_image, layer_1, ..., layer_n], concatenated to the latents as input channels
            "mask": RouteByType(operator_map=[
                (str, mask_operator),
                (list, SequencialProcess(mask_operator)),
            ]),
            # Target layers (RGBA)
            "image": RouteByType(operator_map=[
                (str, rgba_image_operator),
                (list, SequencialProcess(rgba_image_operator)),
            ]),
        }
        )
    model = LayerEditTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        quant_options=args.quant_options,
        resume_from_checkpoint=args.resume_from_checkpoint,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        task=args.task,
        device="cpu" if (args.initialize_model_on_cpu or args.enable_model_cpu_offload) else accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        rgba_loss_blocks=args.rgba_loss_blocks,
        loss_type=args.loss_type,
        sparse_tokens=args.sparse_tokens,
        alpha_loss_weight=args.alpha_loss_weight,
        alpha_sigma_start=args.alpha_sigma_start,
        alpha_sigma_end=args.alpha_sigma_end,
        alpha_max_frames=args.alpha_max_frames,
        shuffle_topology=args.shuffle_topology,
        shuffle_topology_max_per_epoch=args.shuffle_topology_max_per_epoch,
        mask_layer_ratio=args.mask_layer_ratio,
        mask_layer_ratio_min=args.mask_layer_ratio_min,
    )
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        enable_tensorboard_log=args.enable_tensorboard_log,
        enable_swanlab_log=args.enable_swanlab_log,
        swanlab_project=args.swanlab_project,
        enable_wandb_log=args.enable_wandb_log,
        wandb_project=args.wandb_project,
        enable_csv_log=args.enable_csv_log,
    )
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
        "direct_distill": launch_training_task,
        "direct_distill:train": launch_training_task,
    }
    launcher_map[args.task](accelerator, dataset, model, model_logger, args=args)
