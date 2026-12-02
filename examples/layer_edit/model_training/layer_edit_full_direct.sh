# LayerEditDiT: image -> Live2D layered PSD (full pre-training)
# Dataset metadata format (same as Qwen-Image-Layered, plus optional masks):
#   {"image": ["xxx/image.png", "xxx/image_1.png", ...], "layer_num": 3, "layer_input_image": "xxx/image.png",
#    "mask": [null, "xxx/mask_1.png", ...], "prompt": "..."}
#   image[0] is the composite (== layer_input_image), image[1:] are the target RGBA layers.
#   mask (optional) is aligned with the 1 + n frames: mask[0] -> layer_input_image, mask[1..n] -> the n layers.
#   Missing entries (null, or a shorter list) default to all white. Each mask is converted to a single channel
#   in [0, 1] (RGB luminance only, white = 1, black = 0), downsampled to the latent resolution, replicated to
#   4 channels and concatenated to the latents before patchify. By default, only tokens whose patch has a non-zero mask value enter the DiT.
#   Add --no-sparse_tokens to Step 2 to keep all tokens; the masks still enter as channels, so no re-caching is needed.
# Setup: pre-training the 11.4B DiT (60 blocks, widths of Qwen-Image-Layered, initialized from it) on a single GPU, batch size 1.
#   accelerate_config_14B.yaml: 1 process, ZeRO-2, optimizer states offloaded to CPU,
#   bf16 weights + grads stay on the GPU; activations are checkpointed and offloaded to CPU.
# Config: --config_file examples/layer_edit/model_training/full/accelerate_config_14B.yaml (ZeRO-2 + CPU offload, recommended)
#            or accelerate_config_zero3.yaml (ZeRO-3; the block-routed RGB / alpha loss re-runs block groups
#            and calls torch.autograd.grad inside the step, which is less well supported by ZeRO-3)
# --max_pixels 1048576 \ 518400 262144
# Loss type (the only switch, set LOSS_TYPE below or `LOSS_TYPE=flow_match bash layer_edit_full.sh`):
#   flow_match: the flow-matching loss only, averaged over the tokens inside the masks
#   rgba      : flow-matching loss + block-routed RGB / alpha losses, described below
#   alpha_t   : flow-matching loss + 0.005 * w(sigma) * pixel alpha loss at every timestep (all parameters).
#               w = 1 for sigma >= 0.85 (early denoising), smoothstep down to 0 at sigma <= 0.3 (late denoising).
#               Tune with --alpha_loss_weight / --alpha_sigma_start / --alpha_sigma_end.
LOSS_TYPE=${LOSS_TYPE:-flow_match}
# Losses of LOSS_TYPE=rgba (one training run, every iteration):
#   flow-matching loss: all parameters
#   RGB / alpha losses (VAE-decoded x0 prediction vs. GT RGBA), routed to specific blocks only:
#     DiT blocks follow the cyclic pattern (A, B, B) * 20 (60 blocks):
#     A blocks (0, 3, ..., 57)                              : RGB 0.2, alpha 0.8
#     B blocks (the others)                                 : RGB 0.8, alpha 0.2
#   This is the default of --rgba_loss_blocks, i.e. "0:0.2:0.8,1-2:0.8:0.2,3:0.2:0.8,4-5:0.8:0.2,..." (empty string disables them)
# The RGB / alpha losses decode the predicted latents with the RGBA VAE, so the VAE is also loaded in the training step.

# Step 0: initialize the DiT weights from Qwen-Image-Layered (bf16, safetensors)
# python examples/layer_edit/model_training/dit_init.py \
#   --output_path "models/LayerEdit/layer_edit_dit.safetensors"

# Step 1: cache VAE latents (layers, layer_input_image, masks) and text embeddings
# Compact metadata: `image` is a nested list of base layer PNGs (data/psd/layers_agent/output/base/<model>/group/...),
# rendered per group at data-process time by CompactGroupDataset — no group/mask PNGs are stored.
#   layer_edit_train.json = layer_edit_full_layers.json (941 finest) + multiscale/merged_output.json (2855 multi-scale)
# `accelerate` must be on the PATH of the active env; fall back to the diff conda env if it is not.
# Step 1 only needs the text encoder + VAE (~17 GB VRAM per process), so several processes can share one GPU.
# `--multi_gpu` is required even with a single GPU: without it accelerate keeps 1 process when device_count == 1.
# Every rank lands on cuda:0 (accelerate does `local_process_index % device_count`) and the dataloader is sharded,
# each rank writing to {output_path}/{process_index}/*.pth (Step 2 searches that tree recursively).
# Step 2 is NOT parallelised here: ZeRO-2 keeps weights + grads on the GPU (~75 GB for one process).
# BERT-style layer masking: each step uses this fraction of the layers as reconstruction targets (the masked /
# predicted ones); the remaining layers are visible context with their ground-truth velocity. The fraction is drawn
# uniformly in [MASK_LAYER_RATIO_MIN, MASK_LAYER_RATIO] (defaults 0.5 .. 1.0).
#   every layer is a target:  MASK_LAYER_RATIO=1 MASK_LAYER_RATIO_MIN=1
#   e.g. 20%~80% of the layers: MASK_LAYER_RATIO=0.8 MASK_LAYER_RATIO_MIN=0.2
MASK_LAYER_RATIO=${MASK_LAYER_RATIO:-1.0}
MASK_LAYER_RATIO_MIN=${MASK_LAYER_RATIO_MIN:-0.5}
ACCELERATE="${ACCELERATE:-$(command -v accelerate || echo /root/miniconda3/envs/diff/bin/accelerate)}"
nohup "${ACCELERATE}" launch --config_file examples/layer_edit/model_training/full/accelerate_config_14B.yaml examples/layer_edit/model_training/train.py \
  --dataset_base_path data/psd/layers_agent/output \
  --dataset_metadata_path data/psd/layers_agent/output/all_base_train.json \
  --data_file_keys "image,layer_input_image,mask" \
  --max_pixels 1048576 \
  --dataset_repeat 1 \
  --model_paths '["models/train/LayerEdit_full_flow_match/1202/epoch-0.safetensors"]' \
  --model_id_with_origin_paths "Qwen/Qwen-Image:text_encoder/model*.safetensors,Qwen/Qwen-Image-Layered:vae/diffusion_pytorch_model.safetensors" \
  --learning_rate 1e-5 \
  --num_epochs 5 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "./models/train/LayerEdit_full_${LOSS_TYPE}" \
  --trainable_models "dit" \
  --extra_inputs "layer_num,layer_input_image,mask" \
  --use_gradient_checkpointing \
  --dataset_num_workers 8 \
  --find_unused_parameters \
  --initialize_model_on_cpu \
  --mask_layer_ratio "${MASK_LAYER_RATIO}" \
  --mask_layer_ratio_min "${MASK_LAYER_RATIO_MIN}" \
  --loss_type "${LOSS_TYPE}" \
> layer_edit_train_${LOSS_TYPE}.log 2>&1 &

# Step 2: training
# Augmentations (defaults, see train.py):
#   --shuffle_topology: every step gathers the layers (input_latents / masks / crop_boxes) with a random
#     topological order of the occlusion DAG. --no-shuffle_topology disables it.
#   --shuffle_topology_max_per_epoch 3: the last 3 orders of every sample are avoided, so with
#     --dataset_repeat 3 each of the 3 visits per epoch gets a different order (when the DAG allows).
#   --mask_layer_ratio 1.0: BERT-style layer split, masked fraction drawn in [0.5, 1.0]; the visible layers are
#     context with their ground-truth velocity and no loss. 0 disables.
# Step 1 must be re-run to cache crop_boxes; without them the VAE encode / decode uses the full image.
# nohup "${ACCELERATE}" launch --config_file examples/layer_edit/model_training/full/accelerate_config_14B.yaml examples/layer_edit/model_training/train.py \
#   --dataset_base_path "./models/train/LayerEdit_train-cache" \
#   --data_file_keys "image,layer_input_image,mask" \
#   --max_pixels 518400 \
#   --dataset_repeat 1 \
#   --model_paths '["models/train/LayerEdit_full_alpha_t/1114/epoch-0.safetensors"]' \
#   --model_id_with_origin_paths "Qwen/Qwen-Image-Layered:vae/diffusion_pytorch_model.safetensors" \
#   --learning_rate 1e-5 \
#   --num_epochs 5 \
#   --remove_prefix_in_ckpt "pipe.dit." \
#   --output_path "./models/train/LayerEdit_full_${LOSS_TYPE}" \
#   --trainable_models "dit" \
#   --extra_inputs "layer_num,layer_input_image,mask" \
#   --use_gradient_checkpointing \
#   --dataset_num_workers 8 \
#   --find_unused_parameters \
#   --initialize_model_on_cpu \
#   --mask_layer_ratio "${MASK_LAYER_RATIO}" \
#   --mask_layer_ratio_min "${MASK_LAYER_RATIO_MIN}" \
#   --loss_type "${LOSS_TYPE}" \
#   --task "sft:train" \
# > layer_edit_train_${LOSS_TYPE}.log 2>&1 &
