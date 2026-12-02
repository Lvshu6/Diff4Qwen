# LayerEditDiT: end-to-end training from the compact metadata JSON (no pre-caching step).
#
# Reads data/psd/layers_agent/output/layer_edit_train.json directly; CompactGroupDataset renders every
# group from the original base layer PNGs (data/psd/layers_agent/output/base/...) on the fly, so no
# VAE-latent cache has to be built first. Slower per step than the cached two-step flow (text encoder +
# on-the-fly group compositing), but the .sh is self-contained.
#
#   bash layer_edit_e2e.sh                 # full layer_edit_train.json (3796 records), 1 epoch
#   METADATA=.../layer_edit_test.json NUM_EPOCHS=1 bash layer_edit_e2e.sh   # quick smoke test
#
# Loss type: same switch as layer_edit_full.sh (LOSS_TYPE=flow_match | rgba | alpha_t).
set -euo pipefail
cd "$(dirname "$0")/../../.."

LOSS_TYPE="${LOSS_TYPE:-flow_match}"
BASE_PATH="${BASE_PATH:-data/psd/layers_agent/output}"
METADATA="${METADATA:-data/psd/layers_agent/output/layer_edit_train.json}"
NUM_EPOCHS="${NUM_EPOCHS:-1}"
REPEAT="${REPEAT:-1}"
MAX_PIXELS="${MAX_PIXELS:-100000}"
OUTPUT_PATH="${OUTPUT_PATH:-./models/train/LayerEdit_e2e_${LOSS_TYPE}}"
# `accelerate` must be on the PATH (activate the training env before running, e.g. `source set_env.sh`).

nohup accelerate launch --config_file examples/layer_edit/model_training/full/accelerate_config_14B.yaml \
  examples/layer_edit/model_training/train.py \
  --dataset_base_path "${BASE_PATH}" \
  --dataset_metadata_path "${METADATA}" \
  --data_file_keys "image,layer_input_image,mask" \
  --max_pixels "${MAX_PIXELS}" \
  --dataset_repeat "${REPEAT}" \
  --model_paths '["models/train/LayerEdit_full_alpha_t/1114/epoch-0.safetensors"]' \
  --model_id_with_origin_paths "Qwen/Qwen-Image-Layered:vae/diffusion_pytorch_model.safetensors" \
  --learning_rate 1e-5 \
  --num_epochs "${NUM_EPOCHS}" \
  --remove_prefix_in_ckpt "pipe.dit." \
  --output_path "${OUTPUT_PATH}" \
  --trainable_models "dit" \
  --extra_inputs "layer_num,layer_input_image,mask" \
  --use_gradient_checkpointing \
  --dataset_num_workers 8 \
  --find_unused_parameters \
  --loss_type "${LOSS_TYPE}" \
  --task "sft:train" \
> "layer_edit_e2e_${LOSS_TYPE}.log" 2>&1 &

echo "[done] launched -> layer_edit_e2e_${LOSS_TYPE}.log  (output: ${OUTPUT_PATH})"
echo "       follow with: tail -f layer_edit_e2e_${LOSS_TYPE}.log"
